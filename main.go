package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	cfg := ParseFlags()
	if err := cfg.Validate(); err != nil {
		log.Fatalf("[kvswap] invalid config: %v", err)
	}

	upstreamURL, err := url.Parse(cfg.UpstreamURL)
	if err != nil {
		log.Fatalf("[kvswap] invalid upstream URL: %v", err)
	}

	transport := &http.Transport{
		Proxy: nil, // Never route loopback/local upstream through HTTP_PROXY.
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 60 * time.Second,
		}).DialContext,
		MaxIdleConns:        64,
		MaxIdleConnsPerHost: 64,
		IdleConnTimeout:     90 * time.Second,
		DisableCompression:  true,
		WriteBufferSize:     64 * 1024,
		ReadBufferSize:      64 * 1024,
	}
	httpClient := &http.Client{
		Transport: transport,
	}

	numSlots, configFP := discoverUpstream(cfg, httpClient)
	log.Printf("[kvswap] upstream=%s slots=%d fingerprint=%s cache_dir=%s max_cache=%.1fGiB safe_ram=%.1fGiB ram_skip_max=%dMiB",
		cfg.UpstreamURL, numSlots, configFP[:12], cfg.CacheDir, cfg.MaxCacheGiB, float64(cfg.SafeRAMBytes())/(1024*1024*1024), cfg.RAMSkipMaxMiB)

	store, err := NewSnapshotStore(cfg.CacheDir, cfg.MaxCacheBytes(), configFP)
	if err != nil {
		log.Fatalf("[kvswap] init snapshot store: %v", err)
	}
	snaps, usedBytes := store.List()
	log.Printf("[kvswap] loaded %d valid snapshots (%.2f GiB on NVMe)", len(snaps), float64(usedBytes)/(1024*1024*1024))

	scheduler := NewSlotScheduler(cfg, store, httpClient, numSlots)
	proxy := NewProxyServer(cfg, upstreamURL, httpClient, scheduler, store, configFP)

	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           proxy,
		ReadHeaderTimeout: 15 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	go func() {
		sigCh := make(chan os.Signal, 2)
		signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
		sig := <-sigCh
		log.Printf("[kvswap] received %s, shutting down...", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()

	log.Printf("[kvswap] listening on %s", cfg.ListenAddr)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("[kvswap] listen failed: %v", err)
	}
}

// discoverUpstream waits briefly for llama-server /health, reads /props and /slots,
// and computes a stable config fingerprint so model/parameter changes invalidate stale snapshots.
func discoverUpstream(cfg Config, client *http.Client) (int, string) {
	base := strings.TrimRight(cfg.UpstreamURL, "/")
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := client.Get(base + "/health")
		if err == nil {
			_, _ = io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
		}
		time.Sleep(300 * time.Millisecond)
	}

	numSlots := 1
	var slotsRaw []byte
	if resp, err := client.Get(base + "/slots"); err == nil {
		slotsRaw, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		var slots []upstreamSlotInfo
		if json.Unmarshal(slotsRaw, &slots) == nil && len(slots) > 0 {
			numSlots = len(slots)
		}
	}

	h := sha256.New()
	if resp, err := client.Get(base + "/props"); err == nil {
		b, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		var props struct {
			ModelPath     string `json:"model_path"`
			TotalSlots    int    `json:"total_slots"`
			ChatTemplate  string `json:"chat_template"`
			BuildInfo     string `json:"build_info"`
			DefaultGenSet struct {
				NCtx int `json:"n_ctx"`
			} `json:"default_generation_settings"`
		}
		if json.Unmarshal(b, &props) == nil {
			fmt.Fprintf(h, "model=%s|slots=%d|nctx=%d|build=%s|tpl=%x|",
				props.ModelPath, props.TotalSlots, props.DefaultGenSet.NCtx, props.BuildInfo, sha256.Sum256([]byte(props.ChatTemplate)))
		}
	}
	if resp, err := client.Get(base + "/v1/models"); err == nil {
		b, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		var models struct {
			Data []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		if json.Unmarshal(b, &models) == nil {
			for _, m := range models.Data {
				fmt.Fprintf(h, "mid=%s|", m.ID)
			}
		}
	}
	if cfg.FingerprintExtra != "" {
		h.Write([]byte("|extra:" + cfg.FingerprintExtra))
	}

	return numSlots, hex.EncodeToString(h.Sum(nil))
}
