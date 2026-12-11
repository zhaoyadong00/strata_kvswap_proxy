package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

type Config struct {
	ListenAddr       string
	UpstreamURL      string
	CacheDir         string
	MaxCacheGiB      float64
	MinSaveTokens    int
	MinDeltaTokens   int
	SaveCooldown     time.Duration
	IdleSaveDelay    time.Duration
	RAMCacheMiB      int
	RAMSafeFraction  float64
	RAMSkipMaxMiB    int
	FingerprintExtra string
	RequestTimeout   time.Duration
	SlotActionTimeout time.Duration
	MaxBodyBytes     int64
	TrustUserField   bool
}

func ParseFlags() Config {
	cfg := Config{}
	flag.StringVar(&cfg.ListenAddr, "listen", "0.0.0.0:8081", "HTTP listen address")
	flag.StringVar(&cfg.UpstreamURL, "upstream", "http://127.0.0.1:8082", "Upstream llama-server base URL")
	flag.StringVar(&cfg.CacheDir, "cache-dir", "./kv_cache", "Directory matching llama-server --slot-save-path")
	flag.Float64Var(&cfg.MaxCacheGiB, "max-cache-gib", 100.0, "Maximum NVMe disk budget for snapshots in GiB")
	flag.IntVar(&cfg.MinSaveTokens, "min-save-tokens", 4096, "Minimum cached tokens required before saving a session to NVMe")
	flag.IntVar(&cfg.MinDeltaTokens, "min-delta-tokens", 2048, "Minimum newly added tokens since last save before re-saving")
	flag.DurationVar(&cfg.SaveCooldown, "save-cooldown", 20*time.Second, "Minimum interval between background saves of the same session")
	flag.DurationVar(&cfg.IdleSaveDelay, "idle-save-delay", 1500*time.Millisecond, "Idle wait after response finishes before background save")
	flag.IntVar(&cfg.RAMCacheMiB, "ram-cache-mib", 8192, "Upstream llama-server -cram budget in MiB")
	flag.Float64Var(&cfg.RAMSafeFraction, "ram-safe-fraction", 0.50, "Conservative fraction of RAM cache assumed hot before falling back to NVMe restore")
	flag.IntVar(&cfg.RAMSkipMaxMiB, "ram-skip-max-mib", 512, "Snapshots larger than this MiB always restore from NVMe/OS page cache instead of trusting L2 RAM")
	flag.StringVar(&cfg.FingerprintExtra, "fingerprint-extra", "", "Extra string mixed into config fingerprint (e.g. template hash or launch flags)")
	flag.DurationVar(&cfg.RequestTimeout, "request-timeout", 30*time.Minute, "Maximum duration for a single inference request")
	flag.DurationVar(&cfg.SlotActionTimeout, "slot-action-timeout", 60*time.Second, "Timeout for /slots save/restore/erase calls")
	flag.Int64Var(&cfg.MaxBodyBytes, "max-body-bytes", 64*1024*1024, "Maximum request body size in bytes")
	flag.BoolVar(&cfg.TrustUserField, "trust-user-field", false, "Use OpenAI JSON 'user' field as explicit session key")
	flag.Parse()

	if cfg.CacheDir != "" {
		if abs, err := filepath.Abs(cfg.CacheDir); err == nil {
			cfg.CacheDir = abs
		}
	}
	return cfg
}

func (c Config) MaxCacheBytes() int64 {
	return int64(c.MaxCacheGiB * 1024 * 1024 * 1024)
}

func (c Config) SafeRAMBytes() int64 {
	if c.RAMCacheMiB <= 0 || c.RAMSafeFraction <= 0 {
		return 0
	}
	return int64(float64(c.RAMCacheMiB) * 1024 * 1024 * c.RAMSafeFraction)
}

func (c Config) RAMSkipMaxBytes() int64 {
	if c.RAMSkipMaxMiB <= 0 {
		return 0
	}
	return int64(c.RAMSkipMaxMiB) * 1024 * 1024
}

func (c Config) Validate() error {
	if c.ListenAddr == "" {
		return fmt.Errorf("listen address cannot be empty")
	}
	if c.UpstreamURL == "" {
		return fmt.Errorf("upstream URL cannot be empty")
	}
	if c.CacheDir == "" {
		return fmt.Errorf("cache-dir cannot be empty")
	}
	if err := os.MkdirAll(c.CacheDir, 0o755); err != nil {
		return fmt.Errorf("create cache-dir %s: %w", c.CacheDir, err)
	}
	return nil
}
