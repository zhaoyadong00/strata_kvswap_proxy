package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync"
)

var streamBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 32*1024)
		return &b
	},
}

type ProxyServer struct {
	cfg               Config
	upstreamURL       *url.URL
	httpClient        *http.Client
	passthroughProxy  *httputil.ReverseProxy
	scheduler         *SlotScheduler
	store             *SnapshotStore
	configFingerprint string
}

func NewProxyServer(cfg Config, upstreamURL *url.URL, httpClient *http.Client, scheduler *SlotScheduler, store *SnapshotStore, configFP string) *ProxyServer {
	rp := httputil.NewSingleHostReverseProxy(upstreamURL)
	rp.Transport = httpClient.Transport
	rp.FlushInterval = -1 // immediate flush for SSE endpoints such as /models/sse
	return &ProxyServer{
		cfg:               cfg,
		upstreamURL:       upstreamURL,
		httpClient:        httpClient,
		passthroughProxy:  rp,
		scheduler:         scheduler,
		store:             store,
		configFingerprint: configFP,
	}
}

func (p *ProxyServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/_kvswap/stats":
		p.handleStats(w)
		return
	case r.Method == http.MethodGet && r.URL.Path == "/_kvswap/snapshots":
		p.handleSnapshots(w)
		return
	case r.Method == http.MethodPost && (r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/chat/completions"):
		p.handleInference(w, r, ProtoOpenAIChat)
		return
	case r.Method == http.MethodPost && (r.URL.Path == "/v1/responses" || r.URL.Path == "/responses"):
		p.handleInference(w, r, ProtoOpenAIResponses)
		return
	case r.Method == http.MethodPost && (r.URL.Path == "/v1/messages" || r.URL.Path == "/messages"):
		p.handleInference(w, r, ProtoAnthropicMessages)
		return
	case r.Method == http.MethodPost && (r.URL.Path == "/completion" || r.URL.Path == "/v1/completions"):
		p.handleInference(w, r, ProtoCompletion)
		return
	default:
		p.passthroughProxy.ServeHTTP(w, r)
		return
	}
}

func (p *ProxyServer) handleStats(w http.ResponseWriter) {
	snaps, totalBytes := p.store.List()
	resp := map[string]any{
		"config_fingerprint": p.configFingerprint,
		"upstream":           p.cfg.UpstreamURL,
		"cache_dir":          p.cfg.CacheDir,
		"max_cache_bytes":    p.cfg.MaxCacheBytes(),
		"used_cache_bytes":   totalBytes,
		"snapshot_count":     len(snaps),
		"stats":              p.scheduler.Stats(),
		"slots":              p.scheduler.SlotViews(),
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (p *ProxyServer) handleSnapshots(w http.ResponseWriter) {
	snaps, totalBytes := p.store.List()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"used_bytes": totalBytes,
		"max_bytes":  p.cfg.MaxCacheBytes(),
		"snapshots":  snaps,
	})
}

func (p *ProxyServer) handleInference(w http.ResponseWriter, r *http.Request, proto APIProtocol) {
	limited := io.LimitReader(r.Body, p.cfg.MaxBodyBytes+1)
	rawBody, err := io.ReadAll(limited)
	if err != nil {
		http.Error(w, fmt.Sprintf("read body: %v", err), http.StatusBadRequest)
		return
	}
	if int64(len(rawBody)) > p.cfg.MaxBodyBytes {
		http.Error(w, "request body exceeds max-body-bytes", http.StatusRequestEntityTooLarge)
		return
	}

	id, err := ExtractIdentity(r, rawBody, proto, p.cfg.TrustUserField)
	if err != nil {
		// Malformed JSON: let upstream produce its native error response.
		r.Body = io.NopCloser(bytes.NewReader(rawBody))
		r.ContentLength = int64(len(rawBody))
		p.passthroughProxy.ServeHTTP(w, r)
		return
	}

	reqCtx, cancel := context.WithTimeout(r.Context(), p.cfg.RequestTimeout)
	defer cancel()

	lease, err := p.scheduler.AcquireAndPrepare(reqCtx, id)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		http.Error(w, fmt.Sprintf("slot scheduling failed: %v", err), http.StatusServiceUnavailable)
		return
	}

	totalTokens := 0
	succeeded := false
	defer func() {
		p.scheduler.CompleteAndRelease(lease, totalTokens, succeeded)
	}()

	// Inject id_slot and default cache_prompt=true without re-decoding nested JSON.
	// For Anthropic /v1/messages and OpenAI /v1/responses on single-slot servers, keep
	// the request body 100% verbatim (llama-server defaults cache_prompt=true and routes to slot 0).
	outBody := rawBody
	if proto == ProtoAnthropicMessages || proto == ProtoOpenAIResponses {
		if p.scheduler.NumSlots() > 1 {
			id.RawTopLevel["id_slot"] = json.RawMessage(strconv.Itoa(lease.Slot.ID))
			if patched, mErr := json.Marshal(id.RawTopLevel); mErr == nil {
				outBody = patched
			}
		}
	} else if !id.CachePromptFalse {
		id.RawTopLevel["id_slot"] = json.RawMessage(strconv.Itoa(lease.Slot.ID))
		if _, hasCP := id.RawTopLevel["cache_prompt"]; !hasCP {
			id.RawTopLevel["cache_prompt"] = json.RawMessage("true")
		}
		if patched, mErr := json.Marshal(id.RawTopLevel); mErr == nil {
			outBody = patched
		}
	} else {
		id.RawTopLevel["id_slot"] = json.RawMessage(strconv.Itoa(lease.Slot.ID))
		if patched, mErr := json.Marshal(id.RawTopLevel); mErr == nil {
			outBody = patched
		}
	}

	target := *p.upstreamURL
	target.Path = r.URL.Path
	target.RawQuery = r.URL.RawQuery

	upReq, err := http.NewRequestWithContext(reqCtx, r.Method, target.String(), bytes.NewReader(outBody))
	if err != nil {
		http.Error(w, fmt.Sprintf("build upstream request: %v", err), http.StatusInternalServerError)
		return
	}
	copyRequestHeaders(upReq.Header, r.Header)
	upReq.ContentLength = int64(len(outBody))

	upResp, err := p.httpClient.Do(upReq)
	if err != nil {
		if r.Context().Err() == nil {
			http.Error(w, fmt.Sprintf("upstream error: %v", err), http.StatusBadGateway)
		}
		return
	}
	defer upResp.Body.Close()

	copyResponseHeaders(w.Header(), upResp.Header)
	w.Header().Set("X-KVSwap-Tier", lease.Tier)
	w.Header().Set("X-KVSwap-Slot", strconv.Itoa(lease.Slot.ID))
	if lease.RestoreMs > 0 {
		w.Header().Set("X-KVSwap-Restore-Ms", fmt.Sprintf("%.1f", lease.RestoreMs))
	}
	if lease.SaveMs > 0 {
		w.Header().Set("X-KVSwap-Save-Ms", fmt.Sprintf("%.1f", lease.SaveMs))
	}
	w.WriteHeader(upResp.StatusCode)

	flusher, canFlush := w.(http.Flusher)
	isSSE := strings.Contains(strings.ToLower(upResp.Header.Get("Content-Type")), "text/event-stream")

	bufPtr := streamBufPool.Get().(*[]byte)
	buf := *bufPtr
	defer streamBufPool.Put(bufPtr)

	// Retain a small head buffer (first 8 KiB, for Anthropic message_start input usage)
	// and rolling tail buffer (last 8 KiB, for OpenAI timings / Anthropic message_delta output usage).
	const headCap = 8192
	const tailCap = 8192
	var head []byte
	var tail []byte
	var writeErr error

	for {
		n, readErr := upResp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			if _, wErr := w.Write(chunk); wErr != nil {
				writeErr = wErr
				break
			}
			if isSSE && canFlush {
				flusher.Flush()
			}
			if len(head) < headCap {
				rem := headCap - len(head)
				if len(chunk) < rem {
					rem = len(chunk)
				}
				head = append(head, chunk[:rem]...)
			}
			tail = appendTail(tail, chunk, tailCap)
		}
		if readErr != nil {
			if readErr != io.EOF {
				log.Printf("[kvswap] upstream stream read err: %v", readErr)
				writeErr = readErr
			}
			break
		}
	}

	if writeErr == nil && upResp.StatusCode == http.StatusOK {
		succeeded = true
		totalTokens = extractTotalTokens(head, tail, isSSE, proto)
	}
}

func appendTail(tail, chunk []byte, maxCap int) []byte {
	if len(chunk) >= maxCap {
		return append(tail[:0], chunk[len(chunk)-maxCap:]...)
	}
	total := len(tail) + len(chunk)
	if total <= maxCap {
		return append(tail, chunk...)
	}
	drop := total - maxCap
	copy(tail, tail[drop:])
	tail = tail[:len(tail)-drop]
	return append(tail, chunk...)
}

type tokenProbe struct {
	TokensCached int `json:"tokens_cached"`
	Timings      *struct {
		CacheN     int `json:"cache_n"`
		PromptN    int `json:"prompt_n"`
		PredictedN int `json:"predicted_n"`
	} `json:"timings"`
	Usage *struct {
		PromptTokens             int `json:"prompt_tokens"`
		CompletionTokens         int `json:"completion_tokens"`
		TotalTokens              int `json:"total_tokens"`
		InputTokens              int `json:"input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		OutputTokens             int `json:"output_tokens"`
	} `json:"usage"`
	Message *struct {
		Usage *struct {
			InputTokens              int `json:"input_tokens"`
			CacheReadInputTokens     int `json:"cache_read_input_tokens"`
			CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
			OutputTokens             int `json:"output_tokens"`
		} `json:"usage"`
	} `json:"message"`
	Response *struct {
		Usage *struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	} `json:"response"`
}

func extractTotalTokens(head, tail []byte, isSSE bool, proto APIProtocol) int {
	if proto == ProtoAnthropicMessages {
		return extractAnthropicTokens(head, tail, isSSE)
	}
	return extractTotalTokensFromTail(tail, isSSE)
}

func extractAnthropicTokens(head, tail []byte, isSSE bool) int {
	if !isSSE {
		return parseTokenProbe(tail)
	}
	inputToks := 0
	outputToks := 0

	// Input usage appears in the opening `event: message_start` frame.
	for _, line := range bytes.Split(head, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if !bytes.HasPrefix(line, []byte("data:")) {
			continue
		}
		payload := bytes.TrimSpace(line[5:])
		var tp tokenProbe
		if err := json.Unmarshal(payload, &tp); err != nil {
			continue
		}
		if tp.Message != nil && tp.Message.Usage != nil {
			u := tp.Message.Usage
			in := u.InputTokens + u.CacheReadInputTokens + u.CacheCreationInputTokens
			if in > inputToks {
				inputToks = in
			}
			if u.OutputTokens > outputToks {
				outputToks = u.OutputTokens
			}
		}
	}

	// Final output usage (and possibly updated input usage) appears in `event: message_delta` near the tail.
	lines := bytes.Split(tail, []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		line := bytes.TrimSpace(lines[i])
		if !bytes.HasPrefix(line, []byte("data:")) {
			continue
		}
		payload := bytes.TrimSpace(line[5:])
		var tp tokenProbe
		if err := json.Unmarshal(payload, &tp); err != nil {
			continue
		}
		if tp.Response != nil && tp.Response.Usage != nil {
		if tp.Response.Usage.TotalTokens > 0 {
			return tp.Response.Usage.TotalTokens
		}
		if sum := tp.Response.Usage.InputTokens + tp.Response.Usage.OutputTokens; sum > 0 {
			return sum
		}
	}
	if tp.Usage != nil {
			in := tp.Usage.InputTokens + tp.Usage.CacheReadInputTokens + tp.Usage.CacheCreationInputTokens
			if in > inputToks {
				inputToks = in
			}
			if tp.Usage.OutputTokens > outputToks {
				outputToks = tp.Usage.OutputTokens
			}
			if outputToks > 0 {
				break
			}
		}
	}
	return inputToks + outputToks
}

func extractTotalTokensFromTail(tail []byte, isSSE bool) int {
	if len(tail) == 0 {
		return 0
	}
	if !isSSE {
		return parseTokenProbe(tail)
	}
	// Scan SSE lines backwards for the last valid JSON data frame containing timings/usage.
	lines := bytes.Split(tail, []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		line := bytes.TrimSpace(lines[i])
		if !bytes.HasPrefix(line, []byte("data:")) {
			continue
		}
		payload := bytes.TrimSpace(line[5:])
		if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
			continue
		}
		if n := parseTokenProbe(payload); n > 0 {
			return n
		}
	}
	return 0
}

func parseTokenProbe(data []byte) int {
	var tp tokenProbe
	if err := json.Unmarshal(data, &tp); err != nil {
		return 0
	}
	if tp.TokensCached > 0 {
		return tp.TokensCached
	}
	if tp.Timings != nil {
		sum := tp.Timings.CacheN + tp.Timings.PromptN + tp.Timings.PredictedN
		if sum > 0 {
			return sum
		}
	}
	if tp.Response != nil && tp.Response.Usage != nil {
		if tp.Response.Usage.TotalTokens > 0 {
			return tp.Response.Usage.TotalTokens
		}
		if sum := tp.Response.Usage.InputTokens + tp.Response.Usage.OutputTokens; sum > 0 {
			return sum
		}
	}
	if tp.Usage != nil {
		if tp.Usage.TotalTokens > 0 {
			return tp.Usage.TotalTokens
		}
		oaiSum := tp.Usage.PromptTokens + tp.Usage.CompletionTokens
		if oaiSum > 0 {
			return oaiSum
		}
		anthSum := tp.Usage.InputTokens + tp.Usage.CacheReadInputTokens + tp.Usage.CacheCreationInputTokens + tp.Usage.OutputTokens
		if anthSum > 0 {
			return anthSum
		}
	}
	return 0
}

func copyRequestHeaders(dst, src http.Header) {
	for k, vals := range src {
		lk := strings.ToLower(k)
		if lk == "host" || lk == "content-length" || lk == "connection" || lk == "transfer-encoding" || lk == "accept-encoding" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	for k, vals := range src {
		lk := strings.ToLower(k)
		if lk == "content-length" || lk == "connection" || lk == "transfer-encoding" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}
