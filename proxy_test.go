package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestExtractIdentityChatRollingPrefixes(t *testing.T) {
	bodyA1 := `{"model":"qwen4","tools":[{"type":"function","function":{"name":"read"}}],"messages":[{"role":"system","content":"shared big system prompt"},{"role":"user","content":"hello A"}]}`
	bodyA2 := `{"model":"qwen4","tools":[{"type":"function","function":{"name":"read"}}],"messages":[{"role":"system","content":"shared big system prompt"},{"role":"user","content":"hello A"},{"role":"assistant","content":"hi A"},{"role":"user","content":"follow up A"}]}`
	bodyB1 := `{"model":"qwen4","tools":[{"type":"function","function":{"name":"read"}}],"messages":[{"role":"system","content":"shared big system prompt"},{"role":"user","content":"hello B"}]}`

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	idA1, err := ExtractIdentity(req, []byte(bodyA1), ProtoOpenAIChat, false)
	if err != nil {
		t.Fatalf("idA1: %v", err)
	}
	idA2, err := ExtractIdentity(req, []byte(bodyA2), ProtoOpenAIChat, false)
	if err != nil {
		t.Fatalf("idA2: %v", err)
	}
	idB1, err := ExtractIdentity(req, []byte(bodyB1), ProtoOpenAIChat, false)
	if err != nil {
		t.Fatalf("idB1: %v", err)
	}

	if len(idA1.PrefixHashes) != 2 || len(idA2.PrefixHashes) != 4 || len(idB1.PrefixHashes) != 2 {
		t.Fatalf("unexpected prefix lengths: A1=%d A2=%d B1=%d", len(idA1.PrefixHashes), len(idA2.PrefixHashes), len(idB1.PrefixHashes))
	}
	// Shared system+tools prefix must match across A and B.
	if idA1.PrefixHashes[0] != idB1.PrefixHashes[0] {
		t.Fatalf("expected shared system+tools hash match")
	}
	// Turn 1 of A must match turn 1 inside A2, and NOT match B1.
	if idA1.PrefixHashes[1] != idA2.PrefixHashes[1] {
		t.Fatalf("expected A1 turn 1 to match A2 prefix")
	}
	if idA1.PrefixHashes[1] == idB1.PrefixHashes[1] {
		t.Fatalf("expected A1 and B1 turn 1 hashes to differ")
	}
}

func TestStoreLongestPrefixAndLRUEviction(t *testing.T) {
	dir := t.TempDir()
	store, err := NewSnapshotStore(dir, 2500, "fp12345678")
	if err != nil {
		t.Fatalf("new store: %v", err)
	}

	writeSnap := func(id, skey string, prefixes []string, tokens int, size int) {
		t.Helper()
		lid, fname, ver := store.AllocateFilename(id)
		data := bytes.Repeat([]byte{'x'}, size)
		if err := os.WriteFile(filepath.Join(dir, fname), data, 0o644); err != nil {
			t.Fatalf("write file: %v", err)
		}
		_, err := store.CommitSave(&Snapshot{
			ID:           lid,
			SessionKey:   skey,
			PrefixHashes: prefixes,
			Filename:     fname,
			Tokens:       tokens,
			Bytes:        int64(size),
			Version:      ver,
		}, nil)
		if err != nil {
			t.Fatalf("commit: %v", err)
		}
		time.Sleep(5 * time.Millisecond)
	}

	writeSnap("s1", "", []string{"c0:sys", "cm:a1"}, 15000, 1000)
	writeSnap("s2", "", []string{"c0:sys", "cm:b1"}, 16000, 1000)

	// Query matching A's deeper prefix should pick s1 over s2 even though s2 has more tokens.
	m := store.FindBestMatch("", []string{"c0:sys", "cm:a1", "cm:a2"})
	if m == nil || m.Snapshot.ID != "s1" || m.MatchDepth != 2 {
		t.Fatalf("expected s1 depth 2, got %+v", m)
	}

	// Adding s3 (1000 bytes) pushes total to 3000 > 2500 -> should evict oldest (s1).
	writeSnap("s3", "explicit-c", []string{"c0:sys", "cm:c1"}, 12000, 1000)
	snaps, total := store.List()
	if len(snaps) != 2 || total != 2000 {
		t.Fatalf("expected 2 snaps (2000 bytes), got %d (%d bytes)", len(snaps), total)
	}
}

func TestProxyAlternatingSessionsAndRestartRestore(t *testing.T) {
	cacheDir := t.TempDir()

	var mu sync.Mutex
	var savedFiles []string
	var restoredFiles []string
	var idTask int64 = 1
	slotTokens := 0

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case r.URL.Path == "/slots" && r.Method == http.MethodGet:
			mu.Lock()
			tID := idTask
			toks := slotTokens
			mu.Unlock()
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{"id": 0, "id_task": tID, "is_processing": false, "n_prompt_tokens": toks, "n_ctx": 229376},
			})
		case strings.HasPrefix(r.URL.Path, "/slots/0"):
			action := r.URL.Query().Get("action")
			var payload struct {
				Filename string `json:"filename"`
			}
			_ = json.NewDecoder(r.Body).Decode(&payload)
			full := filepath.Join(cacheDir, payload.Filename)
			if action == "save" {
				data := bytes.Repeat([]byte("KV"), 2048)
				_ = os.WriteFile(full, data, 0o644)
				mu.Lock()
				savedFiles = append(savedFiles, payload.Filename)
				toks := slotTokens
				mu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id_slot":   0,
					"filename":  payload.Filename,
					"n_saved":   toks,
					"n_written": len(data),
					"timings":   map[string]any{"save_ms": 5.0},
				})
			} else if action == "restore" {
				st, err := os.Stat(full)
				if err != nil {
					http.Error(w, "missing", http.StatusNotFound)
					return
				}
				mu.Lock()
				restoredFiles = append(restoredFiles, payload.Filename)
				mu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id_slot":    0,
					"filename":   payload.Filename,
					"n_restored": 15000,
					"n_read":     st.Size(),
					"timings":    map[string]any{"restore_ms": 4.0},
				})
			}
		case r.URL.Path == "/v1/chat/completions":
			var reqBody map[string]any
			_ = json.NewDecoder(r.Body).Decode(&reqBody)
			if reqBody["id_slot"] == nil {
				t.Errorf("expected id_slot injected")
			}
			mu.Lock()
			idTask++
			slotTokens = 15000
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			flusher := w.(http.Flusher)
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
			flusher.Flush()
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"cache_n\":14900,\"prompt_n\":100,\"predicted_n\":10}}\n\n")
			flusher.Flush()
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
		}
	}))
	defer upstream.Close()

	cfg := Config{
		UpstreamURL:       upstream.URL,
		CacheDir:          cacheDir,
		MaxCacheGiB:       1,
		MinSaveTokens:     4096,
		MinDeltaTokens:    1000,
		SaveCooldown:      0,
		IdleSaveDelay:     10 * time.Second, // keep deterministic: test synchronous pre-switch save
		RAMCacheMiB:       0,                // disable RAM L2 so switching always tests NVMe L3
		RAMSafeFraction:   0,
		RequestTimeout:    30 * time.Second,
		SlotActionTimeout: 10 * time.Second,
		MaxBodyBytes:      10 * 1024 * 1024,
	}

	u, _ := url.Parse(upstream.URL)
	client := upstream.Client()
	store, err := NewSnapshotStore(cacheDir, cfg.MaxCacheBytes(), "testfp0001")
	if err != nil {
		t.Fatalf("store: %v", err)
	}
	sched := NewSlotScheduler(cfg, store, client, 1)
	proxy := NewProxyServer(cfg, u, client, sched, store, "testfp0001")
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	call := func(body string, sid string) string {
		t.Helper()
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		if sid != "" {
			req.Header.Set("X-Session-Id", sid)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("call: %v", err)
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d", resp.StatusCode)
		}
		return resp.Header.Get("X-KVSwap-Tier")
	}

	msgA1 := `{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"A1"}],"stream":true}`
	msgA2 := `{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"A1"},{"role":"assistant","content":"ok"},{"role":"user","content":"A2"}],"stream":true}`
	msgB1 := `{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"B1"}],"stream":true}`

	// 1. A1 -> cold
	if tier := call(msgA1, ""); tier != "cold" {
		t.Fatalf("step1 expected cold, got %s", tier)
	}
	// 2. A2 -> L1 GPU hit
	if tier := call(msgA2, ""); tier != "l1_gpu" {
		t.Fatalf("step2 expected l1_gpu, got %s", tier)
	}
	// 3. B1 -> different session -> saves A, runs B cold (reusing shared sys on GPU)
	if tier := call(msgB1, ""); tier != "cold" {
		t.Fatalf("step3 expected cold, got %s", tier)
	}
	// 4. Back to A2 -> must restore A from NVMe L3 (and save B first!)
	if tier := call(msgA2, ""); tier != "l3_nvme" {
		t.Fatalf("step4 expected l3_nvme, got %s", tier)
	}
	// 5. Simulate upstream restart (id_task drops to 0, slotTokens=0) -> next A2 must detect restart and restore from NVMe L3!
	mu.Lock()
	idTask = 0
	slotTokens = 0
	mu.Unlock()
	if tier := call(msgA2, ""); tier != "l3_nvme" {
		t.Fatalf("step5 after restart expected l3_nvme, got %s", tier)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(savedFiles) < 2 || len(restoredFiles) != 2 {
		t.Fatalf("expected >=2 saves and 2 restores, got saves=%v restores=%v", savedFiles, restoredFiles)
	}
}

func TestExtractIdentityAnthropicCacheControlStripping(t *testing.T) {
	// Turn 1: cache_control is on messages[0] and system[0].
	turn1 := `{
		"model": "qwen4",
		"tools": [{"name": "Bash", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}],
		"system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "Analyze go-zero", "cache_control": {"type": "ephemeral"}}]}
		]
	}`
	// Turn 2: Claude Code removes cache_control from messages[0] and puts it on messages[2].
	turn2 := `{
		"model": "qwen4",
		"tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
		"system": [{"type": "text", "text": "You are Claude Code."}],
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "Analyze go-zero"}]},
			{"role": "assistant", "content": [{"type": "text", "text": "Checking files..."}]},
			{"role": "user", "content": [{"type": "text", "text": "Continue", "cache_control": {"type": "ephemeral"}}]}
		]
	}`
	// Subagent: same tools+system, different first user message.
	sub1 := `{
		"model": "qwen4",
		"tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
		"system": [{"type": "text", "text": "You are Claude Code."}],
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "Inspect rest/ module"}]}
		]
	}`

	req := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	id1, err := ExtractIdentity(req, []byte(turn1), ProtoAnthropicMessages, false)
	if err != nil {
		t.Fatalf("turn1: %v", err)
	}
	id2, err := ExtractIdentity(req, []byte(turn2), ProtoAnthropicMessages, false)
	if err != nil {
		t.Fatalf("turn2: %v", err)
	}
	idSub, err := ExtractIdentity(req, []byte(sub1), ProtoAnthropicMessages, false)
	if err != nil {
		t.Fatalf("sub1: %v", err)
	}

	if id1.PrefixHashes[0] != id2.PrefixHashes[0] || id1.PrefixHashes[0] != idSub.PrefixHashes[0] {
		t.Fatalf("expected shared Anthropic system+tools prefix match across all turns/subagents")
	}
	if id1.PrefixHashes[1] != id2.PrefixHashes[1] {
		t.Fatalf("expected turn1 message[0] hash to match turn2 message[0] after stripping moving cache_control")
	}
	if id1.PrefixHashes[1] == idSub.PrefixHashes[1] {
		t.Fatalf("expected main agent and subagent message[0] hashes to differ")
	}
}

func TestProxyAnthropicMessagesRoundTrip(t *testing.T) {
	cacheDir := t.TempDir()
	var mu sync.Mutex
	var savedFiles, restoredFiles []string
	var idTask int64 = 1
	slotTokens := 0

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/health":
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case r.URL.Path == "/slots" && r.Method == http.MethodGet:
			mu.Lock()
			tID, toks := idTask, slotTokens
			mu.Unlock()
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{"id": 0, "id_task": tID, "is_processing": false, "n_prompt_tokens": toks, "n_ctx": 229376},
			})
		case strings.HasPrefix(r.URL.Path, "/slots/0"):
			action := r.URL.Query().Get("action")
			var payload struct{ Filename string `json:"filename"` }
			_ = json.NewDecoder(r.Body).Decode(&payload)
			full := filepath.Join(cacheDir, payload.Filename)
			if action == "save" {
				data := bytes.Repeat([]byte("AKV"), 1024)
				_ = os.WriteFile(full, data, 0o644)
				mu.Lock()
				savedFiles = append(savedFiles, payload.Filename)
				toks := slotTokens
				mu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id_slot": 0, "filename": payload.Filename, "n_saved": toks, "n_written": len(data),
				})
			} else if action == "restore" {
				st, err := os.Stat(full)
				if err != nil {
					http.Error(w, "missing", http.StatusNotFound)
					return
				}
				mu.Lock()
				restoredFiles = append(restoredFiles, payload.Filename)
				mu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id_slot": 0, "filename": payload.Filename, "n_restored": 45000, "n_read": st.Size(),
				})
			}
		case r.URL.Path == "/v1/messages/count_tokens":
			_, _ = w.Write([]byte(`{"input_tokens":123}`))
		case r.URL.Path == "/v1/messages":
			raw, _ := io.ReadAll(r.Body)
			if bytes.Contains(raw, []byte(`"id_slot"`)) {
				t.Errorf("single-slot Anthropic request body should remain verbatim without id_slot injection")
			}
			mu.Lock()
			idTask++
			slotTokens = 45200
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			fl := w.(http.Flusher)
			_, _ = fmt.Fprint(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1000,\"cache_read_input_tokens\":44000,\"output_tokens\":0}}}\n\n")
			fl.Flush()
			_, _ = fmt.Fprint(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"done\"}}\n\n")
			fl.Flush()
			_, _ = fmt.Fprint(w, "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":200}}\n\n")
			fl.Flush()
		}
	}))
	defer upstream.Close()

	cfg := Config{
		UpstreamURL:       upstream.URL,
		CacheDir:          cacheDir,
		MaxCacheGiB:       1,
		MinSaveTokens:     4096,
		MinDeltaTokens:    1000,
		IdleSaveDelay:     10 * time.Second,
		RAMCacheMiB:       0,
		RequestTimeout:    30 * time.Second,
		SlotActionTimeout: 10 * time.Second,
		MaxBodyBytes:      10 * 1024 * 1024,
	}
	u, _ := url.Parse(upstream.URL)
	client := upstream.Client()
	store, _ := NewSnapshotStore(cacheDir, cfg.MaxCacheBytes(), "anthfp01")
	sched := NewSlotScheduler(cfg, store, client, 1)
	srv := httptest.NewServer(NewProxyServer(cfg, u, client, sched, store, "anthfp01"))
	defer srv.Close()

	postAnth := func(path, body string) string {
		t.Helper()
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("post %s: %v", path, err)
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d", resp.StatusCode)
		}
		return resp.Header.Get("X-KVSwap-Tier")
	}

	// count_tokens must passthrough untouched (no X-KVSwap-Tier header).
	if tier := postAnth("/v1/messages/count_tokens", `{"messages":[]}`); tier != "" {
		t.Fatalf("expected count_tokens passthrough, got tier=%q", tier)
	}

	mA1 := `{"system":"claude","messages":[{"role":"user","content":[{"type":"text","text":"Main A","cache_control":{"type":"ephemeral"}}]}],"stream":true}`
	mA2 := `{"system":"claude","messages":[{"role":"user","content":[{"type":"text","text":"Main A"}]},{"role":"assistant","content":"done"},{"role":"user","content":[{"type":"text","text":"Next A","cache_control":{"type":"ephemeral"}}]}],"stream":true}`
	mB1 := `{"system":"claude","messages":[{"role":"user","content":[{"type":"text","text":"Sub B"}]}],"stream":true}`

	if tier := postAnth("/v1/messages", mA1); tier != "cold" {
		t.Fatalf("mA1 expected cold, got %s", tier)
	}
	if tier := postAnth("/v1/messages", mA2); tier != "l1_gpu" {
		t.Fatalf("mA2 expected l1_gpu, got %s", tier)
	}
	if tier := postAnth("/v1/messages", mB1); tier != "cold" {
		t.Fatalf("mB1 expected cold, got %s", tier)
	}
	if tier := postAnth("/v1/messages", mA2); tier != "l3_nvme" {
		t.Fatalf("mA2 switch-back expected l3_nvme, got %s", tier)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(savedFiles) < 2 || len(restoredFiles) != 1 {
		t.Fatalf("expected >=2 saves and 1 restore, got saves=%v restores=%v", savedFiles, restoredFiles)
	}
}

func TestClaudeCodeEphemeralLastMessageLineageDedup(t *testing.T) {
	// Simulates real Claude Code behavior observed in production:
	// Turn 1 has 3 hashes [a0:sys, am:u1, am:u2_with_reminder].
	// Turn 2 mutates/strips the reminder from u2 and appends assistant+u3 -> matches indices 0,1 (depth=2 == 3-1).
	// Subagent only shares a0:sys (depth=1 < 2) -> must NOT match as same session.
	sl := newSlotState(0)
	sl.activeLogicalID = "main123"
	sl.activePrefixHash = []string{"a0:sys", "am:u1", "am:u2_with_reminder"}

	turn2 := &RequestIdentity{
		PrefixHashes: []string{"a0:sys", "am:u1", "am:u2_cleaned", "am:a2", "am:u3"},
	}
	depth, same := matchGPUDepth(sl, turn2)
	if !same || depth != 2 {
		t.Fatalf("expected turn2 sameSession=true depth=2, got same=%v depth=%d", same, depth)
	}

	subagent := &RequestIdentity{
		PrefixHashes: []string{"a0:sys", "am:sub_u1", "am:sub_u2"},
	}
	subDepth, subSame := matchGPUDepth(sl, subagent)
	if subSame || subDepth != 1 {
		t.Fatalf("expected subagent sameSession=false depth=1, got same=%v depth=%d", subSame, subDepth)
	}

	snap := &Snapshot{ID: "main123", PrefixHashes: sl.activePrefixHash}
	if !isSameLineage(&MatchResult{Snapshot: snap, MatchDepth: 2}) {
		t.Fatalf("expected MatchDepth 2 on 3-hash snapshot to keep same lineage and supersede v1->v2")
	}
	if isSameLineage(&MatchResult{Snapshot: snap, MatchDepth: 1}) {
		t.Fatalf("expected MatchDepth 1 (shared system prompt only) to NOT overwrite main snapshot")
	}
}
