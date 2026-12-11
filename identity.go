package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"
)

type APIProtocol int

const (
	ProtoCompletion APIProtocol = iota
	ProtoOpenAIChat
	ProtoOpenAIResponses
	ProtoAnthropicMessages
)

// RequestIdentity captures explicit session ID (if provided) and a rolling
// chain of prefix hashes from shallowest (system+tools / first 4KB) to deepest.
type RequestIdentity struct {
	ExplicitSessionID string
	PrefixHashes      []string // ordered shallow -> deep
	CachePromptFalse  bool
	Protocol          APIProtocol
	EstimatedChars    int
	RawTopLevel       map[string]json.RawMessage
}

type chatMessageRaw struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	Name       string          `json:"name,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
}

// ExtractIdentity parses only top-level fields and builds rolling SHA-256 prefix
// hashes in a single pass so matching works both with explicit session IDs and
// zero-modification OpenAI/Anthropic clients (including Claude Code).
func ExtractIdentity(r *http.Request, body []byte, proto APIProtocol, trustUser bool) (*RequestIdentity, error) {
	top := make(map[string]json.RawMessage, 16)
	if err := json.Unmarshal(body, &top); err != nil {
		return nil, err
	}

	id := &RequestIdentity{
		Protocol:    proto,
		RawTopLevel: top,
	}

	// Respect explicit cache_prompt=false
	if raw, ok := top["cache_prompt"]; ok {
		var cp bool
		if err := json.Unmarshal(raw, &cp); err == nil && !cp {
			id.CachePromptFalse = true
		}
	}

	// Explicit session ID: headers take highest precedence, then JSON body fields
	for _, hdr := range []string{"X-Session-Id", "X-Conversation-Id", "X-Thread-Id"} {
		if v := strings.TrimSpace(r.Header.Get(hdr)); v != "" {
			id.ExplicitSessionID = sanitizeSessionKey(v)
			break
		}
	}
	if id.ExplicitSessionID == "" {
		if raw, ok := top["session_id"]; ok {
			var s string
			if err := json.Unmarshal(raw, &s); err == nil && strings.TrimSpace(s) != "" {
				id.ExplicitSessionID = sanitizeSessionKey(s)
			}
		}
	}
	if id.ExplicitSessionID == "" {
		if raw, ok := top["metadata"]; ok {
			var meta struct {
				SessionID      string `json:"session_id"`
				ConversationID string `json:"conversation_id"`
			}
			if err := json.Unmarshal(raw, &meta); err == nil {
				if v := strings.TrimSpace(meta.SessionID); v != "" {
					id.ExplicitSessionID = sanitizeSessionKey(v)
				} else if v := strings.TrimSpace(meta.ConversationID); v != "" {
					id.ExplicitSessionID = sanitizeSessionKey(v)
				}
			}
		}
	}
	if id.ExplicitSessionID == "" && trustUser {
		if raw, ok := top["user"]; ok {
			var u string
			if err := json.Unmarshal(raw, &u); err == nil && strings.TrimSpace(u) != "" {
				id.ExplicitSessionID = sanitizeSessionKey("user:" + u)
			}
		}
	}

	switch proto {
	case ProtoOpenAIChat:
		id.PrefixHashes, id.EstimatedChars = buildChatPrefixHashes(top)
	case ProtoOpenAIResponses:
		id.PrefixHashes, id.EstimatedChars = buildResponsesPrefixHashes(top)
	case ProtoAnthropicMessages:
		id.PrefixHashes, id.EstimatedChars = buildAnthropicPrefixHashes(top)
	default:
		id.PrefixHashes, id.EstimatedChars = buildCompletionPrefixHashes(top)
	}

	return id, nil
}

func sanitizeSessionKey(s string) string {
	s = strings.TrimSpace(s)
	if len(s) > 128 {
		sum := sha256.Sum256([]byte(s))
		return "h_" + hex.EncodeToString(sum[:12])
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

// buildChatPrefixHashes constructs a rolling SHA-256 prefix chain:
// - H[0]: tools + leading system/developer messages (shared prefix across agents)
// - H[k]: cumulative hash after each subsequent message in messages[]
// Using canonical message fields ensures byte-stable hashing without re-decoding text.
func buildChatPrefixHashes(top map[string]json.RawMessage) ([]string, int) {
	rawMsgs, ok := top["messages"]
	if !ok {
		return nil, 0
	}
	var msgs []chatMessageRaw
	if err := json.Unmarshal(rawMsgs, &msgs); err != nil || len(msgs) == 0 {
		return nil, 0
	}

	h := sha256.New()
	totalChars := 0
	hashes := make([]string, 0, len(msgs)+1)

	// Mix tools / tool_choice first because llama.cpp jinja templates render tools inside the system prompt header.
	if rawTools, ok := top["tools"]; ok && len(rawTools) > 0 && string(rawTools) != "null" {
		h.Write([]byte("tools:"))
		h.Write(rawTools)
		h.Write([]byte{0})
		totalChars += len(rawTools)
	}

	// Group leading system/developer messages into H[0] (the shared system prefix).
	idx := 0
	hasSystem := false
	for idx < len(msgs) && (msgs[idx].Role == "system" || msgs[idx].Role == "developer") {
		hasSystem = true
		writeMessageHash(h, &msgs[idx])
		totalChars += len(msgs[idx].Content)
		idx++
	}
	if hasSystem || (top["tools"] != nil && len(top["tools"]) > 0) {
		hashes = append(hashes, "c0:"+digestPrefix(h))
	}

	// Emit one cumulative prefix hash per subsequent message.
	// To bound index fan-out on huge 200-turn chats, we always record the first 8 turns
	// and then every turn after (still O(N) tiny 16-byte strings).
	for ; idx < len(msgs); idx++ {
		writeMessageHash(h, &msgs[idx])
		totalChars += len(msgs[idx].Content) + len(msgs[idx].ToolCalls)
		hashes = append(hashes, "cm:"+digestPrefix(h))
	}

	return hashes, totalChars
}

func writeMessageHash(h interface{ Write([]byte) (int, error) }, m *chatMessageRaw) {
	h.Write([]byte(m.Role))
	h.Write([]byte{0})
	if m.Name != "" {
		h.Write([]byte(m.Name))
		h.Write([]byte{0})
	}
	if m.ToolCallID != "" {
		h.Write([]byte(m.ToolCallID))
		h.Write([]byte{0})
	}
	h.Write(m.Content)
	h.Write([]byte{0})
	if len(m.ToolCalls) > 0 {
		h.Write(m.ToolCalls)
		h.Write([]byte{0})
	}
}

// buildCompletionPrefixHashes hashes raw /completion prompts at 4 KiB chunk boundaries
// plus the full prompt digest in a single streaming SHA-256 pass.
func buildCompletionPrefixHashes(top map[string]json.RawMessage) ([]string, int) {
	rawPrompt, ok := top["prompt"]
	if !ok {
		return nil, 0
	}
	var prompt string
	if err := json.Unmarshal(rawPrompt, &prompt); err != nil {
		// Fallback for array prompts: hash raw JSON bytes in chunks.
		prompt = string(rawPrompt)
	}
	n := len(prompt)
	if n == 0 {
		return nil, 0
	}

	const chunkBytes = 4096
	hashes := make([]string, 0, n/chunkBytes+2)
	h := sha256.New()

	for off := 0; off < n; off += chunkBytes {
		end := off + chunkBytes
		if end > n {
			end = n
		}
		h.Write([]byte(prompt[off:end]))
		if end%chunkBytes == 0 {
			hashes = append(hashes, "p4k:"+digestPrefix(h))
		}
	}
	// Always include the full prompt hash as the deepest entry.
	hashes = append(hashes, "pfull:"+digestPrefix(h))
	return hashes, n
}

// buildResponsesPrefixHashes constructs a rolling SHA-256 prefix chain for
// OpenAI POST /v1/responses (instructions + tools + input string or items array).
func buildResponsesPrefixHashes(top map[string]json.RawMessage) ([]string, int) {
	h := sha256.New()
	totalChars := 0
	hashes := make([]string, 0, 16)

	hasHeader := false
	if rawTools, ok := top["tools"]; ok && len(rawTools) > 0 && string(rawTools) != "null" {
		canon := stripCacheControl(rawTools)
		h.Write([]byte("rtools:"))
		h.Write(canon)
		h.Write([]byte{0})
		totalChars += len(canon)
		hasHeader = true
	}
	if rawInst, ok := top["instructions"]; ok && len(rawInst) > 0 && string(rawInst) != "null" {
		canon := stripCacheControl(rawInst)
		h.Write([]byte("rinst:"))
		h.Write(canon)
		h.Write([]byte{0})
		totalChars += len(canon)
		hasHeader = true
	}
	if hasHeader {
		hashes = append(hashes, "r0:"+digestPrefix(h))
	}

	rawInput, ok := top["input"]
	if !ok || len(rawInput) == 0 || string(rawInput) == "null" {
		return hashes, totalChars
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawInput, &items); err == nil && len(items) > 0 {
		for _, item := range items {
			canon := stripCacheControl(item)
			h.Write([]byte("ritem:"))
			h.Write(canon)
			h.Write([]byte{0})
			totalChars += len(canon)
			hashes = append(hashes, "rm:"+digestPrefix(h))
		}
		return hashes, totalChars
	}
	// String input fallback
	canon := stripCacheControl(rawInput)
	h.Write([]byte("rstr:"))
	h.Write(canon)
	h.Write([]byte{0})
	totalChars += len(canon)
	hashes = append(hashes, "rm:"+digestPrefix(h))
	return hashes, totalChars
}

// buildAnthropicPrefixHashes constructs a rolling SHA-256 prefix chain for
// Anthropic POST /v1/messages (Claude Code):
// - a0:<hash>: canonical tools + system (with volatile cache_control stripped)
// - am:<hash>: cumulative hash after each message (with volatile cache_control stripped)
func buildAnthropicPrefixHashes(top map[string]json.RawMessage) ([]string, int) {
	rawMsgs, ok := top["messages"]
	if !ok {
		return nil, 0
	}
	var msgs []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(rawMsgs, &msgs); err != nil || len(msgs) == 0 {
		return nil, 0
	}

	h := sha256.New()
	totalChars := 0
	hashes := make([]string, 0, len(msgs)+1)

	hasHeader := false
	if rawTools, ok := top["tools"]; ok && len(rawTools) > 0 && string(rawTools) != "null" {
		canon := stripCacheControl(rawTools)
		h.Write([]byte("atools:"))
		h.Write(canon)
		h.Write([]byte{0})
		totalChars += len(canon)
		hasHeader = true
	}
	if rawSys, ok := top["system"]; ok && len(rawSys) > 0 && string(rawSys) != "null" {
		canon := stripCacheControl(rawSys)
		h.Write([]byte("asys:"))
		h.Write(canon)
		h.Write([]byte{0})
		totalChars += len(canon)
		hasHeader = true
	}
	if hasHeader {
		hashes = append(hashes, "a0:"+digestPrefix(h))
	}

	for i := range msgs {
		canonContent := stripCacheControl(msgs[i].Content)
		h.Write([]byte(msgs[i].Role))
		h.Write([]byte{0})
		h.Write(canonContent)
		h.Write([]byte{0})
		totalChars += len(canonContent)
		hashes = append(hashes, "am:"+digestPrefix(h))
	}

	return hashes, totalChars
}

// canonicalizeAnthropic strips Anthropic's volatile "cache_control" metadata
// and normalizes JSON key ordering/whitespace so identical messages always
// produce identical hashes across turns.
func stripCacheControl(raw json.RawMessage) []byte {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return raw
	}
	removeCacheControlInPlace(v)
	out, err := json.Marshal(v)
	if err != nil {
		return raw
	}
	return out
}

func removeCacheControlInPlace(v any) {
	switch x := v.(type) {
	case map[string]any:
		delete(x, "cache_control")
		for _, child := range x {
			removeCacheControlInPlace(child)
		}
	case []any:
		for _, child := range x {
			removeCacheControlInPlace(child)
		}
	}
}

func digestPrefix(h interface{ Sum([]byte) []byte }) string {
	var buf [sha256.Size]byte
	sum := h.Sum(buf[:0])
	// 128-bit truncated SHA-256 (32 hex chars): negligible collision risk, compact index.
	return hex.EncodeToString(sum[:16])
}
