# User Guide

## Command-line flags

| Flag | Default | Description |
|---|---|---|
| `-listen` | `0.0.0.0:8081` | HTTP listen address |
| `-upstream` | `http://127.0.0.1:8082` | Base URL of the upstream llama-server |
| `-cache-dir` | `./kv_cache` | Snapshot directory; must match llama-server's `--slot-save-path` |
| `-max-cache-gib` | `100.0` | NVMe disk budget for snapshots (GiB); LRU-evicts beyond it |
| `-min-save-tokens` | `4096` | Minimum cached tokens before a session is saved to NVMe |
| `-min-delta-tokens` | `2048` | Minimum newly added tokens since last save before re-saving |
| `-save-cooldown` | `20s` | Minimum interval between background saves of the same session |
| `-idle-save-delay` | `1500ms` | Idle wait after a response finishes before the background save fires |
| `-ram-cache-mib` | `8192` | Upstream llama-server `-cram` budget (MiB), used for L2 tracking |
| `-ram-safe-fraction` | `0.50` | Conservative fraction of the RAM cache assumed hot before falling back to NVMe |
| `-ram-skip-max-mib` | `512` | Snapshots larger than this always restore from NVMe instead of trusting L2 RAM |
| `-fingerprint-extra` | `""` | Extra string mixed into the config fingerprint (e.g. a template hash) |
| `-request-timeout` | `30m` | Maximum duration of a single inference request |
| `-slot-action-timeout` | `60s` | Timeout for `/slots` save/restore/erase calls |
| `-max-body-bytes` | `64 MiB` | Maximum request body size |
| `-trust-user-field` | `false` | Use the OpenAI JSON `user` field as an explicit session key |

## Endpoints

The proxy intercepts inference requests and passes everything else through to llama-server.

### Intercepted (inference)

- `POST /v1/chat/completions` (and `/chat/completions`) — OpenAI chat
- `POST /v1/responses` (and `/responses`) — OpenAI Responses
- `POST /v1/messages` (and `/messages`) — Anthropic Messages (Claude Code);
  `/v1/messages/count_tokens` passes through untouched
- `POST /completion` (and `/v1/completions`) — llama.cpp completion

### Observability

- `GET /_kvswap/stats` — config fingerprint, cache usage, hit counters, per-slot views
- `GET /_kvswap/snapshots` — list of saved snapshots with sizes and timestamps

### Pass-through

Everything else (`/health`, `/props`, `/slots`, `/v1/models`, `/models/sse`, …) is forwarded to
llama-server unchanged.

## Response headers

| Header | Meaning |
|---|---|
| `X-KVSwap-Tier` | Which tier served the request |
| `X-KVSwap-Slot` | Slot ID assigned by the scheduler |
| `X-KVSwap-Restore-Ms` | NVMe restore duration (ms), present when a restore happened |
| `X-KVSwap-Save-Ms` | Synchronous save duration (ms), present when a pre-switch save happened |

Tier values:

- `l1_gpu` — the session's KV was already in GPU VRAM; passed through, 0 disk I/O.
- `l2_ram` — served from the host-RAM (L2) cache.
- `l3_nvme` — restored from an NVMe snapshot.
- `cold` — no cache found; full prefill.
- `bypass` — the request carried `cache_prompt=false`; no caching applied.

## Session identification

The proxy needs to know which conversation a request belongs to. In order of precedence:

1. **Explicit headers:** `X-Session-Id`, `X-Conversation-Id`, `X-Thread-Id`.
2. **Body fields:** `session_id`, or `metadata.session_id` / `metadata.conversation_id`.
3. **`user` field** (only when `-trust-user-field` is set).
4. **Automatic prefix matching** (when none of the above is present): a rolling SHA-256 prefix
   chain.
   - For chat / messages: `tools` + leading `system` messages form the shallowest hash (shared
     across agents), then one cumulative hash per message.
   - For `/completion`: 4 KiB chunks of the prompt, plus a full-prompt hash.
   - Anthropic's volatile `cache_control` metadata is stripped before hashing, so identical
     messages hash identically across turns.

This lets the proxy distinguish a main agent from its sub-agents (which share the system/tool
prefix but diverge per message) while still reusing the common prefix — all without the client
sending any session ID.

## Cache lifecycle

- **Save triggers:** a session is saved to NVMe once it has at least `-min-save-tokens` cached
  tokens and has grown by at least `-min-delta-tokens` since the last save, subject to
  `-save-cooldown`. Saves run in the background (`-idle-save-delay` after the response) so they
  never block the user's next request.
- **Invalidation:** snapshots are tagged with a config fingerprint (model path, slot count,
  context size, build info, chat template). If any of these change, old snapshots are ignored.
- **Eviction:** when total snapshot bytes exceed `-max-cache-gib`, the least-recently-used
  snapshots are evicted. Snapshots pinned to an active slot are never evicted.
- **Restart recovery:** if llama-server restarts, the proxy detects it (via an `id_task` reset),
  clears L1/L2 state, and restores the first post-restart request from NVMe.