# kvswap-proxy

A high-performance, zero-dependency KV-cache reverse proxy for [llama-server](https://github.com/ggml-org/llama.cpp).

It sits between your client and `llama-server` and automatically persists and restores each
conversation's KV cache across three storage tiers — **GPU VRAM**, **host RAM**, and **NVMe SSD** —
so multi-turn conversations and agent workloads never pay the cost of re-prefilling a long context
from scratch.

Pure Go standard library. **No third-party dependencies.** Single static binary.

## Why

`llama-server` keeps a conversation's KV cache in GPU VRAM (and optionally host RAM via `-cram`).
When that conversation is evicted, the server restarts, or another session takes over the slot, the
next request must re-prefill the entire context — which can take **minutes** for long contexts.

`kvswap-proxy` removes that cost:

- It saves each session's KV cache (including hybrid checkpoints and MTP draft state) to NVMe.
- When the session comes back, it restores from NVMe in **~0.3–0.6 s** instead of re-prefilling
  (100+ s for large contexts).
- It routes consecutive requests for the same session to the slot that already holds the cache —
  zero disk I/O.

**No client changes required.** It works with any OpenAI-compatible or Anthropic-compatible client,
including Claude Code.

## Features

- **Three-tier cache scheduling**
  - **L1 — GPU VRAM:** consecutive requests for the same session pass straight through, 0 disk I/O.
  - **L2 — host RAM** (`-cram`): conservatively mirrors `llama-server`'s in-process RAM cache
    (default 50% safe watermark); hot sessions hit in memory.
  - **L3 — NVMe SSD** (`--slot-save-path`): after eviction or a backend restart, the full KV cache +
    hybrid checkpoints + MTP draft state are restored from disk automatically.
- **Zero-modification client auto-detection** (OpenAI + Anthropic / Claude Code)
  - Intercepts `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/responses`,
    `POST /completion` (and their non-`/v1` aliases).
  - Reads an explicit session ID from `X-Session-Id` / `X-Conversation-Id` / `X-Thread-Id` headers,
    or `session_id` / `metadata.session_id` body fields.
  - With no explicit ID, it strips Anthropic's volatile `cache_control` metadata and performs
    **longest-prefix matching** with a single-pass rolling SHA-256 prefix chain — distinguishing a
    main agent from its sub-agents while still sharing the common system/tool prefix.
- **Performance-first design**
  - SSE streaming via `sync.Pool` buffers + per-chunk flush; zero full-response buffering.
  - **Background idle auto-save:** after a response finishes, the snapshot is written asynchronously
    without slowing the user's next request.
  - **Atomic commit + config fingerprint + LRU quota:** verifies `n_written == actual file size`;
    auto-invalidates stale snapshots when the model / parameters / chat template change; evicts the
    oldest snapshots beyond the disk quota.
  - **Automatic backend-restart detection:** notices an upstream `id_task` reset, clears L1/L2, and
    restores the first post-restart request from NVMe.

## Quick start

```bash
# Build (static, no cgo)
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o kvswap-proxy .

# Run: llama-server on :8082, proxy on :8081
./kvswap-proxy \
  -listen 0.0.0.0:8081 \
  -upstream http://127.0.0.1:8082 \
  -cache-dir /path/to/kv_cache \
  -max-cache-gib 100
```

Then point your client at `http://<host>:8081` instead of the `llama-server` port.

> `-cache-dir` **must** be the same directory as `llama-server`'s `--slot-save-path`.

See [docs/installation.md](docs/installation.md) for the full setup (including a systemd template)
and [docs/user-guide.md](docs/user-guide.md) for every flag and observability endpoint.

## How it works

```
            ┌────────────────────────── kvswap-proxy ──────────────────────────┐
client ───▶ │  session identity ──▶ slot scheduler ──▶ reverse proxy ──▶        │ ───▶ llama-server
            │   (header / prefix)      (L1/L2/L3)        (SSE streaming) │      │       (:8082)
            └───────────────┬──────────────────────────────┬─────────────┘      │
                            │                              │                    │
                     L1 GPU VRAM                    L3 NVMe SSD                │
                     L2 host RAM (-cram)         (--slot-save-path)            │
```

For every request the proxy:

1. **Identifies the session** — explicit ID if provided, otherwise a rolling SHA-256 prefix chain
   over `tools + system` and each message (or 4 KiB chunks for `/completion`).
2. **Picks the best slot** — the one whose GPU state already matches the session most deeply.
3. **Chooses a tier** — GPU hit (pass-through) → RAM hit → NVMe restore → cold prefill. Before
   overwriting a slot that holds a *different* dirty session, it saves that session out first.
4. **Streams the response** back chunk-by-chunk, then arms a background idle save if the session
   grew past the configured thresholds.

Every inference response carries observability headers (`X-KVSwap-Tier`, `X-KVSwap-Slot`,
`X-KVSwap-Restore-Ms`, `X-KVSwap-Save-Ms`), and `/_kvswap/stats` / `/_kvswap/snapshots` expose live
hit rates and saved snapshots.

## Observability

| Response header | Meaning |
|---|---|
| `X-KVSwap-Tier` | `l1_gpu` / `l2_ram` / `l3_nvme` / `cold` / `bypass` |
| `X-KVSwap-Slot` | Assigned slot ID |
| `X-KVSwap-Restore-Ms` | NVMe restore duration (ms), when a restore happened |
| `X-KVSwap-Save-Ms` | Synchronous save duration (ms), when a pre-switch save happened |

```bash
curl -s http://<host>:8081/_kvswap/stats     | python3 -m json.tool
curl -s http://<host>:8081/_kvswap/snapshots | python3 -m json.tool
```

## Documentation

- [Installation](docs/installation.md) — build, `llama-server` integration, systemd deployment
- [User guide](docs/user-guide.md) — all flags, endpoints, session identification
- [Hardware configuration](docs/hardware.md) — reference test machine
- [Benchmarks](docs/benchmarks.md) — measured throughput and context limits
- [System environment](docs/environment.md) — OS, kernel tuning, runtime

## License

[MIT](LICENSE)