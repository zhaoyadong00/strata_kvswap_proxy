# Benchmarks

All numbers were measured on the [reference machine](hardware.md). They are provided as a
reference point, not a guarantee — different GPUs, models, and quantizations will differ.

## Model and configuration

- Model: a 35B-class Mixture-of-Experts model, UD-IQ4_XS quantization (dual-shard GGUF)
- Context: 224K single slot (`-c 229376`, `-np 1`)
- KV cache: q8_0
- Backend: llama-server (llama.cpp)

## Throughput (llama.cpp baseline)

| Metric | Value |
|---|---|
| Cold prefill | 1,127 t/s |
| Single-request decode | 47.6 t/s |
| VRAM usage | 14,904 MiB (~1.4 GiB headroom) |

## KV cache restore (the kvswap-proxy value proposition)

| Metric | Value |
|---|---|
| NVMe restore (evicted / post-restart session) | ~0.3–0.6 s |
| Cold prefill of the same context | 100+ s |

A session that was evicted from VRAM or lost to a backend restart is restored from NVMe in well
under a second, instead of re-prefilling for minutes. This is what kvswap-proxy adds on top of the
backend.

## A/B tuning results (backend parameters)

From controlled A/B runs on the reference machine (`ub` = micro-batch, `c` = MoE cache MiB):

| Config | 15k prompt t/s | decode t/s | MTP draft acc | VRAM |
|---|---|---|---|---|
| `ub1024` q8_0/q8_0 `c6656` (baseline) | 808 / 1163 | 57.8 / 67.2 | 0.667 / 0.645 | 15,248 MiB |
| `ub1024` q8_0/q4_0 `c7680` | 808 / 1175 | 51.5 / 63.0 | — | — |
| `ub2048` series | OOM | OOM | — | — |

(The two values per cell are the two measurement conditions of the A/B harness.) Key takeaways:
`ub1024` with q8_0 KV fits in 16 GB; `ub2048` does not. Prompt processing reaches ~1,100 t/s on a
15k context; MTP draft acceptance is ~0.65.

## Context limits (measured)

The following configurations were tested and **all failed** (OOM or core dump) on the 16 GB card:

| Config | Result |
|---|---|
| 384K ctx, `-np 2`, n-cpu-moe 29 | OOM / core dump |
| 320K ctx, `-np 1`, n-cpu-moe 29 / 30 | OOM / core dump |
| 282K ctx, `-np 1`, n-cpu-moe 29 | OOM / core dump |

- GPU KV overhead: ~13.5 KiB/token (13 layers).
- Sweet spot for a 16 GB card with q8_0 KV: **224K context + n-cpu-moe 28**.
- The per-slot context window is divided by `-np` — `-c` is the **total**, not per-slot.

## Notes

- These numbers are specific to the reference hardware and model.
- The choice of inference engine also affects raw throughput: a different engine (PolyStrata)
  reported ~150 tok/s decode on the same machine — about 3× the llama.cpp baseline above. That is
  an engine-level difference, independent of kvswap-proxy's caching.