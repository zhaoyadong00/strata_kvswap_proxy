# System Environment

## Operating system

- RHEL 9.8 (Red Hat Enterprise Linux), kernel 5.14.0-687 on the reference machine.
- The proxy itself is OS-agnostic (pure Go, no cgo); it has been tested on Linux.

## Go toolchain

- Go 1.22 or newer (the module declares `go 1.22`).
- **Zero third-party dependencies** — the entire dependency tree is the Go standard library.
- Built with `CGO_ENABLED=0` for a fully static binary.

## Kernel tuning (reference machine)

The following kernel settings were applied on the reference machine to stabilize inference
workloads. They are reference values for that specific machine, **not requirements** — kvswap-proxy
runs fine with default kernel settings.

| Setting | Value | Purpose |
|---|---|---|
| Transparent Huge Pages (THP) | `always` | Reduce page-fault overhead for large mappings |
| IOMMU | `off` | Avoid IOMMU overhead for GPU/DMA |
| `numa_balancing` | `0` | Disable NUMA balancing (single-socket machine) |
| `swappiness` | `60` | Allow moderate swapping |

## Runtime topology

```
client ──▶ kvswap-proxy (:8081) ──▶ llama-server (:8082, bound to 127.0.0.1)
                                      ├── --slot-save-path <cache-dir>
                                      └── -cram <RAM budget>
```

- `llama-server` binds to loopback only (`127.0.0.1:8082`); the proxy is the only public endpoint.
- The cache directory is shared between the proxy (`-cache-dir`) and llama-server
  (`--slot-save-path`) — they must point at the same directory.

## Security notes

- The proxy has **no built-in authentication**. Bind it to a trusted network, or place an
  authenticating reverse proxy / firewall in front of it.
- Keep the upstream `llama-server` bound to loopback; expose only the proxy.