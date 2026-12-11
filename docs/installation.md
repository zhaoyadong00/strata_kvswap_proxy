# Installation

## Requirements

- Go 1.22+ (to build)
- A running `llama-server` (llama.cpp) started with `--slot-save-path` and, optionally, `-cram`
- Linux (tested); the binary is a static, cgo-free build

## Build

```bash
git clone https://github.com/zhaoyadong00/strata_kvswap_proxy.git
cd strata_kvswap_proxy

# Run the tests
go test -v -race ./...

# Build a static binary
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o kvswap-proxy .
```

## Configure llama-server

`llama-server` must write its slot state to the same directory the proxy uses for snapshots:

```bash
llama-server \
  -m /path/to/model.gguf \
  --host 127.0.0.1 --port 8082 \
  --slot-save-path /path/to/kv_cache \
  -cram 8192 \
  ...   # other model/server flags
```

- `--slot-save-path` **must** equal the proxy's `-cache-dir`.
- `-cram <MiB>` enables the L2 host-RAM tier; set it to the RAM budget you want llama-server to
  use for KV.

## Run the proxy

```bash
./kvswap-proxy \
  -listen 0.0.0.0:8081 \
  -upstream http://127.0.0.1:8082 \
  -cache-dir /path/to/kv_cache \
  -max-cache-gib 100
```

Then point your client at `http://<host>:8081` instead of the llama-server port.

## systemd deployment

Run two services: the backend (loopback only) and the proxy (public).

`/etc/systemd/system/llama-server.service`:

```ini
[Unit]
Description=llama-server backend
After=network.target

[Service]
Type=simple
User=<user>
ExecStart=/usr/local/bin/llama-server \
  -m /path/to/model.gguf \
  --host 127.0.0.1 --port 8082 \
  --slot-save-path /path/to/kv_cache \
  -cram 8192
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/kvswap-proxy.service`:

```ini
[Unit]
Description=kvswap-proxy KV cache reverse proxy
After=network.target llama-server.service

[Service]
Type=simple
User=<user>
ExecStart=/usr/local/bin/kvswap-proxy \
  -listen 0.0.0.0:8081 \
  -upstream http://127.0.0.1:8082 \
  -cache-dir /path/to/kv_cache \
  -max-cache-gib 100
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server kvswap-proxy
```

## Verify

```bash
# Proxy stats endpoint
curl -s http://127.0.0.1:8081/_kvswap/stats | python3 -m json.tool

# Send a request through the proxy and inspect the tier header
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"any","messages":[{"role":"user","content":"hi"}]}' \
  -D - -o /dev/null | grep -i x-kvswap
```

The first request should report `X-KVSwap-Tier: cold`. After the session has been saved, a
follow-up request for the same session should report `l1_gpu` (or `l3_nvme` after a restart).