---
bump: patch
category: added
scopes: [runtime]
---

Add explicit `X-Request-Id` correlation headers on all `erallm serve` HTTP/SSE responses (echoing validated client IDs or generating CSPRNG `req_<24_hex>` IDs, with CORS allow/expose headers) and a configurable `--max-body-bytes` CLI flag (`ServerState::with_max_body_bytes`, default 64 MiB).
