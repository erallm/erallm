---
bump: patch
category: changed
scopes: [runtime]
---

Use blocking `TcpListener::accept()` with a cooperative loopback shutdown wake thread in `erallm-server` instead of 25 ms non-blocking accept polling, removing up to 25 ms idle-accept latency per request while preserving graceful shutdown and connection limits.
