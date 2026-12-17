---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Stop SSE streaming immediately in `erallm-server` when the final flush (`StreamEmitter::finish`) or an SSE error frame write fails, preventing subsequent `finish_reason`, `usage`, or `[DONE]` frames from being emitted after lost output.
