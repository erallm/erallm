---
bump: patch
category: fixed
scopes: [runtime, security]
---

Fix `--backend auto` silent mock fallback, align Metal/CUDA context limits with HTTP 400 `context_length_exceeded`, reject non-text multimodal parts, accept `tools[].function.strict` and 7-level `reasoning_effort`, randomize `tool_calls[].id`, and add `erallm` CLI/server alignment (`--api-key`, `--cors-origin`, loopback `Host` header DNS-rebinding allowlist with `--allowed-host` override, 64-connection HTTP 503 cap, 408 absolute request-read deadline, bounded headers, 30s graceful shutdown, `/v1/models/{id}`, `usage` details, `timings`, `run` sampling/stdin, HF cache/download auto-resolution, `bench --json`, `check <MODEL>`).
