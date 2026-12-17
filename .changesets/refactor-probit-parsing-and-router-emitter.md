---
bump: none
category: changed
scopes: [runtime]
---

Consolidate shared probit routing option parsing, depth-ramp expansion, and validation tests into `erallm-assets` while preserving `erallm-cuda` exports, backend-local capability gates, and per-call lookup semantics. Deduplicate the Metal fused router softmax/top-K tail emitter in `erallm-metal` with byte-identical MSL output.
