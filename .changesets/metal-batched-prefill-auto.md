---
bump: patch
category: changed
scopes: [runtime]
---

Default Metal batched prefill optimizations (FP16 MoE prefill, tiled STQ MoE prefill, matrix-core MoE prefill, batched hyper-connection prefill, MPS dense/HC prefill, chunked WY GDN prefill, and block-masked QSA prefill) from opt-in toggles to `Auto` on eligible STQ checkpoints, with adaptive default Metal prefill chunk width `1024` (falling back to `256` when constrained or explicitly overridden). Raises default Apple Silicon prefill throughput by 42-47% with bit-identical outputs while preserving strict `=0`/`=1` overrides, topological cascade under `Auto`, and clean fallback on Recipe B, non-STQ, or unsupported hardware/config bundles.
