---
bump: patch
category: changed
scopes: [runtime]
---

Default Metal fused STQ decode and fused STQ-K6 LM-head argmax paths from opt-in toggles to `Auto` on eligible checkpoints (including OBC top-32 fast speculative draft when fused decode binds), raising default Apple Silicon decode throughput by 16-51% while preserving strict `=0`/`=1` overrides and clean fallback on Recipe B, non-STQ, or unsupported hardware/config bundles.
