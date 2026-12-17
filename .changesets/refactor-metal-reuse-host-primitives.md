---
bump: none
category: changed
scopes: [runtime]
---

Deduplicate `erallm-metal` host primitives by delegating safetensors range and affine inference, RoPE frequency math, trellis-w15 codebook/digest/half-conversion primitives, and `Q4PLES1` page-view, CRC/BF16/FP8, and shard-planning helpers to `erallm-assets` and `erallm-runtime` with zero behavior change.
