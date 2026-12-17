---
bump: patch
category: fixed
scopes: [runtime]
---

Align Metal and CUDA probit routing MTP presence checks via shared `erallm-assets::probit` helpers so grouped MTP experts (`.g0.trellis`) without a BF16 router are rejected on both backends identically to bare MTP experts. Add shared host probit math reference helpers and table-driven store-gate and boundary precision tests preserving CUDA BF16 and Metal FP32 weight contracts.
