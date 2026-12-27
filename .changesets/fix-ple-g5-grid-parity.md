---
bump: patch
category: fixed
scopes: [quant]
breaking: false
---

Restore the canonical 5-point PLE trellis scale grids (`_G5_LO` and `_G5_HI`) in `erallm_quant.export.ple_codec` so fresh BF16 Stage C exports match released Q4PLES1 checkpoints bit-for-bit (+0.028 dB PLE SQNR on 2,048 sampled rows).
