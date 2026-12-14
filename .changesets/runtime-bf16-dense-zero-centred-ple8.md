---
bump: patch
category: added
scopes: [runtime, quant]
---

Add CUDA and Metal runtime support for raw BF16 dense projections, affine-8 g64 lm_head, zero-centred RMSNorm weights (architecture.topology.norm_convention), and 8-shard Q4PLES1 PLE tables (up to 28.8 GB), plus the high-rate grid_4pair_gu5to6_dn5to6 quantizer pair grid.
