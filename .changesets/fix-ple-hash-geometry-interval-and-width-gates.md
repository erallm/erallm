---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Gate CUDA PLE hash geometry to the implemented `ngram_size=3` and `heads_per_ngram=8` convention when PLE layers are enabled (leaving non-PLE checkpoints unaffected), share widened `u128` reachable row-interval validation and checked row addition across `erallm-assets`, `erallm-cuda` (for both explicit and default PLE metadata), and `erallm-metal`, and enforce the shared `3..=4096` byte runtime `Q4PLES1` code-row width gate across `erallm-assets` and `erallm-metal` readers and the 8-shard Metal decode shader.
