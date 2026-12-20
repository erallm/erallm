---
bump: patch
category: changed
scopes: [runtime]
---

Default `ERALLM_CUDA_QSA_V2` from opt-in bool to `Tri::Auto` on CUDA: auto-enables QSA v2 (GQA decode/verify + sparse-suffix BF16 MMA union prefill) on eligible SM80+ BF16 MMA devices when the model has QSA layers or an active MTP head and `ERALLM_CUDA_QSA_MMA` is not `0`, falls back cleanly to legacy QSA on pre-SM80/ineligible geometry with zero capability probes when ineligible, and preserves strict `ERALLM_CUDA_QSA_V2=0` and `=1` contracts.
