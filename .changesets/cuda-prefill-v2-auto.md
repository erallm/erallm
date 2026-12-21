---
bump: patch
category: changed
scopes: [runtime]
---

Default `ERALLM_CUDA_TRELLIS_PREFILL_V2` and `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T` to `Auto` on CUDA: auto-enables v2 FP32-accumulate STQ-MMA prefill and all-T fused dense STQ-MMA prefill on SM80+ devices and images, falls back cleanly to v1 prefill (skipping dense-fused probing with zero CUDA queries when v2 is off or unavailable to avoid v1 dense-fused overhead) on pre-SM80/sm_75 images, propagates genuine CUDA query errors uncached, and preserves strict explicit `0`/`1`/`2` contracts.
