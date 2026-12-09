---
bump: patch
category: changed
scopes: [runtime]
breaking: false
---

Port verified CUDA runtime wins to `erallm-cuda`: keep layer-1 PLE `key_proj` / `value_proj` native `affine-8` (`-20 MiB` peak VRAM on RTX 4090, 0-diff), add longest-first QSA union prefill block ordering, fuse GDN gated norm into out-projection STQ prep, add opt-in m-adaptive multi-N-block MoE STQ-MMA for `pv2`, and fix short-circuit evaluation in `w6pre::read_init_env` so invalid `ERALLM_CUDA_MTP` values are rejected even when MTP is disabled by the caller.
