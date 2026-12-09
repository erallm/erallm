---
bump: patch
category: added
scopes: [quant]
breaking: false
---

Add `save_pool: bool = False` to `erallm_quant.driver.run_experts()` to persist verifiable per-layer expert pools compatible with `run_repack()`, and make the NVML VRAM admission threshold configurable via `ERALLM_VRAM_ADMISSION_MAX_USED_MIB` or `acquire_site_lock(..., max_vram_used_mib=...)` (default `1500.0` MiB).
