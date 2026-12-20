---
bump: patch
category: changed
scopes: [runtime]
---

Parallelize the 32-point antithetic ZCA-Halton QMC boundary evaluation in `probit_mode=k10` across all 32 lanes of warp 0 on CUDA (`__constant__ float4` + `__ballot_sync`/`__popc`) and SIMD-group 0 on Metal (`simd_ballot`/`popcount`), eliminating serial lane-0 QMC overhead and constant-memory code bloat while preserving exact `k10` routing weights and Probit-OFF/`ref`/`cheap` behavior.
