---
bump: patch
category: added
scopes: [runtime]
breaking: false
---

Add opt-in calibrated probit soft-boundary MoE routing to `erallm-metal` (`--backend-opt probit_sigma=<f> | probit_sigmas=<csv> | probit_tau=<f>`, default off) for STQ MoE checkpoints with BF16 routers, reducing quantization-induced routing flip cascades with zero-weight sentinel skipping and byte-identical default MSL codegen.
