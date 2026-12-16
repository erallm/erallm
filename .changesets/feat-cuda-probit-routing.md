---
bump: patch
category: added
scopes: [runtime]
breaking: false
---

Add opt-in calibrated probit soft-boundary MoE routing to `erallm-cuda` (`--backend-opt probit_sigma=<f> | probit_sigmas=<csv> | probit_tau=<f>`, default off) matching `erallm-metal` canonical `Phi(delta / (sqrt(2) * sigma_l))` semantics with `-1` dead-slot sentinel skipping, NaN-safe masked prefill combines, CUDA Graph replay parity, and zero changes when disabled.
