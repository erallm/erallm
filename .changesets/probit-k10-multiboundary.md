---
bump: minor
category: added
scopes: [runtime]
---

Add opt-in multi-boundary Top-(K+2) calibrated probit routing (`probit_mode=k10`, runtime `topk = 10`) using a shared 6-pair 32-point antithetic ZCA-Halton QMC boundary rule with optional C1 Hermite cutoff taper (`probit_taper_lo`) across CUDA and Metal, preserving byte-identical Probit-OFF and `ref`/`cheap` execution.
