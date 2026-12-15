---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Replace the `atomicAdd` pool emission loop in CUDA QSA `k_qsa_prefill_select_pools`, `k_qsa_select_cells`, and `k_qsa_verify_select_cells_m` with deterministic ascending warp-ballot prefix emission (`q4qsa2::emit_ordered_keys_ascending`), eliminating long-context (`seq_len > budget`) nondeterminism across CUDA prefill, decode, and speculative verify.
