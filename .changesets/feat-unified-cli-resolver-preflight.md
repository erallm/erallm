---
bump: patch
category: added
scopes: [quant]
breaking: false
---

Wire `erallm_quant.policy.resolve_recipe` directly into `erallm-quant` CLI (`presets --unified`, `validate --bpw`, `plan --bpw`, and `run --bpw --unified`) across all four operating points (3.3, 4.2, 5.1, 6.1 bpw), clarify pass-1 `units_run` vs pass-2 `u_ref` allocation semantics, and add upfront preflight `allowed_read_roots` validation for atomic `schema_version=2` `--stage all` exports before GPU execution.
