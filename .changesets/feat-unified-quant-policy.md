---
bump: patch
category: added
scopes: [quant]
breaking: false
---

Add unified single-recipe quantization policy resolver (`erallm_quant.policy`), calibration bundle provenance and 16-gram decontamination auditor (`erallm_quant.calib_bundle`), and backward-compatible `schema_version=2` dense/norm/PLE policy fields surfaced in `validate`, `plan`, and dry-run outputs.
