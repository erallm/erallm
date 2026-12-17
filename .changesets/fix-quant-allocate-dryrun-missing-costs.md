---
bump: patch
category: fixed
scopes: [quant]
breaking: false
---

Fail closed in `erallm-quant run --stage allocate --dry-run` (and `build_launch_spec`) when `allocation.mode="inline"` has neither `--costs-dir` nor `allocation.costs_dir` configured, matching non-dry-run execution instead of exiting 0 with an empty stage plan.
