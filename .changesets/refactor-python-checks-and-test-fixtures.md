---
bump: none
category: changed
scopes: [quant, ci]
breaking: false
---

Harden `scripts/hygiene_checks.py` filesize self-tests (distinguish 800 vs 801 lines above the 10-file floor, verify the scan floor separately, and share synthetic tree padding), refactor `scripts/metrics_checks.py` website checks around shared keyed-row collection and numeric comparison while stripping TypeScript comments and rejecting duplicate live IDs, consolidate duplicated site-profile, `Q4PLES1`, and affine test fixtures into `quant/tests/_fixtures.py`, and align the `erallm` meta-package docstring with its single exported symbol.
