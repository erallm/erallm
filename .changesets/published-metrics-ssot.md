---
bump: patch
category: added
scopes: [eval, scripts, docs]
breaking: false
---

Add `eval/published/metrics.json` as the canonical single source of truth for published benchmark figures and enforce zero numeric drift across `public_presets.json`, `website/src/data/metrics.ts`, `website/public/llms.txt`, `README.md`, and HuggingFace model cards via `scripts/metrics_checks.py`.
