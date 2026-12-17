---
bump: patch
category: added
scopes: [eval]
breaking: false
---

Add production adoption benchmark subcommands to `erallm-eval` (`verify-pack`, `run`, `score`, `compare`) with OpenAI-compatible `/v1/completions` server profiles (`erallm`, `llama-server`, `tabbyapi`), exact `prompt_ids` validation, resume-safe JSONL execution, `--replay-check` determinism verification, GSM8K/IFEval/MMLU graders, general repetition-loop detection, parameterized truncation accounting, and overflow-safe log-space exact McNemar with Holm-Bonferroni adjustment.
