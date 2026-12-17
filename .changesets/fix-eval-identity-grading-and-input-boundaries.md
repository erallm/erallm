---
bump: patch
category: fixed
scopes: [eval]
breaking: false
---

Enforce prediction and pack identity across `erallm-eval score` and `erallm-eval compare` (unique prediction IDs, required string text, exact 1:1 pack ID coverage, native `pack_sha256` and `run_fingerprint` consistency, and fail-closed `pack_sha256` matching on `compare`), make MMLU choice-alphabet derivation independent of gold labels with deterministic last-textual-match cue precedence, reject malformed/conflicting/duplicate manifest constraints, harden JSON/JSONL parsing (LF-only framing, duplicate-key and non-finite float rejection, unified nonblank prompt selection), reject duplicate metric names in `compare_binary_metrics`, and clarify CLI vs external protocol obligations in `eval` READMEs.
