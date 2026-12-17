# Evaluation Protocols

Pinned **Protocol** definitions document both CLI-checked invariants and external protocol obligations:
1. Dataset JSONL schema, required fields, unique item IDs, and SHA-256 pack integrity manifest (checked by `erallm-eval verify-pack`, which does not verify `dev` vs **Sealed Split** membership), plus external operator obligations for split separation and a 16-gram zero-overlap decontamination check against the audited **Calibration Set**.
2. Decoding parameters (`temperature=0.0`, `top_p=1.0`, `max_tokens`, explicit `seed`, and requested `prompt_ids` with reported `usage.prompt_tokens` count parity checked by `erallm-eval run`, which does not prove server-side token-ID echo confirmation), plus external protocol obligations for numerical precision invariants (`TF32=False`, FP32 recurrent state).
3. Paired statistical tests: paired bootstrap ratio over caller-defined 1D block units for **Fidelity** KLD; paired bootstrap difference (`significant_95` refers to the unadjusted 95% CI independently of `holm_p`), log-space exact two-sided McNemar, and Holm-Bonferroni correction for task benchmarks (checked by `erallm-eval compare`); plus the external protocol obligation of quiet-window ABBA wall-clock trials for **Throughput**.

Checked-in definitions:
- [adoption_v1.json](adoption_v1.json): declarative greedy `/v1/completions` adoption benchmark protocol covering GSM8K, IFEval (with per-item `langdetect` seed reset), and generative MMLU across `erallm`, `llama-server`, and `tabbyapi` server profiles. The `erallm-eval` CLI does not load `adoption_v1.json` automatically; its 16-gram overlap decontamination rule (and separate operator obligations for numerical precision and ABBA throughput) are enforced outside the CLI.
