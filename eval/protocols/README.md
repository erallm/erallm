# Evaluation Protocols

Pinned **Protocol** definitions fix:
1. Dataset schema, split (`dev` vs **Sealed Split**), SHA-256 pack integrity manifest, and 16-gram zero-overlap check against the audited **Calibration Set**.
2. Exact decoding parameters (`temperature=0.0`, `top_p=1.0`, `max_tokens`, explicit `seed`, exact `prompt_ids` parity) and numerical precision invariants (`TF32=False`, FP32 recurrent state).
3. Paired statistical tests: paired bootstrap ratio over caller-defined 1D block units for **Fidelity** KLD; paired bootstrap difference, log-space exact two-sided McNemar, and Holm-Bonferroni correction for task benchmarks; quiet-window ABBA wall-clock trials for **Throughput**.

Checked-in definitions:
- [adoption_v1.json](adoption_v1.json): greedy `/v1/completions` adoption benchmark protocol covering GSM8K, IFEval (with per-item `langdetect` seed reset), and generative MMLU across `erallm`, `llama-server`, and `tabbyapi` server profiles.
