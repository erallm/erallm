# Evaluation Protocols

Target **Protocol** specifications pin:
1. Dataset identifier, split (`dev` vs **Sealed Split**), and 16-gram zero-overlap check against the audited **Calibration Set**.
2. Exact decoding parameters (`temperature`, `top_p`, `max_tokens`, EOS precedence) and numerical precision invariants (`TF32=False`, FP32 recurrent state).
3. Paired statistical test specification (paired bootstrap over caller-defined 1D block units for **Fidelity** KLD; exact paired McNemar with Holm-Bonferroni correction for task benchmarks; quiet-window ABBA wall-clock trials for **Throughput**).

Currently `erallm-eval` ships minimal dataclasses (`Subject`, `Protocol(id, sealed, metric)`, `Evidence(protocol_id, subject_id, point_estimate, ci_lo, ci_hi)`), `paired_bootstrap_ratio`, and the `erallm-eval` CLI (`--version`, `bootstrap`). Full protocol YAML definitions, automated third-party runner integration, and **Evidence** JSON emission are planned; published numbers currently trace to recorded evaluation receipts.
