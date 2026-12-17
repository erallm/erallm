# erallm-eval

Pinned evaluation protocol definitions, OpenAI-compatible benchmark runner, task graders, and paired statistical comparison tooling for [EraLLM](https://erallm.dev).

## CLI Subcommands

- `erallm-eval --version`: print package and format contract identifiers.
- `erallm-eval bootstrap --candidate <json> --reference <json> [--resamples N] [--seed S] [--json]`: paired bootstrap ratio delta and 95% confidence interval.
- `erallm-eval verify-pack --pack <jsonl> [--task gsm8k|ifeval|mmlu] [--manifest <json>] [--sha256 <hex>] [--require-prompt-ids] [--json]`: validate JSONL task pack schema, required fields, unique item IDs, and SHA-256 integrity.
- `erallm-eval run --pack <jsonl> --output <jsonl> --base-url <url> [--server-profile erallm|llama-server|tabbyapi] [--prompt-mode ids|rendered] [--max-tokens N] [--temperature 0.0] [--seed S] [--replay-check N] [--json]`: resume-safe `/v1/completions` benchmark runner with `--prompt-mode ids` sending requested `prompt_ids` and validating reported `usage.prompt_tokens` count parity (rather than server-side token-ID echo confirmation), plus determinism replay checks.
- `erallm-eval score --pack <jsonl> --preds <jsonl> [--task gsm8k|ifeval|mmlu] [--subject-id ID] [--max-tokens N] [--output <json>] [--json]`: grade GSM8K, IFEval (with per-item `langdetect` seed isolation; install `uv pip install 'evalscope>=1.15.1' 'langdetect>=1.0.9'` in the active environment), and generative MMLU predictions with pack-identity binding, repetition-loop, and truncation diagnostics.
- `erallm-eval compare --candidate <summary.json> --reference <summary.json> [--metrics k1,k2] [--resamples N] [--seed S] [--output <json>] [--json]`: paired bootstrap 95% CIs (`significant_95` reports the unadjusted bootstrap interval independently of `holm_p`), overflow-safe log-space exact two-sided McNemar tests, and Holm-Bonferroni multiplicity-adjusted p-values across summaries verified against the same `pack_sha256`.

## Protocol Scope

Checked-in protocol files such as [eval/protocols/adoption_v1.json](protocols/adoption_v1.json) are declarative specifications not loaded automatically by `erallm-eval`. External obligations such as 16-gram zero-overlap decontamination against the audited calibration set (documented in `adoption_v1.json`), as well as separate benchmark-operator invariants (`TF32=False` / FP32 recurrent-state precision and quiet-window ABBA wall-clock throughput trials), are enforced outside the CLI.

## Links

- Documentation and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- Roadmap: <https://github.com/erallm/erallm/blob/main/ROADMAP.md>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>

## License

Apache License 2.0.
