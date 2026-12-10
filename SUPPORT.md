# Support

Use the channel that matches your question so maintainers can route it without back-and-forth.

## Before asking

1. Check the 5-minute cold-run walkthrough in [docs/quickstart.md](docs/quickstart.md).
2. Check hardware limits and known pending items in [README.md](README.md#pick-a-checkpoint) and [ROADMAP.md](ROADMAP.md).
3. Search existing [GitHub Issues](https://github.com/erallm/erallm/issues) for the exact error message or flag.

## Where to go

| Need | Channel |
|---|---|
| Bug in `format/`, `runtime/`, `quant/`, `eval/`, or `website/` | Open a [Bug report](https://github.com/erallm/erallm/issues/new?template=bug_report.yml) |
| Reproduce, dispute, or report a fidelity/throughput measurement | Open a [Measurement report](https://github.com/erallm/erallm/issues/new?template=measurement_report.yml) |
| Feature, backend, or architecture request | Open a [Feature request](https://github.com/erallm/erallm/issues/new?template=feature_request.yml) |
| General usage, build, or checkpoint questions | [GitHub Discussions Q&A](https://github.com/erallm/erallm/discussions/categories/q-a) |
| Security vulnerability (including malformed checkpoint crashes) | **Private report only:** [Security Advisory](https://github.com/erallm/erallm/security/advisories/new) (see [SECURITY.md](SECURITY.md)) |

## What to include in a support question

Include the exact output of these commands (replace `<dir>` with your checkpoint directory if relevant):

```bash
./target/release/erallm --version
./target/release/erallm check --checkpoint <dir> --json
```

Also state your OS, CPU/GPU architecture, unified memory or VRAM size, and the exact command you ran.

## Expectations and boundaries

- EraLLM is maintained on a best-effort volunteer schedule. Maintainers aim to acknowledge new reports within 3 business days and review substantive issues within 7 days.
- Commercial SLA support and private custom-model quantization consulting are not offered through GitHub Issues.
- Issues against unsupported hardware or third-party runtimes (`llama.cpp`, `mlx-lm`, `ExLlamaV3`) should be reported upstream unless they directly affect EraLLM checkpoint conformance or published measurement comparisons.
