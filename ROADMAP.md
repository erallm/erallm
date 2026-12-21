# EraLLM Roadmap

Public plans for EraLLM, grouped by area. This page lists status, not dates, and is not a release commitment. An item ships only after passing the release gates in [ADR-0005](docs/adr/0005-zero-gpu-ci-and-device-release-gates.md), and any number attached to it must trace to a recorded measurement ([CONTRIBUTING.md](CONTRIBUTING.md#benchmark-and-claim-policy)). The near-term phases (runtime cutover, public launch, EvalScope) are tracked in the [README](README.md).

Status labels:

- **Done**: landed in this repository and verified against its release gates.
- **In progress**: work has started in this repository.
- **Planned**: agreed direction, not started.
- **Exploring**: under evaluation; may change or be dropped.
- **Pending**: a scheduled measurement whose results are not available yet.

Measured today: one **Reference Model** (`Qwen/Qwen4-35B-A3B`), on a single NVIDIA RTX 4090 (CUDA) and Apple M4 Max (Metal). Everything below goes beyond that.

## Platform support

| Item | Status | Notes |
|---|---|---|
| Windows x64 with NVIDIA CUDA: native `erallm` binary | Planned | First Windows target. |
| `erallm-quant` and `erallm-eval` on Windows | Planned | Path handling, file locking and the CLI process seam on Windows. |
| Vulkan or DirectML **Backend** on Windows | Exploring | A new **Backend** is one adapter crate behind the coarse backend seam ([ADR-0006](docs/adr/0006-coarse-backend-seam.md)). |
| Linux arm64 with NVIDIA CUDA (Grace, DGX Spark, Jetson) | Exploring | GPU-free CI already verifies **Checkpoint** conformance on arm64 Linux; no CUDA device run on arm64 yet. |
| Package releases: `erallm` workspace crates on crates.io; `erallm`, `erallm-format`, `erallm-quant`, and `erallm-eval` on PyPI | Done | Live on [crates.io](https://crates.io/crates/erallm) and [PyPI](https://pypi.org/project/erallm/) (OIDC + PEP 740 attestations; [ADR-0004](docs/adr/0004-single-brand-public-surface.md)). |
| Prebuilt binaries on GitHub Releases and a Homebrew formula | In progress | [GitHub Releases](https://github.com/erallm/erallm/releases) ships macOS arm64 Metal and Linux x86_64/arm64 `-nocuda` tarballs; Homebrew formula exploring. |

## Runtime and serving

| Item | Status | Notes |
|---|---|---|
| `erallm serve`: OpenAI-compatible HTTP API with streaming | Done | Landed in Phase 1 runtime cutover (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE `stream_options.include_usage`). |
| Tool calling in the HTTP API | Done | OpenAI `tools`/`tool_choice` plus buffered and streaming `tool_calls` shipped in `v0.1.3` ([docs/clients.md](docs/clients.md)); grammar-enforced `strict: true` remains planned for `v0.2.0`. |
| Opt-in calibrated probit soft-boundary MoE routing (Metal and CUDA) | Done | Default OFF (bit-exact legacy MSL on Metal; identical hard-router path on CUDA); opt in via `--backend-opt probit_sigma=<f>` or `--backend-opt probit_sigmas=<csv>` and optional `--backend-opt probit_tau=<f>` (default `1.5`), `--backend-opt probit_mode=<full|cheap>` (default `full`), and `--backend-opt probit_taper_lo=<f>`. |
| Batched and continuous-batching **Generation** | Exploring | |
| Long-context **Generation** (128K to 1M tokens): faster prefill, lower KV and attention-index memory | Exploring | No long-context speed or memory figures are measured yet. |
| KV cache quantization options | Exploring | Would ship with its own **Fidelity** measurement against the BF16 **Reference Model**. |

## Quantization and Architecture coverage

| Item | Status | Notes |
|---|---|---|
| End-to-end `erallm-checkpoint` v1 toolchain in `erallm-quant`, with one-command **Recipe** presets | Done | Phase 2 cutover complete and verified 40-layer 0-diff on RTX 4090. Format contract: [format/FORMAT.md](format/FORMAT.md). |
| Custom **Rate** targets: `erallm-quant run --bpw <X.Y>` along a continuous Pareto curve | In progress | Unified `schema_version = 2` policy resolves 4 discrete operating points (`3.3`, `4.2`, `5.1`, `6.1` bpw via `--bpw <X.Y> --unified`; see [quant/README.md](quant/README.md)) alongside published v1 presets; continuous arbitrary-rate allocation remains planned (ADR-0004). |
| More open MoE and dense **Architectures** | Exploring | Support is claimed per **Architecture** only after conformance vectors pass and **Fidelity** is measured. |

## Evaluation and ecosystem

| Item | Status | Notes |
|---|---|---|
| Task accuracy (EvalScope 1.15.1) on both EraLLM exports and baselines, with a public reproduction pack | Pending | Task-accuracy results stay pending until the full EvalScope run completes under one pinned protocol. |
| Integration with third-party inference stacks | Exploring | `eval/` currently ships the pinned protocol definitions and paired-bootstrap statistics skeleton; automated third-party **Baselines** runner integration is planned. |

## Getting involved

Feature requests and platform reports go to GitHub Issues. Read [CONTRIBUTING.md](CONTRIBUTING.md) first and open an issue before large changes. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

NVIDIA, CUDA, RTX, Grace, DGX, Jetson, Apple, Metal, Windows, DirectML, Vulkan and Qwen are trademarks of their owners. EraLLM is independent and not affiliated with or endorsed by them.
