<p align="center">
<a href="https://erallm.dev">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/hero-banner-dark.svg">
    <img alt="EraLLM: low-bit quantization, one checkpoint, native Rust runtime. Qwen4-35B-A3B 4.2bpw: 27.85 GiB, -5.38% mean KL vs UD-Q4_K_XL, 214.0 tok/s on RTX 4090." src="docs/assets/readme/hero-banner-light.svg" width="100%">
  </picture>
</a>
</p>

<p align="center">
  <b>Qwen4-35B-A3B in 27.85 GiB, closer to BF16 than Unsloth UD-Q4_K_XL.<br>One checkpoint directory runs on an RTX 4090 and on Apple Silicon.</b>
</p>

<p align="center">
  <a href="https://erallm.dev"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-website-dark.svg"><img alt="Website: erallm.dev" src="docs/assets/readme/pill-website-light.svg" height="36"></picture></a>
  <a href="https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-checkpoints-dark.svg"><img alt="Checkpoints on Hugging Face" src="docs/assets/readme/pill-checkpoints-light.svg" height="36"></picture></a>
  <a href="#quickstart"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-quickstart-dark.svg"><img alt="Quickstart" src="docs/assets/readme/pill-quickstart-light.svg" height="36"></picture></a>
  <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-license-dark.svg"><img alt="License: Apache-2.0" src="docs/assets/readme/pill-license-light.svg" height="36"></picture></a>
</p>

<p align="center"><sub>v0.2.0 · <a href="https://crates.io/crates/erallm">crates.io</a> · <a href="https://pypi.org/project/erallm/">PyPI</a> · <a href="https://github.com/erallm/erallm/releases/tag/v0.2.0">prebuilt binaries</a> · task accuracy (EvalScope 1.15.1) pending · <a href="https://github.com/erallm/erallm/actions/workflows/ci.yml">CI</a></sub></p>

<table>
  <tr>
    <td width="50%"><a href="https://erallm.dev/#results"><img alt="Disk footprint against 530k-token mean KL divergence for EraLLM and baseline checkpoints of Qwen4-35B-A3B" src="https://erallm.dev/fig/pareto-frontier-1600.webp"></a></td>
    <td width="50%"><a href="https://erallm.dev/#results"><img alt="Decode throughput and peak VRAM on RTX 4090, and EraLLM speedup ratios on Apple M4 Max" src="https://erallm.dev/fig/speed-and-hardware-1600.webp"></a></td>
  </tr>
  <tr>
    <td><sub><b>Fidelity vs footprint.</b> Mean KL against BF16 over 530k tokens, lower-left is better.</sub></td>
    <td><sub><b>Speed and fit.</b> RTX 4090 decode and peak VRAM; Apple M4 Max ratios ‡.</sub></td>
  </tr>
</table>

## Pick a checkpoint

| Your hardware | Checkpoint | Measured |
|---|---|---|
| RTX 4090 (24 GB), highest fidelity | [**4.2bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) · 27.85 GiB | 214.0 tok/s · 18.62 GiB peak VRAM |
| RTX 4090 (24 GB), more KV headroom | [**3.3bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) · 21.70 GiB | 216.2 tok/s · 15.16 GiB peak VRAM |
| Mac, more than 32 GB unified memory | [**4.2bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) | 29.0 GiB peak RSS ‡ |
| Mac, 32 GB unified memory | [**3.3bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) | 23.1 GiB peak RSS ‡ |

<sub>RTX 4090: 512-token prompt, final exports. ‡ Apple M4 Max, prior release checkpoints of the same size class. 24 GB Macs are too tight for either.</sub>

## How it fits together

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/architecture-flow-dark.svg">
  <img alt="Pipeline: Qwen4-35B-A3B BF16 to erallm-quant (trellis-w15 and Q4PLES1) to one erallm-checkpoint v1 directory (manifest.json) to the Rust erallm runtime, which targets Apple Silicon Metal, NVIDIA CUDA and an OpenAI-compatible HTTP API" src="docs/assets/readme/architecture-flow-light.svg" width="100%">
</picture>

## Quickstart

```bash
cargo install --locked erallm                              # macOS, Metal on by default (or download v0.2.0 binaries)
# cargo install --locked erallm --features cuda            # Linux, NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX)
# uv pip install erallm                                    # Python quantizer + format contract (erallm-format + erallm-quant)

hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --prompt "Hello"
erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --port 8080
```

Use `--backend cuda` on Linux (prebuilt `v0.2.0` tarballs on [Releases](https://github.com/erallm/erallm/releases/tag/v0.2.0) ship macOS Metal and 0-GPU Linux `-nocuda` binaries). `serve` exposes `/v1/chat/completions`, `/v1/completions`, and `/v1/models` (SDK and editor setup: [docs/clients.md](docs/clients.md)). Requires Rust `1.98.1` to build from source; no GPU is needed to verify the conformance vector: [docs/quickstart.md](docs/quickstart.md).

**Context length, benchmarking, and opt-in probit routing:** when `--max-model-len` is omitted, CUDA defaults to `8192` tokens (preserving 24 GB VRAM headroom) and Metal defaults to `32768` tokens. Pass `--max-model-len <N>` explicitly on `run`, `serve`, or `bench` to override the context window on either backend. `erallm bench` disables prompt prefix caching by default so repeated iterations measure uncached prefill (pass `--prefix-cache` to opt in and `--json` for NDJSON output). `erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only). On both Metal and CUDA, calibrated probit soft-boundary MoE routing is off by default (preserving bit-exact legacy Metal shaders and identical CUDA hard-router kernels); opt in per invocation on `run`, `serve`, or `bench` with `--backend-opt probit_sigma=<f>` (linear depth ramp) or `--backend-opt probit_sigmas=<csv>` (per-layer values), plus optional `--backend-opt probit_tau=<f>` (default `1.5`), `--backend-opt probit_mode=<ref|cheap|k10>` (default `ref`; `cheap` splits only slot `K - 1` weight between slots `K - 1` and `K`; `k10` enables multi-boundary Top-`K + 2` 32-point QMC), and `--backend-opt probit_taper_lo=<f>` (optional C1 smooth cutoff taper start in `[0, probit_tau)`). Environment variable fallbacks (`ERALLM_PROBIT_SIGMA`, `ERALLM_PROBIT_SIGMAS`, `ERALLM_PROBIT_TAU`, `ERALLM_PROBIT_MODE`, `ERALLM_PROBIT_TAPER_LO`, and `ERALLM_PROBIT_STATS`) are consulted only when no `probit_*` `--backend-opt` is passed and emit an `unstable dev knob` warning on stderr.

```bash planned
erallm run erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw   # native built-in Hub download without `hf` CLI, planned
```

<a href="https://erallm.dev/#results"><img alt="Disk footprint split into GPU-resident weights and PLE table, and mean KL divergence by domain" src="docs/assets/footprint-and-fidelity.webp" width="100%"></a>

<sub><b>Where the bytes go.</b> Non-PLE shards vs the <code>Q4PLES1</code> per-layer embedding table, and mean KL by domain (WikiText-2, FLORES 7-lang, FLORES zh).</sub>

<details>
<summary><b>How it works</b></summary>

- **`trellis-w15` codec:** a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bpw in 1/8-bit steps. Codebook pinned by SHA-256 prefix `37f72431`, generated for Rust, Python and CUDA from [one table](format/codecs/trellis-w15/CODEC.md).
- **Cross-layer allocation:** one global rate budget assigned by dynamic programming over measured sensitivity. The calibration set is audited for zero 16-gram overlap with the KL evaluation corpus. Routed MoE experts share at most 8 (gate/up, down) rate pairs per layer.
- **`Q4PLES1` container:** the 38.15 GiB BF16 per-layer embedding table becomes 9.69 GiB (4.2bpw) or 7.30 GiB (3.3bpw) with O(1) lookup: zero-copy mmap on Metal (up to 8 shards / 28.8 GB, supporting 3-bit through 8-bit PLE tables), host decode with overlapped pinned DMA on CUDA. See [CONTAINER.md](format/containers/q4ples1/CONTAINER.md).
- **One checkpoint:** quantizer and runtime never import each other. The only handoff is an `erallm-checkpoint` v1 directory (`trellis-w15`, 8-bit `affine`, and `raw` BF16 tensors plus optional `zero_centred` RMSNorm weights) whose manifest, container and codebook digest are checked across Python and Rust in GPU-free CI on x86_64 Linux, arm64 Linux and arm64 macOS. `erallm-quant` adds a unified `schema_version = 2` policy across 4 operating points (`3.3`, `4.2`, `5.1`, `6.1` bpw) with decontaminated calibration bundles ([quant/README.md](quant/README.md)); published Hugging Face checkpoints remain `4.2bpw` and `3.3bpw`.
- **Opt-in probit routing:** on STQ MoE checkpoints with BF16 routers (`Qwen4-35B-A3B`), both Metal and CUDA support opt-in calibrated probit soft-boundary routing (`K + 1 = 9` runtime slots in `ref`/`cheap` or `K + 2 = 10` in `k10`, with dead-slot sentinels when out of band; MTP stays hard top-8) via `--backend-opt probit_sigma=<f>` or `--backend-opt probit_sigmas=<csv>`, plus optional `--backend-opt probit_tau=<f>`, `--backend-opt probit_mode=<ref|cheap|k10>`, and `--backend-opt probit_taper_lo=<f>` (each requiring a sigma option), defaulting to OFF with zero change to legacy execution.

</details>

<details>
<summary><b>Full measured tables</b></summary>

Base model `Qwen/Qwen4-35B-A3B`, 56,376,690,595 parameters. Every row uses the same 530k-token set (1,038 sequences x 512 tokens) scored against the BF16 reference.

| Checkpoint | Rate (measured) | Disk GiB | Non-PLE GiB | Mean KL | Top-1 % | Closest baseline |
|---|---:|---:|---:|---:|---:|---|
| **EraLLM 4.2bpw** | 4.2401 | **27.85** | 18.14 | **0.049016** | 90.30 | UD-Q4_K_XL: -5.38% KL, -7.77 GiB |
| **EraLLM 3.3bpw** | 3.3030 | **21.70** | 14.38 | **0.079905** | 87.84 | ggml Q4_K_M: -12.01% KL, -13.04 GiB |
| EraLLM 3.7bpw † | 3.7101 | 24.37 | 17.05 | 0.058042 | 89.51 | UD-Q3_K_XL: -20.54% KL |
| EraLLM 4.55bpw † | 4.5496 | 29.88 | 20.17 | 0.044576 | 90.69 | UD-Q4_K_XL: -13.95% KL, 95% CI [-14.70, -13.17] |
| Unsloth UD-Q4_K_XL | | 35.62 | 23.02 | 0.051801 | 89.78 | |
| ggml Q4_K_M | | 34.74 | 22.80 | 0.090807 | 86.53 | |
| ExLlamaV3 4.17bpw | | 38.28 | 19.20 | 0.057604 | 89.05 | |
| BF16 reference | | 105.84 | 67.69 | 0 | 100 | |

† Rate-permuted, exported-equivalent sweep on the cached 530k pool, not an exported checkpoint. Per-domain KL, 4.2bpw vs UD-Q4_K_XL: WikiText-2 -6.47%, FLORES 7-lang -4.03% (both significant), FLORES zh -0.36% (not significant). Full baseline set on [erallm.dev](https://erallm.dev/#results).

| | RTX 4090 decode, 512 text | 512 code | 4K text | Peak VRAM (512) | Apple M4 Max peak RSS ‡ |
|---|---:|---:|---:|---:|---:|
| **EraLLM 4.2bpw** | 214.0 tok/s | 214.5 | 204.8 | 18.62 GiB | 29.0 GiB |
| **EraLLM 3.3bpw** | 216.2 tok/s | 217.5 | 207.2 | 15.16 GiB | 23.1 GiB |
| ExLlamaV3 4.17bpw | 172.1 tok/s | 172.0 | 167.0 | 20.79 GiB | |
| llama.cpp UD-Q4_K_XL (`-ncmoe 4`) | 126.2 tok/s | | | 21.88 GiB | |

RTX 4090: final exported checkpoints, mean of 2 warm runs, 128 generated tokens, 128-token greedy output parity on text and code. UD-Q4_K_XL runs out of memory at full GPU offload (23.53 GiB peak). ExLlamaV3 4.17bpw is a speed reference, not an equal-fidelity comparison.

‡ Apple M4 Max figures come from prior release checkpoints of the same size class (interleaved 12-arm ABBA runs): decode 1.82x llama.cpp and 1.68x mlx with MTP on, 1.19x llama.cpp with MTP off; 4K end-to-end 1.27x llama.cpp and 1.08x mlx; mlx leads pure prefill by 16-25%; needle retrieval at 128K 12/12. Re-benchmark on the final exports is pending.

</details>

<details>
<summary><b>Methodology and reproduction boundaries</b></summary>

- **Fidelity:** mean KL of each checkpoint's next-token distribution against the BF16 reference over the reference's top 256 tokens. Top-1 % is argmax agreement.
- **Rate and disk:** `<X.Y>bpw` = `8 * (shard bytes + PLE bytes) / 56,376,690,595`. Disk GiB counts the full directory including manifest and tokenizer assets. Non-PLE GiB excludes the PLE table.
- **Final vs prior:** 4.2bpw (manifest `ce52126f`) and 3.3bpw (manifest `6931dcaa`) are lossless native v1 repacks of the frozen exports, every tensor payload and `ple_table.bin` SHA-256 bit-identical. KL and RTX 4090 speed were measured on those frozen exports.
- **Baselines:** UD-Q4_K_XL and UD-Q5_K_XL needed partial CPU offload on 24 GiB for the KL run (ngl 36 and 28). This changes speed, not outputs.
- **Not measured yet:** task accuracy (EvalScope 1.15.1), Apple M4 Max speed on the final exports, any GPU other than RTX 4090 and M4 Max.
- **Reproducing:** `eval/` ships the pinned protocol and adoption evaluation harness (`verify-pack`, `run`, `score`, `compare`, `bootstrap`). Published task-accuracy numbers are pending; treat existing KL and speed numbers as maintainer-reported until independent reruns land.

</details>

<details>
<summary><b>When to use something else</b></summary>

- **llama.cpp / Ollama / MLX:** broader architecture coverage, Windows, or CPU-only inference. EraLLM v0.1 ships `Qwen/Qwen4-35B-A3B` on Linux CUDA and macOS Metal only.
- **vLLM / SGLang:** multi-GPU tensor parallelism or high-concurrency continuous batching ([ROADMAP.md](ROADMAP.md)).
- **MLX:** pure prefill speed on Apple Silicon (mlx leads M4 Max pure prefill by 16-25% in prior-checkpoint measurements).

</details>

<details>
<summary><b>Monorepo layout</b></summary>

| Directory | Package / binary | Role |
|---|---|---|
| `format/` | Rust + Python `erallm-format` | Checkpoint contracts, codebook data, conformance vectors |
| `quant/` | Python `erallm-quant` | Encodes a reference model into a native v1 checkpoint by a reproducible recipe |
| `runtime/` | Rust `erallm-*` crates, `erallm` CLI | Runs a checkpoint on Metal, CUDA or mock backends |
| `eval/` | Python `erallm-eval` | Adoption evaluation harness (`verify-pack`, `run`, `score`, `compare`, `bootstrap`) and pinned protocols |
| `python/erallm/` | Python `erallm` meta-package | Convenience installer for `erallm-format` and `erallm-quant` tooling (does not ship the Rust runtime) |
| `website/` | Void + React, static | Source of [erallm.dev](https://erallm.dev) |

Supported environment variables: `ERALLM_API_KEY` (runtime auth), `ERALLM_CUDA_LIB_DIR` (build), `ERALLM_QUANT_SITE` (python), `ERALLM_PYTHON` and `ERALLM_TEST_ASSETS` (test). Any other `ERALLM_*` variable (including `ERALLM_PROBIT_*` fallbacks) is an unstable internal knob that emits a stderr warning; use `--backend-opt probit_*` for CLI configuration.

</details>

<details>
<summary><b>Roadmap</b></summary>

| Stage | State |
|---|---|
| Native v1 format, conformance vectors, `erallm-quant` cutover, lossless `4.2bpw` / `3.3bpw` exports | Done |
| Runtime cutover: `run`, `serve`, `bench`, `check` on CUDA and Metal | Done |
| Public launch v0.1.0: GitHub, erallm.dev, Hugging Face checkpoints | Done |
| `crates.io` / `PyPI` packages & `v0.2.0` prebuilt binaries | Done |
| Task accuracy (EvalScope 1.15.1), Apple M4 Max final-export re-benchmark | Pending |

More in [ROADMAP.md](ROADMAP.md).

</details>

<details>
<summary><b>Docs, contributing, citation</b></summary>

- [docs/quickstart.md](docs/quickstart.md) · [docs/clients.md](docs/clients.md) · [format/FORMAT.md](format/FORMAT.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [GLOSSARY-MAP.md](GLOSSARY-MAP.md) · [docs/adr/](docs/adr/) · [erallm.dev/llms.txt](https://erallm.dev/llms.txt)
- [CONTRIBUTING.md](CONTRIBUTING.md) (`./scripts/check.sh fast` / `full`) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SUPPORT.md](SUPPORT.md) · [RELEASES.md](RELEASES.md)
- [SECURITY.md](SECURITY.md): private vulnerability reporting; checkpoint files are untrusted input.

```bibtex
@software{erallm2026,
  title   = {EraLLM: Frontier Quantization and Multi-Platform Native Runtime},
  author  = {{EraLLM Contributors}},
  year    = {2026},
  url     = {https://github.com/erallm/erallm},
  license = {Apache-2.0}
}
```

</details>

---

<sub>Apache License 2.0, see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Qwen, NVIDIA, RTX, Apple and Metal are trademarks of their owners. EraLLM is independent and not affiliated with or endorsed by them or by the baseline projects measured above.</sub>
