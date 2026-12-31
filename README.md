<p align="center">
<a href="https://erallm.dev">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/hero-banner-dark.svg">
    <img alt="EraLLM: low-bit quantization, one checkpoint, native Rust runtime. Qwen4-35B-A3B 4.2bpw (v2): 27.85 GiB, -5.2% Public 530k KL vs Unsloth UD-Q4_K_XL, 213.2 tok/s on RTX 4090." src="docs/assets/readme/hero-banner-light.svg" width="100%">
  </picture>
</a>
</p>

<p align="center">
  <b>Qwen4-35B-A3B v2 checkpoints at 3.3bpw (21.70 GiB), 4.2bpw (27.85 GiB), 5.1bpw (33.48 GiB), and 6.1bpw (40.33 GiB).<br>One checkpoint directory runs on NVIDIA CUDA and Apple Silicon Metal (requires <code>erallm >= v0.1.5</code>).</b>
</p>

<p align="center">
  <a href="https://erallm.dev"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-website-dark.svg"><img alt="Website: erallm.dev" src="docs/assets/readme/pill-website-light.svg" height="36"></picture></a>
  <a href="https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-checkpoints-dark.svg"><img alt="Checkpoints on Hugging Face" src="docs/assets/readme/pill-checkpoints-light.svg" height="36"></picture></a>
  <a href="#quickstart"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-quickstart-dark.svg"><img alt="Quickstart" src="docs/assets/readme/pill-quickstart-light.svg" height="36"></picture></a>
  <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pill-license-dark.svg"><img alt="License: Apache-2.0" src="docs/assets/readme/pill-license-light.svg" height="36"></picture></a>
</p>

<p align="center"><sub>v0.3.0 · <a href="https://crates.io/crates/erallm">crates.io</a> · <a href="https://pypi.org/project/erallm/">PyPI</a> · <a href="https://github.com/erallm/erallm/releases/tag/v0.3.0">prebuilt binaries</a> · EvalScope 1.15.1 5-bench paired published (full suite pending) · <a href="https://github.com/erallm/erallm/actions/workflows/ci.yml">CI</a></sub></p>

<table>
  <tr>
    <td width="50%"><a href="https://erallm.dev/#results"><img alt="Disk footprint against full-vocabulary FP64 Public 530k KL divergence for EraLLM v2 and matched baseline checkpoints of Qwen4-35B-A3B" src="https://erallm.dev/fig/pareto-frontier-1600.webp"></a></td>
    <td width="50%"><a href="https://erallm.dev/#results"><img alt="Decode throughput and peak VRAM on RTX 4090, and EraLLM speedup ratios on Apple M4 Max" src="https://erallm.dev/fig/speed-and-hardware-1600.webp"></a></td>
  </tr>
  <tr>
    <td><sub><b>Fidelity vs footprint.</b> Full-vocab FP64 KL against <code>base_fp32</code> over Public 530k, lower-left is better.</sub></td>
    <td><sub><b>Speed and fit.</b> RTX 4090 decode and peak VRAM (<code>3.3bpw</code> / <code>4.2bpw</code> / <code>5.1bpw</code>); Apple M4 Max prior ratios ‡.</sub></td>
  </tr>
</table>

## Pick a checkpoint

| Your hardware | Checkpoint | Measured |
|---|---|---|
| RTX 4090 (24 GB), highest single-GPU fidelity | [**5.1bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) · 33.48 GiB | 147.3 tok/s · 21.50 GiB peak VRAM |
| RTX 4090 (24 GB), speed-fidelity balance | [**4.2bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) · 27.85 GiB | 213.2 tok/s · 18.18 GiB peak VRAM |
| RTX 4090 (24 GB), more KV headroom | [**3.3bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) · 21.70 GiB | 215.6 tok/s · 14.51 GiB peak VRAM |
| >=32 GB GPU or >=64 GB Mac, highest fidelity | [**6.1bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) · 40.33 GiB | >24 GiB VRAM (single 24 GB GPU unsupported; v2 Metal pending) |
| Mac, >=48 GB unified memory | [**5.1bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) | Metal benchmark pending |
| Mac, >32 GB unified memory | [**4.2bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) | 29.0 GiB peak RSS ‡ |
| Mac, 32 GB unified memory | [**3.3bpw**](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) | 23.1 GiB peak RSS ‡ |

<sub>All four published v2 checkpoints use <code>norm_convention = "zero_centred"</code> and require <code>erallm &gt;= v0.1.5</code>. RTX 4090: <code>erallm v0.3.0</code> (<code>93ac691</code>), 40L zero-offload, Hard Top-8, <code>--speculative off</code>, mean of 2 warm reps, 128 generated tokens, <code>nvidia-smi</code> total GPU peak VRAM (<code>3.3bpw</code> / <code>4.2bpw</code> prefill 11.0k-12.5k tok/s; <code>5.1bpw</code> prefill 8.5k-10.0k tok/s; MoE slab coalescing lowers peak VRAM by 0.93-1.11 GiB vs v0.2.0 with 9/9 bitwise hash parity). <code>6.1bpw</code> passes <code>erallm check</code>, while its <code>25.86 GiB</code> non-PLE shards exceed a single 24 GiB GPU. ‡ Apple M4 Max: prior v1 same-size-class Metal RSS; v2 Metal re-benchmark pending. 24 GB Macs are too tight for any variant.</sub>

## How it fits together

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/architecture-flow-dark.svg">
  <img alt="Pipeline: Qwen4-35B-A3B BF16 to erallm-quant (trellis-w15 and Q4PLES1) to one erallm-checkpoint v1 directory (manifest.json) to the Rust erallm runtime, which targets Apple Silicon Metal, NVIDIA CUDA and an OpenAI-compatible HTTP API" src="docs/assets/readme/architecture-flow-light.svg" width="100%">
</picture>

## Quickstart

```bash
cargo install --locked erallm                              # macOS, Metal on by default (or download v0.3.0 binaries)
# cargo install --locked erallm --features cuda            # Linux, NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX)
# uv pip install erallm                                    # Python quantizer + format contract (erallm-format + erallm-quant)

hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --prompt "Hello"
erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --port 8080
```

Use `--backend cuda` on Linux or Windows x64 (prebuilt `v0.3.0` tarballs on [Releases](https://github.com/erallm/erallm/releases/tag/v0.3.0) ship macOS Metal, Linux `-nocuda`, and Windows x64 CUDA/`-nocuda` archives; Linux x86_64 CUDA 12 archives land in the next release; see [docs/windows-cuda.md](docs/windows-cuda.md)). Verified one-line installers with SHA-256 checking live at [scripts/install.sh](scripts/install.sh) (`curl -LsSf https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.sh | bash`) and [scripts/install.ps1](scripts/install.ps1) (`irm https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.ps1 | iex`), alongside `cargo binstall erallm`, OCI containerfiles in [packaging/docker/](packaging/docker/), and shell completions (`erallm completions <bash|zsh|fish|powershell>`). `serve` exposes `/v1/chat/completions`, `/v1/completions`, and `/v1/models` (SDK and editor setup: [docs/clients.md](docs/clients.md)). Requires Rust `1.98.1` to build from source; no GPU is needed to verify the conformance vector: [docs/quickstart.md](docs/quickstart.md) (full docs index: [docs/README.md](docs/README.md)).

**Context length, benchmarking, and opt-in probit routing:** when `--max-model-len` is omitted, CUDA defaults to `8192` tokens (preserving 24 GB VRAM headroom) and Metal defaults to `32768` tokens. Pass `--max-model-len <N>` explicitly on `run`, `serve`, or `bench` to override the context window on either backend. `erallm bench` disables prompt prefix caching by default so repeated iterations measure uncached prefill (pass `--prefix-cache` to opt in and `--json` for NDJSON output). `erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only). On both Metal and CUDA, calibrated probit soft-boundary MoE routing is off by default (preserving bit-exact legacy Metal shaders and identical CUDA hard-router kernels); opt in per invocation on `run`, `serve`, or `bench` with `--backend-opt probit_sigma=<f>` (linear depth ramp) or `--backend-opt probit_sigmas=<csv>` (per-layer values), plus optional `--backend-opt probit_tau=<f>` (default `1.5`), `--backend-opt probit_mode=<ref|cheap|k10>` (default `ref`; `cheap` splits only slot `K - 1` weight between slots `K - 1` and `K`; `k10` enables multi-boundary Top-`K + 2` 32-point QMC), and `--backend-opt probit_taper_lo=<f>` (optional C1 smooth cutoff taper start in `[0, probit_tau)`). Environment variable fallbacks (`ERALLM_PROBIT_SIGMA`, `ERALLM_PROBIT_SIGMAS`, `ERALLM_PROBIT_TAU`, `ERALLM_PROBIT_MODE`, `ERALLM_PROBIT_TAPER_LO`, and `ERALLM_PROBIT_STATS`) are consulted only when no `probit_*` `--backend-opt` is passed and emit an `unstable dev knob` warning on stderr.

```bash planned
erallm run erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw   # native built-in Hub download without `hf` CLI, planned
```

<a href="https://erallm.dev/#results"><img alt="Disk footprint split into non-PLE shards and Q4PLES1 PLE table, and matched full-vocabulary FP64 KL divergence" src="docs/assets/footprint-and-fidelity.webp" width="100%"></a>

<sub><b>Where the bytes go.</b> Non-PLE shards vs the <code>Q4PLES1</code> per-layer embedding table across v2 checkpoints (<code>3.3bpw</code>, <code>4.2bpw</code>, <code>5.1bpw</code>, <code>6.1bpw</code>) and matched baselines.</sub>

<details>
<summary><b>How it works</b></summary>

- **`trellis-w15` codec:** a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bpw in 1/8-bit steps. Codebook pinned by SHA-256 prefix `37f72431`, generated for Rust, Python and CUDA from [one table](format/codecs/trellis-w15/CODEC.md).
- **Cross-layer allocation:** one global rate budget assigned by dynamic programming over measured sensitivity. The calibration bundle is audited for zero 16-gram overlap with Public 530k and scored Chat assistant responses. Routed MoE experts share at most 8 `(gate/up, down)` rate pairs per layer (`<= 6` on `3.3bpw`, `<= 5` on `4.2bpw`, `<= 3` on `6.1bpw`).
- **`Q4PLES1` container:** the 38.15 GiB BF16 per-layer embedding table becomes 7.30 GiB (`3.3bpw`, 3-bit), 9.69 GiB (`4.2bpw`, 4-bit), 12.07 GiB (`5.1bpw`, 5-bit), or 14.45 GiB (`6.1bpw`, 6-bit) with O(1) lookup: zero-copy mmap on Metal (up to 8 shards / 28.8 GB, supporting 3-bit through 8-bit PLE tables), host decode with overlapped pinned DMA on CUDA. See [CONTAINER.md](format/containers/q4ples1/CONTAINER.md).
- **One checkpoint:** quantizer and runtime never import each other. The only handoff is an `erallm-checkpoint` v1 directory (`trellis-w15`, 8-bit `affine`, and `raw` BF16 tensors plus `zero_centred` RMSNorm weights) whose manifest, container and codebook digest are checked across Python and Rust in GPU-free CI on x86_64 Linux, arm64 Linux and arm64 macOS. Published Hugging Face v2 checkpoints (`3.3bpw`, `4.2bpw`, `5.1bpw`, `6.1bpw`) are built with the unified `schema_version = 2` policy ([quant/README.md](quant/README.md)) and locked in [eval/published/checkpoints.json](eval/published/checkpoints.json); legacy `schema_version = 1` presets remain supported for backward compatibility.
- **Opt-in probit routing:** on STQ MoE checkpoints with BF16 routers (`Qwen4-35B-A3B`), both Metal and CUDA support opt-in calibrated probit soft-boundary routing (`K + 1 = 9` runtime slots in `ref`/`cheap` or `K + 2 = 10` in `k10`, with dead-slot sentinels when out of band; MTP stays hard top-8) via `--backend-opt probit_sigma=<f>` or `--backend-opt probit_sigmas=<csv>`, plus optional `--backend-opt probit_tau=<f>`, `--backend-opt probit_mode=<ref|cheap|k10>`, and `--backend-opt probit_taper_lo=<f>` (each requiring a sigma option), defaulting to OFF with zero change to legacy execution.

</details>

<details>
<summary><b>Full measured tables</b></summary>

Base model `Qwen/Qwen4-35B-A3B`, 56,376,690,595 parameters. Every row below uses the same matched full-vocabulary FP64 KL protocol against `base_fp32` (`TF32=off`, Hard Top-8) on Public 530k (`1,038` blocks, `530,418` tokens, `ci95_c92` 92-chunk 95% bootstrap CIs) and Chat 152i macro (`330,812` response tokens across four task strata: `think_long`, `think_short`, `cot_nothink`, `ifeval`).

| Checkpoint | Rate (measured) | Disk GiB | Non-PLE GiB | Public 530k KL | Chat 152i macro KL | Relative comparison |
|---|---:|---:|---:|---:|---:|---|
| **EraLLM 3.3bpw** | 3.3030 | **21.70** | 14.38 | **0.082364** | **0.069777** | vs GGUF Q4_K_M: -12.0% Public KL, -18.7% Chat macro, -11.84 GiB (-13.04 GiB w/ MTP) |
| **EraLLM 4.2bpw** | 4.2401 | **27.85** | 18.14 | **0.047462** | **0.035512** | vs UD-Q3_K_XL: -35.8% Public, -34.7% Chat, -0.91 GiB; vs UD-Q4_K_XL: -5.2% Public, +6.5% Chat, -5.91 GiB; vs EXL3 4.17: -16.0% Public, -7.6% Chat, -10.43 GiB |
| **EraLLM 5.1bpw** | 5.0988 | **33.48** | 21.39 | **0.033720** | **0.024894** | vs UD-Q4_K_XL: -32.6% Public KL, -25.4% Chat macro, -0.27 GiB; vs EXL3 4.17: -40.3% Public, -35.3% Chat, -4.80 GiB |
| **EraLLM 6.1bpw** | 6.1430 | **40.33** | 25.86 | **0.026333** | **0.017965** | vs UD-Q6_K_XL: -10.9% Public, -12.7% Chat, -8.29 GiB; vs EXL3 6.08: -5.4% Public, Chat tie, -5.72 GiB; vs GGUF Q8_0: -3.2% Public, Chat tie, -15.54 GiB |
| GGUF Q2_K | | 25.95 | | 0.240409 | 0.183022 | |
| GGUF Q4_K_M | | 33.54 | | 0.093589 | 0.085815 | 34.74 GiB w/ MTP sidecar |
| GGUF Q8_0 | | 55.87 | | 0.027190 | 0.017840 | |
| Unsloth UD-Q2_K_XL | | 25.78 | | 0.121310 | 0.089428 | |
| Unsloth UD-Q3_K_XL | | 28.76 | | 0.073906 | 0.054353 | |
| Unsloth UD-Q4_K_XL | | 33.75 | | 0.050064 | 0.033355 | |
| Unsloth UD-Q5_K_XL | | 40.23 | | 0.035162 | 0.024083 | |
| Unsloth UD-Q6_K_XL | | 48.63 | | 0.029554 | 0.020590 | |
| ExLlamaV3 3.17bpw | | 34.13 | | 0.119544 | 0.083386 | |
| ExLlamaV3 3.65bpw | | 36.06 | | 0.078193 | 0.053100 | |
| ExLlamaV3 4.17bpw | | 38.28 | 17.85 | 0.056493 | 0.038452 | |
| ExLlamaV3 5.13bpw | | 42.10 | | 0.035115 | 0.023511 | |
| ExLlamaV3 6.08bpw | | 46.06 | 25.42 | 0.027825 | 0.018724 | |
| ISTA GSQ-RCO IQ3_XXS | | 34.74 | 14.47 | 0.166718 | 0.117557 | Q8_0 ngram (`20.27 GiB`) |
| ISTA GSQ-RCO Q3_K | | 35.74 | 15.47 | 0.159394 | 0.109373 | Q8_0 ngram (`20.27 GiB`) |
| ISTA GSQ-RCO Q3_K_XL | | 37.75 | 17.48 | 0.099429 | 0.069062 | Q8_0 ngram (`20.27 GiB`) |
| ISTA GSQ-RCO Q4_K_S | | 39.75 | 19.49 | 0.063830 | 0.044202 | Q8_0 ngram (`20.27 GiB`) |
| BF16 reference | | 105.84 | 67.69 | 0 | 0 | |

**Explicit `4.2bpw` Chat macro disclosure:** on Chat 152i macro KL, `EraLLM 4.2bpw` (`0.035512`) trails `Unsloth UD-Q4_K_XL` (`0.033355`) by `+6.5%` (`1.0647x`, 95% CI `[1.0233, 1.1116]`) while being `5.91 GiB` smaller on disk and leading on Public 530k (`-5.2%`, 95% CI `[0.9374, 0.9586]`). At matched disk size, `EraLLM 5.1bpw` (`33.48 GiB`) beats `UD-Q4_K_XL` (`33.75 GiB`) by `-32.6%` Public KL and `-25.4%` Chat macro KL. Against `ExLlamaV3 4.17bpw` (`38.28 GiB`), `4.2bpw` leads on both Public (`-16.0%`) and Chat macro (`-7.6%`) while `10.43 GiB` smaller.

| Checkpoint | RTX 4090 prefill (512) | RTX 4090 prefill (4k) | RTX 4090 decode (512) | 512 code | 4k text | Peak VRAM (512) | Apple M4 Max peak RSS ‡ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EraLLM 3.3bpw** | 11503.0 tok/s | 12509.5 tok/s | 215.6 tok/s | 214.8 | 206.0 | 14.51 GiB | 23.1 GiB |
| **EraLLM 4.2bpw** | 11023.9 tok/s | 12535.1 tok/s | 213.2 tok/s | 213.7 | 204.4 | 18.18 GiB | 29.0 GiB |
| **EraLLM 5.1bpw** | 8525.6 tok/s | 9958.9 tok/s | 147.3 tok/s | 147.1 | 142.9 | 21.50 GiB | pending (>=48 GB Mac) |
| **EraLLM 6.1bpw** | n/a | n/a | n/a | n/a | n/a | >24 GiB VRAM (unsupported) | pending (>=64 GB Mac) |

RTX 4090: `erallm v0.3.0` candidate build (`93ac691`; binary version `0.2.0` prior to release bump, runtime source identical to `v0.3.0`, driver 610.57.04, 9 MiB idle GPU), 40-layer zero-offload native CUDA runs, Hard Top-8, `--speculative off`, mean of 2 warm reps after 1 cold rep, 128 generated tokens, deterministic output hashes matching `v0.2.0` (`3bac096`) on 9/9 workloads, `nvidia-smi` total GPU peak VRAM (`4k` peak VRAM: `14.83 GiB` / `15,190 MiB` for `3.3bpw`, `18.51 GiB` / `18,950 MiB` for `4.2bpw`, `21.83 GiB` / `22,354 MiB` for `5.1bpw`, leaving `2.16 GiB` headroom on the 24 GiB card). `EraLLM 6.1bpw` passes `erallm check` and is capacity-only on 24 GiB GPUs (`25.86 GiB` non-PLE shards exceed single 24 GiB GPU VRAM; requires `>=32 GB` GPU or `>=64 GB` Apple Silicon).

‡ Apple M4 Max figures come from prior v1 checkpoints of the same size class (interleaved 12-arm ABBA runs): decode 1.82x llama.cpp and 1.68x mlx with MTP on, 1.19x llama.cpp with MTP off; 4K end-to-end 1.27x llama.cpp and 1.08x mlx; mlx leads pure prefill by 16-25%; needle retrieval at 128K 12/12. Re-benchmark on v2 exports is pending.

**Task accuracy (`EvalScope 1.15.1`, 5-benchmark paired matrix, `n=4,958` common items):** `seed=20261207`, `temperature=0`, non-thinking on Global-MMLU-Lite (`2,400`, `max_tokens=64`), GSM8K (`1,319`, `1024`), and IFEval (`541`, `1024`, prompt-level strict, item #7 uniformly rescored with `nltk 3.10.4`); thinking on MATH-500 (`500`, `8192`) and GPQA Diamond (`198`, `8192`). Across all 28 model pairs, exact two-sided McNemar tests show no statistically significant difference (`min p = 0.0829`; pairwise item agreement `93.12%–94.45%`). Full 6-benchmark `16,551`-item EvalScope (`MMLU-Pro` 12,032, `LiveCodeBench v5` 880, and paired BF16) remains pending.

| Model | Disk GiB | Global-MMLU-Lite (2,400) | GSM8K (1,319) | IFEval (541) | MATH-500 (500) | GPQA Diamond (198) | 5-task Macro | Pooled (4,958) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EraLLM 3.3bpw** | **21.70** | 80.17% | 94.84% | 77.63% | 97.20% | 73.23% | 84.62% | **85.24%** (4,226) |
| **EraLLM 4.2bpw** | **27.85** | 79.92% | 93.71% | 77.26% | 96.80% | 73.23% | 84.18% | 84.73% (4,201) |
| **EraLLM 5.1bpw** | **33.48** | 79.25% | 93.78% | 78.93% | 96.80% | 72.73% | 84.30% | 84.59% (4,194) |
| **EraLLM 6.1bpw** | **40.33** | 79.67% | 94.69% | 76.52% | 96.40% | 71.72% | 83.80% | 84.69% (4,199) |
| Unsloth UD-Q4_K_XL | 33.75 | 79.96% | 93.63% | 77.45% | 96.80% | 73.74% | 84.32% | 84.77% (4,203) |
| ExLlamaV3 4.17bpw | 38.28 | 79.71% | 94.77% | 77.63% | 97.20% | 74.75% | 84.81% | 85.05% (4,217) |
| Unsloth UD-Q5_K_XL | 40.23 | 80.00% | 94.31% | 77.08% | 97.40% | 75.76% | 84.91% | 85.07% (4,218) |
| Unsloth UD-Q6_K_XL | 48.63 | 79.54% | 94.69% | 78.19% | 96.00% | 72.73% | 84.23% | 84.81% (4,205) |

</details>

<details>
<summary><b>Methodology and reproduction boundaries</b></summary>

- **Fidelity:** full-vocabulary FP64 KL divergence against the FP32-evaluated BF16 teacher (`base_fp32`, `TF32=off`) under Hard Top-8 routing on Public 530k (`1,038` blocks / `530,418` tokens, `ci95_c92`) and Chat 152i macro (`330,812` response tokens across four task strata: `think_long`, `think_short`, `cot_nothink`, `ifeval`). Historical v1 top-256 measurements (`ce52126f`, `6931dcaa`) are archived separately in [eval/published/legacy_v1_metrics.json](eval/published/legacy_v1_metrics.json) and never mixed with v2 full-vocab numbers.
- **Rate and disk:** `<X.Y>bpw` = `8 * (shard bytes + PLE bytes) / 56,376,690,595`. Disk GiB counts the full directory including manifest and tokenizer assets. Non-PLE GiB excludes the PLE table.
- **Published v2 checkpoints:** `3.3bpw` (`efee59b2`), `4.2bpw` (`fc16d853`), `5.1bpw` (`a7cb3b23`), and `6.1bpw` (`78351087`) are locked with verified Hugging Face revisions and full 64-hex manifest SHA-256s in [eval/published/checkpoints.json](eval/published/checkpoints.json). All four use `norm_convention = "zero_centred"` and require `erallm >= v0.1.5`.
- **Not measured yet:** full 6-benchmark `16,551`-item `EvalScope 1.15.1` (`MMLU-Pro`, `LiveCodeBench v5`, and paired BF16 remain pending; the 5-benchmark `n=4,958` paired matrix is published above), Apple Silicon Metal timing and RSS on v2 exports, and any GPU other than RTX 4090 and M4 Max.
- **Reproducing:** `eval/` ships the pinned protocol and adoption evaluation harness (`verify-pack`, `run`, `score`, `compare`, `bootstrap`). Treat existing KL, 5-benchmark task-accuracy, and speed numbers as maintainer-reported until independent reruns land.

</details>

<details>
<summary><b>When to use something else</b></summary>

- **llama.cpp / Ollama / MLX:** broader architecture coverage or CPU-only inference. EraLLM currently ships `Qwen/Qwen4-35B-A3B` on Linux CUDA, Windows x64 CUDA, and macOS Apple Silicon Metal.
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
| Native v1 format, conformance vectors, `erallm-quant` cutover, v2 `3.3bpw` / `4.2bpw` / `5.1bpw` / `6.1bpw` exports | Done |
| Runtime cutover: `run`, `serve`, `bench`, `check` on CUDA and Metal | Done |
| Public launch v0.1.0: GitHub, erallm.dev, Hugging Face checkpoints | Done |
| `crates.io` / `PyPI` packages & `v0.3.0` prebuilt binaries | Done |
| Native Windows x64 CUDA runtime, MoE slab coalescing, 5-benchmark paired EvalScope (`n=4,958`) | Done |
| Full 16,551-item EvalScope (`MMLU-Pro`, `LiveCodeBench v5`, paired BF16), Apple M4 Max v2 re-benchmark | Pending |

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
