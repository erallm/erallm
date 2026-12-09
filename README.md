# EraLLM

**Low-bit LLM quantization, a language-neutral checkpoint format, and a native Rust runtime for NVIDIA CUDA and Apple Metal.**

[![CI](https://github.com/erallm/erallm/actions/workflows/ci.yml/badge.svg)](https://github.com/erallm/erallm/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![HuggingFace Checkpoints](https://img.shields.io/badge/HuggingFace-erallm--dev-yellow.svg)](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589)
[![Website: erallm.dev](https://img.shields.io/badge/Docs-erallm.dev-0f172a.svg)](https://erallm.dev)

> **Status: v0.1.0.** The native `erallm-checkpoint` v1 contract, conformance vectors, `erallm-quant` (40-layer 0-diff verified on RTX 4090), native Rust `erallm` runtime (CUDA and Metal), and `Qwen4-35B-A3B` HuggingFace checkpoints (`4.2bpw`, `3.3bpw`) are published. Build from source today (`crates.io` and `PyPI` are next). Task accuracy (EvalScope 1.15.1) is **pending**.

## Overview

EraLLM encodes BF16 **Reference Models** into one cross-platform `erallm-checkpoint` v1 directory and runs them via a zero-Python Rust CLI and OpenAI-compatible HTTP server.

EraLLM 4.2bpw stores `Qwen/Qwen4-35B-A3B` in 27.85 GiB with 0.049016 mean KL over 530k tokens (-5.38% KL and -7.77 GiB disk vs Unsloth UD-Q4_K_XL). On one RTX 4090, the frozen export (whose payloads match the native v1 repack bit-for-bit) decodes 214.0 tok/s at 18.62 GiB peak VRAM (512-token prompt), and the same directory layout runs natively on Apple Silicon.

## Why EraLLM

- **Cross-layer trellis allocation:** `trellis-w15` offers 57 rates (1 to 8 bpw in 1/8-bit steps) assigned globally by dynamic programming. On `Qwen4-35B-A3B`, `4.2bpw` beats UD-Q4_K_XL by 5.38% mean KL and fits fully on a 24 GB RTX 4090 (UD-Q4_K_XL OOMs at full GPU offload and needs `-ncmoe 4`).
- **Compressed PLE (`Q4PLES1`):** shrinks the 38.15 GiB BF16 per-layer embedding table to 9.69 GiB (`4.2bpw`) or 7.30 GiB (`3.3bpw`) with O(1) lookup (mmap on Metal; host decode + overlapped pinned DMA on CUDA).
- **Single cross-platform checkpoint:** one verified directory runs on both Linux CUDA and macOS Metal with no Python runtime dependency, instead of splitting GGUF, MLX, and EXL3 files.

When to use something else:

- **llama.cpp / Ollama / MLX:** broader architecture coverage, Windows, or CPU-only inference (EraLLM v0.1 ships `Qwen/Qwen4-35B-A3B` on Linux CUDA and macOS Metal only).
- **vLLM / SGLang:** multi-GPU tensor parallelism or high-concurrency continuous batching ([ROADMAP.md](ROADMAP.md)).
- **MLX:** pure prefill speed on Apple Silicon (MLX leads M4 Max pure prefill by 16-25% in prior-checkpoint measurements).

## Quick start

Requires Git and Rust `1.98.1` (pinned in `rust-toolchain.toml`). No GPU needed to build and verify. Full walkthrough with troubleshooting: [docs/quickstart.md](docs/quickstart.md).

```bash
git clone https://github.com/erallm/erallm.git
cd erallm
# Apple Silicon (Metal enabled by default on macOS) or 0-GPU check build:
cargo build --locked --release --bin erallm
# Linux NVIDIA CUDA (CUDA is opt-in; pass --backend cuda when running):
# cargo build --locked --release -p erallm --features cuda

# Validate the bundled v1 conformance vector (0 GPU):
./target/release/erallm check --checkpoint format/vectors/minimal_checkpoint --json
```

Expected output:

```json
{"status":"ok","format":"erallm-checkpoint","format_version":1,"architecture":"synthetic_moe_v1","tensor_count":1,"trellis_w15_digest":"37f724318112c5fe1a586c3de2cc7f59fc3a9d7fc00ec0f703baecb7cb9b54cf","backends":["metal","mock"]}
```

Download and run a published checkpoint from [`erallm-dev`](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589) (`4.2bpw` for RTX 4090 / >32 GB Macs, `3.3bpw` for 32 GB Macs or extra CUDA KV headroom):

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
./target/release/erallm check --checkpoint Qwen4-35B-A3B-EraLLM-4.2bpw --json
./target/release/erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --prompt "Explain trellis-coded quantization."
./target/release/erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --port 8080
```

Pass `--backend cuda` on Linux CUDA builds. Planned package channels and hub shorthand (per [ADR-0004](docs/adr/0004-single-brand-public-surface.md)):

```bash planned
cargo install --locked erallm                              # crates.io, planned
uv pip install erallm-quant                                # PyPI, planned
erallm run erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw          # direct Hub shorthand, planned (today prints the `hf download` command)
```

## Measured results

![Disk footprint against 530k-token mean KL divergence for EraLLM and baseline checkpoints of Qwen4-35B-A3B](docs/assets/pareto-frontier.webp)

Base model: `Qwen/Qwen4-35B-A3B`, 56,376,690,595 parameters (text weights, per-layer embedding table, MTP head). Every row uses the same 530k-token set (1,038 sequences x 512 tokens) scored against the BF16 **Reference Model**.

| Checkpoint | Rate (measured) | Disk GiB | Non-PLE GiB | Mean KL (all) | Top-1 % | Closest baseline |
|---|---:|---:|---:|---:|---:|---|
| **EraLLM 4.2bpw** | 4.2401 | **27.85** | 18.14 | **0.049016** | 90.30 | UD-Q4_K_XL: -5.38% KL, -7.77 GiB |
| **EraLLM 3.3bpw** | 3.3030 | **21.70** | 14.38 | **0.079905** | 87.84 | ggml Q4_K_M: -12.01% KL, -13.04 GiB |
| EraLLM 3.7bpw † | 3.7101 | 24.37 | 17.05 | 0.058042 | 89.51 | UD-Q3_K_XL: -20.54% KL |
| EraLLM 4.55bpw † | 4.5496 | 29.88 | 20.17 | 0.044576 | 90.69 | UD-Q4_K_XL: -13.95% KL, 95% CI [-14.70, -13.17] |
| Unsloth UD-Q4_K_XL | | 35.62 | 23.02 | 0.051801 | 89.78 | |
| ggml Q4_K_M | | 34.74 | 22.80 | 0.090807 | 86.53 | |
| ExLlamaV3 4.17bpw | | 38.28 | 19.20 | 0.057604 | 89.05 | |
| BF16 **Reference Model** | | 105.84 | 67.69 | 0 | 100 | |

† Rate-permuted, exported-equivalent sweep on the cached 530k pool. Not an exported checkpoint.

Per-domain KL, 4.2bpw vs UD-Q4_K_XL: WikiText-2 -6.47%, FLORES 7-lang -4.03% (both significant), FLORES zh -0.36% (not significant). Full baseline set, including UD-Q2/Q3/Q5_K_XL, ExLlamaV3 6.08bpw and ISTA IQ3_XXS, is on [erallm.dev](https://erallm.dev/#results).

### Hardware

| | RTX 4090 decode, 512-token text | 512-token code | 4K text | RTX 4090 peak VRAM (512) | Apple M4 Max peak RSS ‡ |
|---|---:|---:|---:|---:|---:|
| **EraLLM 4.2bpw** | 214.0 tok/s | 214.5 | 204.8 | 18.62 GiB | 29.0 GiB |
| **EraLLM 3.3bpw** | 216.2 tok/s | 217.5 | 207.2 | 15.16 GiB | 23.1 GiB |
| ExLlamaV3 4.17bpw | 172.1 tok/s | 172.0 | 167.0 | 20.79 GiB | |
| llama.cpp UD-Q4_K_XL (`-ncmoe 4`) | 126.2 tok/s | | | 21.88 GiB | |

RTX 4090: final exported checkpoints, mean of 2 warm runs, 128 generated tokens, 128-token greedy output parity on text and code. UD-Q4_K_XL runs out of memory at full GPU offload (23.53 GiB peak) and needs 4 MoE layers on CPU. ExLlamaV3 4.17bpw is a speed reference, not an equal-fidelity comparison.

‡ Apple M4 Max figures come from prior release checkpoints of the same size class (interleaved 12-arm ABBA runs). Decode is 1.82x llama.cpp and 1.68x mlx with MTP on, 1.19x llama.cpp with MTP off; 4K end-to-end is 1.27x llama.cpp and 1.08x mlx; mlx leads pure prefill by 16-25%; needle retrieval at 128K is 12/12. Minimum Mac memory is 32 GB for 3.3bpw (23.1 GiB peak RSS) and >32 GB (for example 36/48/64 GB) for 4.2bpw (29.0 GiB peak RSS); 24 GB Macs are too tight for either. Re-benchmark on the final exports is pending.

![Decode throughput and peak VRAM on RTX 4090, and EraLLM speedup ratios on Apple M4 Max](docs/assets/speed-and-hardware.webp)

## How it works

- **`trellis-w15` Codec:** A 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bits per weight in 1/8-bit steps (even `rate_n = 16..=128`). The 57-row codebook is pinned by SHA-256 prefix `37f72431` and generated for Rust, Python and CUDA from [one table](format/codecs/trellis-w15/CODEC.md).
- **Cross-layer Allocation:** One global **Rate** budget is assigned across layers and parameter groups by dynamic programming over sensitivity measured on a **Calibration Set** audited for zero 16-gram overlap against the public KLD evaluation corpus. Routed MoE experts share at most 8 (gate/up, down) rate pairs per layer.
- **`Q4PLES1` container:** The 38.15 GiB per-layer embedding (PLE) table becomes 7.30 GiB (3.3bpw) or 9.69 GiB (4.2bpw) in a fixed-record container with O(1) lookup: zero-copy mmap on Metal, host-side decode with overlapped pinned DMA on CUDA. See [CONTAINER.md](format/containers/q4ples1/CONTAINER.md).

![Disk footprint split into GPU-resident weights and PLE table, and mean KL divergence by domain](docs/assets/footprint-and-fidelity.webp)

## Repository layout

| Directory | Package / binary | Role |
|---|---|---|
| `format/` | Rust `erallm-format` · Python `erallm-format` | Single source of truth for **Checkpoint** contracts, **Codebook** data and **Conformance Vectors** |
| `quant/` | Python `erallm-quant` | Encodes a **Reference Model** into a native v1 **Checkpoint** by a reproducible **Recipe** (v0.1 presets reproduce maintainer exports from research inputs; standalone BF16 flow is on the roadmap) |
| `runtime/` | Rust `erallm-*` crates · `erallm` CLI | Executes a **Checkpoint** natively on Metal, CUDA or mock **Backends** |
| `eval/` | Python `erallm-eval` | Evaluation protocol definitions and paired-bootstrap statistics skeleton (third-party runner harness planned) |
| `website/` | Void + React, static output | Source of [erallm.dev](https://erallm.dev), deployed to Cloudflare Pages |

**Quantization** and **Runtime** never import each other; the only handoff is a **Checkpoint** on disk, with cross-language manifest, `Q4PLES1` container, and codebook-digest conformance verified across Python and Rust on x86_64 Linux, arm64 Linux and arm64 macOS in GPU-free CI (decoded FP32 tensor conformance vectors are planned).

Documented environment variables are limited to `ERALLM_CUDA_LIB_DIR` (`build`), `ERALLM_QUANT_SITE` (`python`), `ERALLM_PYTHON` (`test`, used by `scripts/check.sh` to select Python), and `ERALLM_TEST_ASSETS` (`test`). Any unlisted `ERALLM_*` or transitional legacy debug variables are unstable internal developer knobs (new private knobs use `ERALLM_DEV_*`) and are not part of the public API.

## Methodology and reproduction boundaries

- **Fidelity metric:** Mean KL divergence of each checkpoint's next-token distribution against the BF16 **Reference Model** over the reference's top 256 tokens, on 530k tokens (1,038 x 512). Domain splits: WikiText-2, FLORES 7-lang pooled, FLORES zh. Top-1 % is next-token argmax agreement with the reference.
- **Rate and disk size:** `<X.Y>bpw` names use `8 * (shard bytes + PLE bytes) / 56,376,690,595` (4.2401 / 3.3030 bpw). Disk GiB reports the full checkpoint directory including manifest and tokenizer assets (27.85 / 21.70 GiB). Non-PLE GiB reports encoded shard bytes excluding the PLE table (part of embeddings stays host-resident on CUDA).
- **Final vs prior:** 4.2bpw (native v1 manifest `ce52126f`) and 3.3bpw (native v1 manifest `6931dcaa`) are lossless native v1 repacks of the frozen zero-override exports, with every tensor payload and `ple_table.bin` verified SHA-256 bit-identical. RTX 4090 speed and all KL rows were measured on those frozen exports; native v1 runtime 128-token greedy parity on RTX 4090 and Apple M4 Max passed during Phase 1 cutover. Apple M4 Max ratios come from prior checkpoints of the same size class.
- **Baselines:** UD-Q4_K_XL and UD-Q5_K_XL needed partial CPU offload on 24 GiB for the KL run (ngl 36 and 28). This changes speed, not outputs.
- **Not measured yet:** Task accuracy for EraLLM checkpoints (EvalScope 1.15.1), Apple M4 Max speed on the final exports, and any GPU other than RTX 4090 and M4 Max.
- **Reproducing:** `eval/` currently provides the pinned protocol definitions and paired-bootstrap statistics skeleton; an automated third-party runner harness is planned. End-to-end reproduction of the numbers above needs a local build of `runtime/` and the published checkpoints. Until then, treat them as maintainer-reported measurements.

## Roadmap

| Stage | Scope | State |
|---|---|---|
| Format and quantizer (Phase 2) | Native v1 format contract, conformance vectors, GPU-free CI, `erallm-quant` cutover (40-layer 0-diff verified on RTX 4090), lossless native v1 `4.2bpw` / `3.3bpw` exports | Done |
| Runtime cutover (Phase 1) | `runtime/` cutover: `erallm run`, `serve`, `bench`, `check` on CUDA and Metal reading native v1 checkpoints, 44/44 MSL manifest gate, RTX 4090 and Apple M4 Max parity gates | Done |
| Public launch (v0.1.0) | Public GitHub repository, `erallm.dev`, HuggingFace `erallm-dev/Qwen4-35B-A3B-EraLLM-{4.2,3.3}bpw` (+ Collection `Qwen4-35B-A3B · EraLLM`); `crates.io` / `PyPI` next | Done |
| Task accuracy & M4 re-benchmark | Task accuracy (EvalScope 1.15.1) on both EraLLM exports and baselines, Apple M4 Max final-export re-benchmark | Pending |

Plans beyond these phases (Windows and arm64 platforms, serving, more **Architectures**, evaluation) are listed by status in [ROADMAP.md](ROADMAP.md).

## Documentation and contributing

- **Quick start:** [docs/quickstart.md](docs/quickstart.md) (5-minute 0-GPU build, check, mock run, and HTTP serve guide)
- **Format & architecture:** [format/FORMAT.md](format/FORMAT.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [GLOSSARY-MAP.md](GLOSSARY-MAP.md), [docs/adr/](docs/adr/), and agent-readable summary at [erallm.dev/llms.txt](https://erallm.dev/llms.txt)
- **Contributing & community:** [CONTRIBUTING.md](CONTRIBUTING.md) (`./scripts/check.sh fast` and `./scripts/check.sh full`, bounded-context rules, claim policy), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SUPPORT.md](SUPPORT.md), and [RELEASES.md](RELEASES.md)
- **Security & citation:** [SECURITY.md](SECURITY.md) (private vulnerability reporting; checkpoint files are untrusted input), [CITATION.cff](CITATION.cff)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Qwen, NVIDIA, RTX, Apple and Metal are trademarks of their owners; EraLLM is independent and not affiliated with or endorsed by them or by the baseline projects measured above.
