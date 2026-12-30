# Build, verify, and run EraLLM in 5 minutes

Build the native `erallm` Rust binary (or install the latest release directly from crates.io / [GitHub Releases](https://github.com/erallm/erallm/releases)), verify a native `erallm-checkpoint` v1 directory, run local token generation, and query the OpenAI-compatible HTTP server with zero GPU and no account. The 5-minute budget reflects a measured macOS arm64 cold release build (`33.4s` build plus under `5s` for verification commands); first-time builds on slower hosts or cold toolchain downloads can take longer.

> **Fastest install:** Use the SHA-256-verified one-line installer (`curl -LsSf https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.sh | bash` on macOS/Linux, or `irm https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.ps1 | iex` on Windows x64), `cargo binstall erallm`, or `cargo install --locked erallm` (macOS Metal) / `cargo install --locked erallm --features cuda` (Linux NVIDIA CUDA; set `CUDA_ARCH=sm_XX` for non-`sm_89` GPUs), or `uv pip install erallm` for the Python quantizer + format packages. Prebuilt macOS Metal, Linux (`-nocuda`, plus Linux x86_64 CUDA 12 starting after `v0.3.0`), and Windows x64 (CUDA 12 and `-nocuda`) archives are attached to [GitHub Releases](https://github.com/erallm/erallm/releases). OCI container images (`packaging/docker/Dockerfile`) are also published to GHCR on stable releases. Continue below if you want to build from a local source checkout and run the checked-in conformance vector.

## Before you start

- Git: check with `git --version`
- Native C compiler and linker (`cc --version`; install Xcode Command Line Tools on macOS or `build-essential` on Debian/Ubuntu Linux)
- Rust `1.98.1` via [rustup](https://rustup.rs/) (pinned in `rust-toolchain.toml` and installed on first `cargo` run): check with `rustc --version`
- `curl` (for Step 4): check with `curl --version`
- Optional, for Step 5 only (running a published `Qwen4-35B-A3B` checkpoint):
  - HuggingFace CLI (`uv tool install huggingface_hub` or `pip install huggingface_hub`): check with `hf version`
  - Hardware: one NVIDIA RTX 4090 (24 GB VRAM, Linux with CUDA Toolkit `nvcc --version`), or Apple Silicon with 32 GB unified memory (`3.3bpw`, 23.1 GiB peak RSS on prior checkpoints of the same size class) or more than 32 GB (`4.2bpw`, 29.0 GiB peak RSS on prior checkpoints of the same size class; final-export Apple Silicon measurements are pending). Macs with 24 GB unified memory are too tight for either checkpoint.

## 1. Clone the repository and build `erallm`

On macOS (Apple Silicon Metal is enabled by default) or any CPU-only Linux host:

```bash
git clone https://github.com/erallm/erallm.git
cd erallm
cargo build --locked --release --bin erallm
./target/release/erallm --version
```

On Linux with an NVIDIA CUDA GPU, replace the `cargo build` line with:

```bash
cargo build --locked --release -p erallm --features cuda
```

You should see (exact git SHA and compiled backends depend on your host):

```text
erallm 0.3.0
git: <commit-sha>
format: erallm-checkpoint v1
codebook: trellis-w15 37f724318112c5fe1a586c3de2cc7f59fc3a9d7fc00ec0f703baecb7cb9b54cf
backends: metal
```

Not what you got?
- If `rustup` fails to auto-install the pinned toolchain, run `rustup toolchain install 1.98.1`.
- CUDA inference requires an SM80 or newer GPU and a compatible kernel image. An `sm_75` build can run `erallm check` on a T4, but engine initialization requires SM80 even with `--speculative off`.
- If the Linux `--features cuda` build cannot locate `libcudart` or `libcublas`, export `CUDA_HOME=/path/to/cuda` (the CUDA Toolkit root containing `lib64/`) and rebuild. Cargo invokes `nvcc` directly. Set `ERALLM_CUDA_LIB_DIR` only to link a prebuilt `liberallm_cuda.a` and skip CUDA compilation.
- On Windows x64 (`x86_64-pc-windows-msvc`), see [docs/windows-cuda.md](windows-cuda.md) for Visual Studio 2022 + CUDA 12.8+ build instructions, multi-arch `CUDA_ARCH` fatbin syntax, and the verification status boundary.

## 2. Validate the bundled v1 conformance checkpoint

Run `erallm check` against the checked-in synthetic **Conformance Vector** (0 GPU):

```bash
./target/release/erallm check --checkpoint format/vectors/minimal_checkpoint --json
```

You should see:

```json
{"status":"ok","format":"erallm-checkpoint","format_version":1,"architecture":"synthetic_moe_v1","tensor_count":1,"trellis_w15_digest":"37f724318112c5fe1a586c3de2cc7f59fc3a9d7fc00ec0f703baecb7cb9b54cf","backends":["metal","mock"]}
```

On a Linux build without `--features cuda`, `"backends"` lists `["mock"]`; with `--features cuda`, it lists `["cuda","mock"]`.

Not what you got?
- Confirm your working directory is the repository root (`ls format/vectors/minimal_checkpoint/manifest.json`).

## 3. Run single-shot generation on the mock backend

Verify the full `erallm run` command, tokenizer, and sampler pipeline without downloading model weights:

```bash
./target/release/erallm run format/vectors/minimal_checkpoint --backend mock --prompt "Hello" --max-tokens 8
```

You should see:

```text
Hello fr

erallm run: backend=mock prompt=67 completion=8 prefill=0.0000s (...) decode=0.0000s (..., 7 tok) finish=Length
```

Not what you got?
- If you pass a Hugging Face repo ID such as `erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw` directly, `erallm` checks the local HF Hub cache or invokes `hf` on `PATH` unless `--offline` (or `HF_HUB_OFFLINE=1`) is set; if neither cache nor `hf` is available, it exits non-zero with the exact `hf download` command.

## 4. Query the OpenAI-compatible HTTP server

Start the server in one terminal:

```bash
./target/release/erallm serve format/vectors/minimal_checkpoint --backend mock --port 8080
```

You should see:

```text
erallm serve listening on http://127.0.0.1:8080 | backend=mock | model=minimal_checkpoint
```

In a second terminal, check `/health` and send a `/v1/chat/completions` request:

```bash
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimal_checkpoint","messages":[{"role":"user","content":"Hello"}],"max_completion_tokens":8,"temperature":0}'
```

You should see:

```json
{"status":"ok"}
{"id":"chatcmpl-...","object":"chat.completion","created":...,"model":"minimal_checkpoint","choices":[{"index":0,"message":{"role":"assistant","content":"","reasoning_content":"Hello fr"},"finish_reason":"length"}],"usage":{"prompt_tokens":67,"completion_tokens":8,"total_tokens":75,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":8}},"timings":{"cache_n":0,"prompt_n":67,"prompt_ms":...,"prompt_per_second":...,"predicted_n":8,"predicted_ms":...,"predicted_per_second":...}}
```

Not what you got?
- If port `8080` is in use, pass `--port 18080` to `erallm serve` and update the `curl` URL.

## 5. Run a published `Qwen4-35B-A3B` checkpoint (optional, requires RTX 4090 or Apple Silicon)

Download the `4.2bpw` checkpoint (`27.85 GiB` disk; fits RTX 4090 and Apple Silicon >32 GB). On a 32 GB Mac, substitute `3.3bpw` (`21.70 GiB` disk, `23.1 GiB` peak RSS).

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
./target/release/erallm check --checkpoint Qwen4-35B-A3B-EraLLM-4.2bpw --json
```

Run on Apple Silicon Metal:

```bash
./target/release/erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --prompt "Explain trellis-coded quantization."
```

Run on Linux NVIDIA CUDA (requires the `--features cuda` build from Step 1):

```bash
./target/release/erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend cuda --prompt "Explain trellis-coded quantization."
```

**Opt-in probit routing (Metal and CUDA):** calibrated probit soft-boundary MoE routing is off by default on both backends (bit-exact legacy Metal shaders and identical CUDA hard-router kernels). To opt in on `run`, `serve`, or `bench` for STQ MoE checkpoints with BF16 routers, pass repeatable `--backend-opt` options: `--backend-opt probit_sigma=<f>` (linear depth ramp) or `--backend-opt probit_sigmas=<csv>` (mutually exclusive; one value per trunk layer), plus optional `--backend-opt probit_tau=<f>` (default `1.5`), `--backend-opt probit_mode=<ref|cheap|k10>` (default `ref`), and `--backend-opt probit_taper_lo=<f>` (each requiring a sigma option). Environment variables `ERALLM_PROBIT_SIGMA`, `ERALLM_PROBIT_SIGMAS`, `ERALLM_PROBIT_TAU`, `ERALLM_PROBIT_MODE`, `ERALLM_PROBIT_TAPER_LO`, and `ERALLM_PROBIT_STATS` act only as fallback when no `probit_*` `--backend-opt` is set and emit `warning: unstable dev knob ... is set` on stderr.

Not what you got?
- If `erallm` reports that backend `cuda` is unavailable, rebuild with `cargo build --locked --release -p erallm --features cuda`.
- If a 32 GB Mac runs low on memory with `4.2bpw`, download and run `erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw` instead.

## What just happened

Steps 1 to 4 verified that your local `erallm` binary enforces the `erallm-checkpoint` v1 contract (`trellis-w15` codebook digest `37f72431`), executes the shared Rust generation loop, and serves OpenAI-compatible HTTP endpoints. Step 5 runs the same binary and checkpoint directory format against real hardware kernels.

## Next steps

- Enable shell tab-completions for `bash`, `zsh`, `fish`, or `powershell`: `./target/release/erallm completions zsh` (see `erallm completions --help`)
- Browse the full documentation index and extension guides: [docs/README.md](README.md) and [docs/extending.md](extending.md)
- Read the checkpoint format and `Q4PLES1` container contracts: [format/FORMAT.md](../format/FORMAT.md) and [format/containers/q4ples1/CONTAINER.md](../format/containers/q4ples1/CONTAINER.md)
- Review the unified quantization policy (`3.3`, `4.2`, `5.1`, `6.1` bpw), preflight guards, and calibration bundle contract: [quant/README.md](../quant/README.md)
- Run the full 0-GPU contributor verification suite (`./scripts/check.sh full`): [CONTRIBUTING.md](../CONTRIBUTING.md)
- Review hardware measurements and reproduction boundaries: [README.md](../README.md#pick-a-checkpoint) and [erallm.dev](https://erallm.dev/#results)
