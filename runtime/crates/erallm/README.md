# erallm

Native Rust CLI and OpenAI-compatible HTTP server (`erallm run`, `serve`, `bench`, `check`) for executing `erallm-checkpoint` v1 **Checkpoints** on Apple Silicon Metal and Linux NVIDIA CUDA with zero Python runtime dependency.

## Install

Install from crates.io (always pass `--locked` so Cargo honors the pinned `Cargo.lock`) or download prebuilt binaries from [GitHub Releases](https://github.com/erallm/erallm/releases):

```bash
# macOS Apple Silicon (Metal enabled by default) or 0-GPU check build:
cargo install --locked erallm

# Linux NVIDIA CUDA:
cargo install --locked erallm --features cuda
```

## Quick usage

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
erallm check --checkpoint Qwen4-35B-A3B-EraLLM-4.2bpw --json
erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --port 8080
```

Pass `--backend cuda` on Linux CUDA builds. For local throughput checks, `erallm bench` disables prompt prefix caching by default to measure uncached prefill across repetitions (pass `--prefix-cache` to opt in and `--json` for NDJSON output).

## Links

- Documentation and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- 5-minute quickstart: <https://github.com/erallm/erallm/blob/main/docs/quickstart.md>
- Published checkpoints: <https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>

## License

Apache License 2.0.
