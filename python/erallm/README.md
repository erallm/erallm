# erallm

> **Tooling only (not the inference runtime):** `pip install erallm` (or `uv pip install erallm`) installs the Python format (`erallm-format`) and quantization (`erallm-quant`) tooling only. It does **not** install the native `erallm` inference CLI or HTTP server.
>
> To run or serve checkpoints locally, install the zero-Python Rust binary:
>
> - macOS Apple Silicon (Metal enabled by default) or 0-GPU check build: `cargo install --locked erallm`
> - Linux NVIDIA CUDA: `cargo install --locked erallm --features cuda`
> - Prebuilt binaries: [GitHub Releases](https://github.com/erallm/erallm/releases)

Convenience meta-package for [EraLLM](https://erallm.dev) Python tooling. Installing `erallm` installs `erallm-format` (`erallm-format` CLI) and `erallm-quant` (`erallm-quant` CLI), with optional `[torch]` and `[eval]` extras.

- Website and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- Quickstart: <https://github.com/erallm/erallm/blob/main/docs/quickstart.md>
- Client integrations: <https://github.com/erallm/erallm/blob/main/docs/clients.md>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>
