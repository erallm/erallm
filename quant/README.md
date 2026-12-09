# erallm-quant

Low-bit quantization recipes and native `erallm-checkpoint` v1 exporters for [EraLLM](https://erallm.dev), built on the `trellis-w15` 57-rate sliding-window trellis codec and cross-layer dynamic-programming rate allocation.

## Notes on v0.1.0

- Core schema validation, allocation planning, and dry-run inspection require only `erallm-format` and `numpy`.
- Build and run from a repository checkout today with `uv sync --frozen --dev` (for full quantization and export with PyTorch, run `uv sync --frozen --dev --package erallm-quant --extra torch`). Once published on PyPI, install the optional PyTorch extra with `uv pip install "erallm-quant[torch]"`.
- In v0.1, public presets (`4.2bpw`, `3.3bpw`) reproduce maintainer `Qwen/Qwen4-35B-A3B` exports from precomputed research intermediates; standalone BF16-to-checkpoint quantization is on the roadmap.

## Links

- Documentation and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- Published checkpoints: <https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>

## License

Apache License 2.0.
