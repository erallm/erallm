# erallm-quant

Low-bit quantization recipes and native `erallm-checkpoint` v1 exporters for [EraLLM](https://erallm.dev), built on the `trellis-w15` 57-rate sliding-window trellis codec and cross-layer dynamic-programming rate allocation.

## Notes on v0.1

- Core schema validation, preset inspection (`erallm-quant presets [--json]`), allocation planning, and dry-run inspection require only `erallm-format` and `numpy`.
- Install from PyPI with `uv pip install erallm-quant` (optional PyTorch extra: `uv pip install "erallm-quant[torch]"`; Linux CUDA extra with Triton and NVML: `uv pip install "erallm-quant[cuda]"`). From a repository checkout, run `uv sync --frozen --dev` (or `uv sync --frozen --dev --package erallm-quant --extra torch`).
- In v0.1, public presets (`4.2bpw`, `3.3bpw`) reproduce maintainer `Qwen/Qwen4-35B-A3B` exports from precomputed research intermediates and require a site profile (`--site <site.json>` or `ERALLM_QUANT_SITE`) and site variables; standalone BF16-to-checkpoint quantization is on the roadmap.

## Links

- Documentation and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- Published checkpoints: <https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>

## License

Apache License 2.0.
