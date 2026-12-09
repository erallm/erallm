# Changelog

All notable changes to EraLLM public interfaces, defaults, and format contracts are documented in this file.

## [Unreleased]

### Added
- Native `erallm-checkpoint` v1 format contract (`manifest.json`, Safetensors shards, `Q4PLES1` auxiliary PLE container) with cross-language Python and Rust `erallm-format` conformance checks.
- `erallm-quant` in-process `trellis-w15` quantization toolchain with measured `4.2bpw` and `3.3bpw` presets (`Qwen/Qwen4-35B-A3B`) and `LICENSE` export/verification guards.
- `erallm-eval` protocol definitions and paired-bootstrap statistics skeleton.
- `website/` static source for `erallm.dev`.
- Phase 1 `runtime/` cutover (`erallm` CLI, `erallm-server` OpenAI-compatible HTTP API with SSE `stream_options.include_usage`, Apple Metal and NVIDIA CUDA backends, `--speculative <auto|off|mtp|pld|mtp+pld>`).
