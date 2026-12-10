# Changelog

This project uses lockstep Semantic Versioning (`0.MINOR.PATCH` before `1.0.0`). See [RELEASES.md](RELEASES.md) for what each number promises, checkpoint format `v1` compatibility guarantees, and which versions receive fixes.

All notable changes to EraLLM public interfaces, defaults, and format contracts are documented in this file.

## [Unreleased]

## [0.1.4] - 2026-12-10

### Changed
- `format,runtime,docs`: Accelerate `erallm-format` SHA-256 verification via hardware-capable `sha2` (cutting `ple_table.bin` startup verification overhead without weakening fail-closed integrity checks), disable prompt prefix caching by default in `erallm bench` (opt in via `--prefix-cache`) so repeated benchmark iterations measure true uncached prefill, use `wait -n` scheduling in `erallm-cuda/csrc/build_static.sh` to avoid head-of-line compilation stalls, and align `README.md` / `docs/quickstart.md` with `v0.1.3` env and HF Hub resolution behavior.

### Fixed
- `format,quant,runtime,docs,scripts`: Harden HTTP request framing, bounded incremental body reads, IPv6 host binding, Hugging Face CLI argument validation, pre-filter token logprobs, decode timing denominators, and checkpoint/safetensors/PLE validation across `erallm-format`, `erallm-assets`, `erallm-runtime`, `erallm-server`, `erallm-metal`, `erallm-cuda`, and `erallm-quant`. Fix `Q4PLES1` flag documentation order, align `v0.1.3` docs and verification scripts, drop unused `erallm-format` (`erallm-tokenizer`) and `numpy` (`erallm-format` Python) dependencies, and prune dead code across Metal, CUDA, runtime, and quant modules.
- `runtime,quant,docs,scripts`: Harden asset reconciliation arithmetic, strict chunked HTTP size-line validation, BPE token-ID bounds and merge-rank ordering, atomic no-follow Metal FRT1 cache I/O, bounded layer-range parsing, staged shard cleanup, PLE contiguity verification, and PR changeset path checks across `erallm-assets`, `erallm-server`, `erallm-tokenizer`, `erallm-metal`, `erallm-quant`, and `scripts/release.py`. Fix documentation anchors and stale references, remove unreferenced doc assets, and prune dead Metal, CUDA, runtime, and quant code.
- `runtime,quant,format,docs,scripts`: Fix graceful `SIGINT`/`SIGTERM` shutdown on Metal `erallm serve`, recursive Hugging Face snapshot materialization for nested checkpoint shards, CUDA bundle-view provenance lifetime and unaligned host upload handling, CUDA Linux/aarch64 `build.rs` target detection, `erallm-assets` checked size arithmetic, `Q4PLES1` per-head codebook verification, empty calibration-pool guards, and strict changeset frontmatter validation. Optimize Metal MoE/FRT1 load I/O, runtime sampler/logprobs and BPE hot paths, and `ple_table.bin` SHA-256 deduplication; prune dead Metal/quant code and align release and API docs.

## [0.1.3] - 2026-12-10

### Added
- `format,quant,eval,docs`: Add `erallm-quant presets`, `erallm-format verify|inspect`, `erallm-eval bootstrap`, `erallm-quant[cuda]` extra, `docs/clients.md`, and `v0.2.0` deprecation notices while clarifying `pip install erallm` tooling boundaries.

### Fixed
- `runtime,security`: Fix `--backend auto` silent mock fallback, align Metal/CUDA context limits with HTTP 400 `context_length_exceeded`, reject non-text multimodal parts, accept `tools[].function.strict` and 7-level `reasoning_effort`, randomize `tool_calls[].id`, and add `erallm` CLI/server alignment (`--api-key`, `--cors-origin`, loopback `Host` header DNS-rebinding allowlist with `--allowed-host` override, 64-connection HTTP 503 cap, 408 absolute request-read deadline, bounded headers, 30s graceful shutdown, `/v1/models/{id}`, `usage` details, `timings`, `run` sampling/stdin, HF cache/download auto-resolution, `bench --json`, `check <MODEL>`).

## [0.1.2] - 2026-12-10

### Added
- `eval,scripts,docs`: Add `eval/published/metrics.json` as the canonical single source of truth for published benchmark figures and enforce zero numeric drift across `public_presets.json`, `website/src/data/metrics.ts`, `website/public/llms.txt`, `README.md`, and HuggingFace model cards via `scripts/metrics_checks.py`.
- `quant`: Add `save_pool: bool = False` to `erallm_quant.driver.run_experts()` to persist verifiable per-layer expert pools compatible with `run_repack()`, and make the NVML VRAM admission threshold configurable via `ERALLM_VRAM_ADMISSION_MAX_USED_MIB` or `acquire_site_lock(..., max_vram_used_mib=...)` (default `1500.0` MiB).

### Changed
- `runtime`: Port verified CUDA runtime wins to `erallm-cuda`: keep layer-1 PLE `key_proj` / `value_proj` native `affine-8` (`-20 MiB` peak VRAM on RTX 4090, 0-diff), add longest-first QSA union prefill block ordering, fuse GDN gated norm into out-projection STQ prep, add opt-in m-adaptive multi-N-block MoE STQ-MMA for `pv2`, and fix short-circuit evaluation in `w6pre::read_init_env` so invalid `ERALLM_CUDA_MTP` values are rejected even when MTP is disabled by the caller.

## [0.1.1] - 2026-12-09

### Changed
- `runtime,release`: Label 0-GPU Linux release binaries with `-nocuda`, add actionable `cargo install --locked erallm --features cuda` recovery guidance in the CUDA stub error, auto-discover `nvcc` on `PATH` and `/opt/cuda` in `erallm-cuda`, and add the `erallm` Python meta-package alongside OIDC PyPI release automation.

### Fixed
- Bundle `LICENSE` and `THIRD_PARTY_NOTICES.md` in every Rust crate and Python package (PEP 639) for registry publishing.
- Resolve `cargo-deny` workspace path-dependency wildcard bans by adding explicit workspace crate versions and updating yanked `serde` (`1.0.229` -> `1.0.230`).
- Fix Python 3.11 (`numpy 2.4.6`) `pyright` return type in `erallm_quant.seq.ple_table.unpack_bytes_to_states`.
- Include synthetic `LICENSE` fixture in `quant/tests/_synth_helpers.py` so native v1 CPU torch export verification passes.
- Exclude `.pytest_tmp` in `scripts/hygiene_checks.py` privacy scan so repeated local test runs stay green.

### Added
- 5-minute cold-verified quickstart guide ([docs/quickstart.md](docs/quickstart.md)), release policy ([RELEASES.md](RELEASES.md)), community health files ([CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SUPPORT.md](SUPPORT.md), `.github/CODEOWNERS`, `.github/release.yml`), and visual-first `README.md`.
- Lockstep changeset & release manager (`.changesets/`, `scripts/release.py`), Conventional Commits PR gate (`.github/workflows/pr-gate.yml`), cross-language CLI contract lock (`docs/contract/commands.lock`, `scripts/surface_checks.py`), and 0-GPU tagged binary release workflow (`.github/workflows/release-binaries.yml`).

## [0.1.0] - 2026-12-09

### Added
- Native `erallm-checkpoint` v1 format contract (`manifest.json`, Safetensors shards, `Q4PLES1` auxiliary PLE container) with cross-language Python and Rust `erallm-format` conformance checks.
- `erallm-quant` in-process `trellis-w15` quantization toolchain with measured `4.2bpw` and `3.3bpw` presets (`Qwen/Qwen4-35B-A3B`) and `LICENSE` export/verification guards.
- `erallm-eval` protocol definitions and paired-bootstrap statistics skeleton.
- `website/` static source for `erallm.dev`.
- Phase 1 `runtime/` cutover (`erallm` CLI, `erallm-server` OpenAI-compatible HTTP API with SSE `stream_options.include_usage`, Apple Metal and NVIDIA CUDA backends, `--speculative <auto|off|mtp|pld|mtp+pld>`).
- Published `Qwen4-35B-A3B` HuggingFace checkpoints (`erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw` and `erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw`).
