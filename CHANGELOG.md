# Changelog

This project uses lockstep Semantic Versioning (`0.MINOR.PATCH` before `1.0.0`). See [RELEASES.md](RELEASES.md) for what each number promises, checkpoint format `v1` compatibility guarantees, and which versions receive fixes.

All notable changes to EraLLM public interfaces, defaults, and format contracts are documented in this file.

## [Unreleased]




## [0.3.0] - 2026-12-30

### Added
- `quant`: Add zero-profile header-only model inventory, exact rational budget resolver, 2-point within-layer MCKP allocator with cold guard, schema v3 streaming probe options, and the plan-model CLI subcommand.
- `quant`: Add streaming 2-point expert quantization (`probe_mode="two_point"`) to `driver.run_experts` with 2% tail measurement, slope-guard full-grid fallback, `cold_min_bits=0` default, and zero-cliff/downward-cap bounds in `auto_homologous_u_bounds`.
- `quant`: Add architecture-agnostic joint-allocation planner, per-layer dense export policies, schema_version=3 recipes, and the plan-bank CLI.
- `quant,eval`: Extend `erallm_quant.planner` and `erallm-quant plan-model` with opt-in `units_by_layer`, `pair_grid`, Fisher/SafeYAQA, and sequential-propagation overrides plus frozen v3 streaming candidate specs (`erallm_quant.planner.candidates`), add strictly within-stratum `stratified_paired_bootstrap_ratio` and `stratified_paired_bootstrap_diff` to `erallm_eval.stats`, and add synthesized `tokenizer.json` export-reserve regression coverage.
- `runtime,ci`: Add native Windows x64 (x86_64-pc-windows-msvc) runtime, CUDA 12.8 MSVC build/multi-arch fatbin support, windows-2022 0-GPU CI, and Windows zip release packaging. Windows binaries link the static C runtime (no VC++ Redistributable), and the PLE warm-up uses `PrefetchVirtualMemory`.

### Changed
- `runtime`: Build CUDA sources directly from Cargo, check SM80 support before weight upload, release uploaded Linux shard mappings before page-cache hints, and overlap host PLE decoding with the first CUDA layer.
- `eval,docs`: Refresh RTX 4090 throughput and peak VRAM across all exported Qwen4-35B-A3B v2 tiers (`93ac691`, 0.93-1.11 GiB lower peak VRAM with 9/9 bitwise output parity vs v0.2.0) and publish the 5-benchmark paired EvalScope 1.15.1 matrix (`n=4,958`, 8 models, all 28 pairs statistically tied at McNemar `p >= 0.0829`).

### Fixed
- `runtime`: Coalesce per-layer MoE bit-group allocations (`trellis`, `suh`, `svh`) into three 256-byte-aligned GPU slabs in `erallm-cuda` (trunk and MTP layers), eliminating per-group `cudaMalloc` 2 MiB physical page fragmentation on mixed-rate checkpoints without changing kernel ABIs.
- `quant`: Restore the canonical 5-point PLE trellis scale grids (`_G5_LO` and `_G5_HI`) in `erallm_quant.export.ple_codec` so fresh BF16 Stage C exports match released Q4PLES1 checkpoints bit-for-bit (+0.028 dB PLE SQNR on 2,048 sampled rows).
- `quant`: Fix plan-model for Qwen4 BF16 directories containing vision weights, source-layout depthwise convolutions and tokenizer-compat assets. The text checkpoint budget excludes the vision tower.
- `runtime,format,eval`: Remove dead Metal internal helpers, update stale prefill-auto comments and post-v0.2.0 CLI deprecation/help wording, and harden Q4PLES1 header parsing and paired-bootstrap validation with regression tests.

## [0.2.0] - 2026-12-21

### Added
- `runtime`: Add opt-in probit_mode=cheap single-denominator split, C1 cubic Hermite cutoff taper (probit_taper_lo), and exact native 9th-expert dispatch telemetry across CUDA and Metal.
- `runtime`: Add opt-in multi-boundary Top-(K+2) calibrated probit routing (`probit_mode=k10`, runtime `topk = 10`) using a shared 6-pair 32-point antithetic ZCA-Halton QMC boundary rule with optional C1 Hermite cutoff taper (`probit_taper_lo`) across CUDA and Metal, preserving byte-identical Probit-OFF and `ref`/`cheap` execution.

### Changed
- `runtime`: Default `ERALLM_CUDA_TRELLIS_PREFILL_V2` and `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T` to `Auto` on CUDA: auto-enables v2 FP32-accumulate STQ-MMA prefill and all-T fused dense STQ-MMA prefill on SM80+ devices and images, falls back cleanly to v1 prefill (skipping dense-fused probing with zero CUDA queries when v2 is off or unavailable to avoid v1 dense-fused overhead) on pre-SM80/sm_75 images, propagates genuine CUDA query errors uncached, and preserves strict explicit `0`/`1`/`2` contracts.
- `runtime`: Default `ERALLM_CUDA_QSA_V2` from opt-in bool to `Tri::Auto` on CUDA: auto-enables QSA v2 (GQA decode/verify + sparse-suffix BF16 MMA union prefill) on eligible SM80+ BF16 MMA devices when the model has QSA layers or an active MTP head and `ERALLM_CUDA_QSA_MMA` is not `0`, falls back cleanly to legacy QSA on pre-SM80/ineligible geometry with zero capability probes when ineligible, and preserves strict `ERALLM_CUDA_QSA_V2=0` and `=1` contracts.
- `runtime`: Default Metal batched prefill optimizations (FP16 MoE prefill, tiled STQ MoE prefill, matrix-core MoE prefill, batched hyper-connection prefill, MPS dense/HC prefill, chunked WY GDN prefill, and block-masked QSA prefill) from opt-in toggles to `Auto` on eligible STQ checkpoints, with adaptive default Metal prefill chunk width `1024` (falling back to `256` when constrained or explicitly overridden). Raises default Apple Silicon prefill throughput by 42-47% with bit-identical outputs while preserving strict `=0`/`=1` overrides, topological cascade under `Auto`, and clean fallback on Recipe B, non-STQ, or unsupported hardware/config bundles.
- `runtime`: Default Metal fused STQ decode and fused STQ-K6 LM-head argmax paths from opt-in toggles to `Auto` on eligible checkpoints (including OBC top-32 fast speculative draft when fused decode binds), raising default Apple Silicon decode throughput by 16-51% while preserving strict `=0`/`=1` overrides and clean fallback on Recipe B, non-STQ, or unsupported hardware/config bundles.
- `runtime`: Parallelize the 32-point antithetic ZCA-Halton QMC boundary evaluation in `probit_mode=k10` across all 32 lanes of warp 0 on CUDA (`__constant__ float4` + `__ballot_sync`/`__popc`) and SIMD-group 0 on Metal (`simd_ballot`/`popcount`), eliminating serial lane-0 QMC overhead and constant-memory code bloat while preserving exact `k10` routing weights and Probit-OFF/`ref`/`cheap` behavior.

### Fixed
- `format,runtime,quant`: Enforce ADR 0001-0007 fail-closed checkpoint validation, unconditional Safetensors header/offset/uniqueness checks across Python and Rust, full-checkpoint identity fingerprinting, and PR #83 MSL manifest and GPU-test gates.

## [0.1.5] - 2026-12-18

### Added
- `runtime`: Add opt-in calibrated probit soft-boundary MoE routing to `erallm-cuda` (`--backend-opt probit_sigma=<f> | probit_sigmas=<csv> | probit_tau=<f>`, default off) matching `erallm-metal` canonical `Phi(delta / (sqrt(2) * sigma_l))` semantics with `-1` dead-slot sentinel skipping, NaN-safe masked prefill combines, CUDA Graph replay parity, and zero changes when disabled.
- `eval`: Add production adoption benchmark subcommands to `erallm-eval` (`verify-pack`, `run`, `score`, `compare`) with OpenAI-compatible `/v1/completions` server profiles (`erallm`, `llama-server`, `tabbyapi`), exact `prompt_ids` validation, resume-safe JSONL execution, `--replay-check` determinism verification, GSM8K/IFEval/MMLU graders, general repetition-loop detection, parameterized truncation accounting, and overflow-safe log-space exact McNemar with Holm-Bonferroni adjustment.
- `runtime`: Add opt-in calibrated probit soft-boundary MoE routing to `erallm-metal` (`--backend-opt probit_sigma=<f> | probit_sigmas=<csv> | probit_tau=<f>`, default off) for STQ MoE checkpoints with BF16 routers, reducing quantization-induced routing flip cascades with zero-weight sentinel skipping and byte-identical default MSL codegen.
- `quant`: Wire `erallm_quant.policy.resolve_recipe` directly into `erallm-quant` CLI (`presets --unified`, `validate --bpw`, `plan --bpw`, and `run --bpw --unified`) across all four operating points (3.3, 4.2, 5.1, 6.1 bpw), clarify pass-1 `units_run` vs pass-2 `u_ref` allocation semantics, and add upfront preflight `allowed_read_roots` validation for atomic `schema_version=2` `--stage all` exports before GPU execution.
- `quant`: Wire unified `DenseExportPolicy` into the in-process quantizer and checkpoint exporter (`erallm_quant.dense`, `erallm_quant.export`, `erallm_quant.driver`, and `erallm-quant run`): supports zero-centred RMSNorm weights (all 12 plus-one families excluding `linear_attn.norm.weight`), configurable BF16 prefix layers, affine-8/raw/trellis-w15 trunk and `lm_head` codecs, 6-bit PLE (`u_6p10_f6`), calibration-bundle `calib_override` wiring, policy-aware resume keys, and single-command atomic `schema_version=2` `--stage all` export.
- `quant`: Add unified single-recipe quantization policy resolver (`erallm_quant.policy`), calibration bundle provenance and 16-gram decontamination auditor (`erallm_quant.calib_bundle`), and backward-compatible `schema_version=2` dense/norm/PLE policy fields surfaced in `validate`, `plan`, and dry-run outputs.
- `runtime,quant`: Add CUDA and Metal runtime support for raw BF16 dense projections, affine-8 g64 lm_head, zero-centred RMSNorm weights (architecture.topology.norm_convention), and 8-shard Q4PLES1 PLE tables (up to 28.8 GB), plus the high-rate grid_4pair_gu5to6_dn5to6 quantizer pair grid.
- `runtime`: Add explicit `X-Request-Id` correlation headers on all `erallm serve` HTTP/SSE responses (echoing validated client IDs or generating CSPRNG `req_<24_hex>` IDs, with CORS allow/expose headers) and a configurable `--max-body-bytes` CLI flag (`ServerState::with_max_body_bytes`, default 64 MiB).

### Changed
- `docs,format,quant`: Sync format, `Q4PLES1` container, `erallm-quant`, roadmap, quickstart, and README documentation with unified `schema_version = 2` policy contracts, 6/8-bit multi-shard PLE support, and opt-in Metal/CUDA probit routing options.
- `runtime`: Remove unused internal Metal backend helpers and consolidate duplicated offline `xcrun metal` compiler test helpers inside `erallm-metal` without changing runtime behavior.
- `runtime`: Deduplicate `erallm-metal` host primitives by delegating safetensors range and affine inference, RoPE frequency math, trellis-w15 codebook/digest/half-conversion primitives, and `Q4PLES1` page-view, CRC/BF16/FP8, and shard-planning helpers to `erallm-assets` and `erallm-runtime` with zero behavior change.
- `runtime`: Consolidate shared probit routing option parsing, depth-ramp expansion, and validation tests into `erallm-assets` while preserving `erallm-cuda` exports, backend-local capability gates, and per-call lookup semantics. Deduplicate the Metal fused router softmax/top-K tail emitter in `erallm-metal` with byte-identical MSL output.
- `quant,ci`: Harden `scripts/hygiene_checks.py` filesize self-tests (distinguish 800 vs 801 lines above the 10-file floor, verify the scan floor separately, and share synthetic tree padding), refactor `scripts/metrics_checks.py` website checks around shared keyed-row collection and numeric comparison while stripping TypeScript comments and rejecting duplicate live IDs, consolidate duplicated site-profile, `Q4PLES1`, and affine test fixtures into `quant/tests/_fixtures.py`, and align the `erallm` meta-package docstring with its single exported symbol.
- `quant`: Deduplicate `erallm-quant` allocation spec/input resolvers, all-stage CLI dispatch and success payload emitters, and shared legacy dense policy defaults and PLE bit-width maps without changing behavior, recipe serializations, or fingerprints.
- `quant`: Deduplicate internal execution, checkpoint cache validation, arm-layout setup, atomic text writing, streaming SHA-256 hashing, root-iterable materialization, and trellis companion checks across `erallm-quant` with zero behavior change.
- `eval`: Add independent nonproportional paired bootstrap interval tests (covering both Python API and CLI JSON/text outputs) and a pairing alignment regression test in `eval/tests/test_protocol.py`.

### Fixed
- `runtime`: Replace the `atomicAdd` pool emission loop in CUDA QSA `k_qsa_prefill_select_pools`, `k_qsa_select_cells`, and `k_qsa_verify_select_cells_m` with deterministic ascending warp-ballot prefix emission (`q4qsa2::emit_ordered_keys_ascending`), eliminating long-context (`seq_len > budget`) nondeterminism across CUDA prefill, decode, and speculative verify.
- `eval`: Enforce prediction and pack identity across `erallm-eval score` and `erallm-eval compare` (unique prediction IDs, required string text, exact 1:1 pack ID coverage, native `pack_sha256` and `run_fingerprint` consistency, and fail-closed `pack_sha256` matching on `compare`), make MMLU choice-alphabet derivation independent of gold labels with deterministic last-textual-match cue precedence, reject malformed/conflicting/duplicate manifest constraints, harden JSON/JSONL parsing (LF-only framing, duplicate-key and non-finite float rejection, unified nonblank prompt selection), reject duplicate metric names in `compare_binary_metrics`, and clarify CLI vs external protocol obligations in `eval` READMEs.
- `eval`: Ignore null optional task-schema fields (`num_choices`, `choices`, `answer`, `instruction_id_list`, `kwargs`) during `erallm-eval` pack task inference so `num_choices: null` does not switch numeric GSM8K packs to MMLU grading.
- `runtime`: Validate the effective overlay-resolved Metal `embed_tokens` triplet against Metal's fixed group-64 shader contract (`U32` weight `[vocab, hidden_size * bits / 32]` for 4/8-bit, `BF16` scales/biases `[vocab, hidden_size / 64]`, exact checked bytes, single-store origin, manifest codec reconciliation, and embedding bit-width override consistency) before profile publication, and isolate global embedding width publication from preflight and worker overlay store openers via staged nonpublishing openers.
- `runtime`: Chunk `Enc::hc` on the generic hyper-connection path when `mt` exceeds the compiled K-sliced affine/FRT width (`MMAX`), fixing a Metal prefill panic on zero-centred checkpoints with affine-8 MTP hyper-connection mixers under `--speculative auto` and `--speculative mtp`.
- `runtime`: Enforce exact Safetensors payload-length validation for declared Metal checkpoint stores, align Metal `partial_rotary_factor` precedence and pre-load rotary geometry validation with `erallm-runtime` before mutating process state, and replace process-wide environment variable mutation during Metal shader generation with an explicit resident-input policy.
- `runtime`: Verify Metal trunk PLE projection membership (affine, raw BF16, and trellis families across base and overlay stores with layer filtering and precedence, keeping MTP separate) before locking process globals or spawning loader workers, reconcile the full per-layer loaded PLE and linear-attention masks after load, resolve `layer_types` fail-closed in `CheckpointConfig` and pass resolved per-layer booleans into Metal layer loading instead of unwrapping raw JSON, and reject out-of-range (`0` or `> num_layers`) explicit 1-based `ple_layer_ids` while preserving omitted preset defaults.
- `runtime`: Enforce single-layer Metal PLE preflight and exact `[hc * D, D]` / `[D, D]` PLE projection shapes across base, overlay, and loader paths.
- `runtime`: Gate CUDA PLE hash geometry to the implemented `ngram_size=3` and `heads_per_ngram=8` convention when PLE layers are enabled (leaving non-PLE checkpoints unaffected), share widened `u128` reachable row-interval validation and checked row addition across `erallm-assets`, `erallm-cuda` (for both explicit and default PLE metadata), and `erallm-metal`, and enforce the shared `3..=4096` byte runtime `Q4PLES1` code-row width gate across `erallm-assets` and `erallm-metal` readers and the 8-shard Metal decode shader.
- `quant`: Fail closed in `erallm-quant run --stage allocate --dry-run` (and `build_launch_spec`) when `allocation.mode="inline"` has neither `--costs-dir` nor `allocation.costs_dir` configured, matching non-dry-run execution instead of exiting 0 with an empty stage plan.
- `quant`: Reject nonpositive or non-integer `chunk` values in `erallm_quant._io.file_sha256` (also re-exported by `erallm_quant.export.file_sha256`) instead of returning the empty-input digest for `chunk=0`, and reuse `erallm_quant._io.atomic_write_text` in `erallm_quant.cli_alloc._atomic_write_json`.
- `runtime`: Bound runtime transformer layer counts (`MAX_MODEL_LAYERS`) and use fallible `Vec::try_reserve_exact` allocations when constructing checkpoint `layer_is_linear` and `ple_layer_mask` buffers, and validate `erallm bench --prompt-len` against active context capacity and `MAX_BENCH_PROMPT_LEN` with fallible buffer reservation before allocating prompt tokens.
- `runtime`: Align Metal and CUDA probit routing MTP presence checks via shared `erallm-assets::probit` helpers so grouped MTP experts (`.g0.trellis`) without a BF16 router are rejected on both backends identically to bare MTP experts. Add shared host probit math reference helpers and table-driven store-gate and boundary precision tests preserving CUDA BF16 and Metal FP32 weight contracts.
- `scripts`: Count an unterminated trailing line after the final LF in `scripts/hygiene_checks.py` (`check_filesize`) so files with 800 LF-terminated lines plus a nonempty trailing fragment are counted as 801 lines and rejected, and add matching self-test fixtures.
- `runtime`: Stop SSE streaming immediately in `erallm-server` when the final flush (`StreamEmitter::finish`) or an SSE error frame write fails, preventing subsequent `finish_reason`, `usage`, or `[DONE]` frames from being emitted after lost output.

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
