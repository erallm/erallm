# EraLLM Agent & Contributor Guide

Read [GLOSSARY-MAP.md](GLOSSARY-MAP.md) and the relevant context `GLOSSARY.md` before changing domain types, public interfaces, or documentation.

For software releases, checkpoint publication, benchmark refreshes, or website and Model Card syncs, follow [the release workflow](docs/release_workflows/README.md) through verification and handoff.

## Repository Rules

1. **Ubiquitous language**: Use canonical terms from [GLOSSARY-MAP.md](GLOSSARY-MAP.md) and context glossaries. Avoid bare `spec` (write `speculative` for speculative decoding, `format contract` for normative specs, and explicit **Codec** IDs such as `trellis-w15`). Use bare `model` ONLY for mainstream ecosystem-aligned public names (`--served-model-name`, positional `<MODEL>`, OpenAI `model` field, `model-*-of-*.safetensors`); prefer glossary terms (**Checkpoint**, **Reference Model**, **Architecture**) elsewhere. On the interop surface, rule 6 overrides glossary `_Avoid_` lists.
2. **Bounded-context dependency direction**:
   - `format/` is a strict leaf with zero dependencies on `quant/`, `runtime/`, or `eval/`.
   - `quant/` depends only on `format/` (`python3 scripts/hygiene_checks.py py-imports .` enforces `erallm_format`/`erallm_quant`/`erallm_eval` import boundaries). Never import `runtime/`.
   - `runtime/` depends only on `format/`. Zero Python/PyTorch/Triton code is permitted under `runtime/`.
   - `eval/` reads **Manifest** metadata via `format/` and drives `runtime/` only through the CLI + file process seam (identical to third-party **Baselines**).
3. **Format single source of truth**: Never hand-copy codebook tables. Edit `format/codecs/<codec>/table.json` and regenerate artifacts via `python3 scripts/gen_format.py`. Never mutate immutable codec IDs or container magics in place; define a new ID/version instead.
4. **0-GPU CI & local hygiene**:
   - Run `./scripts/check.sh fast` before committing and `./scripts/check.sh full` before opening a PR.
   - Zero `/tmp` paths in source, tests, or scripts (use ignored repo-local paths under `target/ref_audit/`).
   - Zero GPU execution in CI workflows.
   - Zero host-specific or private paths (`/Users/...`, `/home/...`, `/mnt/...`, `file://`, `.t3/`, `.lan`, RFC1918 IPs).
   - Hard source-file limit: `<= 800` lines across `.rs`, `.py`, `.cu`, `.cuh`, `.cpp`, `.h` with zero allowlist exceptions.
5. **Repo-local skills & ADRs**: Repo-native operational skills live in `.agents/skills/` (`format-and-conformance`, `device-release-gates`). Record a new ADR in `docs/adr/` only when a decision is hard to reverse, surprising without context, and the result of a real trade-off.
6. **Ecosystem-aligned interop surface**: CLI flags and subcommands, HTTP endpoints and fields, and their defaults follow mainstream names before glossary names.
   - OpenAI API fields and semantics are copied verbatim (`model`, `max_completion_tokens`, `seed`, `stream_options.include_usage`). Unseeded sampling is random; sampling defaults come from the checkpoint `generation_config.json`.
   - Before naming or changing a public CLI flag, HTTP field, or environment variable, check vLLM, SGLang, llama.cpp, mlx-lm, and OpenAI first and adopt the established name (`<MODEL>` positional, `--served-model-name`, `--max-model-len` with `--max-seq` as a deprecated alias). When precedents differ, OpenAI wins for HTTP, vLLM for `serve` flags, and llama.cpp/ollama for `run`. Give the reason in the PR when you diverge.
   - Never ship a bare boolean flag for a concept that may later need a value; use an enum (`--speculative <auto|off|...>`). Boolean flags reject `--flag=value` forms they cannot parse.
7. **Public surface contract**: The public surface is the `erallm` CLI (flags, help, exit codes), `erallm-server` HTTP endpoints, fields and defaults, documented environment variables (the README list, each tagged `runtime`, `build`, `python`, or `test`, and each with a reader in code), the `erallm-format`, `erallm-quant`, and `erallm-eval` CLIs and `public_presets.json`, Python top-level `__all__`, Rust `pub` items of `erallm-format` and `erallm-runtime`, format and codec IDs, and HuggingFace repository names (`<BaseModel>-EraLLM-<X.Y>bpw`).
   - A PR that changes it updates CLI/Python snapshots or registries, `README.md`, Model Cards under `docs/hf_model_cards/`, and docs in the same PR so CI gates stay green. A changed default also gets a `CHANGELOG.md` entry.
   - One flag, one meaning: a public option behaves identically on every real **Backend**. A backend that cannot honor an explicit value returns an error. Only the value `auto` may downgrade, and the resolved value is printed at startup during device load. Backends consume the resolved load configuration and never re-derive public behavior from environment variables.
   - Commands shown in `README.md`, Model Cards under `docs/hf_model_cards/`, and `website/` run against the current code (mock **Backend** is fine) or are labeled as planned.
   - Structs and enums re-exported from the crate root of `erallm-format` and `erallm-runtime` are `#[non_exhaustive]` or keep fields private.
8. **Environment variables, internal names, enforcement**: Runtime code reads environment variables only through the runtime env registry. Only the 5 documented `ERALLM_*` variables in `README.md` (`ERALLM_API_KEY`, `ERALLM_CUDA_LIB_DIR`, `ERALLM_QUANT_SITE`, `ERALLM_PYTHON`, `ERALLM_TEST_ASSETS`) are supported; any other `ERALLM_*` variable (plus the shrinking legacy debug set checked by `runtime/crates/erallm/src/env_knobs.rs`) stays undocumented, is unstable, and emits `warning: unstable dev knob <NAME> is set` to stderr at CLI startup. Never add `Q38_*`, unprefixed, or legacy-alias variables; the legacy set may only shrink. Research codenames never appear in CLI flags, help text, HTTP fields, public JSON, or user docs; the authoritative codename regex lives in `scripts/commit_check.py` and is enforced across public-surface files by `scripts/surface_checks.py` and `scripts/hygiene_checks.py` (ADRs may cite codenames as history). When you add or rely on a rule in this file or an ADR, add or name its check in `scripts/hygiene_checks.py`, clippy config, or a test; a rule without a check is a backlog item, not a guarantee.

## Rule Enforcement Table

| Rule / ADR Invariant | Mechanical Enforcer |
|---|---|
| Bounded-context DAG & leaf `format/` (static + dynamic Python imports) | `scripts/hygiene_checks.py dag`, `scripts/hygiene_checks.py py-imports`, `scripts/hygiene_checks.py no-python` |
| Native v1 checkpoint layout, legacy sidecars/names, EOS parity, PLE topology, `norm_convention`, Safetensors headers, `Q4PLES1` scales | `erallm-format` (Rust & Python `open_checkpoint` / `validate_manifest`), `erallm-assets::Q4Ples1Header`, `erallm-quant` Stage D verifier, `erallm_eval.inspect_checkpoint_manifest` |
| Immutable `trellis-w15` (`window_bits = 15`, digest `37f72431`) & CUDA switch zero-drift | `scripts/gen_format.py --check`, `format/rust/tests/conformance_vectors.rs`, `format/python/tests/test_format_conformance.py` |
| Hosted-runner allowlist (direct + `strategy.matrix` / `include`) & mandatory `ci-summary` | `scripts/hygiene_checks.py config`, `.github/workflows/ci.yml` (`ci-summary`) |
| 0-GPU CI & `#[ignore]` on GPU Metal tests | `scripts/hygiene_checks.py privacy`, `cargo test --workspace --release --offline` |
| Public surface, release lockstep, CLI snapshots, HF Model Cards, measured presets | `scripts/release.py check`, `scripts/surface_checks.py` (`commands --check`, `terms`, `site-commands`, `site-content`), `scripts/metrics_checks.py check`, `erallm_quant.config.presets`, `runtime/crates/erallm/tests/cli_help.rs` |
| Coarse `StepDevice` seam (prompt OOV & reciprocal `StepMode` lane check) | `erallm_runtime::types::validate_prompt_ids`, `GenerationDriver`, `runtime/crates/erallm-runtime/tests/step_seam_regressions.rs` |
| Metal MSL manifest exact set & `-Werror` compile gate | `runtime/crates/erallm-metal/shaders/verify_msl_manifest.sh` (narrow `-Wno-unused-parameter` exception on byte-preserved `main.metal` & `gdnw.metal`) |
| Hard 800-line source cap, privacy, zero-`/tmp`, conventional commits | `scripts/hygiene_checks.py filesize`, `scripts/hygiene_checks.py privacy`, `scripts/commit_check.py` |
