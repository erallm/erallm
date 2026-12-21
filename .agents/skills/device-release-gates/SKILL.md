---
name: device-release-gates
description: Run EraLLM's 0-GPU CI checks, offline Metal MSL manifest verification, and RTX 4090 / Apple Silicon hardware release gates before merging runtime, kernel, or checkpoint changes, running device re-benchmarks, or publishing performance claims.
---

# EraLLM Release Gates

CI in `.github/workflows/ci.yml` is strictly 0-GPU (ADR-0005). Follow this workflow for every runtime, kernel, checkpoint release change, device re-benchmark, or performance claim.

## 1. Local 0-GPU Gate (mandatory before PR)

```bash
./scripts/check.sh full
```

This verifies generated format tables, Rust 4-layer DAG, `#![forbid(unsafe_code)]` on safe crates, zero Python under `runtime/`, Python import boundaries, `<= 800`-line hard file limit, privacy/codename blacklist, formatting, `clippy -D warnings`, `pyright`, `pytest`, and cross-language conformance.

## 2. Offline Metal MSL Gate (macOS, 0-GPU, ADR-0007)

Whenever touching `runtime/crates/erallm-metal/` or `format/`:

```bash
cargo build --locked --release --bin erallm
./runtime/crates/erallm-metal/shaders/verify_msl_manifest.sh
```

The verifier asserts an exact set match (no extra, missing, or duplicate `.metal` files) against `MSL_MANIFEST.sha256`, checks every SHA-256 digest in that manifest, and compiles every shader offline via `xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -Werror -fno-fast-math`. Any deliberate shader change updates `MSL_MANIFEST.sha256` and requires a Metal device parity + throughput receipt.

## 3. Hardware Device Gates (RTX 4090 CUDA & Apple Silicon Metal)

Before claiming parity or throughput changes on a release checkpoint:

1. **Checkpoint validation and identity**: run `erallm check --checkpoint <dir> --json` (checks format contract and codebook digest `37f72431`), and hash `manifest.json` with `shasum -a 256 <dir>/manifest.json` (or `sha256sum`) to pin the exact checkpoint identity.
2. **CUDA gate (RTX 4090)**: build and test with explicit `--features cuda`:
   ```bash
   cargo build --locked --release -p erallm --features cuda
   cargo clippy --locked -p erallm-cuda --features cuda --all-targets -- -D warnings
   cargo test --locked -p erallm-cuda --features cuda --release
   ```
   Run `--backend cuda` across `--speculative` modes (`off`, `pld`, `mtp`, `mtp+pld`, `auto`) on pinned prompts, capture the resolved speculative mode printed at startup, and record greedy parity and warm decode throughput.
3. **Metal gate (Apple Silicon)**: build `cargo build --locked --release --bin erallm`, run explicit ignored asset tests with `ERALLM_TEST_ASSETS` set (verify executed test count > 0; missing assets fail closed), run `--backend metal` across `--speculative` modes (`auto`, `mtp+pld`, `mtp`, `pld`, `off`), and distinguish exact kernel reference checks from token-level greedy parity (documenting any `M=1` FP16 near-tie boundary).
4. **OpenAI HTTP contract**: verify `/v1/chat/completions` and `/v1/completions` for unseeded `T > 0` randomness, SSE `stream_options.include_usage` (choice frames with `"usage": null`, then separate `"choices": []` usage frame before `[DONE]`), and `400 invalid_request_error` on unsupported fields such as `n > 1`.
5. **Receipts, claim discipline, and surface handoff**: archive and link the RTX 4090 and Apple Silicon JSON receipts (ADR-0005). Bind every reported or published claim to full checkpoint identity (full `manifest.json` SHA-256 plus its prefix, and Hugging Face repo + revision if published), exact protocol (hardware, prompt/token scope, speculative mode, run count), and the receipt path (`CONTRIBUTING.md`). Whenever results update published metrics, Model Cards, `README.md`, or `website/`, hand off to [docs/release_workflows/README.md](../../../docs/release_workflows/README.md) through verification and live checks.
