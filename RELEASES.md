# Release Policy

This document is the release and compatibility contract for EraLLM (`erallm/erallm`): what version numbers mean, what counts as a breaking change, which versions receive fixes, and how deprecations and withdrawals are handled.

## Version numbers

EraLLM uses lockstep Semantic Versioning (`0.MINOR.PATCH` before `1.0.0`, `MAJOR.MINOR.PATCH` at and after `1.0.0`) across all workspace Rust crates (`erallm`, `erallm-format`, `erallm-runtime`, `erallm-assets`, `erallm-tokenizer`, `erallm-metal`, `erallm-cuda`, `erallm-server`), Python packages (`erallm`, `erallm-format`, `erallm-quant`, `erallm-eval`), and Git tags (`v0.X.Y`).

- Until `1.0.0`, **`0.MINOR` is the breaking digit** and **`0.x.PATCH` is a backwards-compatible fix**. Cargo's default caret requirement (`^0.3.0`) enforces this automatically (`>=0.3.0, <0.4.0`).
- PyPI / PEP 440 resolvers do not treat `0.MINOR` as breaking automatically. Internal Python dependencies pin `erallm-format>=0.3.0,<0.4.0` (the current lockstep `0.3.x` release); downstream Python users on `0.x` should pin `~=0.3.0` or `<0.4.0`.
- **On-disk Checkpoint format (`erallm-checkpoint` v1) is versioned independently** from `0.x` software releases. Immutable **Codec** IDs (`trellis-w15`, `affine`, `raw`), the `trellis-w15` codebook digest (`37f72431`), and the `Q4PLES1` container magic are never mutated in place ([ADR-0003](docs/adr/0003-immutable-codec-identifiers.md)). Any published native v1 **Checkpoint** (`format_version: 1`) remains readable across `0.x` and `1.x` releases that support `format_version: 1`.

## What we consider breaking

**Covered by this promise** (matches `AGENTS.md` Rule 7):

- `erallm` CLI subcommands, flags, exit codes, and machine-readable `--json` output schemas (`erallm check --json`, `erallm bench --json` NDJSON).
- `erallm-server` OpenAI-compatible HTTP endpoints (`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, `/v1/completions`, `/health`, `/v1/health`), request/response fields, and sampling defaults.
- Documented environment variables (`ERALLM_API_KEY`, `ERALLM_CUDA_LIB_DIR`, `ERALLM_QUANT_SITE`, `ERALLM_PYTHON`, `ERALLM_TEST_ASSETS`).
- `erallm-format`, `erallm-quant`, and `erallm-eval` CLI interfaces and `public_presets.json` schema.
- Public Python symbols exported in top-level `__all__` of `erallm_format`, `erallm_quant`, and `erallm_eval`.
- Public Rust items re-exported from the crate roots of `erallm-format` and `erallm-runtime`.
- Native `erallm-checkpoint` v1 format contract and HuggingFace repository naming (`<BaseModel>-EraLLM-<X.Y>bpw`).

**Not covered (explicit exclusions):**

- Undocumented environment variables, including any `ERALLM_*` variable outside the documented 5-variable allowlist and transitional legacy debug knobs.
- Human-readable progress messages, warning prose, or timing formatting written to stdout/stderr.
- Non-public Rust modules, crates not re-exported as stable public APIs, and private Python helpers (underscore-prefixed or absent from `__all__`).
- Behavior explicitly documented as a bug or a security defect.

**Opt-in unstable:**

- `--backend-opt <K=V>` backend-specific overrides.
- Any undocumented `ERALLM_*` variable outside the allowlist (`ERALLM_API_KEY`, `ERALLM_CUDA_LIB_DIR`, `ERALLM_QUANT_SITE`, `ERALLM_PYTHON`, `ERALLM_TEST_ASSETS`) or transitional legacy debug knob checked by `runtime/crates/erallm/src/env_knobs.rs` (emits `warning: unstable dev knob <NAME> is set` to stderr at CLI startup).

A changed default on a covered surface counts as breaking even when signatures do not change and always receives a `CHANGELOG.md` entry. If a break ships accidentally in a patch release, we fix forward with a new patch restoring compatibility rather than re-tagging.

## Runtime support

- **Rust MSRV:** `1.98.1`, declared in workspace `Cargo.toml` (`rust-version`) and pinned in `rust-toolchain.toml`, enforced by the `rust-msrv` CI job. Raising the MSRV ships in a `0.MINOR` release (post-1.0, announced at least one release ahead).
- **Python:** `>=3.11`, declared via `requires-python` in every `pyproject.toml`. CI tests `3.11` and `3.13` in the 0-GPU `python` matrix and `3.12` in `python-torch` and cross-language `conformance` jobs. Dropping a Python version past upstream end-of-life may ship in a `0.MINOR` release announced one release ahead (pip and uv honor `Requires-Python`). Dropping a Python version still supported upstream is breaking.
- **Target platforms:** Linux `x86_64` (0-GPU `-nocuda` and NVIDIA CUDA 12.8 static-`cudart` + companion cuBLAS runtime; prebuilt Linux binaries require `glibc >= 2.39`, e.g., Ubuntu 24.04+), Linux `aarch64` (0-GPU conformance; `glibc >= 2.39`), macOS `arm64` (Apple Silicon Metal), and Windows `x86_64` (0-GPU `-nocuda` and NVIDIA CUDA 12.8 static-`cudart` + companion cuBLAS runtime; see [docs/windows-cuda.md](docs/windows-cuda.md)). Older Linux distributions can build from source with `cargo install --locked erallm`.
- **Release integrity:** Stable releases publish `SHA256SUMS.txt`, a deterministic CycloneDX 1.5 SBOM (`erallm-vX.Y.Z-sbom.cdx.json` starting after `v0.3.0`), and GitHub SLSA build provenance attestations (`gh attestation verify`). Releases missing verified ADR-0005 / ADR-0007 RTX 4090 (CUDA) and Apple Silicon (Metal) device gate receipts (`eval/published/release_gates/vX.Y.Z.json`) remain marked as GitHub pre-releases until receipts land.

## Pre-releases, channels, and withdrawal

- **Pre-release spelling:** Git tags use `v0.X.Y-rc.N`, crates.io uses `0.X.Y-rc.N`, and PyPI uses normalized PEP 440 `0.X.YrcN` (never build metadata `+...`). Pre-releases are unsupported and are not selected by default Cargo or pip/uv resolution.
- **Immutability:** Published tags, crates.io versions, and PyPI files are immutable. We never delete and re-upload a version number.
- **Withdrawal criteria:** A published version is yanked (`cargo yank` on crates.io, PEP 592 yank on PyPI) only for a security vulnerability, data/checkpoint corruption, or an accidental breaking change shipped as a patch. The yank reason always names the safe upgrade version.

## Release cadence

Feature-based with a maximum gap of 6 weeks for merged user-visible fixes. Security fixes ship out of band as soon as ready. We do not publish empty calendar releases.

## Supported versions

| Line | Status | Fixes | Supported until |
|---|---|---|---|
| `0.3.x` | current | all (bugs and security) | superseded by `0.4.0` |
| `< 0.3.0` | unsupported | none | ended at `0.3.0` |

Issues reported against unsupported lines are closed with a link to this table unless they reproduce on the current supported line.

**Capacity note:** EraLLM is currently volunteer-maintained with a release and backport budget of roughly 4 hours per month. Supporting the latest `0.x` line only keeps recurring backport cost near zero while staying inside capacity. A security-only maintenance window for the previous major line will be introduced at `1.0.0` once maintainer capacity supports it.

## Backports

None during `0.x`: bug and security fixes ship as the next patch on the current `0.x` line. Post-`1.0.0`, security backports to the previous major line will be cut from a dedicated `release-<major>.x` branch and listed in the corresponding security advisory.

## Deprecation

- Deprecated Rust APIs carry `#[deprecated(since = "...", note = "...")]`; deprecated Python APIs emit `DeprecationWarning`; deprecated CLI flags print a warning to stderr naming the replacement.
- Every deprecation is announced in `CHANGELOG.md`.
- **Minimum window:** During `0.x`, deprecated items stay for at least one full `0.MINOR` release and at least 90 days before removal. Post-`1.0.0`, deprecated items stay for at least one `MINOR` release and 6 months before removal in the next `MAJOR` release.

### Active `0.3.x` Deprecations

The following `0.1.x` surfaces remain deprecated on the `0.3.x` line (removal occurs no earlier than 90 days and one full `0.MINOR` cycle after deprecation warnings landed, i.e., `>=0.4.0`):

| Surface | Deprecated item | Replacement / target behavior |
|---|---|---|
| `erallm` CLI (`run`, `serve`, `bench`) | `--max-seq <n>` (warns since `v0.1.3`) | Superseded by `--max-model-len <n>` (kept as compatibility alias during deprecation window). |
| `erallm` CLI (`run`, `serve`, `bench`) | `--checkpoint <dir>` (warns since `v0.1.3`) | Positional `<MODEL>` argument (`erallm check --checkpoint <dir>` stays supported). |
| `erallm serve` | `--served-name <id>` (warns since `v0.1.3`) | `--served-model-name <id>`. |
| `erallm run` | Legacy defaults (`--prompt "Hello"` warns since `v0.1.3`; greedy `--temperature 0`, `--max-tokens 128`, fixed seed) | Require explicit prompt or stdin; inherit sampling defaults from checkpoint `generation_config.json` with unseeded random sampling and full-context generation budget. |
| `erallm` CLI | Uniform exit code `1` for all failures | Distinct structured exit codes separating CLI usage errors (`2`), runtime/checkpoint failures (`1`), and signal termination (`130`/`143`). |
| `erallm-server` HTTP API | Integer HTTP status in `error.code` (e.g. `400`, `404`) | OpenAI-aligned string error codes (e.g. `"context_length_exceeded"`, `"invalid_request_error"`) or `null`. |
| Python `erallm_format.__all__` | Internal codec and container wire constants (`TRELLIS_W15_TABLE`, `WINDOW_*`, `RATE_N_*`, `Q4PLES1_*`, `ALLOWED_*`, `MAX_RAGGED_GROUPS`, etc.) | Narrow top-level `erallm_format.__all__` to high-level checkpoint types, validators, and codec IDs; internal wire constants remain importable from explicit submodules. |

## Known past breaks

None (`v0.1.0` is the initial public release).

## Who can cut a release

Today, GitHub releases are cut by organization maintainer `@Fanzzzd` via Git tags. For the operational release, checkpoint publication, benchmark refresh, and website sync procedure, follow [docs/release_workflows/README.md](docs/release_workflows/README.md). Before `1.0.0`, EraLLM targets at least two release maintainers with phishing-resistant 2FA on GitHub, crates.io, and PyPI.

## Changes to this policy

Material changes to this policy are announced in `CHANGELOG.md` at least one release before taking effect.
