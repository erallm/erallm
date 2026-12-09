# Release Policy

This document is the release and compatibility contract for EraLLM (`erallm/erallm`): what version numbers mean, what counts as a breaking change, which versions receive fixes, and how deprecations and withdrawals are handled.

## Version numbers

EraLLM uses lockstep Semantic Versioning (`0.MINOR.PATCH` before `1.0.0`, `MAJOR.MINOR.PATCH` at and after `1.0.0`) across all workspace Rust crates (`erallm`, `erallm-format`, `erallm-runtime`, `erallm-assets`, `erallm-tokenizer`, `erallm-metal`, `erallm-cuda`, `erallm-server`), Python packages (`erallm-format`, `erallm-quant`, `erallm-eval`), and Git tags (`v0.X.Y`).

- Until `1.0.0`, **`0.MINOR` is the breaking digit** and **`0.x.PATCH` is a backwards-compatible fix**. Cargo's default caret requirement (`^0.1.0`) enforces this automatically (`>=0.1.0, <0.2.0`).
- PyPI / PEP 440 resolvers do not treat `0.MINOR` as breaking automatically. Internal Python dependencies pin `erallm-format>=0.1.0,<0.2.0`; downstream Python users on `0.x` should pin `~=0.1.0` or `<0.2.0`.
- **On-disk Checkpoint format (`erallm-checkpoint` v1) is versioned independently** from `0.x` software releases. Immutable **Codec** IDs (`trellis-w15`, `affine`, `raw`), the `trellis-w15` codebook digest (`37f72431`), and the `Q4PLES1` container magic are never mutated in place ([ADR-0003](docs/adr/0003-immutable-codec-identifiers.md)). Any published native v1 **Checkpoint** (`format_version: 1`) remains readable across `0.x` and `1.x` releases that support `format_version: 1`.

## What we consider breaking

**Covered by this promise** (matches `AGENTS.md` Rule 7):

- `erallm` CLI subcommands, flags, exit codes, and machine-readable `--json` output schema (`erallm check --json`).
- `erallm-server` OpenAI-compatible HTTP endpoints (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/health`), request/response fields, and sampling defaults.
- Documented environment variables (`ERALLM_CUDA_LIB_DIR`, `ERALLM_QUANT_SITE`, `ERALLM_PYTHON`, `ERALLM_TEST_ASSETS`).
- `erallm-quant` CLI interface and `public_presets.json` schema.
- Public Python symbols exported in top-level `__all__` of `erallm_format`, `erallm_quant`, and `erallm_eval`.
- Public Rust items re-exported from the crate roots of `erallm-format` and `erallm-runtime`.
- Native `erallm-checkpoint` v1 format contract and HuggingFace repository naming (`<BaseModel>-EraLLM-<X.Y>bpw`).

**Not covered (explicit exclusions):**

- Undocumented environment variables, `ERALLM_DEV_*`, and transitional legacy debug knobs.
- Human-readable progress messages, warning prose, or timing formatting written to stdout/stderr.
- Non-public Rust modules, crates not re-exported as stable public APIs, and private Python helpers (underscore-prefixed or absent from `__all__`).
- Behavior explicitly documented as a bug or a security defect.

**Opt-in unstable:**

- `--backend-opt <K=V>` backend-specific overrides.
- Any `ERALLM_DEV_*` environment variable (emits a startup warning to stderr).

A changed default on a covered surface counts as breaking even when signatures do not change and always receives a `CHANGELOG.md` entry. If a break ships accidentally in a patch release, we fix forward with a new patch restoring compatibility rather than re-tagging.

## Runtime support

- **Rust MSRV:** `1.98.1`, declared in workspace `Cargo.toml` (`rust-version`) and pinned in `rust-toolchain.toml`, enforced by the `rust-msrv` CI job. Raising the MSRV ships in a `0.MINOR` release (post-1.0, announced at least one release ahead).
- **Python:** `>=3.11`, declared via `requires-python` in every `pyproject.toml`. CI tests `3.11` and `3.13` in the 0-GPU `python` matrix and `3.12` in `python-torch` and cross-language `conformance` jobs. Dropping a Python version past upstream end-of-life may ship in a `0.MINOR` release announced one release ahead (pip and uv honor `Requires-Python`). Dropping a Python version still supported upstream is breaking.
- **Target platforms:** Linux `x86_64` (0-GPU and NVIDIA CUDA), Linux `aarch64` (0-GPU conformance), and macOS `arm64` (Apple Silicon Metal).

## Pre-releases, channels, and withdrawal

- **Pre-release spelling:** Git tags use `v0.X.Y-rc.N`, crates.io uses `0.X.Y-rc.N`, and PyPI uses normalized PEP 440 `0.X.YrcN` (never build metadata `+...`). Pre-releases are unsupported and are not selected by default Cargo or pip/uv resolution.
- **Immutability:** Published tags, crates.io versions, and PyPI files are immutable. We never delete and re-upload a version number.
- **Withdrawal criteria:** A published version is yanked (`cargo yank` on crates.io, PEP 592 yank on PyPI) only for a security vulnerability, data/checkpoint corruption, or an accidental breaking change shipped as a patch. The yank reason always names the safe upgrade version.

## Release cadence

Feature-based with a maximum gap of 6 weeks for merged user-visible fixes once registry publishing is active. Security fixes ship out of band as soon as ready. We do not publish empty calendar releases.

## Supported versions

| Line | Status | Fixes | Supported until |
|---|---|---|---|
| `0.1.x` | current | all (bugs and security) | superseded by `0.2.0` |
| `< 0.1.0` | unsupported | none | ended at `0.1.0` |

Issues reported against unsupported lines are closed with a link to this table unless they reproduce on the current supported line.

**Capacity note:** EraLLM is currently volunteer-maintained with a release and backport budget of roughly 4 hours per month. Supporting the latest `0.x` line only keeps recurring backport cost near zero while staying inside capacity. A security-only maintenance window for the previous major line will be introduced at `1.0.0` once maintainer capacity supports it.

## Backports

None during `0.x`: bug and security fixes ship as the next patch on the current `0.x` line. Post-`1.0.0`, security backports to the previous major line will be cut from a dedicated `release-<major>.x` branch and listed in the corresponding security advisory.

## Deprecation

- Deprecated Rust APIs carry `#[deprecated(since = "...", note = "...")]`; deprecated Python APIs emit `DeprecationWarning`; deprecated CLI flags print a warning to stderr naming the replacement.
- Every deprecation is announced in `CHANGELOG.md`.
- **Minimum window:** During `0.x`, deprecated items stay for at least one full `0.MINOR` release and at least 90 days before removal. Post-`1.0.0`, deprecated items stay for at least one `MINOR` release and 6 months before removal in the next `MAJOR` release.

## Known past breaks

None (`v0.1.0` is the initial public release).

## Who can cut a release

Today, GitHub releases are cut manually by organization maintainer `@Fanzzzd` via Git tags. Version bumps and `CHANGELOG.md` entries are managed through `.changesets/*.md` fragments and `scripts/release.py` (`check`, `status`, `prepare`), which atomically synchronize `Cargo.toml` (workspace and internal crate pins), all four `pyproject.toml` files, `CITATION.cff`, `CHANGELOG.md`, `Cargo.lock`, and `uv.lock`. Tagging `vX.Y.Z` triggers `.github/workflows/release-binaries.yml` to build and verify 0-GPU release tarballs (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`) with `SHA256SUMS.txt`. Protected tag rulesets, the GitHub `release` environment, and CI OIDC Trusted Publishing (`docs/release_workflows/README.md`) are drafted and pending repository setup before registry publishing goes live. Before `1.0.0`, EraLLM targets at least two release maintainers with phishing-resistant 2FA on GitHub, crates.io, and PyPI.

## Changes to this policy

Material changes to this policy are announced in `CHANGELOG.md` at least one release before taking effect.
