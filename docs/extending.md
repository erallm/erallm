# Extending EraLLM

Three minimal, 0-GPU-verifiable recipes for extending EraLLM while preserving its bounded contexts ([ADR-0001](adr/0001-monorepo-bounded-contexts.md)), immutable codec contract ([ADR-0003](adr/0003-immutable-codec-identifiers.md)), and coarse backend seam ([ADR-0006](adr/0006-coarse-backend-seam.md)).

Before editing, run `./scripts/check.sh fast` (or `just check`) so you have a clean baseline.

---

## Recipe 1: Add a new model architecture

1. **Declare the architecture schema in `format/` (L0 leaf):**
   - Update checkpoint manifest validation in `format/rust/src/validate.rs` (schema types in `format/rust/src/lib.rs`) and `format/python/src/erallm_format/manifest.py` so both languages agree on required tensor names, norms (`norm_convention`), and hyperparameters.
   - Extend `generate_vectors()` in `format/python/src/erallm_format/vectors.py` to emit a tiny synthetic fixture directory under `format/vectors/` (keeping total weight bytes small enough for fast 0-GPU CI) and include its files in `format/vectors/MANIFEST.json`. Do not hand-edit `MANIFEST.json` (`test_checked_in_vectors_match_deterministic_regeneration` asserts it matches `generate_vectors()`); regenerate it with:
     ```bash
     uv run python -c "from pathlib import Path; from erallm_format.vectors import generate_vectors; generate_vectors(Path('format/vectors'))"
     ```
2. **Add quantizer adapter in `quant/`:**
   - Map Hugging Face module paths to canonical checkpoint tensor keys without importing `runtime/` or `eval/`.
   - Add a CPU unit test under `quant/tests/` verifying manifest emission and round-trip validation via `erallm_format`.
3. **Wire runtime dispatch in `runtime/`:**
   - Handle the architecture tag in `runtime/crates/erallm-runtime/src/` (keeping `#![forbid(unsafe_code)]`) and delegate per-step execution across the coarse `StepDevice` trait (`erallm-runtime` -> `erallm-metal` / `erallm-cuda`).
4. **Verify (0-GPU):**
   ```bash
   cargo test --locked -p erallm-format -p erallm-runtime
   uv run pytest format/python/tests quant/tests -m "not gpu and not torch"
   ./scripts/check.sh full
   ```

---

## Recipe 2: Add a new immutable Codec ID

Existing codec IDs (`trellis-w15`, `affine`, `raw`), the `trellis-w15` codebook digest (`37f72431`), and the `Q4PLES1` container magic are immutable ([ADR-0003](adr/0003-immutable-codec-identifiers.md)). Never edit existing codebook tables in place.

1. **Create a new codec definition directory:**
   - Add `format/codecs/<new-codec-id>/CODEC.md` and `format/codecs/<new-codec-id>/table.json`.
2. **Extend the code generator (`scripts/gen_format.py`):**
   - Emit `@generated` tables for Rust (`format/rust/src/`), Python (`format/python/src/erallm_format/`), and CUDA (`runtime/crates/erallm-cuda/csrc/`) from `table.json`.
   - Run `python3 scripts/gen_format.py` and confirm `python3 scripts/gen_format.py --check` reports zero drift.
3. **Register codec validation & conformance vectors:**
   - Add the new codec ID to Rust and Python manifest validators plus cross-language pack/unpack conformance tests in `format/rust/tests/` and `format/python/tests/`.
   - Keep `erallm-format` a strict L0 leaf with `#![forbid(unsafe_code)]`.
4. **Verify (0-GPU):**
   ```bash
   uv run python scripts/gen_format.py --check
   cargo test --locked -p erallm-format
   uv run pytest format/python/tests
   ```

---

## Recipe 3: Add a new hardware backend crate

Runtime backends plug in behind the coarse token-step boundary defined in [ADR-0006](adr/0006-coarse-backend-seam.md) (`StepDevice` and `BackendFactory`) and live at layer `L2` in `scripts/crate_layers.tsv`.

1. **Open an RFC first:**
   - New hardware backends are cross-cutting; start with the [RFC / Architecture Proposal](../.github/ISSUE_TEMPLATE/rfc.yml) template so ownership and 0-GPU CI coverage are agreed upfront.
2. **Create an `L2` backend crate under `runtime/crates/erallm-<backend>/`:**
   - Add the crate to root `Cargo.toml` `[workspace.members]` and `[workspace.dependencies]` (with `[lints] workspace = true` in the crate's `Cargo.toml`).
   - Register `erallm-<backend> 2` in `scripts/crate_layers.tsv` and update the layer table in [docs/ARCHITECTURE.md](ARCHITECTURE.md) (enforced by `scripts/hygiene_checks.py dag`).
   - Depend only downward on `L0`/`L1` crates (`erallm-format`, `erallm-runtime`). Zero Python/PyTorch/Triton files or references may appear under `runtime/`.
3. **Implement the coarse seam and wire the CLI (`L3`):**
   - Implement `StepDevice` and `BackendFactory` in `erallm-<backend>`.
   - Register the backend factory in `default_catalog()` inside `runtime/crates/erallm/src/main.rs`.
   - Gate the dependency in `runtime/crates/erallm/Cargo.toml` behind an explicit Cargo feature so default 0-GPU builds stay portable across Linux, macOS, and Windows.
   - Add a 0-GPU compile and unit-test path in `.github/workflows/ci.yml` (hosted runners only per [ADR-0005](adr/0005-zero-gpu-ci-and-device-release-gates.md)).
4. **Verify (0-GPU):**
   ```bash
   uv run python scripts/hygiene_checks.py dag .
   uv run python scripts/hygiene_checks.py no-python .
   ./scripts/check.sh full
   ```
