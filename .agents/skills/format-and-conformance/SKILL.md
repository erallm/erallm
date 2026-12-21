---
name: format-and-conformance
description: Modify EraLLM's language-neutral format contract, codebook tables, Q4PLES1 container spec, or cross-language conformance checks across Rust, Python, and CUDA without breaking immutable codec invariants.
---

# Format and Conformance Changes

Follow this procedure whenever editing `format/`, `scripts/gen_format.py`, or cross-language checkpoint parsers.

## Hard invariants (ADR-0002, ADR-0003)

1. `format/` is a strict leaf (`L0`): zero workspace or cross-context imports (`erallm_quant`, `erallm_runtime`, `erallm_eval`).
2. Never mutate an existing immutable **Codec** ID (`trellis-w15`, `affine`, `raw`), **Codebook** digest (`37f72431`), or container magic (`Q4PLES1\0`) in place. Define a new codec ID or container version instead; adding a new codec also requires registering its input/output paths in `scripts/gen_format.py`.
3. Never hand-edit `@generated` source tables (`format/rust/src/trellis_w15_table.rs`, `format/python/src/erallm_format/_trellis_w15_table.py`, `runtime/crates/erallm-cuda/csrc/include/trellis_w15_table.cuh`).

## Procedure

1. Edit the normative spec (`format/FORMAT.md`, `format/codecs/*/CODEC.md`, `format/containers/*/CONTAINER.md`) and language-neutral source data (`format/codecs/<codec>/table.json`).
2. Regenerate all derived tables:
   ```bash
   python3 scripts/gen_format.py
   python3 scripts/gen_format.py --check
   ```
3. If conformance vector inputs change, regenerate and verify `format/vectors/MANIFEST.json` via `format/python/tests/test_format_conformance.py`.
4. Update both `format/rust` (`erallm-format`) and `format/python` (`erallm-format`) readers/validators, keeping crate-root public structs/enums `#[non_exhaustive]` or with private fields (`AGENTS.md` Rule 7).
5. Verify cross-language conformance and hygiene locally (0-GPU):
   ```bash
   ./scripts/check.sh full
   ```
   Confirm `gen-format`, `dag`, `py-imports`, `conformance-cli`, Python `format/python/tests`, and Rust `erallm-format` tests all pass. On macOS, also run `./runtime/crates/erallm-metal/shaders/verify_msl_manifest.sh` (see `device-release-gates`).
6. **Release handoff (conditional)**: if the change alters published checkpoint identity, compatibility guarantees, or public format documentation, follow [docs/release_workflows/README.md](../../../docs/release_workflows/README.md) to sync public surfaces and release metadata.
