# Language-Neutral Format Data and Checked-In Conformance Artifacts

The canonical source of truth for every **Codec** codebook is language-neutral data under `format/` (such as `format/codecs/trellis-w15/table.json`), while binary container layouts such as `Q4PLES1` are specified in normative prose contracts (`format/containers/q4ples1/CONTAINER.md`) with independent Rust and Python validators. Checked-in `@generated` source tables for Rust, Python, and CUDA are produced by `scripts/gen_format.py` and verified for zero drift in CI, while deterministic **Conformance Vectors** under `format/vectors/` enforce cross-language manifest, `Q4PLES1` container, and codebook-digest conformance across Python and Rust (bit-exact decoded FP32 weight vectors are planned).

## Considered Options

- **Hand-maintained copies across Rust, Metal, CUDA, and Python**: Rejected because four separate copies drifted silently whenever only a 32-bit digest prefix was checked.
- **Generating tables inside `build.rs` by reading paths outside the crate**: Rejected because published crates must remain self-contained for `cargo package` and offline builds.
- **Embedding a Rust verifier source file inside Python**: Rejected because spawning ad-hoc Cargo builds from Python bypasses `clippy`, lockfiles, and clean CLI contracts.

## Consequences

- Both Python (`erallm-format`) and Rust (`erallm-format`) are implementations under test against `format/vectors/MANIFEST.json`.
- End-to-end checkpoint validation uses the compiled CLI (`erallm check --checkpoint <dir> --json`) rather than source-level bridges.
- Bit-exact verification requires pinning floating-point reduction order and compiling C++ reference decoders with `-ffp-contract=off`.
