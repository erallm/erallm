# Metal Kernel Evolution Under Checked-In MSL Manifest and 0-ULP Gates

Metal kernels in `erallm-metal` evolve inside the repository under two mechanical invariants: offline compilation of every dumped `.metal` source with `xcrun metal -std=metal3.2 -Wall -Wextra -Werror -fno-fast-math` (with one narrow exception: byte-preserved legacy `main.metal` and `gdnw.metal` pass `-Wno-unused-parameter`, as documented in `runtime/crates/erallm-metal/shaders/MSL_MANIFEST.sha256` and `verify_msl_manifest.sh`, because removing those unused parameters would break byte identity), and comparison against the checked-in MSL SHA-256 manifest (covering both baseline libraries and opt-in generated variants such as `probit_cheap_taper_{stq,w6h}.metal`). Pure refactoring commits must match the manifest bit-for-bit; intentional kernel changes update the manifest in the same commit and require a device 0-ULP gate receipt before release.

## Considered Options

- **Freezing legacy Metal shaders permanently as opaque strings**: Rejected because it blocks prefill/decode kernel optimization and memory-layout improvements.
- **Unchecked ad-hoc shader edits without a manifest**: Rejected because accidental compiler or source drift on macOS is difficult to detect in 0-GPU Linux CI.

## Consequences

- Switching from legacy `evorun` into `erallm` preserves full shader provenance across the clean Git history reset via pre- and post-cutover SHA-256 verification.
- The consolidated macOS `rust-macos` PR job (lint, offline `verify_msl_manifest.sh`, tests, and conformance; superseding the initial separate macOS `rust-lint` / `rust-test` split) is path-filtered to Rust/format/runtime files (`needs.changes.outputs.rust == 'true'`); pushes to `main` run the full matrix unconditionally.
