# Metal Kernel Evolution Under Checked-In MSL Manifest and 0-ULP Gates

Metal kernels in `erallm-metal` evolve inside the repository under two mechanical invariants: offline compilation of every dumped `.metal` source with `xcrun metal -std=metal3.2 -Wall -Wextra -Werror -fno-fast-math`, and comparison against a checked-in MSL SHA-256 manifest. Pure refactoring commits must match the manifest bit-for-bit; intentional kernel changes update the manifest in the same commit and require a device 0-ULP gate receipt before release.

## Considered Options

- **Freezing legacy Metal shaders permanently as opaque strings**: Rejected because it blocks prefill/decode kernel optimization and memory-layout improvements.
- **Unchecked ad-hoc shader edits without a manifest**: Rejected because accidental compiler or source drift on macOS is difficult to detect in 0-GPU Linux CI.

## Consequences

- Switching from legacy `evorun` into `erallm` preserves full shader provenance across the clean Git history reset via pre- and post-cutover SHA-256 verification.
- The consolidated macOS `rust-macos` PR job (lint, offline `verify_msl_manifest.sh`, tests, and conformance; superseding the initial separate macOS `rust-lint` / `rust-test` split) is path-filtered to Rust/format/runtime files (`needs.changes.outputs.rust == 'true'`); pushes to `main` run the full matrix unconditionally.
