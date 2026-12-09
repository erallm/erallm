# Immutable Codec Identifiers and Clean On-Disk Naming

Once a **Codec** ID, **Codebook** digest, or container magic is written into a published **Checkpoint**, its binary semantics are permanently immutable. Any incompatible encoding or layout change must allocate a new **Codec** ID or increment **Format Version**. All public **Manifests** use clean, mechanism-descriptive identifiers (`format: "erallm-checkpoint"`, `format_version: 1`, `codec: "trellis-w15"`) with zero legacy naming in filenames, keys, or shard metadata; public readers accept only native v1 checkpoints and reject unknown formats or versions fail-closed.

## Considered Options

- **Reusing legacy filenames and container magics or keeping an opt-in legacy compatibility alias table in public readers**: Rejected because on-disk identifiers and dual-format parsers become permanent compatibility debt the moment weights are uploaded to public hubs.
- **Mutating an existing codec table in place**: Rejected because silent bit drift breaks reproducibility for published checkpoints and papers.

## Consequences

- Readers reject unknown **Format Version**, legacy layouts, or mismatched **Codebook** digests fail-closed.
- Any one-off lossless migration from pre-release internal exports lives outside the public repository.
