---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Verify Metal trunk PLE projection membership (affine, raw BF16, and trellis families across base and overlay stores with layer filtering and precedence, keeping MTP separate) before locking process globals or spawning loader workers, reconcile the full per-layer loaded PLE and linear-attention masks after load, resolve `layer_types` fail-closed in `CheckpointConfig` and pass resolved per-layer booleans into Metal layer loading instead of unwrapping raw JSON, and reject out-of-range (`0` or `> num_layers`) explicit 1-based `ple_layer_ids` while preserving omitted preset defaults.
