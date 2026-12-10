---
bump: patch
category: fixed
scopes: [runtime, quant, format, docs, scripts]
---

Fix graceful `SIGINT`/`SIGTERM` shutdown on Metal `erallm serve`, recursive Hugging Face snapshot materialization for nested checkpoint shards, CUDA bundle-view provenance lifetime and unaligned host upload handling, CUDA Linux/aarch64 `build.rs` target detection, `erallm-assets` checked size arithmetic, `Q4PLES1` per-head codebook verification, empty calibration-pool guards, and strict changeset frontmatter validation. Optimize Metal MoE/FRT1 load I/O, runtime sampler/logprobs and BPE hot paths, and `ple_table.bin` SHA-256 deduplication; prune dead Metal/quant code and align release and API docs.
