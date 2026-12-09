# Coarse-Grained Backend Seam for Runtime Execution

`erallm-runtime` exposes a single deep **Generation** orchestrator built on a narrow, coarse-grained **Backend** seam (`prefill_step`, `decode_step`, optional `decode_spec_sampled_step`, `reset`, `memory_stats`). Hardware adapters (`erallm-metal`, `erallm-cuda`, and mock test adapters) implement only step execution and never duplicate prompt validation, stop/EOS resolution, timing, cancellation, or deterministic sampling.

## Considered Options

- **Fine-grained per-operator tensor trait (`matmul`, `rmsnorm`, `attention`)**: Rejected because Metal command-buffer batching and CUDA Graph capture require whole-step ownership to avoid host launch overhead and per-op synchronization.
- **Duplicating generation loops inside each backend**: Rejected because sampling, EOS handling, and speculative verification drift across platforms.

## Consequences

- Both `Greedy` (device argmax / native speculative verify) and `Logits` (full-vocabulary FP32 host sampling) lanes are uniform across every backend.
- Adding a new backend (Vulkan, ROCm, CPU) requires implementing one adapter crate at L2 (`scripts/crate_layers.tsv`) and registering its `BackendFactory` in the `erallm` CLI crate (`runtime/crates/erallm/Cargo.toml` and `src/main.rs`), with zero changes to `erallm-server`.
