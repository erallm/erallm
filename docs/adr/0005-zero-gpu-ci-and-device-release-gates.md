# Zero-GPU CI with Signed Device 0-ULP Release Gates

All GitHub Actions workflows are strictly 0-GPU and run exclusively on GitHub-hosted CPU runners (running `--features cuda` Rust clippy/FFI lints on Linux and offline `xcrun metal -Werror` shader compilation + MSL manifest checks on macOS; a dedicated GPU-free CUDA-devel container `nvcc` compile-only CI job is planned, while full `nvcc` archive builds currently execute in the RTX 4090 device gate). Hardware 0-ULP parity and throughput verification on Apple Silicon and NVIDIA GPUs execute as manual/scheduled device release gates whose JSON receipts are archived and linked to releases.

## Considered Options

- **Self-hosted GPU runners attached to pull requests**: Rejected due to supply-chain security risk on public PRs, GPU contention with active research jobs, and flaky runner availability.
- **Skipping CUDA compilation in CI**: Rejected because C++/CUDA header drift goes undetected until manual GPU testing.

## Consequences

- Hygiene checks enforce a hosted-runner allowlist and ban `self-hosted`, `--ignored`, `nvidia-smi`, and `--gpus` in `.github/workflows/`.
- GPU-dependent tests carry `#[ignore]` (Rust) or `@pytest.mark.gpu` (Python) and never silently pass via `is_dir()` skips.
- Every published release must link its archived RTX 4090 and Apple Silicon device gate receipts.
