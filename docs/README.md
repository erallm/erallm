# EraLLM Documentation Index

Entry point for users, operators, and contributors. All public docs are checked for broken local links (`scripts/check_links.py`), command parity (`docs/contract/commands.lock`), and glossary alignment (`GLOSSARY-MAP.md`).

## Getting started & installation

- [Quickstart (5-minute 0-GPU walkthrough)](quickstart.md): install `erallm`, verify the conformance checkpoint, run local generation, and query the HTTP server.
- [Windows x64 CUDA 12 guide](windows-cuda.md): prebuilt Windows ZIPs, companion cuBLAS runtime DLLs, and source builds with MSVC + CUDA 12.8.
- [OpenAI-compatible clients & editors](clients.md): connect Python/Node SDKs, curl, and IDE assistants to `erallm serve`.
- [Verified installer scripts](../scripts/install.sh) ([PowerShell](../scripts/install.ps1)) and [OCI containerfiles](../packaging/docker/Dockerfile): SHA-256-verified binary installs and container builds.

## Architecture & extension guides

- [System Architecture & 4-Layer Rust DAG](ARCHITECTURE.md): bounded contexts (`format/`, `quant/`, `runtime/`, `eval/`) and crate dependency rules.
- [Extending EraLLM](extending.md): step-by-step 0-GPU recipes for adding a model architecture, an immutable codec ID, or a new runtime backend.
- [Glossary Map](../GLOSSARY-MAP.md): canonical ubiquitous language across [format](../format/GLOSSARY.md), [quant](../quant/GLOSSARY.md), [runtime](../runtime/GLOSSARY.md), and [eval](../eval/GLOSSARY.md).

## Specifications & contracts

- [Checkpoint Format v1 (`erallm-checkpoint`)](../format/FORMAT.md)
- [`trellis-w15` Codec Specification](../format/codecs/trellis-w15/CODEC.md)
- [`Q4PLES1` Container Specification](../format/containers/q4ples1/CONTAINER.md)
- [Quantization Policy & Presets](../quant/README.md)
- [CLI Command Lock](contract/commands.lock)

## Architecture Decision Records (ADRs)

- [ADR-0001: Monorepo Bounded Contexts](adr/0001-monorepo-bounded-contexts.md)
- [ADR-0002: Format Contract and Conformance](adr/0002-format-contract-and-conformance.md)
- [ADR-0003: Immutable Codec Identifiers](adr/0003-immutable-codec-identifiers.md)
- [ADR-0004: Single-Brand Public Surface](adr/0004-single-brand-public-surface.md)
- [ADR-0005: Zero-GPU CI and Device Release Gates](adr/0005-zero-gpu-ci-and-device-release-gates.md)
- [ADR-0006: Coarse Backend Seam](adr/0006-coarse-backend-seam.md)
- [ADR-0007: Metal Kernel Evolution Under Manifest Gate](adr/0007-metal-kernel-evolution-under-manifest-gate.md)

## Operations, releases & governance

- [Release Policy & Compatibility](../RELEASES.md)
- [Release & Public-Surface Workflows](release_workflows/README.md)
- [Contributing Guide](../CONTRIBUTING.md)
- [Starter Tasks (0-GPU Contributor Onboarding)](starter-tasks.md)
- [Governance & RFC Process](../GOVERNANCE.md)
- [Security Policy](../SECURITY.md)
- [Model Cards](hf_model_cards/)
