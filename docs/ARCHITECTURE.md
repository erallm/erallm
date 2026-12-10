# EraLLM Architecture

EraLLM is a single-brand monorepo uniting four bounded contexts around one immutable on-disk **Format** leaf:

```text
Quantization (quant/)  ──writes──▶  Format (format/)  ◀──reads──  Runtime (runtime/)
                                           ▲
                                           │ reads Manifest
                                     Evaluation (eval/) ──CLI+files──▶ Runtime / Baselines
```

See [GLOSSARY-MAP.md](../GLOSSARY-MAP.md) for canonical terms and [docs/adr/](adr/) for recorded architectural decisions.

## Rust Workspace Layering (4-Layer Strict DAG)

The root `Cargo.toml` manages `format/rust` and `runtime/crates/*` under a strict 4-layer directed acyclic graph enforced by `scripts/hygiene_checks.py dag` against `scripts/crate_layers.tsv` and this table:

| Layer | Crates | Unsafe Policy | Dependency Rule |
|---|---|---|---|
| **L0** | `erallm-format` | `#![forbid(unsafe_code)]` | 0 workspace dependencies (strict leaf) |
| **L1** | `erallm-runtime`, `erallm-assets`, `erallm-tokenizer` | `#![forbid(unsafe_code)]` (`erallm-assets` denies unsafe except its audited `mmap` module and the `pub unsafe fn` mmap constructors in `safetensors.rs`, `ple/`, and `host_assets/ple_decoder.rs`, each with a `# Safety` contract) | Depend at most on L0 (`erallm-format`); L1 crates never depend on each other |
| **L2** | `erallm-metal`, `erallm-cuda`, `erallm-server` | Metal/CUDA FFI isolated; `erallm-server` `#![forbid(unsafe_code)]` | Depend only on L0..L1; independent L2 crates never depend on each other |
| **L3** | `erallm` | `#![forbid(unsafe_code)]` | Adapter sink CLI binary (`erallm run|serve|bench|check`), 0 workspace dependents |

## Python Workspace Layering (`uv`)

The root `pyproject.toml` manages three pure-Python/optional-CUDA packages with AST-enforced import boundaries:

| Package | Path | Allowed Internal Imports | Heavy Optional Extras |
|---|---|---|---|
| `erallm-format` | `format/python` | None (leaf) | None (stdlib only) |
| `erallm-quant` | `quant` | `erallm_format` | `[torch]` (tested with CPU-only `torch` wheel in the `python-torch` CI job; omitted in base `python` CI and local `check.sh full`), `[cuda]` (`torch`, `triton`, `nvidia-ml-py`) |
| `erallm-eval` | `eval` | `erallm_format` | None |

## Cross-Language Format Conformance Seam

1. Language-neutral codebook data lives once in `format/codecs/<codec>/table.json`.
2. `scripts/gen_format.py` generates checked-in `@generated` source tables for Rust (`format/rust/src/trellis_w15_table.rs`), Python (`format/python/src/erallm_format/_trellis_w15_table.py`), and CUDA (`runtime/crates/erallm-cuda/csrc/include/trellis_w15_table.cuh`), verified by `--check` in CI.
3. Deterministic **Conformance Vectors** in `format/vectors/` are verified across Python and Rust (`erallm check` + `cargo test`) for manifest, `Q4PLES1` container, and codebook-digest conformance on x86_64 Linux, arm64 Linux, and arm64 macOS (bit-exact decoded FP32 weight vectors are planned).
4. Device kernel 0-ULP checks (Apple Metal, NVIDIA CUDA `sm_89`) run as release gates with signed JSON receipts attached to releases (see [ADR-0005](adr/0005-zero-gpu-ci-and-device-release-gates.md)).
