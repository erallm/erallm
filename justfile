# Thin task runner over EraLLM's canonical scripts (0-GPU).
# Every recipe delegates to repo scripts so CI and local workflows share one source of truth.

set shell := ["bash", "-euo", "pipefail", "-c"]

# Show available recipes
default:
    @just --list

# Fast pre-commit check (format, lint, hygiene, pyright, clang-format)
check:
    ./scripts/check.sh fast

# Complete local CI gate (adds DAG, clippy, rustdoc, Rust/Python tests, CLI conformance)
check-full:
    ./scripts/check.sh full

# Format Rust and Python (use `just check` to verify C++/CUDA clang-format)
fmt:
    cargo fmt --all
    uv run ruff format
    uv run ruff check --fix

# Run 0-GPU Rust workspace tests
test-rust:
    cargo test --locked --workspace

# Run 0-GPU Python tests (excluding torch/gpu)
test-py:
    uv run pytest -m "not gpu and not torch"

# Run offline distribution, installer, SBOM, and manifest tests
test-dist:
    uv run pytest scripts/tests/test_distribution.py

# Regenerate format codec tables from format/codecs/*/table.json
gen-format:
    uv run python scripts/gen_format.py

# Verify generated format tables have zero drift
check-format:
    uv run python scripts/gen_format.py --check

# Verify local Markdown links
check-links:
    uv run python scripts/check_links.py .

# Generate CycloneDX 1.5 SBOM into target/ref_audit/sbom.cdx.json
sbom:
    uv run python scripts/gen_sbom.py --repo . --out target/ref_audit/sbom.cdx.json

# Show pending changesets and next computed SemVer
release-status:
    uv run python scripts/release.py status .

# Preview atomic release preparation without modifying files
release-dry-run:
    uv run python scripts/release.py prepare --repo . --dry-run

# Build the release erallm CLI binary locally
build:
    cargo build --locked --release --bin erallm

# Build and verify static website locally
site-check:
    cd website && ./bootstrap.sh && npm run check && npm run build
    uv run python scripts/surface_checks.py site-commands website/dist/client --lock docs/contract/commands.lock
    uv run python scripts/surface_checks.py site-content website/dist/client --repo .
