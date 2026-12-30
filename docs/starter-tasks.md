# Starter Tasks (0-GPU Contributor Onboarding)

Every task below is self-contained, requires zero GPU hardware, and has an exact local acceptance command. Live tracking lives on GitHub under [`good first issue`](https://github.com/erallm/erallm/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/erallm/erallm/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).

**Claiming convention:** comment on the matching GitHub Issue before starting work so two contributors do not duplicate effort. If a claim has no PR or status update for 14 days, maintainers may release it for someone else.

| Issue | Area | Scope & target files | Acceptance check (0-GPU) |
|---|---|---|---|
| [#118](https://github.com/erallm/erallm/issues/118) | `area/format` | Add negative manifest fuzz/edge-case tests (truncated JSON, unknown codec ID, invalid `format_version`) in `format/rust/tests/` and `format/python/tests/`. | `cargo test --locked -p erallm-format && uv run pytest format/python/tests` |
| [#119](https://github.com/erallm/erallm/issues/119) | `area/runtime` | Add HTTP edge-case tests for `/v1/chat/completions` malformed payloads, missing `model`, and streaming cancellation in `runtime/crates/erallm-server/tests/`. | `cargo test --locked -p erallm-server` |
| [#120](https://github.com/erallm/erallm/issues/120) | `area/runtime` | Add CLI snapshot and exit-code regression tests for invalid flags, missing checkpoint paths, and `erallm completions <shell>` in `runtime/crates/erallm/tests/`. | `cargo test --locked -p erallm` |
| [#121](https://github.com/erallm/erallm/issues/121) | `documentation` | Cold-run [docs/quickstart.md](quickstart.md) on a fresh Linux or macOS machine and tighten any unclear error guidance or troubleshooting notes. | `./scripts/check.sh fast && uv run python scripts/check_links.py .` |

## Before opening your PR

1. Run `./scripts/check.sh full` (or `just check-full`) and confirm `[check] PASS (full)`.
2. If you touched code under `format/`, `quant/`, `runtime/`, `eval/`, or `python/`, add a changeset with:
   ```bash
   uv run python scripts/release.py new --bump patch --category fixed --slug <short-slug> --scope <scope> --summary "<one-line summary>"
   ```
3. Use a Conventional Commit PR title (`<type>(<scope>): <summary>`), e.g. `test(format): cover malformed manifest edge cases`.
