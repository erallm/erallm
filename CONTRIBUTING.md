# Contributing to EraLLM

EraLLM is a volunteer-maintained open-source project (Apache-2.0; see [GitHub Releases](https://github.com/erallm/erallm/releases) for published versions). We welcome code, tests, documentation, issue reproduction and triage, and independent hardware measurement reports. All participation is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Quick conventions (read before creating a branch)

- **Target branch:** `main`. Use descriptive branch names (`fix/<topic>`, `feat/<topic>`, `docs/<topic>`).
- **Commit & PR title format:** Pull requests are squash-merged using the PR title. CI (`pr-gate`) validates Conventional Commits on PR titles (`<type>(<scope>): <summary>`, types `feat|fix|docs|perf|refactor|test|build|ci|chore|revert`, scopes `format|quant|runtime|eval|website|ci|docs|release|oss|deps|scripts|security|bench`) and privacy hygiene. Intermediate branch commits are not blocked on PRs; enable `.githooks/commit-msg` (`git config core.hooksPath .githooks`) to check local commits too.
- **Changesets:** Code PRs touching `format/`, `quant/`, `runtime/`, `eval/`, `python/`, `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `uv.lock`, `rust-toolchain.toml`, or `deny.toml` must include a `.changesets/<slug>.md` file (see [.changesets/README.md](.changesets/README.md)). Pure `website/`, `docs/`, `.github/`, or `scripts/` PRs are exempt; internal-only code refactors may use the `skip-changelog` label.
- **Licensing (no CLA):** Contributions are licensed under the Apache License 2.0 per Section 5 of [LICENSE](LICENSE). Developer Certificate of Origin sign-off (`git commit -s`) is optional and welcome.
- **Large changes:** Open an [RFC / Architecture Proposal](.github/ISSUE_TEMPLATE/rfc.yml) issue before writing code so we can confirm scope and bounded-context fit before you invest time. See [GOVERNANCE.md](GOVERNANCE.md) for the decision process and maintainer progression ladder.
- **Documentation & extension guides:** Start with [docs/README.md](docs/README.md) and [docs/extending.md](docs/extending.md) (0-GPU recipes for new architectures, immutable codecs, and backends).
- **Pull request template:** Follow [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) and keep each PR focused on one concern.

## Out of scope

We decline pull requests in these categories even when well written:

- Python, PyTorch, or Triton dependencies anywhere under `runtime/`.
- In-place edits to immutable **Codec** IDs, codebook tables, or container magics (define a new ID/version per [ADR-0003](docs/adr/0003-immutable-codec-identifiers.md)).
- Unmeasured performance, memory, or fidelity claims, or marketing tier names (for example `Pro`, `Lite`, or single-platform VRAM labels) in place of measured `<X.Y>bpw` labels ([ADR-0004](docs/adr/0004-single-brand-public-surface.md)).
- GPU execution in GitHub Actions CI ([ADR-0005](docs/adr/0005-zero-gpu-ci-and-device-release-gates.md)).
- Drive-by style rewrites across unrelated crates or modules.

## Ways to help without writing kernels

- **Documentation and onboarding:** cold-run [docs/quickstart.md](docs/quickstart.md) on a fresh Linux or macOS machine and fix gaps or unclear errors.
- **Tests and conformance:** expand 0-GPU edge-case tests in `format/`, `runtime/`, `quant/`, or `eval/`.
- **Issue reproduction and triage:** verify bug reports on your OS/toolchain or reproduce published numbers using the [Measurement report](.github/ISSUE_TEMPLATE/measurement_report.yml) template.

## Environment setup and local checks

Prerequisites (pinned in repository manifests; zero GPU required):

- Rust `1.98.1`, pinned in `rust-toolchain.toml` (`rustup` installs it automatically on first `cargo` command).
- Python `>= 3.11` and [uv](https://docs.astral.sh/uv/) (`uv.lock` pins exact workspace dependencies).
- PyYAML (installed into `.venv` by `uv sync --frozen --dev`; `scripts/hygiene_checks.py config` falls back to Ruby when run outside `.venv` without PyYAML).
- `clang-format==19.1.7` (invoked automatically via `uvx` if not on `PATH`).
- Optional local parity with CI: `cargo-deny` (`cargo deny check` runs automatically in `check.sh full` when installed).

Clone, sync, and run the full local gate from the repository root (or open the repo in VS Code / Dev Containers via `.devcontainer/devcontainer.json` and `.vscode/`, or use the thin `justfile` recipes such as `just check` and `just check-full`):

```bash
git clone https://github.com/erallm/erallm.git
cd erallm
uv sync --frozen --dev
./scripts/check.sh fast   # format, lint, hygiene, pyright, clang-format (run before committing)
./scripts/check.sh full   # adds crate DAG, clippy -D warnings, rustdoc, Rust/Python tests, CLI conformance
```

Expected final line from `./scripts/check.sh full`:

```text
[check] PASS (full)
```

Optional git hooks: `git config core.hooksPath .githooks` (zero-dependency `commit-msg` check) or `pre-commit install --hook-type pre-commit --hook-type commit-msg` (see `.pre-commit-config.yaml`).

### Fork CI behavior

- `.github/workflows/ci.yml` uses zero secrets and runs on fork pull requests. `changes`, `hygiene`, `secret-scan`, and `ci-summary` always run; `rust-*`, `rust-linux-cuda`, `python` / `python-torch`, `cxx-format`, and `conformance` run when their respective Rust, Python, or C++/CUDA path filters match (PRs touching only unrelated files skip unaffected language jobs).
- `.github/workflows/pr-gate.yml` validates PR titles, body privacy, lockstep versions, and changesets with read-only permissions and writes actionable remediation steps into the GitHub Actions job summary on failure.
- `.github/workflows/labeler.yml` automatically applies `area/*`, `documentation`, `rust`, `python:uv`, and `github_actions` labels from changed paths without checking out untrusted fork code.
- `.github/workflows/dependency-review.yml` checks PR dependency changes for advisories and incompatible licenses.
- `.github/workflows/site.yml` triggers on website, published metrics, model card, version, and surface-checker changes (plus `workflow_dispatch`); on fork pull requests it builds and verifies the static site and skips Cloudflare Pages deployment when secrets are absent.
- `.github/workflows/rerun-unacquired.yml` re-runs a `ci.yml` or `release-binaries.yml` job only when GitHub cancelled it before any hosted runner picked it up (zero steps, typically the macOS arm64 job after 15 minutes in queue). It stops after 5 attempts and never retries a job that ran and failed, so you do not need to push an empty commit to recover from a runner outage.

## Finding work

- Browse unclaimed [`good first issue`](https://github.com/erallm/erallm/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/erallm/erallm/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues, or pick a scoped 0-GPU onboarding task from [docs/starter-tasks.md](docs/starter-tasks.md).
- **Claiming convention:** Comment on the issue to claim it before starting work. If there is no pull request or progress update within 14 days, maintainers may unassign the claim so another contributor can pick it up.
- Nothing fits? Open a [Feature request](.github/ISSUE_TEMPLATE/feature_request.yml) or ask in Discussions / Issues before starting large work.

## Rules that CI enforces

Read [AGENTS.md](AGENTS.md) and [GLOSSARY-MAP.md](GLOSSARY-MAP.md) before changing domain types, CLI flags, or docs:

1. **Ubiquitous language:** Use canonical terms from each context `GLOSSARY.md` (**Checkpoint**, **Recipe**, **Rate**, **Codec**). Avoid bare `spec`; restrict bare `model` to mainstream ecosystem interop surfaces (`AGENTS.md` Rules 1 and 6).
2. **Bounded-context dependency direction:** `format/` is a strict leaf. `quant/` depends only on `format/`. `runtime/` depends only on `format/` and contains zero Python. `eval/` drives `runtime/` only through the CLI and files.
3. **Single source of truth for generated tables:** Never hand-edit `@generated` tables. Edit `format/codecs/<codec>/table.json` and run `python3 scripts/gen_format.py`.
4. **Hygiene and size limits:** Zero `/tmp` paths, host-specific paths, or private hostnames in source, tests, or scripts (use ignored repo-local paths under `target/ref_audit/`). Every `.rs`, `.py`, `.cu`, `.cuh`, `.cpp`, `.h` source file must stay at or under 800 lines with zero exceptions.
5. **Public naming and surface contract:** Checkpoint variants use measured `<X.Y>bpw` labels ([ADR-0004](docs/adr/0004-single-brand-public-surface.md)). Changes to CLI flags, help output, HTTP fields, or defaults must update snapshots, docs, and `CHANGELOG.md` in the same PR.

## Benchmark and claim policy

Every number in docs, the website, Model Cards, or release notes must trace to a recorded measurement:

- State the exact scope next to the number: hardware, checkpoint (final export or prior), token set, prompt length, and run count.
- Do not round in a favorable direction. Keep the precision the evidence supports.
- If a result is pending, write "pending". Never estimate.
- Name the exact baseline build and flags (for example `-ncmoe 4`, `ngl 36`) and state when a comparison is not at equal fidelity.

Pull requests that change a published number must link the evidence record.

## What happens after you submit a PR

- **Response target:** Maintainers aim to acknowledge new pull requests within 3 business days and complete an initial review within 7 days.
- **Review order:** Scope and bounded-context fit first, then correctness and tests, then design. Anything checked by `scripts/check.sh full` is handled by CI rather than human nitpicks.
- **Merge style and credit:** Pull requests are squash-merged into `main` preserving contributor authorship. Contributors are credited in `CHANGELOG.md` and GitHub release notes. Keep "Allow edits by maintainers" enabled so small rebase or formatting tweaks do not stall a merge.
- **Stalled PRs:** If a PR goes quiet for 14 days after review feedback, maintainers will check in before either finishing minor polish or closing the PR with an explicit note.
- **ADRs:** Add an ADR in `docs/adr/` only when a decision is hard to reverse, surprising without context, and the result of a real trade-off.

## Website

`website/` holds the source of [erallm.dev](https://erallm.dev): a Void (Vite) project with React islands that builds to static files. It follows the Node engine range declared in `website/package.json` (`>=24.22 <25 || >=26.12`) and is installed through `website/bootstrap.sh`, never with `npm install` inside `website/`. See [website/README.md](website/README.md).

## Getting unstuck

- Questions about usage, setup, or an issue you want to claim: see [SUPPORT.md](SUPPORT.md), ask in [GitHub Discussions Q&A](https://github.com/erallm/erallm/discussions/categories/q-a), or comment directly on the relevant issue or pull request.
- Security vulnerabilities: do **not** open a public issue. Follow [SECURITY.md](SECURITY.md).
