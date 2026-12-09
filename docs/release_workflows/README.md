# OIDC Trusted Publishing Workflow Drafts (Pending Approval)

These workflow files are **drafts** prepared per `RELEASES.md` and are intentionally stored under `docs/release_workflows/` instead of `.github/workflows/` so tag pushes do not trigger failing publish runs before registry configuration is complete.

Both files are validated against the exact `scripts/hygiene_checks.py config` workflow policy (40-char SHA-pinned actions, least-privilege permissions, GitHub-hosted runners, explicit `timeout-minutes`, and `concurrency`) and match the paths already allowlisted in `RELEASE_WORKFLOWS_WRITE_ALLOWLIST`:

- `docs/release_workflows/release-rust.yml` -> `.github/workflows/release-rust.yml`
- `docs/release_workflows/release-python.yml` -> `.github/workflows/release-python.yml`

## One-time setup checklist before activating

1. **GitHub repository protection:**
   - Create a tag ruleset restricting creation, update, and deletion of `v*` tags to release maintainers only.
   - Create two protected GitHub Actions environments:
     - `testpypi`: restricted to `v*-rc.*` tags (used by `release-python.yml`'s `publish-testpypi` job with `repository-url: https://test.pypi.org/legacy/`).
     - `release`: restricted to stable `v*` tags (add required reviewers once a second maintainer joins; block self-review).
2. **PyPI (`erallm-format`, `erallm-quant`, `erallm-eval`):**
   - Rehearse on TestPyPI first: register Pending Trusted Publishers on `test.pypi.org` with owner `erallm`, repo `erallm`, workflow `release-python.yml`, environment `testpypi`, then push a `vX.Y.Z-rc.1` tag (with `pyproject.toml` versions set to `X.Y.Zrc1`) to exercise `publish-testpypi` (`repository-url: https://test.pypi.org/legacy/`). Note: `-rc.N` tags trigger Python TestPyPI rehearsal only (`release-rust.yml` triggers exclusively on stable `vX.Y.Z` tags because crates.io has no staging registry).
   - Register Pending Trusted Publishers on `pypi.org` for all three packages (`erallm-format`, `erallm-quant`, `erallm-eval`) using owner `erallm`, repo `erallm`, workflow `release-python.yml`, environment `release`. Note: pending publishers do not reserve names; publish the first stable release promptly after creating them.
   - Confirm 2FA is enabled on every owner account and zero long-lived PyPI API tokens remain.
3. **crates.io (`erallm-format`, `erallm-assets`, `erallm-runtime`, `erallm-tokenizer`, `erallm-cuda`, `erallm-metal`, `erallm-server`, `erallm`):**
   - crates.io requires the very first publication of each crate to be executed manually with a scoped, short-lived API token (`publish-new` + `publish-update`, stored via OS keychain `cargo:macos-keychain` rather than plaintext).
   - Publish in strict L0 -> L1 -> L2 -> L3 order:
     1. `cargo publish --locked -p erallm-format`
     2. `cargo publish --locked -p erallm-assets`
     3. `cargo publish --locked -p erallm-runtime`
     4. `cargo publish --locked -p erallm-tokenizer`
     5. `cargo publish --locked -p erallm-cuda`
     6. `cargo publish --locked -p erallm-metal`
     7. `cargo publish --locked -p erallm-server`
     8. `cargo publish --locked -p erallm`
   - Wait for each layer to appear in the sparse index before publishing the next layer.
   - After first publish, register the GitHub Actions Trusted Publisher (`erallm/erallm`, `release-rust.yml`, environment `release`) on every crate, enable **Trusted Publishing only** on each crate, add a GitHub team owner (`cargo owner --add github:erallm:<team>`), and revoke the bootstrap API token.
4. **Activate workflows:**
   - Move both files into `.github/workflows/` and run `./scripts/check.sh fast` to confirm workflow policy checks pass.

## Rollback runbook (maintainer-executed only)

Published versions on crates.io and PyPI are immutable. Never delete and re-upload a version number.

1. Cut and publish a fixed patch version immediately (for example `v0.1.2`).
2. Soft-withdraw the bad version:
   - **crates.io:** `cargo yank --version <bad-version> <crate-name>` (reversing if needed: `cargo yank --undo --version <bad-version> <crate-name>`).
   - **PyPI:** Use the PyPI project management UI -> release options -> **Yank** (PEP 592) with a reason naming the safe upgrade version.
3. If compromise is suspected, revoke any remaining tokens immediately and rotate affected credentials before cutting the fix release.
4. Record the incident in `CHANGELOG.md` and publish a GitHub Security Advisory if security-impacting.
