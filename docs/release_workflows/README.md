# OIDC Trusted Publishing Workflows

- **Active:** `.github/workflows/release-python.yml` (publishes all 4 Python packages: `erallm-format`, `erallm-quant`, `erallm-eval`, and the `erallm` meta-package to TestPyPI on `vX.Y.Z-rc.N` and PyPI on `vX.Y.Z` via OIDC + PEP 740 attestations; live since `v0.1.1`).
- **Active:** `.github/workflows/release-rust.yml` (publishes all 8 Rust crates in L0 -> L3 order to crates.io on stable `vX.Y.Z` tags via OIDC Trusted Publishing; active for `v0.1.2+` after the `v0.1.1` manual bootstrap completed and all 8 Trusted Publishers were bound).
- **Active:** `.github/workflows/release-binaries.yml` (builds and attaches verified macOS Metal and Linux `-nocuda` tarballs + `SHA256SUMS.txt` on `vX.Y.Z`; live since `v0.1.1`).

All three active workflows under `.github/workflows/` are validated against `scripts/hygiene_checks.py config` (40-char SHA-pinned actions, least-privilege permissions, GitHub-hosted runners, explicit `timeout-minutes`, and `concurrency`) and match `RELEASE_WORKFLOWS_WRITE_ALLOWLIST`.

## One-time setup checklist before activating

1. **GitHub repository protection:**
   - Create a tag ruleset restricting creation, update, and deletion of `v*` tags to release maintainers only.
   - Create two protected GitHub Actions environments:
     - `testpypi`: restricted to `v*-rc.*` tags (used by `release-python.yml`'s `publish-testpypi` job with `repository-url: https://test.pypi.org/legacy/`).
     - `release`: restricted to stable `v*` tags (add required reviewers once a second maintainer joins; block self-review).
2. **PyPI (`erallm-format`, `erallm-quant`, `erallm-eval`, `erallm`):**
   - Rehearse on TestPyPI first: register Pending Trusted Publishers on `test.pypi.org` for all four packages (`erallm-format`, `erallm-quant`, `erallm-eval`, `erallm`) with owner `erallm`, repo `erallm`, workflow `release-python.yml`, environment `testpypi`, then push a `vX.Y.Z-rc.1` tag from a disposable branch (with `pyproject.toml` versions set to `X.Y.Zrc1`; never land `-rc` versions on `main`) to exercise `publish-testpypi`. Note: `-rc.N` tags trigger Python TestPyPI rehearsal only (`release-rust.yml` triggers exclusively on stable `vX.Y.Z` tags because crates.io has no staging registry).
   - Register Pending Trusted Publishers on `pypi.org` for all four packages (`erallm-format`, `erallm-quant`, `erallm-eval`, `erallm`) using owner `erallm`, repo `erallm`, workflow `release-python.yml`, environment `release`. Note: pending publishers do not reserve names; publish the first stable release on the same day after rehearsal passes.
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
   - After first publish, register the GitHub Actions Trusted Publisher (`erallm/erallm`, `release-rust.yml`, environment `release`) on every crate, add a GitHub team owner (`cargo owner --add github:erallm:<team>`) once a team exists, and revoke the bootstrap API token immediately. Enable **Trusted Publishing only** on each crate after `v0.1.2` completes the first end-to-end OIDC publish via `.github/workflows/release-rust.yml`.
4. **Verify active workflows:**
   - All three release workflows are active under `.github/workflows/` (`release-python.yml`, `release-rust.yml`, `release-binaries.yml`). Run `./scripts/check.sh fast` after any workflow edit to confirm policy checks pass.

## Rollback runbook (maintainer-executed only)

Published versions on crates.io and PyPI are immutable. Never delete and re-upload a version number.

1. Cut and publish a fixed patch version immediately (for example `v0.1.2`).
2. Soft-withdraw the bad version:
   - **crates.io:** `cargo yank --version <bad-version> <crate-name>` (reversing if needed: `cargo yank --undo --version <bad-version> <crate-name>`).
   - **PyPI:** Use the PyPI project management UI -> release options -> **Yank** (PEP 592) with a reason naming the safe upgrade version.
3. If compromise is suspected, revoke any remaining tokens immediately and rotate affected credentials before cutting the fix release.
4. Record the incident in `CHANGELOG.md` and publish a GitHub Security Advisory if security-impacting.
