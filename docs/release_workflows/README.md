# EraLLM Release & Public-Surface Workflows

Single operational entry point for software releases, checkpoint publication, benchmark refreshes, and website or Model Card syncs. Choose the matching branch (or run multiple branches in order when a release combines code, checkpoints, and numbers), then complete the **External Surface Completion Checklist** before declaring the task done.

## Branch 1: Software Release (`vX.Y.Z`)

Single source of truth for the release version is `workspace.package.version` in `Cargo.toml`. Managed version surfaces are declared in `scripts/_release_surfaces.py` and updated automatically by `scripts/release.py prepare`.

1. Inspect pending changesets and target version:
   ```bash
   python3 scripts/release.py status
   python3 scripts/release.py prepare --dry-run
   ```
2. Apply lockstep bump atomically (updates `Cargo.toml`, Python `pyproject.toml` files, `__init__.py` versions, `CITATION.cff`, `CHANGELOG.md`, `Cargo.lock`, `uv.lock`, and managed public surfaces in `README.md`, `website/src/data/metrics.ts`, `website/public/llms.txt`, `docs/quickstart.md`, `RELEASES.md`, and deletes consumed `.changesets/*.md` only on full verification pass):
   ```bash
   python3 scripts/release.py prepare
   ```
3. Verify locally, commit the prepared release-prep changes, and verify the PR gate before opening the release-prep PR:
   ```bash
   ./scripts/check.sh full
   git add -A
   git commit -m "chore(release): prepare vX.Y.Z"
   GITHUB_LOGIN="your-github-login"
   python3 scripts/release.py check-pr --repo . --base origin/main --head HEAD --labels "" --author "$GITHUB_LOGIN"
   ```
   A clean release-prep PR that consumes the exact pending `.changesets/*.md` set and edits only generated release-prep paths passes `check-pr` automatically without `skip-changelog`.
4. After the release-prep PR merges to `main`, create and push the annotated tag `vX.Y.Z` (never tag an unmerged commit):
   - `.github/workflows/release-rust.yml` publishes all 8 crates to crates.io in L0 -> L3 order via OIDC.
   - `.github/workflows/release-python.yml` publishes all 4 Python packages to PyPI via OIDC + PEP 740 attestations (or TestPyPI for `vX.Y.Z-rc.N` rehearsal tags).
   - `.github/workflows/release-binaries.yml` builds, unpack-verifies on toolkit-free runners, attests via SLSA build provenance, and attaches macOS Metal, Linux x86_64 CUDA 12 (+ companion cuBLAS runtime), Linux `-nocuda` (`x86_64`/`aarch64`), and Windows x64 CUDA 12 (+ companion cuBLAS runtime) / `-nocuda` archives, `erallm-vX.Y.Z-sbom.cdx.json`, and `SHA256SUMS.txt` to the GitHub Release (keeping the release in pre-release status if ADR-0005 / ADR-0007 device gate receipts in `eval/published/release_gates/vX.Y.Z.json` are missing).
   - Once post-tag RTX 4090 (CUDA) and Apple Silicon (Metal) device gate receipts merge to `main`, promote the existing pre-release (or refresh receipt links on an existing stable release) **without rebuilding or clobbering archives** by dispatching the promotion-only job:
     ```bash
     gh workflow run release-binaries.yml --ref main -f action=promote -f tag=vX.Y.Z
     ```
     This job checks out `main` (for receipts) and `refs/tags/vX.Y.Z` (for frozen `MSL_MANIFEST.sha256` and commit SHA), verifies `SHA256SUMS.txt` SLSA provenance and every uploaded asset SHA-256, updates only the managed receipt section pinned to the verified receipt commit SHA, and promotes the release out of pre-release status.
   - `.github/workflows/release-containers.yml` builds, smoke-tests, pushes, and attests OCI images at `ghcr.io/erallm/erallm`.
   - `.github/workflows/site.yml` builds, verifies, and deploys `erallm.dev` to Cloudflare Pages.
5. Complete the **External Surface Completion Checklist** below, including `python3 scripts/release.py verify-live`.

## Branch 2: Checkpoint Publication (Hugging Face)

1. Run hardware and format validation via `.agents/skills/device-release-gates/SKILL.md`:
   - `erallm check --checkpoint <dir> --json`
   - Record full `shasum -a 256 <dir>/manifest.json` (and 8-char prefix) plus archived device JSON receipts.
2. Register the checkpoint in `eval/published/metrics.json` (canonical exported checkpoint list, variant metadata, device measurement status `measured|pending|unsupported|historical`, and HF repo slug `<BaseModel>-EraLLM-<X.Y>bpw`).
3. Add or update the corresponding Model Card under `docs/hf_model_cards/<BaseModel>-EraLLM-<X.Y>bpw.md` with exact `library_name: erallm`, manifest prefix, sibling links, and Collection URL. Never hardcode stale binary release tags in Model Cards; link to stable `/releases`.
4. Sync `README.md`, `website/src/data/metrics.ts`, `website/public/llms.txt`, and figures if needed, then verify bidirectional parity:
   ```bash
   python3 scripts/metrics_checks.py check .
   python3 scripts/surface_checks.py commands --check .
   python3 scripts/surface_checks.py terms .
   ./scripts/check.sh fast
   ```
5. Upload weights, `manifest.json`, tokenizer/config files, and the synced `README.md` (from `docs/hf_model_cards/`) to the Hugging Face `erallm-dev` repo, add the repo to the Hugging Face Collection, and confirm sibling cross-links match.

## Branch 3: Benchmark & Metrics Refresh

1. Follow `.agents/skills/device-release-gates/SKILL.md` to collect reproducible hardware JSON receipts bound to full checkpoint identity (`manifest.json` SHA-256 + prefix, HF repo/revision, hardware, prompt/token scope, run count).
2. Update `eval/published/metrics.json` first as the canonical data source. Keep unmeasured entries explicitly marked (`pending` or `unsupported`), never inferred.
3. Propagate updated numbers in the same PR to:
   - `README.md`
   - `docs/hf_model_cards/*.md` (every exported checkpoint card)
   - `website/src/data/metrics.ts`, prose in `website/src/components/sections.tsx`, `website/public/llms.txt`, and `website/public/fig/*.webp` (plus `website/public/og.png` if headline numbers changed)
4. Verify locally:
   ```bash
   python3 scripts/metrics_checks.py check .
   python3 scripts/metrics_checks.py self-test
   ./scripts/check.sh fast
   ```
   Build and check `website/` per Branch 4 before merge, then sync updated Model Cards to Hugging Face and verify live `erallm.dev`.

## Branch 4: Website & Model Card Sync

1. Build and verify the static site locally from `website/`:
   ```bash
   cd website
   ./bootstrap.sh
   npm run check
   npm run build
   cd ..
   python3 scripts/surface_checks.py site-commands website/dist/client
   python3 scripts/surface_checks.py site-content website/dist/client --repo .
   python3 scripts/metrics_checks.py check .
   ```
2. Deploys run only via `.github/workflows/site.yml` (never `wrangler` or `void deploy` from a laptop):
   - Internal PRs deploy a preview to `site-preview`.
   - Push to `main` deploys to `site-production` (`erallm.dev`) and fails closed if `CLOUDFLARE_API_TOKEN` or `CLOUDFLARE_ACCOUNT_ID` is missing.
   - External fork PRs build and run all gates without deploying.
3. Whenever `docs/hf_model_cards/*.md` changes, push the matching `README.md` updates to the corresponding Hugging Face `erallm-dev` repositories so HF stays identical to git.

## External Surface Completion Checklist

A release, publication, or sync is **complete** only when every applicable external surface is verified live (or explicitly recorded as **blocked** with the blocking surface, exact missing credential/gate, and next owner):

- [ ] **GitHub Release, crates.io, PyPI, GHCR** (Branch 1): tag `vX.Y.Z` release exists (not draft; promoted out of pre-release only after ADR-0005 / ADR-0007 device gate receipts land) with macOS Metal, Linux x86_64 CUDA 12 + runtime (for `> 0.3.0`), Linux `-nocuda`, Windows x64 CUDA 12 + runtime / `-nocuda`, CycloneDX SBOM (for `> 0.3.0`), `SHA256SUMS.txt`, and provenance attestations; all 8 crates live on crates.io; all 4 packages live on PyPI; GHCR OCI image live.
- [ ] **Org profile (`erallm/.github`)**: `profile/README.md` version, links, and checkpoint summary match the published release.
- [ ] **Hugging Face (`erallm-dev` & Space)**: every exported checkpoint repo in `eval/published/metrics.json` has synced weights, `manifest.json` matching the recorded SHA-256, synced Model Card `README.md`, updated Collection membership, and synced HF Space if deployed.
- [ ] **Website (`erallm.dev`)**: Cloudflare Pages production deploy succeeded on `main`; `/`, `/llms.txt`, `/sitemap.xml`, and `/fig/*.webp` serve the expected version and metrics.
- [ ] **Live read-only verification receipt**: run and archive the JSON output of:
  ```bash
  python3 scripts/release.py verify-live --repo .
  ```
- [ ] **Cross-thread handoff**: if external surfaces are executed in another thread or by a maintainer, record target SHA/tag, completed surfaces, `verify-live` output, and any blocked surfaces in the PR or handoff note.

## Rollback Runbook (Maintainer-Executed Only)

Published versions on crates.io and PyPI are immutable. Never delete and re-upload a version number.

1. Cut and publish a fixed patch version immediately via Branch 1 (for example `v0.2.1`).
2. Soft-withdraw the bad version:
   - **crates.io**: `cargo yank --version <bad-version> <crate-name>` (undo: `cargo yank --undo --version <bad-version> <crate-name>`).
   - **PyPI**: project management UI -> release options -> **Yank** (PEP 592) naming the safe upgrade version.
3. If compromise is suspected, revoke any remaining tokens and rotate credentials before cutting the fix release.
4. Record the incident in `CHANGELOG.md` and publish a GitHub Security Advisory if security-impacting.

## Reference: Active Workflows & One-Time OIDC Setup

Active release workflows under `.github/workflows/` are validated by `scripts/hygiene_checks.py config` (40-char SHA-pinned actions, least-privilege permissions, GitHub-hosted runners, explicit `timeout-minutes`, `concurrency`) and listed in `RELEASE_WORKFLOWS_WRITE_ALLOWLIST`:

- `.github/workflows/release-python.yml`: 4 Python packages (`erallm-format`, `erallm-quant`, `erallm-eval`, `erallm`) to TestPyPI on `vX.Y.Z-rc.N` and PyPI on `vX.Y.Z` via OIDC + PEP 740 attestations.
- `.github/workflows/release-rust.yml`: 8 Rust crates in L0 -> L3 order to crates.io on stable `vX.Y.Z` tags via OIDC Trusted Publishing.
- `.github/workflows/release-binaries.yml`: macOS Metal, Linux x86_64 CUDA 12 (+ runtime), Linux `-nocuda` (`x86_64`/`aarch64`), Windows x64 CUDA 12 (+ runtime) / `-nocuda` archives, CycloneDX 1.5 SBOM, `SHA256SUMS.txt`, and SLSA provenance attestations attached to GitHub Releases on `push` tags `vX.Y.Z`; `workflow_dispatch` defaults to `action=dry-run` (never publishes) and offers `action=promote` (`tag=vX.Y.Z`) to verify original assets, SLSA provenance, and post-tag device receipts without rebuilding.
- `.github/workflows/release-containers.yml`: builds, smoke-tests, pushes, and attests OCI container images to `ghcr.io/erallm/erallm` on `push` tags `vX.Y.Z`.
- `.github/workflows/security-audit.yml`: weekly scheduled `cargo-deny`, Python `pip-audit`, SBOM/manifest self-tests, and local link audit.
- `.github/workflows/site.yml`: static build, `site-commands`, `site-content`, CSP/host-path gate, and Cloudflare Pages deploy.

### One-time repository and registry bootstrap

1. **GitHub protection**: tag ruleset restricting `v*` tags to release maintainers; protected environments `testpypi` (`v*-rc.*` tags) and `release` (stable `v*` tags; add required reviewers and block self-review once a second maintainer joins).
2. **PyPI / TestPyPI**: register Trusted Publishers for `erallm-format`, `erallm-quant`, `erallm-eval`, `erallm` (`erallm/erallm`, `release-python.yml`, environments `testpypi` and `release`); require 2FA on all owner accounts and keep zero long-lived API tokens. For `-rc.N` rehearsals, set `pyproject.toml` versions to `X.Y.ZrcN` on a disposable branch only (never land `-rc` versions on `main`).
3. **crates.io**: first publish of any brand-new crate requires a short-lived scoped API token (`publish-new` + `publish-update` in OS keychain `cargo:macos-keychain`) in L0 -> L3 order (`erallm-format`, `erallm-assets`, `erallm-runtime`, `erallm-tokenizer`, `erallm-cuda`, `erallm-metal`, `erallm-server`, `erallm`), waiting for each layer in the sparse index. Immediately bind Trusted Publisher (`erallm/erallm`, `release-rust.yml`, environment `release`), enable **Trusted Publishing only**, and revoke the bootstrap token.
