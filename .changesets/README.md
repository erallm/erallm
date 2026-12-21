# EraLLM Changesets

EraLLM uses per-PR changeset files in `.changesets/` together with `scripts/release.py` to keep workspace versions, `CHANGELOG.md`, lockfiles, and managed public version surfaces in strict lockstep without merge conflicts.

## When a changeset is required

- **Required (normal code PRs):** Pull requests that modify `format/**`, `quant/**`, `runtime/**`, `eval/**`, `python/**`, `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `uv.lock`, `rust-toolchain.toml`, or `deny.toml`.
- **Automatically exempt (docs/infra PRs):** Pull requests touching only `website/**`, `docs/**`, `.github/**`, `scripts/**`, root `*.md` files, or opened by `dependabot[bot]`.
- **Automatically exempt (valid release-prep PRs):** A PR produced by `python3 scripts/release.py prepare` that consumes the exact full set of base `.changesets/*.md` fragments, updates version/CHANGELOG/lockfiles/managed surfaces to the exact computed target, and edits only allowed release-prep paths passes `scripts/release.py check-pr` without `skip-changelog`. Any extra code edit or partial fragment deletion fails the gate.
- **Manual exemption:** Maintainers may add the `skip-changelog` label to internal refactor or test-only code PRs that have no user-visible effect.

## Adding a changeset

Create a file with the helper script:

```bash
python3 scripts/release.py new \
  --bump patch \
  --category fixed \
  --scope runtime \
  --slug fix-empty-prompt-guard \
  --summary "Return a clear error when --prompt is empty in erallm run."
```

Or create `.changesets/<kebab-slug>.md` directly:

```markdown
---
bump: patch # patch | minor | none
category: fixed # added | changed | fixed | deprecated | removed | security
scopes: [runtime] # optional; format|quant|runtime|eval|website|ci|docs|release|oss|deps|scripts|security|bench
breaking: false # optional; true bumps 0.(MINOR+1).0 during 0.x (MAJOR+1.0.0 after 1.0.0)
---

One to three concise sentences describing the user-visible change.
```

## Cutting a release

Follow [docs/release_workflows/README.md](../docs/release_workflows/README.md) (Branch 1) for the full release-prep, tagging, registry publish, and live-surface verification sequence.
