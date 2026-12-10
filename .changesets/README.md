# EraLLM Changesets

EraLLM uses lightweight per-PR changeset files in `.changesets/` together with `scripts/release.py` to keep Rust workspace crates (`Cargo.toml`), all Python packages (`pyproject.toml`, `format/python/pyproject.toml`, `quant/pyproject.toml`, `eval/pyproject.toml`, `python/erallm/pyproject.toml`), `CITATION.cff`, and `CHANGELOG.md` in strict lockstep without merge conflicts.

## When a changeset is required

- **Required:** Pull requests that modify `format/**`, `quant/**`, `runtime/**`, `eval/**`, `python/**`, `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `uv.lock`, `rust-toolchain.toml`, or `deny.toml`.
- **Automatically exempt:** Pull requests touching only `website/**`, `docs/**`, `.github/**`, `scripts/**`, root `*.md` files, or opened by `dependabot[bot]`.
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

## Cutting a release (maintainers)

```bash
python3 scripts/release.py status
python3 scripts/release.py prepare --dry-run
python3 scripts/release.py prepare
```

`prepare` updates all lockstep manifests, folds pending `.changesets/*.md` entries into `CHANGELOG.md`, deletes consumed fragments, refreshes `Cargo.lock` and `uv.lock`, and re-verifies consistency via `scripts/release.py check`.
