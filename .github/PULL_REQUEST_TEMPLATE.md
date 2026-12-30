## Summary

<!-- What changes and why, in 1-3 sentences. Link the issue (e.g. Fixes #123). -->

## Type of change

- [ ] Bug fix (`bug`)
- [ ] New feature or enhancement (`enhancement`)
- [ ] Documentation (`documentation`)
- [ ] Measurement or evaluation (`measurement`)
- [ ] Breaking public interface or format change (`breaking-change`, requires `CHANGELOG.md` entry)

## Bounded context

- [ ] `format/`
- [ ] `runtime/`
- [ ] `quant/`
- [ ] `eval/`
- [ ] `website/` or docs only
- [ ] CI / scripts

## Checklist

- [ ] `./scripts/check.sh full` passes locally (paste the last line below).
- [ ] Added a `.changesets/<slug>.md` fragment for code changes in `format/`, `runtime/`, `quant/`, `eval/`, `python/`, `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `uv.lock`, `rust-toolchain.toml`, or `deny.toml` (exempt for `website/`/`docs/`/CI-only PRs or with `skip-changelog` label).
- [ ] Glossary terms used; bare `model` limited to mainstream interop surfaces (`AGENTS.md` Rules 1 and 6), no bare `spec`.
- [ ] Dependency direction respected (`format/` leaf; `quant/` and `runtime/` never import each other).
- [ ] Generated tables regenerated with `scripts/gen_format.py`, not hand-edited.
- [ ] No codec ID or container magic changed in place.
- [ ] No temp-dir, host-specific or private paths; source files at or under 800 lines.
- [ ] Any new or changed published number links its evidence record and states its scope.
- [ ] Release, metrics, Model Card, or website changes pass `release.py check`, `metrics_checks.py check`, and `surface_checks.py` (`commands --check`, `terms`, and `site-content` when building `website/`).
- [ ] Release, checkpoint publication, benchmark refresh, or website sync PRs include the external surface handoff/verification receipt per [docs/release_workflows/README.md](https://github.com/erallm/erallm/blob/main/docs/release_workflows/README.md).
- [ ] ADR added if this decision is hard to reverse, surprising, and a real trade-off.

## Verification

```text
<!-- e.g. [check] PASS (full) -->
```
