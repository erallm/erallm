# Governance

EraLLM (`erallm/erallm`) is an open-source project licensed under Apache-2.0. This document describes roles, how decisions are made, and how contributors earn commit and release permissions.

## Roles and progression ladder

1. **Contributor**: Anyone who opens an issue, submits a pull request, reproduces a benchmark, or improves documentation. No CLA is required; contributions are licensed under Apache-2.0 per Section 5 of [LICENSE](LICENSE).
2. **Triager**: Contributors with a track record of helpful issue reproduction, labeling, and Q&A support. Triagers may be granted GitHub Triage permissions to label, close duplicates, and request reproductions.
3. **Reviewer**: Contributors who have landed multiple non-trivial PRs across at least one bounded context (`format/`, `quant/`, `runtime/`, `eval/`, `website/`) and consistently respect the repository invariants in [AGENTS.md](AGENTS.md). Reviewers provide technical sign-off on PRs in their domain.
4. **Maintainer**: Reviewers with sustained ownership across multiple contexts and demonstrated care for backward compatibility, checkpoint fidelity, and CI reliability. Maintainers hold write access to `main` (via PRs passing `ci-summary` and `pr-gate`) and participate in ADR/RFC consensus.
5. **Release Maintainer**: Maintainers authorized to tag releases (`vX.Y.Z`), approve protected GitHub release environments, verify device gate receipts (ADR-0005 / ADR-0007), and yank defective packages if needed. Phishing-resistant 2FA is mandatory on GitHub, crates.io, and PyPI.

Current maintainer roster:

- `@Fanzzzd` (Maintainer, Release Maintainer)

Before `1.0.0`, EraLLM targets adding at least one additional Release Maintainer with phishing-resistant 2FA and required review enforcement on protected release environments.

## Decision-making process

- **Routine changes** (bug fixes, tests, docs, scoped features inside an existing bounded context): decided directly on the pull request via review and automated checks (`./scripts/check.sh full`).
- **Architectural and cross-context changes** (new codec IDs, checkpoint format revisions, public CLI/HTTP breaking changes, new runtime backends, or policy changes):
  1. Open an [RFC / Architecture Proposal](.github/ISSUE_TEMPLATE/rfc.yml) issue stating the problem, constraints, alternatives considered, and compatibility impact.
  2. Allow a review period (at least 7 days for non-urgent breaking or format changes) for community and maintainer feedback.
  3. Record the accepted decision as an Architecture Decision Record under `docs/adr/NNNN-<slug>.md` in the implementing PR (or before implementation begins).
- **Consensus and tie-breaking**: Maintainers seek lazy consensus on RFCs and ADRs. When consensus is not reached after good-faith discussion, Maintainers decide with written rationale recorded in the ADR's Consequences section.

## Release and security authority

- Software release cadence, compatibility guarantees, and yank criteria are governed by [RELEASES.md](RELEASES.md).
- Operational release and external-surface sync procedures live in [docs/release_workflows/README.md](docs/release_workflows/README.md).
- Vulnerability reports follow [SECURITY.md](SECURITY.md) privately; never disclose unpatched vulnerabilities in public issues or PRs.
- Community conduct follows [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
