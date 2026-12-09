# Contributing to EraLLM

EraLLM is pre-release. The repository layout, format contract, quantizer (`quant/`), native Rust runtime (`runtime/`, Phase 1 landed), and gates below are active in this repository (see [README.md#roadmap](README.md#roadmap) and [ADR-0007](docs/adr/0007-metal-kernel-evolution-under-manifest-gate.md)). Open an issue before starting large changes so we can tell you whether the area is about to move.

## Setup

- Rust 1.98.1, pinned by `rust-toolchain.toml` (`rustup` installs it on first use).
- Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and PyYAML or Ruby (used by `scripts/hygiene_checks.py config` to parse YAML workflows).
- No GPU. CI never runs GPU code; device checks are release gates (ADR-0005).

```bash
./scripts/check.sh fast   # before every commit (optional git hook via `pre-commit install`)
./scripts/check.sh full   # before opening a pull request
```

`check.sh full` adds the crate DAG check, clippy with `-D warnings`, rustdoc, Rust and Python tests, and the cross-language conformance run against `format/vectors/minimal_checkpoint`.

## Rules that CI enforces

Read [AGENTS.md](AGENTS.md) and [GLOSSARY-MAP.md](GLOSSARY-MAP.md) first. In short:

1. **Use the glossary.** Each bounded context has a `GLOSSARY.md`. Write **Checkpoint**, **Recipe**, **Rate**, **Codec** and so on as defined there. Avoid bare `model` or `spec` in internal code and prose, except on mainstream ecosystem interop surfaces governed by Rules 1 and 6 of [AGENTS.md](AGENTS.md) (such as OpenAI wire fields and `erallm run <MODEL>`).
2. **Respect dependency direction.** `format/` is a leaf. `quant/` depends only on `format/`. `runtime/` depends only on `format/` and contains zero Python. `eval/` drives `runtime/` only through the CLI and files, the same way it drives third-party **Baselines**.
3. **Never hand-edit generated tables.** Edit `format/codecs/<codec>/table.json` and run `python3 scripts/gen_format.py`. Codec IDs and container magics are immutable; a change means a new ID or version (ADR-0003).
4. **Hygiene.** No temp-dir paths, host-specific paths or private hostnames in source, tests or scripts (use ignored repo-local paths under `target/ref_audit/`). Source files (`.rs`, `.py`, `.cu`, `.cuh`, `.cpp`, `.h`) stay at or under 800 lines with zero exceptions.
5. **Public naming.** Checkpoint variants are named by measured rate, `<X.Y>bpw` (ADR-0004). Do not introduce tier names, marketing tiers, GGUF size codes or VRAM labels as variant names.

## Benchmark and claim policy

Every number in docs, the website, Model Cards or release notes must trace to a recorded measurement.

- State the scope next to the number: hardware, checkpoint (final export or prior), token set, prompt length, and run count.
- Do not round in a direction that helps. Keep the precision the evidence supports.
- If a result is pending, write "pending". Do not estimate.
- Comparisons name the exact baseline build and settings (for example `-ncmoe 4`, `ngl 36`) and say when a comparison is not at equal fidelity.

Pull requests that change a published number must link the evidence record.

## Pull requests

- Keep each pull request to one concern. Follow the [pull request template](.github/PULL_REQUEST_TEMPLATE.md).
- Commit messages follow Conventional Commits with a scope, for example `fix(format): reject zero-length tensor tables` or `docs(readme): ...`.
- New architectural decisions get an ADR in `docs/adr/` only when the decision is hard to reverse, surprising without context, and the result of a real trade-off.
- By contributing you agree that your contribution is licensed under the Apache License 2.0, as stated in section 5 of [LICENSE](LICENSE).

## Website

`website/` holds the source of [erallm.dev](https://erallm.dev): a Void (Vite) project with React islands that builds to static files. It follows the Node engine range declared in `website/package.json` (`>=24.22 <25 || >=26.12`) and is installed through `website/bootstrap.sh`, never with `npm install` inside `website/`. See [website/README.md](website/README.md).

## Reporting security issues

Do not open public issues for vulnerabilities. Follow [SECURITY.md](SECURITY.md).
