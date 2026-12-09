# Monorepo with Four Bounded Contexts and Private Lab Isolation

We organize EraLLM as a single monorepo with four bounded contexts (`format/`, `quant/`, `runtime/`, `eval/`) while keeping the internal research workbench and unpublished paper manuscripts in separate private repositories. This gives atomic cross-language format changes, single-repo contributor onboarding, and natural CI path filtering without leaking research scaffolding or unpublished explorations into the public codebase.

## Considered Options

- **Separate public repositories for quantizer and runtime**: Rejected because every format or conformance vector change requires coordinated cross-repo PRs and splits community discovery.
- **Including internal research lab and paper LaTeX in this repository**: Rejected because hundreds of exploratory scripts, private host paths, and double-blind paper drafts would pollute history and violate anonymity.

## Consequences

- `format/` sits at the root as a zero-dependency leaf (`format/rust` and `format/python`), reversing the legacy `format -> core` coupling.
- Each top-level context directory maps directly to CI path filters (`format/**` triggers full matrix; `quant/**` runs Python; `runtime/**` runs Rust/Metal/CUDA).
- On public launch day, audited `main` is pushed to a brand-new public repository rather than flipping the private staging repository in place, preventing private PRs, Issues, and Actions logs from becoming public.
