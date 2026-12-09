# Glossary Map

EraLLM is organized into four bounded contexts with a single language-neutral **Format** leaf. Prefer the canonical terms defined in each context glossary across internal code and prose; on mainstream ecosystem interop surfaces (CLI flags, HTTP wire schemas, safetensors shard filenames), `AGENTS.md` Rules 1 and 6 take precedence over glossary preferences.

## Contexts

- [Format](./format/GLOSSARY.md): On-disk **Checkpoint** contract, immutable **Codec** and **Aux Container** definitions, and **Conformance Vectors** (`format/rust` = `erallm-format` canonical reader; `format/python` = `erallm-format` reference writer/validator)
- [Quantization](./quant/GLOSSARY.md): Encoding a **Reference Model** into a **Checkpoint** according to a reproducible **Recipe**
- [Runtime](./runtime/GLOSSARY.md): Executing a **Checkpoint** natively on Metal, CUDA, or in-memory mock **Backends**
- [Evaluation](./eval/GLOSSARY.md): Measuring **Fidelity** and **Throughput** of any **Subject** under pinned **Protocols** to produce immutable **Evidence**

## Relationships

- **Quantization -> Format**: Quantization writes a **Checkpoint** conforming strictly to **Format** without extending it
- **Runtime -> Format**: Runtime opens, validates, and decodes a **Checkpoint** conforming to **Format**
- **Quantization -/-> Runtime**: Zero code dependency; the sole handoff artifact is a **Checkpoint** on disk
- **Evaluation -> Format**: Evaluation reads the **Manifest** for native EraLLM **Subjects** (third-party **Baselines** use their own native formats and carry no EraLLM **Manifest**)
- **Evaluation -> Runtime**: Evaluation drives **Runtime** strictly across the process seam (CLI and files), identically to every third-party **Baseline**
- **Quantization -/-> Evaluation**: Zero code import (`python3 scripts/hygiene_checks.py py-imports .` enforces `erallm_format`/`erallm_quant`/`erallm_eval` import boundaries); tuning inspects only non-**Sealed Split** **Protocols**
- **Paper (external/private) -> Evaluation**: Publications cite immutable **Evidence** records or recorded evaluation receipts only
