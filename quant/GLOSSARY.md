# Quantization

The context that transforms a **Reference Model** into a **Format** **Checkpoint** according to a reproducible **Recipe**. In v0.1, public **Presets** reproduce maintainer exports using precomputed intermediates; standalone BF16-to-Checkpoint quantization is on the roadmap.

## Language

**Base Model**:
The upstream HuggingFace repository and pinned revision from which checkpoints are derived (for v0.1, `Qwen/Qwen4-35B-A3B` at its 2026-12-04 snapshot, prior to the 2026-12-07 upstream MTP module update).

**Reference Model**:
The unquantized BF16 weights of one pinned **Base Model** revision, serving as the input to quantization and the ground truth for **Fidelity**.
_Avoid_: teacher, original

**Calibration Set**:
A fixed corpus used during quantization to estimate tensor sensitivity, audited to have zero 16-gram overlap against every evaluation **Protocol** corpus checked by `erallm-quant`.
_Avoid_: calib data, train set

**Recipe**:
A serializable specification declaring the **Codec**, target **Rate**, **Allocation**, and optimization steps used to produce a **Checkpoint**. Under pinned hardware, `TF32=False`, and pinned intermediates, an identical **Recipe** reproduces an identical **Checkpoint**.
_Avoid_: pipeline, levers

**Preset**:
A published **Recipe** bound to one **Rate Label** in `quant/src/erallm_quant/presets/public_presets.json`, selected via `erallm-quant run --bpw <float>`.

**Rate**:
Measured average storage per parameter (`8 * (encoded shard bytes + PLE aux container bytes) / base_model_params`, reported to 4 decimals such as `4.2401 bpw` and `3.3030 bpw`; excludes `manifest.json`, tokenizer assets, and `LICENSE`).

**Rate Label**:
One-decimal public variant identifier (`<X.Y>bpw`, such as `4.2bpw`, `3.3bpw`) derived from measured **Rate** and used in HuggingFace repository names (`<BaseModel>-EraLLM-<X.Y>bpw`).
_Avoid_: tier A, tier B, 24GB, Q4_K_XL

**Disk Size** and **Non-PLE Size**:
**Disk Size** (`Disk GiB`) is the counted checkpoint payload plus the 7 named metadata files (`LICENSE`, `manifest.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `tiktoken.model`, `chat_template.jinja`, matching `verify_exported_checkpoint`). **Non-PLE Size** (`Non-PLE GiB`) is the encoded Safetensors shard bytes excluding `ple_table.bin`.

**Collection** and **Model Card**:
One HuggingFace **Collection** (`<BaseModel> · EraLLM`) groups at most 3 published per-rate repositories per **Base Model** (ADR-0004). Each repository carries its own **Model Card** under `docs/hf_model_cards/`.

**Allocation**:
The assignment of a global **Rate** budget across layers and parameter groups inside a **Recipe**.
_Avoid_: bit plan

**Quantizer**:
The algorithm that encodes a reference weight tensor into an **Encoded Tensor** for a given **Codec** and target rate.
_Avoid_: compressor
