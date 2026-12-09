# Format

The sole on-disk contract shared between **Quantization** and **Runtime**, defining how quantized parameters are described, encoded, verified, and stored.

## Language

**Format Contract**:
The normative specifications under `format/` (`FORMAT.md`, `codecs/*/CODEC.md`, `containers/*/CONTAINER.md`) governing every **Checkpoint**.

**Checkpoint**:
An immutable directory of files consisting of one **Manifest**, its referenced **Encoded Tensor** shards, optional **Aux Container** payloads, tokenizer files (`tokenizer.json`, `tokenizer_config.json`, optional `chat_template.jinja` / `tiktoken.model`), `generation_config.json`, and `LICENSE`. Minimal **Conformance Vectors** omit tokenizer and license files.
_Avoid_: bundle, model dir

**Native v1 Checkpoint**:
A **Checkpoint** with `"format": "erallm-checkpoint"`, `"format_version": 1`, Safetensors shards (`model-*-of-*.safetensors`), and no legacy `config.json` or `model.safetensors.index.json`. Public readers accept only native v1 checkpoints and reject legacy exports fail-closed.

**Manifest**:
The self-describing root document (`manifest.json`) of a **Checkpoint** declaring the **Format Version**, **Architecture**, `eos_token_ids`, per-tensor **Codec** assignments, **Aux Container** descriptors, and integrity digests.
_Avoid_: config, metadata

**Format Version**:
The contract version declared in a **Manifest** (`format_version: 1`) that determines whether a reader can accept a **Checkpoint**.
_Avoid_: schema version

**Codec**:
A named, immutable tensor storage rule (`trellis-w15`, `affine`, `raw`; see ADR-0003) mapping stored bytes back to tensor values.
_Avoid_: spec, scheme, quant method

**Codebook**:
An immutable constant array referenced by a **Codec** that uses one (`trellis-w15`) and pinned by a cryptographic digest (`37f72431`). `affine` and `raw` carry no **Codebook**.
_Avoid_: LUT

**Encoded Tensor**:
A single parameter tensor stored under a declared **Codec** and its codec-specific parameters (`rate_n` for `trellis-w15`, `bits` and `group_size` for `affine`, `dtype` for `raw`).
_Avoid_: blob

**Rate Index (`rate_n`)**:
Per-tensor integer rate parameter for `trellis-w15` (even integers `16..=128`, in units of `1/16` bit per weight, giving 57 rates from 1.000 to 8.000 bpw in 1/8-bit steps).

**Aux Container**:
An auxiliary binary container declared in `manifest.aux_containers` with its own immutable magic and container version, such as `Q4PLES1` (`ple_table.bin`).

**PLE (Per-Layer Embedding)**:
A hashed n-gram embedding table injected at designated transformer layers (`architecture.topology.ple_layer_ids`, 1-based layer numbers in `1..=num_layers`) and stored in a `Q4PLES1` **Aux Container** (`ple_table.bin`).

**Architecture**:
The computation topology identifier (`architecture.id`) and hyperparameters (`architecture.topology`) that tell a **Runtime** **Backend** whether it can execute a **Checkpoint**.
_Avoid_: arch config

**Conformance Vector**:
A minimal synthetic **Checkpoint** under `format/vectors/` paired with pinned manifests, container headers, and integrity digests verified across Python and Rust (`erallm-format` writers and readers). Bit-exact decoded FP32 weight vectors are planned.
_Avoid_: golden file
