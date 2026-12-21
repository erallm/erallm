# Evaluation

The context that measures **Fidelity** and **Throughput** across EraLLM and third-party **Baselines** under pinned **Protocols** to produce immutable **Evidence**.

## Language

**Subject**:
An evaluated artifact-and-runtime pair. Native EraLLM **Subjects** carry a **Format** **Checkpoint** and **Manifest**; third-party **Baselines** use their own native formats (such as GGUF, MLX, or EXL3) without an EraLLM **Manifest**. The BF16 **Reference Model** run is a reference **Subject**, not a third-party **Baseline**.
_Avoid_: candidate

**Baseline**:
A third-party **Subject** measured under the same **Protocol** for comparison.
_Avoid_: anchor, SOTA, competitor

**Protocol**:
A pinned measurement specification fixing corpus, metrics, decoding parameters, numerical invariants (`TF32=False`, FP32 recurrent state), statistical test, and hardware window conditions.
_Avoid_: suite, harness

**Fidelity**:
Closeness of a **Subject**'s output distribution (full-vocabulary FP64 KL divergence against `base_fp32` with `TF32=False`; archived legacy v1 evaluations used top-256 KL and top-1 agreement) or task outcomes to the **Reference Model**.
_Avoid_: quality

**Throughput**:
Token rate of a **Subject** under a **Protocol**, reported separately as **Prefill Throughput** (prompt tokens/s), **Decode Throughput** (generated tokens/s), and **End-to-End Throughput** (fixed prompt + generated tokens over wall-clock time).
_Avoid_: tps

**Sealed Split**:
An evaluation dataset reserved strictly for final acceptance and never inspected during **Recipe** tuning.
_Avoid_: holdout

**Evidence**:
An immutable record of a single **Protocol** run containing **Subject** identity, environment metadata, raw per-item observations, and summary statistics. Automated `erallm-eval` JSON **Evidence** generation is planned (`erallm-eval` currently ships the protocol/Evidence schema and paired-bootstrap statistics skeleton; published numbers trace to recorded evaluation receipts).
_Avoid_: dossier, trial
