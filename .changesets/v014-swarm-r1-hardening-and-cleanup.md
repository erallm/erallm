---
bump: patch
category: fixed
scopes: [format, quant, runtime, docs, scripts]
---

Harden HTTP request framing, bounded incremental body reads, IPv6 host binding, Hugging Face CLI argument validation, pre-filter token logprobs, decode timing denominators, and checkpoint/safetensors/PLE validation across `erallm-format`, `erallm-assets`, `erallm-runtime`, `erallm-server`, `erallm-metal`, `erallm-cuda`, and `erallm-quant`. Fix `Q4PLES1` flag documentation order, align `v0.1.3` docs and verification scripts, drop unused `erallm-format` (`erallm-tokenizer`) and `numpy` (`erallm-format` Python) dependencies, and prune dead code across Metal, CUDA, runtime, and quant modules.
