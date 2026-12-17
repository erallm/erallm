---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Bound runtime transformer layer counts (`MAX_MODEL_LAYERS`) and use fallible `Vec::try_reserve_exact` allocations when constructing checkpoint `layer_is_linear` and `ple_layer_mask` buffers, and validate `erallm bench --prompt-len` against active context capacity and `MAX_BENCH_PROMPT_LEN` with fallible buffer reservation before allocating prompt tokens.
