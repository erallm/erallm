---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Chunk `Enc::hc` on the generic hyper-connection path when `mt` exceeds the compiled K-sliced affine/FRT width (`MMAX`), fixing a Metal prefill panic on zero-centred checkpoints with affine-8 MTP hyper-connection mixers under `--speculative auto` and `--speculative mtp`.
