---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Validate the effective overlay-resolved Metal `embed_tokens` triplet against Metal's fixed group-64 shader contract (`U32` weight `[vocab, hidden_size * bits / 32]` for 4/8-bit, `BF16` scales/biases `[vocab, hidden_size / 64]`, exact checked bytes, single-store origin, manifest codec reconciliation, and embedding bit-width override consistency) before profile publication, and isolate global embedding width publication from preflight and worker overlay store openers via staged nonpublishing openers.
