---
bump: patch
category: changed
scopes: [runtime]
---

Make streaming `<tool_call>` close-tag scanning in `erallm-tokenizer` incremental (`O(N)` instead of `O(N^2)`), preserving identical events and byte spans across arbitrary chunk splits.
