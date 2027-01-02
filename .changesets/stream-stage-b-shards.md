---
bump: patch
category: changed
scopes: [quant]
---

Reduce peak memory during Stage B export by copying tensor payloads into output shards in bounded chunks.
