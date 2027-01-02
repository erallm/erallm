---
bump: patch
category: changed
scopes: [runtime]
---

Metal sessions no longer size the legacy expert scratch for the whole prefill chunk: 249 MiB less unified memory at the default 1,024 prefill rows and 999 MiB less at 4,096.
