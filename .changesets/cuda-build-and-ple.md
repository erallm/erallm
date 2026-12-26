---
bump: patch
category: changed
scopes: [runtime]
---

Build CUDA sources directly from Cargo, check SM80 support before weight upload, release uploaded Linux shard mappings before page-cache hints, and overlap host PLE decoding with the first CUDA layer.
