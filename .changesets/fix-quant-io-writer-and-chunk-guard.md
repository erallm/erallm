---
bump: patch
category: fixed
scopes: [quant]
breaking: false
---

Reject nonpositive or non-integer `chunk` values in `erallm_quant._io.file_sha256` (also re-exported by `erallm_quant.export.file_sha256`) instead of returning the empty-input digest for `chunk=0`, and reuse `erallm_quant._io.atomic_write_text` in `erallm_quant.cli_alloc._atomic_write_json`.
