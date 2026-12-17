---
bump: patch
category: fixed
scopes: [runtime]
breaking: false
---

Enforce exact Safetensors payload-length validation for declared Metal checkpoint stores, align Metal `partial_rotary_factor` precedence and pre-load rotary geometry validation with `erallm-runtime` before mutating process state, and replace process-wide environment variable mutation during Metal shader generation with an explicit resident-input policy.
