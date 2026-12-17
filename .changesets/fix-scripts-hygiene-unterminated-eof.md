---
bump: none
category: fixed
scopes: [scripts]
breaking: false
---

Count an unterminated trailing line after the final LF in `scripts/hygiene_checks.py` (`check_filesize`) so files with 800 LF-terminated lines plus a nonempty trailing fragment are counted as 801 lines and rejected, and add matching self-test fixtures.
