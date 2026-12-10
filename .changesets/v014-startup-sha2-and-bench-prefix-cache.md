---
bump: patch
scopes: [format, runtime, docs]
category: changed
---

Accelerate `erallm-format` SHA-256 verification via hardware-capable `sha2` (cutting `ple_table.bin` startup verification overhead without weakening fail-closed integrity checks), disable prompt prefix caching by default in `erallm bench` (opt in via `--prefix-cache`) so repeated benchmark iterations measure true uncached prefill, use `wait -n` scheduling in `erallm-cuda/csrc/build_static.sh` to avoid head-of-line compilation stalls, and align `README.md` / `docs/quickstart.md` with `v0.1.3` env and HF Hub resolution behavior.
