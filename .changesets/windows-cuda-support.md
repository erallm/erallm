---
bump: minor
category: added
scopes: [runtime, ci]
---

Add native Windows x64 (x86_64-pc-windows-msvc) runtime, CUDA 12.8 MSVC build/multi-arch fatbin support, windows-2022 0-GPU CI, and Windows zip release packaging. Windows binaries link the static C runtime (no VC++ Redistributable), and the PLE warm-up uses `PrefetchVirtualMemory`.
