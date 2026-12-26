---
bump: patch
category: fixed
scopes: [runtime]
---

Coalesce per-layer MoE bit-group allocations (`trellis`, `suh`, `svh`) into three 256-byte-aligned GPU slabs in `erallm-cuda` (trunk and MTP layers), eliminating per-group `cudaMalloc` 2 MiB physical page fragmentation on mixed-rate checkpoints without changing kernel ABIs.
