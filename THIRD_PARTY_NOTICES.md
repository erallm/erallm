# Third-Party Notices

EraLLM is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

This repository includes third-party codebooks, format conventions, and runtime derivations governed by Apache-2.0-compatible permissive licenses (MIT, Modified MIT, and BSD-3-Clause). All upstream licenses, commit SHAs, and copyrights below were verified directly against their upstream repositories on 2026-12-08. EraLLM contains zero GPL/LGPL/AGPL source code.

## 1. Third-Party Codebooks, Formats, Quantization, and Runtime Components

| Component | Repository Path(s) | Upstream Source | Upstream Commit SHA | License | Copyright |
|---|---|---|---|---|---|
| `trellis-w15` 57-row `(mult, mask)` codebook table (`digest 37f72431`) and CSV SHA-256 digest rule | `format/codecs/trellis-w15/table.json`, generated Rust/Python/CUDA tables, `format/rust/src/lib.rs`, `format/python/src/erallm_format/manifest.py`; consumed via `erallm_format` in `quant/src/erallm_quant/trellis/codec.py`, `quant/src/erallm_quant/seq/ple_table.py`, `quant/src/erallm_quant/export/{io_atomic.py,ple_codec.py,ple_export.py,packing_ple_verify.py}` | `https://github.com/beamivalice/sushi` (`src/exl3/codebook_tables.zig`) | `3f06602fa7f2f65cbf0fcf6e6f076ee6389d1731` | MIT | `Copyright (c) 2026 Theinruj Toranavikrai`; `Copyright (c) 2026 David Dalcu` |
| 16x16 trellis tile layout conventions and `tensor_core_perm` (`PERM`/`PERM_I`, `TENSOR_CORE_PERM`) | `format/`, `quant/src/erallm_quant/trellis/{codec.py,ldlq_polish.py,pack.py,regularize.py}`, `quant/src/erallm_quant/seq/decoders.py`, `quant/src/erallm_quant/dense/{stage_a.py,layer_bf16.py,layer_seq.py,quant_ops.py}`, `quant/src/erallm_quant/experts/comp_pack.py` (and Phase 1 runtime cutover) | `https://github.com/turboderp-org/exllamav3` | `1a572759cac402190a9a2b4e0d2cd0bed08c0896` | MIT | `Copyright (c) 2025 Turboderp` |
| Byte-level BPE `_gpt2_bytes_to_unicode` lookup table | `quant/src/erallm_quant/export/tokenizer_cfg.py` (`_gpt2_bytes_to_unicode`) | `https://github.com/openai/gpt-2` (`src/encoder.py`) | `9b63575ef42771a015060c964af2c3da4cf7c8ab` | Modified MIT | `Software Copyright (c) 2019 OpenAI` |

### Optional Quantization Build & Execution Dependencies

EraLLM has zero PyCUDA dependencies anywhere in the repository. Optional GPU quantization dependencies `torch` (`torch.utils.cpp_extension`, BSD-3-Clause) and `triton` (MIT) are lazy-imported exclusively in `quant/src/erallm_quant/_deps.py` and `quant/src/erallm_quant/kernels/{loader.py,triton_ops.py}` so 0-GPU base environments and local `check.sh full` never require them (CI runs a separate `python-torch` job using the CPU-only `torch` wheel).

### Optional Windows CUDA Runtime Redistributables

Prebuilt Windows CUDA release workflows (`.github/workflows/release-binaries.yml`) package unmodified NVIDIA CUDA 12.8 runtime libraries (`cublas64_12.dll`, `cublasLt64_12.dll`) in a companion `-cuda12-runtime.zip` archive alongside NVIDIA's `NVIDIA_CUDA_EULA.txt` from the official NVIDIA CUDA Toolkit redistributable archive, in accordance with Attachment A (Redistributable Files) of the NVIDIA CUDA Toolkit End-User License Agreement. Target machines still require an NVIDIA Display Driver (`nvcuda.dll`).

### Phase 1 Runtime Attributions (`runtime/`)

The Phase 1 runtime cutover includes the following MIT-licensed derivations. Each upstream notice is reproduced under the same MIT terms as the table above.

| Component | Repository Path(s) | Upstream Source | Upstream Commit(s) | License | Copyright |
|---|---|---|---|---|---|
| Speculative-decoding control modules (`cost_gate`, `pld` `SotaIndex` guards, `round_cost`, `CopyBackoff`) | `runtime/crates/erallm-runtime/src/speculative/{mod.rs,cost_gate.rs,pld.rs,round_cost.rs}`, `runtime/crates/erallm-runtime/src/engine/{controller.rs,candidates.rs}` | `https://github.com/beamivalice/sushi` | `9a0f263f`, `7fb4cb9a`, `e3987989` | MIT | `Copyright (c) 2026 Theinruj Toranavikrai`; `Copyright (c) 2026 David Dalcu` |
| Speculative-decoding round-cost and copy-backoff policy (PR #523) | same paths as the row above | `https://github.com/ddalcu/mlx-serve` (PR #523) | PR #523 | MIT | `Copyright (c) 2026 David Dalcu` |
| Masked QSA simdgroup fragment coordinates (`w6e_coord`) and gather-threshold default | `runtime/crates/erallm-metal/src/q38c/qsa/{wave6e.rs,wave6e_msl.rs}` | `https://github.com/beamivalice/sushi` | `9a0f263f`, `7fb4cb9a`, `e3987989` | MIT | `Copyright (c) 2026 Theinruj Toranavikrai`; `Copyright (c) 2026 David Dalcu` |
| `trellis-w15` codebook digest rule and YaRN ramp bounds (consumed from `format/`, no hand-copied tables) | `runtime/crates/erallm-metal/src/q38c/stq/{mod.rs,rope.rs}`, `runtime/crates/erallm-assets/src/trellis.rs` | `https://github.com/beamivalice/sushi`: codebook digest rule from `src/exl3/codebook_tables.zig`; YaRN ramp bounds from `src/mrope.zig` | `3f06602fa7f2f65cbf0fcf6e6f076ee6389d1731` (both files) | MIT | `Copyright (c) 2026 Theinruj Toranavikrai`; `Copyright (c) 2026 David Dalcu` |
| 16x16 trellis tile layout and `tensor_core_perm` decode conventions | `runtime/crates/erallm-assets/src/{lib.rs,trellis.rs}`, `runtime/crates/erallm-metal/src/q38c/stq/{mod.rs,decode.rs}`, `runtime/crates/erallm-metal/src/q38c/stq_kern/msl_core.rs`, `runtime/crates/erallm-cuda/csrc/src/{trellis_gemv_core.cuh,trellis_dense_gemv*.cu,trellis_dense_gemv_kern.cuh,trellis_moe_gemv.cu,trellis_mma_prefill*.cu,trellis_mma_prefill_v2.cuh,trellis_smallm_mma.cu}` | `https://github.com/turboderp-org/exllamav3` | `1a572759cac402190a9a2b4e0d2cd0bed08c0896` | MIT | `Copyright (c) 2025 Turboderp` |

The runtime contains zero GPL/LGPL/AGPL source. Competitor benchmark entry points that load QTIP (GPL-3.0) kernels were excluded from the cutover allowlist.

### Redistributed Checkpoint Reference Model

Quantized `Qwen4-35B-A3B` **Checkpoints** are derived from the upstream **Reference Model** `Qwen/Qwen4-35B-A3B`:

- License: `Apache-2.0`; `Copyright 2026 Alibaba Cloud`. The upstream repository ships no `NOTICE` file.
- Quantized from the `2026-12-04` upstream snapshot, which predates the `2026-12-07` upstream MTP module update.
- Every published **Checkpoint** directory includes the upstream `LICENSE` file.

### Academic Method Acknowledgments (No Upstream Source Code Copied)

- **QTIP** (Tseng et al., NeurIPS 2024, arXiv:2406.11235): Bitshift TCQ and tail-biting Viterbi mathematical formulation (independent clean-room implementation; zero source code copied from `Cornell-RelaxML/qtip` (GPL-3.0)) in `quant/src/erallm_quant/kernels/csrc/{fast_viterbi_core.cuh,fast_viterbi_launcher.cu,fast_viterbi_cpu_emu.cpp,fv128_core.cuh,fv128_launcher.cu,viterbi_ng.cu}`, `quant/src/erallm_quant/kernels/triton_ops.py` (`_fv_triton_kernel`), `quant/src/erallm_quant/trellis/viterbi.py`, and `quant/src/erallm_quant/export/ple_codec.py` (`viterbi_128_oracle_np`).
- **QuIP#** (Tseng et al., ICML 2024, arXiv:2402.04396): Block-128 Hadamard rotation and LDLQ mathematical formulation in `quant/src/erallm_quant/kernels/csrc/fwht128.cu`, `quant/src/erallm_quant/hessian.py`, and `quant/src/erallm_quant/trellis/{regularize.py,ldlq_polish.py}`.
- **YAQA** (Tseng et al., 2025, arXiv:2505.22988): Two-sided Fisher / Kronecker-factored Hessian rounding (`ldlq2_16`) in `quant/src/erallm_quant/yaqa.py`, `quant/src/erallm_quant/trellis/ldlq_polish.py`, and `quant/src/erallm_quant/experts/{wave3.py,wave3_helpers.py}`.
- **GPTQ** (Frantar et al., ICLR 2023, arXiv:2210.17323): Cholesky affine quantization rounding in `quant/src/erallm_quant/dense/quant_ops.py`.
- **Simplex QP & Frank-Wolfe**: Duchi et al. (ICML 2008) Euclidean simplex projection and adaptive-restart FISTA (O'Donoghue & Candes, 2015) in `quant/src/erallm_quant/kernels/csrc/simplex_qp.cpp` and `quant/src/erallm_quant/hin/w64_fast.py`; away-step Frank-Wolfe in `quant/src/erallm_quant/hin/loost.py`.
- **Gated DeltaNet (GDN)** (Yang et al., ICLR 2025): Clean-room 45-line Gated DeltaNet recurrence in `quant/src/erallm_quant/kernels/triton_ops.py` (zero upstream FLA source code copied).
- **Speculative Decoding & PLD** (Leviathan et al., 2023; Chen et al., 2023; Saxena, 2023): Exact speculative rejection sampling and prompt lookup decoding.

## 2. Upstream License Texts

### `beamivalice/sushi` (and inherited `ddalcu/mlx-serve` terms) (MIT License)

```text
MIT License

Copyright (c) 2026 Theinruj Toranavikrai
Copyright (c) 2026 David Dalcu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `turboderp-org/exllamav3` (MIT License)

```text
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `openai/gpt-2` (Modified MIT License)

```text
Modified MIT License

Software Copyright (c) 2019 OpenAI

We don’t claim ownership of the content you create with GPT-2, so it is yours to do with as you please.
We only ask that you use GPT-2 responsibly and clearly indicate your content was created using GPT-2.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.
The above copyright notice and this permission notice need not be included
with content created by the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.
```
