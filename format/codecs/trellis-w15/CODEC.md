# Codec Specification: `trellis-w15`

`trellis-w15` is an immutable 15-bit sliding-window trellis **Codec** (`WINDOW = 15`, `WINDOW_MASK = 0x7FFF`; 16-bit windows are forbidden).

## Codebook Table

- Authoritative data: `format/codecs/trellis-w15/table.json` (57 rows, even rates `n = 16..=128`, corresponding to `K = 1..=8` bits per weight).
- Digest rule: SHA-256 over ASCII lines `<n>,<mult:08x>,<mask:08x>\n` for `n = 16, 18, ..., 128`.
- Pinned 8-hex prefix: `37f72431` (`0x37f72431`), matched to full 64-hex SHA-256 in `table.json`.
- Generated source tables (`format/rust/src/trellis_w15_table.rs`, `format/python/src/erallm_format/_trellis_w15_table.py`, `runtime/crates/erallm-cuda/csrc/include/trellis_w15_table.cuh`) MUST be produced exclusively by `scripts/gen_format.py` and never edited by hand.

## Tensor Layout Constraints

- Dense and routed expert matrices have logical weight shape `[out, in]` (`[n, k]`) and use 16x16 tiles (`in_tiles = k / 16`, `out_tiles = n / 16`) with dimensions `k` and `n` strictly positive multiples of `128`.
- Ragged MoE layers group experts into at most `32` contiguous rate groups (`MAX_RAGGED_GROUPS = 32`).
- Packed safetensors tensor shapes and payload sizes for a dense `[out, in]` (`[n, k]`) matrix at rate `rate_n` (batched MoE groups prepend `[count]` to all three tensors):
  - `trellis` (`U16`): shape `[in_tiles, out_tiles, rate_n]` (`in_tiles * out_tiles * rate_n * 2` bytes; batched MoE: `[count, in_tiles, out_tiles, rate_n]`)
  - `suh` (`F16`): shape `[k]` (`k * 2` bytes; batched MoE: `[count, k]`)
  - `svh` (`F16`): shape `[n]` (`n * 2` bytes; batched MoE: `[count, n]`)
