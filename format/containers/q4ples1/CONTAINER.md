# Container Contract: `Q4PLES1`

`Q4PLES1` is an immutable fixed-record split-plane binary container storing host-RAM or unified-memory **PLE** (Per-Layer Embedding) n-gram tables with O(1) lookup.

## Header Layout (`<8sHHHHHHHHQQQIIII`, 64 bytes little-endian)

- Bytes `0..8`: 8-byte ASCII magic `b"Q4PLES1\0"`.
- Bytes `8..10`: `version` (`u16`), MUST equal `1`.
- Bytes `10..12`: `n_heads` (`u16`), MUST equal `16`.
- Bytes `12..14`: `head_dim` (`u16`), MUST equal `128` for canonical `erallm-format` v1 (`Qwen4-35B-A3B`); internal runtime PLE decoders accept positive multiples of `32` (for example `160` for `qwen4_exp`).
- Bytes `14..16`: `window_l` (`u16`), MUST equal `15` (`trellis-w15` window bits).
- Bytes `16..18`: `code_bits` (`u16`), positive multiple of `8`. Runtime decoders additionally require `3 <= code_bytes <= 4096`.
- Bytes `18..20`: `code_bytes` (`u16`), MUST equal `code_bits / 8`.
- Bytes `20..22`: `scale_bits` (`u16`), MUST equal `8`.
- Bytes `22..24`: `flags` (`u16`), feature bitmask (`bit 0 = 1`: `MEAN_FP8`, `bit 1 = 2`: `VALIN_UNIT_NORM`, `bit 2 = 4`: `UNIFORM_F`).
- Bytes `24..32`: `total_rows` (`u64`), positive total row count.
- Bytes `32..40`: `codes_offset` (`u64`), MUST equal `64 + n_heads * (8 + head_dim + 4 + 8)` (`2432` bytes for `16x128`).
- Bytes `40..48`: `scales_offset` (`u64`), MUST equal `codes_offset + total_rows * code_bytes`.
- Bytes `48..52`: `digest_u32` (`u32`), MUST equal `0x37f72431` (32-bit `trellis-w15` **Codebook** digest prefix).
- Bytes `52..56`: `reserved1` (`u32`), MUST equal `0` (canonical readers and serializers reject nonzero values).
- Bytes `56..60`: `meta_crc32` (`u32`), IEEE 802.3 CRC32 checksum over shared metadata bytes `[64..codes_offset]`.
- Bytes `60..64`: `reserved2` (`u32`), MUST equal `0`.

## Shared Metadata & Payload Planes

- Bytes `64..codes_offset` (`2368` bytes for `16x128`): per-head `trellis-w15` `(mult, mask)` `u32` pairs (`16 * 8` B), FP8 E4M3FN mean vectors (`16 * 128` B), FP32 mean scales (`16 * 4` B), and FP32 log-uniform `(lo, step)` scale parameters (`16 * 8` B, finite with `step > 0`).
- Bytes `codes_offset..scales_offset`: packed MSB-first code plane (`total_rows * code_bytes` B).
- Bytes `scales_offset..scales_offset + total_rows`: 8-bit log-uniform scale plane (`total_rows` B). Total file length MUST equal `scales_offset + total_rows`.
- Representative code-plane widths: `64` B/row (`4.0625` exact bpp including 8-bit scale), `72` B/row (`4.5625` bpp), `80` B/row (`5.0625` bpp), and compact `48` B/row tables; runtime Metal mmap shard counts are derived dynamically from `total_rows * code_bytes`.
- Multi-platform decoding: Metal reads via zero-copy mmap on unified memory; CUDA decodes on host CPU with `rayon` deterministic LUT lookup and overlaps pinned DMA transfer with layer execution.
