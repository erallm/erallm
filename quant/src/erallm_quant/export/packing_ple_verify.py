"""RMSNorm+1 folding, affine BF16 packing, Q4PLES1 binary verification, and dense byte-size formulas."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_format import (
    CODEC_TRELLIS_W15,
    CONTAINER_Q4PLES1,
    AuxContainerSpec,
    validate_q4ples1_file,
    verify_builtin_trellis_w15,
)
from erallm_quant import capture, seq
from erallm_quant.config import check_not_tmp, check_read_path

from .io_atomic import (
    PLE_EXPECTED_VOCAB_SIZES,
    Q4PLES1_FLAG_MEAN_FP8,
    Q4PLES1_FLAG_VALIN_UNIT_NORM,
    Q4PLES1_HEADER_BYTES,
    Q4PLES1_MAGIC,
    Q4PLES1_VERSION,
    RMSNORM_PLUS_ONE_SUFFIXES,
    TILE,
    TRELLIS_W15_DIGEST_U32,
    TRELLIS_W15_WINDOW,
    dual_units,
)


def is_rmsnorm_plus_one_key(key: str) -> bool:
    return any(key.endswith(sfx) for sfx in RMSNORM_PLUS_ONE_SUFFIXES)


def fold_rmsnorm_plus_one_u16(w_bf16_u16: np.ndarray) -> np.ndarray:
    f = capture.bf16_u16_to_f32(w_bf16_u16)
    if not np.isfinite(f).all():
        raise FloatingPointError("non-finite value in RMSNorm weight before +1 folding")
    return capture.f32_to_bf16_u16(f + np.float32(1.0))


def pack_affine_bf16_u16(
    w_bf16_u16: np.ndarray, bits: int = 8, group_size: int = 64
) -> dict[str, np.ndarray]:
    """Pack BF16 `[N, K]` weight into exact LSB-first affine U32 + BF16 scales/biases."""
    if bits not in (4, 8):
        raise ValueError(f"affine bits must be 4 or 8, got {bits}")
    if group_size not in (32, 64, 128):
        raise ValueError(f"affine group_size must be 32, 64, or 128, got {group_size}")
    w_f32 = capture.bf16_u16_to_f32(w_bf16_u16)
    if w_f32.ndim != 2:
        raise ValueError(f"pack_affine expects 2D [N, K], got {w_f32.shape}")
    if not np.isfinite(w_f32).all():
        raise FloatingPointError("non-finite values in affine input weight")
    n_rows, k_cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if k_cols % group_size != 0:
        raise ValueError(f"K={k_cols} not divisible by group_size={group_size}")
    ng = k_cols // group_size
    qmax = float((1 << bits) - 1)
    per = 32 // bits
    if k_cols % per != 0:
        raise ValueError(f"K={k_cols} not divisible by {per}")

    x = w_f32.reshape(n_rows, ng, group_size)
    vmin = x.min(axis=-1)
    vmax = x.max(axis=-1)
    biases_u16 = capture.f32_to_bf16_u16(vmin)
    scales_u16 = capture.f32_to_bf16_u16((vmax - vmin) / np.float32(qmax))
    b_f32 = capture.bf16_u16_to_f32(biases_u16)
    s_f32 = capture.bf16_u16_to_f32(scales_u16)
    safe_s = np.where(s_f32 > 0.0, s_f32, np.float32(1.0))
    q = (
        np.where(
            s_f32[..., None] > 0.0,
            np.clip(np.rint((x - b_f32[..., None]) / safe_s[..., None]), 0.0, qmax),
            np.float32(0.0),
        )
        .astype(np.uint32)
        .reshape(n_rows, k_cols // per, per)
    )

    shifts = (np.arange(per, dtype=np.uint32) * np.uint32(bits))[None, None, :]
    packed_u32 = np.bitwise_or.reduce(q << shifts, axis=-1).astype("<u4")
    return {
        "weight": np.ascontiguousarray(packed_u32),
        "scales": np.ascontiguousarray(scales_u16, dtype="<u2"),
        "biases": np.ascontiguousarray(biases_u16, dtype="<u2"),
    }


def parse_and_verify_q4ples1_bin(
    bin_path: str | Path,
    expected_head_dim: int = capture.PLE_ROW_DIM,
    expected_code_bits: int | None = None,
    expected_total_rows: int | None = None,
    spotcheck_rows: int = 16,
    *,
    head_vocab_sizes: Sequence[int] | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Pure-CPU zero-torch verifier for `ple_table.bin` (`Q4PLES1`) backed by `erallm_format.validate_q4ples1_file`."""
    bp = check_read_path(check_not_tmp(bin_path), allowed_read_roots, "ple_table.bin")
    if not bp.is_file():
        raise FileNotFoundError(f"missing Q4PLES1 binary: {bp}")
    file_len = int(bp.stat().st_size)
    with open(bp, "rb") as fh:
        hdr_raw = fh.read(Q4PLES1_HEADER_BYTES)
        if len(hdr_raw) < Q4PLES1_HEADER_BYTES:
            raise ValueError(f"{bp}: truncated header ({len(hdr_raw)} B)")
        (
            magic,
            version,
            n_heads,
            head_dim,
            window_l,
            code_bits,
            code_bytes,
            scale_bits,
            flags,
            total_rows,
            codes_offset,
            scales_offset,
            digest_u32,
            _res1,
            meta_crc32,
            _res2,
        ) = struct.unpack(seq.PLE_BIN_HEADER_FMT, hdr_raw)
        if magic != Q4PLES1_MAGIC:
            raise ValueError(f"{bp}: bad magic {magic!r} != {Q4PLES1_MAGIC!r}")
        if version != Q4PLES1_VERSION:
            raise ValueError(f"{bp}: unsupported version {version}")
        if n_heads != capture.PLE_HEADS:
            raise ValueError(f"{bp}: n_heads {n_heads} != {capture.PLE_HEADS}")
        if head_dim != expected_head_dim:
            raise ValueError(f"{bp}: head_dim {head_dim} != {expected_head_dim}")
        if window_l != TRELLIS_W15_WINDOW:
            raise ValueError(f"{bp}: window_l {window_l} != {TRELLIS_W15_WINDOW}")
        if scale_bits != 8:
            raise ValueError(f"{bp}: scale_bits {scale_bits} != 8")
        if code_bits % 8 != 0 or code_bytes != code_bits // 8:
            raise ValueError(f"{bp}: invalid code_bits={code_bits}, code_bytes={code_bytes}")
        if expected_code_bits is not None and code_bits != expected_code_bits:
            raise ValueError(f"{bp}: code_bits {code_bits} != expected {expected_code_bits}")
        if expected_total_rows is not None and total_rows != expected_total_rows:
            raise ValueError(f"{bp}: total_rows {total_rows} != expected {expected_total_rows}")
        if digest_u32 != TRELLIS_W15_DIGEST_U32:
            raise ValueError(
                f"{bp}: trellis_digest 0x{digest_u32:08x} != 0x{TRELLIS_W15_DIGEST_U32:08x}"
            )
        expect_shared = 16 * 8 + 16 * head_dim + 16 * 4 + 16 * 8
        expect_codes_off = Q4PLES1_HEADER_BYTES + expect_shared
        if codes_offset != expect_codes_off:
            raise ValueError(f"{bp}: codes_offset {codes_offset} != {expect_codes_off}")
        expect_scales_off = codes_offset + total_rows * code_bytes
        if scales_offset != expect_scales_off:
            raise ValueError(f"{bp}: scales_offset {scales_offset} != {expect_scales_off}")
        expect_file_len = scales_offset + total_rows
        if file_len != expect_file_len:
            raise ValueError(f"{bp}: file_len {file_len} != expected {expect_file_len}")

        validate_q4ples1_file(
            bp,
            AuxContainerSpec(
                container=CONTAINER_Q4PLES1,
                version=int(version),
                file=bp.name,
                codec=CODEC_TRELLIS_W15,
                codebook_digest=verify_builtin_trellis_w15(),
                code_bits=int(code_bits),
                scale_bits=int(scale_bits),
                total_rows=int(total_rows),
                n_heads=int(n_heads),
                head_dim=int(head_dim),
                sha256=None,
            ),
        )

        meta_raw = fh.read(expect_shared)
        if len(meta_raw) != expect_shared:
            raise ValueError(f"{bp}: truncated shared metadata")
        got_crc = zlib.crc32(meta_raw) & 0xFFFFFFFF
        if got_crc != meta_crc32:
            raise ValueError(f"{bp}: metadata CRC32 mismatch 0x{got_crc:08x} != 0x{meta_crc32:08x}")

        off = 0
        pairs = np.frombuffer(meta_raw[off : off + 128], dtype="<u4").reshape(16, 2)
        off += 128
        mu_fp8 = np.frombuffer(meta_raw[off : off + 16 * head_dim], dtype=np.uint8).reshape(
            16, head_dim
        )
        off += 16 * head_dim
        mu_scale = np.frombuffer(meta_raw[off : off + 64], dtype="<f4")
        off += 64
        scale_lo_step = np.frombuffer(meta_raw[off : off + 128], dtype="<f4").reshape(16, 2)

        if not (np.isfinite(mu_scale).all() and np.isfinite(scale_lo_step).all()):
            raise FloatingPointError(f"{bp}: non-finite metadata floats")
        for h in range(16):
            if float(scale_lo_step[h, 1]) <= 0.0:
                raise ValueError(f"{bp}: head {h} scale_step <= 0")

        n_spot = min(int(spotcheck_rows), int(total_rows))
        if n_spot > 0:
            rng = np.random.default_rng(20261204)
            sample_rows = sorted(
                {
                    0,
                    int(total_rows) - 1,
                    *rng.integers(0, int(total_rows), size=n_spot).tolist(),
                }
            )
            ends = np.array(
                [((t + 1) * code_bits) // head_dim for t in range(head_dim)], dtype=np.int32
            )
            win_idx = (
                ends[:, None]
                - TRELLIS_W15_WINDOW
                + np.arange(TRELLIS_W15_WINDOW, dtype=np.int32)[None, :]
            ) % code_bits
            shifts = (TRELLIS_W15_WINDOW - 1 - np.arange(TRELLIS_W15_WINDOW, dtype=np.int32))[
                None, :
            ]
            luts: dict[tuple[int, int], np.ndarray] = {}
            head_ends = np.cumsum(
                head_vocab_sizes if head_vocab_sizes is not None else PLE_EXPECTED_VOCAB_SIZES,
                dtype=np.int64,
            )
            for r in sample_rows:
                hj = min(int(np.searchsorted(head_ends, r, side="right")), 15)
                pair = (int(pairs[hj, 0]), int(pairs[hj, 1]))
                if pair not in luts:
                    cw = np.arange(1 << TRELLIS_W15_WINDOW, dtype=np.uint32)
                    p_m = (cw * np.uint32(pair[0])) & np.uint32(pair[1])
                    lo = (
                        (p_m & np.uint32(0xFFFF))
                        .astype(np.uint16)
                        .view(np.float16)
                        .astype(np.float32)
                    )
                    hi = (
                        (p_m >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
                    )
                    s16 = (lo + hi).astype(np.float16).astype(np.float32)
                    luts[pair] = (s16 * np.float32(4096.0)).astype(np.float16).astype(np.float32)
                fh.seek(codes_offset + r * code_bytes)
                cbuf = np.frombuffer(fh.read(code_bytes), dtype=np.uint8)
                fh.seek(scales_offset + r)
                s_idx = int(fh.read(1)[0])
                bits_u = np.unpackbits(cbuf, bitorder="big")
                st = np.sum(bits_u[win_idx].astype(np.int32) << shifts, axis=1)
                q = luts[pair][st].astype(np.float64)
                qn = float(np.linalg.norm(q))
                q_u = q / max(qn, 1e-12) if (flags & Q4PLES1_FLAG_VALIN_UNIT_NORM) else q
                mu = (
                    (seq.fp8_e4m3fn_u8_to_f32_np(mu_fp8[hj]) * mu_scale[hj]).astype(np.float64)
                    if (flags & Q4PLES1_FLAG_MEAN_FP8)
                    else np.zeros(head_dim)
                )
                alpha = float(
                    np.exp(
                        np.float32(scale_lo_step[hj, 0])
                        + np.float32(s_idx) * np.float32(scale_lo_step[hj, 1])
                    )
                )
                rec = (mu + alpha * q_u).astype(np.float32)
                if not np.isfinite(rec).all():
                    raise FloatingPointError(f"{bp}: non-finite decoded PLE row {r}")

    return {
        "path": str(bp),
        "version": int(version),
        "n_heads": int(n_heads),
        "head_dim": int(head_dim),
        "window_l": int(window_l),
        "code_bits": int(code_bits),
        "code_bytes": int(code_bytes),
        "scale_bits": int(scale_bits),
        "flags": int(flags),
        "total_rows": int(total_rows),
        "codes_offset": int(codes_offset),
        "scales_offset": int(scales_offset),
        "trellis_digest": f"0x{digest_u32:08x}",
        "meta_crc32": f"0x{meta_crc32:08x}",
        "spotcheck_rows": n_spot,
        **dual_units(file_len),
    }


def expected_dense_stq_kn(base: str, cfg: dict[str, Any]) -> tuple[int, int] | None:
    """Exact mirror of `stq.rs::expected_dense_stq_kn_cfg` for `qwen4_moe`."""
    d = int(cfg["hidden_size"])
    v = int(cfg["vocab_size"])
    sh_i = int(cfg["shared_expert_intermediate_size"])
    gdn_vd = int(cfg["linear_num_value_heads"]) * int(cfg["linear_value_head_dim"])
    gdn_ch = 2 * int(cfg["linear_num_key_heads"]) * int(cfg["linear_key_head_dim"]) + gdn_vd
    qsa_out = int(cfg["num_attention_heads"]) * int(cfg["head_dim"])
    qsa_qrows = 2 * qsa_out
    qsa_kvrows = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    idx_out = (int(cfg["indexer_n_heads"]) + int(cfg["indexer_kv_heads"])) * int(
        cfg["indexer_head_dim"]
    )

    if base == "language_model.lm_head":
        return (d, v)
    if base.endswith(".linear_attn.in_proj_qkv"):
        return (d, gdn_ch)
    if base.endswith(".linear_attn.in_proj_z"):
        return (d, gdn_vd)
    if base.endswith(".linear_attn.out_proj"):
        return (gdn_vd, d)
    if base.endswith(".self_attn.o_proj"):
        return (qsa_out, d)
    if base.endswith(".self_attn.q_proj"):
        return (d, qsa_qrows)
    if base.endswith(".self_attn.k_proj") or base.endswith(".self_attn.v_proj"):
        return (d, qsa_kvrows)
    if base.endswith(".self_attn.indexer.index_qk_proj"):
        return (d, idx_out)
    if base.endswith(".mlp.shared_expert.gate_proj") or base.endswith(".mlp.shared_expert.up_proj"):
        return (d, sh_i)
    if base.endswith(".mlp.shared_expert.down_proj"):
        return (sh_i, d)
    return None


def stq_dense_bytes(k: int, n: int, rate_n: int = 96) -> int:
    if k % 128 != 0 or n % 128 != 0:
        raise ValueError(f"stq_dense_bytes requires k,n multiples of 128, got ({k}, {n})")
    return (k // TILE) * (n // TILE) * rate_n * 2 + (k + n) * 2


def affine_bytes(n: int, k: int, bits: int = 8, gs: int = 64) -> int:
    if k % gs != 0 or (k * bits) % 32 != 0:
        raise ValueError(f"affine_bytes invalid (n={n}, k={k}, bits={bits}, gs={gs})")
    return n * (k * bits // 8) + 2 * n * (k // gs) * 2
