"""Exact integer byte formulas for zero-profile streaming budget resolution (no floats)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from erallm_format import Q4PLES1_HEADER_BYTES
from erallm_quant.config.guards import _is_int, _req

TRELLIS_DIVISOR = 128
VALID_TRELLIS_RATES: tuple[int, ...] = (2, 3, 4, 5, 6)
VALID_AFFINE_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)
VALID_PLE_BITS_PAYLOAD: tuple[int, ...] = (3, 4, 5, 6)

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

# Conservative per-tensor header reserve covering safetensors JSON headers + manifest.json entries.
_HEADER_BYTES_PER_TENSOR = 600
_HEADER_BASE_BYTES = 4096


def _req_pos_int(val: object, name: str) -> int:
    _req(_is_int(val), f"{name} must be a positive int, got {val!r}")
    assert isinstance(val, int)
    _req(val > 0, f"{name} must be a positive int, got {val!r}")
    return int(val)


def _req_nonneg_int(val: object, name: str) -> int:
    _req(_is_int(val), f"{name} must be a non-negative int, got {val!r}")
    assert isinstance(val, int)
    _req(val >= 0, f"{name} must be a non-negative int, got {val!r}")
    return int(val)


def trellis_bytes(n: int, k: int, rate: int) -> int:
    """Exact encoded payload bytes for one `(n, k)` matrix in `trellis-w15` at integer `rate` in 2..6."""
    ni = _req_pos_int(n, "n")
    ki = _req_pos_int(k, "k")
    ri = _req_pos_int(rate, "rate")
    _req(
        ni % TRELLIS_DIVISOR == 0 and ki % TRELLIS_DIVISOR == 0,
        f"trellis-w15 requires dimensions divisible by {TRELLIS_DIVISOR}, got ({ni}, {ki})",
    )
    _req(ri in VALID_TRELLIS_RATES, f"trellis rate must be in {VALID_TRELLIS_RATES}, got {ri}")
    return (ni * ki * ri) // 8 + 2 * (ni + ki)


def affine8_bytes(n: int, k: int, *, group_size: int = 64) -> int:
    """Exact encoded payload bytes for one `(n, k)` matrix in 8-bit groupwise affine quantization."""
    ni = _req_pos_int(n, "n")
    ki = _req_pos_int(k, "k")
    gs = _req_pos_int(group_size, "group_size")
    _req(
        gs in VALID_AFFINE_GROUP_SIZES,
        f"affine group_size must be in {VALID_AFFINE_GROUP_SIZES}, got {gs}",
    )
    _req(ki % gs == 0, f"affine8 requires in_dim k={ki} divisible by group_size={gs}")
    return ni * ki + ((ni * ki) // gs) * 4


def raw_bytes(shape: Sequence[int], dtype: str = "BF16") -> int:
    """Exact raw tensor payload bytes for `shape` and safetensors `dtype`."""
    _req(
        isinstance(dtype, str) and dtype in DTYPE_ITEMSIZE,
        f"unsupported safetensors dtype {dtype!r}",
    )
    dims: list[int] = []
    for idx, d in enumerate(shape):
        dims.append(_req_nonneg_int(d, f"shape[{idx}]"))
    return math.prod(dims) * DTYPE_ITEMSIZE[dtype]


def dense_matrix_bytes(
    n: int,
    k: int,
    codec: str,
    *,
    dtype: str = "BF16",
    group_size: int = 64,
    trellis_rate: int = 6,
) -> int:
    """Exact encoded payload bytes for a 2D dense matrix under `trellis-w15`, `affine`, or `raw`."""
    if codec == "trellis-w15":
        return trellis_bytes(n, k, trellis_rate)
    if codec == "affine":
        return affine8_bytes(n, k, group_size=group_size)
    if codec == "raw":
        return raw_bytes((n, k), dtype=dtype)
    raise ValueError(f"unsupported dense codec {codec!r}")


def expert_unit_bytes(hidden_size: int, intermediate_size: int) -> int:
    """Exact payload bytes per 1 unit (`1 bit` of one `(h, i)` expert matrix) in `trellis-w15`."""
    h = _req_pos_int(hidden_size, "hidden_size")
    i = _req_pos_int(intermediate_size, "intermediate_size")
    _req(
        h % TRELLIS_DIVISOR == 0 and i % TRELLIS_DIVISOR == 0,
        f"expert dimensions must be divisible by {TRELLIS_DIVISOR}, got (h={h}, i={i})",
    )
    return (h * i) // 8


def expert_scale_bytes(num_experts: int, hidden_size: int, intermediate_size: int) -> int:
    """Exact F16 Hadamard scale bytes (`suh` + `svh`) for `num_experts` SwiGLU experts (3 matrices each)."""
    e = _req_pos_int(num_experts, "num_experts")
    h = _req_pos_int(hidden_size, "hidden_size")
    i = _req_pos_int(intermediate_size, "intermediate_size")
    return e * 3 * 2 * (h + i)


def experts_layer_bytes(
    units: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> int:
    """Exact payload bytes for one MoE layer with `units` allocated across `num_experts` experts."""
    u = _req_nonneg_int(units, "units")
    return u * expert_unit_bytes(hidden_size, intermediate_size) + expert_scale_bytes(
        num_experts, hidden_size, intermediate_size
    )


def mtp_experts_bytes(
    k_mtp: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> int:
    """Exact payload bytes for one MTP MoE layer encoded uniformly at rate `k_mtp` in 2..6."""
    km = _req_pos_int(k_mtp, "k_mtp")
    _req(km in VALID_TRELLIS_RATES, f"k_mtp must be in {VALID_TRELLIS_RATES}, got {km}")
    e = _req_pos_int(num_experts, "num_experts")
    return experts_layer_bytes(3 * e * km, e, hidden_size, intermediate_size)


def ple_bytes(total_rows: int, ple_bits: int, *, head_dim: int = 128) -> int:
    """Exact Q4PLES1 packed PLE table bytes: `2432 + total_rows * (head_dim * ple_bits // 8 + 1)`."""
    rows = _req_pos_int(total_rows, "total_rows")
    pb = _req_pos_int(ple_bits, "ple_bits")
    hd = _req_pos_int(head_dim, "head_dim")
    _req(pb in VALID_PLE_BITS_PAYLOAD, f"ple_bits must be in {VALID_PLE_BITS_PAYLOAD}, got {pb}")
    _req(hd % 8 == 0, f"PLE head_dim must be divisible by 8, got {hd}")
    return int(Q4PLES1_HEADER_BYTES) + rows * ((hd * pb) // 8 + 1)


def header_reserve_bytes(n_tensors: int) -> int:
    """Deterministic integer reserve for exported safetensors JSON headers and `manifest.json`."""
    nt = _req_nonneg_int(n_tensors, "n_tensors")
    return _HEADER_BYTES_PER_TENSOR * nt + _HEADER_BASE_BYTES


__all__ = [
    "DTYPE_ITEMSIZE",
    "TRELLIS_DIVISOR",
    "VALID_AFFINE_GROUP_SIZES",
    "VALID_PLE_BITS_PAYLOAD",
    "VALID_TRELLIS_RATES",
    "affine8_bytes",
    "dense_matrix_bytes",
    "expert_scale_bytes",
    "expert_unit_bytes",
    "experts_layer_bytes",
    "header_reserve_bytes",
    "mtp_experts_bytes",
    "ple_bytes",
    "raw_bytes",
    "trellis_bytes",
]
