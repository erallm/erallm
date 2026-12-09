"""Bit-packing (`pack_words`, `pack_words_gpu`) and state/tile decoding (`decode_words`, `codes_to_weights`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from erallm_quant._deps import require_torch

from .codec import (
    PERM_I,
    TILE,
    TRELLIS_W15_N_HI,
    TRELLIS_W15_WINDOW,
    TW,
    _require_positive_int,
    trellis_w15_lut_raw,
)
from .regularize import reconstruct


def _check_pack_nw(nw: int) -> tuple[int, int]:
    n_i = int(nw)
    if n_i <= 0 or n_i > TRELLIS_W15_N_HI or n_i % 16 != 0:
        raise ValueError(
            f"pack/unpack nw must be a multiple of 16 in [16, {TRELLIS_W15_N_HI}], got {nw}"
        )
    return n_i // 16, n_i // 2


def pack_words(states: Any, nw: int) -> np.ndarray:
    """Bit-exact NumPy packer (`states [..., 256]` -> `uint32 [..., nw // 2]`, MSB-first circular stream)."""
    f, W = _check_pack_nw(nw)
    arr = states.detach().cpu().numpy() if hasattr(states, "detach") else np.asarray(states)
    if arr.ndim < 1 or int(arr.shape[-1]) != TW:
        raise ValueError(f"states must end with dim {TW}, got shape {arr.shape}")
    lead = arr.shape[:-1]
    s = np.ascontiguousarray(arr.reshape(-1, TW), dtype=np.uint32)
    bits = (
        ((s[:, :, None] >> np.arange(f - 1, -1, -1, dtype=np.uint32)) & 1)
        .reshape(s.shape[0], 16 * int(nw))
        .astype(np.uint8)
    )
    packed = np.packbits(bits, axis=1).view(">u4").astype(np.uint32)
    return packed.reshape(*lead, W)


def pack_words_gpu(states: Any, nw: int, sub_tiles: int = 32768) -> np.ndarray:
    """Torch bit-exact equivalent of `pack_words` (`states [..., 256]` -> `np.ndarray uint32 [..., nw // 2]`)."""
    torch = require_torch()

    f, W = _check_pack_nw(nw)
    sub_i = _require_positive_int(sub_tiles, "sub_tiles")
    if not torch.is_tensor(states):
        states = torch.as_tensor(states)
    if states.ndim < 1 or int(states.shape[-1]) != TW:
        raise ValueError(f"states must end with dim {TW}, got shape {tuple(states.shape)}")
    lead = tuple(states.shape[:-1])
    flat = states.reshape(-1, TW)
    N = int(flat.shape[0])
    dev = flat.device
    shifts_f = torch.arange(f - 1, -1, -1, device=dev, dtype=torch.int32)
    w8 = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.int32)
    out = np.empty((N, W), dtype=np.uint32)
    for i0 in range(0, N, sub_i):
        i1 = min(i0 + sub_i, N)
        st = flat[i0:i1].to(torch.int32)
        bits = ((st.unsqueeze(-1) >> shifts_f) & 1).reshape(i1 - i0, W, 4, 8)
        b4 = (bits * w8).sum(-1).to(torch.uint8)
        out[i0:i1] = (
            np.ascontiguousarray(b4.cpu().numpy()).view(">u4").reshape(i1 - i0, W).astype(np.uint32)
        )
    return out.reshape(*lead, W)


def window_tables(nw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Circular 16-bit window offsets `(wi, wj, shift)` for `decode_states_*`."""
    _f, W = _check_pack_nw(nw)
    n_i = int(nw)
    ends = ((np.arange(TW) + 1) * n_i) >> 4
    s = (ends - 16) % (16 * n_i)
    wi = s // 32
    return wi.astype(np.int64), ((wi + 1) % W).astype(np.int64), (48 - s % 32).astype(np.int64)


def decode_states_np(words: np.ndarray, nw: int, L: int = TRELLIS_W15_WINDOW) -> np.ndarray:
    """Decode packed MSB-first circular `uint32 [..., nw // 2]` words -> `int64 [..., 256]` L-bit states."""
    _f, W = _check_pack_nw(nw)
    arr = np.asarray(words)
    if arr.ndim < 1 or int(arr.shape[-1]) != W:
        raise ValueError(f"words must end with dim {W}, got shape {arr.shape}")
    lead = arr.shape[:-1]
    wi, wj, sh = window_tables(nw)
    w = arr.reshape(-1, W).astype(np.uint64) & np.uint64(0xFFFFFFFF)
    x = (w[:, wi] << np.uint64(32)) | w[:, wj]
    st = ((x >> sh.astype(np.uint64)) & np.uint64((1 << int(L)) - 1)).astype(np.int64)
    return st.reshape(*lead, TW)


def decode_states_torch(words: Any, nw: int, L: int = TRELLIS_W15_WINDOW) -> Any:
    """Torch twin of `decode_states_np` (`words [..., nw // 2]` -> `int64 [..., 256]`)."""
    torch = require_torch()

    _f, W = _check_pack_nw(nw)
    if words.ndim < 1 or int(words.shape[-1]) != W:
        raise ValueError(f"words must end with dim {W}, got shape {tuple(words.shape)}")
    lead = tuple(words.shape[:-1])
    dev = words.device
    wi, wj, sh = (torch.from_numpy(a).to(dev) for a in window_tables(nw))
    w = words.reshape(-1, W).to(torch.int64) & 0xFFFFFFFF
    x = (w[:, wi] << 32) | w[:, wj]
    return ((x >> sh) & ((1 << int(L)) - 1)).reshape(*lead, TW)


def decode_words(
    words: np.ndarray,
    nw: int,
    lut_raw: np.ndarray | None = None,
    L: int = TRELLIS_W15_WINDOW,
) -> np.ndarray:
    """Independent bit-expansion `trellis-w15` decoder (`words [..., nw // 2]` -> float64 `[..., 256]`)."""
    _f, W = _check_pack_nw(nw)
    arr = np.asarray(words)
    if arr.ndim < 1 or int(arr.shape[-1]) != W:
        raise ValueError(f"words must end with dim {W}, got shape {arr.shape}")
    lead = arr.shape[:-1]
    lut = trellis_w15_lut_raw(nw) if lut_raw is None else np.asarray(lut_raw, np.float64)
    flat = np.ascontiguousarray(arr.reshape(-1, W).astype(">u4"))
    bits = np.unpackbits(flat.view(np.uint8), axis=1)
    tot = 16 * int(nw)
    ends = ((np.arange(TW) + 1) * int(nw)) >> 4
    idx = (ends[:, None] - 16 + np.arange(16)[None, :]) % tot
    cw = (
        (bits[:, idx].astype(np.uint32) << np.arange(15, -1, -1, dtype=np.uint32))
        .sum(axis=2)
        .astype(np.uint32)
    )
    return lut[cw & np.uint32((1 << int(L)) - 1)].reshape(*lead, TW)


def decode_tiles_torch(
    words: Any,
    nw: int,
    lut_raw: Any | None = None,
    L: int = TRELLIS_W15_WINDOW,
) -> Any:
    """Torch bit-expansion `trellis-w15` decoder (`words [N, nw // 2]` -> float64 `[N, 256]`)."""
    torch = require_torch()

    with torch.no_grad():
        dev = words.device
        lut = (
            torch.from_numpy(trellis_w15_lut_raw(nw)).to(dev, torch.float64)
            if lut_raw is None
            else lut_raw.to(dev, torch.float64)
        )
        st = decode_states_torch(words, nw, L)
        return lut[st]


def codes_to_weights(
    words: Any,
    suh: Any,
    svh: Any,
    k: int,
    n: int,
    n_words: int,
    lut_raw: Any | None = None,
    L: int = TRELLIS_W15_WINDOW,
    *,
    use_exact_fwht: bool = True,
) -> Any:
    """Decode packed M4 words `[E, (k*n/256), n_words/2]` + FP16 `suh`/`svh` -> `[E, n, k]` FP64 weights."""
    torch = require_torch()

    with torch.no_grad():
        E = int(words.shape[0])
        tk, tn = int(k) // TILE, int(n) // TILE
        v = decode_tiles_torch(
            words.reshape(E * tk * tn, int(n_words) // 2), int(n_words), lut_raw, L
        )
        v = (
            v[:, torch.from_numpy(PERM_I).to(v.device)]
            .reshape(E, tk, tn, TILE, TILE)
            .permute(0, 1, 3, 2, 4)
            .reshape(E, int(k), int(n))
        )
        return reconstruct(v, suh.double(), svh.double(), use_exact_fwht=use_exact_fwht).transpose(
            1, 2
        )


def reconstruct_and_pack(
    q_raw: Any,
    states: Any,
    suh: Any,
    svh: Any,
    nw: int,
    *,
    use_exact_fwht: bool = True,
) -> tuple[Any, np.ndarray]:
    return (
        reconstruct(q_raw, suh, svh, use_exact_fwht=use_exact_fwht),
        pack_words_gpu(states, int(nw)),
    )
