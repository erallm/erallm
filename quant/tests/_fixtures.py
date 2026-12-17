"""Shared CPU-only test fixture builders for `erallm-quant` tests (no torch required)."""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_format import (
    CODEBOOK_DIGEST_U32,
    Q4PLES1_HEADER_FMT,
    Q4PLES1_MAGIC,
    Q4PLES1_VERSION,
    trellis_w15_pair,
)
from erallm_quant import export
from erallm_quant.config import SiteProfile


def make_site_profile(
    scratch: Path,
    *,
    name: str,
    extra_read_roots: Sequence[str | Path] = (),
    candidate_readable: bool = False,
) -> tuple[SiteProfile, Path]:
    """Create a restricted local `SiteProfile` rooted at `scratch` and write `scratch/site.json`."""
    cand = scratch / "cand_root"
    cache = scratch / "cache_root"
    research = scratch / "research"
    calib_dir = scratch / "calib"
    lock_p = scratch / "locks" / "gpu.lock"
    for d in (cand, cache, research, calib_dir, lock_p.parent):
        d.mkdir(parents=True, exist_ok=True)
    read_roots = [str(research), str(calib_dir)]
    if candidate_readable:
        read_roots.append(str(cand))
    read_roots.extend(str(r) for r in extra_read_roots)
    site_obj: dict[str, Any] = {
        "schema_version": 1,
        "name": name,
        "vars": {
            "research_root": str(research),
            "calib_root": str(calib_dir),
            "cache_root": str(cache),
            "candidate_root": str(cand),
            "lock_path": str(lock_p),
        },
        "allowed_read_roots": read_roots,
        "allowed_write_roots": [str(cand)],
        "allowed_cache_roots": [str(cache)],
        "allowed_lock_paths": [str(lock_p)],
        "forbidden_write_roots": [str(research), str(calib_dir)],
    }
    site_p = scratch / "site.json"
    site_p.write_text(json.dumps(site_obj, indent=2), encoding="utf-8")
    prof = SiteProfile(
        name=site_obj["name"],
        vars=tuple(sorted(site_obj["vars"].items())),
        allowed_read_roots=tuple(site_obj["allowed_read_roots"]),
        allowed_write_roots=tuple(site_obj["allowed_write_roots"]),
        allowed_cache_roots=tuple(site_obj["allowed_cache_roots"]),
        allowed_lock_paths=tuple(site_obj["allowed_lock_paths"]),
        forbidden_write_roots=tuple(site_obj["forbidden_write_roots"]),
    )
    return prof, site_p


def write_minimal_q4ples1(path: Path, *, code_bits: int, total_rows: int = 16) -> None:
    """Write a hand-packed, structurally valid `Q4PLES1` file independent of production packing."""
    n_heads, head_dim = 16, 128
    code_bytes = code_bits // 8
    pair = trellis_w15_pair(96)
    assert pair is not None
    pairs = np.tile(np.array([[pair[0], pair[1]]], dtype="<u4"), (n_heads, 1))
    shared_meta = (
        pairs.tobytes()
        + np.zeros((n_heads, head_dim), dtype=np.uint8).tobytes()
        + np.ones((n_heads,), dtype="<f4").tobytes()
        + np.tile(np.array([[0.0, 0.01]], dtype="<f4"), (n_heads, 1)).tobytes()
    )
    meta_crc = zlib.crc32(shared_meta) & 0xFFFFFFFF
    codes_off = 64 + len(shared_meta)
    scales_off = codes_off + total_rows * code_bytes
    hdr = struct.pack(
        Q4PLES1_HEADER_FMT,
        Q4PLES1_MAGIC,
        Q4PLES1_VERSION,
        n_heads,
        head_dim,
        15,
        code_bits,
        code_bytes,
        8,
        7,
        total_rows,
        codes_off,
        scales_off,
        CODEBOOK_DIGEST_U32,
        0,
        meta_crc,
        0,
    )
    path.write_bytes(hdr + shared_meta + bytes(total_rows * code_bytes) + bytes(total_rows))


def add_affine_entries(
    dst: dict[str, tuple[str, list[int], bytes]],
    base: str,
    n_rows: int,
    k_cols: int,
    *,
    bits: int = 8,
    group_size: int = 64,
) -> None:
    """Populate zero-weight affine-quantized safetensors entries in `dst`."""
    ng = k_cols // group_size
    wc = (ng * group_size * bits) // 32
    dst[f"{base}.weight"] = export.tensor_entry(np.zeros((n_rows, wc), dtype=np.uint32), "U32")
    dst[f"{base}.scales"] = export.tensor_entry(
        np.full((n_rows, ng), 0x3C00, dtype=np.uint16), "BF16"
    )
    dst[f"{base}.biases"] = export.tensor_entry(np.zeros((n_rows, ng), dtype=np.uint16), "BF16")
