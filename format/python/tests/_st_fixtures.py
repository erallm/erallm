"""Shared Safetensors fixture builders for `format/python/tests`."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from erallm_format import CODEC_AFFINE, CODEC_ID, CODEC_RAW, Manifest

_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


def write_raw_st(path: Path, hdr_json: str, data_len: int) -> None:
    """Write a Safetensors file from a raw header JSON string and zero-filled payload."""
    hb = hdr_json.encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(data_len))


def write_manifest_safetensors_shards(manifest: Manifest, directory: Path) -> None:
    """Write valid zero-filled Safetensors shards matching every tensor in `manifest`."""
    per_shard: dict[str, list[tuple[str, str, list[int]]]] = {}
    for name, t in manifest.tensors.items():
        if t.codec == CODEC_RAW:
            assert t.shard is not None and t.dtype is not None
            per_shard.setdefault(t.shard, []).append((name, t.dtype, list(t.shape)))
        elif t.codec == CODEC_AFFINE:
            assert t.shard is not None and t.bits is not None and t.group_size is not None
            lead = list(t.shape[:-1])
            in_d = t.shape[-1]
            entries = per_shard.setdefault(t.shard, [])
            entries.append((f"{name}.weight", "U32", [*lead, (in_d * t.bits) // 32]))
            entries.append((f"{name}.scales", "BF16", [*lead, in_d // t.group_size]))
            entries.append((f"{name}.biases", "BF16", [*lead, in_d // t.group_size]))
        elif t.codec == CODEC_ID:
            if t.groups is not None:
                _, out_d, in_d = t.shape
                in_t, out_t = in_d // 16, out_d // 16
                for g in t.groups:
                    stem = f"{name}.g{g.group_id}"
                    entries = per_shard.setdefault(g.shard, [])
                    entries.append((f"{stem}.trellis", "U16", [g.count, in_t, out_t, g.rate_n]))
                    entries.append((f"{stem}.suh", "F16", [g.count, in_d]))
                    entries.append((f"{stem}.svh", "F16", [g.count, out_d]))
            else:
                assert t.shard is not None and t.rate_n is not None
                out_d, in_d = t.shape
                entries = per_shard.setdefault(t.shard, [])
                entries.append((f"{name}.trellis", "U16", [in_d // 16, out_d // 16, t.rate_n]))
                entries.append((f"{name}.suh", "F16", [in_d]))
                entries.append((f"{name}.svh", "F16", [out_d]))
        else:
            raise ValueError(f"unsupported codec in test fixture: {t.codec!r}")

    for shard_rel, entries in per_shard.items():
        hdr: dict[str, Any] = {}
        off = 0
        for key, dtype, shape in entries:
            nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
            hdr[key] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
            off += nbytes
        write_raw_st(
            directory / shard_rel, json.dumps(hdr, sort_keys=True, separators=(",", ":")), off
        )
