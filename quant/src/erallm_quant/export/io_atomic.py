"""Verified native `erallm-checkpoint` v1 constants, atomic JSON/bytes/safetensors writers, and `ShardedSafetensorsWriter`."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from erallm_format import (
    CODEBOOK_DIGEST_PREFIX,
    CODEBOOK_DIGEST_U32,
    RATE_N_HI,
    RATE_N_LO,
    WINDOW_BITS,
    WINDOW_MASK,
    verify_builtin_trellis_w15,
)
from erallm_quant import capture, seq, trellis
from erallm_quant._io import atomic_write_text as _atomic_write_text
from erallm_quant._io import file_sha256 as file_sha256
from erallm_quant.capture.io import read_safetensors_header_with_metadata
from erallm_quant.config import check_not_tmp, check_read_path, check_write_path_strict

GB_1E9 = 1_000_000_000.0
GIB_1024 = float(1024**3)

TILE = trellis.TILE
TW = trellis.TW
CK_MOD = 65521

TRELLIS_W15_WINDOW = WINDOW_BITS
TRELLIS_W15_MASK = WINDOW_MASK
TRELLIS_W15_N_LO = RATE_N_LO
TRELLIS_W15_N_HI = RATE_N_HI
TRELLIS_W15_DIGEST = CODEBOOK_DIGEST_PREFIX
TRELLIS_W15_DIGEST_U32 = CODEBOOK_DIGEST_U32
STQ_SUPPORTED_RATES: tuple[int, ...] = (32, 42, 48, 52, 56, 64, 72, 80, 96)
NW_BY_K: dict[int, int] = dict(trellis.NW_BY_K)

PLE_ARM_META: dict[str, dict[str, Any]] = {
    "u_6p10_f6": {
        "canon": "ours_unif_6p10",
        "code_bits": 768,
        "code_bytes": 96,
        "row_bytes": 97,
        "uniform_f": 6,
    },
    "u_5p10_f5": {
        "canon": "ours_unif_5p10",
        "code_bits": 640,
        "code_bytes": 80,
        "row_bytes": 81,
        "uniform_f": 5,
    },
    "u_4p60_f45": {
        "canon": "ours_unif_4p60",
        "code_bits": 576,
        "code_bytes": 72,
        "row_bytes": 73,
        "uniform_f": None,
    },
    "u_4p10_f4": {
        "canon": "ours_unif_4p10",
        "code_bits": 512,
        "code_bytes": 64,
        "row_bytes": 65,
        "uniform_f": 4,
    },
    "u_3p10_f3": {
        "canon": "ours_unif_3p10",
        "code_bits": 384,
        "code_bytes": 48,
        "row_bytes": 49,
        "uniform_f": 3,
    },
    "u_2p10_f2": {
        "canon": "ours_unif_2p10",
        "code_bits": 256,
        "code_bytes": 32,
        "row_bytes": 33,
        "uniform_f": 2,
    },
}


# Exact 12 HF `1 + w` RMSNorm suffixes folded into `w_out = f32_to_bf16(w_hf + 1.0)`.
# Explicitly EXCLUDES `linear_attn.norm.weight` (`Qwen4MoeTextRMSNormGated`, direct `w`).
RMSNORM_PLUS_ONE_SUFFIXES: tuple[str, ...] = (
    ".hyper_connection_mixer.hc_norm.weight",
    ".attn_hyper_connection.hc_norm.weight",
    ".mlp_hyper_connection.hc_norm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".self_attn.indexer.q_layernorm.weight",
    ".self_attn.indexer.k_layernorm.weight",
    ".ple.norm_key.weight",
    ".ple.norm_query.weight",
    ".ple.norm_conv.weight",
    ".pre_fc_norm_embedding.weight",
    ".pre_fc_norm_hidden.weight",
)

Q4PLES1_MAGIC = seq.PLE_BIN_MAGIC
Q4PLES1_VERSION = seq.PLE_BIN_VERSION
Q4PLES1_HEADER_BYTES = seq.PLE_BIN_HEADER_BYTES
Q4PLES1_FLAG_MEAN_FP8 = 1
Q4PLES1_FLAG_VALIN_UNIT_NORM = 2
Q4PLES1_FLAG_UNIFORM_F = 4
Q4PLES1_SHARED_META_BYTES = seq.PLE_SHARED_META_BYTES
Q4PLES1_CODES_OFFSET = seq.PLE_CODES_BASE_OFFSET
PLE_EXPECTED_VOCAB_SIZES: tuple[int, ...] = seq.PLE_HEAD_VOCAB_SIZES
PLE_EXPECTED_OFFSETS: tuple[int, ...] = seq.PLE_HEAD_OFFSETS

QWEN4_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

CALIB_SELECTOR_VERSION = "v2_ml6_interleave"

_ST_DTYPES_EXACT: dict[str, tuple[np.dtype, int]] = {
    "BF16": (np.dtype("<u2"), 2),
    "F16": (np.dtype("<f2"), 2),
    "F32": (np.dtype("<f4"), 4),
    "U16": (np.dtype("<u2"), 2),
    "U32": (np.dtype("<u4"), 4),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "U8": (np.dtype("u1"), 1),
}


def assert_trellis_w15_digest() -> str:
    return verify_builtin_trellis_w15()[:8]


# =============================================================================
# 2. Strict JSON, Exclusive-Temp Atomic IO & Sharded Safetensors Writer
# =============================================================================
def _check_write_roots(
    path: Path,
    allowed_write_roots: Iterable[str | Path],
    *,
    forbidden_roots: Iterable[str | Path] = (),
) -> Path:
    return check_write_path_strict(
        path,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name="write target",
    )


def sanitize_json_strict(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float in JSON output: {obj!r}")
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"non-finite numpy float in JSON output: {v!r}")
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json_strict(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_strict(x) for x in obj]
    return obj


def atomic_write_json(
    path: str | Path,
    obj: Any,
    indent: int = 2,
    *,
    ensure_ascii: bool = True,
    trailing_newline: bool = False,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> None:
    p = _check_write_roots(Path(path), allowed_write_roots, forbidden_roots=forbidden_roots)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        sanitize_json_strict(obj), indent=indent, ensure_ascii=ensure_ascii, allow_nan=False
    )
    if trailing_newline:
        text += "\n"
    _atomic_write_text(p, text)


def atomic_copy_file(
    src: str | Path,
    dst: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> Path:
    """Copy a validated source file atomically into dst via exclusive temp + fsync + os.replace."""
    src_real = check_read_path(
        check_not_tmp(src), allowed_read_roots, f"copy_src({Path(src).name})"
    )
    if not src_real.is_file():
        raise FileNotFoundError(f"missing source file to copy: {src_real}")
    dst_p = _check_write_roots(Path(dst), allowed_write_roots, forbidden_roots=forbidden_roots)
    if dst_p.resolve(strict=False) == src_real:
        return dst_p
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_p.name}.", suffix=".part", dir=str(dst_p.parent))
    tmp = Path(tmp_name)
    try:
        with open(src_real, "rb") as rf, os.fdopen(fd, "wb") as wf:
            while True:
                blk = rf.read(1 << 22)
                if not blk:
                    break
                wf.write(blk)
            wf.flush()
            os.fsync(wf.fileno())
        os.replace(tmp, dst_p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return dst_p


def safetensors_large_file_digest(path: str | Path, *, block_size: int = 1 << 20) -> str:
    """SHA-256 digest of full safetensors JSON header plus 1 MiB blocks at head, middle, and tail."""
    h = hashlib.sha256()
    blk = int(block_size)
    with open(path, "rb") as fh:
        st_size = int(os.fstat(fh.fileno()).st_size)
        h.update(f"size={st_size}|".encode("ascii"))
        hlen_raw = fh.read(8)
        data_start = 0
        if len(hlen_raw) == 8:
            hlen = int(struct.unpack("<Q", hlen_raw)[0])
            if 0 < hlen <= st_size - 8 and hlen <= 256 * 1024 * 1024:
                hdr_bytes = fh.read(hlen)
                h.update(b"hdr:")
                h.update(hlen_raw)
                h.update(hdr_bytes)
                data_start = 8 + hlen
            else:
                h.update(b"raw:")
                h.update(hlen_raw)
        else:
            h.update(b"short:")
            h.update(hlen_raw)
        mid_off = max(0, (st_size - blk) // 2)
        tail_off = max(0, st_size - blk)
        for tag, off in ((b"head", data_start), (b"mid", mid_off), (b"tail", tail_off)):
            fh.seek(off)
            chunk = fh.read(blk)
            h.update(b"|")
            h.update(tag)
            h.update(f"@{off}:{len(chunk)}:".encode("ascii"))
            h.update(chunk)
    return h.hexdigest()


def compute_bf16_resume_sig(
    model_dir: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> str:
    """Content/shard fingerprint for a BF16 source dir (<=64 MiB full SHA-256; >64 MiB size+mtime+header+head/mid/tail)."""
    md = check_read_path(check_not_tmp(model_dir), allowed_read_roots, "model_dir")
    roots = tuple(allowed_read_roots) or (md,)
    parts: list[str] = []
    cfg_p = md / "config.json"
    if cfg_p.is_file():
        cfg_r = check_read_path(cfg_p, roots, "model_dir/config.json")
        parts.append(f"cfg={file_sha256(cfg_r)[:16]}")
    idx_p = md / "model.safetensors.index.json"
    seen_shards: set[str] = set()
    if idx_p.is_file():
        idx_r = check_read_path(idx_p, roots, "model_dir/model.safetensors.index.json")
        parts.append(f"idx={file_sha256(idx_r)[:16]}")
        wm = json.loads(idx_r.read_text(encoding="utf-8")).get("weight_map") or {}
        for sf_name in sorted(set(str(v) for v in wm.values())):
            seen_shards.add(sf_name)
    for sp in sorted(md.glob("*.safetensors")):
        seen_shards.add(sp.name)
    for sf_name in sorted(seen_shards):
        sf = md / sf_name
        if sf.is_file():
            sf_r = check_read_path(sf, roots, f"model_dir/{sf_name}")
            st = sf_r.stat()
            if st.st_size <= 64 * 1024 * 1024:
                parts.append(f"st={sf_name}:{file_sha256(sf_r)[:16]}")
            else:
                sample_sha = safetensors_large_file_digest(sf_r)[:20]
                parts.append(f"st={sf_name}:{st.st_size}:{st.st_mtime_ns}:{sample_sha}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def dual_units(nbytes: int) -> dict[str, Any]:
    nb = int(nbytes)
    return {
        "bytes": nb,
        "gb_1e9": round(nb / GB_1E9, 4),
        "gib_1024": round(nb / GIB_1024, 4),
    }


def tensor_entry(arr: np.ndarray, st_dtype: str) -> tuple[str, list[int], bytes]:
    """Validate array dtype, little-endian byte order, and finiteness against `st_dtype`, returning raw entry."""
    if st_dtype not in _ST_DTYPES_EXACT:
        raise ValueError(f"unsupported safetensors dtype {st_dtype!r}")
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"tensor_entry expects numpy.ndarray, got {type(arr).__name__}")
    exp_dtype, exp_itemsize = _ST_DTYPES_EXACT[st_dtype]
    bo = arr.dtype.byteorder
    is_le = bo == "|" or bo == "<" or (bo == "=" and sys.byteorder == "little")
    if not is_le:
        raise ValueError(
            f"tensor_entry({st_dtype}): non-little-endian byte order {arr.dtype.str!r}"
        )
    if arr.dtype.newbyteorder("<") != exp_dtype:
        raise ValueError(
            f"tensor_entry({st_dtype}): array dtype {arr.dtype.str!r} does not match declared {exp_dtype.str!r}"
        )
    a = np.ascontiguousarray(arr)
    if st_dtype in ("F16", "F32") and not np.isfinite(a.astype(np.float32)).all():
        raise FloatingPointError(f"tensor_entry({st_dtype}): non-finite values in tensor")
    if st_dtype == "BF16" and not capture.bf16_u16_all_finite(a):
        raise FloatingPointError("tensor_entry(BF16): non-finite values in BF16 tensor")
    raw = a.tobytes()
    if len(raw) != int(a.size) * exp_itemsize:
        raise ValueError(
            f"tensor_entry({st_dtype}): byte length {len(raw)} != {int(a.size) * exp_itemsize}"
        )
    return (st_dtype, [int(x) for x in a.shape], raw)


@dataclass(frozen=True)
class _FileSlice:
    source: BufferedReader
    offset: int
    size: int

    def __len__(self) -> int:
        return self.size

    def copy_to(self, dest: BinaryIO, scratch: memoryview) -> None:
        self.source.seek(self.offset)
        remaining = self.size
        while remaining:
            chunk = scratch[:remaining]
            if self.source.readinto(chunk) != len(chunk):
                raise EOFError(f"Short safetensors payload read in {self.source.name}")
            dest.write(chunk)
            remaining -= len(chunk)


_TensorEntry = tuple[str, list[int], bytes | _FileSlice]


def write_safetensors_atomic(
    path: str | Path,
    tensors: Mapping[str, _TensorEntry],
    metadata: dict[str, str] | None = None,
    *,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> int:
    """Atomically write an 8-byte space-padded safetensors file via exclusive temp + fsync + replace."""
    p = _check_write_roots(Path(path), allowed_write_roots, forbidden_roots=forbidden_roots)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    chunks: list[bytes | _FileSlice] = []
    scratch_size = 0
    for k in sorted(tensors.keys()):
        dt, shape, raw = tensors[k]
        if dt not in _ST_DTYPES_EXACT:
            raise ValueError(f"{k}: unsupported safetensors dtype {dt!r}")
        _, itemsize = _ST_DTYPES_EXACT[dt]
        shape_list = [int(x) for x in shape]
        nbytes = len(raw)
        if nbytes != math.prod(shape_list) * itemsize:
            raise ValueError(
                f"{k}: raw byte length {nbytes} != {math.prod(shape_list) * itemsize} for {dt} {shape_list}"
            )
        header[k] = {"dtype": dt, "shape": shape_list, "data_offsets": [offset, offset + nbytes]}
        chunks.append(raw)
        if isinstance(raw, _FileSlice):
            scratch_size = max(scratch_size, min(nbytes, 8 << 20))
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".part", dir=str(p.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            scratch = memoryview(bytearray(scratch_size))
            for ch in chunks:
                if isinstance(ch, _FileSlice):
                    ch.copy_to(fh, scratch)
                else:
                    fh.write(ch)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return int(p.stat().st_size)


def read_all_tensors_raw(
    st_path: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, tuple[str, list[int], bytes]]:
    rp = check_read_path(
        check_not_tmp(st_path), allowed_read_roots, f"safetensors({Path(st_path).name})"
    )
    hdr, base = capture.read_safetensors_header(rp)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    with open(rp, "rb") as fh:
        flen = os.fstat(fh.fileno()).st_size
        for k, meta in hdr.items():
            o0, o1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if o0 < 0 or o1 < o0 or base + o1 > flen:
                raise ValueError(
                    f"{k} in {rp}: invalid data_offsets [{o0}, {o1}] for file_len {flen}"
                )
            fh.seek(base + o0)
            out[k] = (str(meta["dtype"]), [int(x) for x in meta["shape"]], fh.read(o1 - o0))
    return out


def _source_stamp(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class ShardedSafetensorsWriter:
    """Streaming safetensors shard packer (`~max_shard_gb` GB per shard) with exclusive-temp atomic finalize."""

    def __init__(
        self,
        out_dir: str | Path,
        max_shard_gb: float = 4.5,
        metadata: dict[str, str] | None = None,
        *,
        allowed_write_roots: Iterable[str | Path] = (),
    ) -> None:
        self._allowed_write_roots = tuple(allowed_write_roots)
        self.out_dir = _check_write_roots(Path(out_dir), self._allowed_write_roots)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max(int(float(max_shard_gb) * GB_1E9), 1 << 20)
        self.metadata = dict(metadata or {"format": "pt"})
        self._buf: dict[str, _TensorEntry] = {}
        self._sources = contextlib.ExitStack()
        self._stamps: list[tuple[Path, tuple[int, ...]]] = []
        self._buf_bytes = 0
        self._staged_shards: list[tuple[Path, list[str], int]] = []
        self._seen_keys: set[str] = set()
        self.total_tensor_bytes = 0

    def cleanup(self) -> None:
        """Remove any unfinalized `.staged_shard_*.safetensors` files without touching finalized shards."""
        self._sources.close()
        self._stamps.clear()
        for staged, _, _ in self._staged_shards:
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)
        self._staged_shards.clear()
        self._buf.clear()
        self._buf_bytes = 0

    def __enter__(self) -> ShardedSafetensorsWriter:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.cleanup()

    def add_file_group(
        self, st_path: str | Path, *, allowed_read_roots: Iterable[str | Path] = ()
    ) -> None:
        """Pin the same input for header parsing and copying until its shard is staged."""
        rp = check_read_path(
            check_not_tmp(st_path), allowed_read_roots, f"safetensors({Path(st_path).name})"
        )
        with contextlib.ExitStack() as group:
            source = group.enter_context(open(rp, "rb"))
            st = os.fstat(source.fileno())
            hdr, _, base = read_safetensors_header_with_metadata(rp, source=source)
            tensors: dict[str, _TensorEntry] = {}
            for key, meta in hdr.items():
                _, _, shape, start, end = capture.ShardedSafetensorsReader._validate_tensor_meta(
                    key, meta, base, st.st_size
                )
                payload = _FileSlice(source, base + start, end - start)
                tensors[key] = (meta["dtype"], list(shape), payload)
            # add_group may first flush the preceding shard and close its sources.
            self.add_group(tensors)
            if tensors:
                self._sources.enter_context(group.pop_all())
                self._stamps.append((rp, _source_stamp(st)))

    def add_group(self, tensors: Mapping[str, _TensorEntry]) -> None:
        grp_bytes = sum(len(v[2]) for v in tensors.values())
        if self._buf and (self._buf_bytes + grp_bytes > self.max_shard_bytes):
            self._flush_shard()
        for k, v in tensors.items():
            if k in self._seen_keys:
                raise ValueError(f"duplicate tensor key across shards: {k}")
            self._seen_keys.add(k)
            self._buf[k] = v
            self._buf_bytes += len(v[2])
            self.total_tensor_bytes += len(v[2])

    def _flush_shard(self) -> None:
        if not self._buf:
            return
        with self._sources:
            self._stage_shard()

    def _stage_shard(self) -> None:
        idx = len(self._staged_shards) + 1
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".staged_shard_{idx:05d}_", suffix=".safetensors", dir=str(self.out_dir)
        )
        os.close(fd)
        staged = Path(tmp_name)
        keys = sorted(self._buf.keys())
        try:
            sz = write_safetensors_atomic(
                staged,
                self._buf,
                metadata=self.metadata,
                allowed_write_roots=self._allowed_write_roots,
            )
        except BaseException:
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)
            raise
        self._staged_shards.append((staged, keys, sz))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> dict[str, Any]:
        try:
            self._flush_shard()
            # Check identity as well as size and timestamps before publishing any shard.
            for path, stamp in self._stamps:
                if _source_stamp(path.stat()) != stamp:
                    raise ValueError(f"Safetensors input changed during assembly: {path}")
        except BaseException:
            self.cleanup()
            raise
        self._stamps.clear()
        n_shards = len(self._staged_shards)
        if n_shards == 0:
            raise RuntimeError("ShardedSafetensorsWriter finalized with 0 tensors")

        weight_map: dict[str, str] = {}
        shard_sizes: dict[str, int] = {}
        planned: list[tuple[Path, Path, str, int]] = []
        for idx, (staged, keys, sz) in enumerate(self._staged_shards, start=1):
            final_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            final_path = _check_write_roots(self.out_dir / final_name, self._allowed_write_roots)
            planned.append((staged, final_path, final_name, int(sz)))
            shard_sizes[final_name] = int(sz)
            for k in keys:
                weight_map[k] = final_name

        new_names = {final_name for _, _, final_name, _ in planned}
        existing_shards = sorted(self.out_dir.glob("model-*-of-*.safetensors"))
        backup_dir: Path | None = None
        backed_up: list[tuple[Path, Path]] = []
        placed_new: list[Path] = []
        try:
            if existing_shards:
                backup_dir = Path(
                    tempfile.mkdtemp(prefix=".finalize_backup_", dir=str(self.out_dir))
                )
            for staged, final_path, _, _ in planned:
                if final_path.exists() and backup_dir is not None:
                    bkp = backup_dir / final_path.name
                    try:
                        os.link(final_path, bkp)
                    except OSError:
                        shutil.copy2(final_path, bkp)
                    backed_up.append((final_path, bkp))
                os.replace(staged, final_path)
                placed_new.append(final_path)
        except BaseException:
            # Roll back any replaced shards and delete newly added shards so the previous checkpoint stays intact.
            restored_set = {orig for orig, _ in backed_up}
            for placed in reversed(placed_new):
                if placed not in restored_set:
                    with contextlib.suppress(OSError):
                        placed.unlink(missing_ok=True)
            for orig, bkp in reversed(backed_up):
                if bkp.exists():
                    with contextlib.suppress(OSError):
                        os.replace(bkp, orig)
            for staged, _, _, _ in planned:
                with contextlib.suppress(OSError):
                    staged.unlink(missing_ok=True)
            self._staged_shards.clear()
            if backup_dir is not None:
                shutil.rmtree(backup_dir, ignore_errors=True)
            raise

        # Only AFTER all new shards are published, remove obsolete old shards.
        for old in existing_shards:
            if old.name not in new_names:
                with contextlib.suppress(OSError):
                    old.unlink(missing_ok=True)
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)
        self._staged_shards.clear()

        return {
            "n_shards": n_shards,
            "n_tensors": len(weight_map),
            "total_tensor_bytes": int(self.total_tensor_bytes),
            "total_file_bytes": int(sum(shard_sizes.values())),
            "shard_sizes": shard_sizes,
            "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
        }
