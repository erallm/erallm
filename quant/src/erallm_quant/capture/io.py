"""Sharded safetensors reader, streaming PLE extractor, compact PLE cache, and host layer reads."""

from __future__ import annotations

import contextlib
import json
import math
import os
import struct
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant.config import check_read_path

from .geometry import (
    HC,
    PLE_SEED,
    bf16_u16_all_finite,
    compute_ple_row_indices,
    derive_ple_constants,
    resolve_ple_eos_token_id,
    row_to_shard_and_local,
)

_ST_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "BF16": (np.dtype(np.uint16), 2),
    "F16": (np.dtype(np.float16), 2),
    "F32": (np.dtype(np.float32), 4),
    "I64": (np.dtype(np.int64), 8),
    "I32": (np.dtype(np.int32), 4),
    "U16": (np.dtype(np.uint16), 2),
    "U32": (np.dtype(np.uint32), 4),
    "U8": (np.dtype(np.uint8), 1),
}


def read_safetensors_header_with_metadata(
    path: Path,
) -> tuple[dict[str, Any], Any, int]:
    with open(path, "rb") as fh:
        file_len = os.fstat(fh.fileno()).st_size
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(
                f"Truncated safetensors header length in {path}: got {len(raw_len)} bytes"
            )
        n_bytes = struct.unpack("<Q", raw_len)[0]
        if file_len < 8 or n_bytes > file_len - 8:
            raise ValueError(
                f"Safetensors header length {n_bytes} exceeds file size {file_len} in {path}"
            )
        raw_hdr = fh.read(n_bytes)
        if len(raw_hdr) != n_bytes:
            raise EOFError(
                f"Short safetensors header read in {path}: got {len(raw_hdr)} != {n_bytes}"
            )
        hdr = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header object in {path}: expected dict")
    metadata = hdr.pop("__metadata__", None)
    return hdr, metadata, 8 + n_bytes


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    hdr, _meta, base = read_safetensors_header_with_metadata(path)
    return hdr, base


def write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    *,
    allowed_write_roots: Iterable[str | Path] = (),
) -> None:
    """Atomically write a valid safetensors file by delegating to `export.io_atomic.write_safetensors_atomic`."""
    from erallm_quant.export.io_atomic import write_safetensors_atomic

    packed: dict[str, tuple[str, list[int], bytes]] = {}
    for name in sorted(tensors):
        arr, st_dtype = tensors[name]
        if st_dtype not in _ST_DTYPES:
            raise ValueError(f"unsupported safetensors dtype {st_dtype!r} for {name}")
        if not isinstance(arr, np.ndarray):
            raise ValueError(
                f"safetensors tensor {name!r} must be a numpy.ndarray, got {type(arr).__name__}"
            )
        exp_dtype, exp_itemsize = _ST_DTYPES[st_dtype]
        bo = arr.dtype.byteorder
        is_le = bo == "|" or bo == "<" or (bo == "=" and sys.byteorder == "little")
        if not is_le:
            raise ValueError(
                f"safetensors tensor {name!r} for {st_dtype} has non-little-endian byte order {arr.dtype.str!r}"
            )
        expected_le = exp_dtype.newbyteorder("<")
        if arr.dtype != expected_le:
            raise ValueError(
                f"safetensors tensor {name!r} dtype {arr.dtype.str!r} does not match declared {st_dtype} ({expected_le.str!r})"
            )
        raw = np.ascontiguousarray(arr).tobytes()
        expected_bytes = int(arr.size) * exp_itemsize
        if len(raw) != expected_bytes:
            raise ValueError(
                f"safetensors tensor {name!r} byte length {len(raw)} != expected {expected_bytes} for {st_dtype}"
            )
        packed[name] = (st_dtype, list(arr.shape), raw)
    write_safetensors_atomic(path, packed, allowed_write_roots=allowed_write_roots)


class ShardedSafetensorsReader:
    """Zero-dependency sharded safetensors reader with lazy header caching, `os.pread`, and read-root guards."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        allowed_read_roots: Iterable[str | Path] = (),
    ) -> None:
        raw_dir = Path(model_dir).expanduser()
        self._allowed_read_roots = tuple(allowed_read_roots)
        self._resolved_model_dir = check_read_path(raw_dir, self._allowed_read_roots, "model_dir")
        self.model_dir = raw_dir
        effective_roots = self._allowed_read_roots or (self._resolved_model_dir,)

        self.index_path = self.model_dir / "model.safetensors.index.json"
        if self.index_path.is_file():
            idx_real = check_read_path(
                self.index_path, effective_roots, "model.safetensors.index.json"
            )
            idx = json.loads(idx_real.read_text(encoding="utf-8"))
            if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
                raise ValueError(f"Invalid weight_map in {idx_real}")
            self.weight_map: dict[str, str] = {str(k): str(v) for k, v in idx["weight_map"].items()}
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"Neither {self.index_path} nor {single} found")
            single_real = check_read_path(single, effective_roots, "model.safetensors")
            hdr, _ = read_safetensors_header(single_real)
            self.weight_map = {k: single.name for k in hdr}
        self._headers: dict[str, tuple[dict[str, Any], int]] = {}
        self._fds: dict[str, int] = {}
        self._file_lens: dict[str, int] = {}
        self._explicit_shards: dict[str, Path] | None = None

    @classmethod
    def from_single_file(
        cls,
        file_path: str | Path,
        *,
        allowed_read_roots: Iterable[str | Path] = (),
    ) -> ShardedSafetensorsReader:
        """Open a single `.safetensors` file (e.g. `root.safetensors` or `dense_L*.safetensors`) with read-root guards."""
        raw_p = Path(file_path).expanduser()
        roots = tuple(allowed_read_roots)
        resolved_file = check_read_path(raw_p, roots, f"safetensors file {raw_p.name!r}")
        if not resolved_file.is_file():
            raise FileNotFoundError(f"Missing safetensors file: {resolved_file}")
        hdr, _ = read_safetensors_header(resolved_file)
        inst = object.__new__(cls)
        inst._allowed_read_roots = roots
        inst._resolved_model_dir = resolved_file.parent
        inst.model_dir = resolved_file.parent
        inst.index_path = resolved_file
        inst.weight_map = {str(k): resolved_file.name for k in hdr}
        inst._headers = {}
        inst._fds = {}
        inst._file_lens = {}
        inst._explicit_shards = None
        return inst

    @classmethod
    def from_files(
        cls,
        file_paths: Iterable[str | Path],
        *,
        allowed_read_roots: Iterable[str | Path] = (),
    ) -> ShardedSafetensorsReader:
        """Open a validated list of explicit `.safetensors` files across directories with read-root guards."""
        roots = tuple(allowed_read_roots)
        resolved_files: list[Path] = []
        for idx, raw in enumerate(file_paths):
            raw_p = Path(raw).expanduser()
            rf = check_read_path(raw_p, roots, f"safetensors file[{idx}] {raw_p.name!r}")
            if not rf.is_file():
                raise FileNotFoundError(f"Missing safetensors file: {rf}")
            resolved_files.append(rf)
        if not resolved_files:
            raise ValueError("ShardedSafetensorsReader.from_files requires at least one file")
        inst = object.__new__(cls)
        inst._allowed_read_roots = roots
        inst._resolved_model_dir = resolved_files[0].parent
        inst.model_dir = resolved_files[0].parent
        inst.index_path = resolved_files[0]
        inst.weight_map = {}
        inst._explicit_shards = {}
        for idx, rf in enumerate(resolved_files):
            shard_id = f"__file_{idx}__{rf.name}"
            inst._explicit_shards[shard_id] = rf
            hdr, _ = read_safetensors_header(rf)
            for k in hdr:
                if k in inst.weight_map:
                    raise ValueError(f"duplicate tensor key across explicit files: {k!r}")
                inst.weight_map[str(k)] = shard_id
        inst._headers = {}
        inst._fds = {}
        inst._file_lens = {}
        return inst

    def close(self) -> None:
        for fd in self._fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()
        self._file_lens.clear()

    def __enter__(self) -> ShardedSafetensorsReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _resolve_shard_path(self, shard_name: str) -> Path:
        if not isinstance(shard_name, str) or not shard_name or "\\" in shard_name:
            raise ValueError(f"Invalid safetensors shard name: {shard_name!r}")
        if self._explicit_shards is not None:
            if shard_name not in self._explicit_shards:
                raise KeyError(f"Unknown explicit safetensors shard: {shard_name!r}")
            p = self._explicit_shards[shard_name]
            effective_roots = self._allowed_read_roots or (p.parent,)
            return check_read_path(p, effective_roots, f"safetensors shard {p.name!r}")
        sp = Path(shard_name)
        if sp.is_absolute() or ".." in sp.parts:
            raise ValueError(f"Safetensors shard path escapes model_dir: {shard_name!r}")
        effective_roots = self._allowed_read_roots or (self._resolved_model_dir,)
        return check_read_path(
            self.model_dir / sp, effective_roots, f"safetensors shard {shard_name!r}"
        )

    def _get_shard(self, shard_name: str) -> tuple[dict[str, Any], int, int]:
        p = self._resolve_shard_path(shard_name)
        if shard_name not in self._headers:
            if not p.is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {p}")
            self._headers[shard_name] = read_safetensors_header(p)
        if shard_name not in self._fds:
            fd = os.open(str(p), os.O_RDONLY)
            file_len = os.fstat(fd).st_size
            self._fds[shard_name] = fd
            self._file_lens[shard_name] = file_len
        hdr, base = self._headers[shard_name]
        file_len = self._file_lens[shard_name]
        if base < 0 or base > file_len:
            raise ValueError(f"Shard {shard_name}: data base {base} exceeds file length {file_len}")
        return hdr, base, self._fds[shard_name]

    @staticmethod
    def _validate_tensor_meta(
        key: str,
        m: Any,
        base: int,
        file_len: int,
        expected_dtype: str | None = None,
        expected_rank: int | None = None,
    ) -> tuple[np.dtype, int, tuple[int, ...], int, int]:
        if not isinstance(m, dict):
            raise ValueError(f"{key}: invalid tensor metadata {type(m).__name__}")
        dt_str = m.get("dtype")
        if not isinstance(dt_str, str) or dt_str not in _ST_DTYPES:
            raise ValueError(f"{key}: unsupported or missing dtype {dt_str!r}")
        if expected_dtype is not None and dt_str != expected_dtype:
            raise ValueError(f"{key}: dtype {dt_str} != expected {expected_dtype}")
        np_dt, itemsize = _ST_DTYPES[dt_str]

        raw_shape = m.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise ValueError(f"{key}: invalid shape {raw_shape!r}")
        shape_list: list[int] = []
        for dim in raw_shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(f"{key}: invalid shape dimension {dim!r} in {raw_shape!r}")
            shape_list.append(dim)
        shape = tuple(shape_list)
        if expected_rank is not None and len(shape) != expected_rank:
            raise ValueError(
                f"{key}: expected rank {expected_rank}, got rank {len(shape)} (shape={shape})"
            )

        raw_offs = m.get("data_offsets")
        if not isinstance(raw_offs, (list, tuple)) or len(raw_offs) != 2:
            raise ValueError(f"{key}: invalid data_offsets {raw_offs!r}")
        o0, o1 = raw_offs[0], raw_offs[1]
        if (
            isinstance(o0, bool)
            or isinstance(o1, bool)
            or not isinstance(o0, int)
            or not isinstance(o1, int)
        ):
            raise ValueError(f"{key}: non-integer data_offsets {raw_offs!r}")
        if o0 < 0 or o1 < o0:
            raise ValueError(
                f"{key}: invalid offset range [{o0}, {o1}) (must satisfy 0 <= o0 <= o1)"
            )
        if base < 0 or file_len < base or o1 > file_len - base:
            raise ValueError(
                f"{key}: data range [{base + o0}, {base + o1}) exceeds shard file_len={file_len}"
            )
        nbytes = o1 - o0
        expect_nbytes = math.prod(shape) * itemsize
        if nbytes != expect_nbytes:
            raise ValueError(
                f"{key}: byte span {nbytes} != {expect_nbytes} (math.prod({shape}) * {itemsize}) for {dt_str}"
            )
        return np_dt, itemsize, shape, o0, o1

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def meta(self, key: str) -> dict[str, Any]:
        shard = self.weight_map[key]
        hdr, _base, _fd = self._get_shard(shard)
        m = dict(hdr[key])
        m["shard"] = shard
        return m

    def validated_shape(self, key: str, expected_dtype: str, rank: int) -> tuple[int, ...]:
        """Check a tensor's shard, dtype and byte range without loading its payload."""
        shard = self.weight_map[key]
        hdr, base, fd = self._get_shard(shard)
        _, _, shape, _, _ = self._validate_tensor_meta(
            key, hdr[key], base, os.fstat(fd).st_size, expected_dtype, rank
        )
        return shape

    def read_tensor(self, key: str, expected_dtype: str | None = None) -> np.ndarray:
        shard = self.weight_map[key]
        hdr, base, fd = self._get_shard(shard)
        file_len = self._file_lens[shard]
        if key not in hdr:
            raise KeyError(f"{key}: missing from safetensors header in {shard}")
        np_dt, _itemsize, shape, o0, o1 = self._validate_tensor_meta(
            key, hdr[key], base, file_len, expected_dtype=expected_dtype, expected_rank=None
        )
        nbytes = o1 - o0
        buf = self._pread_exact(fd, base + o0, nbytes, max_end=base + o1)
        return np.frombuffer(buf, dtype=np_dt).reshape(shape).copy()

    def read_rows_2d(
        self,
        key: str,
        row_indices: np.ndarray,
        expected_dtype: str = "BF16",
        coalesce_gap_bytes: int = 65536,
        max_chunk_bytes: int = 4 * 1024 * 1024,
    ) -> np.ndarray:
        """Read selected rows of a 2-D tensor via sorted, gap-coalesced `os.pread`."""
        raw_rows = np.asarray(row_indices)
        if raw_rows.size > 0 and not np.issubdtype(raw_rows.dtype, np.integer):
            raise TypeError(f"{key}: row_indices must be integer dtype, got {raw_rows.dtype}")
        rows = raw_rows.astype(np.int64, copy=False).ravel()
        shard = self.weight_map[key]
        hdr, base, fd = self._get_shard(shard)
        file_len = self._file_lens[shard]
        if key not in hdr:
            raise KeyError(f"{key}: missing from safetensors header in {shard}")
        np_dt, itemsize, shape, o0, o1 = self._validate_tensor_meta(
            key, hdr[key], base, file_len, expected_dtype=expected_dtype, expected_rank=2
        )
        n_total_rows, cols = shape
        if rows.size == 0:
            return np.empty((0, cols), dtype=np_dt)
        if n_total_rows <= 0 or int(rows.min()) < 0 or int(rows.max()) >= n_total_rows:
            raise IndexError(
                f"{key}: row index out of bounds [0, {n_total_rows}): "
                f"min={int(rows.min())}, max={int(rows.max())}"
            )
        row_bytes = cols * itemsize
        tensor_nbytes = o1 - o0
        t_base = base + o0
        t_end = base + o1

        uniq_rows, inv = np.unique(rows, return_inverse=True)
        uniq_out = np.empty((uniq_rows.size, cols), dtype=np_dt)
        if row_bytes == 0:
            return uniq_out[inv]
        n_u = int(uniq_rows.size)
        i = 0
        while i < n_u:
            r_start = int(uniq_rows[i])
            j = i + 1
            while j < n_u:
                gap = (int(uniq_rows[j]) - int(uniq_rows[j - 1]) - 1) * row_bytes
                span = (int(uniq_rows[j]) - r_start + 1) * row_bytes
                if gap <= coalesce_gap_bytes and span <= max_chunk_bytes:
                    j += 1
                else:
                    break
            r_end = int(uniq_rows[j - 1])
            if not (0 <= r_start <= r_end < n_total_rows):
                raise IndexError(
                    f"{key}: slice rows [{r_start}, {r_end}] outside [0, {n_total_rows})"
                )
            rel_start = r_start * row_bytes
            span_bytes = (r_end - r_start + 1) * row_bytes
            rel_end = rel_start + span_bytes
            if rel_start < 0 or rel_end > tensor_nbytes:
                raise IndexError(
                    f"{key}: byte slice [{o0 + rel_start}, {o0 + rel_end}) outside tensor bounds [{o0}, {o1})"
                )
            raw = self._pread_exact(fd, t_base + rel_start, span_bytes, max_end=t_end)
            slab = np.frombuffer(raw, dtype=np_dt).reshape(r_end - r_start + 1, cols)
            rel = uniq_rows[i:j] - r_start
            uniq_out[i:j] = slab[rel]
            i = j
        return uniq_out[inv]

    @staticmethod
    def _pread_exact(fd: int, offset: int, nbytes: int, max_end: int | None = None) -> bytearray:
        if offset < 0 or nbytes < 0:
            raise ValueError(f"Negative pread parameters: offset={offset}, nbytes={nbytes}")
        if max_end is not None and (max_end < 0 or offset > max_end or nbytes > max_end - offset):
            raise ValueError(
                f"pread slice [{offset}, {offset + nbytes}) exceeds tensor upper bound {max_end}"
            )
        if nbytes == 0:
            return bytearray()
        out = bytearray(nbytes)
        mv = memoryview(out)
        done = 0
        while done < nbytes:
            chunk = os.pread(fd, nbytes - done, offset + done)
            if not chunk:
                raise EOFError(f"Short pread at offset={offset + done}, remaining={nbytes - done}")
            k = len(chunk)
            mv[done : done + k] = chunk
            done += k
        return out


def open_bf16_reader(
    model_dir: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> ShardedSafetensorsReader:
    return ShardedSafetensorsReader(model_dir, allowed_read_roots=allowed_read_roots)


class StreamingPleExtractor:
    """Extracts exact BF16 PLE rows directly from sharded `ngram_embedding` tensors on disk."""

    def __init__(
        self,
        reader: ShardedSafetensorsReader,
        cfg: dict[str, Any],
        verify_constants: bool = True,
    ) -> None:
        self.reader = reader
        self.cfg = cfg
        ple_ids = cfg["ple_layer_ids"]
        if len(ple_ids) != 1:
            raise ValueError(f"Expected 1 PLE layer, got {ple_ids}")
        self.layer_idx = int(ple_ids[0]) - 1
        self.pre = f"model.language_model.layers.{self.layer_idx}.ple.ple_embedding"
        self.ngram_size = int(cfg["ngram_size"])
        self.heads_per_ngram = int(cfg["heads_per_ngram"])
        self.n_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.row_dim = int(cfg["ple_embed_dim"]) // self.n_heads
        self.n_shards = int(cfg["split_ngram_parts"])
        eos_id = resolve_ple_eos_token_id(cfg, required=True)
        assert eos_id is not None
        self.eos_token_id = eos_id

        self.layer_multipliers = reader.read_tensor(f"{self.pre}.layer_multipliers", "I64")
        self.head_vocab_sizes = reader.read_tensor(f"{self.pre}.ngram_heads_vocab_sizes", "I64")
        self.head_offsets = reader.read_tensor(f"{self.pre}.ngram_heads_offsets", "I64")

        m0 = reader.meta(f"{self.pre}.ngram_embedding.shard_0.weight")
        self.shard_rows = int(m0["shape"][0])
        if int(m0["shape"][1]) != self.row_dim:
            raise ValueError(f"PLE shard col dim {m0['shape'][1]} != {self.row_dim}")

        if verify_constants:
            derived = derive_ple_constants(
                vocab_size=int(cfg["vocab_size"]),
                ngram_size=self.ngram_size,
                heads_per_ngram=self.heads_per_ngram,
                ngram_vocab_size_base=int(cfg["ngram_vocab_size_base"]),
                make_divisible_by=int(cfg["make_ngram_vocab_size_divisible_by"]),
                split_ngram_parts=self.n_shards,
                seed=int(cfg.get("seed", PLE_SEED)),
                ple_layer_index=0,
            )
            if not np.array_equal(self.layer_multipliers, derived["layer_multipliers"]):
                raise AssertionError(
                    f"layer_multipliers mismatch: ckpt={self.layer_multipliers.tolist()} vs "
                    f"derived={derived['layer_multipliers'].tolist()}"
                )
            if not np.array_equal(self.head_vocab_sizes, derived["ngram_heads_vocab_sizes"]):
                raise AssertionError("ngram_heads_vocab_sizes mismatch vs prime derivation")
            if not np.array_equal(self.head_offsets, derived["ngram_heads_offsets"]):
                raise AssertionError("ngram_heads_offsets mismatch vs prime derivation")
            if self.shard_rows != derived["shard_rows"]:
                raise AssertionError(
                    f"shard_rows {self.shard_rows} != derived {derived['shard_rows']}"
                )

    def row_indices(self, token_ids_2d: np.ndarray) -> np.ndarray:
        return compute_ple_row_indices(
            token_ids_2d,
            self.layer_multipliers,
            self.head_vocab_sizes,
            self.head_offsets,
            eos_token_id=self.eos_token_id,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
        )

    def gather_unique_rows(self, row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stream ONLY unique PLE rows from shards in shard order -> (sorted_idx [U], rows_u16 [U, row_dim])."""
        uniq_idx = np.unique(np.asarray(row_ids, dtype=np.int64).ravel())
        out_rows = np.empty((uniq_idx.size, self.row_dim), dtype=np.uint16)
        if uniq_idx.size == 0:
            return uniq_idx, out_rows
        shard_ids, local_rows = row_to_shard_and_local(uniq_idx, self.shard_rows, self.n_shards)
        boundaries = np.flatnonzero(np.diff(shard_ids)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [uniq_idx.size]))
        for s0, s1 in zip(starts.tolist(), ends.tolist(), strict=True):
            sh = int(shard_ids[s0])
            key = f"{self.pre}.ngram_embedding.shard_{sh}.weight"
            out_rows[s0:s1] = self.reader.read_rows_2d(
                key, local_rows[s0:s1], expected_dtype="BF16"
            )
        return uniq_idx, out_rows


class CompactPleCache:
    """In-memory deduplicated BF16 PLE row store for fast O(log U) gathering."""

    def __init__(
        self, uniq_idx: np.ndarray, uniq_rows_u16: np.ndarray, ple_params: dict[str, Any]
    ) -> None:
        self.uniq_idx = np.ascontiguousarray(uniq_idx, dtype=np.int64)
        self.uniq_rows = np.ascontiguousarray(uniq_rows_u16, dtype=np.uint16)
        self.ple_params = ple_params
        eos_id = resolve_ple_eos_token_id(ple_params, required=True)
        assert eos_id is not None
        self.eos_token_id = eos_id

    def lookup_rows(self, row_ids: np.ndarray) -> np.ndarray:
        r = np.asarray(row_ids, dtype=np.int64)
        flat = r.reshape(-1)
        pos = np.clip(np.searchsorted(self.uniq_idx, flat), 0, max(0, self.uniq_idx.size - 1))
        if self.uniq_idx.size == 0 or not np.array_equal(self.uniq_idx[pos], flat):
            raise KeyError("Requested PLE rows missing from CompactPleCache")
        return self.uniq_rows[pos].reshape(*r.shape, self.uniq_rows.shape[1])

    def gather_embeddings_u16(self, token_ids_2d: np.ndarray) -> np.ndarray:
        r = compute_ple_row_indices(
            token_ids_2d,
            self.ple_params["layer_multipliers"],
            self.ple_params["ngram_heads_vocab_sizes"],
            self.ple_params["ngram_heads_offsets"],
            eos_token_id=self.eos_token_id,
            ngram_size=int(self.ple_params["ngram_size"]),
            heads_per_ngram=int(self.ple_params["heads_per_ngram"]),
        )
        g = self.lookup_rows(r)
        return np.ascontiguousarray(g.reshape(token_ids_2d.shape[0], token_ids_2d.shape[1], -1))


# =============================================================================
# 5. Host Layer/Head Readers & Embedding Gather
# =============================================================================
def layer_tensor_spec(layer_idx: int, cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """Return `(internal_key, checkpoint_key)` list for one decoder layer."""
    pre = f"model.language_model.layers.{int(layer_idx)}."
    is_linear = cfg["layer_types"][int(layer_idx)] == "linear_attention"
    has_ple = (int(layer_idx) + 1) in cfg.get("ple_layer_ids", [])

    spec: list[tuple[str, str]] = [
        ("ha_norm", pre + "attn_hyper_connection.hc_norm.weight"),
        ("ha_dn", pre + "attn_hyper_connection.input_mix_weight_down.weight"),
        ("ha_up", pre + "attn_hyper_connection.input_mix_weight_up.weight"),
        ("ha_inj", pre + "attn_hyper_connection.block_inject_weight.weight"),
        ("hm_norm", pre + "mlp_hyper_connection.hc_norm.weight"),
        ("hm_dn", pre + "mlp_hyper_connection.input_mix_weight_down.weight"),
        ("hm_up", pre + "mlp_hyper_connection.input_mix_weight_up.weight"),
        ("hm_inj", pre + "mlp_hyper_connection.block_inject_weight.weight"),
        ("w_rtr", pre + "mlp.gate.weight"),
        ("w_shg", pre + "mlp.shared_expert.gate_proj.weight"),
        ("w_shu", pre + "mlp.shared_expert.up_proj.weight"),
        ("w_shd", pre + "mlp.shared_expert.down_proj.weight"),
        ("w_sg", pre + "mlp.shared_expert_gate.weight"),
        ("W_gu", pre + "mlp.experts.gate_up_proj"),
        ("W_dn", pre + "mlp.experts.down_proj"),
    ]
    if is_linear:
        spec.extend(
            [
                ("mix.in_proj_qkv", pre + "linear_attn.in_proj_qkv.weight"),
                ("mix.in_proj_z", pre + "linear_attn.in_proj_z.weight"),
                ("mix.in_proj_a", pre + "linear_attn.in_proj_a.weight"),
                ("mix.in_proj_b", pre + "linear_attn.in_proj_b.weight"),
                ("mix.out_proj", pre + "linear_attn.out_proj.weight"),
                ("mix.conv1d", pre + "linear_attn.conv1d.weight"),
                ("mix.A_log", pre + "linear_attn.A_log"),
                ("mix.dt_bias", pre + "linear_attn.dt_bias"),
                ("mix.norm", pre + "linear_attn.norm.weight"),
            ]
        )
    else:
        spec.extend(
            [
                ("mix.q_proj", pre + "self_attn.q_proj.weight"),
                ("mix.k_proj", pre + "self_attn.k_proj.weight"),
                ("mix.v_proj", pre + "self_attn.v_proj.weight"),
                ("mix.o_proj", pre + "self_attn.o_proj.weight"),
                ("mix.q_norm", pre + "self_attn.q_norm.weight"),
                ("mix.k_norm", pre + "self_attn.k_norm.weight"),
            ]
        )
    if has_ple:
        spec.extend(
            [
                ("ple.key_proj", pre + "ple.key_proj.weight"),
                ("ple.value_proj", pre + "ple.value_proj.weight"),
                ("ple.norm_key", pre + "ple.norm_key.weight"),
                ("ple.norm_query", pre + "ple.norm_query.weight"),
                ("ple.norm_conv", pre + "ple.norm_conv.weight"),
                ("ple.conv1d", pre + "ple.conv1d.weight"),
            ]
        )
    return spec


def read_layer_host(
    reader: ShardedSafetensorsReader, layer_idx: int, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Read one BF16 layer into host uint16 NumPy arrays (no CUDA touched)."""
    li = int(layer_idx)
    host: dict[str, Any] = {
        "layer": li,
        "is_linear": cfg["layer_types"][li] == "linear_attention",
        "has_ple": (li + 1) in cfg.get("ple_layer_ids", []),
        "mix": {},
        "ple": {},
    }
    for ik, fk in layer_tensor_spec(li, cfg):
        arr = reader.read_tensor(fk, expected_dtype="BF16")
        if ik.startswith("mix."):
            host["mix"][ik[4:]] = arr
        elif ik.startswith("ple."):
            host["ple"][ik[4:]] = arr
        else:
            host[ik] = arr
    if not host["has_ple"]:
        host["ple"] = None
    return host


def read_head_host(reader: ShardedSafetensorsReader) -> dict[str, np.ndarray]:
    return {
        "hc_norm": reader.read_tensor(
            "model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16"
        ),
        "hc_dn": reader.read_tensor(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16"
        ),
        "hc_up": reader.read_tensor(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16"
        ),
        "lm_head": reader.read_tensor("lm_head.weight", "BF16"),
    }


def embed_tokens_u16(
    reader: ShardedSafetensorsReader, token_ids_2d: np.ndarray, hc_count: int = HC
) -> np.ndarray:
    """Gather BF16 embeddings for `token_ids_2d [B, S]` and repeat across `hc_count -> [B, S, hc_count*D]` u16."""
    ids = np.asarray(token_ids_2d, dtype=np.int64)
    if ids.ndim != 2:
        raise ValueError(f"token_ids_2d must be 2-D, got shape {ids.shape}")
    if int(hc_count) < 1:
        raise ValueError(f"hc_count must be >= 1, got {hc_count}")
    flat = ids.reshape(-1)
    emb = reader.read_rows_2d(
        "model.language_model.embed_tokens.weight", flat, expected_dtype="BF16"
    )
    if not bf16_u16_all_finite(emb):
        raise ValueError("embed_tokens_u16 read non-finite BF16 embedding rows")
    emb = emb.reshape(ids.shape[0], ids.shape[1], -1)
    return np.ascontiguousarray(np.tile(emb, (1, 1, int(hc_count))))


def embed_bf16_tokens(
    reader: ShardedSafetensorsReader, token_ids_2d: np.ndarray, *, hc_count: int = HC
) -> np.ndarray:
    return embed_tokens_u16(reader, token_ids_2d, hc_count=int(hc_count))
