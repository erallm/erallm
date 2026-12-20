"""Directory layout, legacy naming, generation_config EOS, and Safetensors shard validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from erallm_format.manifest import Manifest

_LEGACY_TOKEN = "spec" + "1"
LEGACY_METADATA_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors.index.json",
    "q4_ple_" + _LEGACY_TOKEN + ".bin",
    "q4_ple_" + _LEGACY_TOKEN + ".json",
)
GENERATION_CONFIG_FILE = "generation_config.json"

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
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
_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
_TILE = 16


def contains_legacy_name(text: str) -> bool:
    """Return True if `text` contains a forbidden legacy codec/container identifier."""
    return _LEGACY_TOKEN in text.lower()


def reject_legacy_name(text: str, label: str) -> None:
    """Fail closed if `text` contains forbidden legacy naming."""
    if contains_legacy_name(text):
        raise ValueError(f"{label}: forbidden legacy identifier in {text!r}")


def reject_legacy_in_json(obj: Any, label: str = "manifest") -> None:
    """Recursively reject forbidden legacy naming in JSON object keys and string values."""
    if isinstance(obj, str):
        reject_legacy_name(obj, label)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                reject_legacy_name(k, f"{label} key")
            reject_legacy_in_json(v, f"{label}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            reject_legacy_in_json(item, f"{label}[{idx}]")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not allowed: {token!r}")


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = val
    return obj


def _strict_u32(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > _U32_MAX:
        raise ValueError(f"{label} must be a strict u32 integer, got {val!r}")
    return val


def validate_checkpoint_dir_layout(directory: Path) -> None:
    """Reject forbidden legacy sidecar files (including dangling symlinks) in checkpoint root."""
    for legacy in LEGACY_METADATA_FILES:
        p = directory / legacy
        if p.is_symlink() or p.exists():
            raise ValueError(
                f"legacy sidecar {legacy!r} is forbidden in native erallm-checkpoint v1"
            )


def validate_generation_config_eos(directory: Path, expected_eos: tuple[int, ...]) -> None:
    """When `generation_config.json` exists, require regular file and exact EOS parity."""
    path = directory / GENERATION_CONFIG_FILE
    if not path.is_symlink() and not path.exists():
        return
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{GENERATION_CONFIG_FILE}: must be a regular file (symlinks rejected)")
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys_hook,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{GENERATION_CONFIG_FILE}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{GENERATION_CONFIG_FILE}: root must be a JSON object")
    eos_val = raw.get("eos_token_id")
    if eos_val is None:
        return
    if isinstance(eos_val, list):
        got = tuple(_strict_u32(x, f"{GENERATION_CONFIG_FILE} eos_token_id[]") for x in eos_val)
    else:
        got = (_strict_u32(eos_val, f"{GENERATION_CONFIG_FILE} eos_token_id"),)
    if got != expected_eos:
        raise ValueError(
            f"{GENERATION_CONFIG_FILE} eos_token_id {list(got)} != manifest.eos_token_ids {list(expected_eos)}"
        )


def _parse_safetensors_header(path: Path, rel: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    file_len = path.stat().st_size
    if file_len < 8:
        raise ValueError(f"safetensors shard {rel!r} truncated ({file_len} < 8 bytes)")
    with path.open("rb") as fh:
        n_bytes = struct.unpack("<Q", fh.read(8))[0]
        if n_bytes == 0 or n_bytes > file_len - 8 or n_bytes > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"safetensors shard {rel!r} invalid header length {n_bytes} (file_len={file_len})"
            )
        raw_hdr = fh.read(n_bytes)
    if len(raw_hdr) != n_bytes:
        raise ValueError(f"safetensors shard {rel!r} truncated header read")
    try:
        hdr = json.loads(
            raw_hdr.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys_hook,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"safetensors shard {rel!r} invalid JSON header: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"safetensors shard {rel!r} header must be a JSON object")

    if "__metadata__" in hdr:
        meta = hdr.pop("__metadata__")
        if not isinstance(meta, dict):
            raise ValueError(f"safetensors shard {rel!r} __metadata__ must be a JSON object")
        for mk, mv in meta.items():
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise ValueError(
                    f"safetensors shard {rel!r} __metadata__ entries must be string->string"
                )
            reject_legacy_name(mk, f"safetensors {rel!r} __metadata__ key")
            reject_legacy_name(mv, f"safetensors {rel!r} __metadata__[{mk!r}]")

    if not hdr:
        raise ValueError(f"safetensors shard {rel!r} contains 0 tensors")

    data_len = file_len - 8 - n_bytes
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    spans: list[tuple[int, int, str]] = []
    for tk, entry in hdr.items():
        reject_legacy_name(tk, f"safetensors {rel!r} tensor key")
        if not isinstance(entry, dict):
            raise ValueError(f"safetensors shard {rel!r} tensor {tk!r} metadata must be an object")
        dt = entry.get("dtype")
        if not isinstance(dt, str) or dt not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"safetensors shard {rel!r} tensor {tk!r} unsupported dtype {dt!r}")
        raw_shape = entry.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError(f"safetensors shard {rel!r} tensor {tk!r} invalid shape {raw_shape!r}")
        shape_list: list[int] = []
        has_zero = False
        for dim in raw_shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 or dim > _U64_MAX:
                raise ValueError(
                    f"safetensors shard {rel!r} tensor {tk!r} invalid shape dim {dim!r}"
                )
            if dim == 0:
                has_zero = True
            shape_list.append(dim)
        raw_offs = entry.get("data_offsets")
        if (
            not isinstance(raw_offs, list)
            or len(raw_offs) != 2
            or isinstance(raw_offs[0], bool)
            or isinstance(raw_offs[1], bool)
            or not isinstance(raw_offs[0], int)
            or not isinstance(raw_offs[1], int)
        ):
            raise ValueError(
                f"safetensors shard {rel!r} tensor {tk!r} invalid data_offsets {raw_offs!r}"
            )
        o0, o1 = raw_offs
        if o0 < 0 or o1 < o0 or o1 > data_len:
            raise ValueError(
                f"safetensors shard {rel!r} tensor {tk!r} offsets [{o0}, {o1}] exceed data length {data_len}"
            )
        itemsize = _SAFETENSORS_DTYPE_BYTES[dt]
        elems = 1
        for dim in shape_list:
            elems *= dim
            if elems > _U64_MAX:
                raise ValueError(f"safetensors shard {rel!r} tensor {tk!r} element count overflow")
            if not has_zero and elems > data_len:
                raise ValueError(
                    f"safetensors shard {rel!r} tensor {tk!r} byte len {o1 - o0} != expected (> {data_len})"
                )
        expect_bytes = elems * itemsize
        if expect_bytes > _U64_MAX:
            raise ValueError(f"safetensors shard {rel!r} tensor {tk!r} byte size overflow")
        if (o1 - o0) != expect_bytes:
            raise ValueError(
                f"safetensors shard {rel!r} tensor {tk!r} byte len {o1 - o0} != expected {expect_bytes}"
            )
        spans.append((o0, o1, tk))
        out[tk] = (dt, tuple(shape_list))

    spans.sort(key=lambda x: (x[0], x[1]))
    cursor = 0
    prev_tk = ""
    for o0, o1, tk in spans:
        if o0 < cursor:
            raise ValueError(
                f"safetensors shard {rel!r} overlapping tensor spans: "
                f"{prev_tk!r} overlaps {tk!r} at offset {o0} (prev end {cursor})"
            )
        if o0 > cursor:
            raise ValueError(
                f"safetensors shard {rel!r} unmapped gap [{cursor}, {o0}) before {tk!r}"
            )
        cursor = o1
        prev_tk = tk
    if cursor != data_len:
        raise ValueError(
            f"safetensors shard {rel!r} trailing unindexed bytes: "
            f"data end {cursor} != data length {data_len}"
        )
    return out


def validate_safetensors_shards(manifest: Manifest, directory: Path) -> None:
    """Validate headers, dtypes, shapes, and __metadata__ of all referenced `.safetensors` shards."""
    st_shards: set[str] = set()
    for t in manifest.tensors.values():
        if t.shard is not None and t.shard.endswith(".safetensors"):
            st_shards.add(t.shard)
        if t.groups is not None:
            for g in t.groups:
                if g.shard.endswith(".safetensors"):
                    st_shards.add(g.shard)
    if not st_shards:
        return

    parsed: dict[str, dict[str, tuple[str, tuple[int, ...]]]] = {}
    seen_keys: dict[str, str] = {}
    for rel in sorted(st_shards):
        hdr = _parse_safetensors_header(directory / rel, rel)
        for tk in hdr:
            if tk in seen_keys:
                raise ValueError(
                    f"duplicate tensor key {tk!r} across safetensors shards "
                    f"{seen_keys[tk]!r} and {rel!r}"
                )
            seen_keys[tk] = rel
        parsed[rel] = hdr
    claimed: dict[str, set[str]] = {rel: set() for rel in parsed}

    def _expect(shard: str, key: str, dtype: str, shape: tuple[int, ...]) -> None:
        hdr = parsed[shard]
        if key not in hdr:
            raise ValueError(f"safetensors shard {shard!r} missing manifest tensor key {key!r}")
        got_dt, got_shape = hdr[key]
        if got_dt != dtype or got_shape != shape:
            raise ValueError(
                f"{key} in {shard!r}: expected {dtype} {list(shape)}, got {got_dt} {list(got_shape)}"
            )
        if key in claimed[shard]:
            raise ValueError(
                f"safetensors shard {shard!r} tensor key {key!r} claimed by multiple manifest entries"
            )
        claimed[shard].add(key)

    for name, t in manifest.tensors.items():
        if t.codec == "trellis-w15":
            if t.groups is not None:
                _, out_d, in_d = t.shape
                in_t, out_t = in_d // _TILE, out_d // _TILE
                for g in t.groups:
                    if not g.shard.endswith(".safetensors"):
                        continue
                    hdr = parsed[g.shard]
                    g_stem = f"{name}.g{g.group_id}"
                    if f"{g_stem}.trellis" in hdr:
                        stem = g_stem
                    elif len(t.groups) == 1 and g.group_id == 0 and f"{name}.trellis" in hdr:
                        stem = name
                    else:
                        raise ValueError(
                            f"safetensors shard {g.shard!r} missing ragged trellis tensor for {name!r} group {g.group_id}"
                        )
                    _expect(g.shard, f"{stem}.trellis", "U16", (g.count, in_t, out_t, g.rate_n))
                    _expect(g.shard, f"{stem}.suh", "F16", (g.count, in_d))
                    _expect(g.shard, f"{stem}.svh", "F16", (g.count, out_d))
            elif t.shard is not None and t.shard.endswith(".safetensors"):
                assert t.rate_n is not None
                out_d, in_d = t.shape
                _expect(
                    t.shard, f"{name}.trellis", "U16", (in_d // _TILE, out_d // _TILE, t.rate_n)
                )
                _expect(t.shard, f"{name}.suh", "F16", (in_d,))
                _expect(t.shard, f"{name}.svh", "F16", (out_d,))
        elif t.codec == "affine" and t.shard is not None and t.shard.endswith(".safetensors"):
            assert t.bits is not None and t.group_size is not None
            lead = t.shape[:-1]
            in_d = t.shape[-1]
            ng = in_d // t.group_size
            total_bits = in_d * t.bits
            if total_bits % 32 != 0:
                raise ValueError(
                    f"affine tensor {name!r}: cols {in_d} * bits {t.bits} not divisible by 32"
                )
            _expect(t.shard, f"{name}.weight", "U32", (*lead, total_bits // 32))
            _expect(t.shard, f"{name}.scales", "BF16", (*lead, ng))
            _expect(t.shard, f"{name}.biases", "BF16", (*lead, ng))
        elif t.codec == "raw" and t.shard is not None and t.shard.endswith(".safetensors"):
            assert t.dtype is not None
            _expect(t.shard, name, t.dtype, t.shape)

    for rel, hdr in parsed.items():
        extra = sorted(set(hdr.keys()) - claimed[rel])
        if extra:
            raise ValueError(
                f"safetensors shard {rel!r} contains tensors not declared by the manifest: {extra[:5]}"
            )
