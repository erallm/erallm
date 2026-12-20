"""Native `erallm-checkpoint` v1 manifest schema, fail-closed validator, and `trellis-w15` verifier."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from erallm_format._safetensors import (
    reject_legacy_in_json,
    reject_legacy_name,
    validate_checkpoint_dir_layout,
    validate_generation_config_eos,
    validate_safetensors_shards,
)
from erallm_format._trellis_w15_table import (
    CODEBOOK_DIGEST_PREFIX,
    CODEBOOK_DIGEST_SHA256,
    CODEC_ID,
    RATE_N_HI,
    RATE_N_LO,
    TRELLIS_W15_TABLE,
)
from erallm_format.q4ples1 import (
    CONTAINER_Q4PLES1,
    AuxContainerSpec,
    validate_q4ples1_file,
    validate_safe_relative_file,
)

CHECKPOINT_FORMAT_ID = "erallm-checkpoint"
CHECKPOINT_FORMAT_VERSION = 1
CODEC_TRELLIS_W15 = CODEC_ID
CODEC_AFFINE = "affine"
CODEC_RAW = "raw"
MAX_RAGGED_GROUPS = 32
ALLOWED_RAW_DTYPES = frozenset({"BF16", "F16", "I64", "U16", "U32"})
ALLOWED_AFFINE_BITS = frozenset({4, 8})
ALLOWED_AFFINE_GROUP_SIZES = frozenset({32, 64, 128})
_U8_MAX = (1 << 8) - 1
_U16_MAX = (1 << 16) - 1
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1


@dataclass(frozen=True)
class ArchitectureSpec:
    """Declared architecture metadata and optional topology parameters."""

    id: str
    num_layers: int
    hidden_size: int
    topology: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CodecDeclaration:
    """Declared codec entry (digests required for `trellis-w15`, omitted for `affine`/`raw`)."""

    codebook_digest: str | None = None
    digest_prefix: str | None = None


@dataclass(frozen=True)
class RaggedGroupSpec:
    """One expert rate group inside a ragged MoE `trellis-w15` encoded tensor."""

    group_id: int
    count: int
    rate_n: int
    shard: str


@dataclass(frozen=True)
class EncodedTensorSpec:
    """Descriptor for one encoded tensor in a checkpoint."""

    codec: str
    shape: tuple[int, ...]
    shard: str | None = None
    rate_n: int | None = None
    dtype: str | None = None
    bits: int | None = None
    group_size: int | None = None
    groups: tuple[RaggedGroupSpec, ...] | None = None


@dataclass(frozen=True)
class Manifest:
    """Root self-describing manifest for an immutable EraLLM checkpoint."""

    format: str
    format_version: int
    architecture: ArchitectureSpec
    codecs: dict[str, CodecDeclaration]
    tensors: dict[str, EncodedTensorSpec]
    eos_token_ids: tuple[int, ...]
    aux_containers: dict[str, AuxContainerSpec] = field(default_factory=dict)


def compute_trellis_w15_digest(
    rows: tuple[tuple[int, int], ...] = TRELLIS_W15_TABLE,
    n_lo: int = RATE_N_LO,
) -> str:
    """Return full 64-hex SHA-256 digest matching `erallm-format` Rust."""
    buf = "".join(f"{n_lo + 2 * i},{mult:08x},{mask:08x}\n" for i, (mult, mask) in enumerate(rows))
    return hashlib.sha256(buf.encode("ascii")).hexdigest()


def verify_builtin_trellis_w15() -> str:
    """Verify the generated `trellis-w15` table against its pinned digest."""
    got = compute_trellis_w15_digest()
    if got != CODEBOOK_DIGEST_SHA256 or not got.startswith(CODEBOOK_DIGEST_PREFIX):
        raise ValueError(f"trellis-w15 digest mismatch: {got} != {CODEBOOK_DIGEST_SHA256}")
    return got


def trellis_w15_pair(rate_n: int) -> tuple[int, int] | None:
    """Lookup `(mult, mask)` for an even rate `rate_n` in `16..=128`."""
    if rate_n < RATE_N_LO or rate_n > RATE_N_HI or rate_n % 2 != 0:
        return None
    return TRELLIS_W15_TABLE[(rate_n - RATE_N_LO) // 2]


def _require_uint(val: Any, label: str, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an integer, got {val!r}")
    if val < 0 or val > max_val:
        raise ValueError(f"{label} out of unsigned range 0..={max_val}: {val}")
    return val


def _require_str(val: Any, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a string, got {val!r}")
    return val


def _require_mapping(val: Any, label: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise ValueError(f"{label} must be a JSON object")
    return val


def _optional_uint(raw: dict[str, Any], key: str, label: str, max_val: int) -> int | None:
    val = raw.get(key)
    if val is None:
        return None
    return _require_uint(val, f"{label}.{key}", max_val)


def _optional_str(raw: dict[str, Any], key: str, label: str) -> str | None:
    val = raw.get(key)
    if val is None:
        return None
    return _require_str(val, f"{label}.{key}")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not allowed: {token!r}")


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = val
    return obj


def manifest_to_dict(manifest: Manifest) -> dict[str, Any]:
    """Convert a `Manifest` to a canonical v1 JSON-ready dict."""
    arch_out: dict[str, Any] = {
        "id": manifest.architecture.id,
        "num_layers": manifest.architecture.num_layers,
        "hidden_size": manifest.architecture.hidden_size,
        "topology": dict(manifest.architecture.topology),
    }

    codecs_out: dict[str, dict[str, Any]] = {}
    for cid, decl in manifest.codecs.items():
        entry: dict[str, Any] = {}
        if decl.codebook_digest is not None:
            entry["codebook_digest"] = decl.codebook_digest
        if decl.digest_prefix is not None:
            entry["digest_prefix"] = decl.digest_prefix
        codecs_out[cid] = entry

    tensors_out: dict[str, dict[str, Any]] = {}
    for name, t in manifest.tensors.items():
        item: dict[str, Any] = {
            "codec": t.codec,
            "shape": list(t.shape),
        }
        if t.rate_n is not None:
            item["rate_n"] = t.rate_n
        if t.shard is not None:
            item["shard"] = t.shard
        if t.dtype is not None:
            item["dtype"] = t.dtype
        if t.bits is not None:
            item["bits"] = t.bits
        if t.group_size is not None:
            item["group_size"] = t.group_size
        if t.groups is not None:
            item["groups"] = [
                {
                    "group_id": g.group_id,
                    "count": g.count,
                    "rate_n": g.rate_n,
                    "shard": g.shard,
                }
                for g in t.groups
            ]
        tensors_out[name] = item

    aux_out: dict[str, dict[str, Any]] = {}
    for aname, aux in manifest.aux_containers.items():
        a_item: dict[str, Any] = {
            "container": aux.container,
            "version": aux.version,
            "file": aux.file,
            "codec": aux.codec,
            "codebook_digest": aux.codebook_digest,
            "code_bits": aux.code_bits,
            "scale_bits": aux.scale_bits,
            "total_rows": aux.total_rows,
            "n_heads": aux.n_heads,
            "head_dim": aux.head_dim,
        }
        if aux.sha256 is not None:
            a_item["sha256"] = aux.sha256
        aux_out[aname] = a_item

    return {
        "format": manifest.format,
        "format_version": manifest.format_version,
        "architecture": arch_out,
        "codecs": codecs_out,
        "tensors": tensors_out,
        "eos_token_ids": list(manifest.eos_token_ids),
        "aux_containers": aux_out,
    }


def write_checkpoint_manifest(manifest: Manifest, directory: Path) -> Path:
    """Serialize a manifest deterministically as `manifest.json`."""
    directory.mkdir(parents=True, exist_ok=True)
    payload = manifest_to_dict(manifest)
    out = directory / "manifest.json"
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out


def _validate_non_empty_shard(directory: Path, rel: str, label: str) -> Path:
    reject_legacy_name(rel, label)
    path = validate_safe_relative_file(directory, rel, label)
    if path.stat().st_size == 0:
        raise ValueError(f"{label}: shard {rel!r} must not be empty (0 bytes)")
    return path


def _validate_architecture(arch: ArchitectureSpec) -> tuple[int | None, bool]:
    if not arch.id.strip():
        raise ValueError("architecture.id must not be empty")
    reject_legacy_name(arch.id, "architecture.id")
    reject_legacy_in_json(arch.topology, "architecture.topology")
    num_layers = _require_uint(arch.num_layers, "architecture.num_layers", _U64_MAX)
    hidden_size = _require_uint(arch.hidden_size, "architecture.hidden_size", _U64_MAX)
    if num_layers <= 0 or hidden_size <= 0:
        raise ValueError(
            f"architecture num_layers ({num_layers}) and hidden_size "
            f"({hidden_size}) must be positive"
        )
    has_ple_layers = False
    if "ple_layer_ids" in arch.topology and arch.topology["ple_layer_ids"] is not None:
        raw_ple = arch.topology["ple_layer_ids"]
        if not isinstance(raw_ple, list):
            raise ValueError("architecture.topology.ple_layer_ids must be an array")
        for idx, entry in enumerate(raw_ple):
            pid = _require_uint(entry, f"architecture.topology.ple_layer_ids[{idx}]", _U64_MAX)
            if pid < 1 or pid > num_layers:
                raise ValueError(
                    f"architecture.topology.ple_layer_ids[{idx}]={pid} out of 1-based range 1..={num_layers}"
                )
        has_ple_layers = len(raw_ple) > 0
    if "ple_eos_token_id" in arch.topology:
        _require_uint(
            arch.topology["ple_eos_token_id"],
            "architecture.topology.ple_eos_token_id",
            _U32_MAX,
        )
    elif has_ple_layers:
        raise ValueError(
            "architecture.topology.ple_eos_token_id is required when ple_layer_ids is non-empty"
        )
    if "norm_convention" in arch.topology:
        norm_conv = arch.topology["norm_convention"]
        if not isinstance(norm_conv, str) or norm_conv not in ("plus_one_bf16", "zero_centred"):
            raise ValueError(
                f"unsupported architecture.topology.norm_convention: {norm_conv!r} "
                "(expected 'plus_one_bf16' or 'zero_centred')"
            )
    if "num_experts" not in arch.topology:
        return None, has_ple_layers
    ne = _require_uint(arch.topology["num_experts"], "architecture.topology.num_experts", _U64_MAX)
    if ne <= 0:
        raise ValueError("architecture.topology.num_experts must be positive")
    return ne, has_ple_layers


def _validate_codecs(codecs: dict[str, CodecDeclaration]) -> None:
    for cid, decl in codecs.items():
        if cid == CODEC_TRELLIS_W15:
            builtin = verify_builtin_trellis_w15()
            if decl.codebook_digest != builtin or decl.digest_prefix != CODEBOOK_DIGEST_PREFIX:
                raise ValueError("manifest trellis-w15 codebook digest mismatch")
        elif cid in (CODEC_AFFINE, CODEC_RAW):
            if decl.codebook_digest is not None or decl.digest_prefix is not None:
                raise ValueError(f"codec {cid!r} does not accept codebook_digest or digest_prefix")
        else:
            raise ValueError(f"unsupported codec {cid!r} in manifest.codecs")


def _validate_ragged_groups(
    name: str,
    shape: tuple[int, ...],
    groups: tuple[RaggedGroupSpec, ...],
    num_experts: int,
    directory: Path,
) -> None:
    if not groups or len(groups) > MAX_RAGGED_GROUPS:
        raise ValueError(
            f"ragged tensor {name!r} group count {len(groups)} must be in 1..={MAX_RAGGED_GROUPS}"
        )
    if len(shape) != 3 or shape[0] != num_experts or shape[1] % 128 != 0 or shape[2] % 128 != 0:
        raise ValueError(
            f"ragged tensor {name!r} shape {shape} must be ({num_experts}, out%128==0, in%128==0)"
        )
    total_count = 0
    for idx, g in enumerate(groups):
        gid = _require_uint(g.group_id, f"ragged tensor {name!r} group_id", _U64_MAX)
        cnt = _require_uint(g.count, f"ragged tensor {name!r} group {idx} count", _U64_MAX)
        rn = _require_uint(g.rate_n, f"ragged tensor {name!r} group {idx} rate_n", _U64_MAX)
        if gid != idx:
            raise ValueError(
                f"ragged tensor {name!r} group index mismatch: expected {idx}, got {gid}"
            )
        if cnt <= 0:
            raise ValueError(f"ragged tensor {name!r} group {idx} count must be positive")
        if trellis_w15_pair(rn) is None:
            raise ValueError(
                f"ragged tensor {name!r} group {idx} has invalid trellis-w15 rate_n={rn}"
            )
        _validate_non_empty_shard(directory, g.shard, f"ragged tensor {name!r} group {idx} shard")
        total_count += cnt
        if total_count > _U64_MAX:
            raise ValueError(f"ragged tensor {name!r} expert count overflow")
    if total_count != num_experts:
        raise ValueError(
            f"ragged tensor {name!r} expert sum {total_count} != num_experts {num_experts}"
        )


def _validate_trellis_tensor(
    name: str,
    tensor: EncodedTensorSpec,
    num_experts: int | None,
    directory: Path,
) -> None:
    if tensor.bits is not None or tensor.group_size is not None or tensor.dtype is not None:
        raise ValueError(f"trellis-w15 tensor {name!r} must not set bits, group_size, or dtype")
    if tensor.groups is not None:
        if tensor.rate_n is not None or tensor.shard is not None:
            raise ValueError(
                f"ragged trellis-w15 tensor {name!r} must omit top-level rate_n and shard"
            )
        if num_experts is None:
            raise ValueError(
                f"ragged trellis-w15 tensor {name!r} requires architecture.topology.num_experts"
            )
        _validate_ragged_groups(name, tensor.shape, tensor.groups, num_experts, directory)
        return

    if tensor.rate_n is None:
        raise ValueError(f"dense trellis-w15 tensor {name!r} requires rate_n")
    rate_n = _require_uint(tensor.rate_n, f"tensor {name!r} rate_n", _U64_MAX)
    if trellis_w15_pair(rate_n) is None:
        raise ValueError(f"invalid trellis-w15 rate_n={rate_n} for {name!r}")
    if len(tensor.shape) != 2 or tensor.shape[0] % 128 != 0 or tensor.shape[1] % 128 != 0:
        raise ValueError(f"invalid trellis-w15 shape={tensor.shape} for {name!r}")
    if tensor.shard is None:
        raise ValueError(f"dense trellis-w15 tensor {name!r} requires shard")
    _validate_non_empty_shard(directory, tensor.shard, f"tensor {name!r} shard")


def _validate_affine_tensor(name: str, tensor: EncodedTensorSpec, directory: Path) -> None:
    if tensor.rate_n is not None or tensor.dtype is not None or tensor.groups is not None:
        raise ValueError(f"affine tensor {name!r} must not set rate_n, dtype, or groups")
    bits = _require_uint(tensor.bits, f"affine tensor {name!r} bits", _U8_MAX)
    if bits not in ALLOWED_AFFINE_BITS:
        raise ValueError(f"affine tensor {name!r} has unsupported bits={bits!r}")
    group_size = _require_uint(tensor.group_size, f"affine tensor {name!r} group_size", _U64_MAX)
    if group_size not in ALLOWED_AFFINE_GROUP_SIZES:
        raise ValueError(f"affine tensor {name!r} has unsupported group_size={group_size!r}")
    if len(tensor.shape) < 2 or tensor.shape[-1] % group_size != 0:
        raise ValueError(
            f"affine tensor {name!r} shape={tensor.shape} must be rank >= 2 "
            f"with last dim divisible by {group_size}"
        )
    if tensor.shard is None:
        raise ValueError(f"affine tensor {name!r} requires shard")
    _validate_non_empty_shard(directory, tensor.shard, f"tensor {name!r} shard")


def _validate_raw_tensor(name: str, tensor: EncodedTensorSpec, directory: Path) -> None:
    if (
        tensor.rate_n is not None
        or tensor.bits is not None
        or tensor.group_size is not None
        or tensor.groups is not None
    ):
        raise ValueError(f"raw tensor {name!r} must not set rate_n, bits, group_size, or groups")
    if tensor.dtype not in ALLOWED_RAW_DTYPES:
        raise ValueError(f"raw tensor {name!r} has unsupported dtype={tensor.dtype!r}")
    if tensor.shard is None:
        raise ValueError(f"raw tensor {name!r} requires shard")
    _validate_non_empty_shard(directory, tensor.shard, f"tensor {name!r} shard")


def _validate_ragged_gate_up_pairs(tensors: dict[str, EncodedTensorSpec]) -> None:
    for name, tensor in tensors.items():
        if tensor.groups is None:
            continue
        if name.endswith(".gate_proj"):
            sibling = name[: -len(".gate_proj")] + ".up_proj"
            up = tensors.get(sibling)
            if up is None or up.groups is None:
                raise ValueError(f"ragged tensor {name!r} is missing paired ragged {sibling!r}")
            g_sig = [(g.group_id, g.count, g.rate_n) for g in tensor.groups]
            u_sig = [(u.group_id, u.count, u.rate_n) for u in up.groups]
            if g_sig != u_sig:
                raise ValueError(
                    f"ragged {name!r} and {sibling!r} group splits do not match: {g_sig} != {u_sig}"
                )
        elif name.endswith(".up_proj"):
            sibling = name[: -len(".up_proj")] + ".gate_proj"
            gate = tensors.get(sibling)
            if gate is None or gate.groups is None:
                raise ValueError(f"ragged tensor {name!r} is missing paired ragged {sibling!r}")


def _validate_aux_containers(
    aux_containers: dict[str, AuxContainerSpec],
    codecs: dict[str, CodecDeclaration],
    has_ple_layers: bool,
    directory: Path,
) -> None:
    if has_ple_layers and "ple" not in aux_containers:
        raise ValueError("topology declares ple_layer_ids but aux_containers.ple is missing")
    for aname, aux in aux_containers.items():
        if not aname.strip():
            raise ValueError("aux_containers key must not be empty")
        reject_legacy_name(aname, "aux_containers key")
        reject_legacy_name(aux.file, f"aux container {aname!r} file")
        if aux.container != CONTAINER_Q4PLES1:
            raise ValueError(f"aux container {aname!r} has unsupported container {aux.container!r}")
        if aux.codec != CODEC_TRELLIS_W15:
            raise ValueError(f"aux container {aname!r} has unsupported codec {aux.codec!r}")
        if aux.codec not in codecs:
            raise ValueError(f"aux container {aname!r} references undeclared codec {aux.codec!r}")
        builtin = verify_builtin_trellis_w15()
        if aux.codebook_digest != builtin:
            raise ValueError(
                f"aux container {aname!r} codebook_digest mismatch: "
                f"{aux.codebook_digest} != {builtin}"
            )
        path = validate_safe_relative_file(directory, aux.file, f"aux container {aname!r} file")
        validate_q4ples1_file(path, aux)


def validate_manifest(manifest: Manifest, directory: Path) -> None:
    """Validate a `Manifest` against contract invariants, shards, and aux containers."""
    validate_checkpoint_dir_layout(directory)
    if manifest.format != CHECKPOINT_FORMAT_ID:
        raise ValueError(f"unsupported format: {manifest.format!r}")
    ver = _require_uint(manifest.format_version, "format_version", _U32_MAX)
    if ver != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {manifest.format_version!r}")
    if not manifest.eos_token_ids:
        raise ValueError("eos_token_ids must not be empty")
    for x in manifest.eos_token_ids:
        _require_uint(x, "eos_token_ids[]", _U32_MAX)
    validate_generation_config_eos(directory, tuple(manifest.eos_token_ids))

    num_experts, has_ple_layers = _validate_architecture(manifest.architecture)
    _validate_codecs(manifest.codecs)
    if not manifest.tensors:
        raise ValueError("manifest.tensors must not be empty (at least one shard is required)")
    for name, tensor in manifest.tensors.items():
        if not name.strip():
            raise ValueError("tensor name must not be empty")
        reject_legacy_name(name, "tensor name")
        if tensor.codec not in manifest.codecs:
            raise ValueError(f"tensor {name!r} references undeclared codec {tensor.codec!r}")
        if not tensor.shape:
            raise ValueError(
                f"tensor {name!r} shape {tensor.shape} must be non-empty with positive dims"
            )
        for d in tensor.shape:
            dim = _require_uint(d, f"tensor {name!r} shape[]", _U64_MAX)
            if dim <= 0:
                raise ValueError(
                    f"tensor {name!r} shape {tensor.shape} must be non-empty with positive dims"
                )
        if tensor.codec == CODEC_TRELLIS_W15:
            _validate_trellis_tensor(name, tensor, num_experts, directory)
        elif tensor.codec == CODEC_AFFINE:
            _validate_affine_tensor(name, tensor, directory)
        elif tensor.codec == CODEC_RAW:
            _validate_raw_tensor(name, tensor, directory)
        else:
            raise ValueError(f"tensor {name!r} uses unsupported codec {tensor.codec!r}")
    _validate_ragged_gate_up_pairs(manifest.tensors)
    validate_safetensors_shards(manifest, directory)
    _validate_aux_containers(manifest.aux_containers, manifest.codecs, has_ple_layers, directory)


def _parse_manifest_dict(raw: dict[str, Any]) -> Manifest:
    fmt = raw.get("format")
    if fmt != CHECKPOINT_FORMAT_ID:
        raise ValueError(f"unsupported format: {fmt!r}")
    ver = raw.get("format_version")
    if isinstance(ver, bool) or not isinstance(ver, int) or ver != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {ver!r}")
    eos_raw = raw.get("eos_token_ids")
    if not isinstance(eos_raw, list) or not eos_raw:
        raise ValueError("eos_token_ids must not be empty")
    eos = tuple(_require_uint(x, "eos_token_ids[]", _U32_MAX) for x in eos_raw)

    arch_raw = _require_mapping(raw.get("architecture"), "architecture")
    if "topology" not in arch_raw:
        raise ValueError("architecture.topology is required")
    topo = dict(_require_mapping(arch_raw.get("topology"), "architecture.topology"))
    arch = ArchitectureSpec(
        id=_require_str(arch_raw.get("id"), "architecture.id"),
        num_layers=_require_uint(arch_raw.get("num_layers"), "architecture.num_layers", _U64_MAX),
        hidden_size=_require_uint(
            arch_raw.get("hidden_size"), "architecture.hidden_size", _U64_MAX
        ),
        topology=topo,
    )

    codecs_raw = _require_mapping(raw.get("codecs"), "codecs")
    codecs: dict[str, CodecDeclaration] = {}
    for cid, cval in codecs_raw.items():
        cm = _require_mapping(cval, f"codecs.{cid}")
        cb_digest = (
            _require_str(cm["codebook_digest"], f"codecs.{cid}.codebook_digest")
            if "codebook_digest" in cm
            else None
        )
        dg_prefix = (
            _require_str(cm["digest_prefix"], f"codecs.{cid}.digest_prefix")
            if "digest_prefix" in cm
            else None
        )
        codecs[str(cid)] = CodecDeclaration(
            codebook_digest=cb_digest,
            digest_prefix=dg_prefix,
        )

    tensors_raw = _require_mapping(raw.get("tensors"), "tensors")
    tensors: dict[str, EncodedTensorSpec] = {}
    for name, tval in tensors_raw.items():
        tm = _require_mapping(tval, f"tensors.{name}")
        shape_raw = tm.get("shape")
        if not isinstance(shape_raw, list):
            raise ValueError(f"tensors.{name}.shape must be a list")
        shape = tuple(_require_uint(d, f"tensors.{name}.shape[]", _U64_MAX) for d in shape_raw)
        groups_raw = tm.get("groups")
        groups: tuple[RaggedGroupSpec, ...] | None = None
        if groups_raw is not None:
            if not isinstance(groups_raw, list):
                raise ValueError(f"tensors.{name}.groups must be a list")
            parsed_groups: list[RaggedGroupSpec] = []
            for gi, gval in enumerate(groups_raw):
                gm = _require_mapping(gval, f"tensors.{name}.groups[{gi}]")
                parsed_groups.append(
                    RaggedGroupSpec(
                        group_id=_require_uint(
                            gm.get("group_id"), f"tensors.{name}.groups[{gi}].group_id", _U64_MAX
                        ),
                        count=_require_uint(
                            gm.get("count"), f"tensors.{name}.groups[{gi}].count", _U64_MAX
                        ),
                        rate_n=_require_uint(
                            gm.get("rate_n"), f"tensors.{name}.groups[{gi}].rate_n", _U64_MAX
                        ),
                        shard=_require_str(gm.get("shard"), f"tensors.{name}.groups[{gi}].shard"),
                    )
                )
            groups = tuple(parsed_groups)
        tensors[str(name)] = EncodedTensorSpec(
            codec=_require_str(tm.get("codec"), f"tensors.{name}.codec"),
            shape=shape,
            shard=_optional_str(tm, "shard", f"tensors.{name}"),
            rate_n=_optional_uint(tm, "rate_n", f"tensors.{name}", _U64_MAX),
            dtype=_optional_str(tm, "dtype", f"tensors.{name}"),
            bits=_optional_uint(tm, "bits", f"tensors.{name}", _U8_MAX),
            group_size=_optional_uint(tm, "group_size", f"tensors.{name}", _U64_MAX),
            groups=groups,
        )

    if "aux_containers" not in raw:
        raise ValueError("aux_containers is required")
    aux_containers: dict[str, AuxContainerSpec] = {}
    for aname, aval in _require_mapping(raw.get("aux_containers"), "aux_containers").items():
        am = _require_mapping(aval, f"aux_containers.{aname}")
        aux_containers[str(aname)] = AuxContainerSpec(
            container=_require_str(am.get("container"), f"aux_containers.{aname}.container"),
            version=_require_uint(am.get("version"), f"aux_containers.{aname}.version", _U32_MAX),
            file=_require_str(am.get("file"), f"aux_containers.{aname}.file"),
            codec=_require_str(am.get("codec"), f"aux_containers.{aname}.codec"),
            codebook_digest=_require_str(
                am.get("codebook_digest"), f"aux_containers.{aname}.codebook_digest"
            ),
            code_bits=_require_uint(
                am.get("code_bits"), f"aux_containers.{aname}.code_bits", _U16_MAX
            ),
            scale_bits=_require_uint(
                am.get("scale_bits"), f"aux_containers.{aname}.scale_bits", _U16_MAX
            ),
            total_rows=_require_uint(
                am.get("total_rows"), f"aux_containers.{aname}.total_rows", _U64_MAX
            ),
            n_heads=_require_uint(am.get("n_heads"), f"aux_containers.{aname}.n_heads", _U16_MAX),
            head_dim=_require_uint(
                am.get("head_dim"), f"aux_containers.{aname}.head_dim", _U16_MAX
            ),
            sha256=_optional_str(am, "sha256", f"aux_containers.{aname}"),
        )

    return Manifest(
        format=CHECKPOINT_FORMAT_ID,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=arch,
        codecs=codecs,
        tensors=tensors,
        eos_token_ids=eos,
        aux_containers=aux_containers,
    )


def open_checkpoint(directory: Path) -> Manifest:
    """Open and fail-closed validate a checkpoint directory."""
    validate_checkpoint_dir_layout(directory)
    manifest_path = directory / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("manifest.json: symlink forbidden")
    raw_obj = json.loads(
        manifest_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_no_duplicate_keys_hook,
    )
    raw_map = _require_mapping(raw_obj, "manifest")
    reject_legacy_in_json(raw_map, "manifest")
    manifest = _parse_manifest_dict(raw_map)
    validate_manifest(manifest, directory)
    return manifest
