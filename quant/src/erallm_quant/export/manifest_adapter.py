"""Bridge emitting and fail-closed validating `erallm-checkpoint` v1 `manifest.json` via `erallm_format`."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from erallm_format import (
    ALLOWED_AFFINE_BITS,
    ALLOWED_AFFINE_GROUP_SIZES,
    ALLOWED_RAW_DTYPES,
    CHECKPOINT_FORMAT_ID,
    CHECKPOINT_FORMAT_VERSION,
    CODEBOOK_DIGEST_PREFIX,
    CODEC_AFFINE,
    CODEC_RAW,
    CODEC_TRELLIS_W15,
    CONTAINER_Q4PLES1,
    MAX_RAGGED_GROUPS,
    Q4PLES1_HEADER_BYTES,
    ArchitectureSpec,
    AuxContainerSpec,
    CodecDeclaration,
    EncodedTensorSpec,
    Manifest,
    RaggedGroupSpec,
    manifest_to_dict,
    open_checkpoint,
    parse_q4ples1_header,
    trellis_w15_pair,
    validate_manifest,
    validate_q4ples1_file,
    verify_builtin_trellis_w15,
    write_checkpoint_manifest,
)
from erallm_quant import capture
from erallm_quant.config import check_read_path, check_write_path_strict

from .io_atomic import file_sha256

_TILE = 16
_U32_MAX = 0xFFFFFFFF
_DEFAULT_PLE_FILE = "ple_table.bin"
_TOPOLOGY_SKIP_KEYS = frozenset(
    {"num_hidden_layers", "hidden_size", "eos_token_id", "ple_eos_token_id"}
)
_LAYER_PFX_RE = r"(?:language_model\.(?:model|mtp)\.)?layers\.\d+\."
_EXPECTED_DENSE_TRELLIS_RE = re.compile(
    r"^(?:language_model\.lm_head|"
    + _LAYER_PFX_RE
    + r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)|"
    r"mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)))$"
)
_EXPECTED_RAGGED_MOE_RE = re.compile(
    r"^" + _LAYER_PFX_RE + r"mlp\.switch_mlp\.(?:gate_proj|up_proj|down_proj)$"
)
_EXPECTED_AFFINE_RE = re.compile(
    r"^(?:language_model\.lm_head|"
    r"language_model\.model\.embed_tokens|"
    r"language_model\.(?:model|mtp)\.hyper_connection_mixer\.input_mix_weight_(?:down|up)|"
    r"language_model\.mtp\.fc_(?:embedding|hidden)|"
    + _LAYER_PFX_RE
    + r"(?:(?:attn|mlp)_hyper_connection\.input_mix_weight_(?:down|up)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"ple\.(?:key|value)_proj|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)|"
    r"mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)))$"
)
_EXPECTED_RAW_BF16_EXACT = frozenset(
    {
        "language_model.lm_head.weight",
        "language_model.model.hyper_connection_mixer.hc_norm.weight",
        "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
        "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
        "language_model.mtp.pre_fc_norm_embedding.weight",
        "language_model.mtp.pre_fc_norm_hidden.weight",
        "language_model.mtp.hyper_connection_mixer.hc_norm.weight",
    }
)
_EXPECTED_RAW_BF16_RE = re.compile(
    r"^"
    + _LAYER_PFX_RE
    + r"(?:(?:attn|mlp)_hyper_connection\.(?:hc_norm|block_inject_weight|input_mix_weight_(?:down|up))\.weight|"
    r"linear_attn\.(?:(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|conv1d|norm)\.weight|A_log|dt_bias)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj|q_norm|k_norm|indexer\.q_layernorm|indexer\.k_layernorm)\.weight|"
    r"ple\.(?:(?:key_proj|value_proj|norm_key|norm_query|norm_conv|conv1d)\.weight|"
    r"ple_embedding\.ngram_embedding\.weight_scale)|"
    r"mlp\.(?:gate|shared_expert_gate|shared_expert\.(?:gate_proj|up_proj|down_proj))\.weight)$"
)
_EXPECTED_RAW_I64_RE = re.compile(
    r"^"
    + _LAYER_PFX_RE
    + r"ple\.ple_embedding\.(?:layer_multipliers|ngram_heads_vocab_sizes|ngram_heads_offsets)$"
)


def _expected_raw_dtype(key: str) -> str | None:
    if key in _EXPECTED_RAW_BF16_EXACT or _EXPECTED_RAW_BF16_RE.match(key):
        return "BF16"
    if _EXPECTED_RAW_I64_RE.match(key):
        return "I64"
    return None


def _reject_nonstandard_json(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not allowed: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def _validate_u32_eos_id(item: Any, label: str = "eos_token_ids") -> int:
    if isinstance(item, bool) or not isinstance(item, int):
        raise ValueError(f"{label} entries must be strict int (u32), got {item!r}")
    eid = int(item)
    if not (0 <= eid <= _U32_MAX):
        raise ValueError(f"{label} entry out of u32 range [0, {_U32_MAX}]: {eid!r}")
    return eid


def _parse_eos_value(val: Any) -> tuple[int, ...]:
    if val is None:
        return ()
    if isinstance(val, bool):
        raise ValueError(
            f"eos_token_id must be a strict u32 integer or list of u32 integers, got {val!r}"
        )
    if isinstance(val, int):
        return (_validate_u32_eos_id(val),)
    if isinstance(val, (list, tuple)):
        return tuple(_validate_u32_eos_id(item) for item in val)
    raise ValueError(f"unsupported eos_token_id value: {val!r}")


def resolve_eos_token_ids(
    src_cfg: Mapping[str, Any],
    *,
    model_dir: str | Path | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[int, ...]:
    """Extract authoritative non-empty generation stop EOS IDs (generation_config.json > config)."""
    if model_dir is not None:
        md = Path(model_dir)
        gc_p = md / "generation_config.json"
        if gc_p.is_file():
            roots = tuple(allowed_read_roots) or (md,)
            gc_real = check_read_path(gc_p, roots, "generation_config.json")
            gc_obj = json.loads(gc_real.read_text(encoding="utf-8"))
            if isinstance(gc_obj, Mapping):
                parsed = _parse_eos_value(gc_obj.get("eos_token_id"))
                if parsed:
                    return parsed
    for cand in (
        src_cfg.get("eos_token_id"),
        (src_cfg.get("text_config") or {}).get("eos_token_id")
        if isinstance(src_cfg.get("text_config"), Mapping)
        else None,
    ):
        parsed = _parse_eos_value(cand)
        if parsed:
            return parsed
    raise ValueError("cannot determine non-empty eos_token_ids for erallm-checkpoint manifest")


def build_architecture_topology(
    cfg: Mapping[str, Any],
    *,
    src_cfg: Mapping[str, Any] | None = None,
    norm_convention: str | None = None,
) -> dict[str, Any]:
    """Build self-describing `architecture.topology` dictionary from model text config."""
    if norm_convention not in (None, "plus_one_bf16", "zero_centred"):
        raise ValueError(
            f"unsupported norm_convention={norm_convention!r}; expected None, 'plus_one_bf16', or 'zero_centred'"
        )
    topo: dict[str, Any] = {}
    for key, val in cfg.items():
        if key in _TOPOLOGY_SKIP_KEYS or val is None:
            continue
        topo[str(key)] = json.loads(json.dumps(val))
    ple_eos_id = capture.resolve_ple_eos_token_id(cfg, required=False)
    if ple_eos_id is not None:
        topo["ple_eos_token_id"] = ple_eos_id
    if topo.get("ple_layer_ids") and "ple_eos_token_id" not in topo:
        raise ValueError(
            "architecture.topology requires strict u32 'ple_eos_token_id' when ple_layer_ids is non-empty"
        )
    if src_cfg is not None:
        for extra_k in ("mtp_num_hidden_layers", "num_nextn_predict_layers", "architectures"):
            if extra_k in src_cfg and extra_k not in topo and src_cfg[extra_k] is not None:
                topo[extra_k] = json.loads(json.dumps(src_cfg[extra_k]))
    if norm_convention == "zero_centred":
        topo["norm_convention"] = "zero_centred"
    return topo


def topology_to_text_config(manifest: Manifest) -> dict[str, Any]:
    """Reconstruct text-config mapping from a validated native v1 `Manifest` (never guessing EOS)."""
    tc: dict[str, Any] = dict(manifest.architecture.topology)
    tc["num_hidden_layers"] = int(manifest.architecture.num_layers)
    tc["hidden_size"] = int(manifest.architecture.hidden_size)
    ple_eos = capture.resolve_ple_eos_token_id(
        manifest.architecture.topology, required=bool(tc.get("ple_layer_ids"))
    )
    if ple_eos is not None:
        tc["ple_eos_token_id"] = ple_eos
    return tc


def expected_affine_specs(
    cfg: Mapping[str, Any],
    *,
    embed_bits: int = 8,
    mtp_layer0_dense: str = "stq_k6",
    trunk_codec: str = "trellis-w15",
    trunk_group_size: int = 64,
    lm_head_codec: str = "trellis-w15",
    lm_head_group_size: int = 64,
    bf16_prefix_layers: int = 0,
    aux_codec: str = "affine",
    aux_group_size: int = 64,
) -> dict[str, tuple[int, int]]:
    """Return explicit `(bits, group_size)` map for all Qwen4 affine tensors."""
    nl = int(cfg["num_hidden_layers"])
    layer_types = list(cfg["layer_types"])
    ple_lids = {int(x) for x in cfg.get("ple_layer_ids", [])}
    specs: dict[str, tuple[int, int]] = {
        "language_model.model.embed_tokens": (int(embed_bits), 64),
    }
    if lm_head_codec == "affine":
        specs["language_model.lm_head"] = (8, int(lm_head_group_size))
    if aux_codec == "affine":
        specs["language_model.model.hyper_connection_mixer.input_mix_weight_down"] = (
            8,
            int(aux_group_size),
        )
        specs["language_model.model.hyper_connection_mixer.input_mix_weight_up"] = (
            8,
            int(aux_group_size),
        )
    for l_idx in range(nl):
        lp = f"language_model.model.layers.{l_idx}."
        is_prefix = l_idx < int(bf16_prefix_layers)
        if not is_prefix and aux_codec == "affine":
            specs[f"{lp}attn_hyper_connection.input_mix_weight_down"] = (8, int(aux_group_size))
            specs[f"{lp}attn_hyper_connection.input_mix_weight_up"] = (8, int(aux_group_size))
            specs[f"{lp}mlp_hyper_connection.input_mix_weight_down"] = (8, int(aux_group_size))
            specs[f"{lp}mlp_hyper_connection.input_mix_weight_up"] = (8, int(aux_group_size))
            if layer_types[l_idx] == "linear_attention":
                specs[f"{lp}linear_attn.in_proj_a"] = (8, 128)
                specs[f"{lp}linear_attn.in_proj_b"] = (8, 128)
            if (l_idx + 1) in ple_lids:
                specs[f"{lp}ple.key_proj"] = (8, int(aux_group_size))
                specs[f"{lp}ple.value_proj"] = (8, int(aux_group_size))
        if not is_prefix and trunk_codec == "affine":
            if layer_types[l_idx] == "linear_attention":
                for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    specs[f"{lp}linear_attn.{p}"] = (8, int(trunk_group_size))
            else:
                for p in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"):
                    specs[f"{lp}self_attn.{p}"] = (8, int(trunk_group_size))
            for p in ("gate_proj", "up_proj", "down_proj"):
                specs[f"{lp}mlp.shared_expert.{p}"] = (8, int(trunk_group_size))
    mtp = "language_model.mtp."
    specs[f"{mtp}fc_embedding"] = (8, 64)
    specs[f"{mtp}fc_hidden"] = (8, 64)
    specs[f"{mtp}hyper_connection_mixer.input_mix_weight_down"] = (8, 64)
    specs[f"{mtp}hyper_connection_mixer.input_mix_weight_up"] = (8, 64)
    ml0 = f"{mtp}layers.0."
    specs[f"{ml0}attn_hyper_connection.input_mix_weight_down"] = (8, 64)
    specs[f"{ml0}attn_hyper_connection.input_mix_weight_up"] = (8, 64)
    specs[f"{ml0}mlp_hyper_connection.input_mix_weight_down"] = (8, 64)
    specs[f"{ml0}mlp_hyper_connection.input_mix_weight_up"] = (8, 64)
    if mtp_layer0_dense == "affine8":
        for name, gs in (
            ("self_attn.q_proj", 128),
            ("self_attn.k_proj", 128),
            ("self_attn.v_proj", 128),
            ("self_attn.o_proj", 64),
            ("self_attn.indexer.index_qk_proj", 128),
            ("mlp.shared_expert.gate_proj", 128),
            ("mlp.shared_expert.up_proj", 128),
            ("mlp.shared_expert.down_proj", 128),
        ):
            specs[f"{ml0}{name}"] = (8, gs)
    return specs


def _infer_affine_bits_gs(wc: int, ng: int, default_gs: int = 64) -> tuple[int, int] | None:
    if wc <= 0 or ng <= 0:
        return None
    seen: list[int] = []
    for gs in (default_gs, 64, 128, 32):
        if gs in ALLOWED_AFFINE_GROUP_SIZES and gs not in seen:
            seen.append(gs)
    for gs in seen:
        denom = ng * gs
        if (wc * 32) % denom == 0:
            bits = (wc * 32) // denom
            if bits in ALLOWED_AFFINE_BITS:
                return int(bits), int(gs)
    return None


def _parse_int_shape(raw_shape: Any, label: str) -> tuple[int, ...]:
    if not isinstance(raw_shape, list) or not raw_shape:
        raise ValueError(f"{label}: malformed shape {raw_shape!r}")
    out: list[int] = []
    for dim in raw_shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"{label}: malformed shape {raw_shape!r}")
        out.append(int(dim))
    return tuple(out)


def _split_ragged_stem(stem: str) -> tuple[str, int, bool]:
    marker = ".g"
    idx = stem.rfind(marker)
    if idx > 0:
        suffix = stem[idx + len(marker) :]
        if suffix.isdigit():
            return stem[:idx], int(suffix), True
    return stem, 0, False


def collect_checkpoint_tensors(
    checkpoint_dir: str | Path,
    *,
    affine_specs: Mapping[str, tuple[int, int]] | None = None,
    default_affine_group_size: int = 64,
    allowed_raw_tensors: Iterable[str] | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, EncodedTensorSpec]:
    """Scan all safetensors shards in `checkpoint_dir` and build complete v1 tensor specs."""
    cdir = Path(checkpoint_dir).expanduser().resolve(strict=False)
    roots = tuple(allowed_read_roots) or (cdir,)
    raw_entries: dict[str, tuple[str, str, tuple[int, ...]]] = {}
    for sf in sorted(cdir.glob("*.safetensors")):
        sf_real = check_read_path(sf, roots, f"checkpoint shard {sf.name}")
        hdr, _ = capture.read_safetensors_header(sf_real)
        for key in sorted(hdr):
            if key in raw_entries:
                raise ValueError(f"duplicate safetensors key {key!r} across shards")
            meta = hdr[key]
            dtype = meta.get("dtype")
            if not isinstance(dtype, str):
                raise ValueError(f"{key} in {sf.name}: invalid dtype {dtype!r}")
            shape = _parse_int_shape(meta.get("shape"), f"{key} in {sf.name}")
            raw_entries[key] = (sf.name, dtype, shape)

    if not raw_entries:
        raise ValueError(f"no safetensors tensors found in {cdir!s}")

    consumed: set[str] = set()
    tensors: dict[str, EncodedTensorSpec] = {}
    ragged_raw: dict[str, dict[int, tuple[int, int, int, int, str, bool]]] = {}

    # 1. Trellis-w15 tensors (dense rank-3 and ragged MoE rank-4).
    for key in sorted(raw_entries):
        if not key.endswith(".trellis"):
            continue
        shard, dtype, shape = raw_entries[key]
        if dtype != "U16":
            raise ValueError(f"{key} in {shard}: expected U16 dtype, got {dtype!r}")
        stem = key[: -len(".trellis")]
        su_k, sv_k = f"{stem}.suh", f"{stem}.svh"

        if ".switch_mlp." in key:
            if len(shape) != 4:
                raise ValueError(
                    f"{key} in {shard}: expected rank-4 MoE trellis shape, got rank-{len(shape)} {list(shape)!r}"
                )
            cnt, in_t, out_t, rate_n = shape
            if trellis_w15_pair(rate_n) is None:
                raise ValueError(f"{key} in {shard}: invalid trellis-w15 rate_n={rate_n}")
            in_dim, out_dim = in_t * _TILE, out_t * _TILE
            if out_dim % 128 != 0 or in_dim % 128 != 0:
                raise ValueError(
                    f"{key} in {shard}: shape [{out_dim}, {in_dim}] must be positive multiples of 128"
                )
            if su_k not in raw_entries or sv_k not in raw_entries:
                raise ValueError(f"{stem} in {shard}: missing companion .suh/.svh tensors")
            su_sh, su_dt, su_sp = raw_entries[su_k]
            sv_sh, sv_dt, sv_sp = raw_entries[sv_k]
            if su_sh != shard or sv_sh != shard:
                raise ValueError(f"{stem}: .trellis/.suh/.svh must reside in the same shard")
            if su_dt != "F16" or su_sp != (cnt, in_dim):
                raise ValueError(
                    f"{su_k} in {shard}: expected F16 [{cnt}, {in_dim}], got {su_dt} {list(su_sp)}"
                )
            if sv_dt != "F16" or sv_sp != (cnt, out_dim):
                raise ValueError(
                    f"{sv_k} in {shard}: expected F16 [{cnt}, {out_dim}], got {sv_dt} {list(sv_sp)}"
                )
            logical_base, group_id, has_g_suffix = _split_ragged_stem(stem)
            grp_map = ragged_raw.setdefault(logical_base, {})
            if group_id in grp_map:
                raise ValueError(f"{logical_base}: duplicate ragged group_id {group_id}")
            grp_map[group_id] = (cnt, out_dim, in_dim, rate_n, shard, has_g_suffix)
        else:
            if len(shape) != 3:
                raise ValueError(
                    f"{key} in {shard}: expected rank-3 dense trellis shape, got rank-{len(shape)} {list(shape)!r}"
                )
            in_t, out_t, rate_n = shape
            if trellis_w15_pair(rate_n) is None:
                raise ValueError(f"{key} in {shard}: invalid trellis-w15 rate_n={rate_n}")
            in_dim, out_dim = in_t * _TILE, out_t * _TILE
            if out_dim % 128 != 0 or in_dim % 128 != 0:
                raise ValueError(
                    f"{key} in {shard}: shape [{out_dim}, {in_dim}] must be positive multiples of 128"
                )
            if su_k not in raw_entries or sv_k not in raw_entries:
                raise ValueError(f"{stem} in {shard}: missing companion .suh/.svh tensors")
            su_sh, su_dt, su_sp = raw_entries[su_k]
            sv_sh, sv_dt, sv_sp = raw_entries[sv_k]
            if su_sh != shard or sv_sh != shard:
                raise ValueError(f"{stem}: .trellis/.suh/.svh must reside in the same shard")
            if su_dt != "F16" or su_sp != (in_dim,):
                raise ValueError(
                    f"{su_k} in {shard}: expected F16 [{in_dim}], got {su_dt} {list(su_sp)}"
                )
            if sv_dt != "F16" or sv_sp != (out_dim,):
                raise ValueError(
                    f"{sv_k} in {shard}: expected F16 [{out_dim}], got {sv_dt} {list(sv_sp)}"
                )
            if not _EXPECTED_DENSE_TRELLIS_RE.match(stem):
                raise ValueError(
                    f"{stem} in {shard}: unexpected dense trellis tensor outside expected export set"
                )
            tensors[stem] = EncodedTensorSpec(
                codec=CODEC_TRELLIS_W15,
                rate_n=rate_n,
                shape=(out_dim, in_dim),
                shard=shard,
            )
        consumed.update((key, su_k, sv_k))

    for key in sorted(raw_entries):
        if (key.endswith(".suh") or key.endswith(".svh")) and key not in consumed:
            raise ValueError(f"orphan trellis scale tensor without .trellis: {key!r}")

    for logical_base, grp_map in sorted(ragged_raw.items()):
        if not _EXPECTED_RAGGED_MOE_RE.match(logical_base):
            raise ValueError(
                f"{logical_base}: unexpected ragged MoE trellis tensor outside expected export set"
            )
        if not (1 <= len(grp_map) <= MAX_RAGGED_GROUPS):
            raise ValueError(
                f"{logical_base}: ragged group count {len(grp_map)} outside 1..={MAX_RAGGED_GROUPS}"
            )
        groups_out: list[RaggedGroupSpec] = []
        tot_experts = 0
        ref_od: int | None = None
        ref_id: int | None = None
        suffix_flags = {entry[5] for entry in grp_map.values()}
        if len(suffix_flags) != 1 or (False in suffix_flags and len(grp_map) != 1):
            raise ValueError(f"{logical_base}: cannot mix ungrouped and .gN ragged trellis tensors")
        for exp_gid in range(len(grp_map)):
            if exp_gid not in grp_map:
                raise ValueError(
                    f"{logical_base}: non-contiguous ragged groups (missing g{exp_gid})"
                )
            cnt, out_dim, in_dim, rate_n, shard, _ = grp_map[exp_gid]
            if ref_od is None:
                ref_od, ref_id = out_dim, in_dim
            elif (out_dim, in_dim) != (ref_od, ref_id):
                raise ValueError(
                    f"{logical_base}: ragged group g{exp_gid} shape ({out_dim}, {in_dim}) != ({ref_od}, {ref_id})"
                )
            tot_experts += cnt
            groups_out.append(
                RaggedGroupSpec(group_id=exp_gid, count=cnt, rate_n=rate_n, shard=shard)
            )
        assert ref_od is not None and ref_id is not None
        tensors[logical_base] = EncodedTensorSpec(
            codec=CODEC_TRELLIS_W15,
            shape=(tot_experts, ref_od, ref_id),
            groups=tuple(groups_out),
        )

    # 2. Affine 4/8-bit tensors (.weight + .scales + .biases).
    affine_bases = sorted(
        {k[: -len(".scales")] for k in raw_entries if k.endswith(".scales")}
        | {k[: -len(".biases")] for k in raw_entries if k.endswith(".biases")}
    )
    for base in affine_bases:
        wk, sk, bk = f"{base}.weight", f"{base}.scales", f"{base}.biases"
        if wk not in raw_entries or sk not in raw_entries or bk not in raw_entries:
            raise ValueError(
                f"{base}: incomplete affine triplet (requires .weight/.scales/.biases)"
            )
        w_sh, w_dt, w_sp = raw_entries[wk]
        s_sh, s_dt, s_sp = raw_entries[sk]
        b_sh, b_dt, b_sp = raw_entries[bk]
        if w_sh != s_sh or w_sh != b_sh:
            raise ValueError(
                f"{base}: affine .weight/.scales/.biases must reside in the same shard"
            )
        if w_dt != "U32" or s_dt != "BF16" or b_dt != "BF16":
            raise ValueError(f"{base}: invalid affine dtypes {(w_dt, s_dt, b_dt)}")
        if len(w_sp) < 2 or s_sp != b_sp or s_sp[:-1] != w_sp[:-1]:
            raise ValueError(
                f"{base}: mismatched affine shapes weight={list(w_sp)} scales={list(s_sp)} biases={list(b_sp)}"
            )
        wc, ng = w_sp[-1], s_sp[-1]
        if affine_specs is not None and base in affine_specs:
            bits, gs = (int(affine_specs[base][0]), int(affine_specs[base][1]))
            if bits not in ALLOWED_AFFINE_BITS or gs not in ALLOWED_AFFINE_GROUP_SIZES:
                raise ValueError(f"{base}: invalid affine spec bits={bits} group_size={gs}")
            if wc * 32 != ng * gs * bits:
                raise ValueError(
                    f"{base}: packed width wc={wc} incompatible with ng={ng}, gs={gs}, bits={bits}"
                )
        else:
            inferred = _infer_affine_bits_gs(wc, ng, default_gs=default_affine_group_size)
            if inferred is None:
                raise ValueError(
                    f"{base}: cannot infer affine (bits, group_size) from wc={wc}, ng={ng}"
                )
            bits, gs = inferred
        if base in tensors:
            raise ValueError(f"duplicate logical tensor name {base!r}")
        if not _EXPECTED_AFFINE_RE.match(base):
            raise ValueError(
                f"{base} in {w_sh}: unexpected affine tensor outside expected export set"
            )
        tensors[base] = EncodedTensorSpec(
            codec=CODEC_AFFINE,
            shape=(*w_sp[:-1], ng * gs),
            shard=w_sh,
            bits=bits,
            group_size=gs,
        )
        consumed.update((wk, sk, bk))

    # 3. Raw tensors (strictly restricted to expected export patterns or explicit allowlist).
    allowed_raw_set = (
        frozenset(allowed_raw_tensors) if allowed_raw_tensors is not None else frozenset()
    )
    for key in sorted(raw_entries):
        if key in consumed:
            continue
        shard, dtype, shape = raw_entries[key]
        if dtype not in ALLOWED_RAW_DTYPES:
            raise ValueError(f"{key} in {shard}: unsupported raw dtype {dtype!r}")
        exp_raw_dt = _expected_raw_dtype(key)
        if exp_raw_dt is not None:
            if dtype != exp_raw_dt:
                raise ValueError(
                    f"{key} in {shard}: expected raw dtype {exp_raw_dt!r}, got {dtype!r}"
                )
        elif key not in allowed_raw_set:
            raise ValueError(
                f"{key} in {shard}: unexpected tensor outside expected export set (dtype={dtype!r})"
            )
        if key in tensors:
            raise ValueError(f"duplicate logical tensor name {key!r}")
        tensors[key] = EncodedTensorSpec(
            codec=CODEC_RAW,
            shape=shape,
            shard=shard,
            dtype=dtype,
        )

    if not tensors:
        raise ValueError(f"no tensors collected from {cdir!s}")
    return tensors


def collect_aux_containers(
    checkpoint_dir: str | Path,
    *,
    ple_file: str = _DEFAULT_PLE_FILE,
    require_ple: bool = False,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, AuxContainerSpec]:
    """Validate and describe auxiliary `Q4PLES1` container in `checkpoint_dir` if present."""
    cdir = Path(checkpoint_dir).expanduser().resolve(strict=False)
    roots = tuple(allowed_read_roots) or (cdir,)
    ple_p = cdir / ple_file
    if not ple_p.exists():
        if require_ple:
            raise FileNotFoundError(f"missing required auxiliary container {ple_p}")
        return {}
    ple_real = check_read_path(ple_p, roots, ple_file)
    with ple_real.open("rb") as fh:
        hdr_raw = fh.read(Q4PLES1_HEADER_BYTES)
    hdr = parse_q4ples1_header(hdr_raw)
    digest = verify_builtin_trellis_w15()
    spec = AuxContainerSpec(
        container=CONTAINER_Q4PLES1,
        version=hdr.version,
        file=ple_file,
        codec=CODEC_TRELLIS_W15,
        codebook_digest=digest,
        code_bits=hdr.code_bits,
        scale_bits=hdr.scale_bits,
        total_rows=hdr.total_rows,
        n_heads=hdr.n_heads,
        head_dim=hdr.head_dim,
        sha256=file_sha256(ple_real),
    )
    # Validate header/CRC/metadata without re-hashing the multi-GB file just hashed above.
    validate_q4ples1_file(ple_real, replace(spec, sha256=None))
    return {"ple": spec}


def build_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    architecture_id: str,
    num_layers: int,
    hidden_size: int,
    eos_token_ids: Sequence[int],
    topology: Mapping[str, Any] | None = None,
    tensors: Mapping[str, EncodedTensorSpec] | None = None,
    aux_containers: Mapping[str, AuxContainerSpec] | None = None,
    affine_specs: Mapping[str, tuple[int, int]] | None = None,
    default_affine_group_size: int = 64,
    allowed_raw_tensors: Iterable[str] | None = None,
    ple_file: str | None = _DEFAULT_PLE_FILE,
    require_ple: bool = False,
    allowed_read_roots: Iterable[str | Path] = (),
) -> Manifest:
    """Build a fail-closed native `erallm-checkpoint` v1 `Manifest`."""
    if not isinstance(architecture_id, str) or not architecture_id.strip():
        raise ValueError("architecture_id must be a non-empty string")
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
        raise ValueError(f"num_layers must be a positive int, got {num_layers!r}")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError(f"hidden_size must be a positive int, got {hidden_size!r}")
    eos = _parse_eos_value(list(eos_token_ids))
    if not eos:
        raise ValueError("eos_token_ids must not be empty")

    digest = verify_builtin_trellis_w15()
    tensor_map = (
        dict(tensors)
        if tensors is not None
        else collect_checkpoint_tensors(
            checkpoint_dir,
            affine_specs=affine_specs,
            default_affine_group_size=default_affine_group_size,
            allowed_raw_tensors=allowed_raw_tensors,
            allowed_read_roots=allowed_read_roots,
        )
    )
    if not tensor_map:
        raise ValueError("erallm-checkpoint manifest requires at least 1 encoded tensor")
    aux_map = (
        dict(aux_containers)
        if aux_containers is not None
        else (
            collect_aux_containers(
                checkpoint_dir,
                ple_file=ple_file,
                require_ple=require_ple,
                allowed_read_roots=allowed_read_roots,
            )
            if ple_file is not None
            else {}
        )
    )
    topo_out = dict(topology) if topology is not None else {}
    return Manifest(
        format=CHECKPOINT_FORMAT_ID,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=ArchitectureSpec(
            id=architecture_id.strip(),
            num_layers=int(num_layers),
            hidden_size=int(hidden_size),
            topology=topo_out,
        ),
        codecs={
            CODEC_TRELLIS_W15: CodecDeclaration(
                codebook_digest=digest,
                digest_prefix=CODEBOOK_DIGEST_PREFIX,
            ),
            CODEC_AFFINE: CodecDeclaration(),
            CODEC_RAW: CodecDeclaration(),
        },
        tensors=dict(sorted(tensor_map.items())),
        eos_token_ids=eos,
        aux_containers=dict(sorted(aux_map.items())),
    )


def write_and_validate_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    architecture_id: str,
    num_layers: int,
    hidden_size: int,
    eos_token_ids: Sequence[int],
    topology: Mapping[str, Any] | None = None,
    tensors: Mapping[str, EncodedTensorSpec] | None = None,
    aux_containers: Mapping[str, AuxContainerSpec] | None = None,
    affine_specs: Mapping[str, tuple[int, int]] | None = None,
    default_affine_group_size: int = 64,
    allowed_raw_tensors: Iterable[str] | None = None,
    ple_file: str | None = _DEFAULT_PLE_FILE,
    require_ple: bool = False,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> tuple[Path, Manifest]:
    """Validate fully, stage `manifest.json` in `checkpoint_dir`, verify, and atomically replace."""
    raw_dir = Path(checkpoint_dir).expanduser()
    out_dir = check_write_path_strict(
        raw_dir,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name="checkpoint_dir",
    )
    check_write_path_strict(
        raw_dir / "manifest.json",
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name="manifest.json",
    )
    manifest = build_checkpoint_manifest(
        out_dir,
        architecture_id=architecture_id,
        num_layers=num_layers,
        hidden_size=hidden_size,
        eos_token_ids=eos_token_ids,
        topology=topology,
        tensors=tensors,
        aux_containers=aux_containers,
        affine_specs=affine_specs,
        default_affine_group_size=default_affine_group_size,
        allowed_raw_tensors=allowed_raw_tensors,
        ple_file=ple_file,
        require_ple=require_ple,
        allowed_read_roots=allowed_read_roots,
    )
    validate_manifest(manifest, out_dir)
    ref_shards: set[str] = set()
    for tspec in manifest.tensors.values():
        if tspec.shard is not None:
            ref_shards.add(tspec.shard)
        if tspec.groups is not None:
            for grp in tspec.groups:
                ref_shards.add(grp.shard)
    read_roots = tuple(allowed_read_roots) or (out_dir,)
    for sname in sorted(ref_shards):
        sp = check_read_path(out_dir / sname, read_roots, f"manifest shard {sname!r}")
        capture.read_safetensors_header(sp)

    stage_dir = Path(tempfile.mkdtemp(prefix=".manifest_stage_", dir=str(out_dir)))
    manifest_path = out_dir / "manifest.json"
    try:
        tmp_man = write_checkpoint_manifest(manifest, stage_dir)
        with tmp_man.open("rb") as fh:
            os.fsync(fh.fileno())
        parsed_staged = json.loads(
            tmp_man.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_json,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if parsed_staged != manifest_to_dict(manifest):
            raise ValueError("staged manifest.json round-trip payload mismatch")
        os.replace(tmp_man, manifest_path)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    validated = open_checkpoint(out_dir)
    return manifest_path, validated
