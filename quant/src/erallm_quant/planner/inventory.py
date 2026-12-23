"""Header-only model inventory and fail-closed tensor classifier for zero-profile planning."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from erallm_quant.capture.geometry import derive_ple_constants
from erallm_quant.capture.io import read_safetensors_header
from erallm_quant.config.guards import EXECUTABLE_ARCHITECTURES, _is_int, _req, check_read_path

from .payload import DTYPE_ITEMSIZE, TRELLIS_DIVISOR

_NON_ASSET_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".npz", ".npy", ".lock", ".tmp"}
)
_NON_ASSET_NAMES: frozenset[str] = frozenset({"model.safetensors.index.json"})

_MTP_PFX_RE = re.compile(r"^(?:(?:model\.)?language_model\.)?mtp\.(.+)$")
_ROOT_PFX_RE = re.compile(
    r"^(?:model\.language_model\.|language_model\.model\.|model\.|language_model\.|transformer\.)?(.+)$"
)
_LAYER_RE = re.compile(r"^(?:layers|h|blocks)\.(\d+)\.(.+)$")

_EMBED_EXACT = frozenset(
    {"embed_tokens.weight", "tok_embeddings.weight", "word_embeddings.weight", "wte.weight"}
)
_LM_HEAD_EXACT = frozenset({"lm_head.weight", "output.weight"})
_ROOT_AUX_RE = re.compile(r"^hyper_connection_mixer\.input_mix_weight_(?:down|up)\.weight$")
_ROOT_FIXED_EXACT = frozenset(
    {
        "norm.weight",
        "norm.bias",
        "final_layernorm.weight",
        "final_layernorm.bias",
        "ln_f.weight",
        "ln_f.bias",
        "hyper_connection_mixer.hc_norm.weight",
        "embed_tokens.bias",
        "lm_head.bias",
    }
)
_PLE_SHARD_RE = re.compile(r"^ple\.ple_embedding\.ngram_embedding(?:\.shard_(\d+))?\.weight$")
_EXPERTS_PACKED_RE = re.compile(
    r"^(?:mlp|block_sparse_moe)\.(?:experts\.(gate_up_proj|down_proj)|"
    r"switch_mlp\.(gate_proj|up_proj|down_proj))(?:\.weight)?$"
)
_EXPERTS_PER_ID_RE = re.compile(
    r"^(?:mlp|block_sparse_moe)\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)\.weight$"
)
_TRUNK_RE = re.compile(
    r"^(?:"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj|qkv_proj|q_a_proj|q_b_proj|"
    r"kv_a_proj_with_mqa|kv_b_proj|out_proj|c_attn|c_proj|indexer\.index_qk_proj)\.weight|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)\.weight|"
    r"mlp\.(?:shared_expert|shared_experts)\.(?:gate_proj|up_proj|down_proj|gate_up_proj)\.weight|"
    r"mlp\.(?:gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|fc1|fc2|c_fc|c_proj)\.weight"
    r")$"
)
_AUX_RE = re.compile(
    r"^(?:"
    r"(?:attn|mlp)_hyper_connection\.input_mix_weight_(?:down|up)\.weight|"
    r"linear_attn\.(?:in_proj_a|in_proj_b)\.weight|"
    r"ple\.(?:key_proj|value_proj)\.weight"
    r")$"
)
_FIXED_LAYER_RE = re.compile(
    r"^(?:"
    r"(?:input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
    r"post_feedforward_layernorm|ffn_norm|attention_norm|ln_1|ln_2)\.(?:weight|bias)|"
    r"(?:attn|mlp)_hyper_connection\.(?:hc_norm|block_inject_weight)\.weight|"
    r"self_attn\.(?:q_norm|k_norm|q_a_layernorm|kv_a_layernorm|"
    r"indexer\.q_layernorm|indexer\.k_layernorm)\.(?:weight|bias)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj|qkv_proj|q_a_proj|q_b_proj|"
    r"kv_a_proj_with_mqa|kv_b_proj|out_proj|c_attn|c_proj)\.bias|"
    r"linear_attn\.(?:conv1d\.(?:weight|bias)|norm\.(?:weight|bias)|A_log|dt_bias)|"
    r"ple\.(?:(?:norm_key|norm_query|norm_conv|conv1d)\.weight|"
    r"ple_embedding\.(?:layer_multipliers|ngram_heads_vocab_sizes|ngram_heads_offsets|"
    r"ngram_embedding\.weight_scale))|"
    r"(?:mlp|block_sparse_moe)\.(?:(?:gate|router|shared_expert_gate)\.(?:weight|bias)|"
    r"gate\.e_score_correction_bias)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj|gate_up_proj|fc1|fc2|c_fc|c_proj|"
    r"shared_expert\.(?:gate_proj|up_proj|down_proj))\.bias"
    r")$"
)
_MTP_ROOT_AUX_RE = re.compile(
    r"^(?:fc_embedding|fc_hidden|eh_proj|hyper_connection_mixer\.input_mix_weight_(?:down|up))\.weight$"
)
_MTP_ROOT_FIXED_RE = re.compile(
    r"^(?:(?:pre_fc_norm_embedding|pre_fc_norm_hidden|enorm|hnorm|"
    r"hyper_connection_mixer\.hc_norm|shared_head\.norm)\.(?:weight|bias)|"
    r"(?:fc_embedding|fc_hidden|eh_proj)\.bias)$"
)


@dataclass(frozen=True)
class TensorEntry:
    """Metadata for one classified model tensor (never stores weight data)."""

    name: str
    category: str
    layer_idx: int | None
    shape: tuple[int, ...]
    dtype: str
    subrole: str | None = None

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def shape_2d(self) -> tuple[int, int]:
        _req(len(self.shape) == 2, f"tensor {self.name!r} expected rank-2, got {self.shape}")
        return (self.shape[0], self.shape[1])


@dataclass(frozen=True)
class ExpertGroupSpec:
    """SwiGLU expert geometry for one MoE layer (or MTP layer)."""

    layer_idx: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    is_mtp: bool = False

    @property
    def trellis_divisible(self) -> bool:
        return (
            self.hidden_size % TRELLIS_DIVISOR == 0
            and self.intermediate_size % TRELLIS_DIVISOR == 0
        )


@dataclass(frozen=True)
class PleSpec:
    """PLE ngram embedding geometry."""

    total_rows: int
    padded_rows: int
    head_dim: int
    n_shards: int
    layer_idx: int | None = None


@dataclass(frozen=True)
class ModelInventory:
    """Header-only architecture and tensor inventory produced without loading weights."""

    model_id: str
    architecture: str
    n_layers: int
    hidden_size: int
    tie_word_embeddings: bool
    total_params: int
    asset_bytes: int
    n_exported_tensors: int
    embed: TensorEntry
    lm_head: TensorEntry | None
    ple: PleSpec | None
    trunk_by_layer: tuple[tuple[TensorEntry, ...], ...]
    aux_by_layer: tuple[tuple[TensorEntry, ...], ...]
    root_aux: tuple[TensorEntry, ...]
    experts_by_layer: tuple[ExpertGroupSpec | None, ...]
    mtp_experts: tuple[ExpertGroupSpec, ...]
    mtp_dense: tuple[TensorEntry, ...]
    fixed: tuple[TensorEntry, ...]
    executable: bool
    executable_reason: str | None
    inventory_sha256: str
    model_dir: str | None = None

    @property
    def has_experts(self) -> bool:
        return any(e is not None for e in self.experts_by_layer)

    @property
    def has_ple(self) -> bool:
        return self.ple is not None

    @property
    def has_aux(self) -> bool:
        return bool(self.root_aux) or any(bool(xs) for xs in self.aux_by_layer)

    @property
    def has_mtp_experts(self) -> bool:
        return bool(self.mtp_experts)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        allowed_read_roots: Iterable[str | Path] = (),
        model_id: str | None = None,
    ) -> ModelInventory:
        """Build inventory from `<model_dir>/config.json` and safetensors JSON headers only."""
        raw_dir = Path(model_dir).expanduser()
        roots = tuple(allowed_read_roots)
        resolved_dir = check_read_path(raw_dir, roots, "model_dir")
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"model_dir does not exist or is not a directory: {raw_dir}")
        eff_roots = roots or (resolved_dir,)

        cfg_path = check_read_path(raw_dir / "config.json", eff_roots, "model_dir/config.json")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing config.json in {raw_dir}")
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"config.json must be a JSON object, got {type(config).__name__}")

        tensor_specs = _read_all_safetensors_headers(raw_dir, eff_roots)
        asset_bytes = _sum_asset_file_bytes(resolved_dir)
        eff_id = model_id if model_id is not None else raw_dir.name
        return cls.from_header_specs(
            config,
            tensor_specs,
            model_id=eff_id,
            asset_bytes=asset_bytes,
            model_dir=str(resolved_dir),
        )

    @classmethod
    def from_header_specs(
        cls,
        config: Mapping[str, Any],
        tensor_specs: Mapping[str, tuple[tuple[int, ...], str]],
        *,
        model_id: str = "model",
        asset_bytes: int = 0,
        model_dir: str | None = None,
    ) -> ModelInventory:
        """Classify parsed `(shape, dtype)` header metadata into a canonical `ModelInventory`."""
        _req(isinstance(config, Mapping), "config must be a mapping")
        _req(
            _is_int(asset_bytes) and asset_bytes >= 0,
            f"asset_bytes must be int >= 0, got {asset_bytes!r}",
        )
        tc = config.get("text_config", config)
        _req(isinstance(tc, Mapping), "text_config must be a mapping")
        arch = str(config.get("model_type") or tc.get("model_type") or "").strip()
        _req(bool(arch), "config.json missing non-empty model_type")
        n_layers = tc.get("num_hidden_layers")
        hidden_size = tc.get("hidden_size")
        _req(_is_int(n_layers) and int(n_layers) >= 1, f"invalid num_hidden_layers={n_layers!r}")
        _req(
            _is_int(hidden_size) and int(hidden_size) >= 1,
            f"invalid hidden_size={hidden_size!r}",
        )
        nl = int(n_layers)
        hid = int(hidden_size)

        raw_tie = config.get("tie_word_embeddings")
        if raw_tie is None:
            raw_tie = tc.get("tie_word_embeddings")
        if raw_tie is not None:
            _req(isinstance(raw_tie, bool), f"tie_word_embeddings must be bool, got {raw_tie!r}")

        trunk_l: list[list[TensorEntry]] = [[] for _ in range(nl)]
        aux_l: list[list[TensorEntry]] = [[] for _ in range(nl)]
        root_aux: list[TensorEntry] = []
        mtp_dense: list[TensorEntry] = []
        fixed: list[TensorEntry] = []
        embed_entry: TensorEntry | None = None
        lm_head_entry: TensorEntry | None = None
        ple_shards: list[tuple[int | None, tuple[int, int], str]] = []
        expert_raw_by_layer: dict[int, list[tuple[str, tuple[int, ...], str]]] = {}
        mtp_expert_raw_by_layer: dict[int, list[tuple[str, tuple[int, ...], str]]] = {}
        all_classified: list[tuple[str, str, int | None, tuple[int, ...], str]] = []
        exported_tensor_count = 0

        for name in sorted(tensor_specs):
            raw_shape, dtype = tensor_specs[name]
            shape = _validate_shape_dtype(name, raw_shape, dtype)
            cat, l_idx, subrole, exp_info = _classify_tensor_name(name, shape, nl)
            if cat == "embed":
                _req(embed_entry is None, f"duplicate embed tensor: {name!r}")
                _req(len(shape) == 2, f"embed tensor {name!r} must be rank-2, got {shape}")
                embed_entry = TensorEntry(name, cat, None, shape, dtype)
                exported_tensor_count += 1
            elif cat == "lm_head":
                _req(lm_head_entry is None, f"duplicate lm_head tensor: {name!r}")
                _req(len(shape) == 2, f"lm_head tensor {name!r} must be rank-2, got {shape}")
                lm_head_entry = TensorEntry(name, cat, None, shape, dtype)
            elif cat == "ple":
                _req(len(shape) == 2, f"PLE tensor {name!r} must be rank-2, got {shape}")
                ple_shards.append((l_idx, (shape[0], shape[1]), dtype))
            elif cat == "trunk_l":
                assert l_idx is not None
                _req(len(shape) == 2, f"trunk tensor {name!r} must be rank-2, got {shape}")
                trunk_l[l_idx].append(TensorEntry(name, cat, l_idx, shape, dtype))
                exported_tensor_count += 1
            elif cat == "aux_l":
                assert l_idx is not None
                _req(len(shape) == 2, f"aux tensor {name!r} must be rank-2, got {shape}")
                aux_l[l_idx].append(TensorEntry(name, cat, l_idx, shape, dtype))
                exported_tensor_count += 1
            elif cat == "root_aux":
                _req(len(shape) == 2, f"root_aux tensor {name!r} must be rank-2, got {shape}")
                root_aux.append(TensorEntry(name, cat, None, shape, dtype))
                exported_tensor_count += 1
            elif cat == "experts_l":
                assert l_idx is not None and exp_info is not None
                expert_raw_by_layer.setdefault(l_idx, []).append((exp_info, shape, name))
            elif cat == "mtp_experts":
                assert l_idx is not None and exp_info is not None
                mtp_expert_raw_by_layer.setdefault(l_idx, []).append((exp_info, shape, name))
            elif cat == "mtp_dense":
                mtp_dense.append(TensorEntry(name, cat, l_idx, shape, dtype, subrole=subrole))
                exported_tensor_count += 1
            elif cat == "fixed":
                fixed.append(TensorEntry(name, cat, l_idx, shape, dtype))
                exported_tensor_count += 1
            else:
                raise ValueError(f"internal error: unhandled category {cat!r} for {name!r}")
            all_classified.append((name, cat, l_idx, shape, dtype))

        _req(embed_entry is not None, "model inventory missing required embed tensor")
        assert embed_entry is not None

        tied = lm_head_entry is None if raw_tie is None else bool(raw_tie)

        if tied:
            if lm_head_entry is not None:
                _req(
                    lm_head_entry.shape == embed_entry.shape,
                    f"tie_word_embeddings=True but embed shape {embed_entry.shape} != lm_head shape {lm_head_entry.shape}",
                )
            lm_head_eff: TensorEntry | None = None
        else:
            _req(
                lm_head_entry is not None,
                "tie_word_embeddings=False but lm_head tensor is missing from safetensors headers",
            )
            lm_head_eff = lm_head_entry
            exported_tensor_count += 1

        experts_by_layer_list: list[ExpertGroupSpec | None] = [None] * nl
        for l_idx, items in sorted(expert_raw_by_layer.items()):
            experts_by_layer_list[l_idx] = _build_expert_group(l_idx, items, is_mtp=False)
            exported_tensor_count += 3
        mtp_experts_list: list[ExpertGroupSpec] = []
        for l_idx, items in sorted(mtp_expert_raw_by_layer.items()):
            mtp_experts_list.append(_build_expert_group(l_idx, items, is_mtp=True))
            exported_tensor_count += 3

        ple_spec = _build_ple_spec(tc, ple_shards) if ple_shards else None

        # Total params per ADR-0004: all source safetensors params (PLE included), tied lm_head counted once.
        total_params = 0
        for _name, cat, _li, shape, _dt in all_classified:
            if tied and cat == "lm_head":
                continue
            total_params += math.prod(shape)
        _req(total_params > 0, "model inventory has 0 total parameters")

        executable, exec_reason = _check_executable(arch, experts_by_layer_list, mtp_experts_list)
        digest_payload = {
            "architecture": arch,
            "n_layers": nl,
            "hidden_size": hid,
            "tie_word_embeddings": tied,
            "total_params": total_params,
            "asset_bytes": int(asset_bytes),
            "ple": (
                {
                    "total_rows": ple_spec.total_rows,
                    "padded_rows": ple_spec.padded_rows,
                    "head_dim": ple_spec.head_dim,
                    "n_shards": ple_spec.n_shards,
                }
                if ple_spec is not None
                else None
            ),
            "tensors": [
                [name, cat, l_idx, list(shape), dtype]
                for name, cat, l_idx, shape, dtype in all_classified
            ],
        }
        inv_sha = hashlib.sha256(
            json.dumps(
                digest_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

        return cls(
            model_id=str(model_id),
            architecture=arch,
            n_layers=nl,
            hidden_size=hid,
            tie_word_embeddings=tied,
            total_params=total_params,
            asset_bytes=int(asset_bytes),
            n_exported_tensors=exported_tensor_count,
            embed=embed_entry,
            lm_head=lm_head_eff,
            ple=ple_spec,
            trunk_by_layer=tuple(tuple(xs) for xs in trunk_l),
            aux_by_layer=tuple(tuple(xs) for xs in aux_l),
            root_aux=tuple(root_aux),
            experts_by_layer=tuple(experts_by_layer_list),
            mtp_experts=tuple(mtp_experts_list),
            mtp_dense=tuple(mtp_dense),
            fixed=tuple(fixed),
            executable=executable,
            executable_reason=exec_reason,
            inventory_sha256=inv_sha,
            model_dir=model_dir,
        )


def _read_all_safetensors_headers(
    model_dir: Path,
    eff_roots: tuple[str | Path, ...],
) -> dict[str, tuple[tuple[int, ...], str]]:
    idx_path = model_dir / "model.safetensors.index.json"
    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    if idx_path.is_file():
        idx_real = check_read_path(idx_path, eff_roots, "model.safetensors.index.json")
        idx_obj = json.loads(idx_real.read_text(encoding="utf-8"))
        if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
            raise ValueError(f"invalid weight_map in {idx_real}")
        weight_map: dict[str, str] = {str(k): str(v) for k, v in idx_obj["weight_map"].items()}
        shards: dict[str, dict[str, Any]] = {}
        for shard_name in sorted(set(weight_map.values())):
            sp = Path(shard_name)
            if not shard_name or "\\" in shard_name or sp.is_absolute() or ".." in sp.parts:
                raise ValueError(f"safetensors shard path escapes model_dir: {shard_name!r}")
            shard_real = check_read_path(
                model_dir / sp, eff_roots, f"safetensors shard {shard_name!r}"
            )
            if not shard_real.is_file():
                raise FileNotFoundError(f"missing safetensors shard: {shard_real}")
            hdr, _ = read_safetensors_header(shard_real)
            shards[shard_name] = hdr
        for key, shard_name in sorted(weight_map.items()):
            hdr = shards[shard_name]
            if key not in hdr:
                raise KeyError(f"tensor {key!r} listed in index but missing from {shard_name!r}")
            meta = hdr[key]
            specs[key] = _extract_meta_shape_dtype(key, meta)
        return specs

    single = model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"neither {idx_path} nor {single} found")
    single_real = check_read_path(single, eff_roots, "model.safetensors")
    hdr, _ = read_safetensors_header(single_real)
    for key, meta in sorted(hdr.items()):
        specs[str(key)] = _extract_meta_shape_dtype(str(key), meta)
    return specs


def _extract_meta_shape_dtype(key: str, meta: Any) -> tuple[tuple[int, ...], str]:
    if not isinstance(meta, dict):
        raise ValueError(f"tensor {key!r}: invalid safetensors metadata {type(meta).__name__}")
    raw_shape = meta.get("shape")
    dtype = meta.get("dtype")
    if not isinstance(raw_shape, (list, tuple)) or not isinstance(dtype, str):
        raise ValueError(f"tensor {key!r}: invalid shape/dtype metadata {meta!r}")
    return _validate_shape_dtype(key, raw_shape, dtype), dtype


def _validate_shape_dtype(name: str, raw_shape: Iterable[Any], dtype: str) -> tuple[int, ...]:
    _req(
        isinstance(dtype, str) and dtype in DTYPE_ITEMSIZE,
        f"tensor {name!r}: unsupported safetensors dtype {dtype!r}",
    )
    dims: list[int] = []
    for dim in raw_shape:
        _req(
            _is_int(dim) and int(dim) >= 0,
            f"tensor {name!r}: invalid shape dimension {dim!r}",
        )
        dims.append(int(dim))
    return tuple(dims)


def _sum_asset_file_bytes(resolved_dir: Path) -> int:
    total = 0
    for child in sorted(resolved_dir.iterdir()):
        if child.name.startswith(".") or not child.is_file():
            continue
        if child.name in _NON_ASSET_NAMES or child.suffix.lower() in _NON_ASSET_SUFFIXES:
            continue
        total += int(child.stat().st_size)
    return total


def _classify_tensor_name(
    name: str,
    shape: tuple[int, ...],
    n_layers: int,
) -> tuple[str, int | None, str | None, str | None]:
    """Return `(category, layer_idx, subrole, expert_tag)` or raise ValueError fail-closed."""
    m_mtp = _MTP_PFX_RE.match(name)
    if m_mtp is not None:
        return _classify_mtp_tensor(name, m_mtp.group(1), shape)

    m_root = _ROOT_PFX_RE.match(name)
    rel = m_root.group(1) if m_root is not None else name
    m_layer = _LAYER_RE.match(rel)
    if m_layer is None:
        if rel in _EMBED_EXACT:
            return "embed", None, None, None
        if rel in _LM_HEAD_EXACT:
            return "lm_head", None, None, None
        if _ROOT_AUX_RE.match(rel):
            return "root_aux", None, None, None
        if rel in _ROOT_FIXED_EXACT:
            return "fixed", None, None, None
        raise ValueError(f"unclassified root weight tensor {name!r} (shape={shape})")

    l_idx = int(m_layer.group(1))
    l_rel = m_layer.group(2)
    _req(
        0 <= l_idx < n_layers,
        f"tensor {name!r}: layer_idx={l_idx} out of range [0, {n_layers})",
    )
    if _PLE_SHARD_RE.match(l_rel):
        return "ple", l_idx, None, None
    m_pk = _EXPERTS_PACKED_RE.match(l_rel)
    if m_pk is not None:
        tag = m_pk.group(1) or m_pk.group(2)
        return "experts_l", l_idx, None, f"packed:{tag}"
    m_id = _EXPERTS_PER_ID_RE.match(l_rel)
    if m_id is not None:
        return "experts_l", l_idx, None, f"id:{m_id.group(1)}:{m_id.group(2)}"
    if _TRUNK_RE.match(l_rel):
        return "trunk_l", l_idx, None, None
    if _AUX_RE.match(l_rel):
        return "aux_l", l_idx, None, None
    if _FIXED_LAYER_RE.match(l_rel):
        return "fixed", l_idx, None, None
    raise ValueError(f"unclassified layer weight tensor {name!r} (shape={shape})")


def _classify_mtp_tensor(
    full_name: str,
    rel: str,
    shape: tuple[int, ...],
) -> tuple[str, int | None, str | None, str | None]:
    m_layer = _LAYER_RE.match(rel)
    if m_layer is None:
        if _MTP_ROOT_AUX_RE.match(rel):
            return "mtp_dense", None, "affine", None
        if _MTP_ROOT_FIXED_RE.match(rel):
            return "mtp_dense", None, "raw", None
        raise ValueError(f"unclassified MTP root tensor {full_name!r} (shape={shape})")

    l_idx = int(m_layer.group(1))
    l_rel = m_layer.group(2)
    m_pk = _EXPERTS_PACKED_RE.match(l_rel)
    if m_pk is not None:
        tag = m_pk.group(1) or m_pk.group(2)
        return "mtp_experts", l_idx, None, f"packed:{tag}"
    m_id = _EXPERTS_PER_ID_RE.match(l_rel)
    if m_id is not None:
        return "mtp_experts", l_idx, None, f"id:{m_id.group(1)}:{m_id.group(2)}"
    if _TRUNK_RE.match(l_rel):
        return "mtp_dense", l_idx, "trellis-w15", None
    if _AUX_RE.match(l_rel):
        return "mtp_dense", l_idx, "affine", None
    if _FIXED_LAYER_RE.match(l_rel):
        return "mtp_dense", l_idx, "raw", None
    raise ValueError(f"unclassified MTP layer tensor {full_name!r} (shape={shape})")


def _build_expert_group(
    layer_idx: int,
    items: list[tuple[str, tuple[int, ...], str]],
    *,
    is_mtp: bool,
) -> ExpertGroupSpec:
    prefix = f"mtp.layers.{layer_idx}" if is_mtp else f"layers.{layer_idx}"
    packed: dict[str, tuple[int, ...]] = {}
    per_exp: dict[int, dict[str, tuple[int, ...]]] = {}
    for tag, shape, name in items:
        if tag.startswith("packed:"):
            kind = tag.split(":", 1)[1]
            _req(len(shape) == 3, f"{prefix}: packed expert {name!r} must be 3D, got {shape}")
            packed[kind] = shape
        else:
            _, eid_s, proj = tag.split(":", 2)
            _req(len(shape) == 2, f"{prefix}: expert {name!r} must be 2D, got {shape}")
            per_exp.setdefault(int(eid_s), {})[proj] = shape

    _req(
        not (packed and per_exp),
        f"{prefix}: mixed packed and per-expert tensors in the same layer",
    )
    if packed:
        if "gate_up_proj" in packed and "down_proj" in packed:
            eg, two_i, h = packed["gate_up_proj"]
            ed, hd, idim = packed["down_proj"]
            _req(
                eg == ed and two_i == 2 * idim and h == hd and eg > 0 and h > 0 and idim > 0,
                f"{prefix}: incompatible packed expert shapes gate_up={packed['gate_up_proj']} down={packed['down_proj']}",
            )
            return ExpertGroupSpec(layer_idx, eg, h, idim, is_mtp=is_mtp)
        if {"gate_proj", "up_proj", "down_proj"} <= set(packed):
            eg, ig, hg = packed["gate_proj"]
            eu, iu, hu = packed["up_proj"]
            ed, hd, idim = packed["down_proj"]
            _req(
                eg == eu == ed and ig == iu == idim and hg == hu == hd and eg > 0,
                f"{prefix}: incompatible switch_mlp expert shapes {packed}",
            )
            return ExpertGroupSpec(layer_idx, eg, hg, ig, is_mtp=is_mtp)
        raise ValueError(f"{prefix}: incomplete packed expert tensors {sorted(packed)}")

    eids = sorted(per_exp)
    _req(eids == list(range(len(eids))) and len(eids) > 0, f"{prefix}: non-contiguous expert IDs")
    h_ref: int | None = None
    i_ref: int | None = None
    for eid in eids:
        pmap = per_exp[eid]
        if "gate_up_proj" in pmap and "down_proj" in pmap:
            two_i, h = pmap["gate_up_proj"]
            hd, idim = pmap["down_proj"]
            _req(two_i == 2 * idim and h == hd, f"{prefix}.e{eid}: mismatched gate_up/down shapes")
        else:
            g_s = pmap.get("gate_proj") or pmap.get("w1")
            u_s = pmap.get("up_proj") or pmap.get("w3")
            d_s = pmap.get("down_proj") or pmap.get("w2")
            _req(
                g_s is not None and u_s is not None and d_s is not None,
                f"{prefix}.e{eid}: incomplete expert projections {sorted(pmap)}",
            )
            assert g_s is not None and u_s is not None and d_s is not None
            idim, h = g_s
            _req(
                u_s == (idim, h) and d_s == (h, idim),
                f"{prefix}.e{eid}: mismatched expert shapes gate={g_s} up={u_s} down={d_s}",
            )
        if h_ref is None:
            h_ref, i_ref = h, idim
        else:
            _req(
                h == h_ref and idim == i_ref,
                f"{prefix}.e{eid}: shape ({h}, {idim}) != layer expert shape ({h_ref}, {i_ref})",
            )
    assert h_ref is not None and i_ref is not None
    return ExpertGroupSpec(layer_idx, len(eids), h_ref, i_ref, is_mtp=is_mtp)


def _build_ple_spec(
    tc: Mapping[str, Any],
    shards: list[tuple[int | None, tuple[int, int], str]],
) -> PleSpec:
    head_dims = {s[1][1] for s in shards}
    _req(len(head_dims) == 1, f"PLE shards have inconsistent head_dim: {sorted(head_dims)}")
    head_dim = next(iter(head_dims))
    padded_rows = sum(s[1][0] for s in shards)
    layer_ids = {s[0] for s in shards if s[0] is not None}
    l_idx = next(iter(layer_ids)) if len(layer_ids) == 1 else None

    total_rows = padded_rows
    req_ple_keys = (
        "vocab_size",
        "ngram_size",
        "heads_per_ngram",
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "split_ngram_parts",
    )
    if all(_is_int(tc.get(k)) and int(tc[k]) > 0 for k in req_ple_keys):
        derived = derive_ple_constants(
            vocab_size=int(tc["vocab_size"]),
            ngram_size=int(tc["ngram_size"]),
            heads_per_ngram=int(tc["heads_per_ngram"]),
            ngram_vocab_size_base=int(tc["ngram_vocab_size_base"]),
            make_divisible_by=int(tc["make_ngram_vocab_size_divisible_by"]),
            split_ngram_parts=int(tc["split_ngram_parts"]),
            seed=int(tc.get("seed", 1234)),
        )
        if int(derived["padded_total_rows"]) == padded_rows:
            total_rows = int(derived["raw_total_rows"])
    return PleSpec(
        total_rows=total_rows,
        padded_rows=padded_rows,
        head_dim=head_dim,
        n_shards=len(shards),
        layer_idx=l_idx,
    )


def _check_executable(
    arch: str,
    experts_by_layer: list[ExpertGroupSpec | None],
    mtp_experts: list[ExpertGroupSpec],
) -> tuple[bool, str | None]:
    if arch not in EXECUTABLE_ARCHITECTURES:
        return (
            False,
            f"architecture {arch!r} is not supported by the end-to-end quantization/runtime path "
            f"(only {list(EXECUTABLE_ARCHITECTURES)} are executable)",
        )
    if not all(e is not None for e in experts_by_layer):
        return (
            False,
            f"architecture {arch!r} requires MoE experts on every decoder layer for execution",
        )
    for spec in (*[e for e in experts_by_layer if e is not None], *mtp_experts):
        if not spec.trellis_divisible:
            return (
                False,
                f"expert matrix dimensions (hidden_size={spec.hidden_size}, "
                f"intermediate_size={spec.intermediate_size}) are not divisible by {TRELLIS_DIVISOR}",
            )
    return True, None


__all__ = [
    "EXECUTABLE_ARCHITECTURES",
    "ExpertGroupSpec",
    "ModelInventory",
    "PleSpec",
    "TensorEntry",
]
