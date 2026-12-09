"""Qwen4-35B-A3B geometry constants, BF16 u16 helpers, config validation, and PLE indexers."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant.config import check_read_path

MODEL_TYPE = "qwen4_moe"
TEXT_MODEL_TYPE = "qwen4_moe_text"
N_LAYERS = 40
FULL_ATTN_INTERVAL = 4
HID = 2048
HC = 4
HC_HID = HID * HC  # 8192
HC_LOWRANK = 256
MOE_INTER = 512
SHARED_INTER = 512
N_EXP = 256
TOPK = 8
RMS_EPS = 1e-6
OUTPUT_GATE_TYPE = "sigmoid"

GDN_NK = 16
GDN_NV = 32
GDN_DK = 128
GDN_DV = 128
GDN_CONV_K = 4
GDN_KEY_DIM = GDN_NK * GDN_DK  # 2048
GDN_VAL_DIM = GDN_NV * GDN_DV  # 4096
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VAL_DIM  # 8192

QSA_NQ = 16
QSA_NKV = 2
QSA_HD = 256
QSA_INDEXER_NH = 4
QSA_INDEXER_NKV = 1
QSA_INDEXER_HD = 128
QSA_INDEXER_CR = 4
QSA_BUDGET = 2048
PARTIAL_ROTARY = 0.25
ROT_DIM = int(QSA_HD * PARTIAL_ROTARY)  # 64
ROPE_THETA = 10_000_000.0
MAX_POS = 1_048_576

VOCAB = 248_320
EOS_TEXT_ID = 248_044
EOS_GEN_IDS = (248_046, 248_044)

PLE_LAYER_IDS = (2,)  # 1-indexed -> 0-indexed layer 1
PLE_LAYER_IDX = 1
PLE_EMBED_DIM = 2048
PLE_CONV_K = 4
PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_HEADS = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM  # 16
PLE_ROW_DIM = PLE_EMBED_DIM // PLE_HEADS  # 128
PLE_VOCAB_BASE = 10_000_000
PLE_VOCAB_DIV = 512
PLE_N_SHARDS = 128
PLE_SHARD_ROWS = 1_250_028
PLE_TOTAL_ROWS = PLE_N_SHARDS * PLE_SHARD_ROWS  # 160,003,584
PLE_SEED = 1234

LAYER_TYPES: tuple[str, ...] = tuple(
    "full_attention" if (i + 1) % FULL_ATTN_INTERVAL == 0 else "linear_attention"
    for i in range(N_LAYERS)
)

Q4_35B_CFG: dict[str, Any] = {
    "model_type": TEXT_MODEL_TYPE,
    "num_hidden_layers": N_LAYERS,
    "full_attention_interval": FULL_ATTN_INTERVAL,
    "layer_types": list(LAYER_TYPES),
    "hidden_size": HID,
    "hc_count": HC,
    "hc_lowrank": HC_LOWRANK,
    "moe_intermediate_size": MOE_INTER,
    "shared_expert_intermediate_size": SHARED_INTER,
    "num_experts": N_EXP,
    "num_experts_per_tok": TOPK,
    "norm_topk_prob": True,
    "rms_norm_eps": RMS_EPS,
    "output_gate_type": OUTPUT_GATE_TYPE,
    "linear_num_key_heads": GDN_NK,
    "linear_num_value_heads": GDN_NV,
    "linear_key_head_dim": GDN_DK,
    "linear_value_head_dim": GDN_DV,
    "linear_conv_kernel_dim": GDN_CONV_K,
    "num_attention_heads": QSA_NQ,
    "num_key_value_heads": QSA_NKV,
    "head_dim": QSA_HD,
    "indexer_n_heads": QSA_INDEXER_NH,
    "indexer_kv_heads": QSA_INDEXER_NKV,
    "indexer_head_dim": QSA_INDEXER_HD,
    "indexer_compress_ratio": QSA_INDEXER_CR,
    "indexer_budget": QSA_BUDGET,
    "partial_rotary_factor": PARTIAL_ROTARY,
    "max_position_embeddings": MAX_POS,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": PARTIAL_ROTARY,
        "rope_theta": ROPE_THETA,
        "rope_type": "default",
    },
    "ple_layer_ids": list(PLE_LAYER_IDS),
    "ple_embed_dim": PLE_EMBED_DIM,
    "ple_conv_kernel_size": PLE_CONV_K,
    "ngram_size": PLE_NGRAM_SIZE,
    "heads_per_ngram": PLE_HEADS_PER_NGRAM,
    "ngram_vocab_size_base": PLE_VOCAB_BASE,
    "make_ngram_vocab_size_divisible_by": PLE_VOCAB_DIV,
    "split_ngram_parts": PLE_N_SHARDS,
    "seed": PLE_SEED,
    "vocab_size": VOCAB,
    "bos_token_id": EOS_TEXT_ID,
    "eos_token_id": EOS_TEXT_ID,
    "tie_word_embeddings": False,
}

# Single source of truth for required `architecture.topology` keys shared by
# `validate_text_config`, `seq/state.py`, and `export/verify.py`.
REQUIRED_TOPOLOGY_KEYS: frozenset[str] = frozenset(
    {
        "layer_types",
        "hc_count",
        "hc_lowrank",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "rms_norm_eps",
        "output_gate_type",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rope_parameters",
        "vocab_size",
        "ple_layer_ids",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "ngram_size",
        "heads_per_ngram",
    }
)
REQUIRED_PLE_TOPOLOGY_KEYS: frozenset[str] = frozenset(
    {
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "split_ngram_parts",
    }
)
QWEN4_INDEXER_TOPOLOGY_KEYS: frozenset[str] = frozenset(
    {
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
    }
)


def validate_required_topology_keys(
    topology: Mapping[str, Any],
    *,
    require_ple_eos_key: str | None = "ple_eos_token_id",
    extra_keys: Iterable[str] = (),
    context: str = "architecture.topology",
) -> None:
    """Fail closed if any required topology key (base, PLE, or extra) is missing or None."""
    if not isinstance(topology, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(topology).__name__}")
    required = set(REQUIRED_TOPOLOGY_KEYS) | set(extra_keys)
    ple_lids = topology.get("ple_layer_ids")
    if ple_lids:
        required |= set(REQUIRED_PLE_TOPOLOGY_KEYS)
        if require_ple_eos_key is not None:
            required.add(require_ple_eos_key)
    missing = sorted(k for k in required if k not in topology or topology[k] is None)
    if missing:
        raise ValueError(f"{context} missing required key(s): {missing}")


@dataclass(frozen=True)
class LayerMoeInputs:
    layer_idx: int
    x_moe: Any
    r_idx: list[np.ndarray]
    r_w: list[np.ndarray]
    token_counts: np.ndarray
    n_tokens: int


# =============================================================================
# 2. BF16 Helpers & Text Config Validation
# =============================================================================
def _require_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be a positive int, got {val!r} ({type(val).__name__})")
    iv = int(val)
    if iv <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return iv


def bf16_u16_all_finite(arr: np.ndarray, chunk_elems: int = 1 << 26) -> bool:
    step = _require_positive_int(chunk_elems, "chunk_elems")
    flat = np.asarray(arr, dtype=np.uint16).reshape(-1)
    for i in range(0, flat.size, step):
        if ((flat[i : i + step] & np.uint16(0x7F80)) == np.uint16(0x7F80)).any():
            return False
    return True


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f.view(np.uint32)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    out = rounded.astype(np.uint16)
    if nan_mask.any():
        out = np.where(nan_mask, np.uint16(0x7FC0), out)
    return out


def validate_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract and validate `text_config` from full `config.json` or `text_config` dict."""
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a JSON object, got {type(cfg).__name__}")
    tc = cfg.get("text_config", cfg)
    if not isinstance(tc, dict):
        raise ValueError(f"text_config must be a JSON object, got {type(tc).__name__}")
    validate_required_topology_keys(
        tc,
        require_ple_eos_key="eos_token_id",
        context="text_config",
    )
    expected_pairs = (
        ("num_hidden_layers", N_LAYERS),
        ("hidden_size", HID),
        ("hc_count", HC),
        ("hc_lowrank", HC_LOWRANK),
        ("moe_intermediate_size", MOE_INTER),
        ("shared_expert_intermediate_size", SHARED_INTER),
        ("num_experts", N_EXP),
        ("num_experts_per_tok", TOPK),
        ("linear_num_key_heads", GDN_NK),
        ("linear_num_value_heads", GDN_NV),
        ("linear_key_head_dim", GDN_DK),
        ("linear_value_head_dim", GDN_DV),
        ("linear_conv_kernel_dim", GDN_CONV_K),
        ("num_attention_heads", QSA_NQ),
        ("num_key_value_heads", QSA_NKV),
        ("head_dim", QSA_HD),
        ("indexer_budget", QSA_BUDGET),
        ("ple_embed_dim", PLE_EMBED_DIM),
        ("ple_conv_kernel_size", PLE_CONV_K),
        ("ngram_size", PLE_NGRAM_SIZE),
        ("heads_per_ngram", PLE_HEADS_PER_NGRAM),
        ("ngram_vocab_size_base", PLE_VOCAB_BASE),
        ("make_ngram_vocab_size_divisible_by", PLE_VOCAB_DIV),
        ("split_ngram_parts", PLE_N_SHARDS),
        ("vocab_size", VOCAB),
    )
    for k, want in expected_pairs:
        got = tc.get(k)
        if got != want:
            raise ValueError(f"config mismatch on {k}: got {got!r}, expected {want!r}")
    if list(tc.get("ple_layer_ids", [])) != list(PLE_LAYER_IDS):
        raise ValueError(
            f"ple_layer_ids mismatch: {tc.get('ple_layer_ids')} != {list(PLE_LAYER_IDS)}"
        )
    if tc.get("output_gate_type") != OUTPUT_GATE_TYPE:
        raise ValueError(
            f"output_gate_type mismatch: {tc.get('output_gate_type')!r} != {OUTPUT_GATE_TYPE!r}"
        )
    if len(tc.get("layer_types", [])) != N_LAYERS:
        raise ValueError(
            f"layer_types length mismatch: {len(tc.get('layer_types', []))} != {N_LAYERS}"
        )
    return tc


def validate_model_config(
    model_dir: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Read and validate `<model_dir>/config.json` (enforcing read roots and symlink containment)."""
    mdir = Path(model_dir).expanduser()
    resolved_dir = check_read_path(mdir, allowed_read_roots, "model_dir")
    cfg_path = check_read_path(
        mdir / "config.json",
        allowed_read_roots if tuple(allowed_read_roots) else (resolved_dir,),
        "model_dir/config.json",
    )
    return validate_text_config(json.loads(cfg_path.read_text(encoding="utf-8")))


# =============================================================================
# 3. Pure-NumPy PLE Hash Indexer Helpers
# =============================================================================
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor != 0 for divisor in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def derive_ple_constants(
    vocab_size: int = VOCAB,
    ngram_size: int = PLE_NGRAM_SIZE,
    heads_per_ngram: int = PLE_HEADS_PER_NGRAM,
    ngram_vocab_size_base: int = PLE_VOCAB_BASE,
    make_divisible_by: int = PLE_VOCAB_DIV,
    split_ngram_parts: int = PLE_N_SHARDS,
    seed: int = PLE_SEED,
    ple_layer_index: int = 0,
) -> dict[str, Any]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)

    ngram_heads = (ngram_size - 1) * heads_per_ngram
    head_vocab_sizes = []
    head_offsets = []
    total_vocab = 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = _find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        head_vocab_sizes.append(size)
        head_offsets.append(total_vocab)
        total_vocab += size

    padded_vocab = math.ceil(total_vocab / make_divisible_by) * make_divisible_by
    if padded_vocab % split_ngram_parts != 0:
        raise ValueError(
            f"padded_vocab {padded_vocab} not divisible by split_ngram_parts {split_ngram_parts}"
        )
    shard_rows = padded_vocab // split_ngram_parts
    return {
        "layer_multipliers": np.asarray(multipliers, dtype=np.int64),
        "ngram_heads_vocab_sizes": np.asarray(head_vocab_sizes, dtype=np.int64),
        "ngram_heads_offsets": np.asarray(head_offsets, dtype=np.int64),
        "raw_total_rows": total_vocab,
        "padded_total_rows": padded_vocab,
        "split_ngram_parts": split_ngram_parts,
        "shard_rows": shard_rows,
    }


def _strict_u32_eos(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 0xFFFFFFFF):
        raise ValueError(f"{label} must be a strict u32 int, got {val!r}")
    return int(val)


def resolve_ple_eos_token_id(cfg: Mapping[str, Any], *, required: bool) -> int | None:
    """Single source of the PLE row-hash EOS id, shared by capture, manifest export, and reload.

    `ple_eos_token_id` must be a strict u32 int. The text-config `eos_token_id` may be an int or a
    non-empty list, whose first entry is used (production capture convention). If both are present
    they must agree; a conflict fails closed instead of silently picking one.
    """
    ple_raw = cfg.get("ple_eos_token_id")
    text_raw = cfg.get("eos_token_id")
    ple_id = None if ple_raw is None else _strict_u32_eos(ple_raw, "ple_eos_token_id")
    text_id: int | None = None
    if text_raw is not None:
        if isinstance(text_raw, (list, tuple)):
            if not text_raw:
                raise ValueError("text_config eos_token_id list must not be empty")
            text_raw = text_raw[0]
        text_id = _strict_u32_eos(text_raw, "text_config eos_token_id")
    if ple_id is not None and text_id is not None and ple_id != text_id:
        raise ValueError(
            f"conflicting PLE EOS ids: ple_eos_token_id={ple_id} != text_config eos_token_id={text_id}"
        )
    resolved = ple_id if ple_id is not None else text_id
    if resolved is None and required:
        raise ValueError("missing PLE EOS id: need ple_eos_token_id or text_config eos_token_id")
    return resolved


def _shift_right_ignore_eos_np(token_ids: np.ndarray, shift: int, eos_token_id: int) -> np.ndarray:
    if shift == 0:
        return token_ids
    bsz, seq_len = token_ids.shape
    positions = np.arange(seq_len, dtype=np.int64)
    eos_pos = np.where(token_ids == eos_token_id, positions[None, :], -1)
    prev_eos_incl = np.maximum.accumulate(eos_pos, axis=1)
    prev_eos = np.concatenate(
        [np.full((bsz, 1), -1, dtype=np.int64), prev_eos_incl[:, :-1]], axis=1
    )
    seg_start = prev_eos + 1
    pos_in_seg = positions[None, :] - seg_start
    src_pos = positions - shift
    gather_pos = np.broadcast_to(np.maximum(src_pos, 0)[None, :], (bsz, seq_len))
    shifted = np.take_along_axis(token_ids, gather_pos, axis=1)
    valid = (pos_in_seg >= shift) & (src_pos[None, :] >= 0)
    return np.where(valid, shifted, eos_token_id)


def compute_ple_row_indices(
    token_ids_2d: np.ndarray,
    layer_multipliers: np.ndarray,
    head_vocab_sizes: np.ndarray,
    head_offsets: np.ndarray,
    eos_token_id: int = EOS_TEXT_ID,
    ngram_size: int = PLE_NGRAM_SIZE,
    heads_per_ngram: int = PLE_HEADS_PER_NGRAM,
) -> np.ndarray:
    ids = np.asarray(token_ids_2d, dtype=np.int64)
    if ids.ndim != 2:
        raise ValueError(f"Expected 2-D token_ids, got shape {ids.shape}")
    bsz, seq_len = ids.shape
    ctx_len = ngram_size - 1
    prev_ctx = np.full((bsz, ctx_len), eos_token_id, dtype=np.int64)
    hist = np.concatenate([prev_ctx, ids], axis=1)
    shifted = [_shift_right_ignore_eos_np(hist, sh, eos_token_id) for sh in range(ngram_size)]

    mults = np.asarray(layer_multipliers, dtype=np.int64)
    vsizes = np.asarray(head_vocab_sizes, dtype=np.int64)
    offs = np.asarray(head_offsets, dtype=np.int64)

    blocks = []
    for ng in range(2, ngram_size + 1):
        s_idx = (ng - 2) * heads_per_ngram
        e_idx = s_idx + heads_per_ngram
        mixed = shifted[0] * mults[0]
        for pos in range(1, ng):
            mixed = np.bitwise_xor(mixed, shifted[pos] * mults[pos])
        rem = np.remainder(mixed[:, :, None], vsizes[s_idx:e_idx][None, None, :])
        blocks.append(rem + offs[s_idx:e_idx][None, None, :])
    return np.concatenate(blocks, axis=-1)[:, -seq_len:, :]


def row_to_shard_and_local(
    row_ids: np.ndarray,
    shard_rows: int = PLE_SHARD_ROWS,
    n_shards: int = PLE_N_SHARDS,
) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(row_ids, dtype=np.int64)
    total = int(shard_rows) * int(n_shards)
    if r.size and (int(r.min()) < 0 or int(r.max()) >= total):
        raise IndexError(f"PLE row_ids out of range [0, {total}): min={r.min()}, max={r.max()}")
    return r // int(shard_rows), r % int(shard_rows)
