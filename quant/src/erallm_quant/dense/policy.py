"""Typed dense export policy (`DenseExportPolicy`) and unified matrix-emission helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from erallm_quant import capture
from erallm_quant.config.guards import (
    _ALL_PLE_ARM_BY_BITS,
    _DENSE_POLICY_FIELDS,
    _LEGACY_DENSE,
    VALID_EMBED_BITS,
    VALID_EMBED_CODECS,
    VALID_PLE_BITS,
    _is_int,
    _is_legacy_dense_policy,
    _req,
    _validate_dense_policy_fields,
)
from erallm_quant.config.types import DenseConfig
from erallm_quant.export import tensor_entry

from .quant_ops import quantize_matrix_stq_trellis
from .resume_io import _pack_affine_dict, _pack_stq_dict

PLE_ARM_BY_BITS: dict[int, str] = {b: _ALL_PLE_ARM_BY_BITS[b] for b in VALID_PLE_BITS}


@dataclass(frozen=True)
class DenseExportPolicy:
    """Typed codec, norm-convention, BF16-prefix, and PLE-bit policy for Stage B / export."""

    norm_convention: str = _LEGACY_DENSE.norm_convention
    trunk_codec: str = _LEGACY_DENSE.trunk_codec
    trunk_group_size: int = _LEGACY_DENSE.trunk_group_size
    lm_head_codec: str = _LEGACY_DENSE.lm_head_codec
    lm_head_group_size: int = _LEGACY_DENSE.lm_head_group_size
    bf16_prefix_layers: int = _LEGACY_DENSE.bf16_prefix_layers
    aux_codec: str = _LEGACY_DENSE.aux_codec
    aux_group_size: int = _LEGACY_DENSE.aux_group_size
    ple_bits: int | None = _LEGACY_DENSE.ple_bits
    trunk_codecs: tuple[str, ...] | None = None
    aux_codecs: tuple[str, ...] | None = None
    embed_codec: str = "affine"
    embed_bits: int = 8
    embed_group_size: int = 64

    def __post_init__(self) -> None:
        _validate_dense_policy_fields(self)
        _req(
            isinstance(self.embed_codec, str) and self.embed_codec in VALID_EMBED_CODECS,
            f"invalid embed_codec={self.embed_codec!r}",
        )
        _req(
            _is_int(self.embed_bits) and self.embed_bits in VALID_EMBED_BITS,
            f"invalid embed_bits={self.embed_bits!r} (expected one of {VALID_EMBED_BITS})",
        )
        _req(
            _is_int(self.embed_group_size) and self.embed_group_size > 0,
            f"invalid embed_group_size={self.embed_group_size!r} (must be positive int)",
        )

    def validate_runtime_embed(self, embed_bits: int) -> None:
        """Fail closed if policy embed codec, bit-width, or group_size conflicts with export runtime."""
        if self.embed_codec != "affine":
            raise ValueError(
                f"unsupported policy.embed_codec={self.embed_codec!r} for export runtime "
                "(only 'affine' embeddings are supported)"
            )
        if not _is_int(embed_bits) or int(embed_bits) != int(self.embed_bits):
            raise ValueError(
                f"embed_bits={embed_bits!r} conflicts with policy.embed_bits={self.embed_bits!r}"
            )
        if int(self.embed_group_size) != 64:
            raise ValueError(
                f"unsupported policy.embed_group_size={self.embed_group_size!r} for export "
                "runtime (CUDA/Metal affine embeddings require group_size=64)"
            )

    @property
    def norm_delta(self) -> bool:
        """True when stored RMSNorm weights are zero-centred HF `w` (runtime adds +1.0 in FP32)."""
        return self.norm_convention == "zero_centred"

    def layer_trunk_codec(self, layer_idx: int) -> str:
        idx = int(layer_idx)
        if idx < 0:
            raise IndexError(f"layer_idx must be >= 0, got {idx}")
        if self.trunk_codecs is not None:
            if idx >= len(self.trunk_codecs):
                raise IndexError(
                    f"layer_idx={idx} out of range for trunk_codecs len={len(self.trunk_codecs)}"
                )
            return self.trunk_codecs[idx]
        return "raw" if idx < self.bf16_prefix_layers else self.trunk_codec

    def layer_aux_codec(self, layer_idx: int) -> str:
        idx = int(layer_idx)
        if idx < 0:
            raise IndexError(f"layer_idx must be >= 0, got {idx}")
        if self.aux_codecs is not None:
            if idx >= len(self.aux_codecs):
                raise IndexError(
                    f"layer_idx={idx} out of range for aux_codecs len={len(self.aux_codecs)}"
                )
            return self.aux_codecs[idx]
        return "raw" if idx < self.bf16_prefix_layers else self.aux_codec

    def is_legacy_v1(self) -> bool:
        return _is_legacy_dense_policy(self)

    def _sig_of(self, payload: dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()[:20]

    def layer_policy_sig(self, layer_idx: int) -> str | None:
        if self.is_legacy_v1():
            return None
        return self._sig_of(
            {
                "norm_convention": self.norm_convention,
                "trunk_codec": self.layer_trunk_codec(layer_idx),
                "trunk_group_size": self.trunk_group_size,
                "aux_codec": self.layer_aux_codec(layer_idx),
                "aux_group_size": self.aux_group_size,
            }
        )

    def root_policy_sig(self) -> str | None:
        if self.is_legacy_v1():
            return None
        payload: dict[str, Any] = {
            "norm_convention": self.norm_convention,
            "lm_head_codec": self.lm_head_codec,
            "lm_head_group_size": self.lm_head_group_size,
            "aux_codec": self.aux_codec,
            "aux_group_size": self.aux_group_size,
        }
        if self.embed_codec != "affine" or self.embed_bits != 8 or self.embed_group_size != 64:
            payload["embed_codec"] = self.embed_codec
            payload["embed_bits"] = int(self.embed_bits)
            if self.embed_group_size != 64:
                payload["embed_group_size"] = int(self.embed_group_size)
        return self._sig_of(payload)

    def mtp_policy_sig(self) -> str | None:
        if self.norm_convention == "plus_one_bf16":
            return None
        return self._sig_of({"norm_convention": self.norm_convention})

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in _DENSE_POLICY_FIELDS}
        if self.trunk_codecs is not None:
            d["trunk_codecs"] = list(self.trunk_codecs)
        if self.aux_codecs is not None:
            d["aux_codecs"] = list(self.aux_codecs)
        if self.embed_codec != "affine" or self.embed_bits != 8 or self.embed_group_size != 64:
            d["embed_codec"] = self.embed_codec
            d["embed_bits"] = int(self.embed_bits)
            if self.embed_group_size != 64:
                d["embed_group_size"] = int(self.embed_group_size)
        return d

    @classmethod
    def from_dense_config(cls, d_cfg: DenseConfig) -> DenseExportPolicy:
        return cls(
            norm_convention=str(d_cfg.norm_convention),
            trunk_codec=str(d_cfg.trunk_codec),
            trunk_group_size=int(d_cfg.trunk_group_size),
            lm_head_codec=str(d_cfg.lm_head_codec),
            lm_head_group_size=int(d_cfg.lm_head_group_size),
            bf16_prefix_layers=int(d_cfg.bf16_prefix_layers),
            aux_codec=str(d_cfg.aux_codec),
            aux_group_size=int(d_cfg.aux_group_size),
            ple_bits=(int(d_cfg.ple_bits) if d_cfg.ple_bits is not None else None),
            trunk_codecs=getattr(d_cfg, "trunk_codecs", None),
            aux_codecs=getattr(d_cfg, "aux_codecs", None),
            embed_codec="affine",
            embed_bits=int(d_cfg.embed_bits),
        )

    @classmethod
    def from_recipe_config(cls, cfg: Any) -> DenseExportPolicy:
        """Resolve `DenseExportPolicy` from a `RecipeConfig` (v1, v2, or v3 planner)."""
        d_cfg = cfg.dense
        pl = getattr(cfg, "planner", None)
        return cls(
            norm_convention=str(d_cfg.norm_convention),
            trunk_codec=str(d_cfg.trunk_codec),
            trunk_group_size=int(d_cfg.trunk_group_size),
            lm_head_codec=str(
                d_cfg.lm_head_codec if pl is None or pl.lm_head_codec is None else pl.lm_head_codec
            ),
            lm_head_group_size=int(d_cfg.lm_head_group_size),
            bf16_prefix_layers=int(d_cfg.bf16_prefix_layers),
            aux_codec=str(d_cfg.aux_codec),
            aux_group_size=int(d_cfg.aux_group_size),
            ple_bits=(
                int(pl.ple_bits)
                if (pl is not None and pl.ple_bits is not None)
                else (int(d_cfg.ple_bits) if d_cfg.ple_bits is not None else None)
            ),
            trunk_codecs=(
                d_cfg.trunk_codecs
                if d_cfg.trunk_codecs is not None
                else (pl.trunk_codecs if pl is not None else None)
            ),
            aux_codecs=(
                d_cfg.aux_codecs
                if d_cfg.aux_codecs is not None
                else (pl.aux_codecs if pl is not None else None)
            ),
            embed_codec=str(
                pl.embed_codec if (pl is not None and pl.embed_codec is not None) else "affine"
            ),
            embed_bits=(
                int(pl.embed_bits)
                if (pl is not None and pl.embed_bits is not None)
                else int(d_cfg.embed_bits)
            ),
            embed_group_size=(
                int(pl.embed_group_size)
                if (pl is not None and pl.embed_group_size is not None)
                else 64
            ),
        )


DEFAULT_LEGACY_POLICY = DenseExportPolicy()


def ple_arm_for_bits(ple_bits: int) -> str:
    if not _is_int(ple_bits) or ple_bits not in PLE_ARM_BY_BITS:
        raise ValueError(
            f"unsupported ple_bits={ple_bits!r}; expected one of {sorted(PLE_ARM_BY_BITS)}"
        )
    return PLE_ARM_BY_BITS[ple_bits]


def emit_aux_matrix(
    tensors: dict[str, tuple[str, list[int], bytes]],
    base: str,
    w_u16: np.ndarray,
    *,
    codec: str,
    gs: int,
    affine_gptq: bool = False,
    H_orig: Any | None = None,
    torch_mod: Any | None = None,
    device: Any | None = None,
    dec_aff_dev: Callable[[dict[str, Any], int, int], Any] | None = None,
    gptq_ratios: dict[str, float] | None = None,
    ratio_key: str | None = None,
) -> Any | None:
    """Emit an aux matrix as either raw BF16 or 8-bit affine (RTN or GPTQ) and optionally decode to device."""
    if codec == "raw":
        w_c = np.ascontiguousarray(w_u16, dtype="<u2")
        tensors[f"{base}.weight"] = tensor_entry(w_c, "BF16")
        if torch_mod is not None and device is not None and dec_aff_dev is not None:
            return capture._u16_to_bf16_tensor(w_c, torch_mod, device)
        return None
    if codec != "affine":
        raise ValueError(f"{base}: unsupported aux codec {codec!r}")
    pack = _pack_affine_dict(
        tensors,
        base,
        w_u16,
        bits=8,
        gs=gs,
        H_orig=(H_orig if affine_gptq else None),
        torch_mod=torch_mod,
        device=device,
    )
    if gptq_ratios is not None and ratio_key is not None and "gptq_h_ratio" in pack:
        gptq_ratios[ratio_key] = float(pack["gptq_h_ratio"])
    if dec_aff_dev is not None:
        return dec_aff_dev(pack, 8, gs)
    return None


def emit_trunk_matrix(
    tensors: dict[str, tuple[str, list[int], bytes]],
    tbase: str,
    diag_key: str,
    w_u16: np.ndarray,
    *,
    codec: str,
    gs: int,
    qz_k6: Any,
    torch_mod: Any,
    device: Any,
    H_orig: Any | None = None,
    out_fisher: Any | None = None,
    col_chunk: int | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    polish_scales: bool = False,
    affine_gptq: bool = False,
    dec_stq_dev: Callable[[dict[str, Any]], Any] | None = None,
    dec_aff_dev: Callable[[dict[str, Any], int, int], Any] | None = None,
    sqnrs: dict[str, float] | None = None,
    cs_summary: dict[str, Any] | None = None,
    polish_summary: dict[str, Any] | None = None,
    gptq_ratios: dict[str, float] | None = None,
    return_dev: bool = False,
) -> tuple[Any | None, dict[str, Any]]:
    """Emit a trunk or `lm_head` matrix as `trellis-w15`, `affine` (8-bit), or `raw` BF16."""
    if codec == "raw":
        w_c = np.ascontiguousarray(w_u16, dtype="<u2")
        tensors[f"{tbase}.weight"] = tensor_entry(w_c, "BF16")
        dev_w = capture._u16_to_bf16_tensor(w_c, torch_mod, device) if return_dev else None
        return dev_w, {"codec": "raw", "sqnr_db": None}
    if codec == "affine":
        pack = _pack_affine_dict(
            tensors,
            tbase,
            w_u16,
            bits=8,
            gs=gs,
            H_orig=(H_orig if affine_gptq else None),
            torch_mod=torch_mod,
            device=device,
        )
        if gptq_ratios is not None and "gptq_h_ratio" in pack:
            gptq_ratios[diag_key] = float(pack["gptq_h_ratio"])
        dev_w = dec_aff_dev(pack, 8, gs) if (return_dev and dec_aff_dev is not None) else None
        return dev_w, {"codec": "affine", "sqnr_db": None, "gptq_h_ratio": pack.get("gptq_h_ratio")}
    if codec != "trellis-w15":
        raise ValueError(f"{tbase}: unsupported trunk codec {codec!r}")
    q_kwargs: dict[str, Any] = {
        "H_orig": H_orig,
        "out_fisher": out_fisher,
        "cs_eps": cs_eps,
        "cs_mode": cs_mode,
        "cs_max_block_rms": cs_max_block_rms,
        "polish_scales": polish_scales,
    }
    if col_chunk is not None:
        q_kwargs["col_chunk"] = col_chunk
    q = quantize_matrix_stq_trellis(w_u16, tbase, qz_k6, torch_mod, device, **q_kwargs)
    _pack_stq_dict(tensors, tbase, q)
    if sqnrs is not None:
        sqnrs[diag_key] = q["sqnr_db"]
    if cs_summary is not None and q.get("cs_stats") is not None:
        cs_summary[diag_key] = q["cs_stats"]
    if polish_summary is not None and q.get("polish_stats") is not None:
        polish_summary[diag_key] = q["polish_stats"]
    dev_w = dec_stq_dev(q) if (return_dev and dec_stq_dev is not None) else None
    return dev_w, q


__all__ = [
    "DEFAULT_LEGACY_POLICY",
    "PLE_ARM_BY_BITS",
    "DenseExportPolicy",
    "emit_aux_matrix",
    "emit_trunk_matrix",
    "ple_arm_for_bits",
]
