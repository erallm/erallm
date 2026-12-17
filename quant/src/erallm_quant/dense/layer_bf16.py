"""Stage B BF16-path main layer export (re-exports root & MTP helpers from `root_mtp`)."""

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture
from erallm_quant.export import (
    atomic_write_json,
    tensor_entry,
    write_safetensors_atomic,
)

from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy, emit_aux_matrix, emit_trunk_matrix
from .resume_io import (
    _is_stage_b_layer_valid,
    _maybe_fold_norm,
    _read_source_bf16_u16,
    _stage_b_fisher_digest,
    _write_stage_b_sidecar,
)
from .root_mtp import _export_mtp_stage_b, _export_root_stage_b
from .stage_a import CALIB_SELECTOR_VERSION, _perm_sha256

__all__ = [
    "_export_mtp_stage_b",
    "_export_root_stage_b",
    "_export_single_main_layer_stage_b",
]


def _export_single_main_layer_stage_b(
    layer_idx: int,
    reader: capture.ShardedSafetensorsReader,
    cfg: dict[str, Any],
    perm_l: np.ndarray,
    qz_k6: Any,
    torch_mod: Any,
    device: Any,
    hess: dict[str, Any] | None,
    stage_b_dir: Path,
    source_norms_already_folded: bool = False,
    want_calibrated: bool | None = None,
    want_calib_seqs: int | None = None,
    dense_fisher: dict[str, Any] | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    polish_scales: bool = False,
    calib_selector: str = CALIB_SELECTOR_VERSION,
    calib_digest: str | None = None,
    *,
    bf16_sig: str | None = None,
    codec_sig: str | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
) -> dict[str, Any]:
    """Quantize and stage all non-routed-expert tensors for main layer `layer_idx` (BF16-path mode)."""
    out_st = stage_b_dir / f"dense_L{layer_idx:02d}.safetensors"
    out_mk = stage_b_dir / f"done_L{layer_idx:02d}.json"
    sidecar_p = stage_b_dir / f".resume_stage_b_L{layer_idx:02d}.json"
    perm_sha = _perm_sha256(perm_l)
    eff_want_cal = want_calibrated if want_calibrated is not None else (hess is not None)
    fisher_digest = _stage_b_fisher_digest(dense_fisher, layer_idx=layer_idx)
    use_cs_svh = fisher_digest is not None
    cached = _is_stage_b_layer_valid(
        stage_b_dir,
        layer_idx,
        perm_sha,
        source_norms_already_folded,
        want_calibrated=eff_want_cal,
        want_calib_seqs=(want_calib_seqs if eff_want_cal else None),
        want_calib_selector=calib_selector,
        want_cs_svh=use_cs_svh,
        want_calib_digest=(calib_digest if eff_want_cal else None),
        want_fisher_digest=fisher_digest,
        want_cs_eps=(cs_eps if use_cs_svh else None),
        want_sequential_quant_path=False,
        want_affine_gptq=False,
        want_polish_scales=bool(polish_scales),
        want_cs_mode=(cs_mode if use_cs_svh else None),
        want_cs_max_block_rms=(cs_max_block_rms if use_cs_svh else None),
        want_bf16_sig=bf16_sig,
        want_codec_sig=codec_sig,
    )
    if cached is not None:
        return cached
    sidecar_p.unlink(missing_ok=True)

    def _f_for(rel_key: str, *, optional: bool = False) -> Any | None:
        if dense_fisher is None:
            return None
        full_k = f"L{layer_idx:02d}.{rel_key}"
        if full_k in dense_fisher:
            return dense_fisher[full_k]
        if optional:
            return None
        raise KeyError(f"dense_fisher missing required CS key {full_k!r}")

    t0 = time.perf_counter()
    is_linear = cfg["layer_types"][layer_idx] == "linear_attention"
    has_ple = (layer_idx + 1) in cfg.get("ple_layer_ids", [])
    spfx = f"model.language_model.layers.{layer_idx}."
    tpfx = f"language_model.model.layers.{layer_idx}."
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    sqnrs: dict[str, float] = {}
    cs_summary: dict[str, Any] = {}
    polish_summary: dict[str, Any] = {}

    def _src(rel: str) -> np.ndarray:
        return _read_source_bf16_u16(reader, (spfx + rel, tpfx + rel))

    l_trunk = policy.layer_trunk_codec(layer_idx)
    l_aux = policy.layer_aux_codec(layer_idx)
    norm_conv = policy.norm_convention

    for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
        t_hc_norm = f"{tpfx}{hc_name}.hc_norm.weight"
        tensors[t_hc_norm] = tensor_entry(
            _maybe_fold_norm(
                _src(f"{hc_name}.hc_norm.weight"),
                t_hc_norm,
                source_norms_already_folded,
                norm_convention=norm_conv,
            ),
            "BF16",
        )
        tensors[f"{tpfx}{hc_name}.block_inject_weight.weight"] = tensor_entry(
            _src(f"{hc_name}.block_inject_weight.weight"), "BF16"
        )
        emit_aux_matrix(
            tensors,
            f"{tpfx}{hc_name}.input_mix_weight_down",
            _src(f"{hc_name}.input_mix_weight_down.weight"),
            codec=l_aux,
            gs=policy.aux_group_size,
        )
        emit_aux_matrix(
            tensors,
            f"{tpfx}{hc_name}.input_mix_weight_up",
            _src(f"{hc_name}.input_mix_weight_up.weight"),
            codec=l_aux,
            gs=policy.aux_group_size,
        )

    if is_linear:
        for proj, h_key in (("in_proj_qkv", "xa"), ("in_proj_z", "xa"), ("out_proj", "out")):
            tbase = f"{tpfx}linear_attn.{proj}"
            fk = f"linear_attn.{proj}"
            emit_trunk_matrix(
                tensors,
                tbase,
                fk,
                _src(f"linear_attn.{proj}.weight"),
                codec=l_trunk,
                gs=policy.trunk_group_size,
                qz_k6=qz_k6,
                torch_mod=torch_mod,
                device=device,
                H_orig=(hess[h_key] if hess is not None else None),
                out_fisher=_f_for(fk),
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                polish_scales=polish_scales,
                sqnrs=sqnrs,
                cs_summary=cs_summary,
                polish_summary=polish_summary,
            )
        for proj in ("in_proj_a", "in_proj_b"):
            emit_aux_matrix(
                tensors,
                f"{tpfx}linear_attn.{proj}",
                _src(f"linear_attn.{proj}.weight"),
                codec=l_aux,
                gs=128,
            )
        cw = _src("linear_attn.conv1d.weight")
        cw_packed = np.ascontiguousarray(cw.reshape(cw.shape[0], -1, 1), dtype="<u2")
        tensors[f"{tpfx}linear_attn.conv1d.weight"] = tensor_entry(cw_packed, "BF16")
        tensors[f"{tpfx}linear_attn.A_log"] = tensor_entry(
            _src("linear_attn.A_log").reshape(-1), "BF16"
        )
        tensors[f"{tpfx}linear_attn.dt_bias"] = tensor_entry(
            _src("linear_attn.dt_bias").reshape(-1), "BF16"
        )
        tensors[f"{tpfx}linear_attn.norm.weight"] = tensor_entry(
            _src("linear_attn.norm.weight").reshape(-1), "BF16"
        )
    else:
        for proj, h_key in (
            ("q_proj", "xa"),
            ("k_proj", "xa"),
            ("v_proj", "xa"),
            ("o_proj", "out"),
            ("indexer.index_qk_proj", "xa"),
        ):
            tbase = f"{tpfx}self_attn.{proj}"
            fk = f"self_attn.{proj}"
            emit_trunk_matrix(
                tensors,
                tbase,
                fk,
                _src(f"self_attn.{proj}.weight"),
                codec=l_trunk,
                gs=policy.trunk_group_size,
                qz_k6=qz_k6,
                torch_mod=torch_mod,
                device=device,
                H_orig=(hess[h_key] if hess is not None else None),
                out_fisher=_f_for(fk, optional=(proj == "indexer.index_qk_proj")),
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                polish_scales=polish_scales,
                sqnrs=sqnrs,
                cs_summary=cs_summary,
                polish_summary=polish_summary,
            )
        for nrel in (
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight",
        ):
            tk_norm = f"{tpfx}{nrel}"
            tensors[tk_norm] = tensor_entry(
                _maybe_fold_norm(
                    _src(nrel), tk_norm, source_norms_already_folded, norm_convention=norm_conv
                ),
                "BF16",
            )

    if has_ple:
        emit_aux_matrix(
            tensors,
            f"{tpfx}ple.key_proj",
            _src("ple.key_proj.weight"),
            codec=l_aux,
            gs=policy.aux_group_size,
        )
        emit_aux_matrix(
            tensors,
            f"{tpfx}ple.value_proj",
            _src("ple.value_proj.weight"),
            codec=l_aux,
            gs=policy.aux_group_size,
        )
        for nrel in ("ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight"):
            tk_norm = f"{tpfx}{nrel}"
            tensors[tk_norm] = tensor_entry(
                _maybe_fold_norm(
                    _src(nrel), tk_norm, source_norms_already_folded, norm_convention=norm_conv
                ),
                "BF16",
            )
        pcw = _src("ple.conv1d.weight")
        tensors[f"{tpfx}ple.conv1d.weight"] = tensor_entry(
            np.ascontiguousarray(pcw.reshape(pcw.shape[0], -1, 1), dtype="<u2"), "BF16"
        )
        ple_c = capture.derive_ple_constants(
            vocab_size=int(cfg["vocab_size"]),
            ngram_size=int(cfg["ngram_size"]),
            heads_per_ngram=int(cfg["heads_per_ngram"]),
            ngram_vocab_size_base=int(cfg["ngram_vocab_size_base"]),
            make_divisible_by=int(cfg["make_ngram_vocab_size_divisible_by"]),
            split_ngram_parts=int(cfg["split_ngram_parts"]),
            seed=int(cfg.get("seed", capture.PLE_SEED)),
        )
        for cname in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            sk_c = f"{spfx}ple.ple_embedding.{cname}"
            tk_c = f"{tpfx}ple.ple_embedding.{cname}"
            if sk_c in reader.weight_map:
                arr_c = reader.read_tensor(sk_c, expected_dtype="I64")
            elif tk_c in reader.weight_map:
                arr_c = reader.read_tensor(tk_c, expected_dtype="I64")
            else:
                arr_c = ple_c[cname]
            tensors[tk_c] = tensor_entry(np.ascontiguousarray(arr_c, dtype="<i8"), "I64")
        ws_one = capture.f32_to_bf16_u16(np.array([1.0], dtype=np.float32))
        tensors[f"{tpfx}ple.ple_embedding.ngram_embedding.weight_scale"] = tensor_entry(
            ws_one, "BF16"
        )

    rtr = _src("mlp.gate.weight")
    if int(rtr.shape[0]) != int(perm_l.size):
        raise AssertionError(
            f"L{layer_idx:02d} router rows {rtr.shape[0]} != perm len {perm_l.size}"
        )
    tensors[f"{tpfx}mlp.gate.weight"] = tensor_entry(
        np.ascontiguousarray(rtr[perm_l], dtype="<u2"), "BF16"
    )
    tensors[f"{tpfx}mlp.shared_expert_gate.weight"] = tensor_entry(
        _src("mlp.shared_expert_gate.weight"), "BF16"
    )
    for proj, h_key in (("gate_proj", "xm"), ("up_proj", "xm"), ("down_proj", "shd")):
        tbase = f"{tpfx}mlp.shared_expert.{proj}"
        fk = f"mlp.shared_expert.{proj}"
        emit_trunk_matrix(
            tensors,
            tbase,
            f"shared_expert.{proj}",
            _src(f"mlp.shared_expert.{proj}.weight"),
            codec=l_trunk,
            gs=policy.trunk_group_size,
            qz_k6=qz_k6,
            torch_mod=torch_mod,
            device=device,
            H_orig=(hess[h_key] if hess is not None else None),
            out_fisher=_f_for(fk),
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            polish_scales=polish_scales,
            sqnrs=sqnrs,
            cs_summary=cs_summary,
            polish_summary=polish_summary,
        )

    sz = write_safetensors_atomic(out_st, tensors, allowed_write_roots=allowed_write_roots)
    rec = {
        "layer": int(layer_idx),
        "safetensors_file": out_st.name,
        "safetensors_bytes": int(sz),
        "n_tensors": len(tensors),
        "perm_sha256": perm_sha,
        "source_norms_already_folded": bool(source_norms_already_folded),
        **({"norm_convention": norm_conv} if norm_conv != "plus_one_bf16" else {}),
        "calibrated": bool(hess is not None),
        "calib_seqs": int(want_calib_seqs or 0) if (hess is not None) else 0,
        "calib_selector": calib_selector if (hess is not None) else None,
        "calib_digest": calib_digest if (hess is not None) else None,
        "cs_svh_enabled": bool(use_cs_svh),
        "cs_mode": cs_mode if use_cs_svh else None,
        "cs_max_block_rms": float(cs_max_block_rms)
        if (use_cs_svh and str(cs_mode) == "global_capped")
        else None,
        "fisher_digest": fisher_digest,
        "cs_eps": float(cs_eps) if use_cs_svh else None,
        "cs_svh_summary": cs_summary if use_cs_svh else None,
        "sequential_quant_path": False,
        "affine_gptq": False,
        "polish_scales": bool(polish_scales),
        "polish_summary": polish_summary if polish_scales else None,
        "sqnr_db": sqnrs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_mk, rec, allowed_write_roots=allowed_write_roots)
    _write_stage_b_sidecar(
        sidecar_p, out_st, out_mk, bf16_sig, codec_sig, allowed_write_roots=allowed_write_roots
    )
    return rec
