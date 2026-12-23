"""Stage B root (`embed_tokens` + `lm_head`) and MTP layer-0 export helpers."""

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, seq
from erallm_quant._deps import require_torch_nn_functional
from erallm_quant.export import (
    TILE,
    atomic_write_json,
    tensor_entry,
    write_safetensors_atomic,
)

from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy, emit_aux_matrix, emit_trunk_matrix
from .quant_ops import quantize_matrix_stq_trellis
from .resume_io import (
    _is_stage_b_mtp_valid,
    _is_stage_b_root_valid,
    _maybe_fold_norm,
    _pack_affine_dict,
    _pack_stq_dict,
    _read_source_bf16_u16,
    _stage_b_fisher_digest,
    _write_stage_b_sidecar,
)
from .stage_a import CALIB_SELECTOR_VERSION


def _export_root_stage_b(
    reader: capture.ShardedSafetensorsReader,
    cfg: dict[str, Any],
    embed_bits: int,
    qz_k6: Any,
    torch_mod: Any,
    device: Any,
    H_lm: Any | None,
    stage_b_dir: Path,
    col_chunk: int = 8192,
    source_norms_already_folded: bool = False,
    want_calibrated: bool | None = None,
    want_calib_seqs: int | None = None,
    dense_fisher: dict[str, Any] | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    sequential_quant_path: bool = False,
    affine_gptq: bool = False,
    polish_scales: bool = False,
    h_cal_final: np.ndarray | None = None,
    emb_pack_precomputed: dict[str, Any] | None = None,
    stage_a_all_sig: str | None = None,
    upstream_sig: str | None = None,
    calib_selector: str = CALIB_SELECTOR_VERSION,
    calib_digest: str | None = None,
    *,
    bf16_sig: str | None = None,
    codec_sig: str | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
) -> dict[str, Any]:
    F = require_torch_nn_functional()
    policy.validate_runtime_embed(embed_bits)

    dev_t = torch_mod.device(device)
    hessian._check_cuda_tf32_off(dev_t, H_lm)
    out_st = stage_b_dir / "root.safetensors"
    out_mk = stage_b_dir / "done_root.json"
    sidecar_p = stage_b_dir / ".resume_stage_b_root.json"
    eff_want_cal = (
        want_calibrated
        if want_calibrated is not None
        else ((H_lm is not None) or (h_cal_final is not None))
    )
    if dense_fisher is not None and "lm_head" not in dense_fisher:
        raise KeyError("dense_fisher missing required CS key 'lm_head'")
    f_lm = dense_fisher["lm_head"] if dense_fisher is not None else None
    fisher_digest = _stage_b_fisher_digest(dense_fisher, root=True)
    use_cs_svh = f_lm is not None and fisher_digest is not None
    cached = _is_stage_b_root_valid(
        stage_b_dir,
        embed_bits,
        source_norms_already_folded,
        want_calibrated=eff_want_cal,
        want_calib_seqs=(want_calib_seqs if eff_want_cal else None),
        want_calib_selector=calib_selector,
        want_cs_svh=use_cs_svh,
        want_calib_digest=(calib_digest if eff_want_cal else None),
        want_fisher_digest=fisher_digest,
        want_cs_eps=(cs_eps if use_cs_svh else None),
        want_sequential_quant_path=bool(sequential_quant_path),
        want_affine_gptq=bool(affine_gptq),
        want_polish_scales=bool(polish_scales),
        want_cs_mode=(cs_mode if use_cs_svh else None),
        want_cs_max_block_rms=(cs_max_block_rms if use_cs_svh else None),
        want_stage_a_all_sig=(stage_a_all_sig if sequential_quant_path else None),
        want_upstream_sig=(upstream_sig if sequential_quant_path else None),
        want_bf16_sig=bf16_sig,
        want_codec_sig=codec_sig,
    )
    if cached is not None:
        return cached
    sidecar_p.unlink(missing_ok=True)

    t0 = time.perf_counter()
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    if emb_pack_precomputed is not None:
        tensors["language_model.model.embed_tokens.weight"] = tensor_entry(
            emb_pack_precomputed["weight"], "U32"
        )
        tensors["language_model.model.embed_tokens.scales"] = tensor_entry(
            emb_pack_precomputed["scales"], "BF16"
        )
        tensors["language_model.model.embed_tokens.biases"] = tensor_entry(
            emb_pack_precomputed["biases"], "BF16"
        )
    else:
        emb = _read_source_bf16_u16(
            reader,
            (
                "model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ),
        )
        _pack_affine_dict(
            tensors,
            "language_model.model.embed_tokens",
            emb,
            bits=embed_bits,
            gs=policy.embed_group_size,
        )
        del emb

    norm_conv = policy.norm_convention
    norm_delta = policy.norm_delta

    def _dec_aff_dev(pack: dict[str, Any], bits: int, gs: int) -> Any:
        return capture._u16_to_bf16_tensor(
            seq.dequant_affine_to_bf16_u16_chunked(
                pack["weight"], pack["scales"], pack["biases"], bits=bits, group_size=gs
            ),
            torch_mod,
            dev_t,
        )

    t_norm = "language_model.model.hyper_connection_mixer.hc_norm.weight"
    hc_n = _read_source_bf16_u16(
        reader, ("model.language_model.hyper_connection_mixer.hc_norm.weight", t_norm)
    )
    hc_n_folded = _maybe_fold_norm(
        hc_n, t_norm, source_norms_already_folded, norm_convention=norm_conv
    )
    tensors[t_norm] = tensor_entry(hc_n_folded, "BF16")
    hc_dn = _read_source_bf16_u16(
        reader,
        (
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
        ),
    )
    hc_up = _read_source_bf16_u16(
        reader,
        (
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
        ),
    )

    gptq_ratios: dict[str, float] = {}
    if sequential_quant_path and h_cal_final is not None:
        d = int(cfg["hidden_size"])
        hc = int(cfg["hc_count"])
        hc_d = hc * d
        hc_lr = int(cfg["hc_lowrank"])
        eps = float(cfg["rms_norm_eps"])
        n_seq = int(h_cal_final.shape[0])
        hc_n_dev = capture._u16_to_bf16_tensor(hc_n_folded, torch_mod, dev_t).float()
        mb_lm = 8

        with torch_mod.no_grad():
            if policy.aux_codec == "affine" and affine_gptq:
                H_f_dn = torch_mod.zeros((hc_d, hc_d), dtype=torch_mod.float64, device=dev_t)
                n_t = 0
                for s0 in range(0, n_seq, mb_lm):
                    hb = capture._u16_to_bf16_tensor(
                        h_cal_final[s0 : s0 + mb_lm], torch_mod, dev_t
                    ).float()
                    nrm = (
                        capture.rms1p(hb, hc_n_dev, eps, group=d, delta=norm_delta)
                        .bfloat16()
                        .float()
                        .reshape(-1, hc_d)
                    )
                    H_f_dn.add_((nrm.T @ nrm).double())
                    n_t += int(nrm.shape[0])
                    del hb, nrm
                H_f_dn /= max(float(n_t), 1.0)
                hc_dn_q = emit_aux_matrix(
                    tensors,
                    "language_model.model.hyper_connection_mixer.input_mix_weight_down",
                    hc_dn,
                    codec=policy.aux_codec,
                    gs=policy.aux_group_size,
                    affine_gptq=True,
                    H_orig=H_f_dn,
                    torch_mod=torch_mod,
                    device=dev_t,
                    dec_aff_dev=_dec_aff_dev,
                    gptq_ratios=gptq_ratios,
                    ratio_key="final_hc.down",
                )
                del H_f_dn

                H_f_up = torch_mod.zeros((hc_lr, hc_lr), dtype=torch_mod.float64, device=dev_t)
                n_t = 0
                for s0 in range(0, n_seq, mb_lm):
                    hb = capture._u16_to_bf16_tensor(
                        h_cal_final[s0 : s0 + mb_lm], torch_mod, dev_t
                    ).float()
                    nrm = capture.rms1p(hb, hc_n_dev, eps, group=d, delta=norm_delta).bfloat16()
                    mix = F.silu(F.linear(nrm, hc_dn_q) / float(hc)).reshape(-1, hc_lr).float()
                    H_f_up.add_((mix.T @ mix).double())
                    n_t += int(mix.shape[0])
                    del hb, nrm, mix
                H_f_up /= max(float(n_t), 1.0)
                hc_up_q = emit_aux_matrix(
                    tensors,
                    "language_model.model.hyper_connection_mixer.input_mix_weight_up",
                    hc_up,
                    codec=policy.aux_codec,
                    gs=policy.aux_group_size,
                    affine_gptq=True,
                    H_orig=H_f_up,
                    torch_mod=torch_mod,
                    device=dev_t,
                    dec_aff_dev=_dec_aff_dev,
                    gptq_ratios=gptq_ratios,
                    ratio_key="final_hc.up",
                )
                del H_f_up
            else:
                hc_dn_q = emit_aux_matrix(
                    tensors,
                    "language_model.model.hyper_connection_mixer.input_mix_weight_down",
                    hc_dn,
                    codec=policy.aux_codec,
                    gs=policy.aux_group_size,
                    torch_mod=torch_mod,
                    device=dev_t,
                    dec_aff_dev=_dec_aff_dev,
                )
                hc_up_q = emit_aux_matrix(
                    tensors,
                    "language_model.model.hyper_connection_mixer.input_mix_weight_up",
                    hc_up,
                    codec=policy.aux_codec,
                    gs=policy.aux_group_size,
                    torch_mod=torch_mod,
                    device=dev_t,
                    dec_aff_dev=_dec_aff_dev,
                )

            H_acc = torch_mod.zeros((d, d), dtype=torch_mod.float64, device=dev_t)
            n_lm_tok = 0
            for s0 in range(0, n_seq, mb_lm):
                hb = capture._u16_to_bf16_tensor(
                    h_cal_final[s0 : s0 + mb_lm], torch_mod, dev_t
                ).float()
                (x_mb,) = capture.hc_forward(
                    hb, hc_n_dev, hc_dn_q, hc_up_q, None, cfg, delta=norm_delta
                )
                x2 = x_mb.reshape(-1, d).float()
                H_acc.add_((x2.T @ x2).double())
                n_lm_tok += int(x2.shape[0])
                del hb, x_mb, x2
            H_lm = H_acc / max(float(n_lm_tok), 1.0)
            del hc_n_dev, hc_dn_q, hc_up_q, H_acc
    else:
        emit_aux_matrix(
            tensors,
            "language_model.model.hyper_connection_mixer.input_mix_weight_down",
            hc_dn,
            codec=policy.aux_codec,
            gs=policy.aux_group_size,
        )
        emit_aux_matrix(
            tensors,
            "language_model.model.hyper_connection_mixer.input_mix_weight_up",
            hc_up,
            codec=policy.aux_codec,
            gs=policy.aux_group_size,
        )

    lm_w = _read_source_bf16_u16(reader, ("lm_head.weight", "language_model.lm_head.weight"))
    _, q_lm = emit_trunk_matrix(
        tensors,
        "language_model.lm_head",
        "lm_head",
        lm_w,
        codec=policy.lm_head_codec,
        gs=policy.lm_head_group_size,
        qz_k6=qz_k6,
        torch_mod=torch_mod,
        device=dev_t,
        H_orig=H_lm,
        out_fisher=f_lm,
        col_chunk=col_chunk,
        cs_eps=cs_eps,
        cs_mode=cs_mode,
        cs_max_block_rms=cs_max_block_rms,
        polish_scales=polish_scales,
        affine_gptq=affine_gptq,
        gptq_ratios=gptq_ratios,
    )
    del lm_w

    sz = write_safetensors_atomic(out_st, tensors, allowed_write_roots=allowed_write_roots)
    rec = {
        "safetensors_file": out_st.name,
        "safetensors_bytes": int(sz),
        "embed_bits": int(embed_bits),
        "source_norms_already_folded": bool(source_norms_already_folded),
        "lm_head_sqnr_db": q_lm["sqnr_db"],
        "lm_head_calibrated": bool(H_lm is not None),
        "calib_seqs": int(want_calib_seqs or 0) if (H_lm is not None) else 0,
        "calib_selector": calib_selector if (H_lm is not None) else None,
        "calib_digest": calib_digest if (H_lm is not None) else None,
        "cs_svh_enabled": bool(use_cs_svh),
        "cs_mode": cs_mode if use_cs_svh else None,
        "cs_max_block_rms": float(cs_max_block_rms)
        if (use_cs_svh and str(cs_mode) == "global_capped")
        else None,
        "fisher_digest": fisher_digest,
        "cs_eps": float(cs_eps) if use_cs_svh else None,
        "lm_head_cs_stats": q_lm.get("cs_stats"),
        "sequential_quant_path": bool(sequential_quant_path),
        "affine_gptq": bool(affine_gptq),
        "gptq_h_ratios": gptq_ratios if gptq_ratios else None,
        "polish_scales": bool(polish_scales),
        "lm_head_polish_stats": q_lm.get("polish_stats"),
        "stage_a_all_sig": stage_a_all_sig if sequential_quant_path else None,
        "upstream_sig": upstream_sig if sequential_quant_path else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_mk, rec, allowed_write_roots=allowed_write_roots)
    _write_stage_b_sidecar(
        sidecar_p, out_st, out_mk, bf16_sig, codec_sig, allowed_write_roots=allowed_write_roots
    )
    return rec


def _export_mtp_stage_b(
    reader: capture.ShardedSafetensorsReader,
    cfg: dict[str, Any],
    mtp_expert_bpw: float,
    mtp_layer0_dense: str,
    qz_k6: Any,
    qz_mtp_exp: Any,
    torch_mod: Any,
    device: Any,
    stage_b_dir: Path,
    source_norms_already_folded: bool = False,
    *,
    bf16_sig: str | None = None,
    codec_sig: str | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
) -> dict[str, Any]:
    out_st = stage_b_dir / "mtp.safetensors"
    out_mk = stage_b_dir / "done_mtp.json"
    sidecar_p = stage_b_dir / ".resume_stage_b_mtp.json"
    cached = _is_stage_b_mtp_valid(
        stage_b_dir,
        mtp_expert_bpw,
        mtp_layer0_dense,
        source_norms_already_folded,
        want_bf16_sig=bf16_sig,
        want_codec_sig=codec_sig,
    )
    if cached is not None:
        return cached
    sidecar_p.unlink(missing_ok=True)

    t0 = time.perf_counter()
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    sqnrs: dict[str, float] = {}

    def _msrc(rel: str) -> np.ndarray:
        return _read_source_bf16_u16(
            reader, (f"mtp.{rel}", f"language_model.mtp.{rel}", f"model.language_model.mtp.{rel}")
        )

    norm_conv = policy.norm_convention
    tp = "language_model.mtp."
    for nrel in (
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "hyper_connection_mixer.hc_norm.weight",
    ):
        tk = f"{tp}{nrel}"
        tensors[tk] = tensor_entry(
            _maybe_fold_norm(
                _msrc(nrel), tk, source_norms_already_folded, norm_convention=norm_conv
            ),
            "BF16",
        )
    for arel in (
        "fc_embedding",
        "fc_hidden",
        "hyper_connection_mixer.input_mix_weight_down",
        "hyper_connection_mixer.input_mix_weight_up",
    ):
        _pack_affine_dict(tensors, f"{tp}{arel}", _msrc(f"{arel}.weight"), bits=8, gs=64)

    lp = f"{tp}layers.0."
    for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
        tk_n = f"{lp}{hc_name}.hc_norm.weight"
        tensors[tk_n] = tensor_entry(
            _maybe_fold_norm(
                _msrc(f"layers.0.{hc_name}.hc_norm.weight"),
                tk_n,
                source_norms_already_folded,
                norm_convention=norm_conv,
            ),
            "BF16",
        )
        tensors[f"{lp}{hc_name}.block_inject_weight.weight"] = tensor_entry(
            _msrc(f"layers.0.{hc_name}.block_inject_weight.weight"), "BF16"
        )
        _pack_affine_dict(
            tensors,
            f"{lp}{hc_name}.input_mix_weight_down",
            _msrc(f"layers.0.{hc_name}.input_mix_weight_down.weight"),
            bits=8,
            gs=64,
        )
        _pack_affine_dict(
            tensors,
            f"{lp}{hc_name}.input_mix_weight_up",
            _msrc(f"layers.0.{hc_name}.input_mix_weight_up.weight"),
            bits=8,
            gs=64,
        )

    for nrel in (
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
    ):
        tk_n = f"{lp}{nrel}"
        tensors[tk_n] = tensor_entry(
            _maybe_fold_norm(
                _msrc(f"layers.0.{nrel}"),
                tk_n,
                source_norms_already_folded,
                norm_convention=norm_conv,
            ),
            "BF16",
        )

    dense_projs = (
        ("self_attn.q_proj", 128),
        ("self_attn.k_proj", 128),
        ("self_attn.v_proj", 128),
        ("self_attn.o_proj", 64),
        ("self_attn.indexer.index_qk_proj", 128),
        ("mlp.shared_expert.gate_proj", 128),
        ("mlp.shared_expert.up_proj", 128),
        ("mlp.shared_expert.down_proj", 128),
    )
    for rel, aff_gs in dense_projs:
        w = _msrc(f"layers.0.{rel}.weight")
        if mtp_layer0_dense == "stq_k6":
            q = quantize_matrix_stq_trellis(w, f"{lp}{rel}", qz_k6, torch_mod, device, H_orig=None)
            _pack_stq_dict(tensors, f"{lp}{rel}", q)
            sqnrs[rel] = q["sqnr_db"]
        else:
            _pack_affine_dict(tensors, f"{lp}{rel}", w, bits=8, gs=aff_gs)

    tensors[f"{lp}mlp.gate.weight"] = tensor_entry(_msrc("layers.0.mlp.gate.weight"), "BF16")
    tensors[f"{lp}mlp.shared_expert_gate.weight"] = tensor_entry(
        _msrc("layers.0.mlp.shared_expert_gate.weight"), "BF16"
    )

    n_exp = int(cfg["num_experts"])
    d_hid = int(cfg["hidden_size"])
    d_inter = int(cfg["moe_intermediate_size"])
    rate_m = int(qz_mtp_exp.n)
    w_gu = _msrc("layers.0.mlp.experts.gate_up_proj")
    w_dn = _msrc("layers.0.mlp.experts.down_proj")

    tk_gu, tn_gu = d_hid // TILE, d_inter // TILE
    tk_dn, tn_dn = d_inter // TILE, d_hid // TILE
    tr_g = np.empty((n_exp, tk_gu, tn_gu, rate_m), dtype="<u2")
    su_g = np.empty((n_exp, d_hid), dtype="<f2")
    sv_g = np.empty((n_exp, d_inter), dtype="<f2")
    tr_u = np.empty((n_exp, tk_gu, tn_gu, rate_m), dtype="<u2")
    su_u = np.empty((n_exp, d_hid), dtype="<f2")
    sv_u = np.empty((n_exp, d_inter), dtype="<f2")
    tr_d = np.empty((n_exp, tk_dn, tn_dn, rate_m), dtype="<u2")
    su_d = np.empty((n_exp, d_inter), dtype="<f2")
    sv_d = np.empty((n_exp, d_hid), dtype="<f2")

    exp_sqnr_g: list[float] = []
    exp_sqnr_d: list[float] = []
    for e in range(n_exp):
        chk = (e < 2) or (e == n_exp - 1)
        qg = quantize_matrix_stq_trellis(
            w_gu[e, :d_inter],
            f"{lp}switch_mlp.gate_proj.e{e}",
            qz_mtp_exp,
            torch_mod,
            device,
            verify_0ulp=chk,
        )
        qu = quantize_matrix_stq_trellis(
            w_gu[e, d_inter:],
            f"{lp}switch_mlp.up_proj.e{e}",
            qz_mtp_exp,
            torch_mod,
            device,
            verify_0ulp=chk,
        )
        qd = quantize_matrix_stq_trellis(
            w_dn[e],
            f"{lp}switch_mlp.down_proj.e{e}",
            qz_mtp_exp,
            torch_mod,
            device,
            verify_0ulp=chk,
        )
        tr_g[e], su_g[e], sv_g[e] = qg["trellis"], qg["suh"], qg["svh"]
        tr_u[e], su_u[e], sv_u[e] = qu["trellis"], qu["suh"], qu["svh"]
        tr_d[e], su_d[e], sv_d[e] = qd["trellis"], qd["suh"], qd["svh"]
        exp_sqnr_g.append(0.5 * (qg["sqnr_db"] + qu["sqnr_db"]))
        exp_sqnr_d.append(qd["sqnr_db"])

    sw = f"{lp}mlp.switch_mlp."
    for pname, tr, su, sv in (
        ("gate_proj", tr_g, su_g, sv_g),
        ("up_proj", tr_u, su_u, sv_u),
        ("down_proj", tr_d, su_d, sv_d),
    ):
        tensors[f"{sw}{pname}.trellis"] = tensor_entry(tr, "U16")
        tensors[f"{sw}{pname}.suh"] = tensor_entry(su, "F16")
        tensors[f"{sw}{pname}.svh"] = tensor_entry(sv, "F16")

    sz = write_safetensors_atomic(out_st, tensors, allowed_write_roots=allowed_write_roots)
    rec = {
        "safetensors_file": out_st.name,
        "safetensors_bytes": int(sz),
        "mtp_expert_bpw": float(mtp_expert_bpw),
        "mtp_expert_rate_n": rate_m,
        "mtp_layer0_dense": mtp_layer0_dense,
        "source_norms_already_folded": bool(source_norms_already_folded),
        "dense_sqnr_db": sqnrs,
        "expert_gu_sqnr_mean_db": round(float(np.mean(exp_sqnr_g)), 4),
        "expert_dn_sqnr_mean_db": round(float(np.mean(exp_sqnr_d)), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_mk, rec, allowed_write_roots=allowed_write_roots)
    _write_stage_b_sidecar(
        sidecar_p, out_st, out_mk, bf16_sig, codec_sig, allowed_write_roots=allowed_write_roots
    )
    return rec
