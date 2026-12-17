"""Stage B sequential quantized-path main layer export (`_export_single_main_layer_stage_b_seq_quant`)."""

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, seq
from erallm_quant._deps import require_torch_nn_functional
from erallm_quant.export import (
    atomic_write_json,
    tensor_entry,
    write_safetensors_atomic,
)

from .layer_seq_blocks import _export_seq_layer_mixer, _export_seq_layer_ple
from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy, emit_aux_matrix, emit_trunk_matrix
from .resume_io import (
    _decode_stage_a_experts_to_device,
    _maybe_fold_norm,
    _read_source_bf16_u16,
    _stage_a_experts_sig,
    _stage_b_fisher_digest,
    _write_stage_b_sidecar,
)
from .stage_a import CALIB_SELECTOR_VERSION, _perm_sha256


def _export_single_main_layer_stage_b_seq_quant(
    layer_idx: int,
    reader: capture.ShardedSafetensorsReader,
    cfg: dict[str, Any],
    perm_l: np.ndarray,
    qz_k6: Any,
    torch_mod: Any,
    device: Any,
    h_cal: np.ndarray,
    ple_u16: np.ndarray | None,
    stage_a_dir: Path,
    stage_b_dir: Path,
    stq_cache: seq.StqTorchDecodeCache,
    *,
    source_norms_already_folded: bool = False,
    want_calib_seqs: int | None = None,
    dense_fisher: dict[str, Any] | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    affine_gptq: bool = True,
    polish_scales: bool = True,
    calib_selector: str = CALIB_SELECTOR_VERSION,
    calib_digest: str | None = None,
    upstream_sig: str | None = None,
    mb: int = 4,
    bf16_sig: str | None = None,
    codec_sig: str | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sequential quantized-path Stage B layer export + bit-exact `h_cal` advancement."""
    F = require_torch_nn_functional()

    capture._require_positive_int(mb, "mb")
    dev_t = torch_mod.device(device)
    hessian._check_cuda_tf32_off(dev_t)
    t0 = time.perf_counter()
    out_st = stage_b_dir / f"dense_L{layer_idx:02d}.safetensors"
    out_mk = stage_b_dir / f"done_L{layer_idx:02d}.json"
    sidecar_p = stage_b_dir / f".resume_stage_b_L{layer_idx:02d}.json"
    sidecar_p.unlink(missing_ok=True)
    perm_sha = _perm_sha256(perm_l)
    stage_a_sig = _stage_a_experts_sig(stage_a_dir, layer_idx)
    if stage_a_sig is None:
        raise FileNotFoundError(
            f"sequential_quant_path requires Stage A shard {stage_a_dir / f'experts_L{layer_idx:02d}.safetensors'} "
            "(refusing to silently substitute BF16 routed experts)"
        )
    fisher_digest = _stage_b_fisher_digest(dense_fisher, layer_idx=layer_idx)
    use_cs_svh = fisher_digest is not None

    d = int(cfg["hidden_size"])
    hc = int(cfg["hc_count"])
    hc_d = hc * d
    hc_lr = int(cfg["hc_lowrank"])
    eps = float(cfg["rms_norm_eps"])
    sh_i = int(cfg["shared_expert_intermediate_size"])
    is_linear = cfg["layer_types"][layer_idx] == "linear_attention"
    has_ple = (layer_idx + 1) in cfg.get("ple_layer_ids", [])
    use_triton = dev_t.type == "cuda"
    spfx = f"model.language_model.layers.{layer_idx}."
    tpfx = f"language_model.model.layers.{layer_idx}."
    n_seq = int(h_cal.shape[0])

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    sqnrs: dict[str, float] = {}
    cs_summary: dict[str, Any] = {}
    polish_summary: dict[str, Any] = {}
    gptq_ratios: dict[str, float] = {}

    def _src(rel: str) -> np.ndarray:
        return _read_source_bf16_u16(reader, (spfx + rel, tpfx + rel))

    def _f_for(rel_key: str, *, optional: bool = False) -> Any | None:
        if dense_fisher is None:
            return None
        full_k = f"L{layer_idx:02d}.{rel_key}"
        if full_k in dense_fisher:
            return dense_fisher[full_k]
        if optional:
            return None
        raise KeyError(f"dense_fisher missing required CS key {full_k!r}")

    def _dec_stq_dev(qrec: dict[str, Any]) -> Any:
        u16 = seq.decode_stq_u16_batch_bf16_u16_torch(
            qrec["trellis"], qrec["suh"], qrec["svh"], torch_mod, dev_t, cache=stq_cache
        )
        return capture._u16_to_bf16_tensor(u16, torch_mod, dev_t)

    def _dec_aff_dev(pack: dict[str, Any], bits: int, gs: int) -> Any:
        u16 = seq.dequant_affine_to_bf16_u16_chunked(
            pack["weight"], pack["scales"], pack["biases"], bits=bits, group_size=gs
        )
        return capture._u16_to_bf16_tensor(u16, torch_mod, dev_t)

    l_trunk = policy.layer_trunk_codec(layer_idx)
    l_aux = policy.layer_aux_codec(layer_idx)
    norm_conv = policy.norm_convention
    norm_delta = policy.norm_delta

    with torch_mod.no_grad():
        ple_dev_q: dict[str, Any] | None = None
        if has_ple:
            ple_dev_q = _export_seq_layer_ple(
                reader=reader,
                cfg=cfg,
                spfx=spfx,
                tpfx=tpfx,
                n_seq=n_seq,
                mb=mb,
                ple_u16=ple_u16,
                affine_gptq=affine_gptq,
                source_norms_already_folded=source_norms_already_folded,
                torch_mod=torch_mod,
                dev_t=dev_t,
                src_fn=_src,
                dec_aff_dev=_dec_aff_dev,
                tensors=tensors,
                gptq_ratios=gptq_ratios,
                aux_codec=l_aux,
                aux_gs=policy.aux_group_size,
                norm_convention=norm_conv,
            )

        def _hb_mb(i0: int, i1: int, ple_q: Any) -> Any:
            hb_l = capture._u16_to_bf16_tensor(h_cal[i0:i1], torch_mod, dev_t).float()
            if ple_q is not None and ple_u16 is not None:
                pb_l = capture._u16_to_bf16_tensor(ple_u16[i0:i1], torch_mod, dev_t).float()
                hb_l = hb_l + capture.ple_forward(hb_l, pb_l, ple_q, cfg, delta=norm_delta)
                del pb_l
            return hb_l

        ha_norm_raw = _src("attn_hyper_connection.hc_norm.weight")
        ha_inj_raw = _src("attn_hyper_connection.block_inject_weight.weight")
        t_ha_norm = f"{tpfx}attn_hyper_connection.hc_norm.weight"
        ha_norm_folded = _maybe_fold_norm(
            ha_norm_raw, t_ha_norm, source_norms_already_folded, norm_convention=norm_conv
        )
        tensors[t_ha_norm] = tensor_entry(ha_norm_folded, "BF16")
        tensors[f"{tpfx}attn_hyper_connection.block_inject_weight.weight"] = tensor_entry(
            ha_inj_raw, "BF16"
        )
        ha_norm_dev = capture._u16_to_bf16_tensor(ha_norm_folded, torch_mod, dev_t).float()
        ha_inj_dev = capture._u16_to_bf16_tensor(ha_inj_raw, torch_mod, dev_t)

        if l_aux == "affine" and affine_gptq:
            H_ha_dn = torch_mod.zeros((hc_d, hc_d), dtype=torch_mod.float64, device=dev_t)
            n_t = 0
            for i0 in range(0, n_seq, mb):
                hb = _hb_mb(i0, min(i0 + mb, n_seq), ple_dev_q)
                nrm = (
                    capture.rms1p(hb, ha_norm_dev, eps, group=d, delta=norm_delta)
                    .bfloat16()
                    .float()
                    .reshape(-1, hc_d)
                )
                H_ha_dn.add_((nrm.T @ nrm).double())
                n_t += int(nrm.shape[0])
                del hb, nrm
            H_ha_dn /= max(float(n_t), 1.0)
            ha_dn_q = emit_aux_matrix(
                tensors,
                f"{tpfx}attn_hyper_connection.input_mix_weight_down",
                _src("attn_hyper_connection.input_mix_weight_down.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                affine_gptq=True,
                H_orig=H_ha_dn,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
                gptq_ratios=gptq_ratios,
                ratio_key="attn_hc.down",
            )
            del H_ha_dn

            H_ha_up = torch_mod.zeros((hc_lr, hc_lr), dtype=torch_mod.float64, device=dev_t)
            n_t = 0
            for i0 in range(0, n_seq, mb):
                hb = _hb_mb(i0, min(i0 + mb, n_seq), ple_dev_q)
                nrm = capture.rms1p(hb, ha_norm_dev, eps, group=d, delta=norm_delta).bfloat16()
                mix = F.silu(F.linear(nrm, ha_dn_q) / float(hc)).reshape(-1, hc_lr).float()
                H_ha_up.add_((mix.T @ mix).double())
                n_t += int(mix.shape[0])
                del hb, nrm, mix
            H_ha_up /= max(float(n_t), 1.0)
            ha_up_q = emit_aux_matrix(
                tensors,
                f"{tpfx}attn_hyper_connection.input_mix_weight_up",
                _src("attn_hyper_connection.input_mix_weight_up.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                affine_gptq=True,
                H_orig=H_ha_up,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
                gptq_ratios=gptq_ratios,
                ratio_key="attn_hc.up",
            )
            del H_ha_up
        else:
            ha_dn_q = emit_aux_matrix(
                tensors,
                f"{tpfx}attn_hyper_connection.input_mix_weight_down",
                _src("attn_hyper_connection.input_mix_weight_down.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
            )
            ha_up_q = emit_aux_matrix(
                tensors,
                f"{tpfx}attn_hyper_connection.input_mix_weight_up",
                _src("attn_hyper_connection.input_mix_weight_up.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
            )

        H_xa = torch_mod.zeros((d, d), dtype=torch_mod.float64, device=dev_t)
        n_t = 0
        for i0 in range(0, n_seq, mb):
            hb = _hb_mb(i0, min(i0 + mb, n_seq), ple_dev_q)
            xa, _ = capture.hc_forward(
                hb, ha_norm_dev, ha_dn_q, ha_up_q, ha_inj_dev, cfg, delta=norm_delta
            )
            xa2 = xa.reshape(-1, d).float()
            H_xa.add_((xa2.T @ xa2).double())
            n_t += int(xa2.shape[0])
            del hb, xa, xa2
        H_xa /= max(float(n_t), 1.0)

        wmix_q = _export_seq_layer_mixer(
            is_linear=is_linear,
            cfg=cfg,
            tpfx=tpfx,
            eps=eps,
            n_seq=n_seq,
            mb=mb,
            use_triton=use_triton,
            affine_gptq=affine_gptq,
            source_norms_already_folded=source_norms_already_folded,
            qz_k6=qz_k6,
            torch_mod=torch_mod,
            F=F,
            dev_t=dev_t,
            H_xa=H_xa,
            ple_dev_q=ple_dev_q,
            ha_norm_dev=ha_norm_dev,
            ha_dn_q=ha_dn_q,
            ha_up_q=ha_up_q,
            ha_inj_dev=ha_inj_dev,
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            polish_scales=polish_scales,
            src_fn=_src,
            f_for_fn=_f_for,
            dec_stq_dev=_dec_stq_dev,
            dec_aff_dev=_dec_aff_dev,
            hb_mb_fn=_hb_mb,
            tensors=tensors,
            sqnrs=sqnrs,
            cs_summary=cs_summary,
            polish_summary=polish_summary,
            gptq_ratios=gptq_ratios,
            trunk_codec=l_trunk,
            trunk_gs=policy.trunk_group_size,
            aux_codec=l_aux,
            norm_convention=norm_conv,
        )
        del H_xa

        def _hm_mb(
            i0: int,
            i1: int,
            ple_q: Any,
            ha_norm_d: Any,
            ha_dn: Any,
            ha_up: Any,
            ha_inj_d: Any,
            wmix: dict[str, Any],
        ) -> Any:
            hb_l = _hb_mb(i0, i1, ple_q)
            xa_l, ia_l = capture.hc_forward(
                hb_l, ha_norm_d, ha_dn, ha_up, ha_inj_d, cfg, delta=norm_delta
            )
            ba_l = (
                capture.gdn_forward(xa_l, wmix, cfg, use_triton=use_triton)
                if is_linear
                else capture.qsa_attn_forward(xa_l, wmix, cfg, delta=norm_delta)
            )
            hm_l = capture.hc_write(hb_l, ba_l, ia_l)
            del hb_l, xa_l, ia_l, ba_l
            return hm_l

        hm_norm_raw = _src("mlp_hyper_connection.hc_norm.weight")
        hm_inj_raw = _src("mlp_hyper_connection.block_inject_weight.weight")
        t_hm_norm = f"{tpfx}mlp_hyper_connection.hc_norm.weight"
        hm_norm_folded = _maybe_fold_norm(
            hm_norm_raw, t_hm_norm, source_norms_already_folded, norm_convention=norm_conv
        )
        tensors[t_hm_norm] = tensor_entry(hm_norm_folded, "BF16")
        tensors[f"{tpfx}mlp_hyper_connection.block_inject_weight.weight"] = tensor_entry(
            hm_inj_raw, "BF16"
        )
        hm_norm_dev = capture._u16_to_bf16_tensor(hm_norm_folded, torch_mod, dev_t).float()
        hm_inj_dev = capture._u16_to_bf16_tensor(hm_inj_raw, torch_mod, dev_t)

        if l_aux == "affine" and affine_gptq:
            H_hm_dn = torch_mod.zeros((hc_d, hc_d), dtype=torch_mod.float64, device=dev_t)
            n_t = 0
            for i0 in range(0, n_seq, mb):
                hm = _hm_mb(
                    i0,
                    min(i0 + mb, n_seq),
                    ple_dev_q,
                    ha_norm_dev,
                    ha_dn_q,
                    ha_up_q,
                    ha_inj_dev,
                    wmix_q,
                )
                nrm = (
                    capture.rms1p(hm, hm_norm_dev, eps, group=d, delta=norm_delta)
                    .bfloat16()
                    .float()
                    .reshape(-1, hc_d)
                )
                H_hm_dn.add_((nrm.T @ nrm).double())
                n_t += int(nrm.shape[0])
                del hm, nrm
            H_hm_dn /= max(float(n_t), 1.0)
            hm_dn_q = emit_aux_matrix(
                tensors,
                f"{tpfx}mlp_hyper_connection.input_mix_weight_down",
                _src("mlp_hyper_connection.input_mix_weight_down.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                affine_gptq=True,
                H_orig=H_hm_dn,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
                gptq_ratios=gptq_ratios,
                ratio_key="mlp_hc.down",
            )
            del H_hm_dn

            H_hm_up = torch_mod.zeros((hc_lr, hc_lr), dtype=torch_mod.float64, device=dev_t)
            n_t = 0
            for i0 in range(0, n_seq, mb):
                hm = _hm_mb(
                    i0,
                    min(i0 + mb, n_seq),
                    ple_dev_q,
                    ha_norm_dev,
                    ha_dn_q,
                    ha_up_q,
                    ha_inj_dev,
                    wmix_q,
                )
                nrm = capture.rms1p(hm, hm_norm_dev, eps, group=d, delta=norm_delta).bfloat16()
                mix = F.silu(F.linear(nrm, hm_dn_q) / float(hc)).reshape(-1, hc_lr).float()
                H_hm_up.add_((mix.T @ mix).double())
                n_t += int(mix.shape[0])
                del hm, nrm, mix
            H_hm_up /= max(float(n_t), 1.0)
            hm_up_q = emit_aux_matrix(
                tensors,
                f"{tpfx}mlp_hyper_connection.input_mix_weight_up",
                _src("mlp_hyper_connection.input_mix_weight_up.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                affine_gptq=True,
                H_orig=H_hm_up,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
                gptq_ratios=gptq_ratios,
                ratio_key="mlp_hc.up",
            )
            del H_hm_up
        else:
            hm_dn_q = emit_aux_matrix(
                tensors,
                f"{tpfx}mlp_hyper_connection.input_mix_weight_down",
                _src("mlp_hyper_connection.input_mix_weight_down.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
            )
            hm_up_q = emit_aux_matrix(
                tensors,
                f"{tpfx}mlp_hyper_connection.input_mix_weight_up",
                _src("mlp_hyper_connection.input_mix_weight_up.weight"),
                codec=l_aux,
                gs=policy.aux_group_size,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=_dec_aff_dev,
            )

        H_xm = torch_mod.zeros((d, d), dtype=torch_mod.float64, device=dev_t)
        n_t = 0
        for i0 in range(0, n_seq, mb):
            hm = _hm_mb(
                i0,
                min(i0 + mb, n_seq),
                ple_dev_q,
                ha_norm_dev,
                ha_dn_q,
                ha_up_q,
                ha_inj_dev,
                wmix_q,
            )
            xm, _ = capture.hc_forward(
                hm, hm_norm_dev, hm_dn_q, hm_up_q, hm_inj_dev, cfg, delta=norm_delta
            )
            xm2 = xm.reshape(-1, d).float()
            H_xm.add_((xm2.T @ xm2).double())
            n_t += int(xm2.shape[0])
            del hm, xm, xm2
        H_xm /= max(float(n_t), 1.0)

        rtr = _src("mlp.gate.weight")
        if int(rtr.shape[0]) != int(perm_l.size):
            raise AssertionError(
                f"L{layer_idx:02d} router rows {rtr.shape[0]} != perm len {perm_l.size}"
            )
        rtr_perm = np.ascontiguousarray(rtr[perm_l], dtype="<u2")
        tensors[f"{tpfx}mlp.gate.weight"] = tensor_entry(rtr_perm, "BF16")
        w_sg_raw = _src("mlp.shared_expert_gate.weight")
        tensors[f"{tpfx}mlp.shared_expert_gate.weight"] = tensor_entry(w_sg_raw, "BF16")

        sh_q: dict[str, Any] = {}
        for proj in ("gate_proj", "up_proj"):
            tbase = f"{tpfx}mlp.shared_expert.{proj}"
            fk = f"mlp.shared_expert.{proj}"
            w_dev, _ = emit_trunk_matrix(
                tensors,
                tbase,
                f"shared_expert.{proj}",
                _src(f"{fk}.weight"),
                codec=l_trunk,
                gs=policy.trunk_group_size,
                qz_k6=qz_k6,
                torch_mod=torch_mod,
                device=dev_t,
                H_orig=H_xm,
                out_fisher=_f_for(fk),
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                polish_scales=polish_scales,
                affine_gptq=affine_gptq,
                dec_stq_dev=_dec_stq_dev,
                dec_aff_dev=_dec_aff_dev,
                sqnrs=sqnrs,
                cs_summary=cs_summary,
                polish_summary=polish_summary,
                gptq_ratios=gptq_ratios,
                return_dev=True,
            )
            sh_q[proj] = w_dev
        del H_xm

        H_shd = torch_mod.zeros((sh_i, sh_i), dtype=torch_mod.float64, device=dev_t)
        n_t = 0
        for i0 in range(0, n_seq, mb):
            hm = _hm_mb(
                i0,
                min(i0 + mb, n_seq),
                ple_dev_q,
                ha_norm_dev,
                ha_dn_q,
                ha_up_q,
                ha_inj_dev,
                wmix_q,
            )
            xm, _ = capture.hc_forward(
                hm, hm_norm_dev, hm_dn_q, hm_up_q, hm_inj_dev, cfg, delta=norm_delta
            )
            xm_b = xm.reshape(-1, d).bfloat16()
            sh_mid = (
                F.silu((xm_b @ sh_q["gate_proj"].T).float()) * (xm_b @ sh_q["up_proj"].T).float()
            )
            H_shd.add_((sh_mid.T @ sh_mid).double())
            n_t += int(sh_mid.shape[0])
            del hm, xm, xm_b, sh_mid
        H_shd /= max(float(n_t), 1.0)

        fk = "mlp.shared_expert.down_proj"
        tbase = f"{tpfx}{fk}"
        w_shd, _ = emit_trunk_matrix(
            tensors,
            tbase,
            "shared_expert.down_proj",
            _src(f"{fk}.weight"),
            codec=l_trunk,
            gs=policy.trunk_group_size,
            qz_k6=qz_k6,
            torch_mod=torch_mod,
            device=dev_t,
            H_orig=H_shd,
            out_fisher=_f_for(fk),
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            polish_scales=polish_scales,
            affine_gptq=affine_gptq,
            dec_stq_dev=_dec_stq_dev,
            dec_aff_dev=_dec_aff_dev,
            sqnrs=sqnrs,
            cs_summary=cs_summary,
            polish_summary=polish_summary,
            gptq_ratios=gptq_ratios,
            return_dev=True,
        )
        sh_q["down_proj"] = w_shd
        del H_shd

        stage_a_exp = _decode_stage_a_experts_to_device(
            stage_a_dir,
            layer_idx,
            cfg,
            torch_mod,
            dev_t,
            stq_cache,
            allowed_read_roots=allowed_read_roots,
        )
        if stage_a_exp is None:
            raise FileNotFoundError(
                f"Stage A expert shard missing for L{layer_idx:02d}: {stage_a_dir / f'experts_L{layer_idx:02d}.safetensors'}"
            )
        W_gu_dev, W_dn_dev = stage_a_exp
        w_rtr_dev = capture._u16_to_bf16_tensor(rtr_perm, torch_mod, dev_t)
        w_sg_dev = capture._u16_to_bf16_tensor(w_sg_raw, torch_mod, dev_t)

        for i0 in range(0, n_seq, mb):
            i1 = min(i0 + mb, n_seq)
            hm = _hm_mb(i0, i1, ple_dev_q, ha_norm_dev, ha_dn_q, ha_up_q, ha_inj_dev, wmix_q)
            xm, im = capture.hc_forward(
                hm, hm_norm_dev, hm_dn_q, hm_up_q, hm_inj_dev, cfg, delta=norm_delta
            )
            bm = capture.moe_forward(
                xm,
                w_rtr_dev,
                W_gu_dev,
                W_dn_dev,
                sh_q["gate_proj"],
                sh_q["up_proj"],
                sh_q["down_proj"],
                w_sg_dev,
                topk=int(cfg["num_experts_per_tok"]),
                norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
            )
            h_cal[i0:i1] = capture._bf16_tensor_to_u16(capture.hc_write(hm, bm, im), torch_mod)
            del hm, xm, im, bm

        del W_gu_dev, W_dn_dev, w_rtr_dev, w_sg_dev, sh_q, hm_norm_dev, hm_inj_dev, hm_dn_q, hm_up_q
        del wmix_q, ha_norm_dev, ha_inj_dev, ha_dn_q, ha_up_q, ple_dev_q

    sz = write_safetensors_atomic(out_st, tensors, allowed_write_roots=allowed_write_roots)
    rec = {
        "layer": int(layer_idx),
        "safetensors_file": out_st.name,
        "safetensors_bytes": int(sz),
        "n_tensors": len(tensors),
        "perm_sha256": perm_sha,
        "stage_a_sig": stage_a_sig,
        "stage_a_experts_used": True,
        "upstream_sig": upstream_sig,
        "source_norms_already_folded": bool(source_norms_already_folded),
        **({"norm_convention": norm_conv} if norm_conv != "plus_one_bf16" else {}),
        "calibrated": True,
        "calib_seqs": int(want_calib_seqs or n_seq),
        "calib_selector": calib_selector,
        "calib_digest": calib_digest,
        "cs_svh_enabled": bool(use_cs_svh),
        "cs_mode": cs_mode if use_cs_svh else None,
        "cs_max_block_rms": float(cs_max_block_rms)
        if (use_cs_svh and str(cs_mode) == "global_capped")
        else None,
        "fisher_digest": fisher_digest,
        "cs_eps": float(cs_eps) if use_cs_svh else None,
        "cs_svh_summary": cs_summary if use_cs_svh else None,
        "sequential_quant_path": True,
        "affine_gptq": bool(affine_gptq),
        "gptq_h_ratios": gptq_ratios if affine_gptq else None,
        "polish_scales": bool(polish_scales),
        "polish_summary": polish_summary if polish_scales else None,
        "sqnr_db": sqnrs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_mk, rec, allowed_write_roots=allowed_write_roots)
    _write_stage_b_sidecar(
        sidecar_p, out_st, out_mk, bf16_sig, codec_sig, allowed_write_roots=allowed_write_roots
    )
    return h_cal, rec
