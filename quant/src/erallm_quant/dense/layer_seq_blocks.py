"""Sub-block helpers extracted verbatim from `layer_seq._export_single_main_layer_stage_b_seq_quant`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from erallm_quant import capture
from erallm_quant.export import tensor_entry

from .policy import emit_aux_matrix, emit_trunk_matrix
from .resume_io import _maybe_fold_norm


def _export_seq_layer_ple(
    *,
    reader: capture.ShardedSafetensorsReader,
    cfg: dict[str, Any],
    spfx: str,
    tpfx: str,
    n_seq: int,
    mb: int,
    ple_u16: np.ndarray | None,
    affine_gptq: bool,
    source_norms_already_folded: bool,
    torch_mod: Any,
    dev_t: Any,
    src_fn: Callable[[str], np.ndarray],
    dec_aff_dev: Callable[[dict[str, Any], int, int], Any],
    tensors: dict[str, tuple[str, list[int], bytes]],
    gptq_ratios: dict[str, float],
    aux_codec: str = "affine",
    aux_gs: int = 64,
    norm_convention: str = "plus_one_bf16",
) -> dict[str, Any] | None:
    H_ple = None
    if aux_codec == "affine" and affine_gptq and ple_u16 is not None:
        ple_d = int(ple_u16.shape[-1])
        H_ple = torch_mod.zeros((ple_d, ple_d), dtype=torch_mod.float64, device=dev_t)
        n_pt = 0
        for i0 in range(0, n_seq, mb):
            pb = (
                capture._u16_to_bf16_tensor(ple_u16[i0 : i0 + mb], torch_mod, dev_t)
                .float()
                .reshape(-1, ple_d)
            )
            H_ple.add_((pb.T @ pb).double())
            n_pt += int(pb.shape[0])
            del pb
        H_ple /= max(float(n_pt), 1.0)
    key_dev = emit_aux_matrix(
        tensors,
        f"{tpfx}ple.key_proj",
        src_fn("ple.key_proj.weight"),
        codec=aux_codec,
        gs=aux_gs,
        affine_gptq=affine_gptq,
        H_orig=H_ple,
        torch_mod=torch_mod,
        device=dev_t,
        dec_aff_dev=(dec_aff_dev if ple_u16 is not None else None),
        gptq_ratios=gptq_ratios,
        ratio_key="ple.key_proj",
    )
    val_dev = emit_aux_matrix(
        tensors,
        f"{tpfx}ple.value_proj",
        src_fn("ple.value_proj.weight"),
        codec=aux_codec,
        gs=aux_gs,
        affine_gptq=affine_gptq,
        H_orig=H_ple,
        torch_mod=torch_mod,
        device=dev_t,
        dec_aff_dev=(dec_aff_dev if ple_u16 is not None else None),
        gptq_ratios=gptq_ratios,
        ratio_key="ple.value_proj",
    )
    del H_ple

    ple_norms_dev: dict[str, Any] = {}
    for nrel, short_k in (
        ("ple.norm_key.weight", "norm_key"),
        ("ple.norm_query.weight", "norm_query"),
        ("ple.norm_conv.weight", "norm_conv"),
    ):
        tk_norm = f"{tpfx}{nrel}"
        folded_n = _maybe_fold_norm(
            src_fn(nrel), tk_norm, source_norms_already_folded, norm_convention=norm_convention
        )
        tensors[tk_norm] = tensor_entry(folded_n, "BF16")
        ple_norms_dev[short_k] = capture._u16_to_bf16_tensor(folded_n, torch_mod, dev_t).float()
    pcw = src_fn("ple.conv1d.weight")
    pcw_packed = np.ascontiguousarray(pcw.reshape(pcw.shape[0], -1, 1), dtype="<u2")
    tensors[f"{tpfx}ple.conv1d.weight"] = tensor_entry(pcw_packed, "BF16")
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
    tensors[f"{tpfx}ple.ple_embedding.ngram_embedding.weight_scale"] = tensor_entry(ws_one, "BF16")

    ple_dev_q: dict[str, Any] | None = None
    if ple_u16 is not None:
        ple_dev_q = {
            "key_proj": key_dev,
            "value_proj": val_dev,
            "conv1d": capture._u16_to_bf16_tensor(pcw_packed, torch_mod, dev_t).float(),
            **ple_norms_dev,
        }
    del ple_norms_dev
    return ple_dev_q


def _export_seq_layer_mixer(
    *,
    is_linear: bool,
    cfg: dict[str, Any],
    tpfx: str,
    eps: float,
    n_seq: int,
    mb: int,
    use_triton: bool,
    affine_gptq: bool,
    source_norms_already_folded: bool,
    qz_k6: Any,
    torch_mod: Any,
    F: Any,
    dev_t: Any,
    H_xa: Any,
    ple_dev_q: Any,
    ha_norm_dev: Any,
    ha_dn_q: Any,
    ha_up_q: Any,
    ha_inj_dev: Any,
    cs_eps: float,
    cs_mode: str,
    cs_max_block_rms: float,
    polish_scales: bool,
    src_fn: Callable[[str], np.ndarray],
    f_for_fn: Callable[..., Any | None],
    dec_stq_dev: Callable[[dict[str, Any]], Any],
    dec_aff_dev: Callable[[dict[str, Any], int, int], Any],
    hb_mb_fn: Callable[[int, int, Any], Any],
    tensors: dict[str, tuple[str, list[int], bytes]],
    sqnrs: dict[str, float],
    cs_summary: dict[str, Any],
    polish_summary: dict[str, Any],
    gptq_ratios: dict[str, float],
    trunk_codec: str = "trellis-w15",
    trunk_gs: int = 64,
    aux_codec: str = "affine",
    norm_convention: str = "plus_one_bf16",
) -> dict[str, Any]:
    norm_delta = norm_convention == "zero_centred"
    wmix_q: dict[str, Any] = {}
    if is_linear:
        for proj in ("in_proj_qkv", "in_proj_z"):
            tbase = f"{tpfx}linear_attn.{proj}"
            fk = f"linear_attn.{proj}"
            w_dev, _ = emit_trunk_matrix(
                tensors,
                tbase,
                fk,
                src_fn(f"linear_attn.{proj}.weight"),
                codec=trunk_codec,
                gs=trunk_gs,
                qz_k6=qz_k6,
                torch_mod=torch_mod,
                device=dev_t,
                H_orig=H_xa,
                out_fisher=f_for_fn(fk),
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                polish_scales=polish_scales,
                affine_gptq=affine_gptq,
                dec_stq_dev=dec_stq_dev,
                dec_aff_dev=dec_aff_dev,
                sqnrs=sqnrs,
                cs_summary=cs_summary,
                polish_summary=polish_summary,
                gptq_ratios=gptq_ratios,
                return_dev=True,
            )
            wmix_q[proj] = w_dev
        for proj in ("in_proj_a", "in_proj_b"):
            wmix_q[proj] = emit_aux_matrix(
                tensors,
                f"{tpfx}linear_attn.{proj}",
                src_fn(f"linear_attn.{proj}.weight"),
                codec=aux_codec,
                gs=128,
                affine_gptq=affine_gptq,
                H_orig=H_xa,
                torch_mod=torch_mod,
                device=dev_t,
                dec_aff_dev=dec_aff_dev,
                gptq_ratios=gptq_ratios,
                ratio_key=f"linear_attn.{proj}",
            )
        del H_xa

        cw = src_fn("linear_attn.conv1d.weight")
        cw_packed = np.ascontiguousarray(cw.reshape(cw.shape[0], -1, 1), dtype="<u2")
        tensors[f"{tpfx}linear_attn.conv1d.weight"] = tensor_entry(cw_packed, "BF16")
        a_log_raw = src_fn("linear_attn.A_log").reshape(-1)
        dt_bias_raw = src_fn("linear_attn.dt_bias").reshape(-1)
        g_norm_raw = src_fn("linear_attn.norm.weight").reshape(-1)
        tensors[f"{tpfx}linear_attn.A_log"] = tensor_entry(a_log_raw, "BF16")
        tensors[f"{tpfx}linear_attn.dt_bias"] = tensor_entry(dt_bias_raw, "BF16")
        tensors[f"{tpfx}linear_attn.norm.weight"] = tensor_entry(g_norm_raw, "BF16")
        wmix_q["conv1d"] = capture._u16_to_bf16_tensor(cw_packed, torch_mod, dev_t).float()
        wmix_q["A_log"] = capture._u16_to_bf16_tensor(a_log_raw, torch_mod, dev_t).float()
        wmix_q["dt_bias"] = capture._u16_to_bf16_tensor(dt_bias_raw, torch_mod, dev_t).float()
        wmix_q["norm"] = capture._u16_to_bf16_tensor(g_norm_raw, torch_mod, dev_t).float()

        nk, nv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
        dk, dv = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
        klen = int(cfg["linear_conv_kernel_dim"])
        key_dim = nk * dk
        conv_dim = 2 * key_dim + nv * dv
        out_in_dim = nv * dv
        H_out = torch_mod.zeros((out_in_dim, out_in_dim), dtype=torch_mod.float64, device=dev_t)
        n_t = 0
        cw_f = wmix_q["conv1d"].reshape(conv_dim, 1, klen)
        act = str(cfg.get("output_gate_type", "sigmoid"))
        for i0 in range(0, n_seq, mb):
            hb = hb_mb_fn(i0, min(i0 + mb, n_seq), ple_dev_q)
            xa, _ = capture.hc_forward(
                hb, ha_norm_dev, ha_dn_q, ha_up_q, ha_inj_dev, cfg, delta=norm_delta
            )
            bsz_b, sl_b, _ = xa.shape
            mixed_qkv = (xa.bfloat16() @ wmix_q["in_proj_qkv"].T).float()
            conv_out = F.silu(
                F.conv1d(
                    F.pad(mixed_qkv.transpose(1, 2), (klen - 1, 0)), cw_f, groups=conv_dim
                ).transpose(1, 2)
            )
            z = (xa.bfloat16() @ wmix_q["in_proj_z"].T).float().reshape(bsz_b, sl_b, nv, dv)
            b_g = (xa.bfloat16() @ wmix_q["in_proj_b"].T).float()
            a_g = (xa.bfloat16() @ wmix_q["in_proj_a"].T).float()
            q_t = conv_out[:, :, :key_dim].reshape(bsz_b, sl_b, nk, dk)
            k_t = conv_out[:, :, key_dim : 2 * key_dim].reshape(bsz_b, sl_b, nk, dk)
            v_t = conv_out[:, :, 2 * key_dim :].reshape(bsz_b, sl_b, nv, dv)
            q_t = (
                q_t
                * torch_mod.rsqrt(torch_mod.sum(q_t * q_t, dim=-1, keepdim=True) + 1e-6)
                * (dk**-0.5)
            )
            k_t = k_t * torch_mod.rsqrt(torch_mod.sum(k_t * k_t, dim=-1, keepdim=True) + 1e-6)
            g_t = torch_mod.exp(
                -torch_mod.exp(wmix_q["A_log"])[None, None, :]
                * F.softplus(a_g + wmix_q["dt_bias"][None, None, :])
            )
            beta_t = torch_mod.sigmoid(b_g)
            yc = (
                capture.gdn_recurrence_triton(q_t, k_t, v_t, g_t, beta_t)
                if use_triton
                else capture.gdn_recurrence_torch(q_t, k_t, v_t, g_t, beta_t)
            )
            out_in = capture.rms_gated(yc, z, wmix_q["norm"], eps, activation=act).reshape(
                -1, out_in_dim
            )
            H_out.add_((out_in.T @ out_in).double())
            n_t += int(out_in.shape[0])
            del hb, xa, mixed_qkv, conv_out, z, b_g, a_g, q_t, k_t, v_t, g_t, beta_t, yc, out_in
        H_out /= max(float(n_t), 1.0)

        fk = "linear_attn.out_proj"
        tbase = f"{tpfx}{fk}"
        w_out, _ = emit_trunk_matrix(
            tensors,
            tbase,
            fk,
            src_fn(f"{fk}.weight"),
            codec=trunk_codec,
            gs=trunk_gs,
            qz_k6=qz_k6,
            torch_mod=torch_mod,
            device=dev_t,
            H_orig=H_out,
            out_fisher=f_for_fn(fk),
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            polish_scales=polish_scales,
            affine_gptq=affine_gptq,
            dec_stq_dev=dec_stq_dev,
            dec_aff_dev=dec_aff_dev,
            sqnrs=sqnrs,
            cs_summary=cs_summary,
            polish_summary=polish_summary,
            gptq_ratios=gptq_ratios,
            return_dev=True,
        )
        wmix_q["out_proj"] = w_out
        del H_out
    else:
        for proj in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"):
            tbase = f"{tpfx}self_attn.{proj}"
            fk = f"self_attn.{proj}"
            w_dev, _ = emit_trunk_matrix(
                tensors,
                tbase,
                fk,
                src_fn(f"self_attn.{proj}.weight"),
                codec=trunk_codec,
                gs=trunk_gs,
                qz_k6=qz_k6,
                torch_mod=torch_mod,
                device=dev_t,
                H_orig=H_xa,
                out_fisher=f_for_fn(fk, optional=(proj == "indexer.index_qk_proj")),
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                polish_scales=polish_scales,
                affine_gptq=affine_gptq,
                dec_stq_dev=dec_stq_dev,
                dec_aff_dev=dec_aff_dev,
                sqnrs=sqnrs,
                cs_summary=cs_summary,
                polish_summary=polish_summary,
                gptq_ratios=gptq_ratios,
                return_dev=(proj in ("q_proj", "k_proj", "v_proj")),
            )
            if proj in ("q_proj", "k_proj", "v_proj"):
                wmix_q[proj] = w_dev
        del H_xa

        for nrel in (
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight",
        ):
            tk_norm = f"{tpfx}{nrel}"
            folded_n = _maybe_fold_norm(
                src_fn(nrel), tk_norm, source_norms_already_folded, norm_convention=norm_convention
            )
            tensors[tk_norm] = tensor_entry(folded_n, "BF16")
            if nrel == "self_attn.q_norm.weight":
                wmix_q["q_norm"] = capture._u16_to_bf16_tensor(folded_n, torch_mod, dev_t).float()
            elif nrel == "self_attn.k_norm.weight":
                wmix_q["k_norm"] = capture._u16_to_bf16_tensor(folded_n, torch_mod, dev_t).float()

        nq, nkv, hd = (
            int(cfg["num_attention_heads"]),
            int(cfg["num_key_value_heads"]),
            int(cfg["head_dim"]),
        )
        rp = cfg["rope_parameters"]
        rot_dim = int(hd * float(rp["partial_rotary_factor"]))
        theta = float(rp["rope_theta"])
        out_in_dim = nq * hd
        gqa = nq // nkv
        H_out = torch_mod.zeros((out_in_dim, out_in_dim), dtype=torch_mod.float64, device=dev_t)
        n_t = 0
        for i0 in range(0, n_seq, mb):
            hb = hb_mb_fn(i0, min(i0 + mb, n_seq), ple_dev_q)
            xa, _ = capture.hc_forward(
                hb, ha_norm_dev, ha_dn_q, ha_up_q, ha_inj_dev, cfg, delta=norm_delta
            )
            bsz_b, sl_b, _ = xa.shape
            qp = (xa.bfloat16() @ wmix_q["q_proj"].T).float().reshape(bsz_b, sl_b, nq, 2 * hd)
            queries = capture.apply_partial_rope(
                capture.rms1p(qp[..., :hd], wmix_q["q_norm"], eps, delta=norm_delta).transpose(
                    1, 2
                ),
                rot_dim,
                theta,
            )
            gate = qp[..., hd:].reshape(bsz_b, sl_b, nq * hd)
            keys = capture.apply_partial_rope(
                capture.rms1p(
                    (xa.bfloat16() @ wmix_q["k_proj"].T).float().reshape(bsz_b, sl_b, nkv, hd),
                    wmix_q["k_norm"],
                    eps,
                    delta=norm_delta,
                ).transpose(1, 2),
                rot_dim,
                theta,
            )
            values = (
                (xa.bfloat16() @ wmix_q["v_proj"].T)
                .float()
                .reshape(bsz_b, sl_b, nkv, hd)
                .transpose(1, 2)
            )
            o = F.scaled_dot_product_attention(
                queries,
                keys.repeat_interleave(gqa, dim=1),
                values.repeat_interleave(gqa, dim=1),
                is_causal=True,
            )
            o_flat = (
                o.transpose(1, 2).reshape(bsz_b, sl_b, nq * hd) * torch_mod.sigmoid(gate)
            ).reshape(-1, out_in_dim)
            H_out.add_((o_flat.T @ o_flat).double())
            n_t += int(o_flat.shape[0])
            del hb, xa, qp, queries, gate, keys, values, o, o_flat
        H_out /= max(float(n_t), 1.0)

        fk = "self_attn.o_proj"
        tbase = f"{tpfx}{fk}"
        w_out, _ = emit_trunk_matrix(
            tensors,
            tbase,
            fk,
            src_fn(f"{fk}.weight"),
            codec=trunk_codec,
            gs=trunk_gs,
            qz_k6=qz_k6,
            torch_mod=torch_mod,
            device=dev_t,
            H_orig=H_out,
            out_fisher=f_for_fn(fk),
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            polish_scales=polish_scales,
            affine_gptq=affine_gptq,
            dec_stq_dev=dec_stq_dev,
            dec_aff_dev=dec_aff_dev,
            sqnrs=sqnrs,
            cs_summary=cs_summary,
            polish_summary=polish_summary,
            gptq_ratios=gptq_ratios,
            return_dev=True,
        )
        wmix_q["o_proj"] = w_out
        del H_out
    return wmix_q
