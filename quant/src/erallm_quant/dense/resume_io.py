"""Stage B source reading, calibration selection, Hessian capture, Stage A decoding, and resume sidecar checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import calib, capture, hessian, seq
from erallm_quant._deps import require_torch_nn_functional
from erallm_quant.export import (
    atomic_write_json,
    file_sha256,
    fold_rmsnorm_plus_one_u16,
    is_rmsnorm_plus_one_key,
    pack_affine_bf16_u16,
    tensor_entry,
)

from .quant_ops import pack_affine_gptq_bf16_u16
from .stage_a import CALIB_SELECTOR_VERSION


def _read_source_bf16_u16(
    reader: capture.ShardedSafetensorsReader, candidates: tuple[str, ...]
) -> np.ndarray:
    """Read BF16 (or F32/F16 cast to BF16) weight from first matching candidate key."""
    for key in candidates:
        if key in reader.weight_map:
            hdr, _, _ = reader._get_shard(reader.weight_map[key])
            dt = hdr[key]["dtype"]
            if dt == "BF16":
                return reader.read_tensor(key, expected_dtype="BF16")
            if dt == "F32":
                arr = reader.read_tensor(key, expected_dtype="F32")
                return capture.f32_to_bf16_u16(arr)
            if dt == "F16":
                arr = reader.read_tensor(key, expected_dtype="F16")
                return capture.f32_to_bf16_u16(arr.astype(np.float32))
            raise ValueError(f"{key}: unsupported source float dtype {dt}")
    raise KeyError(f"none of candidate keys found in source checkpoint: {candidates}")


def _maybe_fold_norm(
    arr_u16: np.ndarray,
    target_key: str,
    source_norms_already_folded: bool,
    *,
    norm_convention: str = "plus_one_bf16",
) -> np.ndarray:
    if norm_convention == "zero_centred":
        if source_norms_already_folded and is_rmsnorm_plus_one_key(target_key):
            raise ValueError(
                f"{target_key}: norm_convention='zero_centred' requires unfolded HF source norms "
                "(source_norms_already_folded=True is incompatible)"
            )
        return np.ascontiguousarray(arr_u16, dtype="<u2")
    if norm_convention != "plus_one_bf16":
        raise ValueError(f"unsupported norm_convention={norm_convention!r}")
    if (not source_norms_already_folded) and is_rmsnorm_plus_one_key(target_key):
        return fold_rmsnorm_plus_one_u16(arr_u16)
    return np.ascontiguousarray(arr_u16, dtype="<u2")


def _domain_row_order(domain: str, n_rows: int) -> list[int]:
    if domain == "multilingual" and n_rows >= 6 and (n_rows % 6) == 0:
        blk = n_rows // 6
        return [b * blk + j for j in range(blk) for b in range(6)]
    return list(range(n_rows))


def _select_calib_sequences(
    infra_dir: Path,
    max_seqs: int,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> np.ndarray:
    """Select balanced calibration sequences round-robin across all 7 calib4x_ml domains (max S <= 512)."""
    cal_ml, _ = calib.load_calib4x_ml(infra_dir, allowed_read_roots=allowed_read_roots)
    if max_seqs <= 0:
        return np.empty((0, 512), dtype=np.int64)
    seqs: list[np.ndarray] = []
    order_by_dom = {d: _domain_row_order(d, int(cal_ml[d].shape[0])) for d in calib.CAL_ML_ORDER}
    idx_by_dom = {d: 0 for d in calib.CAL_ML_ORDER}
    while len(seqs) < max_seqs:
        added = False
        for d in calib.CAL_ML_ORDER:
            arr = cal_ml[d]
            pos = idx_by_dom[d]
            ord_d = order_by_dom[d]
            if pos < len(ord_d):
                row_i = ord_d[pos]
                seqs.append(arr[row_i : row_i + 1, : min(512, int(arr.shape[1]))])
                idx_by_dom[d] = pos + 1
                added = True
                if len(seqs) >= max_seqs:
                    break
        if not added:
            break
    return np.ascontiguousarray(np.concatenate(seqs, axis=0), dtype=np.int64)


def _capture_layer_dense_hessians(
    h_u16: np.ndarray,
    ple_u16: np.ndarray | None,
    lw: dict[str, Any],
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    delta: bool = True,
    mb: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run one BF16 layer forward while accumulating exact FP64 input Grams for every dense STQ site."""
    F = require_torch_nn_functional()

    capture._require_positive_int(mb, "mb")
    dev_t = torch_mod.device(device)
    hessian._check_cuda_tf32_off(dev_t)
    d = int(cfg["hidden_size"])
    sh_i = int(cfg["shared_expert_intermediate_size"])
    is_linear = bool(lw["is_linear"])
    out_in_dim = (
        int(cfg["linear_num_value_heads"]) * int(cfg["linear_value_head_dim"])
        if is_linear
        else int(cfg["num_attention_heads"]) * int(cfg["head_dim"])
    )
    H_xa = torch_mod.zeros((d, d), dtype=torch_mod.float64, device=dev_t)
    H_out = torch_mod.zeros((out_in_dim, out_in_dim), dtype=torch_mod.float64, device=dev_t)
    H_xm = torch_mod.zeros((d, d), dtype=torch_mod.float64, device=dev_t)
    H_shd = torch_mod.zeros((sh_i, sh_i), dtype=torch_mod.float64, device=dev_t)
    n_tok = 0
    h_next = np.empty_like(h_u16)

    with torch_mod.no_grad():
        for i0 in range(0, int(h_u16.shape[0]), mb):
            i1 = min(i0 + mb, int(h_u16.shape[0]))
            hb = capture._u16_to_bf16_tensor(h_u16[i0:i1], torch_mod, dev_t).float()
            if lw.get("has_ple") and ple_u16 is not None:
                pb = capture._u16_to_bf16_tensor(ple_u16[i0:i1], torch_mod, dev_t).float()
                hb = hb + capture.ple_forward(hb, pb, lw["ple"], cfg, delta=delta)
                del pb
            xa, ia = capture.hc_forward(
                hb, lw["ha_norm"], lw["ha_dn"], lw["ha_up"], lw["ha_inj"], cfg, delta=delta
            )
            xa2 = xa.reshape(-1, d).double()
            H_xa.addmm_(xa2.T, xa2)
            n_tok += int(xa2.shape[0])
            del xa2

            wmix = lw["mix"]
            if is_linear:
                nk, nv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
                dk, dv = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
                klen = int(cfg["linear_conv_kernel_dim"])
                key_dim = nk * dk
                conv_dim = 2 * key_dim + nv * dv
                bsz, seq_len, _ = xa.shape
                mixed_qkv = (xa.bfloat16() @ wmix["in_proj_qkv"].bfloat16().T).float()
                cw = wmix["conv1d"].reshape(conv_dim, 1, klen).float()
                conv_out = F.silu(
                    F.conv1d(
                        F.pad(mixed_qkv.transpose(1, 2), (klen - 1, 0)), cw, groups=conv_dim
                    ).transpose(1, 2)
                )
                z = (
                    (xa.bfloat16() @ wmix["in_proj_z"].bfloat16().T)
                    .float()
                    .reshape(bsz, seq_len, nv, dv)
                )
                b_g = (xa.bfloat16() @ wmix["in_proj_b"].bfloat16().T).float()
                a_g = (xa.bfloat16() @ wmix["in_proj_a"].bfloat16().T).float()
                q = conv_out[:, :, :key_dim].reshape(bsz, seq_len, nk, dk)
                k = conv_out[:, :, key_dim : 2 * key_dim].reshape(bsz, seq_len, nk, dk)
                v = conv_out[:, :, 2 * key_dim :].reshape(bsz, seq_len, nv, dv)
                q = (
                    q
                    * torch_mod.rsqrt(torch_mod.sum(q * q, dim=-1, keepdim=True) + 1e-6)
                    * (dk**-0.5)
                )
                k = k * torch_mod.rsqrt(torch_mod.sum(k * k, dim=-1, keepdim=True) + 1e-6)
                g = torch_mod.exp(
                    -torch_mod.exp(wmix["A_log"].float())[None, None, :]
                    * F.softplus(a_g + wmix["dt_bias"].float()[None, None, :])
                )
                beta = torch_mod.sigmoid(b_g)
                yc = (
                    capture.gdn_recurrence_triton(q, k, v, g, beta)
                    if xa.is_cuda
                    else capture.gdn_recurrence_torch(q, k, v, g, beta)
                )
                act = str(cfg.get("output_gate_type", "sigmoid"))
                out_in = capture.rms_gated(
                    yc, z, wmix["norm"], float(cfg["rms_norm_eps"]), activation=act
                ).reshape(bsz, seq_len, nv * dv)
                o2 = out_in.reshape(-1, out_in_dim).double()
                H_out.addmm_(o2.T, o2)
                ba = (out_in.bfloat16() @ wmix["out_proj"].bfloat16().T).float()
                del mixed_qkv, conv_out, z, b_g, a_g, q, k, v, g, beta, yc, out_in, o2
            else:
                nq, nkv, hd = (
                    int(cfg["num_attention_heads"]),
                    int(cfg["num_key_value_heads"]),
                    int(cfg["head_dim"]),
                )
                eps = float(cfg["rms_norm_eps"])
                rp = cfg["rope_parameters"]
                rot_dim = int(hd * float(rp["partial_rotary_factor"]))
                theta = float(rp["rope_theta"])
                bsz, seq_len, _ = xa.shape
                qp = (
                    (xa.bfloat16() @ wmix["q_proj"].bfloat16().T)
                    .float()
                    .reshape(bsz, seq_len, nq, 2 * hd)
                )
                queries = capture.apply_partial_rope(
                    capture.rms1p(qp[..., :hd], wmix["q_norm"], eps, delta=delta).transpose(1, 2),
                    rot_dim,
                    theta,
                )
                gate = qp[..., hd:].reshape(bsz, seq_len, nq * hd)
                keys = capture.apply_partial_rope(
                    capture.rms1p(
                        (xa.bfloat16() @ wmix["k_proj"].bfloat16().T)
                        .float()
                        .reshape(bsz, seq_len, nkv, hd),
                        wmix["k_norm"],
                        eps,
                        delta=delta,
                    ).transpose(1, 2),
                    rot_dim,
                    theta,
                )
                values = (
                    (xa.bfloat16() @ wmix["v_proj"].bfloat16().T)
                    .float()
                    .reshape(bsz, seq_len, nkv, hd)
                    .transpose(1, 2)
                )
                gqa = nq // nkv
                o = F.scaled_dot_product_attention(
                    queries,
                    keys.repeat_interleave(gqa, dim=1),
                    values.repeat_interleave(gqa, dim=1),
                    is_causal=True,
                )
                o_flat = o.transpose(1, 2).reshape(bsz, seq_len, nq * hd) * torch_mod.sigmoid(gate)
                o2 = o_flat.reshape(-1, out_in_dim).double()
                H_out.addmm_(o2.T, o2)
                ba = (o_flat.bfloat16() @ wmix["o_proj"].bfloat16().T).float()
                del qp, queries, gate, keys, values, o, o_flat, o2

            hm = capture.hc_write(hb, ba, ia)
            xm, im = capture.hc_forward(
                hm, lw["hm_norm"], lw["hm_dn"], lw["hm_up"], lw["hm_inj"], cfg, delta=delta
            )
            xm2 = xm.reshape(-1, d).double()
            H_xm.addmm_(xm2.T, xm2)
            xm_bf16 = xm.reshape(-1, d).bfloat16()
            sh_mid = (
                F.silu((xm_bf16 @ lw["w_shg"].bfloat16().T).float())
                * (xm_bf16 @ lw["w_shu"].bfloat16().T).float()
            )
            sm2 = sh_mid.double()
            H_shd.addmm_(sm2.T, sm2)
            del xm2, xm_bf16, sh_mid, sm2

            bm = capture.moe_forward(
                xm,
                lw["w_rtr"],
                lw["W_gu"],
                lw["W_dn"],
                lw["w_shg"],
                lw["w_shu"],
                lw["w_shd"],
                lw["w_sg"],
                topk=int(cfg["num_experts_per_tok"]),
                norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
            )
            ho = capture.hc_write(hm, bm, im)
            h_next[i0:i1] = capture._bf16_tensor_to_u16(ho, torch_mod)
            del hb, xa, ia, ba, hm, xm, im, bm, ho

    scale = 1.0 / max(float(n_tok), 1.0)
    return h_next, {
        "xa": H_xa * scale,
        "out": H_out * scale,
        "xm": H_xm * scale,
        "shd": H_shd * scale,
    }


def _pack_affine_dict(
    dst: dict[str, tuple[str, list[int], bytes]],
    base: str,
    w_u16: np.ndarray,
    bits: int,
    gs: int,
    *,
    H_orig: Any | None = None,
    damp: float = 0.01,
    torch_mod: Any | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    p = (
        pack_affine_gptq_bf16_u16(
            w_u16, H_orig, bits=bits, group_size=gs, damp=damp, torch_mod=torch_mod, device=device
        )
        if H_orig is not None
        else pack_affine_bf16_u16(w_u16, bits=bits, group_size=gs)
    )
    dst[f"{base}.weight"] = tensor_entry(p["weight"], "U32")
    dst[f"{base}.scales"] = tensor_entry(p["scales"], "BF16")
    dst[f"{base}.biases"] = tensor_entry(p["biases"], "BF16")
    return p


def _pack_stq_dict(
    dst: dict[str, tuple[str, list[int], bytes]], base: str, qrec: dict[str, Any]
) -> None:
    dst[f"{base}.trellis"] = tensor_entry(qrec["trellis"], "U16")
    dst[f"{base}.suh"] = tensor_entry(qrec["suh"], "F16")
    dst[f"{base}.svh"] = tensor_entry(qrec["svh"], "F16")


def _file_content_sig(path: Path | None) -> str:
    if path is None:
        return "none"
    p = Path(path)
    if not p.is_file():
        return f"missing:{p.name}"
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()[:16]


def _read_json_if_valid(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _stage_a_experts_sig(stage_a_dir: Path, layer_idx: int) -> str | None:
    perm_p = stage_a_dir / f"perm_L{layer_idx:02d}.json"
    exp_p = stage_a_dir / f"experts_L{layer_idx:02d}.safetensors"
    if not exp_p.is_file():
        return None
    parts: list[str] = []
    if perm_p.is_file():
        pr = _read_json_if_valid(perm_p)
        if pr is not None and pr.get("marker_sha256"):
            parts.append(f"m={pr['marker_sha256']}")
    parts.append(f"f={_file_content_sig(exp_p)}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _decode_stage_a_experts_to_device(
    stage_a_dir: Path,
    layer_idx: int,
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    stq_cache: seq.StqTorchDecodeCache,
    batch_chunk: int = 32,
    col_chunk: int = 8192,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[Any, Any] | None:
    """Decode Stage A ragged `experts_L{l:02d}.safetensors` directly to device BF16 `(W_gu, W_dn)`."""
    exp_p = stage_a_dir / f"experts_L{layer_idx:02d}.safetensors"
    if not exp_p.is_file():
        return None
    ne = int(cfg["num_experts"])
    d = int(cfg["hidden_size"])
    mi = int(cfg["moe_intermediate_size"])
    lp = f"language_model.model.layers.{layer_idx}."
    sw = f"{lp}mlp.switch_mlp."
    eff_roots = tuple(allowed_read_roots) or (stage_a_dir.resolve(strict=False),)

    with capture.ShardedSafetensorsReader.from_single_file(
        exp_p, allowed_read_roots=eff_roots
    ) as rr:
        W_gu = np.empty((ne, 2 * mi, d), dtype=np.uint16)
        W_dn = np.empty((ne, d, mi), dtype=np.uint16)
        gi = 0
        e_cur = 0
        while f"{sw}gate_proj.g{gi}.trellis" in rr.weight_map:
            tr_g = rr.read_tensor(f"{sw}gate_proj.g{gi}.trellis", "U16")
            su_g = rr.read_tensor(f"{sw}gate_proj.g{gi}.suh", "F16")
            sv_g = rr.read_tensor(f"{sw}gate_proj.g{gi}.svh", "F16")
            tr_u = rr.read_tensor(f"{sw}up_proj.g{gi}.trellis", "U16")
            su_u = rr.read_tensor(f"{sw}up_proj.g{gi}.suh", "F16")
            sv_u = rr.read_tensor(f"{sw}up_proj.g{gi}.svh", "F16")
            tr_d = rr.read_tensor(f"{sw}down_proj.g{gi}.trellis", "U16")
            su_d = rr.read_tensor(f"{sw}down_proj.g{gi}.suh", "F16")
            sv_d = rr.read_tensor(f"{sw}down_proj.g{gi}.svh", "F16")
            eg = int(tr_g.shape[0])
            W_gu[e_cur : e_cur + eg, :mi] = seq.decode_stq_u16_batch_bf16_u16_torch(
                tr_g,
                su_g,
                sv_g,
                torch_mod,
                device,
                batch_chunk=batch_chunk,
                col_chunk=col_chunk,
                cache=stq_cache,
            )
            W_gu[e_cur : e_cur + eg, mi:] = seq.decode_stq_u16_batch_bf16_u16_torch(
                tr_u,
                su_u,
                sv_u,
                torch_mod,
                device,
                batch_chunk=batch_chunk,
                col_chunk=col_chunk,
                cache=stq_cache,
            )
            W_dn[e_cur : e_cur + eg] = seq.decode_stq_u16_batch_bf16_u16_torch(
                tr_d,
                su_d,
                sv_d,
                torch_mod,
                device,
                batch_chunk=batch_chunk,
                col_chunk=col_chunk,
                cache=stq_cache,
            )
            e_cur += eg
            gi += 1
        if e_cur != ne:
            raise AssertionError(f"Stage A L{layer_idx:02d} decoded {e_cur} != {ne} experts")
    return capture._u16_to_bf16_tensor(W_gu, torch_mod, device), capture._u16_to_bf16_tensor(
        W_dn, torch_mod, device
    )


def _load_staged_quant_layer_to_device(
    stage_b_dir: Path,
    stage_a_dir: Path,
    layer_idx: int,
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    stq_cache: seq.StqTorchDecodeCache,
    col_chunk: int = 8192,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Load already-staged `dense_L{l:02d}.safetensors` + `experts_L{l:02d}.safetensors` for exact sequential resume."""
    dense_p = stage_b_dir / f"dense_L{layer_idx:02d}.safetensors"
    exp_p = stage_a_dir / f"experts_L{layer_idx:02d}.safetensors"
    eff_roots = tuple(allowed_read_roots) or (
        stage_b_dir.resolve(strict=False),
        stage_a_dir.resolve(strict=False),
    )
    with capture.ShardedSafetensorsReader.from_files(
        (dense_p, exp_p), allowed_read_roots=eff_roots
    ) as rr:
        hlw = seq.load_exported_layer_host(
            rr,
            layer_idx,
            cfg,
            {"group_size": 64},
            torch_mod=torch_mod,
            device=device,
            stq_cache=stq_cache,
            col_chunk=col_chunk,
        )
    return capture.host_layer_to_device(hlw, torch_mod, device)


def _stage_b_fisher_digest(
    dense_fisher: dict[str, Any] | None,
    *,
    layer_idx: int | None = None,
    root: bool = False,
) -> str | None:
    if dense_fisher is None:
        return None
    if root:
        keys = ["lm_head"] if "lm_head" in dense_fisher else []
    elif layer_idx is not None:
        pfx = f"L{int(layer_idx):02d}."
        keys = sorted(k for k in dense_fisher if k.startswith(pfx))
    else:
        keys = sorted(dense_fisher.keys())
    if not keys:
        return None
    h = hashlib.sha256()
    for k in keys:
        arr = np.ascontiguousarray(dense_fisher[k], dtype=np.float64)
        h.update(k.encode("utf-8"))
        h.update(b":")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b":")
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _verify_stage_b_sidecar(
    sidecar_p: Path,
    st_p: Path,
    mk_p: Path,
    want_bf16_sig: str | None,
    want_codec_sig: str | None,
) -> bool:
    if want_bf16_sig is None and want_codec_sig is None:
        return True
    if not sidecar_p.is_file():
        return False
    bind = _read_json_if_valid(sidecar_p)
    if bind is None:
        return False
    if want_bf16_sig is not None and bind.get("bf16_sig") != want_bf16_sig:
        return False
    if want_codec_sig is not None and bind.get("codec_sig") != want_codec_sig:
        return False
    if file_sha256(st_p) != bind.get("out_safetensors_sha256"):
        return False
    return file_sha256(mk_p) == bind.get("out_done_sha256")


def _write_stage_b_sidecar(
    sidecar_p: Path,
    st_p: Path,
    mk_p: Path,
    bf16_sig: str | None,
    codec_sig: str | None,
    *,
    allowed_write_roots: Iterable[str | Path] = (),
) -> None:
    if bf16_sig is None and codec_sig is None:
        return
    atomic_write_json(
        sidecar_p,
        {
            "bf16_sig": bf16_sig,
            "codec_sig": codec_sig,
            "out_safetensors_sha256": file_sha256(st_p),
            "out_done_sha256": file_sha256(mk_p),
        },
        allowed_write_roots=allowed_write_roots,
    )


def _is_stage_b_layer_valid(
    stage_b_dir: Path,
    layer_idx: int,
    perm_sha256: str,
    source_norms_already_folded: bool,
    want_calibrated: bool | None = None,
    want_calib_seqs: int | None = None,
    want_calib_selector: str | None = None,
    want_cs_svh: bool = False,
    want_calib_digest: str | None = None,
    want_fisher_digest: str | None = None,
    want_cs_eps: float | None = None,
    want_sequential_quant_path: bool = False,
    want_affine_gptq: bool = False,
    want_polish_scales: bool = False,
    want_cs_mode: str | None = None,
    want_cs_max_block_rms: float | None = None,
    want_stage_a_sig: str | None = None,
    want_upstream_sig: str | None = None,
    *,
    want_bf16_sig: str | None = None,
    want_codec_sig: str | None = None,
) -> dict[str, Any] | None:
    st_p = stage_b_dir / f"dense_L{layer_idx:02d}.safetensors"
    mk_p = stage_b_dir / f"done_L{layer_idx:02d}.json"
    if not st_p.is_file():
        return None
    prev = _read_json_if_valid(mk_p)
    if prev is None:
        return None
    if prev.get("perm_sha256") != perm_sha256:
        return None
    if "source_norms_already_folded" not in prev or bool(
        prev["source_norms_already_folded"]
    ) != bool(source_norms_already_folded):
        return None
    if want_calibrated is not None and bool(prev.get("calibrated")) != bool(want_calibrated):
        return None
    if bool(prev.get("cs_svh_enabled", False)) != bool(want_cs_svh):
        return None
    if bool(prev.get("sequential_quant_path", False)) != bool(want_sequential_quant_path):
        return None
    if bool(prev.get("affine_gptq", False)) != bool(want_affine_gptq):
        return None
    if bool(prev.get("polish_scales", False)) != bool(want_polish_scales):
        return None
    if want_cs_svh:
        if want_fisher_digest is not None and prev.get("fisher_digest") != want_fisher_digest:
            return None
        if want_cs_eps is not None:
            prev_eps = prev.get("cs_eps")
            if prev_eps is None or abs(float(prev_eps) - float(want_cs_eps)) > 1e-12:
                return None
        if want_cs_mode is not None and prev.get("cs_mode", "block128") != str(want_cs_mode):
            return None
        if want_cs_max_block_rms is not None and str(want_cs_mode) == "global_capped":
            prev_mbr = prev.get("cs_max_block_rms")
            if prev_mbr is None or abs(float(prev_mbr) - float(want_cs_max_block_rms)) > 1e-12:
                return None
    if want_sequential_quant_path:
        if want_stage_a_sig is not None and prev.get("stage_a_sig") != want_stage_a_sig:
            return None
        if want_upstream_sig is not None and prev.get("upstream_sig") != want_upstream_sig:
            return None
    exp_sel = want_calib_selector or CALIB_SELECTOR_VERSION
    if want_calib_seqs is not None and int(want_calib_seqs) > 0:
        if prev.get("calib_seqs") != int(want_calib_seqs) or prev.get("calib_selector") != exp_sel:
            return None
        if want_calib_digest is not None and prev.get("calib_digest") != want_calib_digest:
            return None
    if not _verify_stage_b_sidecar(
        stage_b_dir / f".resume_stage_b_L{layer_idx:02d}.json",
        st_p,
        mk_p,
        want_bf16_sig,
        want_codec_sig,
    ):
        return None
    return prev


def _is_stage_b_root_valid(
    stage_b_dir: Path,
    embed_bits: int,
    source_norms_already_folded: bool,
    want_calibrated: bool | None = None,
    want_calib_seqs: int | None = None,
    want_calib_selector: str | None = None,
    want_cs_svh: bool = False,
    want_calib_digest: str | None = None,
    want_fisher_digest: str | None = None,
    want_cs_eps: float | None = None,
    want_sequential_quant_path: bool = False,
    want_affine_gptq: bool = False,
    want_polish_scales: bool = False,
    want_cs_mode: str | None = None,
    want_cs_max_block_rms: float | None = None,
    want_stage_a_all_sig: str | None = None,
    want_upstream_sig: str | None = None,
    *,
    want_bf16_sig: str | None = None,
    want_codec_sig: str | None = None,
) -> dict[str, Any] | None:
    st_p = stage_b_dir / "root.safetensors"
    mk_p = stage_b_dir / "done_root.json"
    if not st_p.is_file():
        return None
    prev = _read_json_if_valid(mk_p)
    if prev is None:
        return None
    if prev.get("embed_bits") != int(embed_bits):
        return None
    if "source_norms_already_folded" not in prev or bool(
        prev["source_norms_already_folded"]
    ) != bool(source_norms_already_folded):
        return None
    if want_calibrated is not None and bool(prev.get("lm_head_calibrated")) != bool(
        want_calibrated
    ):
        return None
    if bool(prev.get("cs_svh_enabled", False)) != bool(want_cs_svh):
        return None
    if bool(prev.get("sequential_quant_path", False)) != bool(want_sequential_quant_path):
        return None
    if bool(prev.get("affine_gptq", False)) != bool(want_affine_gptq):
        return None
    if bool(prev.get("polish_scales", False)) != bool(want_polish_scales):
        return None
    if want_cs_svh:
        if want_fisher_digest is not None and prev.get("fisher_digest") != want_fisher_digest:
            return None
        if want_cs_eps is not None:
            prev_eps = prev.get("cs_eps")
            if prev_eps is None or abs(float(prev_eps) - float(want_cs_eps)) > 1e-12:
                return None
        if want_cs_mode is not None and prev.get("cs_mode", "block128") != str(want_cs_mode):
            return None
        if want_cs_max_block_rms is not None and str(want_cs_mode) == "global_capped":
            prev_mbr = prev.get("cs_max_block_rms")
            if prev_mbr is None or abs(float(prev_mbr) - float(want_cs_max_block_rms)) > 1e-12:
                return None
    if want_sequential_quant_path:
        if want_stage_a_all_sig is not None and prev.get("stage_a_all_sig") != want_stage_a_all_sig:
            return None
        if want_upstream_sig is not None and prev.get("upstream_sig") != want_upstream_sig:
            return None
    exp_sel = want_calib_selector or CALIB_SELECTOR_VERSION
    if want_calib_seqs is not None and int(want_calib_seqs) > 0:
        if prev.get("calib_seqs") != int(want_calib_seqs) or prev.get("calib_selector") != exp_sel:
            return None
        if want_calib_digest is not None and prev.get("calib_digest") != want_calib_digest:
            return None
    if not _verify_stage_b_sidecar(
        stage_b_dir / ".resume_stage_b_root.json", st_p, mk_p, want_bf16_sig, want_codec_sig
    ):
        return None
    return prev


def _is_stage_b_mtp_valid(
    stage_b_dir: Path,
    mtp_expert_bpw: float,
    mtp_layer0_dense: str,
    source_norms_already_folded: bool,
    *,
    want_bf16_sig: str | None = None,
    want_codec_sig: str | None = None,
) -> dict[str, Any] | None:
    st_p = stage_b_dir / "mtp.safetensors"
    mk_p = stage_b_dir / "done_mtp.json"
    if not st_p.is_file():
        return None
    prev = _read_json_if_valid(mk_p)
    if prev is None:
        return None
    if prev.get("mtp_expert_bpw") != float(mtp_expert_bpw):
        return None
    if prev.get("mtp_layer0_dense") != str(mtp_layer0_dense):
        return None
    if "source_norms_already_folded" not in prev or bool(
        prev["source_norms_already_folded"]
    ) != bool(source_norms_already_folded):
        return None
    if not _verify_stage_b_sidecar(
        stage_b_dir / ".resume_stage_b_mtp.json", st_p, mk_p, want_bf16_sig, want_codec_sig
    ):
        return None
    return prev
