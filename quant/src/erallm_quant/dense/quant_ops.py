"""Affine GPTQ packing, block LDL, STQ tile quantizer builder, Gate-0, and `quantize_matrix_stq_trellis`."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, kernels, seq, trellis
from erallm_quant._deps import require_torch
from erallm_quant.export import (
    TILE,
    TRELLIS_W15_WINDOW,
    TW,
    pack_affine_bf16_u16,
)


def pack_affine_gptq_bf16_u16(
    w_bf16_u16: np.ndarray,
    H_orig: Any | None,
    bits: int = 8,
    group_size: int = 64,
    damp: float = 0.01,
    block_size: int = 128,
    torch_mod: Any = None,
    device: Any = None,
) -> dict[str, Any]:
    """Hessian GPTQ pack into exact LSB-first affine U32 + BF16 scales/biases."""
    rtn_pack: dict[str, Any] = pack_affine_bf16_u16(w_bf16_u16, bits=bits, group_size=group_size)
    if H_orig is None:
        return rtn_pack

    if torch_mod is None:
        torch_mod = require_torch()
    if bits not in (4, 8):
        raise ValueError(f"affine bits must be 4 or 8, got {bits}")
    if group_size not in (32, 64, 128):
        raise ValueError(f"affine group_size must be 32, 64, or 128, got {group_size}")

    w_f32 = capture.bf16_u16_to_f32(w_bf16_u16)
    n_rows, k_cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if k_cols % group_size != 0:
        raise ValueError(f"K={k_cols} not divisible by group_size={group_size}")
    ng = k_cols // group_size
    qmax = float((1 << bits) - 1)
    per = 32 // bits
    eff_blk = max(group_size, (int(block_size) // group_size) * group_size)

    dev = (
        device
        if device is not None
        else (H_orig.device if hasattr(H_orig, "device") else torch_mod.device("cpu"))
    )
    hessian._check_cuda_tf32_off(dev, H_orig)
    with torch_mod.no_grad():
        W_orig = torch_mod.from_numpy(np.ascontiguousarray(w_f32, dtype=np.float64)).to(dev)
        H = torch_mod.as_tensor(H_orig, dtype=torch_mod.float64, device=dev)
        if tuple(H.shape) != (k_cols, k_cols):
            raise ValueError(
                f"pack_affine_gptq H_orig shape {tuple(H.shape)} != ({k_cols}, {k_cols})"
            )
        if not bool(torch_mod.isfinite(H).all().item()):
            raise FloatingPointError("pack_affine_gptq_bf16_u16 received non-finite H_orig")
        H = 0.5 * (H + H.T)
        diag_h = torch_mod.diagonal(H)
        live_diag = diag_h > 0.0
        if not bool(live_diag.any().item()):
            return rtn_pack
        mean_diag = float(diag_h[live_diag].mean().item())
        if not math.isfinite(mean_diag) or mean_diag <= 1e-30:
            return rtn_pack

        H_work = H.clone()
        dead = ~live_diag
        if bool(dead.any().item()):
            H_work[dead, dead] = mean_diag

        eye = torch_mod.eye(k_cols, dtype=torch_mod.float64, device=dev)
        Hinv_u = None
        for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
            Hd = H_work + (float(damp) * mult * mean_diag) * eye
            try:
                L = torch_mod.linalg.cholesky(Hd)
                L_inv = torch_mod.linalg.solve_triangular(L, eye, upper=False)
                H_inv = L_inv.T @ L_inv
                H_inv = 0.5 * (H_inv + H_inv.T)
                Hinv_u = torch_mod.linalg.cholesky(H_inv, upper=True)
                del L, L_inv, H_inv
                break
            except RuntimeError:
                continue
        if Hinv_u is None or not bool(torch_mod.isfinite(Hinv_u).all().item()):
            return rtn_pack

        W = W_orig.clone()
        W_q_dec = torch_mod.empty_like(W)
        q_codes = torch_mod.empty((n_rows, k_cols), dtype=torch_mod.int64, device=dev)
        scales_u16_t = torch_mod.empty((n_rows, ng), dtype=torch_mod.int16, device=dev)
        biases_u16_t = torch_mod.empty((n_rows, ng), dtype=torch_mod.int16, device=dev)

        for i1 in range(0, k_cols, eff_blk):
            i2 = min(i1 + eff_blk, k_cols)
            cnt = i2 - i1
            W1 = W[:, i1:i2].clone()
            Err1 = torch_mod.zeros_like(W1)
            Hinv1 = Hinv_u[i1:i2, i1:i2]
            b_cur = s_cur = safe_s = None

            for j in range(cnt):
                col = i1 + j
                if (col % group_size) == 0:
                    g_idx = col // group_size
                    grp_w = W1[:, j : j + group_size]
                    vmin = grp_w.min(dim=1).values
                    vmax = grp_w.max(dim=1).values
                    b_bf16 = vmin.float().to(torch_mod.bfloat16)
                    s_bf16 = ((vmax - vmin).float() / float(qmax)).to(torch_mod.bfloat16)
                    biases_u16_t[:, g_idx] = b_bf16.view(torch_mod.int16)
                    scales_u16_t[:, g_idx] = s_bf16.view(torch_mod.int16)
                    b_cur = b_bf16.double()
                    s_cur = s_bf16.double()
                    safe_s = torch_mod.where(s_cur > 0.0, s_cur, torch_mod.ones_like(s_cur))

                assert b_cur is not None and s_cur is not None and safe_s is not None
                w_col = W1[:, j]
                q_int = torch_mod.where(
                    s_cur > 0.0,
                    torch_mod.round((w_col - b_cur) / safe_s).clamp(0.0, qmax),
                    torch_mod.zeros_like(w_col),
                )
                q_val = s_cur * q_int + b_cur
                q_codes[:, col] = q_int.to(torch_mod.int64)
                W_q_dec[:, col] = q_val
                d_jj = Hinv1[j, j].clamp(min=1e-30)
                err_j = (w_col - q_val) / d_jj
                Err1[:, j] = err_j
                if j + 1 < cnt:
                    W1[:, j + 1 :].sub_(err_j[:, None] * Hinv1[j, j + 1 :][None, :])

            if i2 < k_cols:
                W[:, i2:].sub_(Err1 @ Hinv_u[i1:i2, i2:])
            del W1, Err1

        q_np = q_codes.detach().cpu().numpy().astype(np.uint32).reshape(n_rows, k_cols // per, per)
        scales_u16 = scales_u16_t.detach().cpu().numpy().view(np.uint16).astype("<u2")
        biases_u16 = biases_u16_t.detach().cpu().numpy().view(np.uint16).astype("<u2")
        shifts = (np.arange(per, dtype=np.uint32) * np.uint32(bits))[None, None, :]
        packed_u32 = np.ascontiguousarray(
            np.bitwise_or.reduce(q_np << shifts, axis=-1).astype("<u4")
        )
        scales_u16 = np.ascontiguousarray(scales_u16, dtype="<u2")
        biases_u16 = np.ascontiguousarray(biases_u16, dtype="<u2")

        W_gptq_bf16_u16 = seq.dequant_affine_to_bf16_u16_chunked(
            packed_u32, scales_u16, biases_u16, bits=bits, group_size=group_size
        )
        W_gptq_dec = torch_mod.from_numpy(
            capture.bf16_u16_to_f32(W_gptq_bf16_u16).astype(np.float64)
        ).to(dev)
        E_gptq = W_gptq_dec - W_orig
        err_gptq = float(((E_gptq @ H) * E_gptq).sum().item())

        W_rtn_bf16_u16 = seq.dequant_affine_to_bf16_u16_chunked(
            rtn_pack["weight"],
            rtn_pack["scales"],
            rtn_pack["biases"],
            bits=bits,
            group_size=group_size,
        )
        W_rtn_dec = torch_mod.from_numpy(
            capture.bf16_u16_to_f32(W_rtn_bf16_u16).astype(np.float64)
        ).to(dev)
        E_rtn = W_rtn_dec - W_orig
        err_rtn = float(((E_rtn @ H) * E_rtn).sum().item())
        del W_orig, H, H_work, Hinv_u, W, W_q_dec, W_gptq_dec, E_gptq, W_rtn_dec, E_rtn

        if (
            (not math.isfinite(err_gptq))
            or (not math.isfinite(err_rtn))
            or (err_gptq > err_rtn * (1.0 + 1e-12))
        ):
            rtn_pack["gptq_used"] = False
            rtn_pack["gptq_h_ratio"] = 1.0
            return rtn_pack

        return {
            "weight": packed_u32,
            "scales": scales_u16,
            "biases": biases_u16,
            "gptq_used": True,
            "gptq_h_ratio": round(err_gptq / max(err_rtn, 1e-30), 6)
            if err_rtn > 1e-30
            else (1.0 if err_gptq <= 1e-30 else float("inf")),
        }


def _sign_vec_from_seed(n: int, seed: int, torch_mod: Any, device: Any) -> Any:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    s = np.where(rng.integers(0, 2, size=n, dtype=np.int8) == 0, -1.0, 1.0)
    return torch_mod.from_numpy(s).to(device=device, dtype=torch_mod.float64)


def _block_ldl_fp64(
    H: Any, torch_mod: Any, block: int = TILE, damp: float = 0.01
) -> tuple[Any, dict[str, Any]]:
    """Damped block-16 unit lower-triangular LDL^T factorization in FP64 (`H = L @ D @ L^T`)."""
    hessian._check_cuda_tf32_off(H)
    if not bool(torch_mod.isfinite(H).all().item()):
        raise FloatingPointError("_block_ldl_fp64 received non-finite Hessian")
    k = int(H.shape[0])
    dev = H.device
    Hs = 0.5 * (H + H.T)
    diag_mean = float(torch_mod.diag(Hs).mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        return torch_mod.eye(k, dtype=torch_mod.float64, device=dev), {
            "fallback_eye": True,
            "damp_used": 1.0,
        }
    eye = torch_mod.eye(k, dtype=torch_mod.float64, device=dev)
    L_chol = None
    damp_used = damp
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        d_cur = damp * mult
        Hd = Hs + (d_cur * diag_mean) * eye
        try:
            L_chol = torch_mod.linalg.cholesky(Hd)
            damp_used = d_cur
            break
        except RuntimeError:
            continue
    if L_chol is None:
        return eye, {"fallback_eye": True, "damp_used": 1.0}
    nb = k // block
    L_blk = torch_mod.zeros((k, k), dtype=torch_mod.float64, device=dev)
    blk_eye = torch_mod.eye(block, dtype=torch_mod.float64, device=dev)
    for bi in range(nb):
        s0, s1 = bi * block, (bi + 1) * block
        L_ii = L_chol[s0:s1, s0:s1]
        L_ii_inv = torch_mod.linalg.solve_triangular(L_ii, blk_eye, upper=False)
        L_blk[s0:s1, s0:s1] = blk_eye
        if s1 < k:
            L_blk[s1:, s0:s1] = L_chol[s1:, s0:s1] @ L_ii_inv
    return L_blk, {"fallback_eye": False, "damp_used": float(damp_used)}


def build_stq_tile_quantizer(
    rate_n: int,
    torch_mod: Any,
    device: Any,
    viterbi_backend: str = "auto",
    *,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> trellis.TileQuantizer:
    """Create `trellis-w15` `L=15` TileQuantizer (CUDA FastViterbi on CUDA, eager on CPU, fail-closed on unavailable requested backend)."""
    dev_t = torch_mod.device(device)
    if viterbi_backend == "emu":
        if dev_t.type != "cpu":
            raise ValueError("viterbi_backend='emu' is only valid on CPU")
        kernels.load_kernel(
            "fast_viterbi_emu",
            configs=[(TRELLIS_W15_WINDOW, int(rate_n) // 16, 0)],
            allowed_cache_roots=allowed_cache_roots,
            raise_on_error=True,
        )
        eff_backend = "eager"
    else:
        eff_backend = kernels.select_viterbi_backend(device=dev_t, requested=viterbi_backend)

    lut_raw = trellis.trellis_w15_lut_raw(rate_n)
    step_mode = "compile" if eff_backend == "compile" else "eager"
    qz = trellis.TileQuantizer(rate_n, dev_t, step_mode, lut_raw=lut_raw, L=TRELLIS_W15_WINDOW)
    if eff_backend in ("cuda", "triton", "oracle"):
        trellis.attach_backend(qz, eff_backend, allowed_cache_roots=allowed_cache_roots)
    return qz


def verify_stage_b_fastvit_gate(
    torch_mod: Any,
    device: Any,
    rates: tuple[int, ...] = (48, 64, 96),
    n_tiles: int = 256,
    *,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Gate-0 for Stage B on CUDA: verify `fast_viterbi_cuda == eager` with 0 state mismatches."""
    dev_t = torch_mod.device(device)
    if dev_t.type != "cuda":
        return {"skipped": True, "reason": "cpu_eager"}
    hessian._check_cuda_tf32_off(dev_t)
    res: dict[str, Any] = {"backend": "cuda", "n_tiles": int(n_tiles), "rates": {}}
    with torch_mod.no_grad():
        for nw in rates:
            lut_raw = trellis.trellis_w15_lut_raw(nw)
            q_ref = trellis.TileQuantizer(nw, dev_t, "eager", lut_raw=lut_raw, L=TRELLIS_W15_WINDOW)
            q_fast = trellis.attach_backend(
                trellis.TileQuantizer(nw, dev_t, "eager", lut_raw=lut_raw, L=TRELLIS_W15_WINDOW),
                "cuda",
                allowed_cache_roots=allowed_cache_roots,
            )
            t_in = trellis.gate_tiles(n_tiles, q_ref, 8000 + nw).to(dev_t)
            _, st_ref = q_ref(t_in)
            _, st_fast = q_fast(t_in)
            mism = int((st_ref != st_fast).sum().item())
            res["rates"][f"nw{nw}"] = {"mismatch_states": mism}
            if mism != 0:
                raise AssertionError(
                    f"Stage B fast_viterbi_cuda gate FAILED at nw={nw}: {mism} mismatches"
                )
    res["verdict"] = "PASS"
    return res


def quantize_matrix_stq_trellis(
    w_bf16_u16: np.ndarray,
    key: str,
    qz: Any,
    torch_mod: Any,
    device: Any,
    H_orig: Any | None = None,
    damp: float = 0.01,
    col_chunk: int = 8192,
    gscale_tiles: int = 256,
    verify_0ulp: bool = True,
    out_fisher: Any | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    polish_scales: bool = False,
    polish_lam_u: float = 0.1,
    polish_lam_v: float = 0.01,
    out_scales_auto_guard: bool = False,
) -> dict[str, Any]:
    """Calibrated H128 + BlockLDLQ(16) + `trellis-w15` Viterbi quantization of `[N, K]` BF16 matrix."""
    dev_t = torch_mod.device(device)
    hessian._check_cuda_tf32_off(dev_t, H_orig, out_fisher)
    n_out, k_in = (int(x) for x in w_bf16_u16.shape)
    if n_out % 128 != 0 or k_in % 128 != 0:
        raise ValueError(f"{key}: STQ matrix [{n_out}, {k_in}] must be multiples of 128")
    if not capture.bf16_u16_all_finite(w_bf16_u16):
        raise FloatingPointError(f"{key}: non-finite input BF16 weights")
    if out_fisher is not None:
        f_chk = (
            np.asarray(out_fisher, dtype=np.float64)
            if not torch_mod.is_tensor(out_fisher)
            else out_fisher.detach().cpu().numpy()
        )
        if not np.isfinite(f_chk).all():
            raise FloatingPointError(f"{key}: non-finite out_fisher")

    rate_n = int(qz.n)
    tk, tn = k_in // TILE, n_out // TILE
    col_chunk = min(max(128, (int(col_chunk) // 128) * 128), n_out)

    seed_bytes = hashlib.sha256(key.encode("utf-8")).digest()
    s0 = int.from_bytes(seed_bytes[:8], "little")
    s1 = int.from_bytes(seed_bytes[8:16], "little")
    sign_u = _sign_vec_from_seed(k_in, s0, torch_mod, dev_t)
    sign_v = _sign_vec_from_seed(n_out, s1, torch_mod, dev_t)
    perm_t = torch_mod.from_numpy(trellis.PERM).to(dev_t)
    perm_i_t = torch_mod.from_numpy(trellis.PERM_I).to(dev_t)

    cs_stats: dict[str, Any] | None = None
    polish_stats: dict[str, Any] | None = None
    out_scales_guarded = False

    with torch_mod.no_grad():
        sv_rms = torch_mod.empty((n_out,), dtype=torch_mod.float64, device=dev_t)
        su_sq = torch_mod.zeros((k_in,), dtype=torch_mod.float64, device=dev_t)
        if out_fisher is None:
            for c0 in range(0, n_out, col_chunk):
                c1 = min(c0 + col_chunk, n_out)
                w_blk = capture._u16_to_bf16_tensor(w_bf16_u16[c0:c1], torch_mod, dev_t).double()
                sv_rms[c0:c1] = torch_mod.sqrt(
                    torch_mod.clamp((w_blk * w_blk).mean(dim=1), min=1e-24)
                )
                del w_blk

            if out_scales_auto_guard and H_orig is not None:
                H_chk = H_orig.to(device=dev_t, dtype=torch_mod.float64)
                d_sqrt = torch_mod.sqrt(torch_mod.diagonal(H_chk).clamp(min=0.0))
                top2_k = max(1, int(0.02 * k_in))
                top2_frac = float(torch_mod.topk(d_sqrt, top2_k).values.sum().item()) / max(
                    float(d_sqrt.sum().item()), 1e-30
                )
                osc_ratio = float(sv_rms.max().item()) / max(float(sv_rms.min().item()), 1e-12)
                if top2_frac >= 0.15 or osc_ratio <= 1.05:
                    sv_rms = torch_mod.ones_like(sv_rms) * float(
                        sv_rms.mean().clamp(min=1e-12).item()
                    )
                    out_scales_guarded = True
                del H_chk, d_sqrt

            svh64 = (sign_v * sv_rms).half().double()
            div_sv_all = torch_mod.where(svh64.abs() < 1e-30, torch_mod.ones_like(svh64), svh64)
            for c0 in range(0, n_out, col_chunk):
                c1 = min(c0 + col_chunk, n_out)
                w_blk = capture._u16_to_bf16_tensor(w_bf16_u16[c0:c1], torch_mod, dev_t).double()
                w1 = hessian.had_cols(w_blk.T.contiguous() / div_sv_all[None, c0:c1])
                su_sq += (w1 * w1).sum(dim=1)
                del w_blk, w1
        else:
            for c0 in range(0, n_out, col_chunk):
                c1 = min(c0 + col_chunk, n_out)
                w_blk = capture._u16_to_bf16_tensor(w_bf16_u16[c0:c1], torch_mod, dev_t).double()
                sv_rms[c0:c1] = torch_mod.sqrt(
                    torch_mod.clamp((w_blk * w_blk).mean(dim=1), min=1e-24)
                )
                del w_blk
            sv_mag, cs_stats = trellis.compute_cs_svh_scales_torch(
                sv_rms,
                out_fisher,
                eps=float(cs_eps),
                preserve_rms_mean=True,
                mode=cs_mode,
                max_block_rms=float(cs_max_block_rms),
            )
            svh64 = (sign_v * sv_mag).half().double()
            div_sv_all = torch_mod.where(svh64.abs() < 1e-30, torch_mod.ones_like(svh64), svh64)
            for c0 in range(0, n_out, col_chunk):
                c1 = min(c0 + col_chunk, n_out)
                w_blk = capture._u16_to_bf16_tensor(w_bf16_u16[c0:c1], torch_mod, dev_t).double()
                w1 = hessian.had_cols(w_blk.T.contiguous() / div_sv_all[None, c0:c1])
                su_sq += (w1 * w1).sum(dim=1)
                del w_blk, w1

        su_raw = sign_u * torch_mod.sqrt(torch_mod.clamp(su_sq / float(n_out), min=1e-24))

        c_lut = float(qz.c)
        c_samp = min(n_out, 2048)
        w_s = capture._u16_to_bf16_tensor(w_bf16_u16[:c_samp], torch_mod, dev_t).double()
        w1_s = hessian.had_cols(w_s.T.contiguous() / div_sv_all[None, :c_samp])
        su_safe0 = torch_mod.where(su_raw.abs() < 1e-30, torch_mod.ones_like(su_raw), su_raw)
        inner_s = hessian.had_rows(w1_s / su_safe0[:, None])
        tiles_s = (
            inner_s.reshape(tk, TILE, c_samp // TILE, TILE)
            .permute(0, 2, 1, 3)
            .reshape(-1, TW)[:, perm_t]
        )
        is_cpu = dev_t.type == "cpu"
        eff_gs_tiles = min(gscale_tiles, 4) if is_cpu else gscale_tiles
        eff_gs_iters = 4 if is_cpu else 8
        if int(tiles_s.shape[0]) > eff_gs_tiles:
            stride = max(1, int(tiles_s.shape[0]) // eff_gs_tiles)
            tiles_s = tiles_s[::stride][:eff_gs_tiles].contiguous()
        del w_s, w1_s, inner_s

        def _eval_g(g_val: float, tiles: Any) -> float:
            qv, _ = qz(tiles * (g_val * c_lut))
            diff = tiles - qv / (g_val * c_lut)
            return float((diff * diff).mean().item())

        lo, hi = 0.70, 1.35
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        g1 = hi - phi * (hi - lo)
        g2 = lo + phi * (hi - lo)
        e1, e2 = _eval_g(g1, tiles_s), _eval_g(g2, tiles_s)
        best_g, best_e = (g1, e1) if e1 <= e2 else (g2, e2)
        for _ in range(eff_gs_iters):
            if hi - lo < 2e-3:
                break
            if e1 < e2:
                hi, g2, e2 = g2, g1, e1
                g1 = hi - phi * (hi - lo)
                e1 = _eval_g(g1, tiles_s)
                if e1 < best_e:
                    best_e, best_g = e1, g1
            else:
                lo, g1, e1 = g1, g2, e2
                g2 = lo + phi * (hi - lo)
                e2 = _eval_g(g2, tiles_s)
                if e2 < best_e:
                    best_e, best_g = e2, g2
        del tiles_s

        suh64 = (su_raw / (best_g * c_lut)).half().double()
        zero_su = suh64.abs() < 1e-30
        suh_safe = torch_mod.where(zero_su, torch_mod.ones_like(suh64), suh64)
        has_zero_su = bool(zero_su.any().item())

        Lp_t = None
        H_pol_n = None
        ldl_info: dict[str, Any] | None = None
        if H_orig is not None:
            H_d = H_orig.to(device=dev_t, dtype=torch_mod.float64)
            H_rot = hessian.had_cols(hessian.had_rows(suh64[:, None] * H_d * suh64[None, :]))
            L_blk, ldl_info = _block_ldl_fp64(H_rot, torch_mod, block=TILE, damp=damp)
            Lp_t = (
                L_blk - torch_mod.eye(k_in, dtype=torch_mod.float64, device=dev_t)
            ).T.contiguous()
            if polish_scales:
                Hs_p = 0.5 * (H_d + H_d.T)
                md_p = float(torch_mod.diagonal(Hs_p).mean().item())
                if math.isfinite(md_p) and md_p > 1e-30:
                    H_pol_n = Hs_p / md_p
            del H_d, H_rot, L_blk

        trellis_u16 = np.empty((tk, tn, rate_n), dtype="<u2")
        sig_sq = 0.0
        err_sq = 0.0
        first_blk_rec: np.ndarray | None = None
        last_blk_rec: np.ndarray | None = None
        stream_pol_acc = 0
        stream_pol_tot = 0
        stream_pol_ratios: list[float] = []

        for c0 in range(0, n_out, col_chunk):
            c1 = min(c0 + col_chunk, n_out)
            nc = c1 - c0
            tn_blk = nc // TILE
            w_blk = capture._u16_to_bf16_tensor(w_bf16_u16[c0:c1], torch_mod, dev_t).double()
            w1 = hessian.had_cols(w_blk.T.contiguous() / div_sv_all[None, c0:c1])
            V = hessian.had_rows(w1 / suh_safe[:, None])
            if has_zero_su:
                V = torch_mod.where(zero_su[:, None], torch_mod.zeros_like(V), V)
            del w1

            Q = torch_mod.empty_like(V)
            states_blk = torch_mod.empty((tk, tn_blk, TW), dtype=torch_mod.int32, device=dev_t)
            if Lp_t is None:
                tiles = (
                    V.reshape(tk, TILE, tn_blk, TILE).permute(0, 2, 1, 3).reshape(-1, TW)[:, perm_t]
                )
                qv, st = qz(tiles)
                Q = (
                    qv[:, perm_i_t]
                    .reshape(tk, tn_blk, TILE, TILE)
                    .permute(0, 2, 1, 3)
                    .reshape(k_in, nc)
                )
                states_blk = st.to(torch_mod.int32).reshape(tk, tn_blk, TW)
                del tiles, qv, st
            else:
                E_acc = torch_mod.zeros_like(V)
                for bi in range(tk - 1, -1, -1):
                    r0, r1 = bi * TILE, (bi + 1) * TILE
                    v_adj = V[r0:r1] if bi == tk - 1 else (V[r0:r1] + Lp_t[r0:r1, r1:] @ E_acc[r1:])
                    tiles = (
                        v_adj.reshape(TILE, tn_blk, TILE)
                        .permute(1, 0, 2)
                        .reshape(tn_blk, TW)[:, perm_t]
                    )
                    qv, st = qz(tiles)
                    q_row = (
                        qv[:, perm_i_t]
                        .reshape(tn_blk, TILE, TILE)
                        .permute(1, 0, 2)
                        .reshape(TILE, nc)
                    )
                    Q[r0:r1] = q_row
                    E_acc[r0:r1] = V[r0:r1] - q_row
                    states_blk[bi] = st.to(torch_mod.int32)
                    del v_adj, tiles, qv, st, q_row
                del E_acc

            words_u32 = trellis.pack_words(states_blk.reshape(-1, TW), rate_n)
            trellis_u16[:, c0 // TILE : c1 // TILE, :] = seq.words_u32_to_trellis_u16(
                words_u32, tk, tn_blk, rate_n
            )

            if polish_scales and H_pol_n is not None:
                if c0 == 0 and c1 == n_out:
                    su_new, sv_new, polish_stats = trellis.polish_stq_scales_post_viterbi_torch(
                        w_blk,
                        Q,
                        suh64,
                        svh64,
                        H_pol_n,
                        hessian.had_rows,
                        hessian.had_cols,
                        out_fisher=out_fisher,
                        lam_v=float(polish_lam_v),
                        lam_u=float(polish_lam_u),
                    )
                    suh64 = su_new
                    svh64 = sv_new
                else:
                    Q_orig_blk = hessian.had_cols(hessian.had_rows(Q)).T.contiguous()
                    sv_pol_blk, p_blk = trellis.polish_svh_rowwise_torch(
                        w_blk,
                        Q_orig_blk,
                        suh64,
                        svh64[c0:c1],
                        H_pol_n,
                        lam_v=float(polish_lam_v),
                    )
                    svh64[c0:c1] = sv_pol_blk
                    stream_pol_acc += int(p_blk["rows_accepted"])
                    stream_pol_tot += int(p_blk["total_rows"])
                    stream_pol_ratios.append(float(p_blk["h_risk_ratio"]))
                    del Q_orig_blk

            wt_rec = hessian.had_cols(hessian.had_rows(Q) * suh64[:, None]) * svh64[None, c0:c1]
            wq_bf16 = wt_rec.T.to(torch_mod.bfloat16)
            sig_sq += float((w_blk * w_blk).sum().item())
            diff = w_blk - wq_bf16.double()
            err_sq += float((diff * diff).sum().item())
            if verify_0ulp and c0 == 0:
                first_blk_rec = (
                    wq_bf16[:128]
                    .detach()
                    .cpu()
                    .view(torch_mod.int16)
                    .numpy()
                    .view(np.uint16)
                    .copy()
                )
            if verify_0ulp and c1 == n_out and n_out >= 256:
                last_blk_rec = (
                    wq_bf16[-128:]
                    .detach()
                    .cpu()
                    .view(torch_mod.int16)
                    .numpy()
                    .view(np.uint16)
                    .copy()
                )
            del w_blk, V, Q, states_blk, words_u32, wt_rec, wq_bf16, diff

        if polish_scales and polish_stats is None and stream_pol_tot > 0:
            polish_stats = {
                "accepted": "svh_streaming",
                "rows_accepted": stream_pol_acc,
                "total_rows": stream_pol_tot,
                "h_risk_ratio": round(float(np.mean(stream_pol_ratios)), 6),
            }

        suh_f16 = suh64.half().detach().cpu().numpy().astype("<f2")
        svh_f16 = svh64.half().detach().cpu().numpy().astype("<f2")
        del Lp_t, H_pol_n

    if not (
        np.isfinite(suh_f16.astype(np.float32)).all()
        and np.isfinite(svh_f16.astype(np.float32)).all()
    ):
        raise FloatingPointError(f"{key}: non-finite suh/svh after quantization")
    if verify_0ulp and first_blk_rec is not None:
        dec_128 = seq.decode_stq_u16_matrix_bf16_u16_cpu(
            trellis_u16[:, :8, :], suh_f16, svh_f16[:128]
        )
        if not np.array_equal(dec_128, first_blk_rec):
            max_diff = float(
                np.max(
                    np.abs(
                        capture.bf16_u16_to_f32(dec_128) - capture.bf16_u16_to_f32(first_blk_rec)
                    )
                )
            )
            raise AssertionError(
                f"{key}: 0-ULP STQ roundtrip mismatch on cols[0:128], max_diff={max_diff:.3e}"
            )
    if verify_0ulp and last_blk_rec is not None:
        dec_last = seq.decode_stq_u16_matrix_bf16_u16_cpu(
            trellis_u16[:, -8:, :], suh_f16, svh_f16[-128:]
        )
        if not np.array_equal(dec_last, last_blk_rec):
            max_diff = float(
                np.max(
                    np.abs(
                        capture.bf16_u16_to_f32(dec_last) - capture.bf16_u16_to_f32(last_blk_rec)
                    )
                )
            )
            raise AssertionError(
                f"{key}: 0-ULP STQ roundtrip mismatch on cols[-128:], max_diff={max_diff:.3e}"
            )

    sqnr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
    return {
        "trellis": trellis_u16,
        "suh": suh_f16,
        "svh": svh_f16,
        "sqnr_db": round(float(sqnr_db), 4),
        "g_scale": round(float(best_g), 6),
        "ldl_info": ldl_info,
        "cs_stats": cs_stats,
        "polish_stats": polish_stats,
        "out_scales_guarded": bool(out_scales_guarded),
    }
