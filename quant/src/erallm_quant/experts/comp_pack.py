"""Activation compensation helpers, Wave-3 codes packing/decoding, checksums, and high-level entry points."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, trellis
from erallm_quant._deps import require_torch, require_torch_nn_functional
from erallm_quant.config import (
    RecipeConfig,
    check_not_tmp,
    check_write_path_strict,
    validate_safe_component,
)

CK_MOD = 65521


# =============================================================================
# 1. Optional BF16 Activation Compensation (W*) Helpers (comp_alpha_max > 0)
# =============================================================================
def compensation_alpha(
    n_e: int,
    d_in: int,
    alpha_max: float = 0.2,
    min_mult: float = 1.0,
    full_mult: float = 4.0,
) -> float:
    """Linear sample-count ramp: 0 at `n_e <= min_mult * d_in`, `alpha_max` at `n_e >= full_mult * d_in`."""
    if alpha_max <= 0.0 or n_e <= 0 or d_in <= 0:
        return 0.0
    lo = float(min_mult) * float(d_in)
    hi = float(full_mult) * float(d_in)
    if hi <= lo:
        return float(alpha_max) if float(n_e) >= lo else 0.0
    t = max(0.0, min(1.0, (float(n_e) - lo) / (hi - lo)))
    return float(alpha_max) * t


def compute_compensated_target_from_grams(
    Wt_orig: Any,
    XtX: Any,
    XtY: Any,
    n_e: int,
    alpha_max: float = 0.2,
    min_mult: float = 1.0,
    full_mult: float = 4.0,
    ridge_rel: float = 0.01,
    max_rel_delta: float = 0.25,
) -> tuple[Any, dict[str, Any]]:
    """Compute `Wt* = Wt + alpha * (M @ Wt - Wt)` from FP64 Grams `(XtX, XtY)`."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Wt_orig, XtX, XtY)
    d_in = int(Wt_orig.shape[0])
    alpha = compensation_alpha(
        n_e, d_in, alpha_max=alpha_max, min_mult=min_mult, full_mult=full_mult
    )
    if alpha <= 0.0:
        return Wt_orig, {"applied": False, "alpha": 0.0, "rel_delta": 0.0, "clamped": False}

    Wt = Wt_orig.double()
    A = 0.5 * (XtX.double() + XtX.double().T)
    B_rhs = XtY.double()
    mean_diag = float(torch.diagonal(A).mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-30:
        return Wt_orig, {"applied": False, "alpha": 0.0, "rel_delta": 0.0, "clamped": False}

    eye = torch.eye(d_in, dtype=torch.float64, device=Wt.device)
    M = None
    ridge_used = float(ridge_rel)
    for mult in (1.0, 3.0, 10.0, 30.0):
        r_cur = float(ridge_rel) * mult
        try:
            L = torch.linalg.cholesky(A + (r_cur * mean_diag) * eye)
            M = torch.cholesky_solve(B_rhs, L)
            ridge_used = r_cur
            break
        except RuntimeError:
            continue
    if M is None or not bool(torch.isfinite(M).all()):
        return Wt_orig, {"applied": False, "alpha": 0.0, "rel_delta": 0.0, "clamped": False}

    dWt = M @ Wt - Wt
    if not bool(torch.isfinite(dWt).all()):
        return Wt_orig, {"applied": False, "alpha": 0.0, "rel_delta": 0.0, "clamped": False}

    w_norm = float(torch.linalg.norm(Wt).item())
    d_norm = float(torch.linalg.norm(dWt).item())
    rel_raw = (alpha * d_norm) / max(w_norm, 1e-12)
    clamped = False
    alpha_eff = alpha
    if rel_raw > float(max_rel_delta):
        alpha_eff = alpha * (float(max_rel_delta) / max(rel_raw, 1e-12))
        clamped = True

    Wt_comp = Wt + alpha_eff * dWt
    rel_final = (alpha_eff * d_norm) / max(w_norm, 1e-12)
    return Wt_comp.to(Wt_orig.dtype), {
        "applied": True,
        "alpha": round(float(alpha_eff), 6),
        "rel_delta": round(float(rel_final), 6),
        "ridge_used": float(ridge_used),
        "clamped": clamped,
    }


def accumulate_comp_grams_gu(
    idx: np.ndarray,
    mm_q: Any,
    mm_bf: Any,
    dev: Any,
    acc_chunk: int = 16384,
    use_fp32_mm: bool = False,
) -> tuple[Any, Any]:
    """Stream FP64 `(X_q^T X_q, X_q^T X_bf16)` for routed expert `gate/up`."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(dev, mm_q, mm_bf)
    d = int(mm_q.shape[1])
    XtX = torch.zeros((d, d), dtype=torch.float64, device=dev)
    XtY = torch.zeros((d, d), dtype=torch.float64, device=dev)
    n_e = int(idx.size)
    with torch.no_grad():
        for c0 in range(0, n_e, acc_chunk):
            c1 = min(c0 + acc_chunk, n_e)
            ti = torch.from_numpy(idx[c0:c1])
            if use_fp32_mm:
                Xq = mm_q[ti].to(dev, dtype=torch.float32)
                Xb = mm_bf[ti].to(dev, dtype=torch.float32)
                XtX.add_(torch.mm(Xq.T, Xq).double())
                XtY.add_(torch.mm(Xq.T, Xb).double())
            else:
                Xq = mm_q[ti].to(dev, dtype=torch.float32).double()
                Xb = mm_bf[ti].to(dev, dtype=torch.float32).double()
                XtX.addmm_(Xq.T, Xq)
                XtY.addmm_(Xq.T, Xb)
            del ti, Xq, Xb
    return XtX, XtY


def accumulate_comp_grams_dn(
    idx: np.ndarray,
    mm_q: Any,
    mm_bf: Any,
    Wgu_q_e: Any,
    Wgu_bf_e: Any,
    dev: Any,
    acc_chunk: int = 16384,
    use_fp32_mm: bool = False,
) -> tuple[Any, Any]:
    """Stream FP64 `(Z_q^T Z_q, Z_q^T Z_bf16)` for `down_proj` through quantized vs BF16 `gate/up`."""
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(dev, mm_q, mm_bf, Wgu_q_e, Wgu_bf_e)
    d_inter = int(Wgu_bf_e.shape[0]) // 2
    XtX = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
    XtY = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
    n_e = int(idx.size)
    with torch.no_grad():
        for c0 in range(0, n_e, acc_chunk):
            c1 = min(c0 + acc_chunk, n_e)
            ti = torch.from_numpy(idx[c0:c1])
            Xq = mm_q[ti].to(dev, dtype=Wgu_q_e.dtype)
            Xb = mm_bf[ti].to(dev, dtype=Wgu_bf_e.dtype)
            gu_q = (Xq @ Wgu_q_e.T).float()
            gu_b = (Xb @ Wgu_bf_e.T).float()
            if use_fp32_mm:
                Zq = F.silu(gu_q[:, :d_inter]) * gu_q[:, d_inter:]
                Zb = F.silu(gu_b[:, :d_inter]) * gu_b[:, d_inter:]
                XtX.add_(torch.mm(Zq.T, Zq).double())
                XtY.add_(torch.mm(Zq.T, Zb).double())
            else:
                Zq = (F.silu(gu_q[:, :d_inter]) * gu_q[:, d_inter:]).double()
                Zb = (F.silu(gu_b[:, :d_inter]) * gu_b[:, d_inter:]).double()
                XtX.addmm_(Zq.T, Zq)
                XtY.addmm_(Zq.T, Zb)
            del ti, Xq, Xb, gu_q, gu_b, Zq, Zb
    return XtX, XtY


def expert_checksums(x: Any, chunk: int = 8, device: Any | None = None) -> np.ndarray:
    """Exact per-expert integer checksums of BF16 bit patterns `[E, 2]` int64."""
    torch = require_torch()

    t = (
        torch.from_numpy(x.view(np.int16) if x.dtype == np.uint16 else x)
        if isinstance(x, np.ndarray)
        else x
    )
    dev = device if device is not None else t.device
    E = int(t.shape[0])
    m = int(t[0].numel())
    w = (torch.arange(m, device=dev, dtype=torch.int64) % CK_MOD) + 1
    out = torch.empty((E, 2), dtype=torch.int64)
    for a in range(0, E, max(1, int(chunk))):
        b = min(a + max(1, int(chunk)), E)
        u = t[a:b].reshape(b - a, m).view(torch.int16).to(dev).to(torch.int64) & 0xFFFF
        out[a:b, 0] = u.sum(1).cpu()
        out[a:b, 1] = (u * w).sum(1).cpu()
    return out.numpy()


def pack_layer_codes_dict_q4(
    choice_pairs: list[tuple[int, int]],
    words_store: dict[tuple[str, int], np.ndarray],
    suh_store: dict[tuple[str, int], np.ndarray],
    svh_store: dict[tuple[str, int], np.ndarray],
    n_exp: int = capture.N_EXP,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Group `n_exp` experts by chosen `(k_gu, k_d)` into `<= 32` rate groups for lossless `.npz` export."""
    if len(choice_pairs) != int(n_exp):
        raise AssertionError(f"choice_pairs len {len(choice_pairs)} != {int(n_exp)}")
    by_pair: dict[tuple[int, int], list[int]] = {}
    for e, pr in enumerate(choice_pairs):
        by_pair.setdefault((int(pr[0]), int(pr[1])), []).append(e)
    sorted_pairs = sorted(by_pair)
    if len(sorted_pairs) > 32:
        raise AssertionError(f"n_groups={len(sorted_pairs)} exceeds 32 cap")

    pack: dict[str, Any] = {
        "n_exp": np.int32(n_exp),
        "rate_gu": np.array([p[0] for p in choice_pairs], dtype=np.int8),
        "rate_dn": np.array([p[1] for p in choice_pairs], dtype=np.int8),
        "n_groups": np.int32(len(sorted_pairs)),
    }
    hist: dict[str, int] = {}
    for gi, (k_gu, k_d) in enumerate(sorted_pairs):
        exs = np.asarray(by_pair[(k_gu, k_d)], dtype=np.int32)
        hist[f"({k_gu},{k_gu},{k_d})"] = int(exs.size)
        pack[f"g{gi}__experts"] = exs
        pack[f"g{gi}__k_gu"] = np.int32(k_gu)
        pack[f"g{gi}__k_d"] = np.int32(k_d)
        for nm, k_use in (("g", k_gu), ("u", k_gu), ("d", k_d)):
            pack[f"g{gi}__{nm}_words"] = np.ascontiguousarray(words_store[(nm, k_use)][exs])
            pack[f"g{gi}__{nm}_suh"] = np.ascontiguousarray(suh_store[(nm, k_use)][exs])
            pack[f"g{gi}__{nm}_svh"] = np.ascontiguousarray(svh_store[(nm, k_use)][exs])
    return pack, hist


def decode_wave1_codes_to_u16(
    cz: Any,
    dev: Any,
    *,
    e_chunk: int = 32,
    n_exp: int = capture.N_EXP,
    g_dims: tuple[int, int] = (capture.HID, capture.MOE_INTER),
    d_dims: tuple[int, int] = (capture.MOE_INTER, capture.HID),
) -> tuple[Any, Any]:
    """Decode grouped `codes_L{l:02d}.npz` for all K in {2,3,4,5,6} (L=15) -> BF16 bit patterns (torch.int16)."""
    torch = require_torch()

    dev_t = torch.device(dev)
    hessian._check_cuda_tf32_off(dev_t)
    n_groups = int(cz["n_groups"])
    if not (1 <= n_groups <= 32):
        raise AssertionError(f"invalid n_groups={n_groups}")
    g_k, g_n = int(g_dims[0]), int(g_dims[1])
    d_k, d_n = int(d_dims[0]), int(d_dims[1])
    gu = torch.empty((int(n_exp), 2 * g_n, g_k), dtype=torch.int16, device=dev_t)
    dn = torch.empty((int(n_exp), d_n, d_k), dtype=torch.int16, device=dev_t)
    perm_i = torch.from_numpy(trellis.PERM_I).to(dev_t)
    luts = {
        k: torch.from_numpy(trellis.trellis_w15_lut_raw(trellis.NW_BY_K[k])).to(
            dev_t, torch.float64
        )
        for k in trellis.RATES_ALL
    }
    seen = np.zeros(int(n_exp), dtype=np.bool_)

    for gi in range(n_groups):
        exs = np.asarray(cz[f"g{gi}__experts"], dtype=np.int64)
        k_gu = int(cz[f"g{gi}__k_gu"])
        k_d = int(cz[f"g{gi}__k_d"])
        if exs.size == 0 or int(exs.min()) < 0 or int(exs.max()) >= int(n_exp) or seen[exs].any():
            raise AssertionError(f"group {gi}: invalid, empty, or duplicate expert indices")
        seen[exs] = True
        E_g = int(exs.size)

        for nm, k_use, (kd, nd) in (
            ("g", k_gu, (g_k, g_n)),
            ("u", k_gu, (g_k, g_n)),
            ("d", k_d, (d_k, d_n)),
        ):
            nw = trellis.NW_BY_K[k_use]
            lut = luts[k_use]
            tk, tn = kd // trellis.TILE, nd // trellis.TILE
            w_all = cz[f"g{gi}__{nm}_words"]
            suh_all = cz[f"g{gi}__{nm}_suh"]
            svh_all = cz[f"g{gi}__{nm}_svh"]
            for a0 in range(0, E_g, max(1, int(e_chunk))):
                b0 = min(a0 + max(1, int(e_chunk)), E_g)
                B_sz = b0 - a0
                w = torch.from_numpy(np.ascontiguousarray(w_all[a0:b0]).astype(np.int64)).to(dev_t)
                st = trellis.decode_states_torch(
                    w.reshape(-1, nw // 2), nw, trellis.TRELLIS_W15_WINDOW
                )
                v = (
                    lut[st][:, perm_i]
                    .reshape(B_sz, tk, tn, trellis.TILE, trellis.TILE)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(B_sz, kd, nd)
                )
                suh = torch.from_numpy(np.ascontiguousarray(suh_all[a0:b0]).astype(np.float64)).to(
                    dev_t
                )
                svh = torch.from_numpy(np.ascontiguousarray(svh_all[a0:b0]).astype(np.float64)).to(
                    dev_t
                )
                u = (
                    trellis.reconstruct(v, suh, svh, use_exact_fwht=False)
                    .transpose(1, 2)
                    .to(torch.bfloat16)
                    .contiguous()
                    .view(torch.int16)
                )
                dst_idx = torch.from_numpy(exs[a0:b0]).to(dev_t)
                if nm == "g":
                    gu[dst_idx, :g_n] = u
                elif nm == "u":
                    gu[dst_idx, g_n:] = u
                else:
                    dn[dst_idx] = u
                del w, st, v, suh, svh, u, dst_idx

    if not bool(seen.all()):
        raise AssertionError(f"decoded only {int(seen.sum())}/{int(n_exp)} experts")
    return gu, dn


# =============================================================================
# 4. High-Level Public Entry Points (in-process)
# =============================================================================
def quantize_layer_experts(
    layer_idx: int,
    wgu: Any,
    wdn: Any,
    mm_q: Any,
    r_idx: list[np.ndarray],
    r_w: list[np.ndarray],
    rates_gu: tuple[int, ...],
    rates_dn: tuple[int, ...],
    quants_w15: dict[int, Any],
    dev: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """In-process per-layer expert quantizer (replaces former prod adapter)."""
    from .wave3 import quantize_layer_experts_wave3

    return quantize_layer_experts_wave3(
        layer_idx, wgu, wdn, mm_q, r_idx, r_w, rates_gu, rates_dn, quants_w15, dev, **kwargs
    )


def run_quant_experts_inprocess(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    layers: tuple[int, ...] | str | None = None,
    arm_name: str | None = None,
    force: bool = False,
    acquire_lock: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run expert quantization fully in process via `erallm_quant.driver.run_experts`."""
    from erallm_quant import driver

    return driver.run_experts(
        cfg,
        out_dir=out_dir,
        layers=layers,
        arm_name=arm_name,
        force=force,
        acquire_lock=acquire_lock,
        **kwargs,
    )


def run_quant_experts(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    layers: tuple[int, ...] | str | None = None,
    arm_name: str | None = None,
    force: bool = False,
    acquire_lock: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """In-process expert quantization driver entry point (delegates to `erallm_quant.driver.run_experts`)."""
    return run_quant_experts_inprocess(
        cfg,
        out_dir=out_dir,
        layers=layers,
        arm_name=arm_name,
        force=force,
        acquire_lock=acquire_lock,
        **kwargs,
    )


def pack_stage_a_experts(
    wave3_dir: str | Path,
    expert_arm: str,
    stage_a_dir: str | Path,
    model_cfg: dict[str, Any],
    *,
    candidate_root: str | Path,
    torch_mod: Any,
    device: Any,
    loost_layers: tuple[int, ...] = (),
    loost_arm: str | None = None,
    allowed_read_roots: tuple[str | Path, ...] = (),
    allowed_write_roots: tuple[str | Path, ...] = (),
) -> dict[str, Any]:
    """Pack Wave-1/Wave-3 expert codes into Stage A ragged STQ safetensors + `perm_L*.json` in process."""
    from erallm_quant import dense

    validate_safe_component(expert_arm, "expert_arm")
    if loost_arm is not None:
        validate_safe_component(loost_arm, "loost_arm")
    sa_p = check_write_path_strict(
        stage_a_dir,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        field_name="stage_a_dir",
    )
    w3_p = check_not_tmp(wave3_dir)
    eff_write_roots = tuple(allowed_write_roots) or (
        Path(candidate_root).expanduser().resolve(strict=False),
    )
    return dense.run_stage_a_experts(
        wave1_dir=w3_p,
        expert_arm=expert_arm,
        stage_a_dir=sa_p,
        cfg=model_cfg,
        loost_layers=loost_layers,
        loost_arm=loost_arm,
        torch_mod=torch_mod,
        device=device,
        allowed_read_roots=allowed_read_roots,
        allowed_write_roots=eff_write_roots,
    )
