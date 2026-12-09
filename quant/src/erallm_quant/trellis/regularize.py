"""Sign vectors, Hadamard + CS/SVH regularization (`regularize_plain`, `regularize_wave3`), and reconstruction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from erallm_quant import hessian
from erallm_quant._deps import require_torch

from .codec import (
    FP16_MAX_FINITE,
    FP16_MIN_NORMAL,
    G_GRID,
    G_TILES,
    PERM,
    TILE,
    TW,
    _check_finite_torch,
)


def sign_vec(seed: int, n: int, dev: Any) -> Any:
    torch = require_torch()

    g = torch.Generator().manual_seed(int(seed))
    return (torch.randint(0, 2, (int(n),), generator=g) * 2 - 1).to(dev, torch.float64)


def mat_seed(layer: int, e: int, j: int, side: int) -> int:
    return 1_000_003 * (int(layer) + 1) + 2 * (3 * int(e) + int(j)) + int(side)


def _to_fp16_safe_torch(x: Any) -> Any:
    torch = require_torch()

    x64 = x.double()
    sgn = torch.where(x64 < 0.0, -torch.ones_like(x64), torch.ones_like(x64))
    mag = x64.abs().clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE)
    return (sgn * mag).half().double()


def compute_cs_svh_scales_torch(
    col_rms: Any,
    out_fisher: Any | None,
    eps: float = 0.015,
    preserve_rms_mean: bool = False,
    max_ratio_guard: float = 1.0,
    block_size: int = 128,
    energy_tol: float = 0.05,
    mode: str = "block128",
    max_block_rms: float = 2.0,
) -> tuple[Any, dict[str, Any]]:
    """Cauchy-Schwarz output-channel scaling `svh` (`block128`, `global_capped`, `global_uncapped`)."""
    torch = require_torch()

    if mode not in ("global_capped", "block128", "global_uncapped"):
        raise ValueError(f"invalid cs_svh mode={mode!r}")

    rms = col_rms.double()
    _check_finite_torch(rms, "col_rms")
    is_1d = rms.ndim == 1
    if is_1d:
        rms2 = rms.unsqueeze(0)
    elif rms.ndim == 2:
        rms2 = rms
    else:
        raise ValueError(f"col_rms must be 1-D or 2-D, got shape {tuple(rms.shape)}")
    B, N = rms2.shape
    dev = rms2.device

    def _plain_row(r: Any) -> Any:
        live = r > 1e-30
        if not bool(live.any()):
            return torch.full_like(r, 0.1).clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE)
        rmean = r[live].mean().clamp(min=1e-30)
        base = r if preserve_rms_mean else (r / rmean)
        return torch.where(
            live, base, torch.full_like(base, 0.1 if not preserve_rms_mean else float(rmean) * 0.1)
        ).clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE)

    if out_fisher is None:
        out_rows = torch.stack([_plain_row(rms2[b]) for b in range(B)], dim=0)
        res = out_rows[0] if is_1d else out_rows
        return res, {
            "mode": mode,
            "used_cs_count": 0,
            "total_rows": B,
            "mean_pred_ratio_vs_rms": 1.0,
            "max_block_rms_seen": 1.0,
        }

    f_t = torch.as_tensor(out_fisher, dtype=torch.float64, device=dev)
    f2 = f_t.unsqueeze(0) if f_t.ndim == 1 else f_t
    if f2.shape != (B, N):
        raise ValueError(f"out_fisher shape {tuple(f2.shape)} != col_rms shape {(B, N)}")

    eff_blk = block_size if (block_size > 0 and block_size <= N and (N % block_size) == 0) else N
    n_blks = N // eff_blk

    def _solve_block128_row(
        r: Any,
        c: Any,
        f_pos: Any,
        live: Any,
        plain: Any,
        rmean_row: Any,
        row_scale: float,
    ) -> tuple[Any, float, float, int, bool]:
        t_out = plain.clone()
        blk_ratios: list[float] = []
        row_imp = False
        max_ed = 0.0
        rej = 0
        dead_val = float(rmean_row.item()) * 0.1 if preserve_rms_mean else 0.1
        for bi in range(n_blks):
            s0, s1 = bi * eff_blk, (bi + 1) * eff_blk
            cb = c[s0:s1]
            fb = f_pos[s0:s1]
            lb = live[s0:s1]
            pb = plain[s0:s1]
            if not bool(lb.any()):
                continue
            f_bar = float(fb[lb].mean().item())
            if not math.isfinite(f_bar) or f_bar <= 0.0:
                blk_ratios.append(1.0)
                continue
            sb = (fb / f_bar) + float(eps)
            t0 = (cb / sb).pow(0.25)
            e_mean = float((cb[lb] / (t0[lb] * t0[lb]).clamp(min=1e-30)).mean().item())
            if not math.isfinite(e_mean) or e_mean <= 1e-30:
                blk_ratios.append(1.0)
                continue
            t_raw_b = t0 * math.sqrt(e_mean) * row_scale
            t_cand_b = torch.where(lb, t_raw_b, torch.full_like(t_raw_b, dead_val)).clamp(
                min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE
            )
            t_fp16 = t_cand_b.half().double()
            p_fp16 = pb.half().double()
            fl, cl = fb[lb], cb[lb]
            t_l2 = (t_fp16[lb] * t_fp16[lb]).clamp(min=1e-30)
            p_l2 = (p_fp16[lb] * p_fp16[lb]).clamp(min=1e-30)
            e_cs_fp16 = float((cl / t_l2).mean().item())
            e_plain_fp16 = float((cl / p_l2).mean().item())
            e_ratio = e_cs_fp16 / max(e_plain_fp16, 1e-30)
            obj_cs = float((fl * t_l2).sum().item() * (cl / t_l2).sum().item())
            obj_rms = float((fl * p_l2).sum().item() * (cl / p_l2).sum().item())
            br = obj_cs / max(obj_rms, 1e-30)
            energy_ok = math.isfinite(e_ratio) and abs(e_ratio - 1.0) <= float(energy_tol)
            if not energy_ok:
                rej += 1
            if math.isfinite(br) and br < float(max_ratio_guard) - 1e-9 and energy_ok:
                t_out[s0:s1] = t_cand_b
                blk_ratios.append(br)
                max_ed = max(max_ed, abs(e_ratio - 1.0))
                row_imp = True
            else:
                blk_ratios.append(1.0)
        return t_out, (float(np.mean(blk_ratios)) if blk_ratios else 1.0), max_ed, rej, row_imp

    out_list = []
    ratios: list[float] = []
    max_energy_drift = 0.0
    max_block_rms_seen = 1.0
    rejected_energy_blocks = 0
    capped_blocks_total = 0
    used_cs = 0
    cap_e = (
        float(max_block_rms) * float(max_block_rms)
        if (mode == "global_capped" and max_block_rms > 1.0)
        else float("inf")
    )

    for b in range(B):
        r = rms2[b]
        f = f2[b]
        plain = _plain_row(r)
        live = r > 1e-30
        if not bool(live.any()) or not bool(torch.isfinite(f).all()):
            out_list.append(plain)
            ratios.append(1.0)
            continue
        f_pos = f.clamp(min=0.0)
        rmean_row = r[live].mean().clamp(min=1e-30)
        row_scale = 1.0 if preserve_rms_mean else (1.0 / float(rmean_row.item()))
        c = r * r

        if mode == "block128":
            t_out, r_rat, r_ed, r_rej, r_imp = _solve_block128_row(
                r, c, f_pos, live, plain, rmean_row, row_scale
            )
            out_list.append(t_out)
            ratios.append(r_rat)
            max_energy_drift = max(max_energy_drift, r_ed)
            rejected_energy_blocks += r_rej
            if r_imp:
                used_cs += 1
            continue

        f_bar_g = float(f_pos[live].mean().item())
        if not math.isfinite(f_bar_g) or f_bar_g <= 0.0:
            out_list.append(plain)
            ratios.append(1.0)
            continue

        s_g = (f_pos / f_bar_g) + float(eps)
        t0 = (c / s_g).pow(0.25)
        p_fp16 = plain.half().double()
        e_plain_g = float((c[live] / (p_fp16[live] * p_fp16[live]).clamp(min=1e-30)).mean().item())
        e_t0_g = float((c[live] / (t0[live] * t0[live]).clamp(min=1e-30)).mean().item())
        if (
            not math.isfinite(e_t0_g)
            or e_t0_g <= 1e-30
            or not math.isfinite(e_plain_g)
            or e_plain_g <= 1e-30
        ):
            out_list.append(plain)
            ratios.append(1.0)
            continue

        t_cur = t0 * math.sqrt(e_t0_g / e_plain_g)
        if math.isfinite(cap_e) and n_blks > 1:
            e_rel = (c / (t_cur * t_cur).clamp(min=1e-30)) / e_plain_g
            e_rel = torch.where(live, e_rel, torch.zeros_like(e_rel))
            live_2d = live.reshape(n_blks, eff_blk)
            live_cnt = live_2d.double().sum(dim=1)
            tot_live = float(live_cnt.sum().item())
            blk_e = e_rel.reshape(n_blks, eff_blk).sum(dim=1) / live_cnt.clamp(min=1.0)
            capped_mask = torch.zeros((n_blks,), dtype=torch.bool, device=dev)
            for _ in range(8):
                over = (blk_e > cap_e * (1.0 + 1e-9)) & (live_cnt > 0) & (~capped_mask)
                if not bool(over.any()):
                    break
                capped_mask = capped_mask | over
                used_e = float((live_cnt[capped_mask] * cap_e).sum().item())
                rem_e = max(tot_live - used_e, 1e-12)
                uncapped = (~capped_mask) & (live_cnt > 0)
                if not bool(uncapped.any()):
                    blk_e = torch.where(live_cnt > 0, torch.ones_like(blk_e), blk_e)
                    break
                cur_uncapped_sum = float((live_cnt[uncapped] * blk_e[uncapped]).sum().item())
                scale_unc = rem_e / max(cur_uncapped_sum, 1e-30)
                blk_e = torch.where(capped_mask, torch.full_like(blk_e, cap_e), blk_e * scale_unc)
            if bool(capped_mask.any()):
                capped_blocks_total += int(capped_mask.sum().item())
                orig_blk_e = e_rel.reshape(n_blks, eff_blk).sum(dim=1) / live_cnt.clamp(min=1.0)
                mult_blk = torch.where(
                    (live_cnt > 0) & (blk_e > 1e-30),
                    torch.sqrt((orig_blk_e / blk_e.clamp(min=1e-30)).clamp(min=1e-30)),
                    torch.ones_like(blk_e),
                )
                t_cur = (t_cur.reshape(n_blks, eff_blk) * mult_blk[:, None]).reshape(N)

        dead_val = float(rmean_row.item()) * 0.1 if preserve_rms_mean else 0.1
        t_cand = torch.where(live, t_cur, torch.full_like(t_cur, dead_val)).clamp(
            min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE
        )
        t_fp16 = t_cand.half().double()
        fl, cl = f_pos[live], c[live]
        t_l2 = (t_fp16[live] * t_fp16[live]).clamp(min=1e-30)
        p_l2 = (p_fp16[live] * p_fp16[live]).clamp(min=1e-30)
        e_cs_fp16 = float((cl / t_l2).mean().item())
        e_ratio = e_cs_fp16 / max(e_plain_g, 1e-30)
        obj_cs = float((fl * t_l2).sum().item() * (cl / t_l2).sum().item())
        obj_rms = float((fl * p_l2).sum().item() * (cl / p_l2).sum().item())
        gr = obj_cs / max(obj_rms, 1e-30)

        blk_rms_ok = True
        row_max_brms = 1.0
        if n_blks > 1:
            e_all_fp16 = torch.where(
                live,
                (c / (t_fp16 * t_fp16).clamp(min=1e-30)) / max(e_plain_g, 1e-30),
                torch.zeros_like(c),
            )
            lcnt = live.reshape(n_blks, eff_blk).double().sum(dim=1)
            eb_fp16 = e_all_fp16.reshape(n_blks, eff_blk).sum(dim=1) / lcnt.clamp(min=1.0)
            row_max_brms = (
                math.sqrt(max(float(eb_fp16[lcnt > 0].max().item()), 0.0))
                if bool((lcnt > 0).any())
                else 1.0
            )
            if math.isfinite(cap_e) and row_max_brms > float(max_block_rms) * (
                1.0 + float(energy_tol)
            ):
                blk_rms_ok = False

        energy_ok = (
            math.isfinite(e_ratio) and abs(e_ratio - 1.0) <= float(energy_tol) and blk_rms_ok
        )
        if math.isfinite(gr) and gr < float(max_ratio_guard) - 1e-9 and energy_ok:
            out_list.append(t_cand)
            ratios.append(gr)
            max_energy_drift = max(max_energy_drift, abs(e_ratio - 1.0))
            max_block_rms_seen = max(max_block_rms_seen, row_max_brms)
            used_cs += 1
        else:
            rejected_energy_blocks += 1
            t_fb, r_rat, r_ed, r_rej, r_imp = _solve_block128_row(
                r, c, f_pos, live, plain, rmean_row, row_scale
            )
            out_list.append(t_fb)
            ratios.append(r_rat)
            max_energy_drift = max(max_energy_drift, r_ed)
            rejected_energy_blocks += r_rej
            if r_imp:
                used_cs += 1

    out_all = torch.stack(out_list, dim=0)
    res = out_all[0] if is_1d else out_all
    return res, {
        "mode": mode,
        "max_block_rms_cap": float(max_block_rms),
        "max_block_rms_seen": round(float(max_block_rms_seen), 6),
        "capped_blocks_total": int(capped_blocks_total),
        "used_cs_count": used_cs,
        "total_rows": B,
        "mean_pred_ratio_vs_rms": round(float(np.mean(ratios)), 6) if ratios else 1.0,
        "min_pred_ratio_vs_rms": round(float(np.min(ratios)), 6) if ratios else 1.0,
        "max_fp16_energy_drift": round(float(max_energy_drift), 6),
        "rejected_energy_blocks": int(rejected_energy_blocks),
    }


def regularize_plain(
    Wt: Any, seeds: list[tuple[int, int]], *, use_exact_fwht: bool = True
) -> dict[str, Any]:
    """Exact port of `S.regularize(Wt, seeds)` (`Wt [B, k, n]` FP64)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Wt)
    _check_finite_torch(Wt, "Wt")
    hc_fn = hessian.had_cols_exact if use_exact_fwht else hessian.had_cols
    hr_fn = hessian.had_rows_exact if use_exact_fwht else hessian.had_rows
    with torch.no_grad():
        _B, k, n = Wt.shape
        dev = Wt.device
        osc = Wt.square().mean(1).sqrt()
        osc = osc / osc.mean(-1, keepdim=True).clamp(min=1e-30)
        osc = torch.where(osc < 1e-30, torch.full_like(osc, 0.1), osc).clamp(min=FP16_MIN_NORMAL)
        sv = torch.stack([sign_vec(sd[1], n, dev) for sd in seeds]) * osc
        svh = sv.half().double()
        W1 = hc_fn(Wt / svh[:, None, :])
        isc = W1.square().mean(2).sqrt()
        isc = torch.where(isc < 1e-30, torch.full_like(isc, 0.1), isc).clamp(min=FP16_MIN_NORMAL)
        su = torch.stack([sign_vec(sd[0], k, dev) for sd in seeds]) * isc
        return {"su": su, "svh": svh, "W1": W1, "inner": hr_fn(W1 / su[:, :, None])}


def regularize_wave3(
    Wt: Any,
    seeds: list[tuple[int, int]],
    *,
    out_fisher: Any | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    use_exact_fwht: bool = True,
) -> dict[str, Any]:
    """Wave-3 regularization with optional Cauchy-Schwarz `svh` scaling."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Wt, out_fisher)
    _check_finite_torch(Wt, "Wt")
    if out_fisher is None:
        reg = regularize_plain(Wt, seeds, use_exact_fwht=use_exact_fwht)
        reg["cs_stats"] = {
            "mode": cs_mode,
            "used_cs_count": 0,
            "total_rows": int(Wt.shape[0]),
            "mean_pred_ratio_vs_rms": 1.0,
        }
        return reg

    hc_fn = hessian.had_cols_exact if use_exact_fwht else hessian.had_cols
    hr_fn = hessian.had_rows_exact if use_exact_fwht else hessian.had_rows
    with torch.no_grad():
        _B, k, n = Wt.shape
        dev = Wt.device
        col_rms = Wt.square().mean(1).sqrt()
        osc, cs_stats = compute_cs_svh_scales_torch(
            col_rms,
            out_fisher,
            eps=float(cs_eps),
            preserve_rms_mean=False,
            max_ratio_guard=1.0,
            mode=cs_mode,
            max_block_rms=float(cs_max_block_rms),
        )
        sv = torch.stack([sign_vec(sd[1], n, dev) for sd in seeds]) * osc
        svh = sv.half().double()
        W1 = hc_fn(Wt / svh[:, None, :])
        isc = W1.square().mean(2).sqrt()
        isc = torch.where(isc < 1e-30, torch.full_like(isc, 0.1), isc).clamp(
            min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE
        )
        su = torch.stack([sign_vec(sd[0], k, dev) for sd in seeds]) * isc
        return {
            "su": su,
            "svh": svh,
            "W1": W1,
            "inner": hr_fn(W1 / su[:, :, None]),
            "cs_stats": cs_stats,
        }


def regularize(
    wt: Any,
    seeds: list[tuple[int, int]],
    *,
    out_fisher: Any | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    impl: str = "ref",
) -> dict[str, Any]:
    if impl not in ("ref", "fast"):
        raise ValueError(f"unknown impl {impl!r}; expected 'ref' or 'fast'")
    return regularize_wave3(
        wt,
        seeds,
        out_fisher=out_fisher,
        cs_eps=float(cs_eps),
        cs_mode=cs_mode,
        cs_max_block_rms=float(cs_max_block_rms),
        use_exact_fwht=(impl == "fast"),
    )


def gscale(
    inner: Any,
    quant: Any,
    n_tiles: int = G_TILES,
    grid: tuple[float, ...] = G_GRID,
) -> Any:
    """Per-matrix global scale `g` via grid search on wrapped-diagonal sample tiles."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(inner)
    _check_finite_torch(inner, "inner")
    with torch.no_grad():
        B, k, n = inner.shape
        if k <= 0 or n <= 0 or k % TILE != 0 or n % TILE != 0:
            raise ValueError(f"gscale requires k, n positive multiples of {TILE}, got ({k}, {n})")
        tk, tn = k // TILE, n // TILE
        a = torch.tensor([i % tk for i in range(n_tiles)], device=inner.device)
        c = torch.tensor([(7 * i + 3) % tn for i in range(n_tiles)], device=inner.device)
        x = inner.reshape(B, tk, TILE, tn, TILE).permute(0, 1, 3, 2, 4)[:, a, c]
        t = x.reshape(-1, TW)[:, torch.from_numpy(PERM).to(inner.device)].double()
        errs = []
        for g in grid:
            q, _ = quant(t * (g * quant.c))
            errs.append(
                ((t * (g * quant.c) - q) / (g * quant.c)).square().reshape(B, n_tiles * TW).sum(1)
            )
        best = torch.stack(errs).argmin(0)
        return torch.tensor(grid, dtype=torch.float64, device=inner.device)[best]


def finalize_su(
    reg: dict[str, Any],
    g: Any,
    quant: Any,
    *,
    use_exact_fwht: bool = True,
) -> dict[str, Any]:
    """Fold global scale `g` and LUT RMS `c` into FP16-exact `suh` and compute raw trellis `target`."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(reg["su"], reg["W1"], g)
    hr_fn = hessian.had_rows_exact if use_exact_fwht else hessian.had_rows
    v = reg["su"] / (g[:, None] * quant.c)
    suh = (torch.sign(v) * v.abs().clamp(min=FP16_MIN_NORMAL)).half().double()
    return {
        "suh": suh,
        "svh": reg["svh"],
        "target": hr_fn(reg["W1"] / suh[:, :, None]),
        "n_suh_clamped": int((v.abs() < FP16_MIN_NORMAL).sum()),
    }


def reconstruct(Q_raw: Any, suh: Any, svh: Any, *, use_exact_fwht: bool = True) -> Any:
    """EXL3 layout `[B, k, n]` -> original-domain `Wt = diag(suh) Had_k V Had_n diag(svh)`."""
    hessian._check_cuda_tf32_off(Q_raw, suh, svh)
    _check_finite_torch(Q_raw, "Q_raw")
    _check_finite_torch(suh, "suh")
    _check_finite_torch(svh, "svh")
    hc_fn = hessian.had_cols_exact if use_exact_fwht else hessian.had_cols
    hr_fn = hessian.had_rows_exact if use_exact_fwht else hessian.had_rows
    Q = Q_raw.double()
    return hc_fn(hr_fn(Q) * suh[:, :, None]) * svh[:, None, :]
