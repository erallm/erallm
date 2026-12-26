"""Streaming 2-point within-layer expert quantization and allocation (`probe_mode='two_point'`)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import experts, mckp, mckp_adapters
from erallm_quant.config import check_write_path_strict
from erallm_quant.mckp.two_point import _choices_digest

from .env_lock import _atomic_savez, _sha256_file

TWO_POINT_ALGO_VERSION: int = 2


def validate_two_point_run_config(
    *,
    e_cfg: Any,
    cost_spec: mckp.CostSpec,
    env_spec: mckp.EnvelopeSpec | str | None,
    run_pass2_cross_layer: bool,
    save_pool: bool,
    stop_after: str | None,
    pairs: tuple[tuple[int, int], ...],
    alloc_grid: str,
    units_by_layer: Sequence[int],
    sel_layers: Iterable[int],
    n_exp: int,
) -> None:
    """Fail closed before GPU work if `probe_mode='two_point'` is paired with unsupported modes."""
    if save_pool:
        raise ValueError("experts.probe_mode='two_point' cannot be combined with save_pool=True")
    if run_pass2_cross_layer:
        raise ValueError(
            "experts.probe_mode='two_point' cannot be combined with inline allocation.cross_layer; "
            "pass pre-planned units_by_layer or use probe_mode='grid'"
        )
    if stop_after == "pass1":
        raise ValueError("experts.probe_mode='two_point' does not support stop_after='pass1'")
    if env_spec not in (None, "none"):
        raise ValueError("experts.probe_mode='two_point' requires allocation.envelope='none'")
    if cost_spec.cost_mode != "rob_only":
        raise ValueError(
            f"experts.probe_mode='two_point' requires allocation.cost.cost_mode='rob_only', "
            f"got {cost_spec.cost_mode!r}"
        )
    alloc_pairs, _, _ = mckp.pair_grid_def(alloc_grid)
    pair_set = set(pairs)
    alloc_set = set(alloc_pairs)
    if not alloc_set.issubset(pair_set):
        extra = sorted(alloc_set - pair_set)
        raise ValueError(
            f"allocation.pair_grid={alloc_grid!r} contains pair(s) {extra} "
            f"not in experts.pair_grid={e_cfg.pair_grid!r}"
        )
    min_u_alloc = n_exp * min(2 * kg + kd for kg, kd in alloc_pairs)
    max_u_alloc = n_exp * max(2 * kg + kd for kg, kd in alloc_pairs)
    for l_idx in sel_layers:
        u = int(units_by_layer[l_idx])
        if u < min_u_alloc or u > max_u_alloc:
            raise ValueError(
                f"L{l_idx:02d} (U={u}): outside feasible range [{min_u_alloc}, {max_u_alloc}] "
                f"for allocation.pair_grid={alloc_grid!r}"
            )
        b, _, _ = mckp.select_two_point_pool(u, n_exp)
        needed = ((6, 6),) if b >= 6 else ((b, b), (b, b + 1))
        missing = [p for p in needed if p not in alloc_set]
        if missing:
            raise ValueError(
                f"L{l_idx:02d} (U={u}, b={b}): allocation.pair_grid={alloc_grid!r} "
                f"is missing required two_point probe pair(s) {missing}"
            )


def _solve_guarded_full_grid(
    *,
    e_in: np.ndarray,
    e_ood: np.ndarray,
    sig_in: float,
    sig_ood: float,
    counts: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    u_target: int,
    cost_spec: mckp.CostSpec,
    max_groups: int,
    cold_min_bits: int,
) -> tuple[list[tuple[int, int]], float, int, bool, str]:
    """Solve full-grid robust MCKP with the same `cold_min_bits` guard semantics as `allocate_two_point`."""
    cost_mat, _ = mckp.compute_robust_layer_costs(
        e_in,
        e_ood,
        sig_in,
        sig_ood,
        counts,
        pairs,
        pairs,
        mode=cost_spec.cost_mode,
        gamma=cost_spec.gamma,
        lam_rob=cost_spec.lam_rob,
        pen2=cost_spec.pen2,
        n_floor=cost_spec.n_floor,
        trim_lo=cost_spec.trim_lo,
        trim_hi=cost_spec.trim_hi,
        winsor_q=cost_spec.winsor_q,
        lam_ood_orig=cost_spec.lam_ood,
    )
    forbid, _ = mckp.cold_mask(
        counts,
        pairs,
        cold_tok_thresh=mckp.DEFAULT_COLD_TOK_THRESH,
        cold_min_bits=int(cold_min_bits),
    )
    pidx = {p: j for j, p in enumerate(pairs)}
    pair_units = [2 * g + d for g, d in pairs]
    cold_guard_dropped = False
    choices: list[tuple[int, int]] | None = None
    opt_cost = 0.0
    n_groups = 0
    if cold_min_bits > 0 and bool(forbid.any()):
        if mckp._subset_can_reach_exact_masked(~forbid, pair_units, u_target):
            infeas_val = max(
                mckp.INFEASIBLE_COST,
                float(np.max(cost_mat)) * 1e6 + mckp.INFEASIBLE_COST,
            )
            c_guarded = np.where(forbid, infeas_val, cost_mat)
            try:
                cand_ch, cand_cost, cand_ng = mckp.enforce_max_groups_mckp(
                    c_guarded, pairs, u_target, max_groups=max_groups
                )
                if any(forbid[e, pidx[ch]] for e, ch in enumerate(cand_ch)):
                    cold_guard_dropped = True
                else:
                    choices, opt_cost, n_groups = cand_ch, float(cand_cost), int(cand_ng)
            except (RuntimeError, ValueError, AssertionError):
                cold_guard_dropped = True
        else:
            cold_guard_dropped = True
    if choices is None:
        ch_u, cost_u, ng_u = mckp.enforce_max_groups_mckp(
            cost_mat, pairs, u_target, max_groups=max_groups
        )
        choices, opt_cost, n_groups = ch_u, float(cost_u), int(ng_u)
    return choices, opt_cost, n_groups, cold_guard_dropped, _choices_digest(choices)


def _merge_wave3_diags(diags: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-subcall `wave3` diagnostics: probe holds per-expert stats; sum rate/call stats."""
    if not diags:
        return {}
    base = dict(diags[0])
    total_sec = sum(float(d.get("quant_sec", 0.0)) for d in diags)
    pol_acc = {"g": 0, "u": 0, "d": 0}
    pol_tot = {"g": 0, "u": 0, "d": 0}
    pol_wsum = {"g": 0.0, "u": 0.0, "d": 0.0}
    fast_merged: dict[str, int] | None = None
    for d in diags:
        pa = d.get("polish_accepted", {})
        pt = d.get("polish_total", {})
        pr = d.get("polish_mean_h_ratio", {})
        for nm in ("g", "u", "d"):
            t_nm = int(pt.get(nm, 0))
            pol_acc[nm] += int(pa.get(nm, 0))
            pol_tot[nm] += t_nm
            pol_wsum[nm] += float(pr.get(nm, 1.0)) * t_nm
        fs = d.get("fast_stats")
        if isinstance(fs, dict):
            if fast_merged is None:
                fast_merged = {k: 0 for k in fs}
            for k, v in fs.items():
                fast_merged[k] = fast_merged.get(k, 0) + int(v)
    base["polish_accepted"] = pol_acc
    base["polish_total"] = pol_tot
    base["polish_mean_h_ratio"] = {
        nm: round(pol_wsum[nm] / pol_tot[nm], 6) if pol_tot[nm] > 0 else 1.0
        for nm in ("g", "u", "d")
    }
    base["quant_sec"] = round(total_sec, 2)
    base["two_point_subcalls"] = len(diags)
    if fast_merged is not None:
        base["fast_stats"] = fast_merged
    return base


def quantize_and_allocate_two_point_layer(
    l_idx: int,
    *,
    u_target: int,
    lw: dict[str, Any],
    mm_q_t: Any,
    mm_bf_t: Any,
    r_idx: Any,
    r_w: Any,
    cnts: Any,
    n_tok_l: int,
    offs: dict[str, tuple[int, int]],
    pairs: tuple[tuple[int, int], ...],
    alloc_grid: str,
    quants_w15: dict[int, Any],
    e_cfg: Any,
    fisher_l: dict[str, Any] | None,
    n_exp: int,
    impl: str,
    use_wstar: bool,
    cost_spec: mckp.CostSpec,
    ood_per_dom: int,
    costs_dir: Path,
    cand_root: str,
    allowed_w: tuple[str, ...],
    forbidden: Iterable[str | Path],
    torch_mod: Any,
    dev: Any,
) -> dict[str, Any]:
    """Run probe -> 2% tail -> slope-guarded fallback -> selective final encode for one layer."""
    alloc_pairs, alloc_rates_gu, alloc_rates_dn = mckp.pair_grid_def(alloc_grid)
    if not set(alloc_pairs).issubset(set(pairs)):
        raise ValueError(
            f"allocation.pair_grid={alloc_grid!r} is not a subset of experts.pair_grid"
        )
    eff_tail_frac = (
        float(e_cfg.probe_tail_frac)
        if e_cfg.probe_tail_frac is not None
        else float(mckp.DEFAULT_TAIL_FRAC)
    )
    eff_cold_min = (
        int(e_cfg.cold_min_bits)
        if e_cfg.cold_min_bits is not None
        else int(mckp.DEFAULT_COLD_MIN_BITS)
    )

    b, _, _ = mckp.select_two_point_pool(u_target, n_exp)
    words_l: dict[tuple[str, int], np.ndarray] = {}
    suh_store: dict[tuple[str, int], np.ndarray] = {}
    svh_store: dict[tuple[str, int], np.ndarray] = {}
    gu_mm: dict[int, np.ndarray] = {}
    dn_mm: dict[int, np.ndarray] = {}
    encoded_mats = 0
    full_grid_mats = n_exp * (2 * len(alloc_rates_gu) + len(alloc_rates_dn))
    sub_diags: list[dict[str, Any]] = []

    def _quant_sub(
        sub_gu: tuple[int, ...],
        sub_dn: tuple[int, ...],
        expert_ids: Sequence[int],
        ref_k: int,
    ) -> None:
        nonlocal encoded_mats
        if not expert_ids or (not sub_gu and not sub_dn):
            return
        qres = experts.quantize_layer_experts_wave3(
            l_idx,
            lw["W_gu"],
            lw["W_dn"],
            mm_q_t,
            r_idx,
            r_w,
            sub_gu,
            sub_dn,
            quants_w15,
            dev,
            h_in_mode=str(e_cfg.h_in_mode),
            loost_cold_thresh=int(e_cfg.loost_cold_thresh),
            yaqa_fisher=bool(e_cfg.yaqa_fisher),
            safe_yaqa=bool(e_cfg.safe_yaqa),
            fisher_layer=fisher_l,
            cs_svh=bool(e_cfg.cs_svh),
            cs_eps=float(e_cfg.cs_eps),
            cs_mode=str(e_cfg.cs_mode),
            cs_max_block_rms=float(e_cfg.cs_max_block_rms),
            polish_scales=bool(e_cfg.polish_scales),
            polish_lam_u=float(e_cfg.polish_lam_u),
            polish_lam_v=float(e_cfg.polish_lam_v),
            chain_quant_gu_to_dn=bool(e_cfg.chain_quant_gu),
            mm_bf16=(mm_bf_t if use_wstar else None),
            comp_alpha_max=float(e_cfg.comp_alpha_max),
            expert_indices=expert_ids,
            ref_k_gu=ref_k,
            words_l=words_l,
            suh_store=suh_store,
            svh_store=svh_store,
            gu_mm=gu_mm,
            dn_mm=dn_mm,
            impl=impl,
        )
        encoded_mats += len(expert_ids) * (2 * len(sub_gu) + len(sub_dn))
        sub_diags.append(qres["diag"])

    all_experts = list(range(n_exp))
    costs_path = check_write_path_strict(
        costs_dir / f"mckp_costs_L{l_idx:02d}.npz",
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        field_name=f"mckp_costs_L{l_idx:02d}.npz",
    )

    if b >= 6:
        res = mckp.allocate_two_point(
            u_target,
            cnts,
            pairs=alloc_pairs,
            pool_name=str(alloc_grid),
            max_groups=int(e_cfg.max_groups),
            tail_frac=eff_tail_frac,
            cold_min_bits=eff_cold_min,
            lam_rob=float(cost_spec.lam_rob),
            trim_lo=float(cost_spec.trim_lo),
            trim_hi=float(cost_spec.trim_hi),
        )
        _quant_sub((6,), (6,), all_experts, ref_k=6)
        _atomic_savez(
            costs_path,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            probe_mode=np.asarray("two_point"),
            zero_probe=np.asarray(True),
            fallback_triggered=np.asarray(False),
            cost_matrix=res.cost_matrix,
            sig_in=np.float64(0.0),
            sig_ood=np.float64(0.0),
            pairs=np.array(alloc_pairs, dtype=np.int32),
            expert_tok_counts=cnts.astype(np.int64),
            n_calib_tok=np.int64(n_tok_l),
        )
        receipt = {
            **res.receipt,
            "fallback_triggered": False,
            "fallback_reason": None,
            "encoded_mats": int(encoded_mats),
            "full_grid_mats": int(full_grid_mats),
            "encoded_mats_per_expert": round(float(encoded_mats) / max(n_exp, 1), 4),
        }
        return {
            "choices": res.choices,
            "opt_cost": float(res.opt_cost),
            "n_groups": int(res.n_groups),
            "words_l": words_l,
            "suh_store": suh_store,
            "svh_store": svh_store,
            "gu_mm": gu_mm,
            "dn_mm": dn_mm,
            "diag": _merge_wave3_diags(sub_diags),
            "receipt": receipt,
            "costs_sha": _sha256_file(costs_path),
        }

    probe_pairs: tuple[tuple[int, int], ...] = ((b, b), (b, b + 1))
    _quant_sub((b,), (b, b + 1), all_experts, ref_k=b)
    probe_e_in, probe_e_ood, sig_in, sig_ood = mckp_adapters.compute_mckp_union_tables_q4(
        lw["W_gu"],
        lw["W_dn"],
        mm_q_t,
        offs,
        r_idx,
        r_w,
        gu_mm,
        dn_mm,
        dev,
        torch_mod,
        pairs=probe_pairs,
        ood_per_dom=int(ood_per_dom),
    )

    miss_gu = tuple(k for k in alloc_rates_gu if k != b)
    miss_dn = tuple(k for k in alloc_rates_dn if k not in (b, b + 1))
    tail_set: set[int] = set()
    tail_measured: dict[str, np.ndarray] = {}

    def _measure_tail(
        tail_arr: np.ndarray, active_pairs: tuple[tuple[int, int], ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        t_list = [int(i) for i in tail_arr.tolist()]
        tail_set.update(t_list)
        _quant_sub(miss_gu, miss_dn, t_list, ref_k=b)
        t_ei_all, t_eo_all, _, _ = mckp_adapters.compute_mckp_union_tables_q4(
            lw["W_gu"],
            lw["W_dn"],
            mm_q_t,
            offs,
            r_idx,
            r_w,
            gu_mm,
            dn_mm,
            dev,
            torch_mod,
            pairs=active_pairs,
            ood_per_dom=int(ood_per_dom),
            expert_indices=t_list,
        )
        t_ei = t_ei_all[tail_arr]
        t_eo = t_eo_all[tail_arr]
        tail_measured["e_in"] = t_ei
        tail_measured["e_ood"] = t_eo
        return t_ei, t_eo

    res = mckp.allocate_two_point(
        u_target,
        cnts,
        probe_e_in=probe_e_in,
        probe_e_ood=probe_e_ood,
        measure_tail_fn=_measure_tail,
        pairs=alloc_pairs,
        pool_name=str(alloc_grid),
        max_groups=int(e_cfg.max_groups),
        tail_frac=eff_tail_frac,
        cold_min_bits=eff_cold_min,
        lam_rob=float(cost_spec.lam_rob),
        trim_lo=float(cost_spec.trim_lo),
        trim_hi=float(cost_spec.trim_hi),
    )

    fallback_triggered = False
    fallback_reason: str | None = None
    if res.tail_indices:
        sm = res.measured_slope_median
        if sm is None or not (mckp.SLOPE_FALLBACK_LO <= float(sm) <= mckp.SLOPE_FALLBACK_HI):
            fallback_triggered = True
            fallback_reason = (
                f"measured_slope_median={sm!r} outside "
                f"[{mckp.SLOPE_FALLBACK_LO}, {mckp.SLOPE_FALLBACK_HI}]"
            )

    fb_cold_guard_dropped: bool | None = None
    fb_choices_sha: str | None = None
    if fallback_triggered:
        rem_experts = [e for e in all_experts if e not in tail_set]
        _quant_sub(miss_gu, miss_dn, rem_experts, ref_k=b)
        full_e_in, full_e_ood, sig_in, sig_ood = mckp_adapters.compute_mckp_union_tables_q4(
            lw["W_gu"],
            lw["W_dn"],
            mm_q_t,
            offs,
            r_idx,
            r_w,
            gu_mm,
            dn_mm,
            dev,
            torch_mod,
            pairs=alloc_pairs,
            ood_per_dom=int(ood_per_dom),
        )
        choices, opt_cost, ng, fb_cold_guard_dropped, fb_choices_sha = _solve_guarded_full_grid(
            e_in=full_e_in,
            e_ood=full_e_ood,
            sig_in=float(sig_in),
            sig_ood=float(sig_ood),
            counts=cnts,
            pairs=alloc_pairs,
            u_target=u_target,
            cost_spec=cost_spec,
            max_groups=int(e_cfg.max_groups),
            cold_min_bits=eff_cold_min,
        )
        _atomic_savez(
            costs_path,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            probe_mode=np.asarray("two_point"),
            fallback_triggered=np.asarray(True),
            e_in=full_e_in,
            e_ood=full_e_ood,
            sig_in=np.float64(sig_in),
            sig_ood=np.float64(sig_ood),
            pairs=np.array(alloc_pairs, dtype=np.int32),
            expert_tok_counts=cnts.astype(np.int64),
            n_calib_tok=np.int64(n_tok_l),
        )
    else:
        need_gu: dict[int, list[int]] = {}
        need_dn: dict[int, list[int]] = {}
        for e_idx, (kg, kd) in enumerate(res.choices):
            if e_idx in tail_set:
                continue
            if kg != b:
                need_gu.setdefault(int(kg), []).append(e_idx)
            if kd not in (b, b + 1):
                need_dn.setdefault(int(kd), []).append(e_idx)
        for kg in sorted(need_gu):
            _quant_sub((kg,), (), need_gu[kg], ref_k=b)
        for kd in sorted(need_dn):
            _quant_sub((), (kd,), need_dn[kd], ref_k=b)

        choices, opt_cost, ng = res.choices, float(res.opt_cost), int(res.n_groups)
        t_ei_save = tail_measured.get("e_in", np.empty((0, len(alloc_pairs)), dtype=np.float64))
        t_eo_save = tail_measured.get("e_ood", np.empty((0, len(alloc_pairs)), dtype=np.float64))
        _atomic_savez(
            costs_path,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            probe_mode=np.asarray("two_point"),
            fallback_triggered=np.asarray(False),
            probe_e_in=probe_e_in,
            probe_e_ood=probe_e_ood,
            probe_pairs=np.array(probe_pairs, dtype=np.int32),
            tail_indices=np.array(res.tail_indices, dtype=np.int64),
            tail_e_in=t_ei_save,
            tail_e_ood=t_eo_save,
            cost_matrix=res.cost_matrix,
            sig_in=np.float64(sig_in),
            sig_ood=np.float64(sig_ood),
            pairs=np.array(alloc_pairs, dtype=np.int32),
            expert_tok_counts=cnts.astype(np.int64),
            n_calib_tok=np.int64(n_tok_l),
        )

    receipt = {
        **res.receipt,
        "fallback_triggered": bool(fallback_triggered),
        "fallback_reason": fallback_reason,
        "encoded_mats": int(encoded_mats),
        "full_grid_mats": int(full_grid_mats),
        "encoded_mats_per_expert": round(float(encoded_mats) / max(n_exp, 1), 4),
    }
    if fallback_triggered:
        assert fb_choices_sha is not None and fb_cold_guard_dropped is not None
        receipt["rejected_two_point_choices_sha256"] = str(res.choices_sha256)
        receipt["choices_sha256"] = fb_choices_sha
        receipt["n_groups"] = int(ng)
        receipt["cold_guard_dropped"] = bool(fb_cold_guard_dropped)
    return {
        "choices": choices,
        "opt_cost": opt_cost,
        "n_groups": ng,
        "words_l": words_l,
        "suh_store": suh_store,
        "svh_store": svh_store,
        "gu_mm": gu_mm,
        "dn_mm": dn_mm,
        "diag": _merge_wave3_diags(sub_diags),
        "receipt": receipt,
        "costs_sha": _sha256_file(costs_path),
    }
