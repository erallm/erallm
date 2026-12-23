"""Calibration fitting for planner group weights `kappa_g` and layer-weight exponent `rho`."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from erallm_quant.config.guards import _is_finite_num, _is_int, _req

from .bank import CurveBank
from .sites import VALID_GROUPS, compute_site_weights

VALID_RHOS: tuple[float, ...] = (0.0, 0.5, 1.0)
VALID_SELECTION_CRITERIA: tuple[str, ...] = ("spearman_then_mse", "mse", "spearman")


@dataclass(frozen=True)
class ProbeObservation:
    """One held-out free-route KL swap measurement paired with per-site raw distortion deltas."""

    probe_id: str
    measured_kl: float
    site_deltas: Mapping[str, float]

    def __post_init__(self) -> None:
        _req(
            isinstance(self.probe_id, str) and bool(self.probe_id.strip()),
            f"probe_id must be a non-empty string, got {self.probe_id!r}",
        )
        _req(
            _is_finite_num(self.measured_kl),
            f"probe {self.probe_id!r}: measured_kl must be finite, got {self.measured_kl!r}",
        )
        object.__setattr__(self, "measured_kl", float(self.measured_kl))
        _req(
            isinstance(self.site_deltas, Mapping) and len(self.site_deltas) >= 1,
            f"probe {self.probe_id!r}: site_deltas must be a non-empty mapping",
        )
        frozen: dict[str, float] = {}
        for sid in sorted(self.site_deltas):
            val = self.site_deltas[sid]
            _req(isinstance(sid, str) and bool(sid), f"probe {self.probe_id!r}: invalid site_id")
            _req(
                _is_finite_num(val),
                f"probe {self.probe_id!r}: site_deltas[{sid!r}] must be finite, got {val!r}",
            )
            frozen[sid] = float(val)
        object.__setattr__(self, "site_deltas", MappingProxyType(frozen))


def observation_from_swap(
    bank: CurveBank,
    base_options: Mapping[str, str],
    swap_options: Mapping[str, str],
    measured_kl: float,
    probe_id: str,
) -> ProbeObservation:
    """Build a `ProbeObservation` from baseline and swapped option IDs using raw `D_i` deltas."""
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    _req(isinstance(swap_options, Mapping) and len(swap_options) >= 1, "swap_options non-empty")
    deltas: dict[str, float] = {}
    for sid, swap_oid in swap_options.items():
        site = bank.site_by_id(sid)
        _req(sid in base_options, f"probe {probe_id!r}: site {sid!r} missing from base_options")
        base_opt = site.option_by_id(base_options[sid])
        swap_opt = site.option_by_id(swap_oid)
        deltas[sid] = float(swap_opt.distortion - base_opt.distortion)
    return ProbeObservation(probe_id=probe_id, measured_kl=float(measured_kl), site_deltas=deltas)


@dataclass(frozen=True)
class KappaFitResult:
    """Result of non-negative least squares fitting of the 4 group weights `kappa_g`."""

    kappa: Mapping[str, float]
    rho: float
    requested_rho: float
    fisher_available: bool
    rho_forced_zero: bool
    mse: float
    spearman: float
    n_observations: int
    observed_groups: tuple[str, ...]
    unobserved_groups: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kappa": {g: float(self.kappa[g]) for g in VALID_GROUPS},
            "rho": float(self.rho),
            "requested_rho": float(self.requested_rho),
            "fisher_available": bool(self.fisher_available),
            "rho_forced_zero": bool(self.rho_forced_zero),
            "mse": float(self.mse),
            "spearman": float(self.spearman),
            "n_observations": int(self.n_observations),
            "observed_groups": list(self.observed_groups),
            "unobserved_groups": list(self.unobserved_groups),
        }


@dataclass(frozen=True)
class RhoCandidateScore:
    """Evaluation summary for one candidate `rho` value during calibration selection."""

    rho: float
    mse: float
    spearman: float
    kappa: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rho": float(self.rho),
            "mse": float(self.mse),
            "spearman": float(self.spearman),
            "kappa": {g: float(self.kappa[g]) for g in VALID_GROUPS},
        }


@dataclass(frozen=True)
class RhoSelectionResult:
    """Selected `(rho, kappa)` calibration parameters with per-candidate held-out scores."""

    rho: float
    kappa: Mapping[str, float]
    fisher_available: bool
    selection_mode: str
    criterion: str
    scores: tuple[RhoCandidateScore, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rho": float(self.rho),
            "kappa": {g: float(self.kappa[g]) for g in VALID_GROUPS},
            "fisher_available": bool(self.fisher_available),
            "selection_mode": self.selection_mode,
            "criterion": self.criterion,
            "scores": [s.to_dict() for s in self.scores],
        }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    n = int(values.size)
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(pred: np.ndarray, target: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation with average-rank ties (0.0 on constant/short vectors)."""
    a = np.asarray(pred, dtype=np.float64).reshape(-1)
    b = np.asarray(target, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size < 2:
        return 0.0
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    da = ra - float(ra.mean())
    db = rb - float(rb.mean())
    na = float(np.sqrt(np.dot(da, da)))
    nb = float(np.sqrt(np.dot(db, db)))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    corr = float(np.dot(da, db) / (na * nb))
    return max(-1.0, min(1.0, corr))


def solve_nnls_exact(
    design: np.ndarray,
    target: np.ndarray,
    *,
    ridge: float = 0.0,
) -> np.ndarray:
    """Exact global non-negative least squares via exhaustive active-set enumeration (K <= 8).

    Minimizes `||X @ x - y||_2^2 + ridge * ||x||_2^2` subject to `x >= 0`.
    """
    x_mat = np.asarray(design, dtype=np.float64)
    y_vec = np.asarray(target, dtype=np.float64).reshape(-1)
    _req(x_mat.ndim == 2, f"design must be 2D, got shape {x_mat.shape}")
    m, k = x_mat.shape
    _req(y_vec.shape == (m,), f"target shape {y_vec.shape} != ({m},)")
    _req(_is_finite_num(ridge) and float(ridge) >= 0.0, f"ridge must be >= 0, got {ridge!r}")
    _req(k <= 8, f"solve_nnls_exact supports K <= 8 columns, got K={k}")
    if k == 0:
        return np.zeros((0,), dtype=np.float64)

    reg = float(ridge)
    if reg > 0.0:
        x_aug = np.vstack([x_mat, math.sqrt(reg) * np.eye(k, dtype=np.float64)])
        y_aug = np.concatenate([y_vec, np.zeros((k,), dtype=np.float64)])
    else:
        x_aug = x_mat
        y_aug = y_vec

    best_x = np.zeros((k,), dtype=np.float64)
    y_norm2 = float(np.dot(y_aug, y_aug))
    if y_norm2 == 0.0:
        return best_x
    best_obj = y_norm2
    best_norm2 = 0.0
    obj_tol = 1e-12 * y_norm2

    for r in range(1, k + 1):
        for subset in itertools.combinations(range(k), r):
            idx = list(subset)
            x_sub, _, _, _ = np.linalg.lstsq(x_aug[:, idx], y_aug, rcond=None)
            x_scale = float(np.max(np.abs(x_sub))) if x_sub.size else 0.0
            if bool(np.any(x_sub < -1e-11 * x_scale)):
                continue
            x_sub_pos = np.maximum(x_sub, 0.0)
            cand = np.zeros((k,), dtype=np.float64)
            cand[idx] = x_sub_pos
            resid = x_aug @ cand - y_aug
            obj = float(np.dot(resid, resid))
            norm2 = float(np.dot(cand, cand))
            norm_tol = 1e-12 * max(best_norm2, norm2)
            if (obj < best_obj - obj_tol) or (
                abs(obj - best_obj) <= obj_tol and norm2 < best_norm2 - norm_tol
            ):
                best_obj = obj
                best_norm2 = norm2
                best_x = cand
    return best_x


def _build_design_and_target(
    bank: CurveBank,
    observations: Sequence[ProbeObservation],
    rho: float,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    _req(len(observations) >= 1, "observations must be non-empty")
    weights, fisher_avail, rho_forced_zero = compute_site_weights(bank.sites, rho)
    site_group = {s.site_id: s.group for s in bank.sites}
    g_to_col = {g: i for i, g in enumerate(VALID_GROUPS)}

    m = len(observations)
    x_mat = np.zeros((m, len(VALID_GROUPS)), dtype=np.float64)
    y_vec = np.zeros((m,), dtype=np.float64)
    for row, obs in enumerate(observations):
        _req(isinstance(obs, ProbeObservation), f"invalid observation {obs!r}")
        y_vec[row] = float(obs.measured_kl)
        for sid, delta_d in obs.site_deltas.items():
            _req(
                sid in site_group,
                f"probe {obs.probe_id!r}: site_id {sid!r} not found in CurveBank",
            )
            col = g_to_col[site_group[sid]]
            x_mat[row, col] += weights[sid] * float(delta_d)
    return x_mat, y_vec, fisher_avail, rho_forced_zero


def fit_group_kappas(
    bank: CurveBank,
    observations: Sequence[ProbeObservation],
    *,
    rho: float = 0.0,
    default_unobserved_kappa: float = 1.0,
    ridge: float = 0.0,
) -> KappaFitResult:
    """Fit non-negative group weights `kappa_g` (`ple`, `lm_head`, `dense`, `experts`) via NNLS."""
    _req(
        _is_finite_num(default_unobserved_kappa) and float(default_unobserved_kappa) >= 0.0,
        f"default_unobserved_kappa must be finite >= 0, got {default_unobserved_kappa!r}",
    )
    req_rho = float(rho)
    x_mat, y_vec, fisher_avail, rho_forced_zero = _build_design_and_target(
        bank, observations, req_rho
    )
    eff_rho = 0.0 if (rho_forced_zero or req_rho == 0.0) else req_rho

    present_groups = {s.group for s in bank.sites}
    col_energy = np.sum(np.abs(x_mat), axis=0)
    obs_cols = [i for i, e in enumerate(col_energy) if float(e) > 0.0]
    observed_groups = tuple(VALID_GROUPS[i] for i in obs_cols)
    unobserved_groups = tuple(
        g for i, g in enumerate(VALID_GROUPS) if i not in obs_cols and g in present_groups
    )

    kappa_vec = np.zeros((len(VALID_GROUPS),), dtype=np.float64)
    if obs_cols:
        solved = solve_nnls_exact(x_mat[:, obs_cols], y_vec, ridge=ridge)
        for idx, val in zip(obs_cols, solved, strict=True):
            kappa_vec[idx] = float(val)

    for i, g in enumerate(VALID_GROUPS):
        if i not in obs_cols:
            kappa_vec[i] = float(default_unobserved_kappa) if g in present_groups else 0.0

    preds = x_mat @ kappa_vec
    diff = preds - y_vec
    mse = float(np.mean(diff * diff))
    sp = spearman_rank_corr(preds, y_vec)
    kappa_map = MappingProxyType({g: float(kappa_vec[i]) for i, g in enumerate(VALID_GROUPS)})
    return KappaFitResult(
        kappa=kappa_map,
        rho=eff_rho,
        requested_rho=req_rho,
        fisher_available=fisher_avail,
        rho_forced_zero=rho_forced_zero,
        mse=mse,
        spearman=sp,
        n_observations=len(observations),
        observed_groups=observed_groups,
        unobserved_groups=unobserved_groups,
    )


def select_rho(
    bank: CurveBank,
    train_observations: Sequence[ProbeObservation],
    heldout_observations: Sequence[ProbeObservation] | None = None,
    *,
    candidate_rhos: Sequence[float] = VALID_RHOS,
    criterion: str = "spearman_then_mse",
    spearman_tie_tol: float = 1e-4,
    default_unobserved_kappa: float = 1.0,
    ridge: float = 0.0,
) -> RhoSelectionResult:
    """Select optimal `rho in {0.0, 0.5, 1.0}` and `kappa_g` via held-out or LOOCV Spearman/MSE."""
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    _req(len(train_observations) >= 1, "train_observations must be non-empty")
    _req(
        criterion in VALID_SELECTION_CRITERIA,
        f"criterion={criterion!r} not in {VALID_SELECTION_CRITERIA}",
    )
    _req(
        _is_finite_num(spearman_tie_tol) and float(spearman_tie_tol) >= 0.0,
        f"spearman_tie_tol must be finite >= 0, got {spearman_tie_tol!r}",
    )
    _req(len(candidate_rhos) >= 1, "candidate_rhos must be non-empty")
    rhos_norm: list[float] = []
    for r in candidate_rhos:
        _req(_is_finite_num(r) and float(r) in VALID_RHOS, f"rho={r!r} not in {VALID_RHOS}")
        rf = float(r)
        if rf not in rhos_norm:
            rhos_norm.append(rf)

    fisher_avail = bank.fisher_available
    eval_rhos = [0.0] if not fisher_avail else rhos_norm

    use_heldout = heldout_observations is not None and len(heldout_observations) > 0
    if use_heldout:
        selection_mode = "heldout"
    elif len(train_observations) >= 2:
        selection_mode = "loocv"
    else:
        selection_mode = "in_sample"

    scores: list[RhoCandidateScore] = []
    for r in eval_rhos:
        full_fit = fit_group_kappas(
            bank,
            train_observations,
            rho=r,
            default_unobserved_kappa=default_unobserved_kappa,
            ridge=ridge,
        )
        if use_heldout:
            assert heldout_observations is not None
            x_val, y_val, _, _ = _build_design_and_target(bank, heldout_observations, r)
            k_vec = np.array([full_fit.kappa[g] for g in VALID_GROUPS], dtype=np.float64)
            preds = x_val @ k_vec
            diff = preds - y_val
            val_mse = float(np.mean(diff * diff))
            val_sp = spearman_rank_corr(preds, y_val)
        elif selection_mode == "loocv":
            m = len(train_observations)
            oof_preds = np.zeros((m,), dtype=np.float64)
            oof_y = np.zeros((m,), dtype=np.float64)
            x_all, y_all, _, _ = _build_design_and_target(bank, train_observations, r)
            for i in range(m):
                sub_obs = [train_observations[j] for j in range(m) if j != i]
                sub_fit = fit_group_kappas(
                    bank,
                    sub_obs,
                    rho=r,
                    default_unobserved_kappa=default_unobserved_kappa,
                    ridge=ridge,
                )
                k_sub = np.array([sub_fit.kappa[g] for g in VALID_GROUPS], dtype=np.float64)
                oof_preds[i] = float(x_all[i] @ k_sub)
                oof_y[i] = float(y_all[i])
            diff = oof_preds - oof_y
            val_mse = float(np.mean(diff * diff))
            val_sp = spearman_rank_corr(oof_preds, oof_y)
        else:
            val_mse = full_fit.mse
            val_sp = full_fit.spearman
        scores.append(
            RhoCandidateScore(
                rho=float(r),
                mse=val_mse,
                spearman=val_sp,
                kappa=full_fit.kappa,
            )
        )

    if criterion == "mse":
        winner = min(scores, key=lambda s: (s.mse, -s.spearman, s.rho))
    elif criterion == "spearman":
        winner = min(scores, key=lambda s: (-s.spearman, s.mse, s.rho))
    else:
        max_sp = max(s.spearman for s in scores)
        tol = float(spearman_tie_tol)
        near_top = [s for s in scores if s.spearman >= max_sp - tol]
        winner = min(near_top, key=lambda s: (s.mse, -s.spearman, s.rho))

    return RhoSelectionResult(
        rho=winner.rho,
        kappa=winner.kappa,
        fisher_available=fisher_avail,
        selection_mode=selection_mode,
        criterion=criterion,
        scores=tuple(scores),
    )


def analytical_default_kappas(bank: CurveBank) -> dict[str, float]:
    """Analytical fallback returning uniform weight `1.0` for groups present in `bank`."""
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    present = {s.group for s in bank.sites}
    return {g: (1.0 if g in present else 0.0) for g in VALID_GROUPS}


def build_synthetic_probe_dataset(
    bank: CurveBank,
    *,
    true_kappa: Mapping[str, float],
    true_rho: float = 0.5,
    n_train: int = 24,
    n_heldout: int = 12,
    noise_std: float = 0.0,
    seed: int = 0,
) -> tuple[tuple[ProbeObservation, ...], tuple[ProbeObservation, ...]]:
    """Construct deterministic synthetic KL swap observations for CPU calibration unit tests."""
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    _req(_is_int(n_train) and n_train >= 1, "n_train must be >= 1")
    _req(_is_int(n_heldout) and n_heldout >= 0, "n_heldout must be >= 0")
    _req(_is_finite_num(noise_std) and float(noise_std) >= 0.0, "noise_std must be >= 0")
    weights, _, _ = compute_site_weights(bank.sites, true_rho)
    rng = np.random.default_rng(int(seed))

    # Baseline = highest-fidelity (minimum distortion) option on every site.
    base_opts: dict[str, str] = {}
    swappable: list[tuple[str, str, float, str]] = []
    for s in bank.sites:
        best = min(s.options, key=lambda o: (o.distortion, o.disk_bytes, o.option_id))
        base_opts[s.site_id] = best.option_id
        for o in s.options:
            if o.option_id != best.option_id and o.distortion > best.distortion:
                swappable.append(
                    (s.site_id, o.option_id, float(o.distortion - best.distortion), s.group)
                )
    _req(
        bool(swappable), "CurveBank has no swappable sites with strictly positive distortion delta"
    )

    def _make_obs(tag: str, count: int) -> tuple[ProbeObservation, ...]:
        out: list[ProbeObservation] = []
        # First include single-site swaps covering every swappable group, then random multi-site swaps.
        by_group: dict[str, list[tuple[str, str, float, str]]] = {}
        for item in swappable:
            by_group.setdefault(item[3], []).append(item)
        idx = 0
        for g in VALID_GROUPS:
            if g in by_group and idx < count:
                sid, oid, dd, grp = by_group[g][0]
                kl = float(true_kappa.get(grp, 0.0)) * weights[sid] * dd
                if float(noise_std) > 0.0:
                    kl = max(0.0, kl + float(rng.normal(0.0, float(noise_std))))
                out.append(
                    ProbeObservation(
                        probe_id=f"{tag}_{idx:03d}_{sid}_{oid}",
                        measured_kl=kl,
                        site_deltas={sid: dd},
                    )
                )
                idx += 1
        while idx < count:
            n_pick = int(rng.integers(1, min(4, len(bank.sites)) + 1))
            chosen_sites: dict[str, float] = {}
            kl_sum = 0.0
            perm = rng.permutation(len(swappable))
            for pi in perm:
                sid, _oid, dd, grp = swappable[int(pi)]
                if sid in chosen_sites:
                    continue
                chosen_sites[sid] = dd
                kl_sum += float(true_kappa.get(grp, 0.0)) * weights[sid] * dd
                if len(chosen_sites) >= n_pick:
                    break
            if float(noise_std) > 0.0:
                kl_sum = max(0.0, kl_sum + float(rng.normal(0.0, float(noise_std))))
            out.append(
                ProbeObservation(
                    probe_id=f"{tag}_{idx:03d}",
                    measured_kl=kl_sum,
                    site_deltas=chosen_sites,
                )
            )
            idx += 1
        return tuple(out)

    return _make_obs("train", int(n_train)), _make_obs("heldout", int(n_heldout))
