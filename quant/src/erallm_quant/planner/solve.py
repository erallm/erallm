"""Public joint-allocation solver (`plan`, `BudgetSpec`, `AllocationPlan`, `BudgetInfeasibleError`)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from erallm_quant.config.guards import _is_finite_num, _is_int, _req

from ._bb import _bounded_branch_and_bound, _solve_dual_and_repair
from ._dp import (
    _Candidate,
    _eval_choices,
    _exact_certified,
    _ExactBound,
    _floor_fraction_to_float,
    _is_feasible,
    _safe_float_from_fraction,
    _SiteProblem,
    _solve_1d_dp,
    _to_exact_bound,
)
from ._primal import _greedy_repair, _polish_feasible
from .bank import CurveBank, pareto_prune_options
from .sites import VALID_GROUPS, SiteOption, compute_site_weights_exact

DEFAULT_CELL_BYTES = 1_048_576  # 1 MiB
_GIB = float(1024**3)


def _format_fraction_sci(val: Fraction) -> str:
    """Format an exact `Fraction` as a finite JSON-safe scientific string."""
    with localcontext() as ctx:
        ctx.prec = 24
        ctx.Emin = -999_999
        ctx.Emax = 999_999
        dec = Decimal(val.numerator) / Decimal(val.denominator)
        return f"{dec:.12e}"


def _json_safe_float(val: float, fallback_str: str | None = None) -> float | str:
    f = float(val)
    if math.isfinite(f):
        return f
    return fallback_str if fallback_str is not None else str(f)


class BudgetInfeasibleError(ValueError):
    """Raised fail-closed when no option assignment satisfies the requested `(B, A, R)` caps."""


class SearchBudgetExhaustedError(RuntimeError):
    """Raised when B&B exhausts its search cap before finding a feasible plan or proving infeasibility."""


@dataclass(frozen=True)
class BudgetSpec:
    """Resource budget caps for `plan()` (exact disk budget + optional resident and read caps)."""

    disk_budget_bytes: int
    resident_cap_bytes: int | None = None
    read_cap_bytes_per_tok: int | None = None

    def __post_init__(self) -> None:
        _req(
            _is_int(self.disk_budget_bytes) and self.disk_budget_bytes >= 0,
            f"disk_budget_bytes must be int >= 0, got {self.disk_budget_bytes!r}",
        )
        if self.resident_cap_bytes is not None:
            _req(
                _is_int(self.resident_cap_bytes) and self.resident_cap_bytes >= 0,
                f"resident_cap_bytes must be int >= 0 or None, got {self.resident_cap_bytes!r}",
            )
        if self.read_cap_bytes_per_tok is not None:
            _req(
                _is_int(self.read_cap_bytes_per_tok) and self.read_cap_bytes_per_tok >= 0,
                f"read_cap_bytes_per_tok must be int >= 0 or None, got {self.read_cap_bytes_per_tok!r}",
            )

    @classmethod
    def from_bpw(
        cls,
        total_params: int,
        target_bpw: float,
        *,
        resident_cap_gib: float | None = None,
        read_cap_gib: float | None = None,
    ) -> BudgetSpec:
        _req(_is_int(total_params) and total_params >= 1, "total_params must be >= 1")
        _req(
            _is_finite_num(target_bpw) and float(target_bpw) > 0.0,
            f"target_bpw must be positive finite, got {target_bpw!r}",
        )
        disk_b = math.floor(float(target_bpw) * float(total_params) / 8.0)
        res_b: int | None = None
        if resident_cap_gib is not None:
            _req(
                _is_finite_num(resident_cap_gib) and float(resident_cap_gib) > 0.0,
                f"resident_cap_gib must be positive finite, got {resident_cap_gib!r}",
            )
            res_b = math.floor(float(resident_cap_gib) * _GIB)
        read_b: int | None = None
        if read_cap_gib is not None:
            _req(
                _is_finite_num(read_cap_gib) and float(read_cap_gib) > 0.0,
                f"read_cap_gib must be positive finite, got {read_cap_gib!r}",
            )
            read_b = math.floor(float(read_cap_gib) * _GIB)
        return cls(
            disk_budget_bytes=disk_b,
            resident_cap_bytes=res_b,
            read_cap_bytes_per_tok=read_b,
        )

    def to_dict(self) -> dict[str, int | None]:
        return {
            "disk_budget_bytes": int(self.disk_budget_bytes),
            "resident_cap_bytes": (
                int(self.resident_cap_bytes) if self.resident_cap_bytes is not None else None
            ),
            "read_cap_bytes_per_tok": (
                int(self.read_cap_bytes_per_tok)
                if self.read_cap_bytes_per_tok is not None
                else None
            ),
        }


@dataclass(frozen=True)
class AllocationPlan:
    """Immutable joint-allocation plan emitted by `planner.solve.plan()`."""

    plan_sha256: str
    bank_sha256: str
    model_id: str
    architecture: str
    n_layers: int
    selected_options: Mapping[str, str]
    units_by_layer: tuple[int, ...] | None
    trunk_codecs: tuple[str, ...] | None
    aux_codecs: tuple[str, ...] | None
    lm_head_codec: str | None
    embed_codec: str | None
    embed_bits: int | None
    embed_group_size: int | None
    ple_bits: int | None
    disk_bytes: int
    resident_bytes: int
    read_bytes_per_tok: int
    effective_bpw: float
    objective: float
    kappa: Mapping[str, float]
    rho: float
    requested_rho: float
    fisher_available: bool
    rho_forced_zero: bool
    caps: Mapping[str, int | None]
    cell_bytes: int
    provenance: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_sha256": self.plan_sha256,
            "provenance_kind": "curve_bank",
            "provenance_sha256": self.bank_sha256,
            "bank_sha256": self.bank_sha256,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "n_layers": int(self.n_layers),
            "selected_options": {k: str(v) for k, v in sorted(self.selected_options.items())},
            "units_by_layer": (
                list(self.units_by_layer) if self.units_by_layer is not None else None
            ),
            "trunk_codecs": (list(self.trunk_codecs) if self.trunk_codecs is not None else None),
            "aux_codecs": (list(self.aux_codecs) if self.aux_codecs is not None else None),
            "lm_head_codec": self.lm_head_codec,
            "embed_codec": self.embed_codec,
            "embed_bits": (int(self.embed_bits) if self.embed_bits is not None else None),
            "embed_group_size": (
                int(self.embed_group_size) if self.embed_group_size is not None else None
            ),
            "ple_bits": (int(self.ple_bits) if self.ple_bits is not None else None),
            "disk_bytes": int(self.disk_bytes),
            "resident_bytes": int(self.resident_bytes),
            "read_bytes_per_tok": int(self.read_bytes_per_tok),
            "effective_bpw": float(self.effective_bpw),
            "objective": _json_safe_float(
                self.objective,
                str(self.provenance.get("objective_overflow_str"))
                if "objective_overflow_str" in self.provenance
                else None,
            ),
            "kappa": {g: float(self.kappa[g]) for g in VALID_GROUPS},
            "rho": float(self.rho),
            "requested_rho": float(self.requested_rho),
            "fisher_available": bool(self.fisher_available),
            "rho_forced_zero": bool(self.rho_forced_zero),
            "caps": dict(self.caps),
            "cell_bytes": int(self.cell_bytes),
            "provenance": dict(self.provenance),
        }

    def to_recipe_planner_section(self) -> dict[str, Any]:
        """Materialize the canonical `schema_version=3` recipe `planner` section dict."""
        return {
            "plan_sha256": self.plan_sha256,
            "provenance_kind": "curve_bank",
            "provenance_sha256": self.bank_sha256,
            "units_by_layer": (
                list(self.units_by_layer) if self.units_by_layer is not None else None
            ),
            "trunk_codecs": (list(self.trunk_codecs) if self.trunk_codecs is not None else None),
            "aux_codecs": (list(self.aux_codecs) if self.aux_codecs is not None else None),
            "lm_head_codec": self.lm_head_codec,
            "embed_codec": self.embed_codec,
            "embed_bits": (int(self.embed_bits) if self.embed_bits is not None else None),
            "embed_group_size": (
                int(self.embed_group_size) if self.embed_group_size is not None else None
            ),
            "ple_bits": (int(self.ple_bits) if self.ple_bits is not None else None),
            "kappa": {g: float(self.kappa[g]) for g in VALID_GROUPS},
            "rho": float(self.rho),
            "budget_caps": dict(self.caps),
        }

    def to_planner_config_dict(self) -> dict[str, Any]:
        """Alias for `to_recipe_planner_section()`."""
        return self.to_recipe_planner_section()

    def to_cli_json_dict(self) -> dict[str, Any]:
        """Emit exact `schema_version=3` `planner` section cleanly separated from plan diagnostics."""
        return {
            "planner": self.to_recipe_planner_section(),
            "metadata": {
                "model_id": self.model_id,
                "architecture": self.architecture,
                "n_layers": int(self.n_layers),
                "selected_options": {k: str(v) for k, v in sorted(self.selected_options.items())},
                "disk_bytes": int(self.disk_bytes),
                "resident_bytes": int(self.resident_bytes),
                "read_bytes_per_tok": int(self.read_bytes_per_tok),
                "effective_bpw": float(self.effective_bpw),
                "objective": _json_safe_float(
                    self.objective,
                    str(self.provenance.get("objective_overflow_str"))
                    if "objective_overflow_str" in self.provenance
                    else None,
                ),
                "requested_rho": float(self.requested_rho),
                "fisher_available": bool(self.fisher_available),
                "rho_forced_zero": bool(self.rho_forced_zero),
                "cell_bytes": int(self.cell_bytes),
                "provenance": dict(self.provenance),
            },
        }


def _extract_layered_vector(
    bank: CurveBank,
    selected: Mapping[str, SiteOption],
    kind: str,
    extractor: Any,
    field_name: str,
) -> tuple[Any, ...] | None:
    sites = bank.sites_by_kind(kind)
    if not sites:
        return None
    by_layer: dict[int, Any] = {}
    for s in sites:
        assert s.layer_idx is not None
        opt = selected[s.site_id]
        val = extractor(opt)
        if val is None:
            raise ValueError(
                f"site {s.site_id!r} selected option {opt.option_id!r} "
                f"is missing required {field_name!r} metadata"
            )
        by_layer[int(s.layer_idx)] = val
    expected_layers = set(range(bank.n_layers))
    if set(by_layer) != expected_layers:
        missing = sorted(expected_layers - set(by_layer))
        raise ValueError(
            f"partial {kind!r} coverage in CurveBank: missing layers {missing} "
            f"out of 0..{bank.n_layers - 1}"
        )
    return tuple(by_layer[l_idx] for l_idx in range(bank.n_layers))


def _compute_plan_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _normalize_kappa(bank: CurveBank, kappa: Mapping[str, float] | None) -> dict[str, float]:
    if kappa is None:
        return {g: 1.0 for g in VALID_GROUPS}
    _req(isinstance(kappa, Mapping), "kappa must be a mapping or None")
    unknown_g = sorted(set(kappa) - set(VALID_GROUPS))
    _req(not unknown_g, f"kappa has unknown group(s): {unknown_g}")
    present_groups = {s.group for s in bank.sites}
    out: dict[str, float] = {}
    for g in VALID_GROUPS:
        if g in kappa:
            val = kappa[g]
            _req(
                _is_finite_num(val) and float(val) >= 0.0,
                f"kappa[{g!r}] must be finite >= 0, got {val!r}",
            )
            out[g] = float(val)
        else:
            _req(
                g not in present_groups,
                f"kappa missing weight for group {g!r} present in CurveBank",
            )
            out[g] = 0.0
    return out


def plan(
    bank: CurveBank,
    budget: BudgetSpec,
    *,
    kappa: Mapping[str, float] | None = None,
    rho: float = 0.0,
    cell_bytes: int = DEFAULT_CELL_BYTES,
    max_bb_dp_calls: int | None = None,
) -> AllocationPlan:
    """Solve unified joint allocation across all sites in `bank` under `budget` `(B, A, R)` caps."""
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    _req(isinstance(budget, BudgetSpec), "budget must be a BudgetSpec")
    _req(
        _is_int(cell_bytes) and cell_bytes >= 1, f"cell_bytes must be int >= 1, got {cell_bytes!r}"
    )
    _req(_is_finite_num(rho) and float(rho) >= 0.0, f"rho must be finite >= 0.0, got {rho!r}")
    if max_bb_dp_calls is not None:
        _req(
            _is_int(max_bb_dp_calls) and max_bb_dp_calls >= 1,
            f"max_bb_dp_calls must be int >= 1 or None, got {max_bb_dp_calls!r}",
        )

    kappa_norm = _normalize_kappa(bank, kappa)
    req_rho = float(rho)
    site_weights, fisher_avail, rho_forced_zero, weight_rel_err = compute_site_weights_exact(
        bank.sites, req_rho
    )
    eff_rho = 0.0 if (rho_forced_zero or req_rho == 0.0) else req_rho

    b_avail = int(budget.disk_budget_bytes) - int(bank.fixed_disk_bytes)
    a_avail = (
        int(budget.resident_cap_bytes) - int(bank.fixed_resident_bytes)
        if budget.resident_cap_bytes is not None
        else None
    )
    r_avail = (
        int(budget.read_cap_bytes_per_tok) - int(bank.fixed_read_bytes_per_tok)
        if budget.read_cap_bytes_per_tok is not None
        else None
    )
    if b_avail < 0:
        raise BudgetInfeasibleError(
            f"disk_budget_bytes={budget.disk_budget_bytes} < fixed_disk_bytes={bank.fixed_disk_bytes}"
        )
    if a_avail is not None and a_avail < 0:
        raise BudgetInfeasibleError(
            f"resident_cap_bytes={budget.resident_cap_bytes} < fixed_resident_bytes={bank.fixed_resident_bytes}"
        )
    if r_avail is not None and r_avail < 0:
        raise BudgetInfeasibleError(
            f"read_cap_bytes_per_tok={budget.read_cap_bytes_per_tok} < fixed_read_bytes_per_tok={bank.fixed_read_bytes_per_tok}"
        )

    pruned_by_site: list[tuple[SiteOption, ...]] = [
        pareto_prune_options(
            s.options,
            include_resident=(a_avail is not None),
            include_read=(r_avail is not None),
        )
        for s in bank.sites
    ]
    # Exact iterative feasibility pre-pruning before min-objective shifting: an option exceeding
    # cap minus minimum footprint of all other sites can never belong to any feasible assignment.
    while True:
        min_b_each = [min(o.disk_bytes for o in opts) for opts in pruned_by_site]
        min_b_tot = sum(min_b_each)
        if min_b_tot > b_avail:
            raise BudgetInfeasibleError(
                f"disk budget infeasible: minimum disk bytes {bank.fixed_disk_bytes + min_b_tot} "
                f"> disk_budget_bytes={budget.disk_budget_bytes}"
            )
        min_a_each = (
            [min(o.resident_bytes for o in opts) for opts in pruned_by_site]
            if a_avail is not None
            else None
        )
        min_a_tot = sum(min_a_each) if min_a_each is not None else 0
        if a_avail is not None and min_a_tot > a_avail:
            raise BudgetInfeasibleError(
                f"resident cap infeasible: minimum resident bytes {bank.fixed_resident_bytes + min_a_tot} "
                f"> resident_cap_bytes={budget.resident_cap_bytes}"
            )
        min_r_each = (
            [min(o.read_bytes_per_tok for o in opts) for opts in pruned_by_site]
            if r_avail is not None
            else None
        )
        min_r_tot = sum(min_r_each) if min_r_each is not None else 0
        if r_avail is not None and min_r_tot > r_avail:
            raise BudgetInfeasibleError(
                f"read cap infeasible: minimum read bytes/tok {bank.fixed_read_bytes_per_tok + min_r_tot} "
                f"> read_cap_bytes_per_tok={budget.read_cap_bytes_per_tok}"
            )
        changed = False
        for i, opts in enumerate(pruned_by_site):
            b_lim = b_avail - (min_b_tot - min_b_each[i])
            a_lim = (
                (a_avail - (min_a_tot - min_a_each[i]))
                if (a_avail is not None and min_a_each is not None)
                else None
            )
            r_lim = (
                (r_avail - (min_r_tot - min_r_each[i]))
                if (r_avail is not None and min_r_each is not None)
                else None
            )
            kept = tuple(
                o
                for o in opts
                if o.disk_bytes <= b_lim
                and (a_lim is None or o.resident_bytes <= a_lim)
                and (r_lim is None or o.read_bytes_per_tok <= r_lim)
            )
            if not kept:
                raise BudgetInfeasibleError(
                    f"site {bank.sites[i].site_id!r} has no feasible option under caps {budget.to_dict()}"
                )
            if len(kept) < len(opts):
                pruned_by_site[i] = kept
                changed = True
        if not changed:
            break

    probs: list[_SiteProblem] = []
    site_shifts: list[Fraction] = []
    max_raw_tot = Fraction(0)
    for s, pruned in zip(bank.sites, pruned_by_site, strict=True):
        k_frac = Fraction(kappa_norm[s.group])
        w_frac = site_weights[s.site_id]
        raw_exact = tuple(k_frac * w_frac * Fraction(o.distortion) for o in pruned)
        max_raw_tot += max(raw_exact)
        site_min_exact = min(raw_exact)
        shifted_exact = tuple(v - site_min_exact for v in raw_exact)
        shifted_f64 = tuple(_safe_float_from_fraction(v) for v in shifted_exact)
        site_shifts.append(site_min_exact)
        probs.append(
            _SiteProblem(
                site=s,
                options=pruned,
                b=tuple(o.disk_bytes for o in pruned),
                a=tuple(o.resident_bytes for o in pruned),
                r=tuple(o.read_bytes_per_tok for o in pruned),
                obj=shifted_f64,
                exact_obj=shifted_exact,
            )
        )
    const_shift_frac = sum(site_shifts, Fraction(0))
    min_b = sum(min(p.b) for p in probs)

    exact_cells = (b_avail - min_b) % cell_bytes == 0 and all(
        (bv - min(p.b)) % cell_bytes == 0 for p in probs for bv in p.b
    )

    solver_mode = "exact_dp"
    lam_a_out = 0.0
    lam_r_out = 0.0
    bb_nodes = 0
    bb_open_nodes = 0
    bb_exhausted = False

    dual_lb: _ExactBound
    exact_obj_rows = [p.exact_obj for p in probs]
    if a_avail is None and r_avail is None:
        if exact_cells:
            res_dp = _solve_1d_dp(
                probs,
                [p.obj for p in probs],
                b_avail,
                cell_bytes,
                rounding="ceil",
                exact_int_cell_limit=60_000,
                exact_costs=exact_obj_rows,
            )
            if res_dp is None:
                raise BudgetInfeasibleError("disk DP found no feasible assignment")
            best_cand = _eval_choices(probs, res_dp[0])
            dual_lb = min(best_cand.exact_obj, res_dp[1])
            opt_cert = _exact_certified(best_cand.exact_obj, dual_lb)
        else:
            res_lb = _solve_1d_dp(
                probs,
                [p.obj for p in probs],
                b_avail,
                cell_bytes,
                rounding="floor",
                exact_int_cell_limit=60_000,
                exact_costs=exact_obj_rows,
            )
            if res_lb is None:
                raise BudgetInfeasibleError("disk DP found no feasible assignment")
            lb_cand = _eval_choices(probs, res_lb[0])
            dual_lb = res_lb[1]
            if _is_feasible(lb_cand, b_avail, None, None):
                best_cand = lb_cand
                dual_lb = min(best_cand.exact_obj, res_lb[1])
                opt_cert = _exact_certified(best_cand.exact_obj, dual_lb)
            else:
                primal_cands: list[_Candidate] = []
                res_primal = _solve_1d_dp(
                    probs,
                    [p.obj for p in probs],
                    b_avail,
                    cell_bytes,
                    rounding="ceil",
                    exact_costs=exact_obj_rows,
                )
                if res_primal is not None:
                    primal_cands.append(_eval_choices(probs, res_primal[0]))
                rep = _greedy_repair(probs, lb_cand, b_avail, None, None)
                if rep is not None:
                    primal_cands.append(rep)
                if not primal_cands:
                    min_ch = [
                        min(range(len(p.options)), key=lambda k: (p.b[k], p.obj[k])) for p in probs
                    ]
                    primal_cands.append(_eval_choices(probs, min_ch))
                best_cand = min(primal_cands, key=lambda c: (c.exact_obj, c.b, c.choices))
                best_cand = _polish_feasible(
                    probs, best_cand, b_avail, None, None, allow_pairwise=True
                )
                dual_lb = min(best_cand.exact_obj, dual_lb)
                if _exact_certified(best_cand.exact_obj, dual_lb):
                    opt_cert = True
                elif (max_bb_dp_calls is not None and max_bb_dp_calls <= 0) or (
                    max_bb_dp_calls is None and len(probs) > 24
                ):
                    opt_cert = False
                else:
                    solver_mode = "disk_bb"
                    bb_cap = 256 if max_bb_dp_calls is None else max_bb_dp_calls
                    bb_res = _bounded_branch_and_bound(
                        probs,
                        b_avail,
                        None,
                        None,
                        cell_bytes,
                        incumbent=best_cand,
                        root_lb_cand=lb_cand,
                        root_lb=dual_lb,
                        root_lam_a=0.0,
                        root_lam_r=0.0,
                        exact_cells=False,
                        max_dp_calls=bb_cap,
                    )
                    bb_nodes = bb_res.nodes
                    bb_open_nodes = bb_res.open_nodes
                    bb_exhausted = bb_res.exhausted
                    if bb_res.best is not None:
                        best_cand = _polish_feasible(
                            probs, bb_res.best, b_avail, None, None, allow_pairwise=True
                        )
                    dual_lb = min(best_cand.exact_obj, bb_res.lower_bound)
                    opt_cert = bool(bb_res.proven_optimal and bb_res.open_nodes == 0)
    else:
        dual_res = _solve_dual_and_repair(
            probs, b_avail, a_avail, r_avail, cell_bytes, exact_cells=exact_cells
        )
        if dual_res.proven_infeasible:
            raise BudgetInfeasibleError(f"no feasible assignment under caps {budget.to_dict()}")
        feas = dual_res.best_feas
        lb_cand = dual_res.lb_cand
        dual_lb = dual_res.lower_bound
        lam_a_out = dual_res.lam_a
        lam_r_out = dual_res.lam_r
        if feas is not None:
            feas = _polish_feasible(probs, feas, b_avail, a_avail, r_avail, allow_pairwise=True)
        if feas is not None and _exact_certified(feas.exact_obj, dual_lb):
            best_cand = feas
            dual_lb = min(best_cand.exact_obj, dual_lb)
            solver_mode = "exact_dp" if (lam_a_out == 0.0 and lam_r_out == 0.0) else "lagrangian_dp"
            opt_cert = True
        else:
            solver_mode = "lagrangian_bb"
            bb_res = _bounded_branch_and_bound(
                probs,
                b_avail,
                a_avail,
                r_avail,
                cell_bytes,
                incumbent=feas,
                root_lb_cand=lb_cand,
                root_lb=dual_lb,
                root_lam_a=lam_a_out,
                root_lam_r=lam_r_out,
                exact_cells=exact_cells,
                max_dp_calls=max_bb_dp_calls,
            )
            bb_nodes = bb_res.nodes
            bb_open_nodes = bb_res.open_nodes
            bb_exhausted = bb_res.exhausted
            if bb_res.best is None:
                if bb_res.proven_infeasible:
                    raise BudgetInfeasibleError(
                        f"no feasible assignment under caps {budget.to_dict()}"
                    )
                raise SearchBudgetExhaustedError(
                    f"branch-and-bound search exhausted with {bb_res.open_nodes} open node(s) "
                    f"remaining and no feasible assignment found under caps {budget.to_dict()}"
                )
            best_cand = _polish_feasible(
                probs, bb_res.best, b_avail, a_avail, r_avail, allow_pairwise=True
            )
            dual_lb = min(best_cand.exact_obj, bb_res.lower_bound)
            opt_cert = bool(bb_res.proven_optimal and bb_res.open_nodes == 0)

    if not _is_feasible(best_cand, b_avail, a_avail, r_avail):
        raise BudgetInfeasibleError(
            f"internal feasibility invariant violated under {budget.to_dict()}"
        )

    selected_opts: dict[str, SiteOption] = {}
    selected_ids: dict[str, str] = {}
    for p, idx in zip(probs, best_cand.choices, strict=True):
        opt = p.options[idx]
        selected_opts[p.site.site_id] = opt
        selected_ids[p.site.site_id] = opt.option_id

    units_vec = _extract_layered_vector(
        bank, selected_opts, "experts_l", lambda o: o.units, "units"
    )
    trunk_vec = _extract_layered_vector(bank, selected_opts, "trunk_l", lambda o: o.codec, "codec")
    aux_vec = _extract_layered_vector(bank, selected_opts, "aux_l", lambda o: o.codec, "codec")

    emb_sites = bank.sites_by_kind("embed")
    embed_codec: str | None = None
    embed_bits: int | None = None
    embed_group_size: int | None = None
    if emb_sites:
        emb_opt = selected_opts[emb_sites[0].site_id]
        if emb_opt.codec is None:
            raise ValueError(
                f"site {emb_sites[0].site_id!r} selected option {emb_opt.option_id!r} "
                "is missing required 'codec' metadata"
            )
        embed_codec = emb_opt.codec
        if embed_codec == "affine":
            embed_bits = emb_opt.bits if emb_opt.bits is not None else 8
            embed_group_size = emb_opt.group_size if emb_opt.group_size is not None else 64
            _req(
                _is_int(embed_group_size) and embed_group_size > 0,
                f"site {emb_sites[0].site_id!r} selected option {emb_opt.option_id!r} "
                f"has invalid group_size={embed_group_size!r}",
            )

    lm_sites = bank.sites_by_kind("lm_head")
    if lm_sites:
        lm_opt = selected_opts[lm_sites[0].site_id]
        if lm_opt.codec is None:
            raise ValueError(
                f"site {lm_sites[0].site_id!r} selected option {lm_opt.option_id!r} "
                "is missing required 'codec' metadata"
            )
        lm_head_codec: str | None = lm_opt.codec
    elif bank.tied_embeddings:
        lm_head_codec = embed_codec
    else:
        lm_head_codec = None

    ple_sites = bank.sites_by_kind("ple")
    if ple_sites:
        ple_opt = selected_opts[ple_sites[0].site_id]
        if ple_opt.ple_bits is None:
            raise ValueError(
                f"site {ple_sites[0].site_id!r} selected option {ple_opt.option_id!r} "
                "is missing required 'ple_bits' metadata"
            )
        ple_bits: int | None = ple_opt.ple_bits
    else:
        ple_bits = None

    tot_disk = int(bank.fixed_disk_bytes + best_cand.b)
    tot_res = int(bank.fixed_resident_bytes + best_cand.a)
    tot_read = int(bank.fixed_read_bytes_per_tok + best_cand.r)
    tot_obj_frac = const_shift_frac + best_cand.exact_obj
    tot_obj = _safe_float_from_fraction(tot_obj_frac)
    obj_overflow_str = None if math.isfinite(tot_obj) else _format_fraction_sci(tot_obj_frac)
    dual_lb_ex = _to_exact_bound(dual_lb)
    if isinstance(dual_lb_ex, Fraction):
        reported_lb_frac = min(tot_obj_frac, const_shift_frac + dual_lb_ex)
    else:
        reported_lb_frac = const_shift_frac
    if weight_rel_err > 0:
        reported_lb_frac = max(Fraction(0), reported_lb_frac - weight_rel_err * max_raw_tot)
        if tot_obj_frac > 0:
            opt_cert = False
    reported_dual_lb = min(tot_obj, _floor_fraction_to_float(reported_lb_frac))
    eff_bpw = 8.0 * float(tot_disk) / float(bank.total_params)
    caps_dict = budget.to_dict()

    canon_for_hash: dict[str, Any] = {
        "bank_sha256": bank.bank_sha256,
        "model_id": bank.model_id,
        "architecture": bank.architecture,
        "n_layers": int(bank.n_layers),
        "selected_options": {k: selected_ids[k] for k in sorted(selected_ids)},
        "units_by_layer": (list(units_vec) if units_vec is not None else None),
        "trunk_codecs": (list(trunk_vec) if trunk_vec is not None else None),
        "aux_codecs": (list(aux_vec) if aux_vec is not None else None),
        "lm_head_codec": lm_head_codec,
        "embed_codec": embed_codec,
        "embed_bits": (int(embed_bits) if embed_bits is not None else None),
        "embed_group_size": (int(embed_group_size) if embed_group_size is not None else None),
        "ple_bits": (int(ple_bits) if ple_bits is not None else None),
        "disk_bytes": tot_disk,
        "resident_bytes": tot_res,
        "read_bytes_per_tok": tot_read,
        "objective": (round(tot_obj, 12) if obj_overflow_str is None else obj_overflow_str),
        "kappa": {g: float(kappa_norm[g]) for g in VALID_GROUPS},
        "rho": float(eff_rho),
        "requested_rho": float(req_rho),
        "fisher_available": bool(fisher_avail),
        "rho_forced_zero": bool(rho_forced_zero),
        "caps": caps_dict,
        "cell_bytes": int(cell_bytes),
    }
    plan_sha = _compute_plan_sha256(canon_for_hash)

    prov_dict: dict[str, Any] = {
        "solver_mode": solver_mode,
        "exact_cells": bool(exact_cells),
        "optimality_certified": bool(opt_cert),
        "dual_lower_bound": reported_dual_lb,
        "lambda_resident": float(lam_a_out),
        "lambda_read": float(lam_r_out),
        "bb_nodes": int(bb_nodes),
        "open_bb_nodes": int(bb_open_nodes),
        "search_exhausted": bool(bb_exhausted),
        "bank_pruned_options": int(bank.pruned_option_count),
    }
    if obj_overflow_str is not None:
        prov_dict["objective_overflow_str"] = obj_overflow_str
    provenance = MappingProxyType(prov_dict)

    return AllocationPlan(
        plan_sha256=plan_sha,
        bank_sha256=bank.bank_sha256,
        model_id=bank.model_id,
        architecture=bank.architecture,
        n_layers=bank.n_layers,
        selected_options=MappingProxyType(dict(sorted(selected_ids.items()))),
        units_by_layer=(tuple(int(u) for u in units_vec) if units_vec is not None else None),
        trunk_codecs=(tuple(str(c) for c in trunk_vec) if trunk_vec is not None else None),
        aux_codecs=(tuple(str(c) for c in aux_vec) if aux_vec is not None else None),
        lm_head_codec=lm_head_codec,
        embed_codec=embed_codec,
        embed_bits=(int(embed_bits) if embed_bits is not None else None),
        embed_group_size=(int(embed_group_size) if embed_group_size is not None else None),
        ple_bits=(int(ple_bits) if ple_bits is not None else None),
        disk_bytes=tot_disk,
        resident_bytes=tot_res,
        read_bytes_per_tok=tot_read,
        effective_bpw=eff_bpw,
        objective=tot_obj,
        kappa=MappingProxyType(dict(kappa_norm)),
        rho=eff_rho,
        requested_rho=req_rho,
        fisher_available=fisher_avail,
        rho_forced_zero=rho_forced_zero,
        caps=MappingProxyType(caps_dict),
        cell_bytes=int(cell_bytes),
        provenance=provenance,
    )
