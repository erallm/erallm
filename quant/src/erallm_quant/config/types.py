"""Sub-section frozen dataclasses for `erallm_quant.config` (`RuntimeConfig`, `BudgetConfig`, etc.)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .guards import (
    _DENSE_POLICY_FIELDS,
    _LEGACY_DENSE,
    ALLOWED_LAUNCH_ENV_KEYS,
    DEFAULT_REPACK_N_FLOOR,
    PATH_ENV_KEYS,
    PROD_MAX_GROUPS,
    PROD_WINDOW_LEN,
    REQUIRED_FAST_ENV_KEYS,
    REQUIRED_LAUNCH_ENV_KEYS,
    VALID_ALLOCATION_MODES,
    VALID_AUX_CODECS,
    VALID_COST_MODES,
    VALID_CROSS_LAYER_KINDS,
    VALID_CS_MODES,
    VALID_CURV_TRANSFORMS,
    VALID_H_IN_MODES,
    VALID_LM_HEAD_CODECS,
    VALID_PAIR_GRIDS,
    VALID_PLE_BITS,
    VALID_TRUNK_CODECS,
    _check_bools,
    _check_nonneg,
    _check_strs,
    _default_forbidden_roots,
    _is_finite_num,
    _is_int,
    _is_legacy_dense_policy,
    _req,
    _resolve,
    _validate_dense_policy_fields,
    check_not_tmp,
    paths_overlap,
    validate_candidate_root,
    validate_safe_component,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PLANNER_GROUPS: tuple[str, ...] = ("ple", "lm_head", "dense", "experts")
_PLANNER_CAP_KEYS: tuple[str, ...] = (
    "disk_budget_bytes",
    "resident_cap_bytes",
    "read_cap_bytes_per_tok",
)
_PLANNER_RHOS: tuple[float, ...] = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class RuntimeConfig:
    lock_path: str
    candidate_root: str
    env: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _check_strs(self, "launch", ("lock_path", "candidate_root"))
        for nm in ("lock_path", "candidate_root"):
            _req(Path(getattr(self, nm)).is_absolute(), f"launch.{nm} must be an absolute path")
        lock_res = check_not_tmp(self.lock_path)
        _req(lock_res != Path("/"), "launch.lock_path cannot be filesystem root '/'")
        for qdir in _default_forbidden_roots():
            _req(
                not paths_overlap(lock_res, qdir),
                f"launch.lock_path={str(lock_res)!r} overlaps code dir {str(_resolve(qdir))!r}",
            )
        validate_candidate_root(self.candidate_root)
        _req(isinstance(self.env, tuple), "launch.env must be a mapping of required env vars")
        env_map = dict(self.env)
        keys = set(env_map)
        missing = sorted(set(REQUIRED_LAUNCH_ENV_KEYS) - keys)
        extra = sorted(keys - set(ALLOWED_LAUNCH_ENV_KEYS))
        _req(not missing, f"launch.env missing required keys: {missing}")
        _req(not extra, f"launch.env has unknown keys: {extra}")
        for k, v in env_map.items():
            _req(isinstance(v, str) and bool(v), f"launch.env[{k!r}] must be a non-empty string")
        for k in PATH_ENV_KEYS:
            _req(
                Path(env_map[k]).is_absolute(),
                f"launch.env[{k!r}] must be an absolute path, got {env_map[k]!r}",
            )
            p = check_not_tmp(env_map[k])
            _req(p != Path("/"), f"launch.env[{k!r}] cannot be filesystem root '/'")
            for qdir in _default_forbidden_roots():
                _req(
                    not paths_overlap(p, qdir),
                    f"launch.env[{k!r}]={str(p)!r} overlaps code dir {str(_resolve(qdir))!r}",
                )
        for k in REQUIRED_FAST_ENV_KEYS:
            v = env_map[k]
            if k == "W3_FAST_POLISH_REFINE":
                _req(
                    v.isdigit(),
                    f"launch.env[{k!r}] must be a non-negative integer string, got {v!r}",
                )
            else:
                _req(v in ("0", "1"), f"launch.env[{k!r}] must be '0' or '1', got {v!r}")

    def env_dict(self) -> dict[str, str]:
        return dict(self.env)


LaunchConfig = RuntimeConfig


@dataclass(frozen=True)
class BudgetConfig:
    """Export footprint and group-count caps validated strictly by `RecipeConfig`."""

    max_total_gib: float
    max_active_non_ple_gib: float
    max_groups_per_layer: int = PROD_MAX_GROUPS
    min_calib_seqs: int = 168

    def __post_init__(self) -> None:
        _req(
            _is_finite_num(self.max_total_gib) and float(self.max_total_gib) > 0.0,
            f"budget.max_total_gib must be finite and > 0, got {self.max_total_gib!r}",
        )
        _req(
            _is_finite_num(self.max_active_non_ple_gib)
            and float(self.max_active_non_ple_gib) > 0.0,
            f"budget.max_active_non_ple_gib must be finite and > 0, got {self.max_active_non_ple_gib!r}",
        )
        _req(
            float(self.max_active_non_ple_gib) <= float(self.max_total_gib) + 1e-9,
            "budget.max_active_non_ple_gib cannot exceed budget.max_total_gib",
        )
        _req(
            _is_int(self.max_groups_per_layer)
            and 1 <= self.max_groups_per_layer <= PROD_MAX_GROUPS,
            f"budget.max_groups_per_layer must be an integer in [1, {PROD_MAX_GROUPS}], "
            f"got {self.max_groups_per_layer!r}",
        )
        _req(
            _is_int(self.min_calib_seqs) and self.min_calib_seqs >= 0,
            f"budget.min_calib_seqs must be an integer >= 0, got {self.min_calib_seqs!r}",
        )


@dataclass(frozen=True)
class CalibConfig:
    public_kld_npz: str | None = None
    expert_calib_seqs: int = -1
    dense_calib_seqs: int = 588
    window_len: int = PROD_WINDOW_LEN
    expert_calib_bundle: str | None = None
    dense_calib_bundle: str | None = None

    def __post_init__(self) -> None:
        _req(
            self.public_kld_npz is None
            or (isinstance(self.public_kld_npz, str) and bool(self.public_kld_npz)),
            "calib.public_kld_npz must be a non-empty string or null",
        )
        for nm in ("expert_calib_bundle", "dense_calib_bundle"):
            val = getattr(self, nm)
            if val is not None:
                _req(
                    isinstance(val, str) and bool(val) and Path(val).is_absolute(),
                    f"calib.{nm} must be a non-empty absolute path or null, got {val!r}",
                )
                res = check_not_tmp(val)
                _req(res != Path("/"), f"calib.{nm} cannot be filesystem root '/'")
        _req(
            _is_int(self.expert_calib_seqs)
            and (self.expert_calib_seqs == -1 or self.expert_calib_seqs >= 1),
            f"calib.expert_calib_seqs must be -1 or >= 1, got {self.expert_calib_seqs!r}",
        )
        _req(
            _is_int(self.dense_calib_seqs) and self.dense_calib_seqs >= 0,
            f"calib.dense_calib_seqs must be >= 0, got {self.dense_calib_seqs!r}",
        )
        _req(
            _is_int(self.window_len) and self.window_len == PROD_WINDOW_LEN,
            f"calib.window_len must be {PROD_WINDOW_LEN}, got {self.window_len!r}",
        )


@dataclass(frozen=True)
class ExpertsConfig:
    pair_grid: str
    units_per_layer: int | None = None
    units_by_layer: tuple[int, ...] | None = None
    units_by_layer_json: str | None = None
    max_groups: int = PROD_MAX_GROUPS
    lam_ood: float = 0.25
    h_in_mode: str = "w64_pbunion_cold"
    loost_cold_thresh: int = 8192
    fisher_dir: str | None = None
    yaqa_fisher: bool = True
    safe_yaqa: bool = True
    cs_svh: bool = False
    cs_eps: float = 0.015
    cs_mode: str = "block128"
    cs_max_block_rms: float = 2.0
    polish_scales: bool = True
    polish_lam_u: float = 0.1
    polish_lam_v: float = 0.01
    chain_quant_gu: bool = True
    sequential_quant_path: bool = False
    base_ckpt: str | None = None
    override_stage_b_dir: str | None = None
    comp_alpha_max: float = 0.0

    def __post_init__(self) -> None:
        _req(
            self.pair_grid in VALID_PAIR_GRIDS,
            f"experts.pair_grid={self.pair_grid!r} not in {VALID_PAIR_GRIDS}",
        )
        _req(
            sum(
                x is not None
                for x in (self.units_per_layer, self.units_by_layer, self.units_by_layer_json)
            )
            == 1,
            "experts: set exactly one of units_per_layer, units_by_layer, units_by_layer_json",
        )
        if self.units_per_layer is not None:
            _req(
                _is_int(self.units_per_layer) and self.units_per_layer > 0,
                "experts.units_per_layer must be > 0",
            )
        if self.units_by_layer is not None:
            _req(
                isinstance(self.units_by_layer, tuple)
                and all(_is_int(u) and u > 0 for u in self.units_by_layer),
                "experts.units_by_layer must be positive ints",
            )
        if self.units_by_layer_json is not None:
            _req(
                isinstance(self.units_by_layer_json, str) and bool(self.units_by_layer_json),
                "experts.units_by_layer_json must be a non-empty string",
            )
        _req(
            _is_int(self.max_groups) and self.max_groups == PROD_MAX_GROUPS,
            f"experts.max_groups must be {PROD_MAX_GROUPS}, got {self.max_groups!r}",
        )
        _req(
            self.h_in_mode in VALID_H_IN_MODES,
            f"experts.h_in_mode={self.h_in_mode!r} not in {VALID_H_IN_MODES}",
        )
        _req(
            _is_int(self.loost_cold_thresh) and self.loost_cold_thresh >= 0,
            "experts.loost_cold_thresh must be >= 0",
        )
        _req(
            self.cs_mode in VALID_CS_MODES,
            f"experts.cs_mode={self.cs_mode!r} not in {VALID_CS_MODES}",
        )
        _check_nonneg(
            self,
            "experts",
            (
                "lam_ood",
                "cs_eps",
                "cs_max_block_rms",
                "polish_lam_u",
                "polish_lam_v",
                "comp_alpha_max",
            ),
        )
        _check_bools(
            self,
            "experts",
            (
                "yaqa_fisher",
                "safe_yaqa",
                "cs_svh",
                "polish_scales",
                "chain_quant_gu",
                "sequential_quant_path",
            ),
        )
        _req(
            not (self.yaqa_fisher or self.cs_svh) or bool(self.fisher_dir),
            "experts.fisher_dir required for yaqa/cs_svh",
        )
        _req(
            not (self.sequential_quant_path or float(self.comp_alpha_max) > 0.0)
            or bool(self.base_ckpt),
            "experts.base_ckpt required when sequential_quant_path or comp_alpha_max > 0",
        )


@dataclass(frozen=True)
class DenseConfig:
    stage_a_dir: str
    expert_arm: str
    ple_arm: str
    embed_bits: int = 8
    mtp_expert_bpw: float = 4.0
    expert_max_k: int = 6
    dense_fisher_npz: str | None = None
    cs_eps: float = 0.015
    cs_mode: str = "block128"
    cs_max_block_rms: float = 2.0
    sequential_quant_path: bool = True
    ple_bin_path: str | None = None
    affine_gptq: bool = True
    polish_scales: bool = True
    no_assemble: bool = True
    stage_c_before_stage_b: bool = False
    norm_convention: str = _LEGACY_DENSE.norm_convention
    trunk_codec: str = _LEGACY_DENSE.trunk_codec
    trunk_group_size: int = _LEGACY_DENSE.trunk_group_size
    lm_head_codec: str = _LEGACY_DENSE.lm_head_codec
    lm_head_group_size: int = _LEGACY_DENSE.lm_head_group_size
    bf16_prefix_layers: int = _LEGACY_DENSE.bf16_prefix_layers
    aux_codec: str = _LEGACY_DENSE.aux_codec
    aux_group_size: int = _LEGACY_DENSE.aux_group_size
    ple_bits: int | None = _LEGACY_DENSE.ple_bits
    trunk_codecs: tuple[str, ...] | None = None
    aux_codecs: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _check_strs(self, "dense", ("stage_a_dir", "expert_arm", "ple_arm"))
        validate_safe_component(self.expert_arm, "dense.expert_arm")
        validate_safe_component(self.ple_arm, "dense.ple_arm")
        _req(_is_int(self.embed_bits) and self.embed_bits == 8, "dense.embed_bits must be 8")
        _req(
            _is_finite_num(self.mtp_expert_bpw)
            and float(self.mtp_expert_bpw) > 0.0
            and round(float(self.mtp_expert_bpw)) in (2, 3, 4, 5, 6),
            f"dense.mtp_expert_bpw must round to a supported trellis rate k in [2, 6], got {self.mtp_expert_bpw!r}",
        )
        _req(
            _is_int(self.expert_max_k) and 2 <= self.expert_max_k <= 6,
            "dense.expert_max_k must be in [2, 6]",
        )
        _req(
            self.cs_mode in VALID_CS_MODES,
            f"dense.cs_mode={self.cs_mode!r} not in {VALID_CS_MODES}",
        )
        _check_nonneg(self, "dense", ("cs_eps", "cs_max_block_rms"))
        _check_bools(
            self,
            "dense",
            (
                "sequential_quant_path",
                "affine_gptq",
                "polish_scales",
                "no_assemble",
                "stage_c_before_stage_b",
            ),
        )
        _validate_dense_policy_fields(self, prefix="dense.", schema_messages=True)

    def has_unified_overrides(self) -> bool:
        """True if any schema_version=2 dense policy field differs from legacy schema_version=1 defaults."""
        return not _is_legacy_dense_policy(self)

    def to_dict(self, *, include_unified: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not self.stage_c_before_stage_b:
            d.pop("stage_c_before_stage_b", None)
        if self.trunk_codecs is None:
            d.pop("trunk_codecs", None)
        else:
            d["trunk_codecs"] = list(self.trunk_codecs)
        if self.aux_codecs is None:
            d.pop("aux_codecs", None)
        else:
            d["aux_codecs"] = list(self.aux_codecs)
        if not include_unified and not self.has_unified_overrides():
            for key in _DENSE_POLICY_FIELDS:
                d.pop(key, None)
        return d


@dataclass(frozen=True)
class PlannerConfig:
    """Typed `schema_version=3` joint-allocation planner section bound to a CurveBank plan."""

    plan_sha256: str
    bank_sha256: str
    units_by_layer: tuple[int, ...] | None = None
    trunk_codecs: tuple[str, ...] | None = None
    aux_codecs: tuple[str, ...] | None = None
    lm_head_codec: str | None = None
    ple_bits: int | None = None
    kappa: tuple[tuple[str, float], ...] = ()
    rho: float = 0.0
    budget_caps: tuple[tuple[str, int | None], ...] = ()

    def __post_init__(self) -> None:
        for nm in ("plan_sha256", "bank_sha256"):
            val = getattr(self, nm)
            _req(
                isinstance(val, str) and _SHA256_HEX_RE.match(val) is not None,
                f"planner.{nm} must be a 64-char lowercase hex SHA-256, got {val!r}",
            )
        if self.units_by_layer is not None:
            _req(
                isinstance(self.units_by_layer, tuple)
                and len(self.units_by_layer) >= 1
                and all(_is_int(u) and u > 0 for u in self.units_by_layer),
                "planner.units_by_layer must be a non-empty tuple of positive ints or null",
            )
        if self.trunk_codecs is not None:
            _req(
                isinstance(self.trunk_codecs, tuple)
                and len(self.trunk_codecs) >= 1
                and all(isinstance(c, str) and c in VALID_TRUNK_CODECS for c in self.trunk_codecs),
                f"planner.trunk_codecs entries must be in {VALID_TRUNK_CODECS}",
            )
        if self.aux_codecs is not None:
            _req(
                isinstance(self.aux_codecs, tuple)
                and len(self.aux_codecs) >= 1
                and all(isinstance(c, str) and c in VALID_AUX_CODECS for c in self.aux_codecs),
                f"planner.aux_codecs entries must be in {VALID_AUX_CODECS}",
            )
        if self.lm_head_codec is not None:
            _req(
                isinstance(self.lm_head_codec, str) and self.lm_head_codec in VALID_LM_HEAD_CODECS,
                f"planner.lm_head_codec={self.lm_head_codec!r} not in {VALID_LM_HEAD_CODECS}",
            )
        if self.ple_bits is not None:
            _req(
                _is_int(self.ple_bits) and self.ple_bits in VALID_PLE_BITS,
                f"planner.ple_bits must be in {VALID_PLE_BITS} or null, got {self.ple_bits!r}",
            )
        _req(isinstance(self.kappa, tuple), "planner.kappa must be a mapping of group weights")
        seen_k: set[str] = set()
        for item in self.kappa:
            _req(isinstance(item, tuple) and len(item) == 2, f"invalid planner.kappa item {item!r}")
            g, w = item
            _req(
                isinstance(g, str) and g in _PLANNER_GROUPS and g not in seen_k,
                f"planner.kappa invalid or duplicate group {g!r}",
            )
            _req(
                _is_finite_num(w) and float(w) >= 0.0,
                f"planner.kappa[{g!r}] must be finite >= 0, got {w!r}",
            )
            seen_k.add(g)
        _req(
            _is_finite_num(self.rho) and float(self.rho) in _PLANNER_RHOS,
            f"planner.rho must be in {_PLANNER_RHOS}, got {self.rho!r}",
        )
        _req(
            isinstance(self.budget_caps, tuple),
            "planner.budget_caps must be a mapping of byte caps",
        )
        seen_c: set[str] = set()
        for item in self.budget_caps:
            _req(
                isinstance(item, tuple) and len(item) == 2,
                f"invalid planner.budget_caps item {item!r}",
            )
            ck, cv = item
            _req(
                isinstance(ck, str) and ck in _PLANNER_CAP_KEYS and ck not in seen_c,
                f"planner.budget_caps invalid or duplicate key {ck!r}",
            )
            _req(
                cv is None or (_is_int(cv) and cv >= 0),
                f"planner.budget_caps[{ck!r}] must be int >= 0 or null, got {cv!r}",
            )
            seen_c.add(ck)

    def kappa_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.kappa}

    def budget_caps_dict(self) -> dict[str, int | None]:
        return {k: (int(v) if v is not None else None) for k, v in self.budget_caps}

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_sha256": self.plan_sha256,
            "bank_sha256": self.bank_sha256,
            "units_by_layer": (
                list(self.units_by_layer) if self.units_by_layer is not None else None
            ),
            "trunk_codecs": (list(self.trunk_codecs) if self.trunk_codecs is not None else None),
            "aux_codecs": (list(self.aux_codecs) if self.aux_codecs is not None else None),
            "lm_head_codec": self.lm_head_codec,
            "ple_bits": (int(self.ple_bits) if self.ple_bits is not None else None),
            "kappa": self.kappa_dict(),
            "rho": float(self.rho),
            "budget_caps": self.budget_caps_dict(),
        }


@dataclass(frozen=True)
class AllocationCostConfig:
    cost_mode: str = "orig"
    gamma: float = 0.0
    lam_rob: float = 1.0
    pen2: float = 1.0
    n_floor: float = DEFAULT_REPACK_N_FLOOR
    winsor_q: float | None = None

    def __post_init__(self) -> None:
        _req(
            self.cost_mode in VALID_COST_MODES,
            f"allocation.cost.cost_mode={self.cost_mode!r} not in {VALID_COST_MODES}",
        )
        _req(
            _is_finite_num(self.gamma) and float(self.gamma) >= 0.0,
            f"allocation.cost.gamma must be finite and >= 0, got {self.gamma!r}",
        )
        _req(
            _is_finite_num(self.lam_rob) and float(self.lam_rob) >= 0.0,
            f"allocation.cost.lam_rob must be finite and >= 0, got {self.lam_rob!r}",
        )
        _req(
            _is_finite_num(self.pen2) and float(self.pen2) > 0.0,
            f"allocation.cost.pen2 must be finite and > 0, got {self.pen2!r}",
        )
        _req(
            _is_finite_num(self.n_floor) and float(self.n_floor) > 0.0,
            f"allocation.cost.n_floor must be finite and > 0, got {self.n_floor!r}",
        )
        if self.winsor_q is not None:
            _req(
                _is_finite_num(self.winsor_q) and 0.5 < float(self.winsor_q) < 1.0,
                f"allocation.cost.winsor_q must be in (0.5, 1.0) or null, got {self.winsor_q!r}",
            )


@dataclass(frozen=True)
class AllocationEnvelopeConfig:
    pool_u_range: tuple[tuple[str, int, int, int], ...]
    units_run: int | tuple[int, ...] | None = None
    lam_ood: float = 0.25

    def __post_init__(self) -> None:
        _req(
            isinstance(self.pool_u_range, tuple) and len(self.pool_u_range) >= 1,
            "allocation.envelope.pool_u_range must be a non-empty list of [grid, u_lo, u_hi, step]",
        )
        for item in self.pool_u_range:
            _req(
                isinstance(item, tuple) and len(item) == 4,
                f"allocation.envelope.pool_u_range item must be [grid, u_lo, u_hi, step], got {item!r}",
            )
            grid, u_lo, u_hi, step = item
            _req(
                isinstance(grid, str) and grid in VALID_PAIR_GRIDS,
                f"allocation.envelope grid={grid!r} not in {VALID_PAIR_GRIDS}",
            )
            _req(
                _is_int(u_lo) and _is_int(u_hi) and _is_int(step),
                f"allocation.envelope bounds/step must be ints, got {item!r}",
            )
            _req(
                u_lo > 0 and u_hi >= u_lo and step > 0,
                f"allocation.envelope requires u_lo > 0, u_hi >= u_lo, step > 0, got {item!r}",
            )
        if self.units_run is not None:
            if isinstance(self.units_run, tuple):
                _req(
                    bool(self.units_run) and all(_is_int(u) and u > 0 for u in self.units_run),
                    "allocation.envelope.units_run list must contain positive ints",
                )
            else:
                _req(
                    _is_int(self.units_run) and self.units_run > 0,
                    f"allocation.envelope.units_run must be a positive int, list, or null, got {self.units_run!r}",
                )
        _req(
            _is_finite_num(self.lam_ood) and float(self.lam_ood) >= 0.0,
            f"allocation.envelope.lam_ood must be finite and >= 0, got {self.lam_ood!r}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_u_range": [list(x) for x in self.pool_u_range],
            "units_run": (
                list(self.units_run) if isinstance(self.units_run, tuple) else self.units_run
            ),
            "lam_ood": float(self.lam_ood),
        }


@dataclass(frozen=True)
class AllocationCrossLayerConfig:
    kind: str = "qe02b_fisher"
    fisher_summary_json: str = ""
    u_ref: int = 2384
    total_units: int | None = None
    u_step: int = 32
    headroom_frac: float = 0.5
    curv_transform: str = "linear"
    u_min: int | None = None
    u_max: int | None = None
    max_layer_2b_share: float | None = None

    def __post_init__(self) -> None:
        _req(
            self.kind in VALID_CROSS_LAYER_KINDS,
            f"allocation.cross_layer.kind={self.kind!r} not in {VALID_CROSS_LAYER_KINDS}",
        )
        _req(
            isinstance(self.fisher_summary_json, str)
            and bool(self.fisher_summary_json)
            and Path(self.fisher_summary_json).is_absolute(),
            f"allocation.cross_layer.fisher_summary_json must be a non-empty absolute path, got {self.fisher_summary_json!r}",
        )
        fs_res = check_not_tmp(self.fisher_summary_json)
        _req(
            fs_res != Path("/"),
            "allocation.cross_layer.fisher_summary_json cannot be filesystem root '/'",
        )
        _req(
            _is_int(self.u_ref) and self.u_ref > 0,
            f"allocation.cross_layer.u_ref must be > 0, got {self.u_ref!r}",
        )
        if self.total_units is not None:
            _req(
                _is_int(self.total_units) and self.total_units > 0,
                f"allocation.cross_layer.total_units must be > 0 or null, got {self.total_units!r}",
            )
        _req(
            _is_int(self.u_step) and self.u_step > 0,
            f"allocation.cross_layer.u_step must be > 0, got {self.u_step!r}",
        )
        _req(
            _is_finite_num(self.headroom_frac) and 0.0 <= float(self.headroom_frac) <= 1.0,
            f"allocation.cross_layer.headroom_frac must be in [0, 1], got {self.headroom_frac!r}",
        )
        _req(
            self.curv_transform in VALID_CURV_TRANSFORMS,
            f"allocation.cross_layer.curv_transform={self.curv_transform!r} not in {VALID_CURV_TRANSFORMS}",
        )
        if self.u_min is not None:
            _req(
                _is_int(self.u_min) and self.u_min > 0,
                f"allocation.cross_layer.u_min must be > 0 or null, got {self.u_min!r}",
            )
        if self.u_max is not None:
            _req(
                _is_int(self.u_max) and self.u_max > 0,
                f"allocation.cross_layer.u_max must be > 0 or null, got {self.u_max!r}",
            )
        if self.u_min is not None and self.u_max is not None:
            _req(
                self.u_max >= self.u_min and (self.u_max - self.u_min) % self.u_step == 0,
                f"allocation.cross_layer requires u_max >= u_min aligned to u_step={self.u_step}",
            )
        if self.max_layer_2b_share is not None:
            _req(
                _is_finite_num(self.max_layer_2b_share)
                and 0.0 <= float(self.max_layer_2b_share) <= 1.0,
                f"allocation.cross_layer.max_layer_2b_share must be in [0, 1] or null, got {self.max_layer_2b_share!r}",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "fisher_summary_json": self.fisher_summary_json,
            "u_ref": int(self.u_ref),
            "total_units": (int(self.total_units) if self.total_units is not None else None),
            "u_step": int(self.u_step),
            "headroom_frac": float(self.headroom_frac),
            "curv_transform": self.curv_transform,
            "u_min": (int(self.u_min) if self.u_min is not None else None),
            "u_max": (int(self.u_max) if self.u_max is not None else None),
            "max_layer_2b_share": (
                float(self.max_layer_2b_share) if self.max_layer_2b_share is not None else None
            ),
        }


@dataclass(frozen=True)
class AllocationConfig:
    mode: str = "inline"
    pair_grid: str | None = None
    cost: AllocationCostConfig = field(default_factory=AllocationCostConfig)
    pool_mask: bool = True
    source: str | None = None
    envelope: AllocationEnvelopeConfig | str | None = None
    costs_dir: str | None = None
    cross_layer: AllocationCrossLayerConfig | None = None

    def __post_init__(self) -> None:
        _req(
            self.mode in VALID_ALLOCATION_MODES,
            f"allocation.mode={self.mode!r} not in {VALID_ALLOCATION_MODES}",
        )
        if self.pair_grid is not None:
            _req(
                isinstance(self.pair_grid, str) and self.pair_grid in VALID_PAIR_GRIDS,
                f"allocation.pair_grid={self.pair_grid!r} not in {VALID_PAIR_GRIDS}",
            )
        _req(
            isinstance(self.cost, AllocationCostConfig),
            "allocation.cost must be an AllocationCostConfig",
        )
        _check_bools(self, "allocation", ("pool_mask",))
        if self.envelope is not None:
            _req(
                isinstance(self.envelope, AllocationEnvelopeConfig) or self.envelope == "none",
                f"allocation.envelope must be an AllocationEnvelopeConfig, 'none', or null, got {self.envelope!r}",
            )
        if self.cross_layer is not None:
            _req(
                isinstance(self.cross_layer, AllocationCrossLayerConfig),
                "allocation.cross_layer must be an AllocationCrossLayerConfig or null",
            )
        if self.costs_dir is not None:
            _req(
                isinstance(self.costs_dir, str)
                and bool(self.costs_dir)
                and Path(self.costs_dir).is_absolute(),
                f"allocation.costs_dir must be a non-empty absolute path or null, got {self.costs_dir!r}",
            )
            c_res = check_not_tmp(self.costs_dir)
            _req(c_res != Path("/"), "allocation.costs_dir cannot be filesystem root '/'")
        if self.mode == "inline":
            _req(
                self.source is None, "allocation.source is only valid when allocation.mode='repack'"
            )
            _req(
                self.pool_mask,
                "allocation.pool_mask=false is only valid when allocation.mode='repack'",
            )
            if self.cost.cost_mode != "orig":
                _req(
                    isinstance(self.envelope, AllocationEnvelopeConfig) or self.envelope == "none",
                    f"allocation.mode='inline' with non-orig cost_mode={self.cost.cost_mode!r} requires "
                    "allocation.envelope (or explicit allocation.envelope='none' to acknowledge unmasked solve)",
                )
        else:
            _req(
                isinstance(self.source, str)
                and bool(self.source)
                and Path(self.source).is_absolute(),
                f"allocation.source must be a non-empty absolute path when allocation.mode='repack', got {self.source!r}",
            )
            assert isinstance(self.source, str)
            src_resolved = check_not_tmp(self.source)
            _req(src_resolved != Path("/"), "allocation.source cannot be filesystem root '/'")
            _req(
                self.pair_grid is None,
                "allocation.pair_grid is only valid when allocation.mode='inline'",
            )
            _req(
                self.envelope is None,
                "allocation.envelope is only valid when allocation.mode='inline'",
            )
            _req(
                self.costs_dir is None,
                "allocation.costs_dir is only valid when allocation.mode='inline'",
            )
            _req(
                self.cross_layer is None,
                "allocation.cross_layer is only valid when allocation.mode='inline'",
            )
