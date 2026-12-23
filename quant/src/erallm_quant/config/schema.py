"""Frozen `RecipeConfig`, budget validation, domain `Recipe` bridge, and strict JSON loader."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from erallm_format import CODEC_ID, trellis_w15_pair
from erallm_quant.recipe import Allocation, Recipe

from .guards import (
    _INTERNAL_RECIPE_FIELDS,
    _V2_ONLY_CALIB_KEYS,
    _V2_ONLY_DENSE_KEYS,
    _V3_ONLY_DENSE_KEYS,
    ALLOWED_LAUNCH_ENV_KEYS,
    PAIR_GRID_PAIRS,
    PATH_ENV_KEYS,
    PLANNER_SCHEMA_VERSION,
    PROD_MAX_GROUPS,
    PROD_N_LAYERS,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    UNIFIED_SCHEMA_VERSION,
    VALID_DEVICES,
    VALID_IMPLS,
    _check_bools,
    _check_keys,
    _check_strs,
    _is_finite_num,
    _is_int,
    _req,
    _resolve,
    check_cache_write_path,
    check_lock_write_path,
    check_read_path,
    check_write_dest,
    validate_candidate_root,
    validate_safe_component,
)
from .site import (
    SiteProfile,
    load_site_profile,
    parse_set_overrides,
    resolve_site_profile,
    resolve_template,
)
from .types import (
    AllocationConfig,
    AllocationCostConfig,
    AllocationCrossLayerConfig,
    AllocationEnvelopeConfig,
    BudgetConfig,
    CalibConfig,
    DenseConfig,
    ExpertsConfig,
    LaunchConfig,
    PlannerConfig,
    RuntimeConfig,
)


@dataclass(frozen=True)
class RecipeConfig:
    schema_version: int
    name: str
    parity_scope: str
    bf16_dir: str
    infra_dir: str
    calib: CalibConfig
    experts: ExpertsConfig
    dense: DenseConfig
    launch: RuntimeConfig
    n_layers: int = PROD_N_LAYERS
    impl: str = "fast"
    device: str = "cuda"
    no_lock: bool = True
    out_dir: str | None = None
    allocation: AllocationConfig = field(default_factory=AllocationConfig)
    budget: BudgetConfig | None = None
    planner: PlannerConfig | None = None
    site_allowed_read_roots: tuple[str, ...] = field(default=(), repr=False, compare=False)
    site_allowed_write_roots: tuple[str, ...] = field(default=(), repr=False, compare=False)
    site_allowed_cache_roots: tuple[str, ...] = field(default=(), repr=False, compare=False)
    site_allowed_lock_paths: tuple[str, ...] = field(default=(), repr=False, compare=False)
    site_forbidden_write_roots: tuple[str, ...] = field(default=(), repr=False, compare=False)

    def effective_allocation_pair_grid(self) -> str:
        """Pair grid used for allocation (defaults to `experts.pair_grid` when omitted)."""
        return (
            self.allocation.pair_grid
            if self.allocation.pair_grid is not None
            else self.experts.pair_grid
        )

    def inline_needs_non_orig_pass(self) -> bool:
        """True when inline allocation specifies non-orig cost, envelope, cross_layer, or distinct pair_grid."""
        return self.allocation.mode == "inline" and (
            self.allocation.cost.cost_mode != "orig"
            or isinstance(self.allocation.envelope, AllocationEnvelopeConfig)
            or self.allocation.cross_layer is not None
            or (
                self.allocation.pair_grid is not None
                and self.allocation.pair_grid != self.experts.pair_grid
            )
        )

    def _structural_forbidden_write_roots(self) -> tuple[Path, ...]:
        roots: list[Path] = [
            _resolve(self.bf16_dir),
            _resolve(self.infra_dir),
            _resolve(self.dense.stage_a_dir),
        ]
        for p in (
            self.experts.fisher_dir,
            self.experts.base_ckpt,
            self.experts.override_stage_b_dir,
            self.allocation.source,
            self.allocation.costs_dir,
        ):
            if p is not None:
                roots.append(_resolve(p))
        for fp in (
            self.calib.public_kld_npz,
            self.calib.expert_calib_bundle,
            self.calib.dense_calib_bundle,
            self.experts.units_by_layer_json,
            self.dense.dense_fisher_npz,
            self.dense.ple_bin_path,
            (
                self.allocation.cross_layer.fisher_summary_json
                if self.allocation.cross_layer is not None
                else None
            ),
        ):
            if fp is not None:
                roots.append(_resolve(fp).parent)
        return tuple(roots)

    def forbidden_write_roots(self) -> tuple[Path, ...]:
        return (
            *self._structural_forbidden_write_roots(),
            *(_resolve(r) for r in self.site_forbidden_write_roots),
        )

    def validate_export_budget(
        self,
        *,
        total_disk_gib: float | None = None,
        active_non_ple_gib: float | None = None,
        max_groups_per_layer: int | None = None,
        embed_bits: int | None = None,
        calib_seqs: int | None = None,
    ) -> dict[str, Any]:
        """Validate export invariants and footprint/group budgets with strict integer checks."""
        eff_embed = self.dense.embed_bits if embed_bits is None else embed_bits
        _req(
            _is_int(eff_embed) and eff_embed == 8,
            f"embed_bits must be integer 8, got {eff_embed!r}",
        )
        eff_groups = (
            self.experts.max_groups if max_groups_per_layer is None else max_groups_per_layer
        )
        cap_groups = (
            self.budget.max_groups_per_layer if self.budget is not None else PROD_MAX_GROUPS
        )
        _req(
            _is_int(eff_groups) and 1 <= eff_groups <= cap_groups,
            f"max_groups_per_layer must be an integer in [1, {cap_groups}], got {eff_groups!r}",
        )
        eff_calib = self.calib.dense_calib_seqs if calib_seqs is None else calib_seqs
        min_cal = self.budget.min_calib_seqs if self.budget is not None else 168
        _req(
            _is_int(eff_calib) and eff_calib >= min_cal,
            f"calib_seqs must be an integer >= {min_cal}, got {eff_calib!r}",
        )
        max_total = self.budget.max_total_gib if self.budget is not None else None
        max_active = self.budget.max_active_non_ple_gib if self.budget is not None else None
        if total_disk_gib is not None:
            _req(
                _is_finite_num(total_disk_gib) and float(total_disk_gib) >= 0.0,
                f"total_disk_gib must be finite and >= 0, got {total_disk_gib!r}",
            )
            if max_total is not None:
                _req(
                    float(total_disk_gib) <= float(max_total) + 1e-9,
                    f"total_disk_gib {float(total_disk_gib):.4f} exceeds cap {float(max_total):.2f} GiB",
                )
        if active_non_ple_gib is not None:
            _req(
                _is_finite_num(active_non_ple_gib) and float(active_non_ple_gib) >= 0.0,
                f"active_non_ple_gib must be finite and >= 0, got {active_non_ple_gib!r}",
            )
            if max_active is not None:
                _req(
                    float(active_non_ple_gib) <= float(max_active) + 1e-9,
                    f"active_non_ple_gib {float(active_non_ple_gib):.4f} exceeds cap {float(max_active):.2f} GiB",
                )
        return {
            "budget_ok": True,
            "max_total_gib": max_total,
            "max_active_non_ple_gib": max_active,
            "max_groups_per_layer": int(cap_groups),
            "min_calib_seqs": int(min_cal),
        }

    def to_recipe(
        self,
        units_by_layer: Sequence[int] | None = None,
        *,
        name: str | None = None,
        default_rate_n: int | None = None,
    ) -> Recipe:
        """Bridge this configuration to a frozen `erallm_quant.Recipe` validated against `erallm_format`."""
        if units_by_layer is not None:
            raw_units = list(units_by_layer)
            _req(
                len(raw_units) == self.n_layers,
                f"units_by_layer len {len(raw_units)} != n_layers={self.n_layers}",
            )
        elif self.experts.units_by_layer is not None:
            raw_units = list(self.experts.units_by_layer)
        elif self.experts.units_per_layer is not None:
            raw_units = [int(self.experts.units_per_layer)] * self.n_layers
        else:
            raise ValueError(
                "units_by_layer must be passed explicitly when recipe uses units_by_layer_json"
            )
        for i, u in enumerate(raw_units):
            _req(_is_int(u) and u > 0, f"units_by_layer[{i}] must be a positive int, got {u!r}")
        alloc = Allocation(units_by_layer=tuple(int(u) for u in raw_units))

        if default_rate_n is None:
            pairs = PAIR_GRID_PAIRS[self.effective_allocation_pair_grid()]
            anchor_k = 4
            for cand_k in (3, 4, 5):
                if (cand_k, cand_k) in pairs:
                    anchor_k = cand_k
                    break
            rate_n = anchor_k * 16
        else:
            _req(_is_int(default_rate_n), f"default_rate_n must be an int, got {default_rate_n!r}")
            rate_n = int(default_rate_n)
        _req(trellis_w15_pair(rate_n) is not None, f"invalid trellis-w15 rate_n={rate_n}")
        recipe = Recipe(
            name=str(name if name is not None else self.name),
            codec=CODEC_ID,
            default_rate_n=rate_n,
            allocation=alloc,
        )
        recipe.validate()
        return recipe

    def __post_init__(self) -> None:
        _req(
            _is_int(self.schema_version) and self.schema_version in SUPPORTED_SCHEMA_VERSIONS,
            f"schema_version must be in {SUPPORTED_SCHEMA_VERSIONS}, got {self.schema_version!r}",
        )
        _check_strs(self, "config", ("name", "parity_scope", "bf16_dir", "infra_dir"))
        validate_safe_component(self.name, "name")
        if self.schema_version == PLANNER_SCHEMA_VERSION:
            _req(
                _is_int(self.n_layers) and self.n_layers >= 1,
                f"n_layers must be >= 1, got {self.n_layers!r}",
            )
        else:
            _req(
                _is_int(self.n_layers) and self.n_layers == PROD_N_LAYERS,
                f"n_layers must be {PROD_N_LAYERS}, got {self.n_layers!r}",
            )
        _req(
            self.dense.bf16_prefix_layers <= self.n_layers,
            f"dense.bf16_prefix_layers={self.dense.bf16_prefix_layers} exceeds n_layers={self.n_layers}",
        )
        if self.schema_version == UNIFIED_SCHEMA_VERSION:
            _req(
                self.dense.norm_convention == "zero_centred",
                "schema_version=2 requires dense.norm_convention='zero_centred'",
            )
            _req(
                self.dense.ple_bits is not None,
                "schema_version=2 requires explicit dense.ple_bits in (3, 4, 5, 6)",
            )
            _req(
                self.dense.trunk_codecs is None and self.dense.aux_codecs is None,
                "schema_version=2 forbids per-layer trunk_codecs/aux_codecs (requires schema_version=3)",
            )
            _req(self.planner is None, "schema_version=2 forbids 'planner' section")
        elif self.schema_version == PLANNER_SCHEMA_VERSION:
            _req(
                isinstance(self.planner, PlannerConfig),
                "schema_version=3 requires 'planner' section",
            )
            assert self.planner is not None
            _req(
                self.dense.norm_convention == "zero_centred",
                "schema_version=3 requires dense.norm_convention='zero_centred'",
            )
            if self.planner.units_by_layer is not None:
                _req(
                    len(self.planner.units_by_layer) == self.n_layers,
                    f"planner.units_by_layer len {len(self.planner.units_by_layer)} != n_layers={self.n_layers}",
                )
                if self.experts.units_by_layer is not None:
                    _req(
                        self.experts.units_by_layer == self.planner.units_by_layer,
                        "experts.units_by_layer conflicts with planner.units_by_layer",
                    )
            if self.planner.trunk_codecs is not None:
                _req(
                    len(self.planner.trunk_codecs) == self.n_layers,
                    f"planner.trunk_codecs len {len(self.planner.trunk_codecs)} != n_layers={self.n_layers}",
                )
                if self.dense.trunk_codecs is not None:
                    _req(
                        self.dense.trunk_codecs == self.planner.trunk_codecs,
                        "dense.trunk_codecs conflicts with planner.trunk_codecs",
                    )
            if self.planner.aux_codecs is not None:
                _req(
                    len(self.planner.aux_codecs) == self.n_layers,
                    f"planner.aux_codecs len {len(self.planner.aux_codecs)} != n_layers={self.n_layers}",
                )
                if self.dense.aux_codecs is not None:
                    _req(
                        self.dense.aux_codecs == self.planner.aux_codecs,
                        "dense.aux_codecs conflicts with planner.aux_codecs",
                    )
            if self.dense.trunk_codecs is not None:
                _req(
                    len(self.dense.trunk_codecs) == self.n_layers,
                    f"dense.trunk_codecs len {len(self.dense.trunk_codecs)} != n_layers={self.n_layers}",
                )
            if self.dense.aux_codecs is not None:
                _req(
                    len(self.dense.aux_codecs) == self.n_layers,
                    f"dense.aux_codecs len {len(self.dense.aux_codecs)} != n_layers={self.n_layers}",
                )
            if self.planner.lm_head_codec is not None:
                _req(
                    self.dense.lm_head_codec == self.planner.lm_head_codec,
                    f"dense.lm_head_codec={self.dense.lm_head_codec!r} conflicts with planner.lm_head_codec={self.planner.lm_head_codec!r}",
                )
            if self.planner.ple_bits is not None:
                _req(
                    self.dense.ple_bits == self.planner.ple_bits,
                    f"dense.ple_bits={self.dense.ple_bits!r} conflicts with planner.ple_bits={self.planner.ple_bits!r}",
                )
        else:
            _req(
                not self.dense.has_unified_overrides(),
                "unified dense policy fields (norm_convention, codec overrides, bf16_prefix_layers, ple_bits) require schema_version=2",
            )
            _req(
                self.calib.expert_calib_bundle is None and self.calib.dense_calib_bundle is None,
                "calib.expert_calib_bundle and calib.dense_calib_bundle require schema_version=2",
            )
            _req(self.planner is None, "schema_version=1 forbids 'planner' section")
        if self.experts.units_by_layer is not None:
            _req(
                len(self.experts.units_by_layer) == self.n_layers,
                "experts.units_by_layer len != n_layers",
            )
        _req(
            isinstance(self.allocation, AllocationConfig), "allocation must be an AllocationConfig"
        )
        if self.budget is not None:
            _req(isinstance(self.budget, BudgetConfig), "budget must be a BudgetConfig or null")
            _req(
                self.experts.max_groups <= self.budget.max_groups_per_layer,
                f"experts.max_groups={self.experts.max_groups} exceeds budget.max_groups_per_layer={self.budget.max_groups_per_layer}",
            )
        if self.allocation.mode == "inline":
            exp_pairs = set(PAIR_GRID_PAIRS[self.experts.pair_grid])
            alloc_grid = self.effective_allocation_pair_grid()
            missing_alloc = [p for p in PAIR_GRID_PAIRS[alloc_grid] if p not in exp_pairs]
            _req(
                not missing_alloc,
                f"allocation.pair_grid={alloc_grid!r} requires pairs {missing_alloc} "
                f"not in experts.pair_grid={self.experts.pair_grid!r}",
            )
            if isinstance(self.allocation.envelope, AllocationEnvelopeConfig):
                for env_grid, _u_lo, _u_hi, _step in self.allocation.envelope.pool_u_range:
                    missing_env = [p for p in PAIR_GRID_PAIRS[env_grid] if p not in exp_pairs]
                    _req(
                        not missing_env,
                        f"allocation.envelope.pool_u_range grid {env_grid!r} requires pairs {missing_env} "
                        f"not in experts.pair_grid={self.experts.pair_grid!r}",
                    )
        if isinstance(self.allocation.envelope, AllocationEnvelopeConfig) and isinstance(
            self.allocation.envelope.units_run, tuple
        ):
            _req(
                len(self.allocation.envelope.units_run) == self.n_layers,
                "allocation.envelope.units_run len != n_layers",
            )
        _req(self.impl in VALID_IMPLS, f"impl={self.impl!r} not in {VALID_IMPLS}")
        _req(self.device in VALID_DEVICES, f"device={self.device!r} not in {VALID_DEVICES}")
        _check_bools(self, "config", ("no_lock",))
        _req(self.no_lock, "no_lock must be true because cli.run holds launch.lock_path via flock")
        _req(
            not (self.dense.sequential_quant_path and self.calib.dense_calib_seqs == 0),
            "dense.sequential_quant_path requires calib.dense_calib_seqs > 0",
        )
        _req(
            not (
                self.allocation.mode == "repack"
                and self.allocation.cost.cost_mode in ("orig", "pen2_only")
                and float(self.experts.lam_ood) != 0.25
            ),
            "repack orig/pen2_only requires experts.lam_ood == 0.25",
        )
        if self.site_allowed_read_roots:
            for field_name, val in (
                ("bf16_dir", self.bf16_dir),
                ("infra_dir", self.infra_dir),
                ("calib.public_kld_npz", self.calib.public_kld_npz),
                ("calib.expert_calib_bundle", self.calib.expert_calib_bundle),
                ("calib.dense_calib_bundle", self.calib.dense_calib_bundle),
                ("experts.units_by_layer_json", self.experts.units_by_layer_json),
                ("experts.fisher_dir", self.experts.fisher_dir),
                ("experts.base_ckpt", self.experts.base_ckpt),
                ("experts.override_stage_b_dir", self.experts.override_stage_b_dir),
                ("dense.stage_a_dir", self.dense.stage_a_dir),
                ("dense.dense_fisher_npz", self.dense.dense_fisher_npz),
                ("dense.ple_bin_path", self.dense.ple_bin_path),
                ("allocation.source", self.allocation.source),
                ("allocation.costs_dir", self.allocation.costs_dir),
                (
                    "allocation.cross_layer.fisher_summary_json",
                    (
                        self.allocation.cross_layer.fisher_summary_json
                        if self.allocation.cross_layer is not None
                        else None
                    ),
                ),
            ):
                if val is not None:
                    check_read_path(val, self.site_allowed_read_roots, field_name)
        struct_forbidden = self._structural_forbidden_write_roots()
        forbidden = self.forbidden_write_roots()
        validate_candidate_root(
            self.launch.candidate_root,
            forbidden_roots=forbidden,
            allowed_write_roots=self.site_allowed_write_roots,
        )
        env_map = self.launch.env_dict()
        for k in PATH_ENV_KEYS:
            check_cache_write_path(
                env_map[k],
                f"launch.env[{k!r}]",
                structural_forbidden_roots=struct_forbidden,
                site_forbidden_roots=self.site_forbidden_write_roots,
                allowed_cache_roots=self.site_allowed_cache_roots,
                allowed_write_roots=self.site_allowed_write_roots,
            )
        check_lock_write_path(
            self.launch.lock_path,
            "launch.lock_path",
            forbidden_roots=forbidden,
            allowed_lock_paths=self.site_allowed_lock_paths,
            allowed_write_roots=self.site_allowed_write_roots,
        )
        if self.out_dir is not None:
            _req(
                isinstance(self.out_dir, str) and bool(self.out_dir),
                "out_dir must be a non-empty string or null",
            )
            check_write_dest(
                self.out_dir,
                self.launch.candidate_root,
                forbidden_roots=forbidden,
                allowed_write_roots=self.site_allowed_write_roots,
            )

    def policy_summary(self) -> dict[str, Any]:
        """Return a clean, JSON-serializable summary of dense/norm/PLE/calib policy fields."""
        out: dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "norm_convention": self.dense.norm_convention,
            "ple_bits": self.dense.ple_bits,
            "trunk_codec": self.dense.trunk_codec,
            "trunk_group_size": int(self.dense.trunk_group_size),
            "lm_head_codec": self.dense.lm_head_codec,
            "lm_head_group_size": int(self.dense.lm_head_group_size),
            "bf16_prefix_layers": int(self.dense.bf16_prefix_layers),
            "aux_codec": self.dense.aux_codec,
            "aux_group_size": int(self.dense.aux_group_size),
            "expert_calib_bundle_configured": self.calib.expert_calib_bundle is not None,
            "dense_calib_bundle_configured": self.calib.dense_calib_bundle is not None,
        }
        if self.schema_version == PLANNER_SCHEMA_VERSION and self.planner is not None:
            out["trunk_codecs"] = (
                list(self.dense.trunk_codecs) if self.dense.trunk_codecs is not None else None
            )
            out["aux_codecs"] = (
                list(self.dense.aux_codecs) if self.dense.aux_codecs is not None else None
            )
            out["plan_sha256"] = self.planner.plan_sha256
            out["bank_sha256"] = self.planner.bank_sha256
            out["rho"] = float(self.planner.rho)
        return out

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in _INTERNAL_RECIPE_FIELDS:
            d.pop(k, None)
        if d["experts"]["units_by_layer"] is not None:
            d["experts"]["units_by_layer"] = list(d["experts"]["units_by_layer"])
        if self.allocation.pair_grid is None:
            d["allocation"].pop("pair_grid", None)
        if self.allocation.envelope is None:
            d["allocation"].pop("envelope", None)
        elif isinstance(self.allocation.envelope, AllocationEnvelopeConfig):
            d["allocation"]["envelope"] = self.allocation.envelope.to_dict()
        else:
            d["allocation"]["envelope"] = self.allocation.envelope
        if self.allocation.costs_dir is None:
            d["allocation"].pop("costs_dir", None)
        if self.allocation.cross_layer is None:
            d["allocation"].pop("cross_layer", None)
        else:
            d["allocation"]["cross_layer"] = self.allocation.cross_layer.to_dict()
        d["dense"] = self.dense.to_dict(
            include_unified=(
                self.schema_version in (UNIFIED_SCHEMA_VERSION, PLANNER_SCHEMA_VERSION)
            )
        )
        if self.schema_version == SCHEMA_VERSION:
            d["calib"].pop("expert_calib_bundle", None)
            d["calib"].pop("dense_calib_bundle", None)
        if self.budget is None:
            d.pop("budget", None)
        if self.planner is None:
            d.pop("planner", None)
        else:
            d["planner"] = self.planner.to_dict()
        d["launch"]["env"] = self.launch.env_dict()
        return d

    def fingerprint(self) -> str:
        """Stable SHA-256 hex digest of canonical resolved recipe parameters (excludes runtime out_dir)."""
        d = self.to_dict()
        d.pop("out_dir", None)
        return hashlib.sha256(
            json.dumps(
                d, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            ).encode()
        ).hexdigest()


def parse_config(
    raw: dict[str, Any],
    *,
    site: SiteProfile | str | Path | None = None,
    overrides: Iterable[str] | Mapping[str, str] | None = None,
) -> RecipeConfig:
    """Resolve optional site placeholders, then strictly validate a JSON dict into a frozen RecipeConfig."""
    if site is not None or overrides is not None:
        profile = (
            (site if isinstance(site, SiteProfile) else load_site_profile(site))
            if site is not None
            else SiteProfile()
        )
        profile = profile.with_overrides(parse_set_overrides(overrides))
    else:
        profile = SiteProfile()
    resolved_raw = resolve_template(raw, profile.vars_dict())
    top = _check_keys(resolved_raw, RecipeConfig, "config", exclude=_INTERNAL_RECIPE_FIELDS)
    for req in (
        "schema_version",
        "name",
        "parity_scope",
        "bf16_dir",
        "infra_dir",
        "calib",
        "experts",
        "dense",
        "launch",
    ):
        _req(req in top, f"config: missing required key {req!r}")
    cal_raw = _check_keys(top["calib"], CalibConfig, "calib")
    exp_raw = dict(_check_keys(top["experts"], ExpertsConfig, "experts"))
    if exp_raw.get("units_by_layer") is not None:
        _req(
            isinstance(exp_raw["units_by_layer"], list),
            "experts.units_by_layer must be a JSON array",
        )
        exp_raw["units_by_layer"] = tuple(exp_raw["units_by_layer"])
    den_raw = dict(_check_keys(top["dense"], DenseConfig, "dense"))
    sv = top["schema_version"]
    if _is_int(sv) and sv == SCHEMA_VERSION:
        bad_den = sorted(set(den_raw) & (_V2_ONLY_DENSE_KEYS | _V3_ONLY_DENSE_KEYS))
        _req(not bad_den, f"schema_version=1 forbids schema_version=2 dense keys: {bad_den}")
        bad_cal = sorted(set(cal_raw) & _V2_ONLY_CALIB_KEYS)
        _req(not bad_cal, f"schema_version=1 forbids schema_version=2 calib keys: {bad_cal}")
        _req(
            "planner" not in top or top["planner"] is None,
            "schema_version=1 forbids 'planner' section",
        )
    elif _is_int(sv) and sv == UNIFIED_SCHEMA_VERSION:
        bad_v3_den = sorted(set(den_raw) & _V3_ONLY_DENSE_KEYS)
        _req(not bad_v3_den, f"schema_version=2 forbids schema_version=3 dense keys: {bad_v3_den}")
        _req(
            "planner" not in top or top["planner"] is None,
            "schema_version=2 forbids 'planner' section",
        )

    planner_cfg: PlannerConfig | None = None
    if _is_int(sv) and sv == PLANNER_SCHEMA_VERSION:
        _req(
            "planner" in top and top["planner"] is not None,
            "schema_version=3 requires 'planner' section",
        )
        pl_raw = dict(_check_keys(top["planner"], PlannerConfig, "planner"))
        for req in ("plan_sha256", "bank_sha256"):
            _req(req in pl_raw, f"planner: missing required key {req!r}")
        for seq_k in ("units_by_layer", "trunk_codecs", "aux_codecs"):
            if pl_raw.get(seq_k) is not None:
                _req(isinstance(pl_raw[seq_k], list), f"planner.{seq_k} must be a JSON array")
                pl_raw[seq_k] = tuple(pl_raw[seq_k])
        if "kappa" in pl_raw:
            _req(isinstance(pl_raw["kappa"], dict), "planner.kappa must be a JSON object")
            pl_raw["kappa"] = tuple(sorted((str(k), v) for k, v in pl_raw["kappa"].items()))
        if "budget_caps" in pl_raw:
            _req(
                isinstance(pl_raw["budget_caps"], dict), "planner.budget_caps must be a JSON object"
            )
            pl_raw["budget_caps"] = tuple(
                sorted((str(k), v) for k, v in pl_raw["budget_caps"].items())
            )
        planner_cfg = PlannerConfig(**pl_raw)

        for seq_k in ("trunk_codecs", "aux_codecs"):
            if den_raw.get(seq_k) is not None:
                _req(isinstance(den_raw[seq_k], list), f"dense.{seq_k} must be a JSON array")
                den_raw[seq_k] = tuple(den_raw[seq_k])
            elif getattr(planner_cfg, seq_k) is not None:
                den_raw[seq_k] = getattr(planner_cfg, seq_k)
        if planner_cfg.lm_head_codec is not None and den_raw.get("lm_head_codec") is None:
            den_raw["lm_head_codec"] = planner_cfg.lm_head_codec
        if planner_cfg.ple_bits is not None and den_raw.get("ple_bits") is None:
            den_raw["ple_bits"] = planner_cfg.ple_bits
        if planner_cfg.units_by_layer is not None and all(
            exp_raw.get(k) is None
            for k in ("units_per_layer", "units_by_layer", "units_by_layer_json")
        ):
            exp_raw["units_by_layer"] = planner_cfg.units_by_layer
    lau_raw = dict(_check_keys(top["launch"], RuntimeConfig, "launch"))
    for req in ("lock_path", "candidate_root", "env"):
        _req(req in lau_raw, f"launch: missing required key {req!r}")
    _req(isinstance(lau_raw["env"], dict), "launch.env must be a JSON object")
    lau_raw["env"] = tuple(
        (k, lau_raw["env"][k]) for k in ALLOWED_LAUNCH_ENV_KEYS if k in lau_raw["env"]
    ) + tuple((k, v) for k, v in sorted(lau_raw["env"].items()) if k not in ALLOWED_LAUNCH_ENV_KEYS)
    if "allocation" in top:
        alloc_raw = dict(_check_keys(top["allocation"], AllocationConfig, "allocation"))
        if "cost" in alloc_raw:
            alloc_raw["cost"] = AllocationCostConfig(
                **_check_keys(alloc_raw["cost"], AllocationCostConfig, "allocation.cost")
            )
        if alloc_raw.get("envelope") is not None:
            env_val = alloc_raw["envelope"]
            if env_val == "none":
                alloc_raw["envelope"] = "none"
            else:
                env_raw = dict(
                    _check_keys(env_val, AllocationEnvelopeConfig, "allocation.envelope")
                )
                _req(
                    "pool_u_range" in env_raw,
                    "allocation.envelope: missing required key 'pool_u_range'",
                )
                _req(
                    isinstance(env_raw["pool_u_range"], list),
                    "allocation.envelope.pool_u_range must be a JSON array",
                )
                pur_items: list[tuple[str, int, int, int]] = []
                for item in env_raw["pool_u_range"]:
                    _req(
                        isinstance(item, list) and len(item) == 4,
                        f"allocation.envelope.pool_u_range item must be [grid, u_lo, u_hi, step], got {item!r}",
                    )
                    pur_items.append((item[0], item[1], item[2], item[3]))
                env_raw["pool_u_range"] = tuple(pur_items)
                if isinstance(env_raw.get("units_run"), list):
                    env_raw["units_run"] = tuple(env_raw["units_run"])
                alloc_raw["envelope"] = AllocationEnvelopeConfig(**env_raw)
        if alloc_raw.get("cross_layer") is not None:
            cl_raw = dict(
                _check_keys(
                    alloc_raw["cross_layer"],
                    AllocationCrossLayerConfig,
                    "allocation.cross_layer",
                )
            )
            for req in ("fisher_summary_json", "u_ref"):
                _req(req in cl_raw, f"allocation.cross_layer: missing required key {req!r}")
            alloc_raw["cross_layer"] = AllocationCrossLayerConfig(**cl_raw)
        alloc_cfg = AllocationConfig(**alloc_raw)
    else:
        alloc_cfg = AllocationConfig()

    budget_cfg: BudgetConfig | None = None
    if top.get("budget") is not None:
        b_raw = _check_keys(top["budget"], BudgetConfig, "budget")
        for req in ("max_total_gib", "max_active_non_ple_gib"):
            _req(req in b_raw, f"budget: missing required key {req!r}")
        budget_cfg = BudgetConfig(**b_raw)

    return RecipeConfig(
        schema_version=top["schema_version"],
        name=top["name"],
        parity_scope=top["parity_scope"],
        bf16_dir=top["bf16_dir"],
        infra_dir=top["infra_dir"],
        calib=CalibConfig(**cal_raw),
        experts=ExpertsConfig(**exp_raw),
        dense=DenseConfig(**den_raw),
        launch=RuntimeConfig(**lau_raw),
        n_layers=top.get("n_layers", PROD_N_LAYERS),
        impl=top.get("impl", "fast"),
        device=top.get("device", "cuda"),
        no_lock=top.get("no_lock", True),
        out_dir=top.get("out_dir"),
        allocation=alloc_cfg,
        budget=budget_cfg,
        planner=planner_cfg,
        site_allowed_read_roots=profile.allowed_read_roots,
        site_allowed_write_roots=profile.allowed_write_roots,
        site_allowed_cache_roots=profile.allowed_cache_roots,
        site_allowed_lock_paths=profile.allowed_lock_paths,
        site_forbidden_write_roots=profile.forbidden_write_roots,
    )


def load_config(
    path: str | Path,
    *,
    site: SiteProfile | str | Path | None = None,
    overrides: Iterable[str] | Mapping[str, str] | None = None,
) -> RecipeConfig:
    """Load config template JSON and resolve placeholders via CLI site/overrides or ERALLM_QUANT_SITE."""
    profile = resolve_site_profile(site=site, overrides=overrides)
    return parse_config(json.loads(Path(path).read_text(encoding="utf-8")), site=profile)


__all__ = [
    "AllocationConfig",
    "AllocationCostConfig",
    "AllocationCrossLayerConfig",
    "AllocationEnvelopeConfig",
    "BudgetConfig",
    "CalibConfig",
    "DenseConfig",
    "ExpertsConfig",
    "LaunchConfig",
    "PlannerConfig",
    "RecipeConfig",
    "RuntimeConfig",
    "load_config",
    "parse_config",
]
