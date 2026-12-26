"""Zero-profile streaming plan builder: canonical `schema_version=3` recipe and provenance digests."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from erallm_quant.config.guards import (
    _ALL_PLE_ARM_BY_BITS,
    PAIR_GRID_PAIRS,
    PLANNER_SCHEMA_VERSION,
    PROD_MAX_GROUPS,
    VALID_PAIR_GRIDS,
    VALID_PROBE_MODES,
    _is_finite_num,
    _is_int,
    _req,
    validate_safe_component,
)
from erallm_quant.mckp.two_point import (
    DEFAULT_COLD_MIN_BITS,
    DEFAULT_COLD_TOK_THRESH,
    DEFAULT_TAIL_FRAC,
    POOL_HIGH_B,
    POOL_LOW_B,
    TWO_POINT_SLOPE,
    select_two_point_pool,
)

from .inventory import ModelInventory
from .payload import experts_layer_bytes
from .resolve import (
    MAX_UNDERSHOOT_BPW,
    RESOLVER_VERSION,
    ResolvedBudget,
    resolve_budget,
)
from .solve import BudgetInfeasibleError

_DEFAULT_STREAMING_LAUNCH_ENV: dict[str, str] = {
    "TRITON_CACHE_DIR": "${cache_root}/_triton",
    "TORCHINDUCTOR_CACHE_DIR": "${cache_root}/_inductor",
    "TORCH_EXTENSIONS_DIR": "${cache_root}/_torch_ext",
    "FAST_VITERBI_CACHE": "${cache_root}/_fast_viterbi",
    "CUDA_CACHE_PATH": "${cache_root}/_cuda_cache",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "W3_FAST_LDL_FP32": "1",
    "W3_FAST_SY_FINAL_FP32": "1",
    "W3_FAST_POLISH_REFINE": "1",
    "W3_FAST_NO_FWHT_EXT": "0",
    "W3_FAST_QP_NO_EXT": "0",
    "W3_FAST_PROF": "0",
}

_SAFE_STRIP_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _sanitize_component(raw: str, fallback: str = "model") -> str:
    cleaned = _SAFE_STRIP_RE.sub("_", raw.strip())
    while ".." in cleaned:
        cleaned = cleaned.replace("..", ".")
    cleaned = cleaned.lstrip("._-")
    if not cleaned:
        return fallback
    return validate_safe_component(cleaned, "name")


def _format_bpw_tag(target_bpw: Fraction) -> str:
    # Compact deterministic decimal label suitable for safe component names.
    f_val = float(target_bpw)
    text = f"{f_val:.4f}".rstrip("0").rstrip(".")
    return f"{text}bpw"


def normalize_probe_mode(raw: str) -> str:
    """Normalize CLI or config probe mode (`'two-point'` / `'two_point'` / `'grid'`)."""
    norm = raw.strip().lower().replace("-", "_")
    _req(
        norm in VALID_PROBE_MODES,
        f"unsupported probe mode {raw!r}; expected one of ('two-point', 'two_point', 'grid')",
    )
    return norm


@dataclass(frozen=True)
class StreamingPlan:
    """Canonical zero-profile streaming plan with deterministic digests and v3 recipe materialization."""

    inventory: ModelInventory
    budget: ResolvedBudget
    probe_mode: str
    probe_tail_frac: float | None
    cold_min_bits: int
    slope: float
    calibration_sha256: str | None
    provenance_sha256: str
    plan_sha256: str
    provenance: dict[str, Any]

    def to_planner_section(self) -> dict[str, Any]:
        """Materialize the exact `schema_version=3` recipe `planner` section dict."""
        b = self.budget
        return {
            "plan_sha256": self.plan_sha256,
            "provenance_kind": "streaming",
            "provenance_sha256": self.provenance_sha256,
            "bank_sha256": None,
            "units_by_layer": (list(b.units_by_layer) if b.units_by_layer is not None else None),
            "trunk_codecs": list(b.trunk_codecs),
            "aux_codecs": list(b.aux_codecs) if b.aux_codecs is not None else None,
            "lm_head_codec": b.lm_head_codec,
            "embed_codec": b.embed_codec,
            "embed_bits": b.embed_bits,
            "embed_group_size": b.embed_group_size,
            "ple_bits": b.ple_bits,
            "kappa": {},
            "rho": 0.0,
            "budget_caps": {"disk_budget_bytes": int(b.disk_budget_bytes)},
        }

    def to_recipe_dict(
        self,
        *,
        name: str | None = None,
        bf16_dir: str | None = None,
        expert_calib_bundle: str | None = None,
        dense_calib_bundle: str | None = None,
        public_kld_npz: str | None = None,
        fisher_dir: str | None = None,
        yaqa_fisher: bool = False,
        safe_yaqa: bool = False,
        sequential_quant_path: bool = False,
        base_ckpt: str | None = None,
        override_stage_b_dir: str | None = None,
        ple_bin_path: str | None = None,
        no_assemble: bool = False,
    ) -> dict[str, Any]:
        """Materialize a canonical `schema_version=3` recipe config dict validated by `parse_config`."""
        _req(
            not yaqa_fisher or bool(fisher_dir),
            "yaqa_fisher=True requires a non-empty fisher_dir",
        )
        _req(
            not safe_yaqa or yaqa_fisher,
            "safe_yaqa=True requires yaqa_fisher=True (and fisher_dir)",
        )
        _req(
            not sequential_quant_path or bool(base_ckpt),
            "sequential_quant_path=True requires a non-empty base_ckpt",
        )
        _req(
            (expert_calib_bundle is None and dense_calib_bundle is None) or bool(public_kld_npz),
            "expert_calib_bundle/dense_calib_bundle require a non-empty public_kld_npz for 16-gram decontamination audit",
        )
        b = self.budget
        inv = self.inventory
        bpw_tag = _format_bpw_tag(b.target_bpw)
        if name is None:
            base_id = _sanitize_component(inv.model_id, fallback="model")
            eff_name = _sanitize_component(f"{base_id}_{bpw_tag}_streaming", fallback="streaming")
        else:
            eff_name = validate_safe_component(name, "name")

        eff_bf16 = (
            bf16_dir
            if bf16_dir is not None
            else (
                inv.model_dir if inv.model_dir is not None else "${research_root}/reference_model"
            )
        )
        calib_obj: dict[str, Any] = {
            "public_kld_npz": public_kld_npz,
            "expert_calib_seqs": -1,
            "dense_calib_seqs": 588,
            "window_len": 512,
        }
        if expert_calib_bundle is not None:
            calib_obj["expert_calib_bundle"] = expert_calib_bundle
        if dense_calib_bundle is not None:
            calib_obj["dense_calib_bundle"] = dense_calib_bundle

        experts_obj: dict[str, Any] = {
            "pair_grid": b.pair_grid,
            "units_per_layer": None,
            "units_by_layer": (list(b.units_by_layer) if b.units_by_layer is not None else None),
            "units_by_layer_json": None,
            "max_groups": PROD_MAX_GROUPS,
            "lam_ood": 0.25,
            "h_in_mode": "w64_pbunion_cold",
            "loost_cold_thresh": DEFAULT_COLD_TOK_THRESH,
            "fisher_dir": fisher_dir,
            "yaqa_fisher": bool(yaqa_fisher),
            "safe_yaqa": bool(safe_yaqa),
            "cs_svh": False,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "polish_scales": True,
            "polish_lam_u": 0.1,
            "polish_lam_v": 0.01,
            "chain_quant_gu": True,
            "sequential_quant_path": bool(sequential_quant_path),
            "base_ckpt": base_ckpt,
            "override_stage_b_dir": override_stage_b_dir,
            "comp_alpha_max": 0.0,
            "probe_mode": self.probe_mode,
            "cold_min_bits": int(self.cold_min_bits),
        }
        if self.probe_tail_frac is not None:
            experts_obj["probe_tail_frac"] = float(self.probe_tail_frac)

        scalar_trunk = _dominant_codec(b.trunk_codecs, default="trellis-w15")
        scalar_aux = (
            b.root_aux_codec
            if b.root_aux_codec is not None
            else (_dominant_codec(b.aux_codecs, default="affine") if b.aux_codecs else "affine")
        )
        scalar_lm = b.lm_head_codec if b.lm_head_codec is not None else "affine"
        ple_arm = _ALL_PLE_ARM_BY_BITS[b.ple_bits] if b.ple_bits is not None else "none"

        dense_obj: dict[str, Any] = {
            "stage_a_dir": "${research_root}/stage_a_streaming",
            "expert_arm": eff_name,
            "ple_arm": ple_arm,
            "embed_bits": 8,
            "mtp_expert_bpw": float(b.mtp_expert_k) if b.mtp_expert_k is not None else 4.0,
            "expert_max_k": 6,
            "dense_fisher_npz": None,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "sequential_quant_path": True,
            "ple_bin_path": ple_bin_path,
            "affine_gptq": True,
            "polish_scales": True,
            "no_assemble": bool(no_assemble),
            "norm_convention": "zero_centred",
            "trunk_codec": scalar_trunk,
            "trunk_group_size": 64,
            "trunk_codecs": list(b.trunk_codecs),
            "lm_head_codec": scalar_lm,
            "lm_head_group_size": 64,
            "aux_codec": scalar_aux,
            "aux_group_size": 64,
            "ple_bits": b.ple_bits,
        }
        if b.aux_codecs is not None:
            dense_obj["aux_codecs"] = list(b.aux_codecs)

        return {
            "schema_version": PLANNER_SCHEMA_VERSION,
            "name": eff_name,
            "parity_scope": f"streaming_{bpw_tag}_{inv.n_layers}layer",
            "bf16_dir": eff_bf16,
            "infra_dir": "${calib_root}/infra",
            "n_layers": int(inv.n_layers),
            "impl": "fast",
            "device": "cuda",
            "no_lock": True,
            "out_dir": None,
            "calib": calib_obj,
            "experts": experts_obj,
            "allocation": {
                "mode": "inline",
                "pair_grid": b.pair_grid,
                "cost": {
                    "cost_mode": "rob_only",
                    "gamma": 0.0,
                    "lam_rob": 1.0,
                    "pen2": 1.0,
                    "n_floor": 512.0,
                    "winsor_q": None,
                },
                "pool_mask": True,
                "source": None,
                "envelope": "none",
                "cross_layer": None,
            },
            "dense": dense_obj,
            "planner": self.to_planner_section(),
            "launch": {
                "lock_path": "${lock_path}",
                "candidate_root": "${candidate_root}",
                "env": dict(_DEFAULT_STREAMING_LAUNCH_ENV),
            },
        }

    def to_cli_json_dict(
        self,
        *,
        name: str | None = None,
        bf16_dir: str | None = None,
    ) -> dict[str, Any]:
        """Emit machine-readable CLI payload with canonical recipe, planner section, and metadata."""
        b = self.budget
        inv = self.inventory
        return {
            "recipe": self.to_recipe_dict(name=name, bf16_dir=bf16_dir),
            "planner": self.to_planner_section(),
            "metadata": {
                "model_id": inv.model_id,
                "architecture": inv.architecture,
                "n_layers": int(inv.n_layers),
                "total_params": int(inv.total_params),
                "tie_word_embeddings": bool(inv.tie_word_embeddings),
                "inventory_sha256": inv.inventory_sha256,
                "executable": bool(inv.executable),
                "executable_reason": inv.executable_reason,
                "target_bpw": float(b.target_bpw),
                "target_bpw_exact": f"{b.target_bpw.numerator}/{b.target_bpw.denominator}",
                "achieved_bpw": float(b.achieved_bpw),
                "disk_budget_bytes": int(b.disk_budget_bytes),
                "achieved_bytes": int(b.achieved_bytes),
                "min_bpw": float(b.min_bpw),
                "max_bpw": float(b.max_bpw),
                "max_achieved_bpw": float(b.max_achieved_bpw),
                "tier": b.tier,
                "mtp_expert_k": b.mtp_expert_k,
                "expert_avg_bits": (
                    float(b.expert_avg_bits) if b.expert_avg_bits is not None else None
                ),
                "pair_grid": b.pair_grid,
                "probe_mode": self.probe_mode,
                "probe_tail_frac": self.probe_tail_frac,
                "cold_min_bits": int(self.cold_min_bits),
                "codec_demotions": [dict(d) for d in b.codec_demotions],
                "byte_breakdown": dict(b.byte_breakdown),
                "provenance": dict(self.provenance),
            },
        }


def _dominant_codec(codecs: tuple[str, ...], *, default: str) -> str:
    if not codecs:
        return default
    counts: dict[str, int] = {}
    for c in codecs:
        counts[c] = counts.get(c, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _apply_budget_overrides(
    inventory: ModelInventory,
    resolved: ResolvedBudget,
    *,
    units_by_layer: Sequence[int] | None,
    pair_grid: str | None,
    probe_mode: str,
) -> ResolvedBudget:
    """Validate and apply explicit `units_by_layer` / `pair_grid` overrides fail-closed."""
    eff_grid = resolved.pair_grid
    if pair_grid is not None:
        _req(
            isinstance(pair_grid, str) and pair_grid in VALID_PAIR_GRIDS,
            f"pair_grid={pair_grid!r} not in {VALID_PAIR_GRIDS}",
        )
        eff_grid = pair_grid

    eff_units = resolved.units_by_layer
    if units_by_layer is not None:
        _req(
            inventory.has_experts,
            "units_by_layer override is only valid for MoE models with experts",
        )
        vals = list(units_by_layer)
        _req(
            len(vals) == inventory.n_layers and all(_is_int(u) and int(u) > 0 for u in vals),
            f"units_by_layer must have {inventory.n_layers} positive ints, got length {len(vals)}",
        )
        eff_units = tuple(int(u) for u in vals)

    if eff_units is not None:
        pairs = PAIR_GRID_PAIRS[eff_grid]
        min_pair_u = min(2 * kg + kd for kg, kd in pairs)
        max_pair_u = max(2 * kg + kd for kg, kd in pairs)
        pair_set = set(pairs)
        for l_idx, spec in enumerate(inventory.experts_by_layer):
            if spec is None:
                continue
            u = eff_units[l_idx]
            lo_u = spec.num_experts * min_pair_u
            hi_u = spec.num_experts * max_pair_u
            _req(
                lo_u <= u <= hi_u,
                f"L{l_idx:02d} units={u} outside feasible range [{lo_u}, {hi_u}] for pair_grid={eff_grid!r}",
            )
            if probe_mode == "two_point":
                b, _, _ = select_two_point_pool(u, spec.num_experts)
                needed = ((6, 6),) if b >= 6 else ((b, b), (b, b + 1))
                missing = [p for p in needed if p not in pair_set]
                _req(
                    not missing,
                    f"L{l_idx:02d} (U={u}, b={b}): pair_grid={eff_grid!r} missing required two_point pair(s) {missing}",
                )

    if units_by_layer is None and pair_grid is None:
        return resolved

    new_bd = dict(resolved.byte_breakdown)
    achieved_bytes = resolved.achieved_bytes
    expert_avg_bits = resolved.expert_avg_bits
    if units_by_layer is not None and eff_units is not None:
        new_exp_bytes = 0
        total_u = 0
        total_3e = 0
        for l_idx, spec in enumerate(inventory.experts_by_layer):
            if spec is None:
                continue
            u = eff_units[l_idx]
            new_exp_bytes += experts_layer_bytes(
                u, spec.num_experts, spec.hidden_size, spec.intermediate_size
            )
            total_u += u
            total_3e += 3 * spec.num_experts
        old_exp_bytes = int(new_bd["experts"])
        achieved_bytes = resolved.achieved_bytes - old_exp_bytes + new_exp_bytes
        new_bd["experts"] = new_exp_bytes
        new_bd["total"] = achieved_bytes
        if achieved_bytes > resolved.disk_budget_bytes:
            raise BudgetInfeasibleError(
                f"explicit units_by_layer requires {achieved_bytes} bytes > "
                f"disk_budget_bytes={resolved.disk_budget_bytes} for target_bpw={float(resolved.target_bpw):.4f}"
            )
        achieved_bpw = Fraction(8 * achieved_bytes, inventory.total_params)
        if resolved.target_bpw - achieved_bpw > MAX_UNDERSHOOT_BPW:
            raise BudgetInfeasibleError(
                f"explicit units_by_layer undershoots target_bpw={float(resolved.target_bpw):.4f} "
                f"by {float(resolved.target_bpw - achieved_bpw):.4f} bpw (> 0.05)"
            )
        expert_avg_bits = Fraction(total_u, total_3e) if total_3e > 0 else None
    else:
        achieved_bpw = resolved.achieved_bpw

    return dataclasses.replace(
        resolved,
        units_by_layer=eff_units,
        pair_grid=eff_grid,
        achieved_bytes=achieved_bytes,
        achieved_bpw=achieved_bpw,
        expert_avg_bits=expert_avg_bits,
        byte_breakdown=new_bd,
    )


def plan_streaming(
    inventory: ModelInventory,
    bpw: float | int | str | Fraction,
    *,
    probe_mode: str = "two_point",
    probe_tail_frac: float | None = None,
    cold_min_bits: int = DEFAULT_COLD_MIN_BITS,
    calibration_sha256: str | None = None,
    units_by_layer: Sequence[int] | None = None,
    pair_grid: str | None = None,
) -> StreamingPlan:
    """Resolve `inventory` at `bpw` into a deterministic `StreamingPlan` with tagged digests."""
    norm_probe = normalize_probe_mode(probe_mode)
    if probe_tail_frac is None:
        eff_tail_frac: float | None = DEFAULT_TAIL_FRAC if norm_probe == "two_point" else None
    else:
        _req(
            _is_finite_num(probe_tail_frac) and 0.0 <= float(probe_tail_frac) <= 1.0,
            f"probe_tail_frac must be in [0, 1], got {probe_tail_frac!r}",
        )
        eff_tail_frac = float(probe_tail_frac)
    _req(
        _is_int(cold_min_bits) and 0 <= cold_min_bits <= 6,
        f"cold_min_bits must be an int in [0, 6], got {cold_min_bits!r}",
    )
    if calibration_sha256 is not None:
        _req(
            isinstance(calibration_sha256, str)
            and _SHA256_RE.match(calibration_sha256) is not None,
            f"calibration_sha256 must be a 64-char lowercase hex SHA-256 or None, got {calibration_sha256!r}",
        )

    resolved = _apply_budget_overrides(
        inventory,
        resolve_budget(inventory, bpw),
        units_by_layer=units_by_layer,
        pair_grid=pair_grid,
        probe_mode=norm_probe,
    )
    pool_names = {"le_4": POOL_LOW_B, "ge_5": POOL_HIGH_B}
    prov_payload: dict[str, Any] = {
        "inventory_sha256": inventory.inventory_sha256,
        "calibration_sha256": calibration_sha256,
        "target_bpw": f"{resolved.target_bpw.numerator}/{resolved.target_bpw.denominator}",
        "resolver_version": RESOLVER_VERSION,
        "probe_mode": norm_probe,
        "probe_tail_frac": eff_tail_frac,
        "cold_min_bits": int(cold_min_bits),
        "slope": float(TWO_POINT_SLOPE),
        "pool_names": pool_names,
    }
    if units_by_layer is not None:
        assert resolved.units_by_layer is not None
        prov_payload["units_by_layer_override"] = list(resolved.units_by_layer)
    if pair_grid is not None:
        prov_payload["pair_grid_override"] = pair_grid
    provenance_sha = _canonical_sha256(prov_payload)

    plan_payload: dict[str, Any] = {
        "architecture": inventory.architecture,
        "n_layers": int(inventory.n_layers),
        "total_params": int(inventory.total_params),
        "disk_budget_bytes": int(resolved.disk_budget_bytes),
        "achieved_bytes": int(resolved.achieved_bytes),
        "tier": resolved.tier,
        "ple_bits": resolved.ple_bits,
        "lm_head_codec": resolved.lm_head_codec,
        "embed_codec": resolved.embed_codec,
        "embed_bits": resolved.embed_bits,
        "embed_group_size": resolved.embed_group_size,
        "trunk_codecs": list(resolved.trunk_codecs),
        "aux_codecs": list(resolved.aux_codecs) if resolved.aux_codecs is not None else None,
        "root_aux_codec": resolved.root_aux_codec,
        "mtp_expert_k": resolved.mtp_expert_k,
        "units_by_layer": (
            list(resolved.units_by_layer) if resolved.units_by_layer is not None else None
        ),
        "pair_grid": resolved.pair_grid,
        "probe_mode": norm_probe,
        "probe_tail_frac": eff_tail_frac,
        "cold_min_bits": int(cold_min_bits),
        "provenance_sha256": provenance_sha,
    }
    plan_sha = _canonical_sha256(plan_payload)

    return StreamingPlan(
        inventory=inventory,
        budget=resolved,
        probe_mode=norm_probe,
        probe_tail_frac=eff_tail_frac,
        cold_min_bits=int(cold_min_bits),
        slope=float(TWO_POINT_SLOPE),
        calibration_sha256=calibration_sha256,
        provenance_sha256=provenance_sha,
        plan_sha256=plan_sha,
        provenance=prov_payload,
    )


def plan_model_dir(
    model_dir: str | Path,
    bpw: float | int | str | Fraction,
    *,
    probe_mode: str = "two_point",
    probe_tail_frac: float | None = None,
    cold_min_bits: int = DEFAULT_COLD_MIN_BITS,
    calibration_sha256: str | None = None,
    units_by_layer: Sequence[int] | None = None,
    pair_grid: str | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
    model_id: str | None = None,
) -> StreamingPlan:
    """Inspect `<model_dir>` headers (zero weight reads) and build a canonical streaming plan."""
    inventory = ModelInventory.from_model_dir(
        model_dir,
        allowed_read_roots=allowed_read_roots,
        model_id=model_id,
    )
    return plan_streaming(
        inventory,
        bpw,
        probe_mode=probe_mode,
        probe_tail_frac=probe_tail_frac,
        cold_min_bits=cold_min_bits,
        calibration_sha256=calibration_sha256,
        units_by_layer=units_by_layer,
        pair_grid=pair_grid,
    )


__all__ = [
    "StreamingPlan",
    "normalize_probe_mode",
    "plan_model_dir",
    "plan_streaming",
]
