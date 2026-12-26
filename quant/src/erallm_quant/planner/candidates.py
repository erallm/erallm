"""Frozen `schema_version=3` streaming candidate specifications (distinct from published v2 presets)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from erallm_quant.config.guards import (
    VALID_PAIR_GRIDS,
    VALID_PROBE_MODES,
    _is_finite_num,
    _is_int,
    _req,
)

from .inventory import ModelInventory
from .streaming import StreamingPlan, _sanitize_component, plan_model_dir, plan_streaming

_CANDIDATES_JSON = Path(__file__).with_name("v3_streaming_candidates.json")


@dataclass(frozen=True)
class V3StreamingCandidate:
    """Frozen candidate recipe specification for end-to-end `schema_version=3` streaming rebuilds."""

    variant: str
    status: str
    architecture: str
    target_bpw: str
    pair_grid: str
    probe_mode: str
    probe_tail_frac: float
    cold_min_bits: int
    yaqa_fisher: bool
    safe_yaqa: bool
    sequential_quant_path: bool
    u_min: int
    u_max: int
    u_ref: int
    units_by_layer: tuple[int, ...]

    def __post_init__(self) -> None:
        _req(isinstance(self.variant, str) and bool(self.variant), "variant must be non-empty")
        _req(self.status == "candidate", f"unexpected candidate status {self.status!r}")
        _req(self.pair_grid in VALID_PAIR_GRIDS, f"invalid pair_grid={self.pair_grid!r}")
        _req(self.probe_mode in VALID_PROBE_MODES, f"invalid probe_mode={self.probe_mode!r}")
        _req(
            _is_finite_num(self.probe_tail_frac) and 0.0 <= float(self.probe_tail_frac) <= 1.0,
            f"invalid probe_tail_frac={self.probe_tail_frac!r}",
        )
        _req(
            _is_int(self.cold_min_bits) and 0 <= self.cold_min_bits <= 6,
            f"invalid cold_min_bits={self.cold_min_bits!r}",
        )
        _req(
            _is_int(self.u_min)
            and _is_int(self.u_max)
            and _is_int(self.u_ref)
            and 0 < self.u_min <= self.u_ref <= self.u_max,
            f"invalid cross-layer band [{self.u_min}, {self.u_max}] for u_ref={self.u_ref}",
        )
        _req(
            isinstance(self.units_by_layer, tuple)
            and len(self.units_by_layer) >= 1
            and all(_is_int(u) and self.u_min <= u <= self.u_max for u in self.units_by_layer),
            "units_by_layer entries must lie within [u_min, u_max]",
        )
        _req(
            sum(self.units_by_layer) == len(self.units_by_layer) * self.u_ref,
            f"sum(units_by_layer)={sum(self.units_by_layer)} != n_layers * u_ref="
            f"{len(self.units_by_layer) * self.u_ref}",
        )

    @property
    def total_units(self) -> int:
        return sum(self.units_by_layer)

    def spec_sha256(self) -> str:
        payload = {
            "variant": self.variant,
            "status": self.status,
            "architecture": self.architecture,
            "target_bpw": self.target_bpw,
            "pair_grid": self.pair_grid,
            "probe_mode": self.probe_mode,
            "probe_tail_frac": float(self.probe_tail_frac),
            "cold_min_bits": int(self.cold_min_bits),
            "yaqa_fisher": bool(self.yaqa_fisher),
            "safe_yaqa": bool(self.safe_yaqa),
            "sequential_quant_path": bool(self.sequential_quant_path),
            "u_min": int(self.u_min),
            "u_max": int(self.u_max),
            "u_ref": int(self.u_ref),
            "units_by_layer": list(self.units_by_layer),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
                "utf-8"
            )
        ).hexdigest()


def load_v3_candidates(path: str | Path | None = None) -> dict[str, V3StreamingCandidate]:
    """Load and strictly validate frozen v3 streaming candidate specs."""
    src = Path(path) if path is not None else _CANDIDATES_JSON
    raw = json.loads(src.read_text(encoding="utf-8"))
    _req(isinstance(raw, dict) and raw.get("schema_version") == 1, "invalid candidate registry")
    entries = raw.get("candidates")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("candidate registry must be non-empty")
    out: dict[str, V3StreamingCandidate] = {}
    for key, obj in entries.items():
        _req(isinstance(obj, dict), f"candidate {key!r} must be a JSON object")
        cand = V3StreamingCandidate(
            variant=str(obj["variant"]),
            status=str(obj["status"]),
            architecture=str(obj["architecture"]),
            target_bpw=str(obj["target_bpw"]),
            pair_grid=str(obj["pair_grid"]),
            probe_mode=str(obj["probe_mode"]),
            probe_tail_frac=float(obj["probe_tail_frac"]),
            cold_min_bits=int(obj["cold_min_bits"]),
            yaqa_fisher=bool(obj["yaqa_fisher"]),
            safe_yaqa=bool(obj["safe_yaqa"]),
            sequential_quant_path=bool(obj["sequential_quant_path"]),
            u_min=int(obj["u_min"]),
            u_max=int(obj["u_max"]),
            u_ref=int(obj["u_ref"]),
            units_by_layer=tuple(int(u) for u in obj["units_by_layer"]),
        )
        _req(cand.variant == key, f"candidate key {key!r} != variant {cand.variant!r}")
        out[key] = cand
    return out


def get_v3_candidate(variant: str) -> V3StreamingCandidate:
    """Look up a frozen v3 streaming candidate by variant (e.g. `'3.3bpw'`, `'4.2bpw'`)."""
    cands = load_v3_candidates()
    if variant not in cands:
        raise ValueError(
            f"unknown v3 streaming candidate {variant!r}; expected one of {sorted(cands)}"
        )
    return cands[variant]


def plan_v3_candidate(
    source: ModelInventory | str | Path,
    variant: str,
    *,
    fisher_dir: str,
    base_ckpt: str,
    name: str | None = None,
    bf16_dir: str | None = None,
    expert_calib_bundle: str | None = None,
    dense_calib_bundle: str | None = None,
    public_kld_npz: str | None = None,
    ple_bin_path: str | None = None,
    calibration_sha256: str | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
    no_assemble: bool = False,
) -> tuple[StreamingPlan, dict[str, Any]]:
    """Build a frozen `schema_version=3` streaming plan and validated recipe dict for a candidate."""
    cand = get_v3_candidate(variant)
    if isinstance(source, ModelInventory):
        sp = plan_streaming(
            source,
            cand.target_bpw,
            probe_mode=cand.probe_mode,
            probe_tail_frac=cand.probe_tail_frac,
            cold_min_bits=cand.cold_min_bits,
            calibration_sha256=calibration_sha256,
            units_by_layer=cand.units_by_layer,
            pair_grid=cand.pair_grid,
        )
    else:
        sp = plan_model_dir(
            source,
            cand.target_bpw,
            probe_mode=cand.probe_mode,
            probe_tail_frac=cand.probe_tail_frac,
            cold_min_bits=cand.cold_min_bits,
            calibration_sha256=calibration_sha256,
            units_by_layer=cand.units_by_layer,
            pair_grid=cand.pair_grid,
            allowed_read_roots=allowed_read_roots,
        )
    _req(
        sp.inventory.architecture == cand.architecture,
        f"candidate {cand.variant!r} targets {cand.architecture!r}, got {sp.inventory.architecture!r}",
    )
    base_id = _sanitize_component(sp.inventory.model_id, fallback="model")
    eff_name = name if name is not None else f"{base_id}_{cand.variant.replace('.', 'p')}_v3_cand"
    recipe = sp.to_recipe_dict(
        name=eff_name,
        bf16_dir=bf16_dir,
        expert_calib_bundle=expert_calib_bundle,
        dense_calib_bundle=dense_calib_bundle,
        public_kld_npz=public_kld_npz,
        fisher_dir=fisher_dir,
        yaqa_fisher=cand.yaqa_fisher,
        safe_yaqa=cand.safe_yaqa,
        sequential_quant_path=cand.sequential_quant_path,
        base_ckpt=base_ckpt,
        ple_bin_path=ple_bin_path,
        no_assemble=no_assemble,
    )
    return sp, recipe


__all__ = [
    "V3StreamingCandidate",
    "get_v3_candidate",
    "load_v3_candidates",
    "plan_v3_candidate",
]
