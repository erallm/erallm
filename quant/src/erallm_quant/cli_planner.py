"""CLI runners for `erallm-quant plan-bank` and `erallm-quant plan-model` (CPU-only planners)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from erallm_quant._io import atomic_write_text
from erallm_quant.config import (
    SITE_ENV,
    check_read_path,
    check_write_path_strict,
    resolve_site_profile,
)
from erallm_quant.planner import (
    BudgetSpec,
    CurveBank,
    StreamingPlan,
    plan,
    plan_model_dir,
    plan_v3_candidate,
)

_GIB = float(1024**3)


def _parse_kappa_arg(
    raw_kappa: str | None,
    *,
    allowed_read_roots: tuple[str, ...] = (),
) -> dict[str, float] | None:
    if raw_kappa is None:
        return None
    stripped = raw_kappa.strip()
    if stripped.startswith("{"):
        obj = json.loads(stripped)
    else:
        kp = Path(stripped).expanduser()
        if allowed_read_roots:
            kp = check_read_path(kp, allowed_read_roots, "kappa_json")
        if not kp.is_file():
            raise FileNotFoundError(f"kappa JSON file not found: {kp}")
        obj = json.loads(kp.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("kappa JSON must decode to a JSON object mapping group -> weight")
    return {str(k): float(v) for k, v in obj.items()}


def _format_plan_text(result: Any) -> str:
    lines = [
        f"model_id: {result.model_id} ({result.architecture}, {result.n_layers} layers)",
        f"plan_sha256: {result.plan_sha256}",
        f"bank_sha256: {result.bank_sha256}",
        f"disk: {result.disk_bytes / _GIB:.3f} GiB ({result.effective_bpw:.4f} bpw)",
        f"resident: {result.resident_bytes / _GIB:.3f} GiB",
        f"read_per_tok: {result.read_bytes_per_tok / _GIB:.4f} GiB/tok",
        f"objective: {result.objective:.6g} (rho={result.rho}, fisher_available={result.fisher_available})",
        f"ple_bits: {result.ple_bits}  lm_head_codec: {result.lm_head_codec}  "
        f"embed: {result.embed_codec}({result.embed_bits}b)",
    ]
    if result.trunk_codecs is not None:
        counts: dict[str, int] = {}
        for c in result.trunk_codecs:
            counts[c] = counts.get(c, 0) + 1
        lines.append(f"trunk_codecs: {dict(sorted(counts.items()))}")
    if result.aux_codecs is not None:
        counts_a: dict[str, int] = {}
        for c in result.aux_codecs:
            counts_a[c] = counts_a.get(c, 0) + 1
        lines.append(f"aux_codecs: {dict(sorted(counts_a.items()))}")
    if result.units_by_layer is not None:
        u = result.units_by_layer
        lines.append(
            f"experts_units: total={sum(u)} min={min(u)} mean={sum(u) / len(u):.1f} max={max(u)}"
        )
    return "\n".join(lines)


def run_plan_bank_cmd(
    *,
    bank_path: str,
    bpw: float | None,
    disk_cap_gib: float | None,
    resident_cap_gib: float | None,
    read_cap_gib: float | None,
    rho: float,
    kappa_json: str | None,
    cell_bytes: int,
    out_path: str | None,
    as_json: bool,
    site: str | None = None,
    set_vars: Sequence[str] = (),
) -> int:
    """Load a CurveBank, solve joint allocation under `(B, A, R)` caps, and emit plan output."""
    allowed_r: tuple[str, ...] = ()
    allowed_w: tuple[str, ...] = ()
    if site is not None or set_vars or os.environ.get(SITE_ENV):
        prof = resolve_site_profile(site=site, overrides=(list(set_vars) or None))
        allowed_r = prof.allowed_read_roots
        allowed_w = prof.allowed_write_roots

    bank = CurveBank.load(bank_path, allowed_read_roots=allowed_r)
    if bpw is not None:
        budget = BudgetSpec.from_bpw(
            bank.total_params,
            bpw,
            resident_cap_gib=resident_cap_gib,
            read_cap_gib=read_cap_gib,
        )
    else:
        assert disk_cap_gib is not None
        if not math.isfinite(disk_cap_gib) or disk_cap_gib <= 0.0:
            raise ValueError(f"--disk-cap-gib must be positive finite, got {disk_cap_gib!r}")
        res_b: int | None = None
        if resident_cap_gib is not None:
            if not math.isfinite(resident_cap_gib) or resident_cap_gib <= 0.0:
                raise ValueError(
                    f"--resident-cap-gib must be positive finite, got {resident_cap_gib!r}"
                )
            res_b = math.floor(resident_cap_gib * _GIB)
        read_b: int | None = None
        if read_cap_gib is not None:
            if not math.isfinite(read_cap_gib) or read_cap_gib <= 0.0:
                raise ValueError(f"--read-cap-gib must be positive finite, got {read_cap_gib!r}")
            read_b = math.floor(read_cap_gib * _GIB)
        budget = BudgetSpec(
            disk_budget_bytes=math.floor(disk_cap_gib * _GIB),
            resident_cap_bytes=res_b,
            read_cap_bytes_per_tok=read_b,
        )

    kappa = _parse_kappa_arg(kappa_json, allowed_read_roots=allowed_r)
    result = plan(bank, budget, kappa=kappa, rho=rho, cell_bytes=cell_bytes)
    payload_text = json.dumps(result.to_cli_json_dict(), indent=2, allow_nan=False) + "\n"

    if out_path is not None:
        out_p = Path(out_path).expanduser()
        if allowed_w:
            out_p = check_write_path_strict(
                out_p, allowed_write_roots=allowed_w, field_name="plan_out_path"
            )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out_p, payload_text)

    if as_json:
        print(payload_text, end="")
    else:
        print(_format_plan_text(result))
    return 0


def _format_streaming_plan_text(result: StreamingPlan) -> str:
    inv = result.inventory
    b = result.budget
    lines = [
        f"model_id: {inv.model_id} ({inv.architecture}, {inv.n_layers} layers, {inv.total_params:,} params)",
        f"executable: {inv.executable}"
        + (f" ({inv.executable_reason})" if inv.executable_reason else ""),
        f"plan_sha256: {result.plan_sha256}",
        f"provenance_sha256: streaming:{result.provenance_sha256}",
        f"target_bpw: {float(b.target_bpw):.4f}  achieved_bpw: {float(b.achieved_bpw):.5f}  "
        f"feasible: [{float(b.min_bpw):.4f}, {float(b.max_bpw):.4f}]",
        f"disk: {b.achieved_bytes / _GIB:.3f} GiB / {b.disk_budget_bytes / _GIB:.3f} GiB cap "
        f"(tier={b.tier}, probe={result.probe_mode})",
        f"ple_bits: {b.ple_bits}  lm_head_codec: {b.lm_head_codec}  "
        f"embed: {b.embed_codec}({b.embed_bits}b)  mtp_expert_k: {b.mtp_expert_k}",
    ]
    counts_t: dict[str, int] = {}
    for c in b.trunk_codecs:
        counts_t[c] = counts_t.get(c, 0) + 1
    lines.append(f"trunk_codecs: {dict(sorted(counts_t.items()))}")
    if b.aux_codecs is not None:
        counts_a: dict[str, int] = {}
        for c in b.aux_codecs:
            counts_a[c] = counts_a.get(c, 0) + 1
        lines.append(f"aux_codecs: {dict(sorted(counts_a.items()))}")
    if b.units_by_layer is not None:
        u = b.units_by_layer
        lines.append(
            f"experts_units: total={sum(u)} min={min(u)} mean={sum(u) / len(u):.1f} max={max(u)} "
            f"pair_grid={b.pair_grid}"
        )
    if b.codec_demotions:
        lines.append(f"codec_demotions: {len(b.codec_demotions)} site(s) demoted:")
        for dem in b.codec_demotions[:8]:
            lines.append(
                f"  - {dem['site']}: {dem['requested']} -> {dem['actual']} ({dem['reason']})"
            )
        if len(b.codec_demotions) > 8:
            lines.append(f"  ... ({len(b.codec_demotions) - 8} more)")
    return "\n".join(lines)


def _load_units_by_layer_json(
    path: str,
    *,
    allowed_read_roots: tuple[str, ...] = (),
) -> list[int]:
    up = Path(path).expanduser()
    if allowed_read_roots:
        up = check_read_path(up, allowed_read_roots, "units_by_layer_json")
    if not up.is_file():
        raise FileNotFoundError(f"units_by_layer JSON file not found: {up}")
    raw = json.loads(up.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "units_by_layer" not in raw:
            raise ValueError("units_by_layer JSON object must contain a 'units_by_layer' list")
        seq = raw["units_by_layer"]
    else:
        seq = raw
    if not isinstance(seq, list) or not seq:
        raise ValueError("units_by_layer JSON must decode to a non-empty list of positive ints")
    out: list[int] = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"units_by_layer[{idx}] must be a positive int, got {item!r}")
        out.append(int(item))
    return out


def run_plan_model_cmd(
    *,
    model_dir: str,
    bpw: str | None,
    probe: str | None,
    out_path: str | None,
    as_json: bool,
    site: str | None = None,
    set_vars: Sequence[str] = (),
    candidate: str | None = None,
    pair_grid: str | None = None,
    units_by_layer_json: str | None = None,
    probe_tail_frac: float | None = None,
    cold_min_bits: int | None = None,
    fisher_dir: str | None = None,
    yaqa_fisher: bool = False,
    safe_yaqa: bool = False,
    sequential: bool = False,
    base_ckpt: str | None = None,
    ple_bin_path: str | None = None,
    public_kld_npz: str | None = None,
    expert_calib_bundle: str | None = None,
    dense_calib_bundle: str | None = None,
) -> int:
    """Inspect model headers (no weight reads), resolve streaming budget, and emit v3 recipe/plan."""
    allowed_r: tuple[str, ...] = ()
    allowed_w: tuple[str, ...] = ()
    if site is not None or set_vars or os.environ.get(SITE_ENV):
        prof = resolve_site_profile(site=site, overrides=(list(set_vars) or None))
        allowed_r = prof.allowed_read_roots
        allowed_w = prof.allowed_write_roots

    if candidate is not None:
        conflicts: list[str] = []
        if bpw is not None:
            conflicts.append("--bpw")
        if probe is not None:
            conflicts.append("--probe")
        if pair_grid is not None:
            conflicts.append("--pair-grid")
        if units_by_layer_json is not None:
            conflicts.append("--units-by-layer-json")
        if probe_tail_frac is not None:
            conflicts.append("--probe-tail-frac")
        if cold_min_bits is not None:
            conflicts.append("--cold-min-bits")
        if yaqa_fisher:
            conflicts.append("--yaqa-fisher")
        if safe_yaqa:
            conflicts.append("--safe-yaqa")
        if sequential:
            conflicts.append("--sequential")
        if conflicts:
            raise ValueError(
                f"cannot combine frozen --candidate {candidate!r} with override flags: {', '.join(conflicts)}"
            )
        if not fisher_dir:
            raise ValueError(f"--candidate {candidate!r} requires --fisher-dir")
        if not base_ckpt:
            raise ValueError(f"--candidate {candidate!r} requires --base-ckpt")
        result, recipe_dict = plan_v3_candidate(
            model_dir,
            candidate,
            fisher_dir=fisher_dir,
            base_ckpt=base_ckpt,
            expert_calib_bundle=expert_calib_bundle,
            dense_calib_bundle=dense_calib_bundle,
            public_kld_npz=public_kld_npz,
            ple_bin_path=ple_bin_path,
            allowed_read_roots=allowed_r,
        )
        eff_name: str | None = recipe_dict["name"]
    else:
        if bpw is None:
            raise ValueError("plan-model requires --bpw (or --candidate)")
        eff_probe = probe if probe is not None else "two-point"
        eff_units: Sequence[int] | None = None
        if units_by_layer_json is not None:
            eff_units = _load_units_by_layer_json(units_by_layer_json, allowed_read_roots=allowed_r)
        plan_kwargs: dict[str, Any] = {
            "probe_mode": eff_probe,
            "allowed_read_roots": allowed_r,
        }
        if probe_tail_frac is not None:
            plan_kwargs["probe_tail_frac"] = probe_tail_frac
        if cold_min_bits is not None:
            plan_kwargs["cold_min_bits"] = cold_min_bits
        if eff_units is not None:
            plan_kwargs["units_by_layer"] = eff_units
        if pair_grid is not None:
            plan_kwargs["pair_grid"] = pair_grid

        result = plan_model_dir(model_dir, bpw, **plan_kwargs)
        eff_name = None
        recipe_dict = result.to_recipe_dict(
            name=eff_name,
            expert_calib_bundle=expert_calib_bundle,
            dense_calib_bundle=dense_calib_bundle,
            public_kld_npz=public_kld_npz,
            fisher_dir=fisher_dir,
            yaqa_fisher=bool(yaqa_fisher),
            safe_yaqa=bool(safe_yaqa),
            sequential_quant_path=bool(sequential),
            base_ckpt=base_ckpt,
            ple_bin_path=ple_bin_path,
        )
    if out_path is not None:
        out_p = Path(out_path).expanduser()
        if allowed_w:
            out_p = check_write_path_strict(
                out_p, allowed_write_roots=allowed_w, field_name="plan_out_path"
            )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        recipe_text = json.dumps(recipe_dict, indent=2, allow_nan=False) + "\n"
        atomic_write_text(out_p, recipe_text)

    if as_json:
        payload = result.to_cli_json_dict(name=eff_name)
        payload["recipe"] = recipe_dict
        payload_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        print(payload_text, end="")
    else:
        print(_format_streaming_plan_text(result))
    return 0
