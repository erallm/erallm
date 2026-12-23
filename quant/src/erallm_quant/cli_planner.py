"""CLI runner for `erallm-quant plan-bank` (CPU-only unified CurveBank planner)."""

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
from erallm_quant.planner import BudgetSpec, CurveBank, plan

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
