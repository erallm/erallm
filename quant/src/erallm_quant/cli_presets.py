"""0-torch `erallm-quant presets` subcommand listing ADR-0004 public BPW presets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from erallm_quant.config import (
    PRESETS_DIR,
    SITE_ENV,
    UNIFIED_SCHEMA_VERSION,
    VARIANT_BPW_RE,
    PublicPresetEntry,
    load_public_presets,
    resolve_site_profile,
)
from erallm_quant.policy import POLICY_MATCH_TOLERANCE_BPW, UNIFIED_POLICY_TABLE

PRESETS_SITE_NOTE = (
    "Running a preset (`erallm-quant run --bpw <X.Y>`) requires a site profile "
    "(`--site <site.json>` or `ERALLM_QUANT_SITE`) and site variables (`--set KEY=VALUE`)."
)
UNIFIED_PRESETS_SITE_NOTE = (
    "Running a unified policy operating point (`erallm-quant run --bpw <X.Y> --unified`) "
    "requires a site profile (`--site <site.json>` or `ERALLM_QUANT_SITE`) and site variables "
    "(`--set KEY=VALUE`)."
)


def _target_bpw(entry: PublicPresetEntry) -> float | None:
    for candidate in (entry.variant, entry.preset_id):
        if candidate is not None and VARIANT_BPW_RE.match(candidate):
            return float(candidate[:-3])
    return None


def build_presets_payload(
    presets_path: str | Path | None = None,
    *,
    site: str | Path | None = None,
    set_vars: list[str] | None = None,
) -> dict[str, Any]:
    """Load public BPW presets and return a redacted, JSON-serializable summary."""
    preset_roots: list[str | Path] = [PRESETS_DIR]
    if site is not None or os.environ.get(SITE_ENV):
        sp = resolve_site_profile(site=site, overrides=(set_vars or None))
        preset_roots.extend(sp.allowed_read_roots)
    elif presets_path is not None:
        preset_roots.append(Path(presets_path).expanduser().resolve(strict=False).parent)

    reg = load_public_presets(presets_path, allowed_read_roots=tuple(preset_roots))
    items: list[dict[str, Any]] = []
    for entry in reg.presets:
        items.append(
            {
                "preset_id": entry.preset_id,
                "status": entry.status,
                "variant": entry.variant,
                "target_bpw": _target_bpw(entry),
                "measured_bpw": entry.bpw,
                "manifest_prefix": (
                    entry.measurement_sha256[:8] if entry.measurement_sha256 is not None else None
                ),
                "measurement_sha256": entry.measurement_sha256,
            }
        )
    return {
        "schema_version": reg.schema_version,
        "match_tolerance_bpw": reg.match_tolerance_bpw,
        "requires_site": True,
        "note": PRESETS_SITE_NOTE,
        "presets": items,
    }


def format_presets_text(payload: dict[str, Any]) -> str:
    """Format a presets payload as a compact human-readable table."""
    tol = float(payload["match_tolerance_bpw"])
    headers = ("preset_id", "status", "target_bpw", "measured_bpw", "manifest")
    rows: list[tuple[str, ...]] = []
    for item in payload["presets"]:
        target = "-" if item["target_bpw"] is None else f"{float(item['target_bpw']):.1f}"
        measured = "-" if item["measured_bpw"] is None else f"{float(item['measured_bpw']):.4f}"
        manifest = str(item["manifest_prefix"]) if item["manifest_prefix"] is not None else "-"
        rows.append((str(item["preset_id"]), str(item["status"]), target, measured, manifest))

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = [
        f"Public presets (match tolerance: +/-{tol:g} bpw):",
        "  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
    ]
    for row in rows:
        lines.append("  " + "  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("")
    lines.append(f"Note: {payload['note']}")
    return "\n".join(lines)


def build_unified_presets_payload() -> dict[str, Any]:
    """Build a JSON-serializable summary of all unified schema_version=2 operating points."""
    items: list[dict[str, Any]] = []
    for spec in UNIFIED_POLICY_TABLE:
        pred = spec.predicted_bytes().to_dict()
        items.append(
            {
                "variant": spec.variant,
                "target_bpw": spec.target_bpw,
                "predicted_bpw": pred["predicted_bpw"],
                "ple_bits": spec.ple_bits,
                "trunk_codec": spec.trunk_codec,
                "lm_head_codec": spec.lm_head_codec,
                "aux_codec": spec.aux_codec,
                "bf16_prefix_layers": spec.bf16_prefix_layers,
                "u_ref": spec.u_ref,
                "units_run": spec.units_run,
                "max_total_gib": spec.max_total_gib,
                "max_active_non_ple_gib": spec.max_active_non_ple_gib,
                "policy_fingerprint": spec.fingerprint(),
            }
        )
    return {
        "schema_version": UNIFIED_SCHEMA_VERSION,
        "match_tolerance_bpw": POLICY_MATCH_TOLERANCE_BPW,
        "requires_site": True,
        "note": UNIFIED_PRESETS_SITE_NOTE,
        "operating_points": items,
    }


def format_unified_presets_text(payload: dict[str, Any]) -> str:
    """Format unified policy operating points as a compact human-readable table."""
    tol = float(payload["match_tolerance_bpw"])
    headers = (
        "variant",
        "target_bpw",
        "pred_bpw",
        "ple_bits",
        "trunk_codec",
        "bf16_pfx",
        "u_ref",
        "units_run",
    )
    rows: list[tuple[str, ...]] = []
    for item in payload["operating_points"]:
        rows.append(
            (
                str(item["variant"]),
                f"{float(item['target_bpw']):.1f}",
                f"{float(item['predicted_bpw']):.4f}",
                str(item["ple_bits"]),
                str(item["trunk_codec"]),
                str(item["bf16_prefix_layers"]),
                str(item["u_ref"]),
                str(item["units_run"]),
            )
        )
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = [
        f"Unified policy operating points (match tolerance: +/-{tol:g} bpw):",
        "  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
    ]
    for row in rows:
        lines.append("  " + "  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("")
    lines.append(f"Note: {payload['note']}")
    return "\n".join(lines)


def run_presets_cmd(
    presets_path: str | Path | None = None,
    *,
    as_json: bool = False,
    unified: bool = False,
    site: str | Path | None = None,
    set_vars: list[str] | None = None,
) -> int:
    """Execute `erallm-quant presets` (0-torch)."""
    if unified:
        if presets_path is not None:
            raise ValueError("--presets cannot be combined with --unified")
        payload = build_unified_presets_payload()
        if as_json:
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            print(format_unified_presets_text(payload))
        return 0
    payload = build_presets_payload(presets_path, site=site, set_vars=set_vars)
    if as_json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(format_presets_text(payload))
    return 0
