"""Schema, preset, device-status, and WebP asset validators for `metrics_checks.py`."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

METRICS_REL = "eval/published/metrics.json"
PRESETS_REL = "quant/src/erallm_quant/presets/public_presets.json"
REQUIRED_WEBPS: tuple[str, ...] = (
    "docs/assets/footprint-and-fidelity.webp",
    "website/public/fig/pareto-frontier-1600.webp",
    "website/public/fig/speed-and-hardware-1600.webp",
)
DEVICE_STATUSES = frozenset({"measured", "pending", "unsupported", "historical"})


def _approx(actual: float | None, expected: float | None, tol: float = 1e-6) -> bool:
    if expected is None:
        return actual is None
    return actual is not None and math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol)


def _device_status(ckpt: dict[str, Any], dev_key: str) -> str:
    dev = ckpt.get(dev_key)
    if not isinstance(dev, dict):
        return "pending"
    return str(dev.get("status", "measured"))


def _rtx_measured(ckpt: dict[str, Any]) -> bool:
    return _device_status(ckpt, "rtx4090") == "measured"


def _mac_has_rss(ckpt: dict[str, Any]) -> bool:
    dev = ckpt.get("mac_m4_max")
    return (
        isinstance(dev, dict)
        and _device_status(ckpt, "mac_m4_max") in ("measured", "historical")
        and dev.get("peak_rss_gib") is not None
    )


def _validate_metrics_structure(metrics: dict[str, Any], errors: list[str]) -> None:
    ckpts = metrics.get("checkpoints")
    if not isinstance(ckpts, list) or not ckpts:
        errors.append(f"{METRICS_REL}: `checkpoints` must be a non-empty list")
        return
    seen_ids: set[str] = set()
    seen_vars: set[str] = set()
    seen_repos: set[str] = set()
    for grp_name, items in (
        ("checkpoints", ckpts),
        ("sweep_points", metrics.get("sweep_points", [])),
        ("baselines", metrics.get("baselines", [])),
    ):
        for item in items:
            item_id = item.get("id")
            if not isinstance(item_id, str) or not item_id:
                errors.append(f"{METRICS_REL}: missing `id` in `{grp_name}`")
            elif item_id in seen_ids:
                errors.append(f"{METRICS_REL}: duplicate id `{item_id}` across metrics tables")
            else:
                seen_ids.add(item_id)
    for c in ckpts:
        var, repo = c.get("variant"), c.get("repo")
        if var in seen_vars:
            errors.append(f"{METRICS_REL}: duplicate checkpoint variant `{var}`")
        else:
            seen_vars.add(str(var))
        if not isinstance(repo, str) or "/" not in repo:
            errors.append(f"{METRICS_REL}: checkpoint `{var}` missing valid `org/repo`")
        elif repo in seen_repos:
            errors.append(f"{METRICS_REL}: duplicate checkpoint repo `{repo}`")
        else:
            seen_repos.add(repo)
        sha = c.get("manifest_sha256")
        pfx = c.get("manifest_prefix")
        if not isinstance(sha, str) or not re.match(r"^[0-9a-f]{64}$", sha):
            errors.append(f"{METRICS_REL}: checkpoint `{var}` invalid 64-hex manifest_sha256")
        elif pfx != sha[:8]:
            errors.append(
                f"{METRICS_REL}: checkpoint `{var}` manifest_prefix `{pfx}` != `{sha[:8]}`"
            )
        for dev_key in ("rtx4090", "mac_m4_max"):
            dev = c.get(dev_key)
            if isinstance(dev, dict) and "status" in dev:
                st = dev["status"]
                if not isinstance(st, str) or st not in DEVICE_STATUSES:
                    errors.append(
                        f"{METRICS_REL}: checkpoint `{var}`.{dev_key} has invalid device status `{st}`"
                    )


def _check_webp_assets(root: Path, _metrics: dict[str, Any], errors: list[str]) -> int:
    ok = 0
    for rel in REQUIRED_WEBPS:
        path = root / rel
        if not path.is_file():
            errors.append(f"missing required figure asset `{rel}`")
            continue
        hdr = path.read_bytes()[:12]
        if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WEBP":
            errors.append(f"{rel}: invalid or empty WebP asset")
            continue
        ok += 1
    return 1 if ok == len(REQUIRED_WEBPS) else 0


def _check_presets(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / PRESETS_REL
    if not path.is_file():
        errors.append(f"missing required surface `{PRESETS_REL}`")
        return 0
    rows = json.loads(path.read_text("utf-8")).get("presets", [])
    by_var = {p["variant"]: p for p in rows if p.get("variant") is not None}
    ckpt_vars = {ckpt["variant"] for ckpt in metrics["checkpoints"]}
    for row in rows:
        if row.get("status") != "measured":
            continue
        var = row.get("variant")
        sha = row.get("measurement_sha256")
        if not isinstance(var, str) or not re.match(r"^\d+\.\dbpw$", var):
            errors.append(f"{PRESETS_REL}: invalid measured variant `{var}` (expected `<X.Y>bpw`)")
        if not isinstance(sha, str) or not re.match(r"^[0-9a-f]{64}$", sha):
            errors.append(f"{PRESETS_REL}: `{var}` invalid 64-hex measurement_sha256 `{sha}`")
        if var not in ckpt_vars:
            errors.append(f"{PRESETS_REL}: measured preset `{var}` absent from {METRICS_REL}")
    for ckpt in metrics["checkpoints"]:
        var, row = ckpt["variant"], by_var.get(ckpt["variant"])
        if row is None:
            errors.append(f"{PRESETS_REL}: missing preset for `{var}`")
            continue
        if not _approx(float(row["bpw"]), float(ckpt["measured_bpw"]), tol=1e-4):
            errors.append(
                f"{PRESETS_REL}: `{var}` bpw={row['bpw']} != metrics.json {ckpt['measured_bpw']}"
            )
        if row.get("measurement_sha256") != ckpt["manifest_sha256"]:
            errors.append(f"{PRESETS_REL}: `{var}` measurement_sha256 mismatch")
    return 1
