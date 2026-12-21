"""Schema, checkpoints-lock, preset, device-status, and WebP validators for `metrics_checks.py`."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

METRICS_REL = "eval/published/metrics.json"
CHECKPOINTS_REL = "eval/published/checkpoints.json"
LEGACY_V1_METRICS_REL = "eval/published/legacy_v1_metrics.json"
PRESETS_REL = "quant/src/erallm_quant/presets/public_presets.json"
REQUIRED_WEBPS: tuple[str, ...] = (
    "docs/assets/footprint-and-fidelity.webp",
    "website/public/fig/pareto-frontier-1600.webp",
    "website/public/fig/speed-and-hardware-1600.webp",
)
DEVICE_STATUSES = frozenset({"measured", "pending", "unsupported", "historical"})
RTX_NUMERIC_KEYS: tuple[str, ...] = (
    "prefill_tps",
    "prefill_4k_tps",
    "text512_tps",
    "code512_tps",
    "text4k_tps",
    "peak_vram_512_gib",
    "peak_vram_4k_gib",
)
SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_v2_protocol(metrics: dict[str, Any], errors: list[str]) -> None:
    proto = metrics.get("protocol")
    if not isinstance(proto, dict):
        errors.append(f"{METRICS_REL}: schema_version>=2 missing `protocol` object")
    else:
        if proto.get("kl_reduction") != "fp64_full_vocab":
            errors.append(
                f"{METRICS_REL}: protocol.kl_reduction=`{proto.get('kl_reduction')}` != `fp64_full_vocab`"
            )
        if proto.get("routing") != "hard_top8":
            errors.append(
                f"{METRICS_REL}: protocol.routing=`{proto.get('routing')}` != `hard_top8`"
            )
        ref = proto.get("reference")
        if (
            not isinstance(ref, str)
            or "base_fp32" not in ref
            or "TF32=off" not in ref
            or "TF32=on" in ref
        ):
            errors.append(
                f"{METRICS_REL}: protocol.reference must declare `base_fp32` and `TF32=off`"
            )
        for pk, pv in proto.items():
            if isinstance(pv, str) and re.search(r"top[_-]?256", pv, re.IGNORECASE):
                errors.append(f"{METRICS_REL}: protocol.{pk} must not use legacy top-256 scope")
    toks = metrics.get("tokens")
    if not isinstance(toks, dict) or toks.get("kl_scope") != "full_vocab_fp64":
        errors.append(
            f"{METRICS_REL}: tokens.kl_scope=`{toks.get('kl_scope') if isinstance(toks, dict) else None}`"
            " != `full_vocab_fp64`"
        )


def _approx(actual: float | None, expected: float | None, tol: float = 1e-6) -> bool:
    if expected is None:
        return actual is None
    return actual is not None and math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol)


def _schema_version(metrics: dict[str, Any]) -> int:
    raw = metrics.get("schema_version", 1)
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else 0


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
    sv = _schema_version(metrics)
    if sv not in (1, 2):
        errors.append(
            f"{METRICS_REL}: unsupported schema_version `{metrics.get('schema_version')}`"
        )
        return
    ckpts = metrics.get("checkpoints")
    if not isinstance(ckpts, list) or not ckpts:
        errors.append(f"{METRICS_REL}: `checkpoints` must be a non-empty list")
        return
    sweeps = metrics.get("sweep_points", [])
    baselines = metrics.get("baselines", [])
    if sv >= 2:
        _validate_v2_protocol(metrics, errors)
    if sv >= 2 and sweeps:
        errors.append(
            f"{METRICS_REL}: schema_version={sv} must not mix v1 sweep_points (expected `[]`)"
        )
    seen_ids: set[str] = set()
    seen_vars: set[str] = set()
    seen_repos: set[str] = set()
    for grp_name, items in (
        ("checkpoints", ckpts),
        ("sweep_points", sweeps),
        ("baselines", baselines),
    ):
        for item in items:
            item_id = item.get("id")
            if not isinstance(item_id, str) or not item_id:
                errors.append(f"{METRICS_REL}: missing `id` in `{grp_name}`")
            elif item_id in seen_ids:
                errors.append(f"{METRICS_REL}: duplicate id `{item_id}` across metrics tables")
            else:
                seen_ids.add(item_id)
            if sv >= 2 and not isinstance(item.get("chat_macro_kl"), (int, float)):
                errors.append(
                    f"{METRICS_REL}: `{grp_name}` `{item_id}` missing numeric chat_macro_kl"
                )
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
        if not isinstance(sha, str) or not SHA64_RE.match(sha):
            errors.append(f"{METRICS_REL}: checkpoint `{var}` invalid 64-hex manifest_sha256")
        elif pfx != sha[:8]:
            errors.append(
                f"{METRICS_REL}: checkpoint `{var}` manifest_prefix `{pfx}` != `{sha[:8]}`"
            )
        if sv >= 2:
            rev = c.get("hf_revision")
            if not isinstance(rev, str) or not SHA40_RE.match(rev):
                errors.append(f"{METRICS_REL}: checkpoint `{var}` invalid 40-hex hf_revision")
            if c.get("norm_convention") != "zero_centred":
                errors.append(
                    f"{METRICS_REL}: checkpoint `{var}` expected norm_convention=`zero_centred`"
                )
            if not isinstance(c.get("min_erallm_version"), str) or not c["min_erallm_version"]:
                errors.append(f"{METRICS_REL}: checkpoint `{var}` missing min_erallm_version")
        for dev_key in ("rtx4090", "mac_m4_max"):
            dev = c.get(dev_key)
            if isinstance(dev, dict) and "status" in dev:
                st = dev["status"]
                if not isinstance(st, str) or st not in DEVICE_STATUSES:
                    errors.append(
                        f"{METRICS_REL}: checkpoint `{var}`.{dev_key} has invalid device status `{st}`"
                    )
        if sv >= 2:
            rtx = c.get("rtx4090")
            if _rtx_measured(c):
                for rk in RTX_NUMERIC_KEYS:
                    if not isinstance(rtx, dict) or not _is_num(rtx.get(rk)):
                        errors.append(
                            f"{METRICS_REL}: checkpoint `{var}`.rtx4090 missing numeric {rk}"
                        )
            elif isinstance(rtx, dict):
                for rk in RTX_NUMERIC_KEYS:
                    if rtx.get(rk) is not None:
                        errors.append(
                            f"{METRICS_REL}: non-measured checkpoint `{var}`.rtx4090 "
                            f"(status={_device_status(c, 'rtx4090')}) must not define `{rk}`"
                        )
            mac = c.get("mac_m4_max")
            mac_st = _device_status(c, "mac_m4_max")
            if isinstance(mac, dict) and mac_st in ("pending", "unsupported"):
                for mk, mv in mac.items():
                    if (mk == "peak_rss_gib" or mk.endswith("_tps")) and mv is not None:
                        errors.append(
                            f"{METRICS_REL}: non-measured checkpoint `{var}`.mac_m4_max "
                            f"(status={mac_st}) must not define `{mk}`"
                        )


def _check_checkpoints_lock(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    if _schema_version(metrics) < 2:
        return 0
    path = root / CHECKPOINTS_REL
    if not path.is_file():
        errors.append(f"missing required checkpoint lock `{CHECKPOINTS_REL}`")
        return 0
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("schema_version") != 1:
        errors.append(
            f"{CHECKPOINTS_REL}: unsupported schema_version `{lock.get('schema_version')}`"
        )
    if int(lock.get("total_params", 0)) != int(metrics["total_params"]):
        errors.append(f"{CHECKPOINTS_REL}: total_params mismatch against {METRICS_REL}")
    lock_ckpts = lock.get("checkpoints")
    if not isinstance(lock_ckpts, list) or not lock_ckpts:
        errors.append(f"{CHECKPOINTS_REL}: `checkpoints` must be a non-empty list")
        return 1
    by_var: dict[str, dict[str, Any]] = {}
    for entry in lock_ckpts:
        var = str(entry.get("variant", ""))
        if var in by_var:
            errors.append(f"{CHECKPOINTS_REL}: duplicate checkpoint variant `{var}`")
        by_var[var] = entry
    m_by_var = {c["variant"]: c for c in metrics["checkpoints"]}
    for extra in sorted(set(by_var) - set(m_by_var)):
        errors.append(
            f"{CHECKPOINTS_REL}: unexpected extra checkpoint `{extra}` not in {METRICS_REL}"
        )
    for var, mc in m_by_var.items():
        lc = by_var.get(var)
        if lc is None:
            errors.append(f"{CHECKPOINTS_REL}: missing checkpoint `{var}` from {METRICS_REL}")
            continue
        for k in (
            "id",
            "repo",
            "hf_revision",
            "manifest_sha256",
            "manifest_prefix",
            "norm_convention",
            "min_erallm_version",
        ):
            if lc.get(k) != mc.get(k):
                errors.append(
                    f"{CHECKPOINTS_REL}: `{var}`.{k}=`{lc.get(k)}` != {METRICS_REL} `{mc.get(k)}`"
                )
        for fk in ("measured_bpw", "disk_gib", "non_ple_gib", "ple_gib"):
            lv, mv = lc.get(fk), mc.get(fk)
            if not isinstance(lv, (int, float)) or not _approx(float(lv), float(mv), tol=1e-4):
                errors.append(f"{CHECKPOINTS_REL}: `{var}`.{fk}={lv} != {METRICS_REL} {mv}")
        if not isinstance(lc.get("total_bytes"), int) or lc["total_bytes"] <= 0:
            errors.append(f"{CHECKPOINTS_REL}: `{var}` invalid total_bytes")
        if not isinstance(lc.get("tensors"), int) or lc["tensors"] <= 0:
            errors.append(f"{CHECKPOINTS_REL}: `{var}` invalid tensors count")
        if not isinstance(lc.get("file_count"), int) or lc["file_count"] <= 0:
            errors.append(f"{CHECKPOINTS_REL}: `{var}` invalid file_count")
    leg = lock.get("legacy_v1")
    leg_path = root / LEGACY_V1_METRICS_REL
    if not isinstance(leg, dict) or leg.get("metrics_file") != LEGACY_V1_METRICS_REL:
        errors.append(
            f"{CHECKPOINTS_REL}: missing legacy_v1 reference to `{LEGACY_V1_METRICS_REL}`"
        )
    elif not leg_path.is_file():
        errors.append(f"missing required archived v1 metrics `{LEGACY_V1_METRICS_REL}`")
    else:
        leg_m = json.loads(leg_path.read_text(encoding="utf-8"))
        leg_by_var = {c["variant"]: c for c in leg_m.get("checkpoints", [])}
        ref_by_var = {c["variant"]: c for c in leg.get("checkpoints", [])}
        if set(ref_by_var) != set(leg_by_var):
            errors.append(
                f"{CHECKPOINTS_REL}: legacy_v1 variants {sorted(ref_by_var)} != {sorted(leg_by_var)}"
            )
        for var, lc in leg_by_var.items():
            rc = ref_by_var.get(var)
            if rc is None:
                continue
            for k in ("manifest_sha256", "manifest_prefix"):
                if rc.get(k) != lc.get(k):
                    errors.append(f"{CHECKPOINTS_REL}: legacy_v1 `{var}`.{k} mismatch")
    return 1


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


def _validate_presets_against(
    rows: list[dict[str, Any]],
    ref_metrics: dict[str, Any],
    ref_label: str,
    errors: list[str],
) -> None:
    by_var = {p["variant"]: p for p in rows if p.get("variant") is not None}
    ckpt_vars = {ckpt["variant"] for ckpt in ref_metrics["checkpoints"]}
    for row in rows:
        if row.get("status") != "measured":
            continue
        var = row.get("variant")
        sha = row.get("measurement_sha256")
        if not isinstance(var, str) or not re.match(r"^\d+\.\dbpw$", var):
            errors.append(f"{PRESETS_REL}: invalid measured variant `{var}` (expected `<X.Y>bpw`)")
        if not isinstance(sha, str) or not SHA64_RE.match(sha):
            errors.append(f"{PRESETS_REL}: `{var}` invalid 64-hex measurement_sha256 `{sha}`")
        if var not in ckpt_vars:
            errors.append(f"{PRESETS_REL}: measured preset `{var}` absent from {ref_label}")
    for ckpt in ref_metrics["checkpoints"]:
        var, row = ckpt["variant"], by_var.get(ckpt["variant"])
        if row is None:
            errors.append(f"{PRESETS_REL}: missing preset for `{var}`")
            continue
        if not _approx(float(row["bpw"]), float(ckpt["measured_bpw"]), tol=1e-4):
            errors.append(
                f"{PRESETS_REL}: `{var}` bpw={row['bpw']} != {ref_label} {ckpt['measured_bpw']}"
            )
        if row.get("measurement_sha256") != ckpt["manifest_sha256"]:
            errors.append(f"{PRESETS_REL}: `{var}` measurement_sha256 mismatch")


def _check_presets(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / PRESETS_REL
    if not path.is_file():
        errors.append(f"missing required surface `{PRESETS_REL}`")
        return 0
    raw = json.loads(path.read_text("utf-8"))
    rows = raw.get("presets", [])
    if _schema_version(metrics) >= 2 and raw.get("schema_version") == 1:
        leg_path = root / LEGACY_V1_METRICS_REL
        if not leg_path.is_file():
            errors.append(
                f"missing required `{LEGACY_V1_METRICS_REL}` to validate legacy v1 `{PRESETS_REL}`"
            )
            return 0
        leg_metrics = json.loads(leg_path.read_text("utf-8"))
        if _schema_version(leg_metrics) != 1:
            errors.append(f"{LEGACY_V1_METRICS_REL}: expected schema_version=1")
            return 0
        _validate_presets_against(rows, leg_metrics, LEGACY_V1_METRICS_REL, errors)
        return 1
    _validate_presets_against(rows, metrics, METRICS_REL, errors)
    return 1
