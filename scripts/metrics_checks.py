#!/usr/bin/env python3
"""Cross-surface published metrics drift checker (Python 3.11+ stdlib).

Verifies that every public surface (preset manifest, website data, llms.txt,
README, and HuggingFace model cards) stays numerically aligned with the single
canonical source `eval/published/metrics.json`.

Subcommands:
  check [repo]    Verify all public surfaces match `eval/published/metrics.json`.
  self-test       Prove synthetic numeric drift on every checked surface fails.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

METRICS_REL = "eval/published/metrics.json"
PRESETS_REL = "quant/src/erallm_quant/presets/public_presets.json"
WEBSITE_TS_REL = "website/src/data/metrics.ts"
LLMS_TXT_REL = "website/public/llms.txt"
README_REL = "README.md"
HF_CARDS_DIR = "docs/hf_model_cards"

FORBIDDEN_STALE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale 3,639 EvalScope item count", re.compile(r"\b3,639\s+items?\b", re.IGNORECASE)),
)

MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
TS_OBJ_RE = re.compile(r"\{([^{}]+)\}")
TS_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\\r\n])*"'
    r"|'(?:\\.|[^'\\\r\n])*'"
    r"|`(?:\\.|[^`\\])*`"
    r"|//[^\r\n]*"
    r"|/\*.*?(?:\*/|\Z)",
    re.DOTALL,
)


def _approx(actual: float | None, expected: float | None, tol: float = 1e-6) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol)


def _clean_cell(cell: str) -> str:
    s = MD_LINK_RE.sub(r"\1", cell)
    s = s.replace("**", "").replace("`", "").replace("\u2212", "-")
    return " ".join(s.split())


def _first_float(cell: str) -> float | None:
    s = _clean_cell(cell)
    m = NUM_RE.search(s)
    return float(m.group(0)) if m else None


def _all_floats(cell: str) -> list[float]:
    return [float(m.group(0)) for m in NUM_RE.finditer(_clean_cell(cell))]


def _parse_md_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Return list of (header_cells, body_rows) for every Markdown pipe table."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = text.splitlines()
    i = 0
    while i + 1 < len(lines):
        if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = [_clean_cell(c) for c in lines[i].strip().strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [_clean_cell(c) for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            tables.append((header, rows))
        else:
            i += 1
    return tables


def _check_forbidden_patterns(rel: str, text: str, errors: list[str]) -> None:
    for label, pat in FORBIDDEN_STALE_PATTERNS:
        if pat.search(text):
            errors.append(f"{rel}: contains {label}")


def _check_presets(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / PRESETS_REL
    if not path.is_file():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    by_variant = {p["variant"]: p for p in data.get("presets", [])}
    for ckpt in metrics["checkpoints"]:
        var = ckpt["variant"]
        row = by_variant.get(var)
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


def _ts_field(obj_body: str, key: str) -> str | None:
    m = re.search(rf"\b{re.escape(key)}\s*:\s*([^,\n]+)", obj_body)
    return m.group(1).strip() if m else None


def _ts_float(obj_body: str, key: str) -> float | None:
    raw = _ts_field(obj_body, key)
    if raw is None or raw == "null":
        return None
    raw = raw.replace("_", "").replace("\u2212", "-")
    m = NUM_RE.search(raw)
    return float(m.group(0)) if m else None


def _ts_str(obj_body: str, key: str) -> str | None:
    raw = _ts_field(obj_body, key)
    if raw is None:
        return None
    m = re.match(r'^["\']([^"\']+)["\']$', raw)
    return m.group(1) if m else None


def _strip_ts_comments(text: str) -> str:
    """Strip `//` and `/* */` comments while preserving string/template literals and newlines."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("//"):
            return ""
        return ("\n" * tok.count("\n") or " ") if tok.startswith("/*") else tok

    return TS_TOKEN_RE.sub(_repl, text)


def _collect_ts_rows(
    text: str, pattern: str, key_field: str, missing_msg: str, dup_label: str, errors: list[str]
) -> dict[str, str] | None:
    m_sec = re.search(pattern, text, re.DOTALL)
    if not m_sec:
        errors.append(f"{WEBSITE_TS_REL}: could not locate {missing_msg}")
        return None
    rows: dict[str, str] = {}
    for m in TS_OBJ_RE.finditer(m_sec.group(1)):
        key = _ts_str(m.group(1), key_field)
        if not key:
            continue
        if key in rows:
            errors.append(f"{WEBSITE_TS_REL}: duplicate {dup_label} `{key}`")
            continue
        rows[key] = m.group(1)
    return rows


def _check_ts_numeric(
    rows: dict[str, str],
    expected: Sequence[tuple[str, Sequence[tuple[str, float | int | None]]]],
    label: str,
    errors: list[str],
    *,
    missing_fmt: str | None = None,
    exp_prefix: str = "",
) -> None:
    mfmt = missing_fmt or f"missing {label} `{{}}`"
    for key, specs in expected:
        body = rows.get(key)
        if body is None:
            errors.append(f"{WEBSITE_TS_REL}: {mfmt.format(key)}")
            continue
        for ts_k, exp in specs:
            actual = _ts_float(body, ts_k)
            if not _approx(actual, None if exp is None else float(exp)):
                errors.append(
                    f"{WEBSITE_TS_REL}: {label} `{key}`.{ts_k}={actual} != {exp_prefix}{exp}"
                )


def _check_website_ts(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / WEBSITE_TS_REL
    if not path.is_file():
        return 0
    raw_text = path.read_text(encoding="utf-8")
    _check_forbidden_patterns(WEBSITE_TS_REL, raw_text, errors)
    text = _strip_ts_comments(raw_text)

    m_params = re.search(r"export const PARAMS\s*=\s*([0-9_]+);", text)
    if not m_params or int(m_params.group(1).replace("_", "")) != int(metrics["total_params"]):
        errors.append(f"{WEBSITE_TS_REL}: PARAMS does not match {metrics['total_params']}")

    m_es = re.search(
        r'export const EVALSCOPE\s*=\s*\{\s*version:\s*"([^"]+)",\s*items:\s*"([^"]+)"', text
    )
    es = metrics["evalscope"]
    if (
        not m_es
        or m_es.group(1) != es["version"]
        or int(m_es.group(2).replace(",", "")) != int(es["items"])
    ):
        errors.append(f"{WEBSITE_TS_REL}: EVALSCOPE mismatch against metrics.json")

    for ckpt in metrics["checkpoints"]:
        var = ckpt["variant"]
        prefix = ckpt["manifest_prefix"]
        if not re.search(rf'"{re.escape(var)}"\s*:\s*"{re.escape(prefix)}"', text):
            errors.append(f"{WEBSITE_TS_REL}: MANIFESTS missing `{var}: {prefix}`")

    pt_re = r"export const points: Point\[\] = \[(.*?)\n\];"
    ts_points = _collect_ts_rows(text, pt_re, "id", "`points` array", "point", errors)
    if ts_points is None:
        return 1
    pt_fields = (("disk", "disk_gib"), ("gpu", "non_ple_gib"), ("kl", "kl"), ("top1", "top1_pct"))
    all_pts = [*metrics["checkpoints"], *metrics["sweep_points"], *metrics["baselines"]]
    pt_exp = [(pt["id"], [(tk, pt[jk]) for tk, jk in pt_fields]) for pt in all_pts]
    _check_ts_numeric(ts_points, pt_exp, "point", errors, exp_prefix="metrics.json ")

    cmp_re = r"export const comparisons: Record<string, Comparison> = \{(.*?)\n\};"
    ts_cmps = _collect_ts_rows(text, cmp_re, "id", "`comparisons` map", "comparison", errors)
    if ts_cmps is not None:
        cf = (("klDeltaPct", "kl_delta_pct"), ("diskSavedGib", "disk_saved_gib"))
        ci = [*metrics["checkpoints"], *metrics["sweep_points"]]
        cmp_exp = [(it["id"], [(tk, it["comparison"][jk]) for tk, jk in cf]) for it in ci]
        _check_ts_numeric(ts_cmps, cmp_exp, "comparison", errors)

    fit_re = r"export const fitGroups\b.*?=\s*\[(.*?)\n\];"
    fit_rows = _collect_ts_rows(text, fit_re, "rate", "`fitGroups` array", "fitGroups", errors)
    if fit_rows is not None:
        fit_exp = [
            (
                c["variant"],
                (
                    ("kl", c["kl"]),
                    ("gpuPeak4k", c["rtx4090"]["peak_vram_4k_gib"]),
                    ("macRss", c["mac_m4_max"]["peak_rss_gib"]),
                ),
            )
            for c in metrics["checkpoints"]
        ]
        _check_ts_numeric(
            fit_rows, fit_exp, "fitGroups", errors, missing_fmt="fitGroups missing `{}`"
        )

    rtx_re = r"export const rtx4090Rows\b.*?=\s*\[(.*?)\n\];"
    rtx_rows = _collect_ts_rows(text, rtx_re, "name", "`rtx4090Rows` array", "rtx4090Rows", errors)
    if rtx_rows is not None:
        rf = (
            ("text512", "text512_tps"),
            ("code512", "code512_tps"),
            ("text4k", "text4k_tps"),
            ("vram", "peak_vram_512_gib"),
        )
        ri = [(c["name"], c["rtx4090"]) for c in metrics["checkpoints"]] + [
            (b["rtx4090"]["name"], b["rtx4090"]) for b in metrics["baselines"] if "rtx4090" in b
        ]
        rtx_exp = [(name, [(tk, rtx[jk]) for tk, jk in rf]) for name, rtx in ri]
        _check_ts_numeric(
            rtx_rows, rtx_exp, "rtx4090Rows", errors, missing_fmt="rtx4090Rows missing `{}`"
        )

    m_m4 = re.search(r"export const m4MaxRatios\b.*?=\s*\[(.*?)\n\];", text, re.DOTALL)
    if not m_m4:
        errors.append(f"{WEBSITE_TS_REL}: could not locate `m4MaxRatios` array")
    else:
        got_x = [_ts_float(m.group(1), "x") for m in TS_OBJ_RE.finditer(m_m4.group(1))]
        want_x = [float(r["x"]) for r in metrics["m4_max_prior_ratios"]]
        if len(got_x) != len(want_x) or any(
            not _approx(a, b) for a, b in zip(got_x, want_x, strict=True)
        ):
            errors.append(f"{WEBSITE_TS_REL}: m4MaxRatios {got_x} != {want_x}")
    return 1


def _find_table(
    tables: list[tuple[list[str], list[list[str]]]], needle: str
) -> list[list[str]] | None:
    low = needle.lower()
    for header, rows in tables:
        if any(low in h.lower() for h in header):
            return rows
    return None


def _row_by_prefix(rows: list[list[str]], prefix: str) -> list[str] | None:
    low = prefix.lower()
    for r in rows:
        if r and r[0].lower().startswith(low):
            return r
    return None


def _check_readme(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / README_REL
    if not path.is_file():
        return 0
    text = path.read_text(encoding="utf-8")
    _check_forbidden_patterns(README_REL, text, errors)
    params_str = f"{int(metrics['total_params']):,}"
    if params_str not in text:
        errors.append(f"{README_REL}: missing parameter count `{params_str}`")
    for ckpt in metrics["checkpoints"]:
        if ckpt["manifest_prefix"] not in text:
            errors.append(f"{README_REL}: missing manifest prefix `{ckpt['manifest_prefix']}`")

    tables = _parse_md_tables(text)
    pick_rows = _find_table(tables, "Your hardware")
    if pick_rows is None:
        errors.append(f"{README_REL}: missing `Pick a checkpoint` table")
    else:
        for ckpt in metrics["checkpoints"]:
            rtx_row = next(
                (
                    r
                    for r in pick_rows
                    if len(r) >= 3 and "rtx 4090" in r[0].lower() and ckpt["variant"] in r[1]
                ),
                None,
            )
            if rtx_row is None:
                errors.append(
                    f"{README_REL}: `Pick a checkpoint` missing RTX 4090 `{ckpt['variant']}` row"
                )
            else:
                ckpt_nums = _all_floats(rtx_row[1])
                meas_nums = _all_floats(rtx_row[2])
                if len(ckpt_nums) < 2 or not _approx(ckpt_nums[-1], float(ckpt["disk_gib"])):
                    errors.append(
                        f"{README_REL}: `Pick a checkpoint` RTX `{ckpt['variant']}` disk mismatch"
                    )
                if len(meas_nums) < 2 or not (
                    _approx(meas_nums[0], float(ckpt["rtx4090"]["text512_tps"]))
                    and _approx(meas_nums[1], float(ckpt["rtx4090"]["peak_vram_512_gib"]))
                ):
                    errors.append(
                        f"{README_REL}: `Pick a checkpoint` RTX `{ckpt['variant']}` speed/VRAM mismatch"
                    )
            mac_row = next(
                (
                    r
                    for r in pick_rows
                    if len(r) >= 3 and r[0].lower().startswith("mac") and ckpt["variant"] in r[1]
                ),
                None,
            )
            if mac_row is None:
                errors.append(
                    f"{README_REL}: `Pick a checkpoint` missing Mac `{ckpt['variant']}` row"
                )
            elif not _approx(_first_float(mac_row[2]), float(ckpt["mac_m4_max"]["peak_rss_gib"])):
                errors.append(
                    f"{README_REL}: `Pick a checkpoint` Mac `{ckpt['variant']}` RSS mismatch"
                )

    hero_line = next((ln for ln in text.splitlines() if "hero-banner-light.svg" in ln), None)
    if hero_line is not None:
        c42 = next(c for c in metrics["checkpoints"] if c["variant"] == "4.2bpw")
        for tok in (
            f"{c42['disk_gib']:.2f} GiB",
            f"{c42['comparison']['kl_delta_pct']:.2f}%",
            f"{c42['rtx4090']['text512_tps']:.1f} tok/s",
        ):
            if tok not in hero_line:
                errors.append(f"{README_REL}: hero banner alt text missing `{tok}`")

    fid_rows = _find_table(tables, "Rate (measured)")
    if fid_rows is None:
        errors.append(f"{README_REL}: missing full fidelity table")
    else:
        all_fid: list[tuple[str, float | None, float, float | None, float, float]] = [
            (
                c["name"],
                float(c["measured_bpw"]),
                float(c["disk_gib"]),
                float(c["non_ple_gib"]),
                float(c["kl"]),
                float(c["top1_pct"]),
            )
            for c in [*metrics["checkpoints"], *metrics["sweep_points"]]
        ]
        for bid in ("udq4", "q4km", "x417"):
            b = next(x for x in metrics["baselines"] if x["id"] == bid)
            all_fid.append(
                (
                    b["name"],
                    None,
                    float(b["disk_gib"]),
                    float(b["non_ple_gib"]),
                    float(b["kl"]),
                    float(b["top1_pct"]),
                )
            )
        for label, bpw, disk, non_ple, kl, top1 in all_fid:
            row = _row_by_prefix(fid_rows, label)
            if row is None or len(row) < 6:
                errors.append(f"{README_REL}: fidelity table missing row `{label}`")
                continue
            checks = [
                ("bpw", row[1], bpw),
                ("disk", row[2], disk),
                ("non_ple", row[3], non_ple),
                ("kl", row[4], kl),
                ("top1", row[5], top1),
            ]
            for col_name, cell, exp in checks:
                if exp is None:
                    continue
                got = _first_float(cell)
                if not _approx(got, exp, tol=1e-4):
                    errors.append(f"{README_REL}: `{label}` {col_name}={got} != {exp}")

    tput_rows = _find_table(tables, "RTX 4090 decode")
    if tput_rows is None:
        errors.append(f"{README_REL}: missing RTX 4090 throughput table")
    else:
        for ckpt in metrics["checkpoints"]:
            row = _row_by_prefix(tput_rows, ckpt["name"])
            if row is None or len(row) < 6:
                errors.append(f"{README_REL}: throughput table missing `{ckpt['name']}`")
                continue
            rtx = ckpt["rtx4090"]
            for idx, (col, exp) in enumerate(
                [
                    ("text512", rtx["text512_tps"]),
                    ("code512", rtx["code512_tps"]),
                    ("text4k", rtx["text4k_tps"]),
                    ("vram", rtx["peak_vram_512_gib"]),
                    ("mac_rss", ckpt["mac_m4_max"]["peak_rss_gib"]),
                ],
                start=1,
            ):
                got = _first_float(row[idx])
                if not _approx(got, float(exp)):
                    errors.append(f"{README_REL}: `{ckpt['name']}` {col}={got} != {exp}")
        for bid in ("x417", "udq4"):
            b = next(x for x in metrics["baselines"] if x["id"] == bid)
            rtx = b["rtx4090"]
            row = _row_by_prefix(tput_rows, rtx["name"])
            if row is None or len(row) < 5:
                errors.append(f"{README_REL}: throughput table missing `{rtx['name']}`")
                continue
            for idx, (col, exp) in enumerate(
                [
                    ("text512", rtx["text512_tps"]),
                    ("code512", rtx["code512_tps"]),
                    ("text4k", rtx["text4k_tps"]),
                    ("vram", rtx["peak_vram_512_gib"]),
                ],
                start=1,
            ):
                got = _first_float(row[idx])
                if not _approx(got, None if exp is None else float(exp)):
                    errors.append(f"{README_REL}: `{rtx['name']}` {col}={got} != {exp}")
    return 1


def _check_hf_cards(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    cards_dir = root / HF_CARDS_DIR
    if not cards_dir.is_dir():
        return 0
    checked = 0
    params_str = f"{int(metrics['total_params']):,}"
    for card_path in sorted(cards_dir.glob("*.md")):
        checked += 1
        rel = str(card_path.relative_to(root))
        text = card_path.read_text(encoding="utf-8")
        _check_forbidden_patterns(rel, text, errors)
        if params_str not in text:
            errors.append(f"{rel}: missing parameter count `{params_str}`")
        tables = _parse_md_tables(text)

        var_rows = _find_table(tables, "Measured rate")
        if var_rows is None:
            errors.append(f"{rel}: missing variant comparison table")
        else:
            for ckpt in metrics["checkpoints"]:
                row = _row_by_prefix(var_rows, ckpt["variant"])
                if row is None or len(row) < 8:
                    errors.append(f"{rel}: variant table missing `{ckpt['variant']}`")
                    continue
                nums = _all_floats(row[5])
                if len(nums) < 2 or not (
                    _approx(nums[0], float(ckpt["rtx4090"]["text512_tps"]))
                    and _approx(nums[1], float(ckpt["rtx4090"]["peak_vram_512_gib"]))
                ):
                    errors.append(f"{rel}: `{ckpt['variant']}` RTX 4090 cell `{row[5]}` mismatch")
                for col, idx, exp in (
                    ("bpw", 1, ckpt["measured_bpw"]),
                    ("disk", 2, ckpt["disk_gib"]),
                    ("non_ple", 3, ckpt["non_ple_gib"]),
                    ("kl", 4, ckpt["kl"]),
                    ("mac_rss", 6, ckpt["mac_m4_max"]["peak_rss_gib"]),
                ):
                    got = _first_float(row[idx])
                    if not _approx(got, float(exp), tol=1e-4):
                        errors.append(f"{rel}: `{ckpt['variant']}` {col}={got} != {exp}")
                if row[7] != ckpt["manifest_prefix"]:
                    errors.append(f"{rel}: `{ckpt['variant']}` manifest `{row[7]}` mismatch")

        fid_rows = _find_table(tables, "WikiText-2")
        if fid_rows is None:
            errors.append(f"{rel}: missing per-domain fidelity table")
        else:
            targets = [
                *metrics["checkpoints"],
                *(
                    next(b for b in metrics["baselines"] if b["id"] == k)
                    for k in ("udq4", "q4km", "x417")
                ),
            ]
            for item in targets:
                row = _row_by_prefix(fid_rows, item["name"])
                if row is None or len(row) < 7:
                    errors.append(f"{rel}: fidelity table missing `{item['name']}`")
                    continue
                dom = item.get("domain_kl") or {}
                for col, idx, exp in (
                    ("disk", 1, item["disk_gib"]),
                    ("kl", 2, item["kl"]),
                    ("wikitext2", 3, dom.get("wikitext2")),
                    ("flores7", 4, dom.get("flores7")),
                    ("flores_zh", 5, dom.get("flores_zh")),
                    ("top1", 6, item["top1_pct"]),
                ):
                    got = _first_float(row[idx])
                    if not _approx(got, None if exp is None else float(exp)):
                        errors.append(f"{rel}: `{item['name']}` {col}={got} != {exp}")

        tput_rows = _find_table(tables, "512-token text")
        if tput_rows is None:
            errors.append(f"{rel}: missing throughput table")
        else:
            expected_rtx = [(c["name"], c["rtx4090"]) for c in metrics["checkpoints"]] + [
                (b["rtx4090"]["name"], b["rtx4090"])
                for b in metrics["baselines"]
                if b["id"] in ("x417", "udq4")
            ]
            for name, rtx in expected_rtx:
                row = _row_by_prefix(tput_rows, name)
                if row is None or len(row) < 5:
                    errors.append(f"{rel}: throughput table missing `{name}`")
                    continue
                for idx, (col, exp) in enumerate(
                    [
                        ("text512", rtx["text512_tps"]),
                        ("code512", rtx["code512_tps"]),
                        ("text4k", rtx["text4k_tps"]),
                        ("vram", rtx["peak_vram_512_gib"]),
                    ],
                    start=1,
                ):
                    got = _first_float(row[idx])
                    if not _approx(got, None if exp is None else float(exp)):
                        errors.append(f"{rel}: `{name}` {col}={got} != {exp}")
    return checked


def _check_llms_txt(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / LLMS_TXT_REL
    if not path.is_file():
        return 0
    text = path.read_text(encoding="utf-8")
    _check_forbidden_patterns(LLMS_TXT_REL, text, errors)
    params_str = f"{int(metrics['total_params']):,}"
    if params_str not in text:
        errors.append(f"{LLMS_TXT_REL}: missing parameter count `{params_str}`")
    for ckpt in metrics["checkpoints"]:
        line = next((ln for ln in text.splitlines() if ln.startswith(f"- {ckpt['name']}")), None)
        if line is None:
            errors.append(f"{LLMS_TXT_REL}: missing bullet for `{ckpt['name']}`")
            continue
        rtx = ckpt["rtx4090"]
        tokens = [
            f"{ckpt['measured_bpw']:.4f} bpw",
            f"{ckpt['disk_gib']:.2f} GiB",
            f"{ckpt['kl']:.6f}",
            f"{abs(ckpt['comparison']['kl_delta_pct']):.2f}%",
            f"{rtx['text512_tps']:.1f} tok/s",
            f"{rtx['peak_vram_512_gib']:.2f} GiB",
            ckpt["manifest_prefix"],
        ]
        for tok in tokens:
            if tok not in line:
                errors.append(f"{LLMS_TXT_REL}: `{ckpt['name']}` bullet missing `{tok}`")
    m4_line = next((ln for ln in text.splitlines() if "Apple M4 Max" in ln), None)
    if m4_line is None:
        errors.append(f"{LLMS_TXT_REL}: missing Apple M4 Max summary bullet")
    else:
        for ratio in metrics["m4_max_prior_ratios"][:2]:
            tok = f"{ratio['x']:.2f}x"
            if tok not in m4_line:
                errors.append(f"{LLMS_TXT_REL}: Apple M4 Max bullet missing `{tok}`")
        for ckpt in metrics["checkpoints"]:
            tok = f"{ckpt['mac_m4_max']['peak_rss_gib']:.1f} GiB"
            if tok not in m4_line:
                errors.append(f"{LLMS_TXT_REL}: Apple M4 Max bullet missing `{tok}`")
    return 1


def check_metrics(root: Path) -> tuple[int, list[str]]:
    metrics_path = root / METRICS_REL
    if not metrics_path.is_file():
        return 0, [f"missing canonical metrics file `{METRICS_REL}`"]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checked = 0
    checked += _check_presets(root, metrics, errors)
    checked += _check_website_ts(root, metrics, errors)
    checked += _check_readme(root, metrics, errors)
    checked += _check_hf_cards(root, metrics, errors)
    checked += _check_llms_txt(root, metrics, errors)
    if checked == 0:
        errors.append("no target public surfaces found to verify against metrics.json")
    return checked, errors


def cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    checked, errors = check_metrics(root)
    for err in errors:
        print(f"  FAIL: {err}", file=sys.stderr)
    if errors:
        print(f"[metrics-check] FAIL: {len(errors)} drift violation(s)", file=sys.stderr)
        return 1
    print(f"[metrics-check] ok: {checked} public surface(s) match {METRICS_REL}")
    return 0


def cmd_self_test(_: argparse.Namespace) -> int:
    repo = Path(__file__).resolve().parent.parent
    rel_files = [
        METRICS_REL,
        PRESETS_REL,
        WEBSITE_TS_REL,
        LLMS_TXT_REL,
        README_REL,
        *(str(p.relative_to(repo)) for p in sorted((repo / HF_CARDS_DIR).glob("*.md"))),
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for rel in rel_files:
            src = repo / rel
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

        assert check_metrics(root)[1] == [], f"clean copy failed: {check_metrics(root)[1]}"

        mutations: list[tuple[str, str, str]] = [
            (PRESETS_REL, "4.2401", "4.2501"),
            (WEBSITE_TS_REL, "0.049016", "0.049999"),
            (README_REL, "214.0 tok/s", "219.0 tok/s"),
            (README_REL, "| **EraLLM 4.2bpw** | 214.0 tok/s", "| **EraLLM 4.2bpw** | 299.0 tok/s"),
            (f"{HF_CARDS_DIR}/Qwen4-35B-A3B-EraLLM-4.2bpw.md", "0.056433", "0.059999"),
            (LLMS_TXT_REL, "214.0 tok/s", "299.0 tok/s"),
            (README_REL, "EvalScope 1.15.1", "EvalScope 1.15.1 (3,639 items)"),
            (WEBSITE_TS_REL, "export const fitGroups", "export const fitGroupsRenamed"),
            (WEBSITE_TS_REL, "export const rtx4090Rows", "export const rtx4090RowsRenamed"),
            (WEBSITE_TS_REL, "export const m4MaxRatios", "export const m4MaxRatiosRenamed"),
        ]
        for rel, old, new in mutations:
            target = root / rel
            orig = target.read_text(encoding="utf-8")
            assert old in orig, f"fixture {rel} missing `{old}`"
            target.write_text(orig.replace(old, new, 1), encoding="utf-8")
            _checked, errs = check_metrics(root)
            target.write_text(orig, encoding="utf-8")
            assert errs, f"expected drift failure for {rel} ({old} -> {new})"

        ts_path = root / WEBSITE_TS_REL
        ts_orig = ts_path.read_text(encoding="utf-8")
        e33 = next(ln for ln in ts_orig.splitlines() if 'id: "e33"' in ln and "disk:" in ln)
        e33_bad = e33.replace("disk: 21.7", "disk: 999", 1)
        fit_33 = '{ rate: "3.3bpw", kl: 0.079905, gpuPeak4k: 15.48, macRss: 23.1 },'
        fit_dup = f"{fit_33}\n      {fit_33}"
        m4_a = '  { label: "Decode vs llama.cpp, MTP on", x: 1.82 },'
        m4_b = '  { label: "Decode vs mlx, MTP on", x: 1.68 },'
        e33_err = "point `e33`.disk=999.0 != metrics.json 21.7"
        gpu_err = "point `x608`.gpu=12.5 != metrics.json None"
        str_tok = 'name: "EraLLM // 3.3 /* ok */"'
        ts_cases: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
            ("line comment mask", e33, f"{e33_bad}\n  // {e33.strip()}", (e33_err,)),
            ("block comment mask", e33, f"{e33_bad} /* {e33.strip()} */", (e33_err,)),
            ("commented dup ignored", e33, f"{e33}\n  // {e33.strip()}", ()),
            ("bad + live dup", e33, f"{e33_bad}\n{e33}", ("duplicate point `e33`", e33_err)),
            ("valid live dup", e33, f"{e33}\n{e33}", ("duplicate point `e33`",)),
            ("fitGroups dup", fit_33, fit_dup, ("duplicate fitGroups `3.3bpw`",)),
            ("string comment tokens", 'name: "EraLLM 3.3bpw"', str_tok, ()),
            ("null gpu drift", "gpu: null", "gpu: 12.5", (gpu_err,)),
            ("m4MaxRatios order", f"{m4_a}\n{m4_b}", f"{m4_b}\n{m4_a}", ("m4MaxRatios",)),
        )
        for label, old, new, expected in ts_cases:
            assert old in ts_orig and old != new, f"TS self-test `{label}` invalid replacement"
            ts_path.write_text(ts_orig.replace(old, new, 1), encoding="utf-8")
            try:
                _checked, errs = check_metrics(root)
            finally:
                ts_path.write_text(ts_orig, encoding="utf-8")
            ok = (not errs) if not expected else all(any(s in e for e in errs) for s in expected)
            assert ok, f"TS self-test `{label}` expected {expected}, got {errs}"

    print(
        f"[metrics-self-test] ok: clean sync + {len(mutations)} synthetic drift mutations "
        f"+ {len(ts_cases)} TS characterization cases verified"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EraLLM published metrics single-source drift checker")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_chk = sub.add_parser("check", help="Check all public surfaces against metrics.json")
    p_chk.add_argument("repo", nargs="?", default=".")
    p_chk.set_defaults(func=cmd_check)
    p_st = sub.add_parser("self-test", help="Run synthetic drift verification")
    p_st.set_defaults(func=cmd_self_test)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
