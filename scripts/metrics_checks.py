#!/usr/bin/env python3
"""Cross-surface published metrics drift checker (Python 3.11+ stdlib).

Verifies preset manifest, website data, llms.txt, README, and HuggingFace model
cards against `eval/published/metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _metrics_schema import (
    DEVICE_STATUSES as DEVICE_STATUSES,
)
from _metrics_schema import (
    METRICS_REL,
    _approx,
    _check_presets,
    _check_webp_assets,
    _device_status,
    _mac_has_rss,
    _rtx_measured,
    _validate_metrics_structure,
)
from _metrics_schema import (
    PRESETS_REL as PRESETS_REL,
)
from _metrics_schema import (
    REQUIRED_WEBPS as REQUIRED_WEBPS,
)
from _metrics_selftest import run_self_test
from _ts_metrics_lexer import (
    TsObj,
    TsToken,
    collect_ts_exports,
    parse_ts_obj,
    tokenize_ts,
    ts_block_items,
    ts_float,
    ts_int,
    ts_str,
)

WEBSITE_TS_REL = "website/src/data/metrics.ts"
LLMS_TXT_REL = "website/public/llms.txt"
README_REL = "README.md"
HF_CARDS_DIR = "docs/hf_model_cards"
BASELINES_3 = ("udq4", "q4km", "x417")
RTX_F = (
    ("text512", "text512_tps"),
    ("code512", "code512_tps"),
    ("text4k", "text4k_tps"),
    ("vram", "peak_vram_512_gib"),
)
FORBIDDEN_STALE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale 3,639 EvalScope item count", re.compile(r"\b3,639\s+items?\b", re.IGNORECASE)),
)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
HAS_TPS_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:tok(?:en)?s?/s|t/s)\b", re.IGNORECASE)
RTX_VRAM_RE = re.compile(
    r"rtx\s*4090[^.;,\n]*(?<![><=\d.])\d+(?:\.\d+)?\s*GiB(?!\s*(?:peak\s+)?RSS\b)"
    r"|(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\s+(?:peak\s+)?VRAM\b",
    re.IGNORECASE,
)
PEAK_VRAM_RE = re.compile(
    r"(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\s+peak(?:\s+VRAM)?(?!\s*RSS\b)"
    r"|\bpeak\s+VRAM\s*(?:of|:)?\s*(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\b",
    re.IGNORECASE,
)
MEASURED_GIB_RE = re.compile(r"(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\b", re.IGNORECASE)


def _clean_cell(cell: str) -> str:
    s = MD_LINK_RE.sub(r"\1", cell).replace("**", "").replace("`", "").replace("\u2212", "-")
    return " ".join(s.split())


def _all_floats(cell: str) -> list[float]:
    return [float(m.group(0)) for m in NUM_RE.finditer(_clean_cell(cell))]


def _first_float(cell: str) -> float | None:
    return nums[0] if (nums := _all_floats(cell)) else None


def _parse_md_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Return list of (header_cells, body_rows) for every Markdown pipe table."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines, i = text.splitlines(), 0
    while i + 1 < len(lines):
        if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = [_clean_cell(c) for c in lines[i].strip().strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append([_clean_cell(c) for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tables.append((header, rows))
        else:
            i += 1
    return tables


def _check_forbidden(rel: str, text: str, errors: list[str]) -> None:
    for label, pat in FORBIDDEN_STALE_PATTERNS:
        if pat.search(text):
            errors.append(f"{rel}: contains {label}")


def _check_ts_table(
    objs: Sequence[TsObj],
    key_field: str,
    expected: Sequence[tuple[str, Sequence[tuple[str, float | int | None]]]],
    label: str,
    errors: list[str],
    exp_prefix: str = "",
) -> None:
    rows: dict[str, TsObj] = {}
    for idx, obj in enumerate(objs):
        if not (key := ts_str(obj.get(key_field))):
            errors.append(
                f"{WEBSITE_TS_REL}: unreadable or missing `{key_field}` in {label} entry #{idx + 1}"
            )
            continue
        if key in rows:
            errors.append(f"{WEBSITE_TS_REL}: duplicate {label} `{key}`")
            continue
        rows[key] = obj
    expected_keys = {k for k, _ in expected}
    for extra_k in sorted(set(rows) - expected_keys):
        errors.append(f"{WEBSITE_TS_REL}: unexpected extra {label} `{extra_k}`")
    for key, specs in expected:
        if (obj := rows.get(key)) is None:
            errors.append(f"{WEBSITE_TS_REL}: missing {label} `{key}`")
            continue
        for ts_k, exp in specs:
            ok, actual = ts_float(obj.get(ts_k))
            if not ok or not _approx(actual, None if exp is None else float(exp)):
                shown = actual if ok else "<missing/invalid>"
                errors.append(
                    f"{WEBSITE_TS_REL}: {label} `{key}`.{ts_k}={shown} != {exp_prefix}{exp}"
                )


def _check_website_ts(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / WEBSITE_TS_REL
    if not path.is_file():
        errors.append(f"missing required surface `{WEBSITE_TS_REL}`")
        return 0
    raw_text = path.read_text(encoding="utf-8")
    _check_forbidden(WEBSITE_TS_REL, raw_text, errors)
    exp_map = collect_ts_exports(tokenize_ts(raw_text))
    if ts_int(exp_map.get("PARAMS")) != int(metrics["total_params"]):
        errors.append(f"{WEBSITE_TS_REL}: PARAMS does not match {metrics['total_params']}")
    es_obj = parse_ts_obj(exp_map.get("EVALSCOPE"), errors, "EVALSCOPE", WEBSITE_TS_REL)
    es, es_i = metrics["evalscope"], ts_str(es_obj.get("items")) if es_obj else None
    es_v = ts_str(es_obj.get("version")) if es_obj else None
    es_n = es_i.replace(",", "") if es_i else ""
    if es_v != es["version"] or not es_n.isdigit() or int(es_n) != int(es["items"]):
        errors.append(f"{WEBSITE_TS_REL}: EVALSCOPE mismatch against metrics.json")
    man = parse_ts_obj(exp_map.get("MANIFESTS"), errors, "MANIFESTS", WEBSITE_TS_REL)
    exp_man = {c["variant"] for c in metrics["checkpoints"]}
    if man is not None:
        for mk, mv in man.items():
            if ts_str(mv) is None:
                errors.append(f"{WEBSITE_TS_REL}: unreadable value for MANIFESTS `{mk}`")
        for extra_mk in sorted(set(man) - exp_man):
            errors.append(f"{WEBSITE_TS_REL}: unexpected extra MANIFESTS `{extra_mk}`")
    for c in metrics["checkpoints"]:
        if not man or ts_str(man.get(c["variant"])) != c["manifest_prefix"]:
            errors.append(
                f"{WEBSITE_TS_REL}: MANIFESTS missing `{c['variant']}: {c['manifest_prefix']}`"
            )

    def _objs(toks: Sequence[TsToken] | None, lbl: str) -> list[TsObj] | None:
        if (elems := ts_block_items(toks, "[")) is None:
            return None
        out: list[TsObj] = []
        for el in elems:
            if (o := parse_ts_obj(el, errors, lbl, WEBSITE_TS_REL)) is None:
                errors.append(f"{WEBSITE_TS_REL}: unsupported non-object element in {lbl} array")
            else:
                out.append(o)
        return out

    def _arr(name: str, lbl: str) -> list[TsObj] | None:
        if (objs := _objs(exp_map.get(name), lbl)) is None:
            errors.append(f"{WEBSITE_TS_REL}: could not locate `{name}` array")
        return objs

    if (pt_objs := _arr("points", "point")) is None:
        return 1
    pt_f = (("disk", "disk_gib"), ("gpu", "non_ple_gib"), ("kl", "kl"), ("top1", "top1_pct"))
    all_pts = [*metrics["checkpoints"], *metrics["sweep_points"], *metrics["baselines"]]
    pt_exp = [(p["id"], [(tk, p[jk]) for tk, jk in pt_f]) for p in all_pts]
    _check_ts_table(pt_objs, "id", pt_exp, "point", errors, "metrics.json ")
    if (
        cmp_map := parse_ts_obj(
            exp_map.get("comparisons"), errors, "`comparisons` map", WEBSITE_TS_REL
        )
    ) is None:
        errors.append(f"{WEBSITE_TS_REL}: could not locate `comparisons` map")
    else:
        cmp_objs: list[TsObj] = []
        for map_key, val_toks in cmp_map.items():
            obj = parse_ts_obj(val_toks, errors, f"comparison `{map_key}`", WEBSITE_TS_REL)
            if obj is None:
                errors.append(
                    f"{WEBSITE_TS_REL}: comparison `{map_key}` value is not a literal object"
                )
                continue
            nested_id = ts_str(obj.get("id"))
            if not nested_id:
                errors.append(
                    f"{WEBSITE_TS_REL}: unreadable or missing `id` in comparison `{map_key}`"
                )
                continue
            if nested_id != map_key:
                errors.append(
                    f"{WEBSITE_TS_REL}: comparison map key `{map_key}` != nested `id` `{nested_id}`"
                )
                continue
            cmp_objs.append(obj)
        cf = (("klDeltaPct", "kl_delta_pct"), ("diskSavedGib", "disk_saved_gib"))
        ci = [*metrics["checkpoints"], *metrics["sweep_points"]]
        cmp_exp = [(it["id"], [(tk, it["comparison"][jk]) for tk, jk in cf]) for it in ci]
        _check_ts_table(cmp_objs, "id", cmp_exp, "comparison", errors)
    if (fit_grps := _arr("fitGroups", "fitGroups")) is not None:
        fit_ent: list[TsObj] = []
        for idx, grp in enumerate(fit_grps):
            if (grp_ent := _objs(grp.get("entries"), "fitGroups")) is None:
                errors.append(
                    f"{WEBSITE_TS_REL}: unreadable or missing `entries` in fitGroups #{idx + 1}"
                )
                continue
            fit_ent.extend(grp_ent)
        fit_exp = []
        for c in metrics["checkpoints"]:
            v4k = c["rtx4090"].get("peak_vram_4k_gib") if _rtx_measured(c) else None
            rss = c["mac_m4_max"].get("peak_rss_gib") if _mac_has_rss(c) else None
            fit_exp.append((c["variant"], (("kl", c["kl"]), ("gpuPeak4k", v4k), ("macRss", rss))))
        _check_ts_table(fit_ent, "rate", fit_exp, "fitGroups", errors)
    if (rtx_objs := _arr("rtx4090Rows", "rtx4090Rows")) is not None:
        ri = [(c["name"], c["rtx4090"]) for c in metrics["checkpoints"] if _rtx_measured(c)] + [
            (b["rtx4090"]["name"], b["rtx4090"]) for b in metrics["baselines"] if "rtx4090" in b
        ]
        rtx_exp = [(nm, [(tk, rtx[jk]) for tk, jk in RTX_F]) for nm, rtx in ri]
        _check_ts_table(rtx_objs, "name", rtx_exp, "rtx4090Rows", errors)
    if (m4_objs := _arr("m4MaxRatios", "m4MaxRatios")) is not None:
        got_lbls = [ts_str(o.get("label")) for o in m4_objs]
        want_lbls = [str(r["label"]) for r in metrics["m4_max_prior_ratios"]]
        px = [ts_float(o.get("x")) for o in m4_objs]
        want = [float(r["x"]) for r in metrics["m4_max_prior_ratios"]]
        if (
            got_lbls != want_lbls
            or len(px) != len(want)
            or not all(ok and _approx(v, w) for (ok, v), w in zip(px, want, strict=True))
        ):
            errors.append(
                f"{WEBSITE_TS_REL}: m4MaxRatios {[v if ok else None for ok, v in px]} != {want}"
            )
    return 1


def _find_tables(
    tables: list[tuple[list[str], list[list[str]]]], needle: str
) -> list[list[list[str]]]:
    low = needle.lower()
    return [rows for hdr, rows in tables if any(low in h.lower() for h in hdr)]


def _find_table(
    tables: list[tuple[list[str], list[list[str]]]], needle: str
) -> list[list[str]] | None:
    found = _find_tables(tables, needle)
    return found[0] if found else None


def _check_unsupported_md_prose(
    rel: str,
    text: str,
    ckpts: list[dict[str, Any]],
    card_ckpt: dict[str, Any] | None,
    errors: list[str],
) -> None:
    unsup = [c for c in ckpts if not _rtx_measured(c)]
    if not unsup:
        return
    for ln in text.splitlines():
        if ln.lstrip().startswith("|"):
            continue
        for cl in re.split(r"\.\s+(?=[A-Z])", ln):
            cl_low = cl.lower()
            for c in unsup:
                about = c["name"].lower() in cl_low or c["variant"].lower() in cl_low
                if card_ckpt is c and ("this repo" in cl_low or "card-hero-" in cl_low):
                    about = True
                if about and (
                    HAS_TPS_RE.search(cl) or PEAK_VRAM_RE.search(cl) or RTX_VRAM_RE.search(cl)
                ):
                    errors.append(
                        f"{rel}: prose/hero claims numeric RTX 4090 metric for non-measured "
                        f"`{c['variant']}` (status={_device_status(c, 'rtx4090')})"
                    )


def _rows_by_prefix(rows: list[list[str]], prefix: str) -> list[list[str]]:
    low = prefix.lower()
    return [r for r in rows if r and r[0].lower().startswith(low)]


def _row_by_prefix(rows: list[list[str]], prefix: str) -> list[str] | None:
    matches = _rows_by_prefix(rows, prefix)
    return matches[0] if matches else None


def _read_md_surface(
    path: Path, rel: str, metrics: dict[str, Any], errors: list[str]
) -> str | None:
    if not path.is_file():
        errors.append(f"missing required surface `{rel}`")
        return None
    text = path.read_text(encoding="utf-8")
    _check_forbidden(rel, text, errors)
    params_str = f"{int(metrics['total_params']):,}"
    if params_str not in text:
        errors.append(f"{rel}: missing parameter count `{params_str}`")
    return text


def _check_md_cols(
    rel: str,
    label: str,
    row: list[str],
    specs: Sequence[tuple[str, float | int | None]],
    errors: list[str],
    tol: float = 1e-6,
    skip_none: bool = False,
) -> None:
    for idx, (col, exp) in enumerate(specs, start=1):
        if skip_none and exp is None:
            continue
        got = _first_float(row[idx])
        if not _approx(got, None if exp is None else float(exp), tol=tol):
            errors.append(f"{rel}: `{label}` {col}={got} != {exp}")


def _rtx_cell_ok(cell: str, rtx: dict[str, Any]) -> bool:
    n = _all_floats(cell)
    return (
        len(n) >= 2
        and _approx(n[0], float(rtx["text512_tps"]))
        and _approx(n[1], float(rtx["peak_vram_512_gib"]))
    )


def _check_rtx_md_table(
    rel: str,
    rows: list[list[str]],
    metrics: dict[str, Any],
    errors: list[str],
    mac_rss: bool = False,
) -> None:
    by_id = {b["id"]: b for b in metrics["baselines"]}
    ckpts = [
        (
            c["name"],
            c["rtx4090"],
            c["mac_m4_max"]["peak_rss_gib"] if (mac_rss and _mac_has_rss(c)) else None,
        )
        for c in metrics["checkpoints"]
        if _rtx_measured(c)
    ]
    bases = [(by_id[k]["rtx4090"]["name"], by_id[k]["rtx4090"], None) for k in ("x417", "udq4")]
    for name, rtx, rss in [*ckpts, *bases]:
        row = _row_by_prefix(rows, name)
        if row is None or len(row) < (6 if rss is not None else 5):
            errors.append(f"{rel}: throughput table missing `{name}`")
            continue
        specs: list[tuple[str, float | int | None]] = [(c, rtx[k]) for c, k in RTX_F]
        if rss is not None:
            specs.append(("mac_rss", rss))
        _check_md_cols(rel, name, row, specs, errors)
    for c in metrics["checkpoints"]:
        for row in _rows_by_prefix(rows, c["name"]):
            if not _rtx_measured(c):
                for cell in row[1:5]:
                    if HAS_TPS_RE.search(cell) or _all_floats(cell):
                        errors.append(
                            f"{rel}: throughput table claims numeric RTX 4090 metric `{cell}` "
                            f"for non-measured `{c['name']}` (status={_device_status(c, 'rtx4090')})"
                        )
                        break
            if mac_rss and not _mac_has_rss(c) and len(row) >= 6 and _all_floats(row[5]):
                errors.append(
                    f"{rel}: throughput table claims numeric Mac RSS `{row[5]}` "
                    f"for non-measured `{c['name']}` (status={_device_status(c, 'mac_m4_max')})"
                )


def _check_pick_tables(
    tables: list[tuple[list[str], list[list[str]]]],
    ckpts: list[dict[str, Any]],
    errors: list[str],
) -> None:
    pick_tables = _find_tables(tables, "Your hardware")
    if not pick_tables:
        errors.append(f"{README_REL}: missing `Pick a checkpoint` table")
        return
    for idx, pick_rows in enumerate(pick_tables):
        for c in ckpts:
            v, cand = c["variant"], [r for r in pick_rows if len(r) >= 3 and c["variant"] in r[1]]
            rtx_rows = [r for r in cand if "rtx 4090" in r[0].lower()]
            mac_rows = [r for r in cand if r[0].lower().startswith("mac")]
            if _rtx_measured(c):
                if idx == 0:
                    if not rtx_rows:
                        errors.append(f"{README_REL}: `Pick a checkpoint` missing RTX 4090 `{v}`")
                    else:
                        cn = _all_floats(rtx_rows[0][1])
                        if len(cn) < 2 or not _approx(cn[-1], float(c["disk_gib"])):
                            errors.append(f"{README_REL}: `Pick a checkpoint` RTX `{v}` disk")
                        if not _rtx_cell_ok(rtx_rows[0][2], c["rtx4090"]):
                            errors.append(f"{README_REL}: `Pick a checkpoint` RTX `{v}` speed/VRAM")
            else:
                for r in rtx_rows:
                    if HAS_TPS_RE.search(r[2]) or MEASURED_GIB_RE.search(r[2]):
                        errors.append(
                            f"{README_REL}: `Pick a checkpoint` claims numeric RTX 4090 `{r[2]}` "
                            f"for non-measured `{v}` (status={_device_status(c, 'rtx4090')})"
                        )
            if _mac_has_rss(c):
                if idx == 0:
                    if not mac_rows:
                        errors.append(f"{README_REL}: `Pick a checkpoint` missing Mac `{v}`")
                    elif not _approx(
                        _first_float(mac_rows[0][2]), float(c["mac_m4_max"]["peak_rss_gib"])
                    ):
                        errors.append(f"{README_REL}: `Pick a checkpoint` Mac `{v}` RSS mismatch")
            else:
                for r in mac_rows:
                    if _all_floats(r[2]):
                        errors.append(
                            f"{README_REL}: `Pick a checkpoint` claims numeric Mac RSS `{r[2]}` "
                            f"for non-measured `{v}` (status={_device_status(c, 'mac_m4_max')})"
                        )


def _check_readme(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    text = _read_md_surface(root / README_REL, README_REL, metrics, errors)
    if text is None:
        return 0
    for c in metrics["checkpoints"]:
        if c["manifest_prefix"] not in text:
            errors.append(f"{README_REL}: missing manifest prefix `{c['manifest_prefix']}`")
    tables = _parse_md_tables(text)
    _check_pick_tables(tables, metrics["checkpoints"], errors)
    hero_ln = next((ln for ln in text.splitlines() if "hero-banner-light.svg" in ln), None)
    if hero_ln is not None:
        c42 = next((c for c in metrics["checkpoints"] if c["variant"] == "4.2bpw"), None)
        if c42 is not None:
            req_toks = [f"{c42['disk_gib']:.2f} GiB"]
            cmp_d = c42.get("comparison")
            if isinstance(cmp_d, dict) and cmp_d.get("kl_delta_pct") is not None:
                req_toks.append(f"{float(cmp_d['kl_delta_pct']):.2f}%")
            if _rtx_measured(c42):
                req_toks.append(f"{c42['rtx4090']['text512_tps']:.1f} tok/s")
            elif (
                HAS_TPS_RE.search(hero_ln)
                or PEAK_VRAM_RE.search(hero_ln)
                or RTX_VRAM_RE.search(hero_ln)
            ):
                errors.append(
                    f"{README_REL}: hero banner alt text claims numeric RTX 4090 metric "
                    f"for non-measured `4.2bpw` (status={_device_status(c42, 'rtx4090')})"
                )
            for tok in req_toks:
                if tok not in hero_ln:
                    errors.append(f"{README_REL}: hero banner alt text missing `{tok}`")
    if (fid_rows := _find_table(tables, "Rate (measured)")) is None:
        errors.append(f"{README_REL}: missing full fidelity table")
    else:
        by_id = {b["id"]: b for b in metrics["baselines"]}
        era_it = [
            (c, c["measured_bpw"]) for c in (*metrics["checkpoints"], *metrics["sweep_points"])
        ]
        fc = (("disk", "disk_gib"), ("non_ple", "non_ple_gib"), ("kl", "kl"), ("top1", "top1_pct"))
        for item, bpw in [*era_it, *[(by_id[k], None) for k in BASELINES_3]]:
            row = _row_by_prefix(fid_rows, item["name"])
            if row is None or len(row) < 6:
                errors.append(f"{README_REL}: fidelity table missing row `{item['name']}`")
                continue
            specs = [("bpw", bpw), *[(col, item[k]) for col, k in fc]]
            _check_md_cols(README_REL, item["name"], row, specs, errors, 1e-4, True)
    tput_tables = _find_tables(tables, "RTX 4090 decode")
    if not tput_tables:
        errors.append(f"{README_REL}: missing RTX 4090 throughput table")
    else:
        for tput_rows in tput_tables:
            _check_rtx_md_table(README_REL, tput_rows, metrics, errors, True)
    _check_unsupported_md_prose(README_REL, text, metrics["checkpoints"], None, errors)
    return 1


def _expected_hf_card_names(metrics: dict[str, Any]) -> set[str]:
    return {
        f"{c['repo'].split('/')[-1]}.md"
        for c in metrics.get("checkpoints", [])
        if c.get("status", "exported") == "exported" and isinstance(c.get("repo"), str)
    }


def _check_hf_cards(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    cards_dir = root / HF_CARDS_DIR
    if not cards_dir.is_dir():
        errors.append(f"missing required directory `{HF_CARDS_DIR}`")
        return 0
    expected_names = _expected_hf_card_names(metrics)
    actual_paths = sorted(cards_dir.glob("*.md"))
    actual_names = {p.name for p in actual_paths}
    for missing_nm in sorted(expected_names - actual_names):
        errors.append(f"{HF_CARDS_DIR}: missing expected model card `{missing_nm}`")
    for extra_nm in sorted(actual_names - expected_names):
        errors.append(
            f"{HF_CARDS_DIR}: unexpected extra model card `{extra_nm}` not in {METRICS_REL}"
        )
    checked, by_id = 0, {b["id"]: b for b in metrics["baselines"]}
    vc = (("bpw", "measured_bpw"), ("disk", "disk_gib"), ("non_ple", "non_ple_gib"), ("kl", "kl"))
    dom_keys = ("wikitext2", "flores7", "flores_zh")
    for card_path in actual_paths:
        if card_path.name not in expected_names:
            continue
        checked += 1
        rel = str(card_path.relative_to(root))
        text = _read_md_surface(card_path, rel, metrics, errors)
        assert text is not None
        card_ckpt = next(
            (
                c
                for c in metrics["checkpoints"]
                if f"{c['repo'].split('/')[-1]}.md" == card_path.name
            ),
            None,
        )
        tables = _parse_md_tables(text)
        var_tables = _find_tables(tables, "Measured rate")
        if not var_tables:
            errors.append(f"{rel}: missing variant comparison table")
        for idx, var_rows in enumerate(var_tables):
            for c in metrics["checkpoints"]:
                m_rows = _rows_by_prefix(var_rows, c["variant"])
                row = m_rows[0] if m_rows else None
                if row is None or len(row) < 8:
                    if idx == 0:
                        errors.append(f"{rel}: variant table missing `{c['variant']}`")
                    continue
                if _rtx_measured(c):
                    if idx == 0 and not _rtx_cell_ok(row[5], c["rtx4090"]):
                        errors.append(f"{rel}: `{c['variant']}` RTX 4090 cell `{row[5]}` mismatch")
                else:
                    for mr in m_rows:
                        if len(mr) > 5 and (
                            HAS_TPS_RE.search(mr[5]) or MEASURED_GIB_RE.search(mr[5])
                        ):
                            errors.append(
                                f"{rel}: `{c['variant']}` claims numeric RTX 4090 `{mr[5]}` "
                                f"(status={_device_status(c, 'rtx4090')})"
                            )
                if idx == 0:
                    _check_md_cols(rel, c["variant"], row, [(k, c[f]) for k, f in vc], errors, 1e-4)
                if _mac_has_rss(c):
                    if idx == 0 and not _approx(
                        _first_float(row[6]), float(c["mac_m4_max"]["peak_rss_gib"]), tol=1e-4
                    ):
                        errors.append(f"{rel}: `{c['variant']}` mac_rss mismatch")
                else:
                    for mr in m_rows:
                        if len(mr) > 6 and _all_floats(mr[6]):
                            errors.append(
                                f"{rel}: `{c['variant']}` claims numeric Mac RSS `{mr[6]}` "
                                f"(status={_device_status(c, 'mac_m4_max')})"
                            )
                if idx == 0 and row[7] != c["manifest_prefix"]:
                    errors.append(f"{rel}: `{c['variant']}` manifest `{row[7]}` mismatch")
        if (fid_rows := _find_table(tables, "WikiText-2")) is None:
            errors.append(f"{rel}: missing per-domain fidelity table")
        else:
            for item in [*metrics["checkpoints"], *(by_id[k] for k in BASELINES_3)]:
                row = _row_by_prefix(fid_rows, item["name"])
                if row is None or len(row) < 7:
                    errors.append(f"{rel}: fidelity table missing `{item['name']}`")
                    continue
                dom = item.get("domain_kl") or {}
                d_s = [(k, dom.get(k)) for k in dom_keys]
                f_s = [
                    ("disk", item["disk_gib"]),
                    ("kl", item["kl"]),
                    *d_s,
                    ("top1", item["top1_pct"]),
                ]
                _check_md_cols(rel, item["name"], row, f_s, errors)
        tput_tables = _find_tables(tables, "512-token text")
        if not tput_tables:
            errors.append(f"{rel}: missing throughput table")
        else:
            for tput_rows in tput_tables:
                _check_rtx_md_table(rel, tput_rows, metrics, errors)
        _check_unsupported_md_prose(rel, text, metrics["checkpoints"], card_ckpt, errors)
    return checked


def _check_llms_txt(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    text = _read_md_surface(root / LLMS_TXT_REL, LLMS_TXT_REL, metrics, errors)
    if text is None:
        return 0
    all_lines = text.splitlines()
    for c in metrics["checkpoints"]:
        bullets = [ln for ln in all_lines if ln.startswith(f"- {c['name']}")]
        if not bullets:
            errors.append(f"{LLMS_TXT_REL}: missing bullet for `{c['name']}`")
            continue
        toks: list[str] = [
            f"{c['measured_bpw']:.4f} bpw",
            f"{c['disk_gib']:.2f} GiB",
            f"{c['kl']:.6f}",
            c["manifest_prefix"],
        ]
        if isinstance(cmp_d := c.get("comparison"), dict) and cmp_d.get("kl_delta_pct") is not None:
            toks.append(f"{abs(float(cmp_d['kl_delta_pct'])):.2f}%")
        if _rtx_measured(c):
            rtx = c["rtx4090"]
            toks.extend((f"{rtx['text512_tps']:.1f} tok/s", f"{rtx['peak_vram_512_gib']:.2f} GiB"))
        for tok in toks:
            if tok not in bullets[0]:
                errors.append(f"{LLMS_TXT_REL}: `{c['name']}` bullet missing `{tok}`")
        if not _rtx_measured(c):
            name_low = c["name"].lower()
            for ln in all_lines:
                if name_low in ln.lower() and (HAS_TPS_RE.search(ln) or RTX_VRAM_RE.search(ln)):
                    errors.append(
                        f"{LLMS_TXT_REL}: `{c['name']}` claims numeric RTX 4090 throughput/VRAM "
                        f"despite status={_device_status(c, 'rtx4090')}"
                    )
    m4_line = next((ln for ln in all_lines if ln.startswith("- Apple M4 Max")), None)
    if m4_line is None:
        errors.append(f"{LLMS_TXT_REL}: missing Apple M4 Max summary bullet")
    else:
        for r in metrics["m4_max_prior_ratios"][:2]:
            if f"{r['x']:.2f}x" not in m4_line:
                errors.append(f"{LLMS_TXT_REL}: Apple M4 Max bullet missing `{r['x']:.2f}x`")
        for c in metrics["checkpoints"]:
            if (
                _mac_has_rss(c)
                and (tok := f"{c['mac_m4_max']['peak_rss_gib']:.1f} GiB") not in m4_line
            ):
                errors.append(f"{LLMS_TXT_REL}: Apple M4 Max bullet missing `{tok}`")
    return 1


def check_metrics(root: Path) -> tuple[int, list[str]]:
    metrics_path = root / METRICS_REL
    if not metrics_path.is_file():
        return 0, [f"missing canonical metrics file `{METRICS_REL}`"]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    _validate_metrics_structure(metrics, errors)
    fns = (
        _check_presets,
        _check_website_ts,
        _check_readme,
        _check_hf_cards,
        _check_llms_txt,
        _check_webp_assets,
    )
    checked = sum(fn(root, metrics, errors) for fn in fns)
    if checked == 0:
        errors.append("no target public surfaces found to verify against metrics.json")
    return checked, errors


def cmd_check(args: argparse.Namespace) -> int:
    checked, errors = check_metrics(Path(args.repo).resolve())
    for err in errors:
        print(f"  FAIL: {err}", file=sys.stderr)
    if errors:
        print(f"[metrics-check] FAIL: {len(errors)} drift violation(s)", file=sys.stderr)
        return 1
    print(f"[metrics-check] ok: {checked} public surface(s) match {METRICS_REL}")
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    return run_self_test(sys.modules[__name__])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EraLLM published metrics drift checker")
    p.add_argument(
        "--self-test", dest="self_test_flag", action="store_true", help="Run drift self-test"
    )
    sub = p.add_subparsers(dest="cmd")
    p_chk = sub.add_parser("check", help="Verify public surfaces against metrics.json")
    p_chk.add_argument("repo", nargs="?", default=".")
    p_chk.set_defaults(func=cmd_check)
    sub.add_parser("self-test", help="Run drift self-test").set_defaults(func=cmd_self_test)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test_flag:
        return cmd_self_test(args)
    if args.cmd is None:
        return cmd_check(argparse.Namespace(repo="."))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
