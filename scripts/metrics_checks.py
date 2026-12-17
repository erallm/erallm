#!/usr/bin/env python3
"""Cross-surface published metrics drift checker (Python 3.11+ stdlib).

Verifies preset manifest, website data, llms.txt, README, and HuggingFace model
cards against `eval/published/metrics.json`.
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
_TS_WS_RE = re.compile(r"\s+")
_TS_STR_RE = re.compile(
    r'"(?:\\(?:\r\n|[\s\S])|[^"\\\r\n])*"|\'(?:\\(?:\r\n|[\s\S])|[^\'\\\r\n])*\''
)
_TS_REGEX_RE = re.compile(r"/(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\\[\r\n])+/[A-Za-z]*")
_TS_TPL_RE = re.compile(r"(?:\\[\s\S]|[^\\`$]|\$(?!\{))*(`|\$\{|\Z)")
_TS_NUM_RE = re.compile(
    r"0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|"
    r"(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?"
)
_TS_ID_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_TS_PUNCT_RE = re.compile(r"\.\.\.|=>|\+\+|--|.")
_TS_ESC_RE = re.compile(r"\\(?:\r\n|\n|.)")
_TS_RE_KW = re.compile(
    r"^(?:return|case|of|in|typeof|void|delete|throw|new|yield|await|else|do|instanceof|as|satisfies)$"
)
_TS_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\n": "", "\r": ""}
_TS_DIV_PUNCTS = frozenset({")", "]", "++", "--"})
_TS_NO_RE = frozenset({"number", "string", "template", "template_tail", "regex"})
TsToken = tuple[str, str, int, int]
TsObj = dict[str, list[TsToken]]


def _approx(actual: float | None, expected: float | None, tol: float = 1e-6) -> bool:
    if expected is None:
        return actual is None
    return actual is not None and math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol)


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


def _check_presets(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / PRESETS_REL
    if not path.is_file():
        return 0
    by_var = {p["variant"]: p for p in json.loads(path.read_text("utf-8")).get("presets", [])}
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


def _tokenize_ts(text: str, *, include_comments: bool = False) -> list[TsToken]:
    """Single-pass TypeScript lexer for strings, templates, regexes, and comments."""
    tokens: list[TsToken] = []
    tpl_braces: list[int] = []
    prev: TsToken | None = None
    i, n = 0, len(text)
    while i < n:
        if (m := _TS_WS_RE.match(text, i)) is not None:
            i = m.end()
            continue
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] in ("/", "*"):
            if text[i + 1] == "/":
                j = text.find("\n", i + 2)
                kind, end = "line_comment", n if j == -1 else j
            else:
                j = text.find("*/", i + 2)
                kind, end = "block_comment", n if j == -1 else j + 2
            if include_comments:
                tokens.append((kind, text[i:end], i, end))
            i = end
            continue
        can_re = prev is None or (
            bool(_TS_RE_KW.match(prev[1]))
            if prev[0] == "ident"
            else prev[0] not in _TS_NO_RE and not (prev[0] == "punct" and prev[1] in _TS_DIV_PUNCTS)
        )
        if ch == "/" and can_re and (m := _TS_REGEX_RE.match(text, i)) is not None:
            kind, end = "regex", m.end()
        elif ch in ('"', "'") and (m := _TS_STR_RE.match(text, i)) is not None:
            kind, end = "string", m.end()
        elif ch == "`" or (ch == "}" and tpl_braces and tpl_braces[-1] == 0):
            m_tpl = _TS_TPL_RE.match(text, i + 1)
            assert m_tpl is not None
            end = m_tpl.end()
            is_expr, cont = m_tpl.group(1) == "${", ch == "}"
            if is_expr:
                kind = "template_middle" if cont else "template_head"
                if not cont:
                    tpl_braces.append(0)
            else:
                kind = "template_tail" if cont else "template"
                if cont:
                    tpl_braces.pop()
        elif (m := _TS_NUM_RE.match(text, i)) is not None:
            kind, end = "number", m.end()
        elif (m := _TS_ID_RE.match(text, i)) is not None:
            kind, end = "ident", m.end()
        else:
            if tpl_braces and ch in ("{", "}"):
                tpl_braces[-1] += 1 if ch == "{" else -1
            m_p = _TS_PUNCT_RE.match(text, i)
            assert m_p is not None
            kind, end = "punct", m_p.end()
        prev = (kind, text[i:end], i, end)
        tokens.append(prev)
        i = end
    return tokens


def _strip_ts_comments(text: str) -> str:
    """Strip `//` and `/* */` comments while preserving strings, templates, regexes, and newlines."""
    out, last = [], 0
    for kind, val, start, end in _tokenize_ts(text, include_comments=True):
        if kind in ("line_comment", "block_comment"):
            out.append(text[last:start])
            if kind == "block_comment":
                out.append("\n" * val.count("\n") or " ")
            last = end
    out.append(text[last:])
    return "".join(out)


def _tok_delta(t: TsToken) -> int:
    if t[0] == "template_head" or (t[0] == "punct" and t[1] in "{[("):
        return 1
    return -1 if t[0] == "template_tail" or (t[0] == "punct" and t[1] in "}])") else 0


def _match_delim(tokens: Sequence[TsToken], start: int) -> int | None:
    depth = 0
    for idx in range(start, len(tokens)):
        depth += _tok_delta(tokens[idx])
        if depth == 0:
            return idx
    return None


def _ts_block_items(tokens: Sequence[TsToken] | None, open_ch: str) -> list[list[TsToken]] | None:
    if not tokens:
        return None
    s = list(tokens)
    while len(s) >= 2 and s[0][:2] == ("punct", "(") and _match_delim(s, 0) == len(s) - 1:
        s = s[1:-1]
    if not s or s[0][:2] != ("punct", open_ch) or (end := _match_delim(s, 0)) is None:
        return None
    if end + 1 < len(s) and s[end + 1][:2] not in (("ident", "as"), ("ident", "satisfies")):
        return None
    items, cur, depth = [], [], 0
    for tok in s[1:end]:
        if depth == 0 and tok[:2] == ("punct", ","):
            if cur:
                items.append(cur)
                cur = []
            continue
        cur.append(tok)
        depth += _tok_delta(tok)
    if cur:
        items.append(cur)
    return items


def _collect_ts_exports(tokens: Sequence[TsToken]) -> dict[str, list[TsToken]]:
    exports: dict[str, list[TsToken]] = {}
    hdr, stop = (("ident", "export"), ("ident", "const")), (("punct", ";"), ("ident", "export"))
    depth, i, n = 0, 0, len(tokens)
    while i < n:
        is_exp = (
            depth == 0
            and i + 2 < n
            and (tokens[i][:2], tokens[i + 1][:2]) == hdr
            and tokens[i + 2][0] == "ident"
        )
        if not is_exp:
            depth += _tok_delta(tokens[i])
            i += 1
            continue
        name, td, ang = tokens[i + 2][1], 0, 0
        for j in range(i + 3, n):
            t = tokens[j]
            if td == 0 and ang == 0 and t[:2] == ("punct", "="):
                k, vd = j + 1, 0
                while k < n and (vd > 0 or tokens[k][:2] not in stop):
                    vd += _tok_delta(tokens[k])
                    k += 1
                exports.setdefault(name, list(tokens[j + 1 : k]))
                i = k - 1
                break
            if td == 0 and ang == 0 and t[:2] == ("punct", ";"):
                i = j
                break
            td += _tok_delta(t)
            if td == 0 and t[0] == "punct":
                ang += 1 if t[1] == "<" else (-1 if t[1] == ">" and ang > 0 else 0)
        i += 1
    return exports


def _unquote_ts(raw: str) -> str:
    return _TS_ESC_RE.sub(lambda m: _TS_ESCAPES.get(m.group(0)[1], m.group(0)[1]), raw[1:-1])


def _parse_ts_obj(tokens: Sequence[TsToken] | None, errors: list[str], ctx: str) -> TsObj | None:
    if (entries := _ts_block_items(tokens, "{")) is None:
        return None
    props: TsObj = {}
    for entry in entries:
        if entry[0][:2] == ("punct", "..."):
            continue
        key, val = None, entry[2:]
        if len(entry) >= 3 and entry[1][:2] == ("punct", ":"):
            kt = entry[0]
            if kt[0] == "string":
                key = _unquote_ts(kt[1])
            elif kt[0] in ("ident", "number"):
                key = kt[1]
        elif len(entry) == 1 and entry[0][0] == "ident":
            key, val = entry[0][1], entry
        if key is None:
            continue
        if key in props:
            errors.append(f"{WEBSITE_TS_REL}: duplicate property `{key}` in {ctx}")
            continue
        props[key] = val
    return props


def _ts_str(tokens: Sequence[TsToken] | None) -> str | None:
    if not tokens or (len(tokens) > 1 and tokens[1][:2] != ("ident", "as")):
        return None
    return _unquote_ts(tokens[0][1]) if tokens[0][0] in ("string", "template") else None


def _ts_float(tokens: Sequence[TsToken] | None) -> tuple[bool, float | None]:
    if not tokens:
        return False, None
    if tokens[0][:2] == ("ident", "null"):
        return (len(tokens) == 1 or tokens[1][:2] == ("ident", "as")), None
    sign = -1.0 if tokens[0][:2] == ("punct", "-") else 1.0
    idx = 1 if tokens[0][:2] in (("punct", "-"), ("punct", "+")) else 0
    if idx >= len(tokens) or tokens[idx][0] != "number":
        return False, None
    if idx + 1 < len(tokens) and tokens[idx + 1][:2] != ("ident", "as"):
        return False, None
    raw = tokens[idx][1].replace("_", "")
    try:
        num = float(int(raw, 0)) if raw[:2].lower() in ("0x", "0b", "0o") else float(raw)
    except ValueError:
        return False, None
    return True, sign * num


def _check_ts_table(
    objs: Sequence[TsObj],
    key_field: str,
    expected: Sequence[tuple[str, Sequence[tuple[str, float | int | None]]]],
    label: str,
    errors: list[str],
    exp_prefix: str = "",
) -> None:
    rows: dict[str, TsObj] = {}
    for obj in objs:
        if not (key := _ts_str(obj.get(key_field))):
            continue
        if key in rows:
            errors.append(f"{WEBSITE_TS_REL}: duplicate {label} `{key}`")
            continue
        rows[key] = obj
    for key, specs in expected:
        if (obj := rows.get(key)) is None:
            errors.append(f"{WEBSITE_TS_REL}: missing {label} `{key}`")
            continue
        for ts_k, exp in specs:
            ok, actual = _ts_float(obj.get(ts_k))
            if not ok or not _approx(actual, None if exp is None else float(exp)):
                shown = actual if ok else "<missing/invalid>"
                errors.append(
                    f"{WEBSITE_TS_REL}: {label} `{key}`.{ts_k}={shown} != {exp_prefix}{exp}"
                )


def _check_website_ts(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / WEBSITE_TS_REL
    if not path.is_file():
        return 0
    raw_text = path.read_text(encoding="utf-8")
    _check_forbidden(WEBSITE_TS_REL, raw_text, errors)
    exp_map = _collect_ts_exports(_tokenize_ts(raw_text))
    pt = exp_map.get("PARAMS")
    p_ok = bool(pt and pt[0][0] == "number" and (len(pt) == 1 or pt[1][:2] == ("ident", "as")))
    p_raw = pt[0][1].replace("_", "") if p_ok and pt else ""
    if not p_raw.isdigit() or int(p_raw) != int(metrics["total_params"]):
        errors.append(f"{WEBSITE_TS_REL}: PARAMS does not match {metrics['total_params']}")
    es_obj = _parse_ts_obj(exp_map.get("EVALSCOPE"), errors, "EVALSCOPE")
    es, es_i = metrics["evalscope"], _ts_str(es_obj.get("items")) if es_obj else None
    es_v = _ts_str(es_obj.get("version")) if es_obj else None
    es_n = es_i.replace(",", "") if es_i else ""
    if es_v != es["version"] or not es_n.isdigit() or int(es_n) != int(es["items"]):
        errors.append(f"{WEBSITE_TS_REL}: EVALSCOPE mismatch against metrics.json")
    man = _parse_ts_obj(exp_map.get("MANIFESTS"), errors, "MANIFESTS")
    for c in metrics["checkpoints"]:
        if not man or _ts_str(man.get(c["variant"])) != c["manifest_prefix"]:
            errors.append(
                f"{WEBSITE_TS_REL}: MANIFESTS missing `{c['variant']}: {c['manifest_prefix']}`"
            )

    def _objs(toks: Sequence[TsToken] | None, lbl: str) -> list[TsObj] | None:
        elems = _ts_block_items(toks, "[")
        if elems is None:
            return None
        return [o for el in elems if (o := _parse_ts_obj(el, errors, lbl)) is not None]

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
    if (cmp_map := _parse_ts_obj(exp_map.get("comparisons"), errors, "`comparisons` map")) is None:
        errors.append(f"{WEBSITE_TS_REL}: could not locate `comparisons` map")
    else:
        cmp_objs = [
            o
            for k, v in cmp_map.items()
            if (o := _parse_ts_obj(v, errors, f"comparison `{k}`")) is not None
        ]
        cf = (("klDeltaPct", "kl_delta_pct"), ("diskSavedGib", "disk_saved_gib"))
        ci = [*metrics["checkpoints"], *metrics["sweep_points"]]
        cmp_exp = [(it["id"], [(tk, it["comparison"][jk]) for tk, jk in cf]) for it in ci]
        _check_ts_table(cmp_objs, "id", cmp_exp, "comparison", errors)
    if (fit_grps := _arr("fitGroups", "fitGroups")) is not None:
        fit_ent = [e for g in fit_grps for e in (_objs(g.get("entries"), "fitGroups") or ())]
        fit_exp = []
        for c in metrics["checkpoints"]:
            v4k, rss = c["rtx4090"]["peak_vram_4k_gib"], c["mac_m4_max"]["peak_rss_gib"]
            fit_exp.append((c["variant"], (("kl", c["kl"]), ("gpuPeak4k", v4k), ("macRss", rss))))
        _check_ts_table(fit_ent, "rate", fit_exp, "fitGroups", errors)
    if (rtx_objs := _arr("rtx4090Rows", "rtx4090Rows")) is not None:
        ri = [(c["name"], c["rtx4090"]) for c in metrics["checkpoints"]] + [
            (b["rtx4090"]["name"], b["rtx4090"]) for b in metrics["baselines"] if "rtx4090" in b
        ]
        rtx_exp = [(nm, [(tk, rtx[jk]) for tk, jk in RTX_F]) for nm, rtx in ri]
        _check_ts_table(rtx_objs, "name", rtx_exp, "rtx4090Rows", errors)
    if (m4_objs := _arr("m4MaxRatios", "m4MaxRatios")) is not None:
        px = [_ts_float(o.get("x")) for o in m4_objs]
        want = [float(r["x"]) for r in metrics["m4_max_prior_ratios"]]
        if len(px) != len(want) or not all(
            ok and _approx(v, w) for (ok, v), w in zip(px, want, strict=True)
        ):
            errors.append(
                f"{WEBSITE_TS_REL}: m4MaxRatios {[v if ok else None for ok, v in px]} != {want}"
            )
    return 1


def _find_table(
    tables: list[tuple[list[str], list[list[str]]]], needle: str
) -> list[list[str]] | None:
    low = needle.lower()
    return next((rows for hdr, rows in tables if any(low in h.lower() for h in hdr)), None)


def _row_by_prefix(rows: list[list[str]], prefix: str) -> list[str] | None:
    low = prefix.lower()
    return next((r for r in rows if r and r[0].lower().startswith(low)), None)


def _read_md_surface(
    path: Path, rel: str, metrics: dict[str, Any], errors: list[str]
) -> str | None:
    if not path.is_file():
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
        (c["name"], c["rtx4090"], c["mac_m4_max"]["peak_rss_gib"] if mac_rss else None)
        for c in metrics["checkpoints"]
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


def _check_readme(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    text = _read_md_surface(root / README_REL, README_REL, metrics, errors)
    if text is None:
        return 0
    for c in metrics["checkpoints"]:
        if c["manifest_prefix"] not in text:
            errors.append(f"{README_REL}: missing manifest prefix `{c['manifest_prefix']}`")
    tables = _parse_md_tables(text)
    if (pick_rows := _find_table(tables, "Your hardware")) is None:
        errors.append(f"{README_REL}: missing `Pick a checkpoint` table")
    else:
        for c in metrics["checkpoints"]:
            v = c["variant"]
            cand = [r for r in pick_rows if len(r) >= 3 and v in r[1]]
            rtx_r = next((r for r in cand if "rtx 4090" in r[0].lower()), None)
            if rtx_r is None:
                errors.append(f"{README_REL}: `Pick a checkpoint` missing RTX 4090 `{v}` row")
            else:
                cn = _all_floats(rtx_r[1])
                if len(cn) < 2 or not _approx(cn[-1], float(c["disk_gib"])):
                    errors.append(f"{README_REL}: `Pick a checkpoint` RTX `{v}` disk mismatch")
                if not _rtx_cell_ok(rtx_r[2], c["rtx4090"]):
                    errors.append(
                        f"{README_REL}: `Pick a checkpoint` RTX `{v}` speed/VRAM mismatch"
                    )
            mac_r = next((r for r in cand if r[0].lower().startswith("mac")), None)
            if mac_r is None:
                errors.append(f"{README_REL}: `Pick a checkpoint` missing Mac `{v}` row")
            elif not _approx(_first_float(mac_r[2]), float(c["mac_m4_max"]["peak_rss_gib"])):
                errors.append(f"{README_REL}: `Pick a checkpoint` Mac `{v}` RSS mismatch")
    hero_ln = next((ln for ln in text.splitlines() if "hero-banner-light.svg" in ln), None)
    if hero_ln is not None:
        c42 = next(c for c in metrics["checkpoints"] if c["variant"] == "4.2bpw")
        d_s, k_s = f"{c42['disk_gib']:.2f} GiB", f"{c42['comparison']['kl_delta_pct']:.2f}%"
        for tok in (d_s, k_s, f"{c42['rtx4090']['text512_tps']:.1f} tok/s"):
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
    if (tput_rows := _find_table(tables, "RTX 4090 decode")) is None:
        errors.append(f"{README_REL}: missing RTX 4090 throughput table")
    else:
        _check_rtx_md_table(README_REL, tput_rows, metrics, errors, True)
    return 1


def _check_hf_cards(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    cards_dir = root / HF_CARDS_DIR
    if not cards_dir.is_dir():
        return 0
    checked, by_id = 0, {b["id"]: b for b in metrics["baselines"]}
    vc = (("bpw", "measured_bpw"), ("disk", "disk_gib"), ("non_ple", "non_ple_gib"), ("kl", "kl"))
    dom_keys = ("wikitext2", "flores7", "flores_zh")
    for card_path in sorted(cards_dir.glob("*.md")):
        checked += 1
        rel = str(card_path.relative_to(root))
        text = _read_md_surface(card_path, rel, metrics, errors)
        assert text is not None
        tables = _parse_md_tables(text)
        if (var_rows := _find_table(tables, "Measured rate")) is None:
            errors.append(f"{rel}: missing variant comparison table")
        else:
            for c in metrics["checkpoints"]:
                row = _row_by_prefix(var_rows, c["variant"])
                if row is None or len(row) < 8:
                    errors.append(f"{rel}: variant table missing `{c['variant']}`")
                    continue
                if not _rtx_cell_ok(row[5], c["rtx4090"]):
                    errors.append(f"{rel}: `{c['variant']}` RTX 4090 cell `{row[5]}` mismatch")
                v_specs = [(col, c[k]) for col, k in vc]
                _check_md_cols(rel, c["variant"], row, v_specs, errors, 1e-4)
                got_rss, rss = _first_float(row[6]), float(c["mac_m4_max"]["peak_rss_gib"])
                if not _approx(got_rss, rss, tol=1e-4):
                    errors.append(f"{rel}: `{c['variant']}` mac_rss={got_rss} != {rss}")
                if row[7] != c["manifest_prefix"]:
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
        if (tput_rows := _find_table(tables, "512-token text")) is None:
            errors.append(f"{rel}: missing throughput table")
        else:
            _check_rtx_md_table(rel, tput_rows, metrics, errors)
    return checked


def _check_llms_txt(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    text = _read_md_surface(root / LLMS_TXT_REL, LLMS_TXT_REL, metrics, errors)
    if text is None:
        return 0
    for c in metrics["checkpoints"]:
        line = next((ln for ln in text.splitlines() if ln.startswith(f"- {c['name']}")), None)
        if line is None:
            errors.append(f"{LLMS_TXT_REL}: missing bullet for `{c['name']}`")
            continue
        rtx, dk = c["rtx4090"], abs(c["comparison"]["kl_delta_pct"])
        a = (
            f"{c['measured_bpw']:.4f} bpw",
            f"{c['disk_gib']:.2f} GiB",
            f"{c['kl']:.6f}",
            f"{dk:.2f}%",
        )
        b = (
            f"{rtx['text512_tps']:.1f} tok/s",
            f"{rtx['peak_vram_512_gib']:.2f} GiB",
            c["manifest_prefix"],
        )
        for tok in (*a, *b):
            if tok not in line:
                errors.append(f"{LLMS_TXT_REL}: `{c['name']}` bullet missing `{tok}`")
    m4_line = next((ln for ln in text.splitlines() if "Apple M4 Max" in ln), None)
    if m4_line is None:
        errors.append(f"{LLMS_TXT_REL}: missing Apple M4 Max summary bullet")
    else:
        for r in metrics["m4_max_prior_ratios"][:2]:
            if f"{r['x']:.2f}x" not in m4_line:
                errors.append(f"{LLMS_TXT_REL}: Apple M4 Max bullet missing `{r['x']:.2f}x`")
        for c in metrics["checkpoints"]:
            if (tok := f"{c['mac_m4_max']['peak_rss_gib']:.1f} GiB") not in m4_line:
                errors.append(f"{LLMS_TXT_REL}: Apple M4 Max bullet missing `{tok}`")
    return 1


def check_metrics(root: Path) -> tuple[int, list[str]]:
    metrics_path = root / METRICS_REL
    if not metrics_path.is_file():
        return 0, [f"missing canonical metrics file `{METRICS_REL}`"]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    fns = (_check_presets, _check_website_ts, _check_readme, _check_hf_cards, _check_llms_txt)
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
    repo = Path(__file__).resolve().parent.parent
    base = (METRICS_REL, PRESETS_REL, WEBSITE_TS_REL, LLMS_TXT_REL, README_REL)
    cards = [str(p.relative_to(repo)) for p in sorted((repo / HF_CARDS_DIR).glob("*.md"))]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for rel in (*base, *cards):
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((repo / rel).read_text(encoding="utf-8"), encoding="utf-8")
        assert check_metrics(root)[1] == [], f"clean copy failed: {check_metrics(root)[1]}"
        mutations = (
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
        )
        for rel, old, new in mutations:
            target = root / rel
            orig = target.read_text(encoding="utf-8")
            assert old in orig, f"fixture {rel} missing `{old}`"
            target.write_text(orig.replace(old, new, 1), encoding="utf-8")
            _, errs = check_metrics(root)
            target.write_text(orig, encoding="utf-8")
            assert errs, f"expected drift failure for {rel} ({old} -> {new})"
        ts_path = root / WEBSITE_TS_REL
        ts_orig = ts_path.read_text(encoding="utf-8")
        re_line = r"const RE = /https?:\/\//; const x = 1;"
        assert _strip_ts_comments(re_line) == re_line, "regex literal truncated by comment stripper"
        re_cls = r"const RE2 = /https?:[/][/][^/]+/g; const y = a / b; // drop"
        assert _strip_ts_comments(re_cls) == r"const RE2 = /https?:[/][/][^/]+/g; const y = a / b; "
        e33 = next(ln for ln in ts_orig.splitlines() if 'id: "e33"' in ln and "disk:" in ln)
        e33_bad = e33.replace("disk: 21.7", "disk: 999", 1)
        e33_tpl = e33.replace('short: "3.3bpw",', 'short: "3.3bpw", label: `Era ${PARAMS}`,', 1)
        e33_str = e33_bad.replace('name: "EraLLM 3.3bpw",', 'name: "disk: 21.7,",', 1)
        e33_dup_k = e33.replace("disk: 21.7,", "disk: 21.7, disk: 999,", 1)
        e33_nest = e33_bad.replace('short: "3.3bpw",', 'meta: { disk: 21.7 }, short: "3.3bpw",', 1)
        p_ln = "export const PARAMS = 56_376_690_595;"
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
            ("template interp dup", e33, f"{e33}\n{e33_tpl}", ("duplicate point `e33`",)),
            ("string field mask", e33, e33_str, (e33_err,)),
            ("string + comment mask", e33, f"{e33_str}\n  // {e33.strip()}", (e33_err,)),
            ("nested obj mask", e33, e33_nest, (e33_err,)),
            ("dup object key", e33, e33_dup_k, ("duplicate property `disk`",)),
            ("regex same-line code", p_ln, rf"const RE = /https?:\/\//; {p_ln}", ()),
            ("fitGroups dup", fit_33, fit_dup, ("duplicate fitGroups `3.3bpw`",)),
            ("string comment tokens", 'name: "EraLLM 3.3bpw"', str_tok, ()),
            ("null gpu drift", "gpu: null", "gpu: 12.5", (gpu_err,)),
            ("m4MaxRatios order", f"{m4_a}\n{m4_b}", f"{m4_b}\n{m4_a}", ("m4MaxRatios",)),
        )
        for label, old, new, expected in ts_cases:
            assert old in ts_orig and old != new, f"TS self-test `{label}` invalid replacement"
            ts_path.write_text(ts_orig.replace(old, new, 1), encoding="utf-8")
            try:
                _, errs = check_metrics(root)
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
    p = argparse.ArgumentParser(description="EraLLM published metrics drift checker")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_chk = sub.add_parser("check", help="Verify public surfaces against metrics.json")
    p_chk.add_argument("repo", nargs="?", default=".")
    p_chk.set_defaults(func=cmd_check)
    sub.add_parser("self-test", help="Run drift self-test").set_defaults(func=cmd_self_test)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
