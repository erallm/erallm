"""Markdown and text surface checks for `scripts/metrics_checks.py`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _metrics_schema import (
    METRICS_REL,
    _approx,
    _device_status,
    _mac_has_rss,
    _rtx_measured,
    _schema_version,
)

LLMS_TXT_REL = "website/public/llms.txt"
README_REL = "README.md"
HF_CARDS_DIR = "docs/hf_model_cards"
BASELINES_V1 = ("udq4", "q4km", "x417")
RTX_F_V1 = (
    ("text512", "text512_tps"),
    ("code512", "code512_tps"),
    ("text4k", "text4k_tps"),
    ("vram", "peak_vram_512_gib"),
)
RTX_F_V2 = (
    ("prefill512", "prefill_tps"),
    ("prefill4k", "prefill_4k_tps"),
    ("text512", "text512_tps"),
    ("code512", "code512_tps"),
    ("text4k", "text4k_tps"),
    ("vram", "peak_vram_512_gib"),
)
FORBIDDEN_STALE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale 3,639 EvalScope item count", re.compile(r"\b3,639\s+items?\b", re.IGNORECASE)),
)
FORBIDDEN_STALE_V2_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale v1 parameter count (56,412,533,968)", re.compile(r"\b56,412,533,968\b")),
    (
        "stale v1 RTX 4090 throughput (216.2/213.8/214.0/2,802/2,519)",
        re.compile(
            r"\b(?:216\.2|213\.8|214\.0|2,802|2,519)\s*(?:tok(?:en)?s?/s|t/s)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stale v1 RTX 4090 VRAM (15.16/15.72/16.06/18.62/19.01/19.34 GiB)",
        re.compile(r"\b(?:15\.16|15\.72|16\.06|18\.62|19\.01|19\.34)\s*GiB\b", re.IGNORECASE),
    ),
    (
        "stale v1 fidelity claim (0.079905 / -12.01% / -5.38%)",
        re.compile(r"\b0\.079905\b|[-\u2212]12\.01%|[-\u2212]5\.38%"),
    ),
)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
HAS_TPS_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:tok(?:en)?s?/s|t/s)\b", re.IGNORECASE)
RTX_VRAM_RE = re.compile(
    r"rtx\s*4090[^.;,\n]*(?<![><=\d.])\d+(?:\.\d+)?\s*GiB(?!\s*(?:peak\s+)?RSS\b)"
    r"|(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\s+(?:peak\s+)?VRAM\b",
    re.IGNORECASE,
)
CAP_LIMIT_RE = re.compile(
    r"\b(?:exceeds?|over|single)\s+[><=]*\d+(?:\.\d+)?\s*(?:GiB|GB)\s+(?:GPU\s+)?VRAM\b",
    re.IGNORECASE,
)


def _has_rtx_vram_claim(text: str) -> bool:
    return RTX_VRAM_RE.search(CAP_LIMIT_RE.sub("", text)) is not None


PEAK_VRAM_RE = re.compile(
    r"(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\s+peak(?:\s+VRAM)?(?!\s*RSS\b)"
    r"|\bpeak\s+VRAM\s*(?:of|:)?\s*(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\b",
    re.IGNORECASE,
)
MEASURED_GIB_RE = re.compile(r"(?<![><=\d.])\d+(?:\.\d+)?\s*GiB\b", re.IGNORECASE)
MEASURED_NUM_RE = re.compile(r"(?<![><=\d.])\d+(?:\.\d+)?")


def _clean_cell(cell: str) -> str:
    s = MD_LINK_RE.sub(r"\1", cell).replace("**", "").replace("`", "").replace("\u2212", "-")
    return " ".join(s.split())


def _all_floats(cell: str) -> list[float]:
    return [float(m.group(0)) for m in NUM_RE.finditer(_clean_cell(cell))]


def _first_float(cell: str) -> float | None:
    return nums[0] if (nums := _all_floats(cell)) else None


def _has_measured_num(cell: str) -> bool:
    return MEASURED_NUM_RE.search(_clean_cell(cell)) is not None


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


def _check_forbidden(rel: str, text: str, errors: list[str], sv: int = 2) -> None:
    pats = FORBIDDEN_STALE_PATTERNS + (FORBIDDEN_STALE_V2_PATTERNS if sv >= 2 else ())
    for label, pat in pats:
        if pat.search(text):
            errors.append(f"{rel}: contains {label}")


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
    measured_toks = tuple(
        tok for c in ckpts if _rtx_measured(c) for tok in (c["name"].lower(), c["variant"].lower())
    )
    for ln in text.splitlines():
        if ln.lstrip().startswith("|"):
            continue
        for cl in re.split(r"\.\s+(?=[A-Z])", ln):
            cl_low = cl.lower()
            for c in unsup:
                about = c["name"].lower() in cl_low or c["variant"].lower() in cl_low
                if card_ckpt is c and (
                    "this repo" in cl_low
                    or "card-hero-" in cl_low
                    or not any(tok in cl_low for tok in measured_toks)
                ):
                    about = True
                if about and (
                    HAS_TPS_RE.search(cl) or PEAK_VRAM_RE.search(cl) or _has_rtx_vram_claim(cl)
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
    _check_forbidden(rel, text, errors, sv=_schema_version(metrics))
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
    sv = _schema_version(metrics)
    rtx_fields = RTX_F_V2 if sv >= 2 else RTX_F_V1
    n_rtx = len(rtx_fields)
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
    bases = [
        (b["rtx4090"]["name"], b["rtx4090"], None)
        for b in ([by_id[k] for k in ("x417", "udq4") if k in by_id] if sv < 2 else [])
        if "rtx4090" in b
    ]
    for name, rtx, rss in [*ckpts, *bases]:
        row = _row_by_prefix(rows, name)
        min_cols = 1 + n_rtx + (1 if rss is not None else 0)
        if row is None or len(row) < min_cols:
            errors.append(f"{rel}: throughput table missing `{name}`")
            continue
        specs: list[tuple[str, float | int | None]] = [(c, rtx.get(k)) for c, k in rtx_fields]
        if rss is not None:
            specs.append(("mac_rss", rss))
        _check_md_cols(rel, name, row, specs, errors)
    for c in metrics["checkpoints"]:
        for row in _rows_by_prefix(rows, c["name"]):
            if not _rtx_measured(c):
                for cell in row[1 : 1 + n_rtx]:
                    if HAS_TPS_RE.search(cell) or _has_measured_num(cell):
                        errors.append(
                            f"{rel}: throughput table claims numeric RTX 4090 metric `{cell}` "
                            f"for non-measured `{c['name']}` (status={_device_status(c, 'rtx4090')})"
                        )
                        break
            rss_col = 1 + n_rtx
            if (
                mac_rss
                and not _mac_has_rss(c)
                and len(row) > rss_col
                and _has_measured_num(row[rss_col])
            ):
                errors.append(
                    f"{rel}: throughput table claims numeric Mac RSS `{row[rss_col]}` "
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
            rtx_rows = [r for r in cand if "rtx 4090" in r[0].lower() or "gpu" in r[0].lower()]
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
                    if _has_measured_num(r[2]):
                        errors.append(
                            f"{README_REL}: `Pick a checkpoint` claims numeric Mac RSS `{r[2]}` "
                            f"for non-measured `{v}` (status={_device_status(c, 'mac_m4_max')})"
                        )


def _check_readme(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    text = _read_md_surface(root / README_REL, README_REL, metrics, errors)
    if text is None:
        return 0
    sv = _schema_version(metrics)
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
                fmt = ".1f" if sv >= 2 else ".2f"
                req_toks.append(f"{float(cmp_d['kl_delta_pct']):{fmt}}%")
            if _rtx_measured(c42):
                req_toks.append(f"{c42['rtx4090']['text512_tps']:.1f} tok/s")
            elif (
                HAS_TPS_RE.search(hero_ln)
                or PEAK_VRAM_RE.search(hero_ln)
                or _has_rtx_vram_claim(hero_ln)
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
        if sv >= 2:
            fc = (
                ("disk", "disk_gib"),
                ("non_ple", "non_ple_gib"),
                ("kl", "kl"),
                ("chat_macro_kl", "chat_macro_kl"),
            )
            base_it = [(b, None) for b in metrics["baselines"]]
        else:
            fc = (
                ("disk", "disk_gib"),
                ("non_ple", "non_ple_gib"),
                ("kl", "kl"),
                ("top1", "top1_pct"),
            )
            base_it = [(by_id[k], None) for k in BASELINES_V1]
        for item, bpw in [*era_it, *base_it]:
            row = _row_by_prefix(fid_rows, item["name"])
            if row is None or len(row) < 6:
                errors.append(f"{README_REL}: fidelity table missing row `{item['name']}`")
                continue
            specs = [("bpw", bpw), *[(col, item.get(k)) for col, k in fc]]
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


def _check_hf_card_v2(
    rel: str,
    tables: list[tuple[list[str], list[list[str]]]],
    metrics: dict[str, Any],
    card_ckpt: dict[str, Any] | None,
    errors: list[str],
) -> None:
    by_id = {b["id"]: b for b in metrics["baselines"]}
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
            if idx == 0:
                _check_md_cols(
                    rel,
                    c["variant"],
                    row,
                    (("bpw", c["measured_bpw"]), ("disk", c["disk_gib"])),
                    errors,
                    1e-4,
                )
                ple_nums = _all_floats(row[3])
                if (
                    len(ple_nums) < 2
                    or not _approx(ple_nums[0], float(c["non_ple_gib"]), tol=1e-4)
                    or not _approx(ple_nums[1], float(c["ple_gib"]), tol=1e-4)
                ):
                    errors.append(f"{rel}: `{c['variant']}` non-PLE + PLE cell `{row[3]}` mismatch")
                if not _approx(_first_float(row[4]), float(c["kl"]), tol=1e-6):
                    errors.append(f"{rel}: `{c['variant']}` Public KL `{row[4]}` != {c['kl']}")
                if not _approx(_first_float(row[5]), float(c["chat_macro_kl"]), tol=1e-6):
                    errors.append(
                        f"{rel}: `{c['variant']}` Chat macro KL `{row[5]}` != {c['chat_macro_kl']}"
                    )
                if row[7] != c["manifest_prefix"]:
                    errors.append(f"{rel}: `{c['variant']}` manifest `{row[7]}` mismatch")
            if _rtx_measured(c):
                if idx == 0 and not _rtx_cell_ok(row[6], c["rtx4090"]):
                    errors.append(f"{rel}: `{c['variant']}` RTX 4090 cell `{row[6]}` mismatch")
            else:
                for mr in m_rows:
                    if len(mr) > 6 and (HAS_TPS_RE.search(mr[6]) or MEASURED_GIB_RE.search(mr[6])):
                        errors.append(
                            f"{rel}: `{c['variant']}` claims numeric RTX 4090 `{mr[6]}` "
                            f"(status={_device_status(c, 'rtx4090')})"
                        )
    fid_cands = [
        rows
        for hdr, rows in tables
        if any("public 530k kl" in h.lower() for h in hdr)
        and not any("measured rate" in h.lower() for h in hdr)
    ]
    if not fid_cands:
        errors.append(f"{rel}: missing full-vocab fidelity table")
    else:
        fid_rows = fid_cands[0]
        req_base_ids: list[str] = []
        if card_ckpt and isinstance(cmp_d := card_ckpt.get("comparison"), dict):
            if isinstance(v := cmp_d.get("versus"), str) and v in by_id:
                req_base_ids.append(v)
            if (
                isinstance(sec := cmp_d.get("secondary"), dict)
                and isinstance(sv2 := sec.get("versus"), str)
                and sv2 in by_id
            ):
                req_base_ids.append(sv2)
        for item in [*metrics["checkpoints"], *(by_id[k] for k in req_base_ids)]:
            row = _row_by_prefix(fid_rows, item["name"])
            if row is None or len(row) < 4:
                errors.append(f"{rel}: fidelity table missing `{item['name']}`")
                continue
            specs = (
                ("disk", item["disk_gib"]),
                ("kl", item["kl"]),
                ("chat_macro_kl", item["chat_macro_kl"]),
            )
            _check_md_cols(rel, item["name"], row, specs, errors, tol=1e-4)
        for b in metrics["baselines"]:
            if b["id"] in req_base_ids:
                continue
            if (row := _row_by_prefix(fid_rows, b["name"])) is not None and len(row) >= 4:
                specs = (
                    ("disk", b["disk_gib"]),
                    ("kl", b["kl"]),
                    ("chat_macro_kl", b["chat_macro_kl"]),
                )
                _check_md_cols(rel, b["name"], row, specs, errors, tol=1e-4)
    tput_tables = _find_tables(tables, "Prefill 512 (tok/s)")
    if card_ckpt is not None and _rtx_measured(card_ckpt) and not tput_tables:
        errors.append(f"{rel}: missing Native CUDA throughput table")
    for tput_rows in tput_tables:
        _check_rtx_md_table(rel, tput_rows, metrics, errors)
        for c in metrics["checkpoints"]:
            if not _rtx_measured(c):
                continue
            row = _row_by_prefix(tput_rows, c["name"])
            if row is not None and len(row) >= 8:
                got4k = _first_float(row[7])
                exp4k = float(c["rtx4090"]["peak_vram_4k_gib"])
                if not _approx(got4k, exp4k):
                    errors.append(f"{rel}: `{c['name']}` peak_vram_4k={got4k} != {exp4k}")


def _check_hf_cards(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    cards_dir = root / HF_CARDS_DIR
    if not cards_dir.is_dir():
        errors.append(f"missing required directory `{HF_CARDS_DIR}`")
        return 0
    sv = _schema_version(metrics)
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
        if sv >= 2:
            _check_hf_card_v2(rel, tables, metrics, card_ckpt, errors)
            _check_unsupported_md_prose(rel, text, metrics["checkpoints"], card_ckpt, errors)
            continue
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
                        if len(mr) > 6 and _has_measured_num(mr[6]):
                            errors.append(
                                f"{rel}: `{c['variant']}` claims numeric Mac RSS `{mr[6]}` "
                                f"(status={_device_status(c, 'mac_m4_max')})"
                            )
                if idx == 0 and row[7] != c["manifest_prefix"]:
                    errors.append(f"{rel}: `{c['variant']}` manifest `{row[7]}` mismatch")
        if (fid_rows := _find_table(tables, "WikiText-2")) is None:
            errors.append(f"{rel}: missing per-domain fidelity table")
        else:
            for item in [*metrics["checkpoints"], *(by_id[k] for k in BASELINES_V1)]:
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
    sv = _schema_version(metrics)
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
        if sv >= 2:
            toks.append(f"{c['chat_macro_kl']:.6f}")
        if isinstance(cmp_d := c.get("comparison"), dict) and cmp_d.get("kl_delta_pct") is not None:
            fmt = ".1f" if sv >= 2 else ".2f"
            toks.append(f"{abs(float(cmp_d['kl_delta_pct'])):{fmt}}%")
        if _rtx_measured(c):
            rtx = c["rtx4090"]
            toks.extend((f"{rtx['text512_tps']:.1f} tok/s", f"{rtx['peak_vram_512_gib']:.2f} GiB"))
        for tok in toks:
            if tok not in bullets[0]:
                errors.append(f"{LLMS_TXT_REL}: `{c['name']}` bullet missing `{tok}`")
        if not _rtx_measured(c):
            name_low = c["name"].lower()
            for ln in all_lines:
                if name_low in ln.lower() and (HAS_TPS_RE.search(ln) or _has_rtx_vram_claim(ln)):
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
