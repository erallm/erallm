#!/usr/bin/env python3
"""Cross-surface published metrics drift checker (Python 3.11+ stdlib).

Verifies checkpoint lock, preset manifest, website data, llms.txt, README, and
HuggingFace model cards against `eval/published/metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _metrics_markdown import (
    HF_CARDS_DIR as HF_CARDS_DIR,
)
from _metrics_markdown import (
    LLMS_TXT_REL as LLMS_TXT_REL,
)
from _metrics_markdown import (
    README_REL as README_REL,
)
from _metrics_markdown import (
    RTX_F_V1,
    RTX_F_V2,
    _check_forbidden,
    _check_hf_cards,
    _check_llms_txt,
    _check_readme,
)
from _metrics_schema import (
    CHECKPOINTS_REL as CHECKPOINTS_REL,
)
from _metrics_schema import (
    DEVICE_STATUSES as DEVICE_STATUSES,
)
from _metrics_schema import (
    LEGACY_V1_METRICS_REL as LEGACY_V1_METRICS_REL,
)
from _metrics_schema import (
    METRICS_REL,
    _approx,
    _check_checkpoints_lock,
    _check_presets,
    _check_webp_assets,
    _mac_has_rss,
    _rtx_measured,
    _schema_version,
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
FIGURES_HTML_REL = "website/og-src/figures.html"
OG_HTML_REL = "website/og-src/og.html"
README_HERO_SVGS: tuple[str, ...] = (
    "docs/assets/readme/hero-banner-light.svg",
    "docs/assets/readme/hero-banner-dark.svg",
)
README_ARCH_SVGS: tuple[str, ...] = (
    "docs/assets/readme/architecture-flow-light.svg",
    "docs/assets/readme/architecture-flow-dark.svg",
)
VISUAL_SOURCE_RELS: tuple[str, ...] = (
    FIGURES_HTML_REL,
    OG_HTML_REL,
    *README_HERO_SVGS,
    *README_ARCH_SVGS,
)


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
    sv = _schema_version(metrics)
    raw_text = path.read_text(encoding="utf-8")
    _check_forbidden(WEBSITE_TS_REL, raw_text, errors, sv=sv)
    exp_map = collect_ts_exports(tokenize_ts(raw_text))
    if ts_int(exp_map.get("PARAMS")) != int(metrics["total_params"]):
        errors.append(f"{WEBSITE_TS_REL}: PARAMS does not match {metrics['total_params']}")
    if sv >= 2 and ts_str(exp_map.get("METRICS_DATE")) != metrics.get("metrics_date"):
        errors.append(
            f"{WEBSITE_TS_REL}: METRICS_DATE `{ts_str(exp_map.get('METRICS_DATE'))}` "
            f"!= {metrics.get('metrics_date')}"
        )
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
    pt_f = (
        (("disk", "disk_gib"), ("gpu", "non_ple_gib"), ("kl", "kl"), ("chatKl", "chat_macro_kl"))
        if sv >= 2
        else (("disk", "disk_gib"), ("gpu", "non_ple_gib"), ("kl", "kl"), ("top1", "top1_pct"))
    )
    all_pts = [*metrics["checkpoints"], *metrics["sweep_points"], *metrics["baselines"]]
    pt_exp = [(p["id"], [(tk, p.get(jk)) for tk, jk in pt_f]) for p in all_pts]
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
        cf = (
            (
                ("klDeltaPct", "kl_delta_pct"),
                ("chatDeltaPct", "chat_delta_pct"),
                ("diskSavedGib", "disk_saved_gib"),
            )
            if sv >= 2
            else (("klDeltaPct", "kl_delta_pct"), ("diskSavedGib", "disk_saved_gib"))
        )
        ci = [*metrics["checkpoints"], *metrics["sweep_points"]]
        cmp_exp = [(it["id"], [(tk, it["comparison"].get(jk)) for tk, jk in cf]) for it in ci]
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
            rss = c["mac_m4_max"].get("peak_rss_gib") if _mac_has_rss(c) else None
            v4k = c["rtx4090"].get("peak_vram_4k_gib") if _rtx_measured(c) else None
            fit_exp.append((c["variant"], (("kl", c["kl"]), ("gpuPeak4k", v4k), ("macRss", rss))))
        _check_ts_table(fit_ent, "rate", fit_exp, "fitGroups", errors)
    if (rtx_objs := _arr("rtx4090Rows", "rtx4090Rows")) is not None:
        rtx_fields = RTX_F_V2 if sv >= 2 else RTX_F_V1
        ri = [(c["name"], c["rtx4090"]) for c in metrics["checkpoints"] if _rtx_measured(c)] + [
            (b["rtx4090"]["name"], b["rtx4090"]) for b in metrics["baselines"] if "rtx4090" in b
        ]
        rtx_exp = [(nm, [(tk, rtx.get(jk)) for tk, jk in rtx_fields]) for nm, rtx in ri]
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


def _extract_js_const_obj(script_text: str, name: str, rel: str, errors: list[str]) -> TsObj | None:
    toks = tokenize_ts(script_text)
    for i in range(len(toks) - 3):
        if (
            toks[i][:2] == ("ident", "const")
            and toks[i + 1][:2] == ("ident", name)
            and toks[i + 2][:2] == ("punct", "=")
            and toks[i + 3][:2] == ("punct", "{")
        ):
            depth, j = 1, i + 4
            while j < len(toks) and depth > 0:
                if toks[j][:2] == ("punct", "{"):
                    depth += 1
                elif toks[j][:2] == ("punct", "}"):
                    depth -= 1
                j += 1
            if depth != 0:
                errors.append(f"{rel}: unterminated `const {name}` object")
                return None
            return parse_ts_obj(toks[i + 3 : j], errors, f"const {name}", rel)
    errors.append(f"{rel}: missing `const {name} = {{...}}`")
    return None


def _check_figures_html(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    path = root / FIGURES_HTML_REL
    if not path.is_file():
        errors.append(f"missing required figure source `{FIGURES_HTML_REL}`")
        return 0
    text = path.read_text(encoding="utf-8")
    _check_forbidden(FIGURES_HTML_REL, text, errors, sv=_schema_version(metrics))
    if metrics["metrics_date"] not in text:
        errors.append(f"{FIGURES_HTML_REL}: missing metrics_date `{metrics['metrics_date']}`")
    if "<script>" not in text or "</script>" not in text:
        errors.append(f"{FIGURES_HTML_REL}: missing `<script>` data block")
        return 1
    script_txt = text.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    p_map = _extract_js_const_obj(script_txt, "P", FIGURES_HTML_REL, errors)
    if p_map is not None:
        all_items = [*metrics["checkpoints"], *metrics["baselines"]]
        exp_ids = {it["id"] for it in all_items}
        for extra in sorted(set(p_map) - exp_ids):
            errors.append(f"{FIGURES_HTML_REL}: unexpected extra `P.{extra}`")
        for it in all_items:
            raw_toks = p_map.get(it["id"])
            if raw_toks is None:
                errors.append(f"{FIGURES_HTML_REL}: missing `P.{it['id']}`")
                continue
            obj = parse_ts_obj(raw_toks, errors, f"P.{it['id']}", FIGURES_HTML_REL)
            if obj is None:
                continue
            specs: list[tuple[str, float | None]] = [
                ("disk", float(it["disk_gib"])),
                ("kl", float(it["kl"])),
                ("chat", float(it["chat_macro_kl"])),
                ("nonple", None if it.get("non_ple_gib") is None else float(it["non_ple_gib"])),
            ]
            if it.get("ple_gib") is not None:
                specs.append(("ple", float(it["ple_gib"])))
            for js_k, exp in specs:
                ok, got = ts_float(obj.get(js_k))
                if not ok or not _approx(got, exp):
                    errors.append(
                        f"{FIGURES_HTML_REL}: P.{it['id']}.{js_k}={got if ok else '<invalid>'} != {exp}"
                    )
    rtx_map = _extract_js_const_obj(script_txt, "RTX", FIGURES_HTML_REL, errors)
    if rtx_map is not None:
        measured = [c for c in metrics["checkpoints"] if _rtx_measured(c)]
        exp_ids = {c["id"] for c in measured}
        for extra in sorted(set(rtx_map) - exp_ids):
            errors.append(f"{FIGURES_HTML_REL}: unexpected non-measured `RTX.{extra}`")
        rtx_pairs = (
            ("pre512", "prefill_tps"),
            ("pre4k", "prefill_4k_tps"),
            ("text512", "text512_tps"),
            ("code512", "code512_tps"),
            ("text4k", "text4k_tps"),
            ("vram512", "peak_vram_512_gib"),
            ("vram4k", "peak_vram_4k_gib"),
        )
        for c in measured:
            raw_toks = rtx_map.get(c["id"])
            if raw_toks is None:
                errors.append(f"{FIGURES_HTML_REL}: missing `RTX.{c['id']}`")
                continue
            obj = parse_ts_obj(raw_toks, errors, f"RTX.{c['id']}", FIGURES_HTML_REL)
            if obj is None:
                continue
            for js_k, m_k in rtx_pairs:
                ok, got = ts_float(obj.get(js_k))
                exp = float(c["rtx4090"][m_k])
                if not ok or not _approx(got, exp):
                    errors.append(
                        f"{FIGURES_HTML_REL}: RTX.{c['id']}.{js_k}={got if ok else '<invalid>'} != {exp}"
                    )
    body_idx = script_txt.find("function speed()")
    if body_idx == -1:
        errors.append(f"{FIGURES_HTML_REL}: missing `function speed()`")
    else:
        end_idx = script_txt.find("function footprint()", body_idx)
        speed_txt = script_txt[body_idx:] if end_idx == -1 else script_txt[body_idx:end_idx]
        m_stats = re.search(r"const\s+stats\s*=\s*\[(?P<val>.*?)\];", speed_txt, re.DOTALL)
        m_h1 = re.search(r"\bh1\s*:\s*(?P<val>[^,\n]+)", speed_txt)
        if m_stats is None:
            errors.append(f"{FIGURES_HTML_REL}: `speed()` missing `const stats = [...]`")
        else:
            st_val = m_stats.group("val")
            for c in metrics["checkpoints"]:
                if _rtx_measured(c) and f"RTX.{c['id']}.text512" not in st_val:
                    errors.append(
                        f"{FIGURES_HTML_REL}: `speed()` stats must derive from `RTX.{c['id']}.text512`"
                    )
            if re.search(
                r"""\[\s*['"`]\d+(?:\.\d+)?k?['"`]\s*,\s*['"`]\s*tok/s['"`]""",
                st_val,
                re.IGNORECASE,
            ):
                errors.append(
                    f"{FIGURES_HTML_REL}: hardcoded numeric stat-strip literal in `speed()` (derive from `RTX`)"
                )
        if m_h1 is None:
            errors.append(f"{FIGURES_HTML_REL}: `speed()` missing `h1:` headline")
        else:
            h1_val = m_h1.group("val")
            for c in metrics["checkpoints"]:
                if _rtx_measured(c) and f"RTX.{c['id']}.text512" not in h1_val:
                    errors.append(
                        f"{FIGURES_HTML_REL}: `speed()` h1 must derive from `RTX.{c['id']}.text512`"
                    )
            if re.search(r"\b\d+\.\d+\b", re.sub(r"\$\{[^}]*\}", "", h1_val)):
                errors.append(
                    f"{FIGURES_HTML_REL}: hardcoded decimal value in `speed()` h1 (derive from `RTX`)"
                )
        if re.search(
            r"""['"`][^'"`]*\b\d+(?:\.\d+)?\s*(?:tok/s|t/s)\b""",
            speed_txt,
            re.IGNORECASE,
        ):
            errors.append(
                f"{FIGURES_HTML_REL}: hardcoded numeric tok/s literal in `speed()` (derive from `RTX`)"
            )
    return 1


def _check_visual_sources(root: Path, metrics: dict[str, Any], errors: list[str]) -> int:
    sv = _schema_version(metrics)
    if sv < 2:
        return 0
    checked = _check_figures_html(root, metrics, errors)
    c42 = next((c for c in metrics["checkpoints"] if c["variant"] == "4.2bpw"), None)
    og_p = root / OG_HTML_REL
    if not og_p.is_file():
        errors.append(f"missing required visual source `{OG_HTML_REL}`")
    else:
        og_txt = og_p.read_text(encoding="utf-8")
        _check_forbidden(OG_HTML_REL, og_txt, errors, sv=sv)
        if c42 is not None:
            for tok in (
                f"{c42['disk_gib']:.2f}",
                f"{abs(float(c42['comparison']['kl_delta_pct'])):.1f}",
                f"{abs(float(c42['comparison']['chat_delta_pct'])):.1f}",
            ):
                if tok not in og_txt:
                    errors.append(f"{OG_HTML_REL}: missing `{tok}`")
            if _rtx_measured(c42) and f"{c42['rtx4090']['text512_tps']:.1f}" not in og_txt:
                errors.append(f"{OG_HTML_REL}: missing `{c42['rtx4090']['text512_tps']:.1f}`")
        checked += 1
    for rel in README_HERO_SVGS:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing required visual asset `{rel}`")
            continue
        svg = p.read_text(encoding="utf-8")
        _check_forbidden(rel, svg, errors, sv=sv)
        if c42 is not None:
            req = [f"{c42['disk_gib']:.2f} GiB", f"{c42['kl']:.6f}"]
            if _rtx_measured(c42):
                req.extend(
                    (
                        f"{c42['rtx4090']['text512_tps']:.1f} tok/s",
                        f"{c42['rtx4090']['peak_vram_512_gib']:.2f} GiB",
                    )
                )
            for tok in req:
                if tok not in svg:
                    errors.append(f"{rel}: missing `{tok}`")
    for rel in README_ARCH_SVGS:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing required visual asset `{rel}`")
            continue
        svg = p.read_text(encoding="utf-8")
        _check_forbidden(rel, svg, errors, sv=sv)
        for c in metrics["checkpoints"]:
            tok = f"{c['disk_gib']:.2f} GiB"
            if tok not in svg:
                errors.append(f"{rel}: missing `{c['variant']}` disk `{tok}`")
        if c42 is not None and _rtx_measured(c42):
            tps = f"{c42['rtx4090']['text512_tps']:.1f} tok/s"
            if tps not in svg:
                errors.append(f"{rel}: missing `{tps}`")
    hf_assets = root / HF_CARDS_DIR / "assets"
    if hf_assets.is_dir():
        for svg_p in sorted(hf_assets.glob("*.svg")):
            _check_forbidden(
                str(svg_p.relative_to(root)), svg_p.read_text(encoding="utf-8"), errors, sv=sv
            )
    return checked


def check_metrics(root: Path) -> tuple[int, list[str]]:
    metrics_path = root / METRICS_REL
    if not metrics_path.is_file():
        return 0, [f"missing canonical metrics file `{METRICS_REL}`"]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    _validate_metrics_structure(metrics, errors)
    fns = (
        _check_checkpoints_lock,
        _check_presets,
        _check_website_ts,
        _check_readme,
        _check_hf_cards,
        _check_llms_txt,
        _check_webp_assets,
        _check_visual_sources,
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
