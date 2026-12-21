"""Synthetic & fail-closed drift self-test suite for `scripts/metrics_checks.py`."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from _ts_metrics_lexer import strip_ts_comments, tokenize_ts, ts_bool


def _copy_fixture(repo: Path, root: Path, mc: Any) -> list[str]:
    base = (mc.METRICS_REL, mc.PRESETS_REL, mc.WEBSITE_TS_REL, mc.LLMS_TXT_REL, mc.README_REL)
    cards = [str(p.relative_to(repo)) for p in sorted((repo / mc.HF_CARDS_DIR).glob("*.md"))]
    for rel in (*base, *cards):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((repo / rel).read_text(encoding="utf-8"), encoding="utf-8")
    for rel in mc.REQUIRED_WEBPS:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, dst)
    return cards


def _test_missing_extra_and_status(repo: Path, mc: Any) -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cards = _copy_fixture(repo, root, mc)
        assert mc.check_metrics(root)[1] == []

        # 1. Missing required surfaces MUST fail closed (no silent early returns).
        for missing_rel in (
            mc.PRESETS_REL,
            mc.WEBSITE_TS_REL,
            mc.LLMS_TXT_REL,
            mc.README_REL,
            cards[0],
            *mc.REQUIRED_WEBPS,
        ):
            p = root / missing_rel
            raw = p.read_bytes()
            p.unlink()
            _, errs = mc.check_metrics(root)
            p.write_bytes(raw)
            assert errs, f"expected fail-closed error when `{missing_rel}` is missing"

        # 2. Missing HF cards directory MUST fail closed.
        cards_dir = root / mc.HF_CARDS_DIR
        saved_cards = {p.name: p.read_bytes() for p in cards_dir.glob("*.md")}
        shutil.rmtree(cards_dir)
        _, errs = mc.check_metrics(root)
        cards_dir.mkdir(parents=True)
        for nm, raw in saved_cards.items():
            (cards_dir / nm).write_bytes(raw)
        assert errs, "expected fail-closed error when HF cards dir is missing"

        # 3. Unexpected extra HF model card MUST fail bidirectional equality.
        extra_card = cards_dir / "Qwen4-35B-A3B-EraLLM-9.9bpw.md"
        extra_card.write_text(
            (cards_dir / Path(cards[0]).name).read_text("utf-8"), encoding="utf-8"
        )
        _, errs = mc.check_metrics(root)
        extra_card.unlink()
        assert any("unexpected extra model card" in e for e in errs), errs

        # 4. Corrupt/empty WebP asset MUST fail.
        webp_p = root / mc.REQUIRED_WEBPS[0]
        webp_orig = webp_p.read_bytes()
        webp_p.write_bytes(b"NOT_A_WEBP")
        _, errs = mc.check_metrics(root)
        webp_p.write_bytes(webp_orig)
        assert any("WebP" in e for e in errs), errs

        # 5. Duplicate IDs in metrics.json MUST fail.
        m_path = root / mc.METRICS_REL
        m_orig = m_path.read_text(encoding="utf-8")
        m_dup = json.loads(m_orig)
        m_dup["checkpoints"].append(dict(m_dup["checkpoints"][0]))
        m_path.write_text(json.dumps(m_dup), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("duplicate" in e for e in errs), errs

        # 6. Invalid per-device status MUST fail.
        m_bad_st = json.loads(m_orig)
        m_bad_st["checkpoints"][0]["rtx4090"]["status"] = "bogus"
        m_path.write_text(json.dumps(m_bad_st), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("invalid device status" in e for e in errs), errs

        # 7. Explicit `measured` / `historical` status on already-measured devices passes cleanly,
        #    preserving any non-measured/unsupported checkpoints (e.g. capacity-only 6.1bpw).
        m_explicit = json.loads(m_orig)
        for c in m_explicit["checkpoints"]:
            if mc._rtx_measured(c):
                c["rtx4090"]["status"] = "measured"
            if mc._mac_has_rss(c):
                c["mac_m4_max"]["status"] = "historical"
        m_path.write_text(json.dumps(m_explicit), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        m_path.write_text(m_orig, encoding="utf-8")
        assert not errs, f"explicit measured/historical status failed: {errs}"

        # 8. Capacity-only / unsupported RTX checkpoint passes cleanly when ALL surfaces omit
        #    numeric RTX throughput, and FAILS if README, model cards, llms.txt, or metrics.ts
        #    retain a numeric RTX claim.
        m_unsup = json.loads(m_orig)
        target_c = next(
            c for c in m_unsup["checkpoints"] if mc._rtx_measured(c) and c["variant"] != "4.2bpw"
        )
        t_var, t_name = target_c["variant"], target_c["name"]
        t_tps = f"{target_c['rtx4090']['text512_tps']:.1f} tok/s"
        t_v4k = f"{target_c['rtx4090']['peak_vram_4k_gib']:.2f}"
        target_c["rtx4090"] = {"status": "unsupported", "note": "capacity-only audit"}

        saved = {
            rel: (root / rel).read_text(encoding="utf-8")
            for rel in (mc.METRICS_REL, mc.WEBSITE_TS_REL, mc.README_REL, mc.LLMS_TXT_REL, *cards)
        }
        m_path.write_text(json.dumps(m_unsup), encoding="utf-8")

        ts_clean = "\n".join(
            ln
            for ln in saved[mc.WEBSITE_TS_REL]
            .replace(f"gpuPeak4k: {t_v4k},", "gpuPeak4k: null,", 1)
            .splitlines()
            if f'name: "{t_name}", family:' not in ln
        )
        (root / mc.WEBSITE_TS_REL).write_text(ts_clean + "\n", encoding="utf-8")

        rm_clean = "\n".join(
            (
                f"| **{t_name}** | n/a | n/a | n/a | n/a | {target_c['mac_m4_max']['peak_rss_gib']:.1f} GiB |"
                if ln.startswith(f"| **{t_name}** | {t_tps}")
                else ln
            )
            for ln in saved[mc.README_REL].splitlines()
            if not (ln.startswith("| RTX 4090") and f"[**{t_var}**]" in ln)
        )
        (root / mc.README_REL).write_text(rm_clean + "\n", encoding="utf-8")

        for c_rel in cards:
            c_lines: list[str] = []
            for ln in saved[c_rel].splitlines():
                if ln.startswith("|") and f"[{t_var}](" in ln:
                    parts = ln.split("|")
                    parts[6] = " >24 GiB VRAM (unsupported) "
                    ln = "|".join(parts)
                elif ln.startswith(f"| **{t_name}** | {t_tps}") or ln.startswith(
                    f"| {t_name} | {t_tps}"
                ):
                    ln = f"| {t_name} | n/a | n/a | n/a | n/a |"
                elif "card-hero-" in ln and t_var in ln:
                    ln = ln.replace(
                        f"{t_tps} decode and 15.16 GiB peak VRAM on RTX 4090, ",
                        "capacity-only on 24 GiB GPU, ",
                    )
                elif "RTX 4090 (24 GB):" in ln:
                    ln = ln.replace(
                        "this repo (15.16 GiB peak)", "this repo (capacity-only)"
                    ).replace(
                        f"Choose [{t_var}](https://huggingface.co/{target_c['repo']}) (15.16 GiB peak)",
                        f"Choose [{t_var}](https://huggingface.co/{target_c['repo']}) (capacity-only)",
                    )
                c_lines.append(ln)
            (root / c_rel).write_text("\n".join(c_lines) + "\n", encoding="utf-8")

        llms_lines = [
            (
                ln.split(" RTX 4090 ")[0]
                + " RTX 4090 requires >24 GiB VRAM, 23.1 GiB peak RSS on Apple M4 Max."
                + f" Native v1 manifest {target_c['manifest_prefix']}."
                if ln.startswith(f"- {t_name}")
                else ln
            )
            for ln in saved[mc.LLMS_TXT_REL].splitlines()
        ]
        (root / mc.LLMS_TXT_REL).write_text("\n".join(llms_lines) + "\n", encoding="utf-8")

        _, errs = mc.check_metrics(root)
        assert not errs, f"clean unsupported RTX checkpoint fixture failed: {errs}"

        # Re-injecting numeric RTX claims on ANY surface (including `tokens/s` / `t/s` and
        # violating second occurrences after a benign first occurrence) MUST fail closed.
        llms_clean = (root / mc.LLMS_TXT_REL).read_text(encoding="utf-8")
        card0_clean = (root / cards[0]).read_text(encoding="utf-8")
        t_rss = f"{target_c['mac_m4_max']['peak_rss_gib']:.1f} GiB"
        for bad_rel, bad_body, label in (
            (mc.README_REL, saved[mc.README_REL], "README Pick+throughput tables"),
            (
                mc.README_REL,
                rm_clean.replace(
                    f"| **{t_name}** | n/a | n/a | n/a | n/a |",
                    f"| **{t_name}** | {t_tps} | 217.5 | 207.2 | 15.16 GiB |",
                    1,
                ),
                "README throughput table only",
            ),
            (
                mc.README_REL,
                rm_clean.replace(
                    f"| **{t_name}** | n/a | n/a | n/a | n/a | {t_rss} |",
                    f"| **{t_name}** | n/a | n/a | n/a | n/a | {t_rss} |\n"
                    f"| **{t_name}** | 216.2 tokens/s | n/a | n/a | n/a | n/a |",
                    1,
                ),
                "README throughput second occurrence with tokens/s",
            ),
            (cards[0], saved[cards[0]], "HF model card variant+throughput tables"),
            (
                cards[0],
                card0_clean.replace(
                    "capacity-only on 24 GiB GPU, ",
                    f"{t_tps} decode and 15.16 GiB peak VRAM on RTX 4090, ",
                    1,
                ),
                "HF model card hero alt text only (tables clean)",
            ),
            (
                cards[0],
                card0_clean
                + "\n| Model | 512-token text | 512-token code | 4k-token text | Peak VRAM |\n"
                + "|---|---:|---:|---:|---:|\n"
                + f"| {t_name} | 216.2 tok/s | 217.5 | 207.2 | 15.16 GiB |\n",
                "HF model card second throughput table",
            ),
            (
                cards[0],
                card0_clean.replace(
                    f"| {t_name} | n/a | n/a | n/a | n/a |",
                    f"| {t_name} | n/a | n/a | n/a | n/a |\n"
                    f"| {t_name} | 216.2 tokens/s | n/a | n/a | n/a |",
                    1,
                ),
                "HF model card throughput second occurrence with tokens/s",
            ),
            (mc.LLMS_TXT_REL, saved[mc.LLMS_TXT_REL], "llms.txt bullet"),
            (
                mc.LLMS_TXT_REL,
                llms_clean.replace(
                    f"Native v1 manifest {target_c['manifest_prefix']}.",
                    f"RTX 4090 decode 216.2 tokens/s. Native v1 manifest {target_c['manifest_prefix']}.",
                    1,
                ),
                "llms.txt tokens/s unit variant",
            ),
            (
                mc.LLMS_TXT_REL,
                llms_clean + f"- {t_name} extra note: RTX 4090 decode 216.2 t/s.\n",
                "llms.txt violating second occurrence",
            ),
            (mc.WEBSITE_TS_REL, saved[mc.WEBSITE_TS_REL], "website metrics.ts"),
        ):
            clean_txt = (root / bad_rel).read_text(encoding="utf-8")
            (root / bad_rel).write_text(bad_body, encoding="utf-8")
            _, errs = mc.check_metrics(root)
            (root / bad_rel).write_text(clean_txt, encoding="utf-8")
            assert errs, (
                f"expected failure when unsupported checkpoint retains RTX metric in {label}"
            )

        for rel, orig_txt in saved.items():
            (root / rel).write_text(orig_txt, encoding="utf-8")

        # 9. Marking 4.2bpw unsupported (without text512_tps) must NOT KeyError in README hero
        #    check, and must flag stale hero numeric RTX claims (both tok/s and VRAM without `peak`).
        m_u42 = json.loads(m_orig)
        c42 = next(c for c in m_u42["checkpoints"] if c["variant"] == "4.2bpw")
        c42["rtx4090"] = {"status": "unsupported", "note": "capacity-only audit"}
        m_path.write_text(json.dumps(m_u42), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        assert any("hero banner alt text claims numeric RTX 4090" in e for e in errs), errs
        rm_orig = (root / mc.README_REL).read_text(encoding="utf-8")
        rm_vram_only = rm_orig.replace("214.0 tok/s", "18.62 GiB VRAM on RTX 4090", 1)
        (root / mc.README_REL).write_text(rm_vram_only, encoding="utf-8")
        _, errs = mc.check_metrics(root)
        (root / mc.README_REL).write_text(rm_orig, encoding="utf-8")
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("hero banner alt text claims numeric RTX 4090" in e for e in errs), errs


def run_self_test(mc: Any) -> int:
    repo = Path(__file__).resolve().parent.parent
    _test_missing_extra_and_status(repo, mc)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _copy_fixture(repo, root, mc)
        assert mc.check_metrics(root)[1] == [], f"clean copy failed: {mc.check_metrics(root)[1]}"
        mutations = (
            (mc.PRESETS_REL, "4.2401", "4.2501"),
            (mc.WEBSITE_TS_REL, "0.049016", "0.049999"),
            (mc.README_REL, "214.0 tok/s", "219.0 tok/s"),
            (
                mc.README_REL,
                "| **EraLLM 4.2bpw** | 214.0 tok/s",
                "| **EraLLM 4.2bpw** | 299.0 tok/s",
            ),
            (f"{mc.HF_CARDS_DIR}/Qwen4-35B-A3B-EraLLM-4.2bpw.md", "0.056433", "0.059999"),
            (mc.LLMS_TXT_REL, "214.0 tok/s", "299.0 tok/s"),
            (mc.README_REL, "EvalScope 1.15.1", "EvalScope 1.15.1 (3,639 items)"),
            (mc.WEBSITE_TS_REL, "export const fitGroups", "export const fitGroupsRenamed"),
            (mc.WEBSITE_TS_REL, "export const rtx4090Rows", "export const rtx4090RowsRenamed"),
            (mc.WEBSITE_TS_REL, "export const m4MaxRatios", "export const m4MaxRatiosRenamed"),
        )
        for rel, old, new in mutations:
            target = root / rel
            orig = target.read_text(encoding="utf-8")
            assert old in orig, f"fixture {rel} missing `{old}`"
            target.write_text(orig.replace(old, new, 1), encoding="utf-8")
            _, errs = mc.check_metrics(root)
            target.write_text(orig, encoding="utf-8")
            assert errs, f"expected drift failure for {rel} ({old} -> {new})"
        ts_path = root / mc.WEBSITE_TS_REL
        ts_orig = ts_path.read_text(encoding="utf-8")
        re_line = r"const RE = /https?:\/\//; const x = 1;"
        assert strip_ts_comments(re_line) == re_line, "regex literal truncated by comment stripper"
        re_cls = r"const RE2 = /https?:[/][/][^/]+/g; const y = a / b; // drop"
        assert strip_ts_comments(re_cls) == r"const RE2 = /https?:[/][/][^/]+/g; const y = a / b; "
        assert ts_bool(tokenize_ts("true")) is True
        assert ts_bool(tokenize_ts("false as const")) is False
        assert ts_bool(tokenize_ts("true as boolean && false")) is None
        assert ts_bool(tokenize_ts("(true)")) is None
        ts_lines = ts_orig.splitlines()
        e33 = next(ln for ln in ts_lines if 'id: "e33"' in ln and "disk:" in ln)
        e42 = next(ln for ln in ts_lines if 'id: "e42"' in ln and "disk:" in ln)
        e33_bad = e33.replace("disk: 21.7", "disk: 999", 1)
        e33_paren = e33_bad.replace('id: "e33"', 'id: ("e33")', 1)
        e33_tpl = e33.replace('short: "3.3bpw",', 'short: "3.3bpw", label: `Era ${PARAMS}`,', 1)
        e33_str = e33_bad.replace('name: "EraLLM 3.3bpw",', 'name: "disk: 21.7,",', 1)
        e33_dup_k = e33.replace("disk: 21.7,", "disk: 21.7, disk: 999,", 1)
        e33_nest = e33_bad.replace('short: "3.3bpw",', 'meta: { disk: 21.7 }, short: "3.3bpw",', 1)
        p_ln = "export const PARAMS = 56_376_690_595;"
        man_ln = next(ln for ln in ts_lines if ln.startswith("export const MANIFESTS = "))
        cmp_i = next(i for i, ln in enumerate(ts_lines) if ln.startswith("  e33: {"))
        cmp_j = next(i for i, ln in enumerate(ts_lines) if ln.startswith("  e42: {"))
        cmp_slice = "\n".join(ts_lines[cmp_i : cmp_j + 1])
        cmp_swapped = cmp_slice.replace("  e33: {", "  __TMP__: {", 1)
        cmp_swapped = cmp_swapped.replace("  e42: {", "  e33: {", 1)
        cmp_swapped = cmp_swapped.replace("  __TMP__: {", "  e42: {", 1)
        fit_33 = '{ rate: "3.3bpw", kl: 0.079905, gpuPeak4k: 15.48, macRss: 23.1 },'
        fit_dup = f"{fit_33}\n      {fit_33}"
        m4_a = '  { label: "Decode vs llama.cpp, MTP on", x: 1.82 },'
        m4_b = '  { label: "Decode vs mlx, MTP on", x: 1.68 },'
        m4_end = '  { label: "4K end-to-end vs mlx", x: 1.08 },\n];'
        e33_err = "point `e33`.disk=999.0 != metrics.json 21.7"
        e42_inv = "point `e42`.disk=<missing/invalid> != metrics.json 27.85"
        gpu_err = "point `x608`.gpu=12.5 != metrics.json None"
        str_tok = 'name: "EraLLM // 3.3 /* ok */"'
        e33_extra = e33.replace('id: "e33"', 'id: "extra"', 1).replace(
            "disk: 21.7,", "disk: 999,", 1
        )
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
            (
                "spread override",
                e33,
                e33.replace("disk: 21.7,", "disk: 21.7, ...{disk: 999},", 1),
                ("unsupported spread syntax",),
            ),
            (
                "computed key",
                e33,
                e33.replace("disk: 21.7,", 'disk: 21.7, ["disk"]: 999,', 1),
                ("unsupported property syntax",),
            ),
            (
                "escaped dup key",
                e33,
                e33.replace("disk: 21.7,", r'disk: 21.7, "d\u0069sk": 999,', 1),
                ("duplicate property `disk`",),
            ),
            (
                "array spread",
                e33,
                f"{e33}\n  ...[{e33_bad.rstrip(',')}]",
                ("unsupported non-object element",),
            ),
            ("regex same-line code", p_ln, rf"const RE = /https?:\/\//; {p_ln}", ()),
            ("fitGroups dup", fit_33, fit_dup, ("duplicate fitGroups `3.3bpw`",)),
            ("string comment tokens", 'name: "EraLLM 3.3bpw"', str_tok, ()),
            ("null gpu drift", "gpu: null", "gpu: 12.5", (gpu_err,)),
            ("m4MaxRatios order", f"{m4_a}\n{m4_b}", f"{m4_b}\n{m4_a}", ("m4MaxRatios",)),
            (
                "e42 trailing as expr",
                e42,
                e42.replace("disk: 27.85,", "disk: 27.85 as number + 1,", 1),
                (e42_inv,),
            ),
            (
                "e42 valid simple as",
                e42,
                e42.replace("disk: 27.85,", "disk: 27.85 as number,", 1),
                (),
            ),
            (
                "swapped comparison keys",
                cmp_slice,
                cmp_swapped,
                (
                    "comparison map key `e42` != nested `id` `e33`",
                    "comparison map key `e33` != nested `id` `e42`",
                ),
            ),
            (
                "paren dup e33 id",
                e33,
                f"{e33}\n{e33_paren}",
                ("unreadable or missing `id` in point",),
            ),
            (
                "params trailing expr",
                p_ln,
                p_ln.replace(";", " as number + 1;", 1),
                ("PARAMS does not match",),
            ),
            (
                "manifests block suffix",
                man_ln,
                man_ln.replace("as const;", "as const + 1;", 1),
                ("MANIFESTS missing",),
            ),
            (
                "array concat suffix",
                m4_end,
                m4_end.replace("];", "].concat([]);", 1),
                ("could not locate `m4MaxRatios` array",),
            ),
            (
                "u2028 line comment expr",
                e42,
                e42.replace("disk: 27.85,", "disk: 27.85 //\u2028 + 1\n,", 1),
                ("point `e42`.disk=<missing/invalid>",),
            ),
            (
                "u2028 line comment suffix",
                m4_end,
                m4_end.replace("];", "] //\u2028 .slice(1)\n;", 1),
                ("could not locate `m4MaxRatios` array",),
            ),
            (
                "backspace escape in rate",
                'rate: "3.3bpw"',
                'rate: "3.3\\bpw"',
                ("missing fitGroups `3.3bpw`",),
            ),
            (
                "extra unchecked point row",
                e33,
                f"{e33}\n{e33_extra}",
                ("unexpected extra point `extra`",),
            ),
            (
                "leading comma array hole",
                f"export const points: Point[] = [\n{e33}",
                f"export const points: Point[] = [\n,{e33}",
                ("could not locate `points` array",),
            ),
            (
                "huge hex overflow literal",
                e42,
                e42.replace("disk: 27.85,", f"disk: 0x{'f' * 300},", 1),
                ("point `e42`.disk=<missing/invalid>",),
            ),
        )
        for label, old, new, expected in ts_cases:
            assert old in ts_orig and old != new, f"TS self-test `{label}` invalid replacement"
            ts_path.write_text(ts_orig.replace(old, new, 1), encoding="utf-8")
            try:
                _, errs = mc.check_metrics(root)
            finally:
                ts_path.write_text(ts_orig, encoding="utf-8")
            ok = (not errs) if not expected else all(any(s in e for e in errs) for s in expected)
            assert ok, f"TS self-test `{label}` expected {expected}, got {errs}"
    print(
        f"[metrics-self-test] ok: fail-closed missing/extra/webp/dup/status + {len(mutations)} "
        f"drift mutations + {len(ts_cases)} TS characterization cases verified"
    )
    return 0
