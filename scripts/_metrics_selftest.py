"""Synthetic & fail-closed drift self-test suite for `scripts/metrics_checks.py`."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from _ts_metrics_lexer import strip_ts_comments, tokenize_ts, ts_bool


def _copy_fixture(repo: Path, root: Path, mc: Any) -> list[str]:
    base = (
        mc.METRICS_REL,
        mc.CHECKPOINTS_REL,
        mc.LEGACY_V1_METRICS_REL,
        mc.PRESETS_REL,
        mc.WEBSITE_TS_REL,
        mc.LLMS_TXT_REL,
        mc.README_REL,
        *mc.VISUAL_SOURCE_RELS,
    )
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
            mc.CHECKPOINTS_REL,
            mc.LEGACY_V1_METRICS_REL,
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

        # 5. Duplicate IDs, invalid device status, and non-empty v2 sweep_points MUST fail.
        m_path = root / mc.METRICS_REL
        m_orig = m_path.read_text(encoding="utf-8")
        m_dup = json.loads(m_orig)
        m_dup["checkpoints"].append(dict(m_dup["checkpoints"][0]))
        m_path.write_text(json.dumps(m_dup), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("duplicate" in e for e in errs), errs

        m_bad_st = json.loads(m_orig)
        m_bad_st["checkpoints"][0]["rtx4090"]["status"] = "bogus"
        m_path.write_text(json.dumps(m_bad_st), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("invalid device status" in e for e in errs), errs

        m_sweep = json.loads(m_orig)
        m_sweep["sweep_points"] = [dict(m_sweep["checkpoints"][0], id="e37", variant="3.7bpw")]
        m_path.write_text(json.dumps(m_sweep), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("must not mix v1 sweep_points" in e for e in errs), errs

        # 5b. Protocol downgrade (top_256 / TF32=on) and numeric fields on non-measured devices MUST fail.
        for mutate_fn, expect_substr, label in (
            (
                lambda d: d["protocol"].__setitem__("kl_reduction", "top_256"),
                "kl_reduction",
                "protocol kl_reduction top_256",
            ),
            (
                lambda d: d["protocol"].__setitem__(
                    "reference", d["protocol"]["reference"].replace("TF32=off", "TF32=on")
                ),
                "TF32=off",
                "protocol reference TF32=on",
            ),
            (
                lambda d: next(c for c in d["checkpoints"] if c["id"] == "e61")["rtx4090"].update(
                    {"text512_tps": 200.0, "peak_vram_512_gib": 21.0}
                ),
                "must not define",
                "unsupported e61 numeric RTX fields",
            ),
            (
                lambda d: next(c for c in d["checkpoints"] if c["id"] == "e61")[
                    "mac_m4_max"
                ].__setitem__("peak_rss_gib", 41.2),
                "must not define",
                "pending e61 numeric Mac RSS",
            ),
        ):
            m_mut = json.loads(m_orig)
            mutate_fn(m_mut)
            m_path.write_text(json.dumps(m_mut), encoding="utf-8")
            _, errs = mc.check_metrics(root)
            m_path.write_text(m_orig, encoding="utf-8")
            assert any(expect_substr in e for e in errs), f"{label}: {errs}"

        # 6. Checkpoints lock tamper MUST fail closed.
        lock_p = root / mc.CHECKPOINTS_REL
        lock_orig = lock_p.read_text(encoding="utf-8")
        lock_bad = json.loads(lock_orig)
        lock_bad["checkpoints"][0]["hf_revision"] = "0" * 40
        lock_p.write_text(json.dumps(lock_bad), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        lock_p.write_text(lock_orig, encoding="utf-8")
        assert any("hf_revision" in e for e in errs), errs

        # 7. Injecting numeric RTX or Mac RSS claims for non-measured 6.1bpw MUST fail on EVERY surface.
        rm_orig = (root / mc.README_REL).read_text(encoding="utf-8")
        card61_rel = f"{mc.HF_CARDS_DIR}/Qwen4-35B-A3B-EraLLM-6.1bpw.md"
        card61_orig = (root / card61_rel).read_text(encoding="utf-8")
        llms_orig = (root / mc.LLMS_TXT_REL).read_text(encoding="utf-8")
        ts_orig = (root / mc.WEBSITE_TS_REL).read_text(encoding="utf-8")
        fit61_ln = next(ln for ln in ts_orig.splitlines() if 'rate: "6.1bpw"' in ln)
        for bad_rel, bad_body, label in (
            (
                mc.README_REL,
                rm_orig.replace(
                    "| **EraLLM 6.1bpw** | n/a | n/a | n/a | n/a | n/a | >24 GiB VRAM (unsupported) | pending (>=64 GB Mac) |",
                    "| **EraLLM 6.1bpw** | 9500.0 tok/s | 10500.0 tok/s | 180.0 tok/s | 179.0 | 170.0 | 26.50 GiB | pending (>=64 GB Mac) |",
                    1,
                ),
                "README throughput RTX claim on 6.1bpw",
            ),
            (
                mc.README_REL,
                rm_orig.replace(
                    "| **EraLLM 6.1bpw** | n/a | n/a | n/a | n/a | n/a | >24 GiB VRAM (unsupported) | pending (>=64 GB Mac) |",
                    "| **EraLLM 6.1bpw** | n/a | n/a | n/a | n/a | n/a | >24 GiB VRAM (unsupported) | 41.2 GiB |",
                    1,
                ),
                "README throughput Mac RSS claim on pending 6.1bpw",
            ),
            (
                mc.README_REL,
                rm_orig.replace(
                    "| **EraLLM 6.1bpw** | n/a | n/a | n/a | n/a | n/a | >24 GiB VRAM (unsupported) | pending (>=64 GB Mac) |",
                    "| **EraLLM 6.1bpw** | n/a | n/a | n/a | n/a | n/a | >24 GiB VRAM (unsupported) | pending (>=64 GB Mac) |\n"
                    "| **EraLLM 6.1bpw** | n/a | n/a | 180.0 tokens/s | n/a | n/a | n/a | n/a |",
                    1,
                ),
                "README extra 6.1bpw row with tokens/s",
            ),
            (
                card61_rel,
                card61_orig.replace(
                    ">24 GiB VRAM (32+ GB GPU / >=64 GB Mac)",
                    "180.0 tok/s · 26.50 GiB peak",
                    1,
                ),
                "6.1bpw card variant table RTX claim",
            ),
            (
                card61_rel,
                card61_orig
                + "\n| Model | Prefill 512 (tok/s) | Prefill 4k (tok/s) | Decode 512 (tok/s) | 512 code (tok/s) | 4k text (tok/s) | Peak VRAM (512) |\n"
                + "|---|---:|---:|---:|---:|---:|---:|\n"
                + "| EraLLM 6.1bpw | 9500.0 | 10500.0 | 180.0 | 179.0 | 170.0 | 26.50 GiB |\n",
                "6.1bpw card injected throughput table",
            ),
            (
                card61_rel,
                card61_orig + "\nEraLLM 6.1bpw achieves 180.0 tok/s on RTX 4090.\n",
                "6.1bpw card prose RTX claim",
            ),
            (
                card61_rel,
                card61_orig + "\nRTX 4090 decode: 200 tok/s, 20 GiB peak VRAM.\n",
                "6.1bpw card variant-omitted prose RTX claim",
            ),
            (
                mc.README_REL,
                rm_orig + "\nLegacy note: 216.2 tok/s on RTX 4090.\n",
                "README stale v1 216.2 tok/s claim",
            ),
            (
                mc.FIGURES_HTML_REL,
                (root / mc.FIGURES_HTML_REL)
                .read_text(encoding="utf-8")
                .replace("text512: 216.0", "text512: 216.2", 1),
                "figures.html stale 216.2 mutation",
            ),
            (
                mc.FIGURES_HTML_REL,
                (root / mc.FIGURES_HTML_REL)
                .read_text(encoding="utf-8")
                .replace("text512: 216.0", "text512: 215.9", 1),
                "figures.html drift 215.9 mutation",
            ),
            (
                mc.FIGURES_HTML_REL,
                (root / mc.FIGURES_HTML_REL)
                .read_text(encoding="utf-8")
                .replace("RTX.e33.text512.toFixed(1)", "'215.9'", 1),
                "figures.html single-quoted stat-strip 215.9 mutation",
            ),
            (
                mc.FIGURES_HTML_REL,
                (root / mc.FIGURES_HTML_REL)
                .read_text(encoding="utf-8")
                .replace(
                    "`${RTX.e33.text512.toFixed(1)} / ${RTX.e42.text512.toFixed(1)} / ${RTX.e51.text512.toFixed(1)} tok/s decode on one RTX 4090`",
                    "`215.9 / ${RTX.e42.text512.toFixed(1)} / ${RTX.e51.text512.toFixed(1)} tok/s decode on one RTX 4090`",
                    1,
                ),
                "figures.html partial hardcoded h1 215.9 mutation",
            ),
            (
                mc.FIGURES_HTML_REL,
                (root / mc.FIGURES_HTML_REL)
                .read_text(encoding="utf-8")
                .replace(
                    "`${RTX.e33.text512.toFixed(1)} / ${RTX.e42.text512.toFixed(1)} / ${RTX.e51.text512.toFixed(1)} tok/s decode on one RTX 4090`",
                    '"215.9 / 213.7 / 146.0 tok/s decode on one RTX 4090"',
                    1,
                ),
                "figures.html hardcoded h1 215.9 tok/s mutation",
            ),
            (
                mc.README_HERO_SVGS[0],
                (root / mc.README_HERO_SVGS[0])
                .read_text(encoding="utf-8")
                .replace("213.7 tok/s", "214.0 tok/s", 1),
                "hero-banner-light.svg stale 214.0 mutation",
            ),
            (
                mc.LLMS_TXT_REL,
                llms_orig + "\n- EraLLM 6.1bpw extra: RTX 4090 decode 180.0 t/s.\n",
                "llms.txt violating second occurrence for 6.1bpw",
            ),
            (
                mc.WEBSITE_TS_REL,
                ts_orig.replace(
                    fit61_ln, fit61_ln.replace("gpuPeak4k: null", "gpuPeak4k: 26.5", 1), 1
                ),
                "metrics.ts non-null gpuPeak4k on unsupported 6.1bpw",
            ),
            (
                mc.WEBSITE_TS_REL,
                ts_orig.replace(fit61_ln, fit61_ln.replace("macRss: null", "macRss: 41.2", 1), 1),
                "metrics.ts non-null macRss on pending 6.1bpw",
            ),
        ):
            clean_txt = (root / bad_rel).read_text(encoding="utf-8")
            assert bad_body != clean_txt, f"no-op mutation in `{label}`"
            (root / bad_rel).write_text(bad_body, encoding="utf-8")
            _, errs = mc.check_metrics(root)
            (root / bad_rel).write_text(clean_txt, encoding="utf-8")
            assert errs, f"expected failure for `{label}`"

        # 8. Marking 4.2bpw unsupported must NOT KeyError in README hero check and must flag stale RTX claims.
        m_u42 = json.loads(m_orig)
        c42 = next(c for c in m_u42["checkpoints"] if c["variant"] == "4.2bpw")
        c42["rtx4090"] = {"status": "unsupported", "scope": "capacity-only audit"}
        m_path.write_text(json.dumps(m_u42), encoding="utf-8")
        _, errs = mc.check_metrics(root)
        assert any("hero banner alt text claims numeric RTX 4090" in e for e in errs), errs
        rm_vram_only = rm_orig.replace("213.7 tok/s", "19.11 GiB VRAM on RTX 4090", 1)
        (root / mc.README_REL).write_text(rm_vram_only, encoding="utf-8")
        _, errs = mc.check_metrics(root)
        (root / mc.README_REL).write_text(rm_orig, encoding="utf-8")
        m_path.write_text(m_orig, encoding="utf-8")
        assert any("hero banner alt text claims numeric RTX 4090" in e for e in errs), errs


def run_self_test(mc: Any, repo_override: Path | None = None) -> int:
    repo = repo_override or Path(__file__).resolve().parent.parent
    _test_missing_extra_and_status(repo, mc)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _copy_fixture(repo, root, mc)
        assert mc.check_metrics(root)[1] == [], f"clean copy failed: {mc.check_metrics(root)[1]}"
        mutations = (
            (mc.PRESETS_REL, "4.2401", "4.2501"),
            (mc.CHECKPOINTS_REL, "efee59b2", "deadbeef"),
            (mc.WEBSITE_TS_REL, "0.047462", "0.049999"),
            (mc.WEBSITE_TS_REL, '"2026-12-22"', '"2026-12-08"'),
            (mc.README_REL, "213.7 tok/s", "219.0 tok/s"),
            (
                mc.README_REL,
                "| **EraLLM 4.2bpw** | 11159.8 tok/s |",
                "| **EraLLM 4.2bpw** | 12999.0 tok/s |",
            ),
            (f"{mc.HF_CARDS_DIR}/Qwen4-35B-A3B-EraLLM-4.2bpw.md", "0.047462", "0.049999"),
            (f"{mc.HF_CARDS_DIR}/Qwen4-35B-A3B-EraLLM-6.1bpw.md", "0.026333", "0.029999"),
            (mc.LLMS_TXT_REL, "213.7 tok/s", "299.0 tok/s"),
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
        q4km = next(ln for ln in ts_lines if 'id: "q4km"' in ln and "gpu: null" in ln)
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
        lo, hi = min(cmp_i, cmp_j), max(cmp_i, cmp_j)
        cmp_slice = "\n".join(ts_lines[lo : hi + 1])
        cmp_swapped = cmp_slice.replace("  e33: {", "  __TMP__: {", 1)
        cmp_swapped = cmp_swapped.replace("  e42: {", "  e33: {", 1)
        cmp_swapped = cmp_swapped.replace("  __TMP__: {", "  e42: {", 1)
        fit_33 = next(ln for ln in ts_lines if 'rate: "3.3bpw"' in ln)
        fit_dup = f"{fit_33}\n{fit_33}"
        m4_a = '  { label: "Decode vs llama.cpp, MTP on", x: 1.82 },'
        m4_b = '  { label: "Decode vs mlx, MTP on", x: 1.68 },'
        m4_end = '  { label: "4K end-to-end vs mlx", x: 1.08 },\n];'
        e33_err = "point `e33`.disk=999.0 != metrics.json 21.7"
        e42_inv = "point `e42`.disk=<missing/invalid> != metrics.json 27.85"
        gpu_err = "point `q4km`.gpu=12.5 != metrics.json None"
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
            ("null gpu drift", q4km, q4km.replace("gpu: null", "gpu: 12.5", 1), (gpu_err,)),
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
