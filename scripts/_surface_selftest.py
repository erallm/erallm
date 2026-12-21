"""Synthetic self-test suite for `scripts/surface_checks.py`."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any


def run_self_test(sc: Any) -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs/contract").mkdir(parents=True)
        (root / "dist").mkdir(parents=True)
        (root / "README.md").write_text(
            "# Demo\n\n```bash\n./target/release/erallm --version\n```\n\n"
            "```bash planned\nerallm run erallm-dev/demo\n```\n",
            encoding="utf-8",
        )
        assert sc.main(["commands", "--write", str(root)]) == 0
        assert sc.main(["commands", "--check", str(root)]) == 0

        # Zero extracted commands in docs must fail BOTH --write and --check (prevent empty lock)
        (root / "README.md").write_text("# Demo\n\nNo commands here.\n", encoding="utf-8")
        assert sc.main(["commands", "--write", str(root)]) == 1
        assert sc.main(["commands", "--check", str(root)]) == 1

        # Drift must fail
        (root / "README.md").write_text(
            "# Demo\n\n```bash\nerallm check --json\n```\n", encoding="utf-8"
        )
        assert sc.main(["commands", "--check", str(root)]) == 1

        # Site HTML checks: verified ok passes, unverified HF ref fails, data-planned passes
        lock = root / sc.LOCK_REL
        (root / "dist/index.html").write_text(
            "<pre><code>erallm --version</code></pre>"
            "<pre data-planned><code>erallm run erallm-dev/demo</code></pre>",
            encoding="utf-8",
        )
        assert sc.main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 0

        (root / "dist/index.html").write_text(
            "<pre><code>erallm run erallm-dev/demo</code></pre>", encoding="utf-8"
        )
        assert sc.main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 1

        # Void tags (<br> and <br/>) inside data-planned must not leak planned=True or pop parent
        for void_tag in ("<br>", "<br/>"):
            (root / "dist/index.html").write_text(
                f"<div data-planned>{void_tag}<pre><code>erallm run erallm-dev/demo</code></pre></div>"
                "<pre><code>erallm run erallm-dev/demo</code></pre>",
                encoding="utf-8",
            )
            assert sc.main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 1

        # Zero extracted commands in site-commands must fail (prevent vacuous pass)
        (root / "dist/index.html").write_text(
            "<html><body><p>no commands</p></body></html>", "utf-8"
        )
        assert sc.main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 1

        # Seed canonical metrics.json + HF model cards for bidirectional terms & model-card gate
        (root / "eval/published").mkdir(parents=True)
        seed_metrics = {
            "metrics_date": "2026-12-08",
            "checkpoints": [
                {
                    "id": "e33",
                    "variant": "3.3bpw",
                    "repo": "erallm-dev/Demo-EraLLM-3.3bpw",
                    "status": "exported",
                    "manifest_prefix": "aaaa1111",
                },
                {
                    "id": "e42",
                    "variant": "4.2bpw",
                    "repo": "erallm-dev/Demo-EraLLM-4.2bpw",
                    "status": "exported",
                    "manifest_prefix": "bbbb2222",
                },
            ],
        }
        (root / sc.METRICS_REL).write_text(json.dumps(seed_metrics), encoding="utf-8")
        cards = root / "docs/hf_model_cards"
        cards.mkdir(parents=True)
        card_a = cards / "Demo-EraLLM-3.3bpw.md"
        card_b = cards / "Demo-EraLLM-4.2bpw.md"
        ok_a = (
            "---\nlibrary_name: erallm\n---\n"
            "https://huggingface.co/collections/erallm-dev/demo\n"
            "https://huggingface.co/erallm-dev/Demo-EraLLM-4.2bpw\n"
            "manifest `aaaa1111`\n"
        )
        ok_b = (
            "---\nlibrary_name: erallm\n---\n"
            "https://huggingface.co/collections/erallm-dev/demo\n"
            "https://huggingface.co/erallm-dev/Demo-EraLLM-3.3bpw\n"
            "manifest `bbbb2222`\n"
        )
        card_a.write_text(ok_a, encoding="utf-8")
        card_b.write_text(ok_b, encoding="utf-8")

        # Terms check catches bare spec and codenames
        (root / "README.md").write_text("Clean Checkpoint doc.\n", encoding="utf-8")
        assert sc.main(["terms", str(root)]) == 0
        (root / "README.md").write_text("Check this bare spec here.\n", encoding="utf-8")
        assert sc.main(["terms", str(root)]) == 1
        (root / "README.md").write_text("Leak " + "ev" + "orun name.\n", encoding="utf-8")
        assert sc.main(["terms", str(root)]) == 1
        (root / "README.md").write_text("Clean Checkpoint doc.\n", encoding="utf-8")

        # Bidirectional Model Card metadata, missing/extra card, manifest & sibling-link gate
        for broken in (
            ok_b.replace("library_name: erallm\n", ""),
            ok_b.replace("https://huggingface.co/collections/erallm-dev/demo", "removed"),
            ok_b.replace("https://huggingface.co/erallm-dev/Demo-EraLLM-3.3bpw", "removed"),
            ok_b.replace("bbbb2222", "00000000"),
        ):
            card_b.write_text(broken, encoding="utf-8")
            assert sc.main(["terms", str(root)]) == 1
        card_b.write_text(ok_b, encoding="utf-8")
        card_b.unlink()
        assert sc.main(["terms", str(root)]) == 1  # missing expected card fails
        card_b.write_text(ok_b, encoding="utf-8")
        extra_c = cards / "Demo-EraLLM-9.9bpw.md"
        extra_c.write_text(ok_b, encoding="utf-8")
        assert sc.main(["terms", str(root)]) == 1  # unexpected extra card fails
        extra_c.unlink()
        assert sc.main(["terms", str(root)]) == 0

        # site-content gate: clean rendered HTML passes; stale version / missing section / missing
        # dates / empty checkpoints / unlinked URLs / missing file all fail closed.
        (root / "Cargo.toml").write_text(
            '[workspace.package]\nversion = "0.2.0"\n', encoding="utf-8"
        )
        ts_p = root / sc.WEBSITE_TS_REL
        ts_p.parent.mkdir(parents=True, exist_ok=True)
        ok_ts = (
            'export const METRICS_DATE = "2026-12-08";\n'
            'export const PAGE_DATE = "2026-12-21";\n'
            'export const HF_COLLECTION = "https://huggingface.co/collections/erallm-dev/demo";\n'
        )
        ts_p.write_text(ok_ts, encoding="utf-8")
        site_d = root / "site_dist"
        (site_d / "fig").mkdir(parents=True)
        for fig in sc.EXPECTED_SITE_FIGS:
            (site_d / fig).write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
        secs = "".join(f'<section id="{s}"></section>' for s in sc.EXPECTED_SITE_SECTIONS)
        ok_html = (
            '<html><head><title>EraLLM</title><meta name="description" content="desc">'
            '<link rel="canonical" href="https://erallm.dev/">'
            '<script type="application/ld+json">{"@type":"SoftwareApplication"}</script></head>'
            f"<body><h1>EraLLM</h1>{secs}"
            '<a href="https://github.com/erallm/erallm/releases/tag/v0.2.0">v0.2.0</a>'
            '<a href="https://huggingface.co/collections/erallm-dev/demo">HF</a>'
            "2026-12-08 2026-12-21 "
            '<a href="https://huggingface.co/erallm-dev/Demo-EraLLM-3.3bpw">3.3bpw</a> aaaa1111 '
            '<a href="https://huggingface.co/erallm-dev/Demo-EraLLM-4.2bpw">4.2bpw</a> bbbb2222'
            "</body></html>"
        )
        (site_d / "index.html").write_text(ok_html, encoding="utf-8")
        (site_d / "404.html").write_text("<html><body>404</body></html>", encoding="utf-8")
        (site_d / "llms.txt").write_text("v0.2.0 /releases/tag/v0.2.0\n", encoding="utf-8")
        (site_d / "sitemap.xml").write_text("<loc>https://erallm.dev/</loc>\n", encoding="utf-8")
        assert sc.main(["site-content", str(site_d), "--repo", str(root)]) == 0
        for bad_html in (
            ok_html.replace("v0.2.0", "v0.1.4"),
            ok_html.replace("v0.2.0", "v0.2.00"),
            ok_html.replace('id="hardware"', 'id="other"'),
            ok_html.replace("bbbb2222", "deadbeef"),
            ok_html.replace("2026-12-21", "undated"),
            ok_html.replace("<title>EraLLM</title>", ""),
            ok_html.replace('{"@type":"SoftwareApplication"}', "{bad json"),
            ok_html.replace(
                '<a href="https://huggingface.co/erallm-dev/Demo-EraLLM-4.2bpw">4.2bpw</a>',
                "https://huggingface.co/erallm-dev/Demo-EraLLM-4.2bpw 4.2bpw",
            ),
        ):
            (site_d / "index.html").write_text(bad_html, encoding="utf-8")
            assert sc.main(["site-content", str(site_d), "--repo", str(root)]) == 1
        (site_d / "index.html").write_text(ok_html, encoding="utf-8")

        # Empty exported checkpoints, missing dates, and invalid calendar dates MUST fail site-content.
        (root / sc.METRICS_REL).write_text(
            json.dumps({"metrics_date": "2026-12-08", "checkpoints": []}), encoding="utf-8"
        )
        assert sc.main(["site-content", str(site_d), "--repo", str(root)]) == 1
        for bad_mdate in ("", "2026-02-31"):
            (root / sc.METRICS_REL).write_text(
                json.dumps({"metrics_date": bad_mdate, "checkpoints": seed_metrics["checkpoints"]}),
                encoding="utf-8",
            )
            assert sc.main(["site-content", str(site_d), "--repo", str(root)]) == 1
        (root / sc.METRICS_REL).write_text(json.dumps(seed_metrics), encoding="utf-8")

        for bad_pdate in ("", "2026-02-31"):
            ts_p.write_text(ok_ts.replace("2026-12-21", bad_pdate), encoding="utf-8")
            assert sc.main(["site-content", str(site_d), "--repo", str(root)]) == 1
        ts_p.write_text(ok_ts, encoding="utf-8")

        (site_d / "llms.txt").unlink()
        assert sc.main(["site-content", str(site_d), "--repo", str(root)]) == 1

    print(
        "[surface-self-test] ok: commands lock, site-commands, site-content, terms, "
        "and bidirectional model-card checks verified"
    )
    return 0
