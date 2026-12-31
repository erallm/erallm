"""Synthetic self-test suite for `scripts/release.py` (Python 3.11+ stdlib)."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from _release_pr_selftest import test_surface_and_atomic_and_pr_prep


def _seed_surface_files(
    ver: str = "0.1.0", series: str = "0.1.x", upper: str = "0.2.0"
) -> dict[str, str]:
    return {
        "README.md": (
            f'<p align="center"><sub>v{ver} · <a href="https://crates.io/crates/erallm">crates.io</a> · '
            f'<a href="https://pypi.org/project/erallm/">PyPI</a> · '
            f'<a href="https://github.com/erallm/erallm/releases/tag/v{ver}">prebuilt binaries</a></sub></p>\n'
            f"cargo install --locked erallm  # macOS, Metal on by default (or download v{ver} binaries)\n"
            f"Use `--backend cuda` on Linux or Windows x64 (prebuilt `v{ver}` tarballs on "
            f"[Releases](https://github.com/erallm/erallm/releases/tag/v{ver}) ship "
            "macOS Metal, Linux `-nocuda`, and Windows x64 CUDA/`-nocuda` archives; "
            "Linux x86_64 CUDA 12 archives land in the next release; "
            "see [docs/windows-cuda.md](docs/windows-cuda.md)).\n"
            f"| Public launch v0.1.0: GitHub | Done |\n"
            f"| `crates.io` / `PyPI` packages & `v{ver}` prebuilt binaries | Done |\n"
        ),
        "website/src/data/metrics.ts": (
            f'export const VERSION = "v{ver}";\n'
            'export const RELEASE_PLATFORMS = "macOS Metal, Linux nocuda, and Windows x64 CUDA/nocuda";\n'
            'export const RTX4090_MEASURED = { version: "v0.3.0", git: "93ac691" } as const;\n'
        ),
        "website/public/llms.txt": (
            f"> EraLLM runtime. v{ver} is live on GitHub Releases "
            "(prebuilt macOS Metal, Linux nocuda, and Windows x64 CUDA/nocuda archives), crates.io.\n"
            "## v0.3.0 release highlights (measured baseline)\n"
            "- CUDA MoE slab coalescing reduces RTX 4090 peak VRAM by 0.93 to 1.11 GiB.\n"
            f"Install v{ver} (prebuilt binaries and SHA256SUMS.txt: "
            f"https://github.com/erallm/erallm/releases/tag/v{ver}):\n"
            f"- [Releases (v{ver})](https://github.com/erallm/erallm/releases/tag/v{ver}): "
            "prebuilt macOS arm64 Metal, Linux x86_64/arm64 nocuda, and Windows x64 CUDA/nocuda archives with SHA256SUMS.txt\n"
        ),
        "docs/quickstart.md": (
            "Install from [GitHub Releases](https://github.com/erallm/erallm/releases).\n"
            f"```text\nerallm {ver}\n```\n"
        ),
        "RELEASES.md": (
            f"- Cargo's default caret requirement (`^{ver}`) enforces this automatically (`>={ver}, <{upper}`).\n"
            f"- Internal Python dependencies pin `erallm-format>={ver},<{upper}` "
            f"(the current lockstep `{series}` release); downstream Python users on `0.x` "
            f"should pin `~={ver}` or `<{upper}`.\n"
            "## Supported versions\n\n"
            "| Line | Status | Fixes | Supported until |\n"
            "|---|---|---|---|\n"
            f"| `{series}` | current | all (bugs and security) | superseded by `{upper}` |\n"
            f"| `< {ver}` | unsupported | none | ended at `{ver}` |\n\n"
            f"### Active `{series}` Deprecations\n"
            f"Items remain deprecated on the `{series}` line (removal occurs no earlier than 90 days "
            f"and one full `0.MINOR` cycle after deprecation warnings landed, i.e., `>={upper}`):\n"
        ),
        "CONTRIBUTING.md": "See [GitHub Releases](https://github.com/erallm/erallm/releases).\n",
        "ROADMAP.md": (
            "| Package releases | Done | Live on [crates.io](https://crates.io/crates/erallm) |\n"
            "| Prebuilt binaries | In progress | [GitHub Releases](https://github.com/erallm/erallm/releases) ships tarballs. |\n"
        ),
        "docs/hf_model_cards/Demo-EraLLM-4.2bpw.md": (
            "Install `erallm` from [crates.io](https://crates.io/crates/erallm) "
            "(or [GitHub Releases](https://github.com/erallm/erallm/releases)):\n"
        ),
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _expect_val_err(fn: Callable[[], object], needle: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), exc
    else:
        raise AssertionError(f"expected ValueError ({needle})")


def run_self_test(rel_mod: Any) -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / ".changesets").mkdir(parents=True)
        deps = "\n".join(
            f'{c} = {{ version = "0.1.0", path = "x" }}' for c in rel_mod.INTERNAL_CRATES
        )
        meta_orig = (
            '[project]\nname = "erallm"\nversion = "0.1.0"\ndependencies = [\n'
            '    "erallm-format>=0.1.0,<0.2.0",\n    "erallm-quant>=0.1.0,<0.2.0",\n]\n'
            '[project.optional-dependencies]\ntorch = [\n    "erallm-quant[torch]>=0.1.0,<0.2.0",\n]\n'
            'eval = [\n    "erallm-eval>=0.1.0,<0.2.0",\n]\n'
        )
        seed_files = {
            "Cargo.toml": f'[workspace.package]\nversion = "0.1.0"\n\n[workspace.dependencies]\n{deps}\n',
            "pyproject.toml": '[project]\nname = "w"\nversion = "0.1.0"\n',
            "format/python/pyproject.toml": '[project]\nname = "erallm-format"\nversion = "0.1.0"\n',
            "quant/pyproject.toml": '[project]\nname = "erallm-quant"\nversion = "0.1.0"\ndependencies = [\n    "erallm-format>=0.1.0,<0.2.0",\n]\n',
            "eval/pyproject.toml": '[project]\nname = "erallm-eval"\nversion = "0.1.0"\ndependencies = [\n    "erallm-format>=0.1.0,<0.2.0",\n]\n',
            "python/erallm/pyproject.toml": meta_orig,
            "CITATION.cff": 'cff-version: 1.2.0\nversion: "0.1.0"\ndate-released: "2026-12-09"\n',
            "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-12-09\n\n### Added\n- Initial.\n",
            **{init_rel: '__version__ = "0.1.0"\n' for init_rel in rel_mod.INIT_VERSION_FILES},
            **_seed_surface_files("0.1.0", "0.1.x", "0.2.0"),
        }
        for rel, body in seed_files.items():
            _write_text(root / rel, body)

        res = rel_mod.check_repo(root)
        assert len(res) == 2 and res == (rel_mod.SemVer(0, 1, 0), []), res
        assert rel_mod.extract_init_version('__version__: str = "0.1.0"\n', "ann") == "0.1.0"
        assert (
            rel_mod.extract_init_version('__version__ = "0.1.0"\n# __version__ = "0.1.1"\n', "c")
            == "0.1.0"
        )
        for bad_src, err_needle in (
            ('__version__ = "0.1.0"\n__version__ = "0.1.0"\n', "found 2"),
            ('__version__ = "0.1.0"\nif True:\n    __version__ = "0.1.1"\n', "non-literal"),
            ('__version__ = f"0.1.{0}"\n', "non-literal"),
            ("from pkg import __version__\n", "non-literal"),
            ("__version__ = (\n", "syntax error"),
        ):
            _expect_val_err(lambda s=bad_src: rel_mod.extract_init_version(s, "bad"), err_needle)

        eval_init = root / "eval/src/erallm_eval/__init__.py"
        eval_init_orig = eval_init.read_text(encoding="utf-8")
        eval_init.write_text('__version__ = "0.0.9"\n# __version__ = "0.1.0"\n', encoding="utf-8")
        assert rel_mod.check_repo(root)[1], "commented __version__ decoy must fail check_repo"
        eval_init.write_text(eval_init_orig, encoding="utf-8")

        pat, rep = r'^(version\s*=\s*")[^"]+(")', r"\g<1>0.1.1\g<2>"
        dup_v = 'version = "0.1.0"\nversion = "0.1.0"\n'
        _expect_val_err(lambda: rel_mod._replace_once(dup_v, pat, rep, "p"), "found 2")
        _expect_val_err(lambda: rel_mod._replace_once("aaa", "aa", "X", "p"), "found 2")
        _expect_val_err(lambda: rel_mod._replace_once("x\n", pat, rep, "p"), "found 0")

        meta_pp = root / "python/erallm/pyproject.toml"
        for old, new in (
            ("erallm-eval>=0.1.0,<0.2.0", "erallm-eval>=0.0.1,<0.1.0"),
            ("erallm-quant[torch]>=0.1.0,<0.2.0", "erallm-quant[torch]>=0.0.1,<0.1.0"),
        ):
            meta_pp.write_text(meta_orig.replace(old, new), encoding="utf-8")
            assert rel_mod.check_repo(root)[1], f"expected optional-dep drift failure for {old}"
        meta_pp.write_text(meta_orig, encoding="utf-8")

        def _pr(files: list[str], labels: str = "") -> int:
            argv = ["check-pr", "--repo", str(root), "--labels", labels, "--author", "alice"]
            for f in files:
                argv.extend(["--changed-file", f])
            return rel_mod.main(argv)

        def _new(slug: str, scope: str, summary: str) -> int:
            base = ["new", "--repo", str(root), "--bump", "patch", "--category", "fixed"]
            return rel_mod.main([*base, "--slug", slug, "--scope", scope, "--summary", summary])

        for files, lbl, exp in (
            (["website/pages/index.tsx"], "", 0),
            (["runtime/crates/erallm/src/main.rs"], "", 1),
            (["python/erallm/pyproject.toml"], "", 1),
            (["runtime/crates/erallm/src/main.rs"], "skip-changelog", 0),
            (["format/rust/src/lib.rs", ".changesets/BAD_SLUG.md"], "", 1),
            (["format/rust/src/lib.rs", ".changesets/missing-entry.md"], "", 1),
        ):
            assert _pr(files, lbl) == exp

        nested_cs = root / ".changesets/sub/nested-entry.md"
        _write_text(nested_cs, "---\nbump: patch\ncategory: fixed\n---\n\nNested.\n")
        assert _pr(["format/rust/src/lib.rs", ".changesets/sub/nested-entry.md"]) == 1
        nested_cs.unlink()
        nested_cs.parent.rmdir()

        assert _new("bad-scope", "nonexistent", "Should fail before write.") == 1
        assert not (root / ".changesets/bad-scope.md").exists()

        for fname, body in (
            ("broken-entry.md", "---\nbump: nope\ncategory: fixed\n---\n\nBad.\n"),
            ("unknown-key.md", "---\nbump: patch\narea: format\ncategory: fixed\n---\n\nBad.\n"),
        ):
            bad_cs = root / ".changesets" / fname
            _write_text(bad_cs, body)
            assert _pr(["format/rust/src/lib.rs", f".changesets/{fname}"]) == 1
            bad_cs.unlink()

        assert _new("fix-header-check", "format", "Validate empty shard headers cleanly.") == 0
        assert _pr(["format/rust/src/lib.rs", ".changesets/fix-header-check.md"]) == 0
        insp_ver, insp_cs, insp_errs = rel_mod._inspect_repo(root)
        assert insp_ver == rel_mod.SemVer(0, 1, 0) and len(insp_cs) == 1 and not insp_errs
        for bad_args in (
            ["--version", "bad-ver"],
            ["--date", "2026-02-30"],
            ["--date", "20261210"],
        ):
            assert rel_mod.main(["prepare", "--repo", str(root), *bad_args, "--dry-run"]) == 2
        tracked = [*seed_files, ".changesets/fix-header-check.md"]
        prep_argv = ["prepare", "--repo", str(root), "--date", "2026-12-10", "--no-lock"]
        for mut_rel, mutate, needle in (
            ("CITATION.cff", lambda s: s + 'version: "0.1.0"\n', "EXIT1"),
            ("CHANGELOG.md", lambda s: s + "\n## [Unreleased]\n", "found 2"),
            ("CHANGELOG.md", lambda s: s + "\n## [0.1.1] - 2026-12-09\n", "already exists"),
            (
                "pyproject.toml",
                lambda s: (
                    s.replace('version = "0.1.0"', "version = '0.1.0'", 1)
                    + '\n[tool.example]\nversion = "0.1.0"\n'
                ),
                "found 0",
            ),
            (
                "pyproject.toml",
                lambda s: s.replace(
                    'version = "0.1.0"',
                    "version = '0.1.0'\ndesc = '''\nversion = \"0.1.0\"\n'''",
                    1,
                ),
                "planned [project].version",
            ),
            (
                "eval/src/erallm_eval/__init__.py",
                lambda _: "__version__ = '0.1.0'\n# __version__ = \"0.1.0\"\n",
                "found 0",
            ),
            (
                "eval/src/erallm_eval/__init__.py",
                lambda _: '"""\n__version__ = "0.1.0"\n"""\n__version__ = \'0.1.0\'\n',
                "planned __version__",
            ),
            (
                "eval/pyproject.toml",
                lambda s: s.replace(
                    '"erallm-format>=0.1.0,<0.2.0",',
                    "'erallm-format>=0.1.0,<0.2.0',\n    # \"erallm-format>=0.1.0,<0.2.0\",",
                    1,
                ),
                "planned dependencies must include",
            ),
            (
                "python/erallm/pyproject.toml",
                lambda s: s.replace(
                    '"erallm-eval>=0.1.0,<0.2.0",',
                    "'erallm-eval>=0.1.0,<0.2.0',\n    # \"erallm-eval>=0.1.0,<0.2.0\",",
                    1,
                ),
                "planned optional-dependencies.eval must include",
            ),
            (
                "python/erallm/pyproject.toml",
                lambda s: s.replace(
                    '"erallm-quant[torch]>=0.1.0,<0.2.0",',
                    '"erallm-quant[torch]>=0.1.0,<0.2.0",\n    "erallm-eval>=0.1.0,<0.2.0",',
                    1,
                ).replace(
                    'eval = [\n    "erallm-eval>=0.1.0,<0.2.0",',
                    "eval = [\n    'erallm-eval>=0.1.0,<0.2.0',",
                    1,
                ),
                "planned optional-dependencies.eval must include",
            ),
            (
                "Cargo.toml",
                lambda s: (
                    s.replace(
                        'erallm-format = { version = "0.1.0", path = "x" }',
                        "erallm-format = { version = '0.1.0', path = \"x\" }",
                        1,
                    )
                    + '\n[workspace.metadata]\nn = """\nerallm-format = { version = "0.1.0", path = "x" }\n"""\n'
                ),
                "planned [workspace.dependencies].erallm-format",
            ),
            (
                "CITATION.cff",
                lambda s: (
                    "message: 'Please cite:\nversion: \"0.1.0\"\n'\n"
                    + s.replace('version: "0.1.0"', "version: 0.1.0", 1)
                ),
                "expected 1 match",
            ),
            (
                "eval/pyproject.toml",
                lambda s: s.replace(
                    '"erallm-format>=0.1.0,<0.2.0",',
                    '"erallm-format>=0.1.0,<0.2.0",\n    "erallm_format==0.0.9",',
                    1,
                ),
                "must include",
            ),
            (
                "eval/pyproject.toml",
                lambda s: s.replace(
                    '"erallm-format>=0.1.0,<0.2.0",',
                    '"erallm-format>=0.1.0,<0.2.0",\n    "erallm-format[foo]==0.0.9",',
                    1,
                ),
                "must include",
            ),
        ):
            mut_path = root / mut_rel
            orig = mut_path.read_text(encoding="utf-8")
            mut_path.write_text(mutate(orig), encoding="utf-8")
            snap = {rel: (root / rel).read_bytes() for rel in tracked}
            for argv in ([*prep_argv, "--dry-run"], prep_argv):
                if needle in ("must include", "EXIT1"):
                    assert rel_mod.main(argv) == 1
                else:
                    _expect_val_err(lambda a=argv: rel_mod.main(a), needle)
                for rel, raw in snap.items():
                    assert (root / rel).read_bytes() == raw, f"partial mutation in {rel}"
            mut_path.write_text(orig, encoding="utf-8")
        # Wildcard import rebinding must fail AST check; annotated literal __version__ must work
        # consistently across check_repo AND prepare.
        _expect_val_err(
            lambda: rel_mod.extract_init_version('__version__ = "0.1.0"\nfrom x import *\n', "m"),
            "non-literal or dynamic",
        )
        # Duplicate or quoted top-level CITATION.cff keys must fail; apostrophes inside plain
        # YAML scalars must pass.
        _expect_val_err(
            lambda: rel_mod.parse_citation_version(
                'version: "0.1.0"\nversion: "0.1.0"\n', "CITATION.cff"
            ),
            "duplicate top-level key",
        )
        for bad_cff in (
            '"version": "0.1.3"\nversion: "0.1.0"\n',
            '\'version\': "0.1.3"\nversion: "0.1.0"\n',
            '"vers\\u0069on": "0.1.3"\nversion: "0.1.0"\n',
            '"version": "0.1.0"\n',
        ):
            _expect_val_err(
                lambda s=bad_cff: rel_mod.parse_citation_version(s, "CITATION.cff"),
                "quoted top-level key",
            )
        # Flow collections (root or nested) and multi-doc markers must fail closed in both
        # check_repo and prepare (cannot mask a stale root version with a col-0 nested version).
        flow_cff = (
            '{cff-version: 1.2.0, title: "Tool", message: "Cite", authors: [{alias: "T"}],\n'
            '  version: "0.1.3"\n'
            ', preferred-citation: {type: software, title: "Tool", authors: [{alias: "T"}],\n'
            'version: "0.1.0"\n'
            "},\n"
            'date-released: "2026-12-10"\n'
            "}\n"
        )
        nested_flow_cff = (
            "cff-version: 1.2.0\n"
            "preferred-citation: {\n"
            'version: "0.1.0"\n'
            "}\n"
            'version: "0.1.3"\n'
            'date-released: "2026-12-10"\n'
        )
        for bad_flow in (flow_cff, nested_flow_cff):
            _expect_val_err(
                lambda s=bad_flow: rel_mod.parse_citation_version(s, "CITATION.cff"),
                "flow collections",
            )
            _expect_val_err(
                lambda s=bad_flow: rel_mod.plan_citation_edit(
                    s, "0.1.1", "2026-12-10", "CITATION.cff"
                ),
                "flow collections",
            )
            cff_path = root / "CITATION.cff"
            orig_cff = cff_path.read_text(encoding="utf-8")
            cff_path.write_text(bad_flow, encoding="utf-8")
            assert rel_mod.check_repo(root)[1], "flow CITATION.cff must fail check_repo"
            assert rel_mod.main([*prep_argv, "--dry-run"]) == 1
            cff_path.write_text(orig_cff, encoding="utf-8")
        # Indented quoted mapping keys and explicit `?` / `:` indicators must fail closed too.
        for bad_indented, needle in (
            (
                'preferred-citation:\n  "x": {\nversion: "0.1.0"\n  }\ndate-released: "2026-12-10"\n',
                "quoted YAML mapping keys",
            ),
            (
                'preferred-citation:\n  ? title\n  : \'line\nversion: "0.1.0"\n\'\nversion: "0.1.3"\n',
                "explicit YAML key/value",
            ),
        ):
            _expect_val_err(
                lambda s=bad_indented: rel_mod.parse_citation_version(s, "CITATION.cff"),
                needle,
            )
            _expect_val_err(
                lambda s=bad_indented: rel_mod.plan_citation_edit(
                    s, "0.1.1", "2026-12-10", "CITATION.cff"
                ),
                needle,
            )
        # Indented multiline quoted scalar containing col-0 `version:` must not spoof root key.
        assert (
            rel_mod.parse_citation_version(
                'preferred-citation:\n  message: "line1\nversion: \\"9.9.9\\"\n"\nversion: "0.1.0"\n',
                "CITATION.cff",
            )
            == "0.1.0"
        )
        assert (
            rel_mod.parse_citation_version(
                'message: Please cite the project\'s authors.\nversion: "0.1.0"\n', "CITATION.cff"
            )
            == "0.1.0"
        )
        # Annotated literal __version__: str = "0.1.0" succeeds through both check and prepare.
        eval_init.write_text('__version__: str = "0.1.0"\n', encoding="utf-8")
        assert not rel_mod.check_repo(root)[1]
        assert rel_mod.main([*prep_argv, "--dry-run"]) == 0
        eval_init.write_text('__version__ = "0.1.0"\n', encoding="utf-8")
        # Valid TOML edge cases inside [project]: col-0 [example] in multiline string (with 4-quote
        # close), col-0 nested array, indented [tool.example], and bracketed quoted table header.
        toml_edge = (
            '[project]\nname = "w"\n'
            'desc = """\n[example]\nhello""""\n'
            'matrix = [\n["a", "b"],\n]\n\n'
            '  version = "0.1.0"\n'
            '  [tool.example]\nversion = "9.9.9"\n'
            '[tool."a[b]"]\nversion = "8.8.8"\n'
        )
        edge_out = rel_mod._replace_toml_section_once(
            toml_edge,
            "project",
            r'^([ \t]*version[ \t]*=[ \t]*")[^"]+(")',
            r"\g<1>0.1.1\g<2>",
            "edge",
        )
        assert '\n\n  version = "0.1.1"\n  [tool.example]\nversion = "9.9.9"\n' in edge_out
        assert rel_mod.tomllib.loads(edge_out)["project"]["version"] == "0.1.1"
        assert rel_mod.main(prep_argv) == 0
        ver2, errs2 = rel_mod.check_repo(root, expect_tag="v0.1.1")
        assert ver2 == rel_mod.SemVer(0, 1, 1) and not errs2, errs2
        assert "## [0.1.1] - 2026-12-10" in (root / "CHANGELOG.md").read_text(encoding="utf-8")
        # Decoy 1 at 0.1.1: live 0.1.0 + commented 0.1.1 must fail check_repo for 0.1.1.
        eval_init.write_text('__version__ = "0.1.0"\n# __version__ = "0.1.1"\n', encoding="utf-8")
        assert rel_mod.check_repo(root)[1], "commented 0.1.1 decoy must fail check_repo"
        assert rel_mod.check_repo(root, expect_tag="v0.1.1")[1], "decoy must fail tag check"
        prep_help = rel_mod.build_parser().format_help()
        assert "Atomically" in prep_help and "verify-live" in prep_help
        test_surface_and_atomic_and_pr_prep(rel_mod, seed_files)
    print(
        "[release-self-test] ok: lockstep, surfaces, atomic prepare, release-prep PR gate, "
        "and verify-live verified"
    )
    return 0


if __name__ == "__main__":
    import release as _release_mod

    raise SystemExit(run_self_test(_release_mod))
