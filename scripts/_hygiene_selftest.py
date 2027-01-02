"""Synthetic negative/positive self-tests for `scripts/hygiene_checks.py`."""

from __future__ import annotations

import shutil
from pathlib import Path


def run_hygiene_self_test(root: Path) -> int:
    from hygiene_checks import (
        HARD_MAX_LINES,
        Report,
        _count_lines,
        check_dag,
        check_filesize,
        check_privacy_and_policy,
        check_py_imports,
        check_workflow,
    )

    base = root / "target/ref_audit/hygiene_selftest"
    if base.exists():
        shutil.rmtree(base)
    failures: list[str] = []

    def w(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def pad_py(ws_dir: Path, count: int = 22, *, prefix: str = "f") -> Path:
        for i in range(count):
            w(ws_dir / f"{prefix}{i}.py", "x = 1\n")
        return ws_dir

    # 1. Synthetic DAG violation (L0 -> L1 upward edge).
    ws = base / "dag_upward"
    w(ws / "Cargo.toml", '[workspace]\nmembers = ["format/rust", "runtime/crates/erallm-a"]\n')
    w(
        ws / "format/rust/Cargo.toml",
        '[package]\nname = "erallm-format"\n[dependencies]\nerallm-a = { workspace = true }\n',
    )
    w(ws / "runtime/crates/erallm-a/Cargo.toml", '[package]\nname = "erallm-a"\n')
    w(ws / "layers.tsv", "erallm-format 0\nerallm-a 1\n")
    if not check_dag(ws, ws / "layers.tsv", None, use_cargo_metadata=False).errors:
        failures.append("dag_upward: expected violation")

    # 2-17. Line-count edge cases, synthetic filesize checks (>= 10 files), and < 10 scan floor.
    line_cases = (
        (b"", 0),
        (b"x", 1),
        (b"x\n", 1),
        (b"x\ny", 2),
        (b"x\ny\n", 2),
        (b"a\nb\rc\n", 2),
    )
    for raw, want_n in line_cases:
        if (got_n := _count_lines(raw)) != want_n:
            failures.append(f"count_lines({raw!r}): expected {want_n}, got {got_n}")

    fs_ws = base / "fs_limit"
    for d in ("format", "quant", "runtime", "eval", "python", "scripts"):
        w(fs_ws / d / "ok.py", "x = 1\n" * 10)
    pad_py(fs_ws / "quant", 3, prefix="pad")
    w(fs_ws / "budget.tsv", "# 0 exceptions\n")
    expected_801 = [f"quant/big.py: {HARD_MAX_LINES + 1} lines > hard max {HARD_MAX_LINES}"]
    fs_cases = (
        ("fs_empty", b"", []),
        ("fs_800_lf", b"x = 1\n" * HARD_MAX_LINES, []),
        ("fs_800_unterm", b"x = 1\n" * (HARD_MAX_LINES - 1) + b"x = 1", []),
        ("fs_801_lf", b"x = 1\n" * (HARD_MAX_LINES + 1), expected_801),
        ("fs_801_unterm", b"x = 1\n" * HARD_MAX_LINES + b"x = 1", expected_801),
        ("fs_800_crlf", b"x = 1\r\n" * HARD_MAX_LINES, []),
        ("fs_801_crlf_unterm", b"x = 1\r\n" * HARD_MAX_LINES + b"x", expected_801),
        ("fs_801_trail_ws", b"x = 1\n" * HARD_MAX_LINES + b" ", expected_801),
        ("fs_801_trail_cr", b"x = 1\n" * HARD_MAX_LINES + b"\r", expected_801),
    )
    for cname, payload, expected in fs_cases:
        (fs_ws / "quant/big.py").write_bytes(payload)
        errs = check_filesize(fs_ws, fs_ws / "budget.tsv").errors
        if errs != expected:
            failures.append(f"{cname}: expected {expected}, got {errs}")

    floor_ws = base / "fs_floor"
    for d in ("format", "quant", "runtime", "eval", "python", "scripts"):
        w(floor_ws / d / "ok.py", "x = 1\n")
    pad_py(floor_ws / "quant", 3, prefix="pad")
    w(floor_ws / "budget.tsv", "# 0 exceptions\n")
    errs_floor = check_filesize(floor_ws, floor_ws / "budget.tsv").errors
    if errs_floor != ["filesize scanned floor failed (9 < 10)"]:
        failures.append(f"fs_floor: expected scan-floor violation, got {errs_floor}")

    # 18. Synthetic Python cross-context import violations (static + dynamic F09).
    for tag, code in (
        ("py_cross", "import erallm_quant\n"),
        ("py_dyn_im", "from importlib import import_module\nimport_module('erallm_quant')\n"),
        ("py_dyn_attr", "import importlib as il\nil.import_module('erallm_quant.cli')\n"),
        ("py_dyn_dunder", "__import__('erallm_eval')\n"),
    ):
        py_ws = base / tag
        w(py_ws / "format/python/src/bad.py", code)
        w(py_ws / "quant/src/ok.py", "import erallm_format\n")
        w(py_ws / "eval/src/ok.py", "import erallm_format\n")
        if not check_py_imports(py_ws).errors:
            failures.append(f"{tag}: expected cross-context import violation")

    # 19. Synthetic structural privacy leak violation.
    pr_ws = pad_py(base / "priv_leak")
    w(pr_ws / "leak.py", 'P = "/' + 'Users/someone/secret"\n')
    if not check_privacy_and_policy(pr_ws).errors:
        failures.append("priv_leak: expected violation")

    wt_ws = pad_py(base / "linked_worktree_ok")
    w(wt_ws / ".git", "gitdir: /" + "Users/someone/repo/.git/worktrees/x\n")
    if check_privacy_and_policy(wt_ws).errors:
        failures.append("linked_worktree_ok: unexpected violation on the worktree .git file")

    # 20-21. Synthetic private quant import violations (direct + relative `from . import`).
    priv_py = base / "py_priv_mod"
    w(priv_py / "format/python/src/ok.py", "x = 1\n")
    w(priv_py / "quant/src/bad.py", "import " + "import_" + "prod\n")
    w(priv_py / "eval/src/ok.py", "import erallm_format\n")
    if not check_py_imports(priv_py).errors:
        failures.append("py_priv_mod: expected violation")

    priv_rel = base / "py_priv_rel"
    w(priv_rel / "format/python/src/ok.py", "x = 1\n")
    w(priv_rel / "quant/src/bad.py", "from . import " + "import_" + "prod\n")
    w(priv_rel / "eval/src/ok.py", "import erallm_format\n")
    if not check_py_imports(priv_rel).errors:
        failures.append("py_priv_rel: expected violation on relative import")

    # 22-26. Synthetic RFC1918 IP violations across 10/8, 172.16/12, 192.168/16.
    rfc1918_cases = (
        ("rfc1918_10", "10" + ".24.8.1"),
        ("rfc1918_10_dot", "10" + ".0.0.1."),
        ("rfc1918_172_lo", "172" + ".16.4.9"),
        ("rfc1918_172_hi", "172" + ".31.255.1"),
        ("rfc1918_192", "192" + ".168.1.5"),
    )
    for cname, ip_str in rfc1918_cases:
        ip_ws = pad_py(base / cname)
        w(ip_ws / "host.py", f'HOST = "{ip_str}"\n')
        if not check_privacy_and_policy(ip_ws).errors:
            failures.append(f"{cname}: expected rfc1918-ip violation")

    # 27-28. Non-RFC1918 172.15/172.32 and Unicode-digit must not trigger false positives.
    ok_ip_ws = pad_py(base / "rfc1918_public_ok")
    w(ok_ip_ws / "pub.py", 'A = "172' + '.15.0.1"\nB = "172' + '.32.0.1"\n')
    if check_privacy_and_policy(ok_ip_ws).errors:
        failures.append("rfc1918_public_ok: unexpected violation on non-RFC1918 IP")

    uni_ws = pad_py(base / "rfc1918_unicode_ok")
    w(uni_ws / "uni.py", 'U = "10' + '.0.0.\u0661"\n')
    if check_privacy_and_policy(uni_ws).errors:
        failures.append("rfc1918_unicode_ok: unexpected violation on Unicode digit")

    # 29-30. Synthetic internal-codename leaks on public surfaces.
    for cname, sample in (
        ("pub_leak", "Use --" + "wa" + "ve3-dir or Q3" + "8_FLAG.\n"),
        ("pub_leak_under", "Set ERALLM_METAL_" + "WA" + "VE6_X=1.\n"),
    ):
        pub_ws = pad_py(base / cname)
        w(pub_ws / "README.md", sample)
        if not check_privacy_and_policy(pub_ws).errors:
            failures.append(f"{cname}: expected public-surface codename violation")

    # 31-32. F11: matrix runner allowlist rejects unlisted labels in matrix.<key> and matrix.include.
    for tag, strat in (
        ("matrix_list_bad", {"matrix": {"os": ["ubuntu-latest", "private-gpu-pool"]}}),
        (
            "matrix_inc_bad",
            {"matrix": {"include": [{"os": "macos-15"}, {"os": "private-gpu-pool"}]}},
        ),
    ):
        rep = Report("config")
        check_workflow(
            rep,
            ".github/workflows/demo.yml",
            {
                "on": ["push"],
                "permissions": {"contents": "read"},
                "concurrency": {"cancel-in-progress": True},
                "jobs": {
                    "t": {
                        "runs-on": "${{ matrix.os }}",
                        "strategy": strat,
                        "timeout-minutes": 10,
                        "steps": [],
                    }
                },
            },
        )
        if not rep.errors:
            failures.append(f"{tag}: expected unlisted matrix runner violation")

    # 33-36. Release publish event guard, pull_request_target checkout ban, and website build prune.
    rep_pub = Report("config")
    check_workflow(
        rep_pub,
        ".github/workflows/release-binaries.yml",
        {
            "on": {"push": {"tags": ["v*"]}, "workflow_dispatch": None},
            "permissions": {"contents": "read"},
            "concurrency": {"cancel-in-progress": False},
            "jobs": {
                "publish": {
                    "runs-on": "ubuntu-latest",
                    "if": "startsWith(github.ref, 'refs/tags/v')",
                    "timeout-minutes": 10,
                    "steps": [],
                }
            },
        },
    )
    if not rep_pub.errors:
        failures.append("release_publish_guard: expected missing github.event_name == 'push' error")

    rep_prt = Report("config")
    check_workflow(
        rep_prt,
        ".github/workflows/labeler.yml",
        {
            "on": {"pull_request_target": {}},
            "permissions": {"contents": "read"},
            "concurrency": {"cancel-in-progress": True},
            "jobs": {
                "label": {
                    "runs-on": "ubuntu-latest",
                    "permissions": {"contents": "read", "pull-requests": "write"},
                    "timeout-minutes": 5,
                    "steps": [{"uses": "actions/checkout@" + "a" * 40}],
                }
            },
        },
    )
    if not rep_prt.errors:
        failures.append("prt_checkout: expected pull_request_target checkout violation")

    web_gen_ws = pad_py(base / "website_gen_ok")
    for sub in ("node_modules", ".void", "dist", ".cloudflare"):
        w(web_gen_ws / "website" / sub / "gen.js", 'const p = "/' + 'tmp/build";\n')
    if check_privacy_and_policy(web_gen_ws).errors:
        failures.append("website_gen_ok: unexpected violation inside generated website dirs")

    web_src_ws = pad_py(base / "website_src_bad")
    w(web_src_ws / "website/src/bad.ts", 'const p = "/' + 'tmp/build";\n')
    if not check_privacy_and_policy(web_src_ws).errors:
        failures.append("website_src_bad: expected violation inside website/src")

    rev_tag_ws = pad_py(base / "rev_tag_bad")
    w(rev_tag_ws / "runtime/crates/erallm/src/x.rs", "// " + "As" + "tra R2 fix\n")
    if not check_privacy_and_policy(rev_tag_ws).errors:
        failures.append("rev_tag_bad: expected historical review tag violation in source")

    rev_py_fn = pad_py(base / "rev_py_fn_bad")
    w(
        rev_py_fn / "quant/tests/test_sample.py",
        "def test_" + "rou" + "nd1_review_regressions():\n    pass\n",
    )
    if not check_privacy_and_policy(rev_py_fn).errors:
        failures.append("rev_py_fn_bad: expected review-round test name violation in Python")

    rev_py_doc = pad_py(base / "rev_py_doc_bad")
    w(
        rev_py_doc / "quant/tests/test_sample.py",
        '"""' + "Rou" + 'nd 1 adversarial review findings."""\n',
    )
    if not check_privacy_and_policy(rev_py_doc).errors:
        failures.append("rev_py_doc_bad: expected review-round docstring violation in Python")

    rev_rs_abbr = pad_py(base / "rev_rs_abbr_bad")
    w(
        rev_rs_abbr / "runtime/crates/erallm/src/t.rs",
        "fn " + "r4_" + "regressions_example() {}\n",
    )
    if not check_privacy_and_policy(rev_rs_abbr).errors:
        failures.append("rev_rs_abbr_bad: expected abbreviated rN_regressions violation in Rust")

    rev_rs_sev = pad_py(base / "rev_rs_sev_bad")
    w(
        rev_rs_sev / "runtime/crates/erallm/src/s.rs",
        "// " + "R2 " + "Blocker 1 CPU regression\n",
    )
    if not check_privacy_and_policy(rev_rs_sev).errors:
        failures.append("rev_rs_sev_bad: expected explicit review severity label violation in Rust")

    for tag, wf_rel, step in (
        (
            "rel_cache_step",
            ".github/workflows/release-binaries.yml",
            {"uses": "actions/cache@" + "a" * 40},
        ),
        (
            "rel_gha_buildkit",
            ".github/workflows/release-containers.yml",
            {"uses": "docker/build-push-action@" + "a" * 40, "with": {"cache-from": "type=gha"}},
        ),
    ):
        rep_rc = Report("config")
        check_workflow(
            rep_rc,
            wf_rel,
            {
                "on": {"push": {"tags": ["v*"]}},
                "permissions": {"contents": "read"},
                "concurrency": {"cancel-in-progress": False},
                "jobs": {
                    "build": {"runs-on": "ubuntu-24.04", "timeout-minutes": 10, "steps": [step]}
                },
            },
        )
        if not rep_rc.errors:
            failures.append(f"{tag}: expected release cache violation")

    total = 31 + len(line_cases) + len(fs_cases)
    shutil.rmtree(base)
    for f in failures:
        print(f"  FAIL: {f}")
    print(
        f"[self-test] {'FAIL' if failures else 'ok'}: {total - len(failures)}/{total} synthetic violation tests passed"
    )
    return 1 if failures else 0
