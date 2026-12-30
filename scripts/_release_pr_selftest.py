"""Surface, atomic rollback, strict release-prep PR, lockfile, and verify-live selftests."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from _release_pr_prep import LOCK_UV_PACKAGES, _check_lockfile_versions
from _release_surfaces import (
    LIVE_CRATES,
    LIVE_PYPI_PACKAGES,
    inspect_device_gate_receipts,
    plan_surface_edits,
    release_asset_names,
    verify_device_gate_receipts,
    verify_live_release,
)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _git(cwd: Path, *args: str) -> None:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr}"


def _make_cargo_lock(ws_ver: str, serde_ver: str = "1.0.228") -> str:
    blocks = ["version = 4\n"]
    blocks.append(
        f'[[package]]\nname = "serde"\nversion = "{serde_ver}"\n'
        'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
        'checksum = "deadbeef"\n'
    )
    for crate in LIVE_CRATES:
        blocks.append(f'[[package]]\nname = "{crate}"\nversion = "{ws_ver}"\n')
    return "\n".join(blocks)


def _make_uv_lock(ws_ver: str, numpy_ver: str = "2.4.6") -> str:
    blocks = ['version = 1\nrevision = 2\nrequires-python = ">=3.11"\n']
    blocks.append(
        f'[[package]]\nname = "numpy"\nversion = "{numpy_ver}"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
    )
    for pkg in LOCK_UV_PACKAGES:
        src = '{ virtual = "." }' if pkg == "erallm-workspace" else f'{{ editable = "{pkg}" }}'
        blocks.append(f'[[package]]\nname = "{pkg}"\nversion = "{ws_ver}"\nsource = {src}\n')
    return "\n".join(blocks)


def _fake_lock_runner(target_ver: str) -> Any:
    def _runner(cmd: list[str], cwd: Path) -> tuple[int, str]:
        if cmd[0] == "cargo":
            (cwd / "Cargo.lock").write_text(_make_cargo_lock(target_ver), encoding="utf-8")
        elif cmd[0] == "uv":
            (cwd / "uv.lock").write_text(_make_uv_lock(target_ver), encoding="utf-8")
        return 0, ""

    return _runner


def test_surface_and_atomic_and_pr_prep(rel_mod: Any, base_seed: dict[str, str]) -> None:
    # 1. Stale managed surfaces & forbidden unversioned tag links must fail check_repo.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / ".changesets").mkdir(parents=True)
        for rel, body in base_seed.items():
            _write_text(root / rel, body)
        assert not rel_mod.check_repo(root)[1]
        surface_muts = (
            ("README.md", "<sub>v0.1.0", "<sub>v0.0.9"),
            ("website/src/data/metrics.ts", 'VERSION = "v0.1.0"', 'VERSION = "v0.0.9"'),
            ("website/public/llms.txt", "## What's new in v0.1.0", "## What's new in v0.0.9"),
            ("docs/quickstart.md", "erallm 0.1.0", "erallm 0.0.9"),
            ("RELEASES.md", "### Active `0.1.x` Deprecations", "### Planned `v0.1.0` Deprecations"),
            ("CONTRIBUTING.md", "/releases)", "/releases/tag/v0.1.0)"),
            ("ROADMAP.md", "Live on [crates.io]", "Live at `v0.1.0` on [crates.io]"),
            ("docs/hf_model_cards/Demo-EraLLM-4.2bpw.md", "/releases)", "/releases/tag/v0.1.0)"),
        )
        for rel, old, new in surface_muts:
            p = root / rel
            orig = p.read_text(encoding="utf-8")
            assert old in orig, f"{rel} missing `{old}`"
            p.write_text(orig.replace(old, new, 1), encoding="utf-8")
            assert rel_mod.check_repo(root)[1], f"expected surface drift failure for {rel}"
            p.write_text(orig, encoding="utf-8")
        for missing_rel in ("README.md", "website/src/data/metrics.ts", "website/public/llms.txt"):
            p = root / missing_rel
            orig = p.read_text(encoding="utf-8")
            p.unlink()
            assert rel_mod.check_repo(root)[1], f"expected missing-file failure for {missing_rel}"
            p.write_text(orig, encoding="utf-8")

        # 2. prepare --dry-run enumerates __init__.py, lockfiles, and managed public surfaces;
        #    lock failure AND mid-transaction write-back/unlink failures roll back atomically.
        cs_file = root / ".changesets/bump-minor.md"
        _write_text(
            cs_file, "---\nbump: minor\ncategory: added\nscopes: [runtime]\n---\n\nAdd feature.\n"
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_dry = rel_mod.main(
                ["prepare", "--repo", str(root), "--date", "2026-12-10", "--dry-run"]
            )
        assert rc_dry == 0
        dry_out = buf.getvalue()
        for expected_path in (
            "python/erallm/src/erallm/__init__.py",
            "Cargo.lock",
            "uv.lock",
            "README.md",
            "RELEASES.md",
            "docs/quickstart.md",
            "website/public/llms.txt",
            "website/src/data/metrics.ts",
        ):
            assert expected_path in dry_out, f"dry-run output missing `{expected_path}`:\n{dry_out}"

        # Pre-existing fixed dotfile sentinel must NOT be clobbered by unique mkstemp paths.
        sentinel = root / ".Cargo.toml.release-staging"
        sentinel.write_text("do-not-clobber\n", encoding="utf-8")
        _write_text(root / "Cargo.lock", _make_cargo_lock("0.1.0"))
        _write_text(root / "uv.lock", _make_uv_lock("0.1.0"))

        snap = {
            rel: (root / rel).read_bytes()
            for rel in (*base_seed, "Cargo.lock", "uv.lock", ".changesets/bump-minor.md")
        }
        orig_runner = rel_mod._LOCK_RUNNER
        rel_mod._LOCK_RUNNER = lambda cmd, _cwd: (1, f"simulated failure in {cmd[0]}")
        try:
            rc_fail = rel_mod.main(["prepare", "--repo", str(root), "--date", "2026-12-10"])
        finally:
            rel_mod._LOCK_RUNNER = orig_runner
        assert rc_fail == 1
        for rel, raw in snap.items():
            assert (root / rel).read_bytes() == raw, f"atomic rollback failed for {rel}"

        # Lockfile verification inside `prepare`: tampered third-party dep OR deleted uv.lock
        # must fail cleanly and leave all files & fragments untouched.
        def _tampered_lock_runner(cmd: list[str], cwd: Path) -> tuple[int, str]:
            if cmd[0] == "cargo":
                (cwd / "Cargo.lock").write_text(
                    _make_cargo_lock("0.2.0", serde_ver="9.9.9"), encoding="utf-8"
                )
            elif cmd[0] == "uv":
                (cwd / "uv.lock").write_text(_make_uv_lock("0.2.0"), encoding="utf-8")
            return 0, ""

        def _missing_uv_runner(cmd: list[str], cwd: Path) -> tuple[int, str]:
            if cmd[0] == "cargo":
                (cwd / "Cargo.lock").write_text(_make_cargo_lock("0.2.0"), encoding="utf-8")
            elif cmd[0] == "uv":
                (cwd / "uv.lock").unlink(missing_ok=True)
            return 0, ""

        for bad_lock_runner in (_tampered_lock_runner, _missing_uv_runner):
            rel_mod._LOCK_RUNNER = bad_lock_runner
            try:
                assert rel_mod.main(["prepare", "--repo", str(root), "--date", "2026-12-10"]) == 1
            finally:
                rel_mod._LOCK_RUNNER = orig_runner
            for rel, raw in snap.items():
                assert (root / rel).read_bytes() == raw, f"lock rollback failed for {rel}"

        # Mid-transaction Phase C os.replace failure must restore all files & fragments via
        # metadata-only rename backups and leave zero .tmp/.bak files behind.
        real_replace = os.replace
        phase_c_hits = {"n": 0}

        def _flaky_commit_replace(src: Any, dst: Any) -> None:
            if str(src).endswith(".tmp"):
                phase_c_hits["n"] += 1
                if phase_c_hits["n"] == 3:
                    raise OSError("simulated disk error on 3rd commit replace")
            real_replace(src, dst)

        os.replace = _flaky_commit_replace  # type: ignore[assignment]
        try:
            rc_mid = rel_mod.main(
                ["prepare", "--repo", str(root), "--date", "2026-12-10", "--no-lock"]
            )
        finally:
            os.replace = real_replace
        assert rc_mid == 1
        for rel, raw in snap.items():
            assert (root / rel).read_bytes() == raw, f"mid-replace rollback failed for {rel}"
        assert sentinel.read_text(encoding="utf-8") == "do-not-clobber\n"
        assert not list(root.rglob("*.tmp")) and not list(root.rglob("*.bak"))

        # Rollback resilience: if restoring ONE file fails during rollback, ALL OTHER target files
        # and ALL .changesets/*.md fragments must STILL be restored cleanly.
        phase_c_hits["n"] = 0
        failed_restore = {"done": False}

        def _flaky_commit_and_one_restore(src: Any, dst: Any) -> None:
            if str(src).endswith(".tmp"):
                phase_c_hits["n"] += 1
                if phase_c_hits["n"] == 4:
                    raise OSError("simulated commit failure")
            elif (
                str(src).endswith(".bak")
                and Path(dst).name == "README.md"
                and not failed_restore["done"]
            ):
                failed_restore["done"] = True
                raise OSError("simulated single-file restore failure")
            real_replace(src, dst)

        os.replace = _flaky_commit_and_one_restore  # type: ignore[assignment]
        try:
            rc_res = rel_mod.main(
                ["prepare", "--repo", str(root), "--date", "2026-12-10", "--no-lock"]
            )
        finally:
            os.replace = real_replace
        assert rc_res == 1 and failed_restore["done"]
        for rel, raw in snap.items():
            if rel == "README.md":
                continue
            assert (root / rel).read_bytes() == raw, f"resilient rollback skipped {rel}"
        # Restore the intentionally failed README.md backup cleanly.
        for leftover in root.rglob("*.bak"):
            if leftover.name.startswith(".README.md."):
                real_replace(leftover, root / "README.md")
        assert (root / "README.md").read_bytes() == snap["README.md"]

    # 3. Direct lockfile checker must fail closed when lockfiles are missing.
    assert _check_lockfile_versions(None, None, None, None, "0.2.0")

    # 4. Git-backed strict release-prep PR checks: valid auto-exempt, patch 0.2.1 RELEASES.md pin
    #    agreement, and rejections for injected code, unrelated surface edits, and lockfile tampering.
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.invalid")
        (repo / ".changesets").mkdir(parents=True)
        for rel, body in base_seed.items():
            _write_text(repo / rel, body)
        _write_text(repo / "Cargo.lock", _make_cargo_lock("0.1.0"))
        _write_text(repo / "uv.lock", _make_uv_lock("0.1.0"))
        _write_text(
            repo / ".changesets/fix-a.md",
            "---\nbump: patch\ncategory: fixed\nscopes: [format]\n---\n\nFix A.\n",
        )
        _write_text(
            repo / ".changesets/feat-b.md",
            "---\nbump: minor\ncategory: added\nscopes: [runtime]\n---\n\nFeat B.\n",
        )
        _write_text(repo / "runtime/crates/erallm/src/main.rs", "fn main() {}\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "chore: seed base 0.1.0")

        def _run_check_pr() -> int:
            return int(
                rel_mod.main(
                    [
                        "check-pr",
                        "--repo",
                        str(repo),
                        "--base",
                        "main",
                        "--head",
                        "HEAD",
                        "--author",
                        "alice",
                    ]
                )
            )

        # Valid release-prep PR (0.1.0 -> 0.2.0) with synchronized lockfiles -> auto-exempt!
        _git(repo, "checkout", "-b", "release/v0.2.0")
        orig_runner = rel_mod._LOCK_RUNNER
        rel_mod._LOCK_RUNNER = _fake_lock_runner("0.2.0")
        try:
            assert rel_mod.main(["prepare", "--repo", str(repo), "--date", "2026-12-10"]) == 0
        finally:
            rel_mod._LOCK_RUNNER = orig_runner
        assert "| `0.2.x` | current | all (bugs and security) | superseded by `0.3.0` |" in (
            repo / "RELEASES.md"
        ).read_text(encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): prepare v0.2.0")
        assert _run_check_pr() == 0

        # Patch bump 0.2.0 -> 0.2.1: RELEASES.md and pyproject.toml MUST agree on >=0.2.1,<0.3.0.
        _git(repo, "checkout", "-b", "release/v0.2.1", "release/v0.2.0")
        _write_text(
            repo / ".changesets/patch-c.md",
            "---\nbump: patch\ncategory: fixed\nscopes: [runtime]\n---\n\nFix C.\n",
        )
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore: seed patch changeset")
        rel_mod._LOCK_RUNNER = _fake_lock_runner("0.2.1")
        try:
            assert rel_mod.main(["prepare", "--repo", str(repo), "--date", "2026-12-11"]) == 0
        finally:
            rel_mod._LOCK_RUNNER = orig_runner
        assert "erallm-format>=0.2.1,<0.3.0" in (repo / "RELEASES.md").read_text(encoding="utf-8")
        assert "erallm-format>=0.2.1,<0.3.0" in (repo / "eval/pyproject.toml").read_text(
            encoding="utf-8"
        )
        assert not rel_mod.check_repo(repo, expect_tag="v0.2.1")[1]

        # Spoof #1: extra code edit outside allowed paths -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-extra-code", "release/v0.2.0")
        _write_text(repo / "runtime/crates/erallm/src/main.rs", "fn main() { /* sneaked */ }\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): prepare v0.2.0")
        assert _run_check_pr() == 1

        # Spoof #2: executable Python injected into allowed __init__.py -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-init-code", "release/v0.2.0")
        init_p = repo / "python/erallm/src/erallm/__init__.py"
        init_p.write_text(init_p.read_text("utf-8") + 'print("sneaked")\n', encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): init injection")
        assert _run_check_pr() == 1

        # Spoof #3: unrelated prose edit inside allowed README.md -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-readme-edit", "release/v0.2.0")
        rm_p = repo / "README.md"
        rm_p.write_text(rm_p.read_text("utf-8") + "Sneaked note.\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): readme injection")
        assert _run_check_pr() == 1

        # Spoof #4: partial fragment deletion -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-partial-cs", "release/v0.2.0")
        _write_text(
            repo / ".changesets/fix-a.md",
            "---\nbump: patch\ncategory: fixed\nscopes: [format]\n---\n\nFix A.\n",
        )
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): partial")
        assert _run_check_pr() == 1

        # Spoof #5: tampered CHANGELOG.md -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-changelog", "release/v0.2.0")
        cl_p = repo / "CHANGELOG.md"
        cl_p.write_text(
            cl_p.read_text(encoding="utf-8").replace("Feat B.", "Tampered."), encoding="utf-8"
        )
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): tampered changelog")
        assert _run_check_pr() == 1

        # Spoof #6: third-party dependency mutation in Cargo.lock -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-cargo-lock", "release/v0.2.0")
        _write_text(repo / "Cargo.lock", _make_cargo_lock("0.2.0", serde_ver="1.0.999"))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): sneaked cargo dep")
        assert _run_check_pr() == 1

        # Spoof #7: third-party dependency mutation in uv.lock -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-uv-lock", "release/v0.2.0")
        _write_text(repo / "uv.lock", _make_uv_lock("0.2.0", numpy_ver="9.9.9"))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): sneaked uv dep")
        assert _run_check_pr() == 1

        # Spoof #8: deleted Cargo.lock -> MUST FAIL.
        _git(repo, "checkout", "-b", "spoof-missing-lock", "release/v0.2.0")
        (repo / "Cargo.lock").unlink()
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): deleted lockfile")
        assert _run_check_pr() == 1

        # Spoof #9: CRLF line-ending diff in allowed file -> MUST FAIL byte-for-byte comparison.
        _git(repo, "checkout", "-b", "spoof-crlf", "release/v0.2.0")
        rm_p = repo / "README.md"
        rm_p.write_bytes(rm_p.read_bytes().replace(b"\n", b"\r\n"))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "chore(release): crlf line endings")
        assert _run_check_pr() == 1

    # 5. Mocked verify_live_release: green receipt, stale surface, yanked PyPI, boundary check,
    #    draft/prerelease, 0-byte starter assets, SHA256SUMS integrity, and 0.4.0 Linux CUDA assets.
    def _mock_ok(ver: str) -> Any:
        tag = f"v{ver}"
        expected = sorted(release_asset_names(ver))
        digests = {
            name: f"{i:064x}" for i, name in enumerate(expected, 1) if name != "SHA256SUMS.txt"
        }
        sums_body = "\n".join(f"{digests[n]}  {n}" for n in sorted(digests)) + "\n"
        sums_sha = hashlib.sha256(sums_body.encode("utf-8")).hexdigest()
        sums_url = f"https://github.com/erallm/erallm/releases/download/{tag}/SHA256SUMS.txt"

        def _fetch(url: str, _timeout: float) -> tuple[int, str]:
            if url == sums_url:
                return 200, sums_body
            if "api.github.com" in url:
                assets = []
                for name in expected:
                    entry: dict[str, Any] = {
                        "name": name,
                        "state": "uploaded",
                        "size": 1024,
                        "browser_download_url": (
                            f"https://github.com/erallm/erallm/releases/download/{tag}/{name}"
                        ),
                    }
                    if name == "SHA256SUMS.txt":
                        entry["digest"] = f"sha256:{sums_sha}"
                    elif name in digests:
                        entry["digest"] = f"sha256:{digests[name]}"
                    assets.append(entry)
                return 200, json.dumps(
                    {"tag_name": tag, "draft": False, "prerelease": False, "assets": assets}
                )
            if "crates.io" in url:
                return 200, json.dumps({"version": {"num": ver, "yanked": False}})
            if "pypi.org" in url:
                return 200, json.dumps(
                    {
                        "info": {"version": ver, "yanked": False},
                        "urls": [
                            {
                                "filename": f"pkg-{ver}.whl",
                                "url": f"https://files.pythonhosted.org/pkg-{ver}.whl",
                                "yanked": False,
                            }
                        ],
                    }
                )
            if "sitemap.xml" in url:
                return 200, "<url><loc>https://erallm.dev/</loc></url>"
            return 200, f"{tag} https://github.com/erallm/erallm/releases/tag/{tag}"

        return _fetch

    ok_f = _mock_ok("0.3.0")
    ok_rec = verify_live_release("0.3.0", fetch_fn=ok_f)
    assert (
        ok_rec["ok"] is True
        and len(ok_rec["checks"]) == 1 + len(LIVE_CRATES) + len(LIVE_PYPI_PACKAGES) + 4
    )

    # Draft, prerelease, 0-byte starter asset, or corrupt SHA256SUMS.txt MUST fail github-release.
    def _mutate_gh(fn: Any, base_fn: Any = ok_f) -> Any:
        def _wrapped(url: str, timeout: float) -> tuple[int, str]:
            st, body = base_fn(url, timeout)
            if "api.github.com" in url:
                payload = json.loads(body)
                fn(payload)
                return st, json.dumps(payload)
            return st, body

        return _wrapped

    for label, mut in (
        ("draft", lambda p: p.__setitem__("draft", True)),
        ("prerelease", lambda p: p.__setitem__("prerelease", True)),
        ("starter-0b", lambda p: p["assets"][0].update({"state": "starter", "size": 0})),
        ("zero-size", lambda p: p["assets"][0].update({"size": 0})),
        (
            "digest-mismatch",
            lambda p: next(a for a in p["assets"] if a["name"] != "SHA256SUMS.txt").update(
                {"digest": "sha256:" + "f" * 64}
            ),
        ),
        (
            "sums-digest-mismatch",
            lambda p: next(a for a in p["assets"] if a["name"] == "SHA256SUMS.txt").update(
                {"digest": "sha256:" + "f" * 64}
            ),
        ),
    ):
        m_rec = verify_live_release("0.3.0", fetch_fn=_mutate_gh(mut))
        assert m_rec["ok"] is False and any(
            c["surface"] == "github-release" and not c["ok"] for c in m_rec["checks"]
        ), f"expected github-release failure for {label}: {m_rec['checks']}"

    # allow_prerelease=True permits prerelease=True when assets & SHA256SUMS are valid.
    pre_ok = verify_live_release(
        "0.3.0",
        fetch_fn=_mutate_gh(lambda p: p.__setitem__("prerelease", True)),
        allow_prerelease=True,
    )
    assert pre_ok["ok"] is True, pre_ok["checks"]

    # Corrupt SHA256SUMS.txt MUST fail github-release.
    bad_sums_rec = verify_live_release(
        "0.3.0",
        fetch_fn=lambda u, t: (
            (200, "not-a-checksum\n") if u.endswith("SHA256SUMS.txt") else ok_f(u, t)
        ),
    )
    assert bad_sums_rec["ok"] is False and any(
        c["surface"] == "github-release" and not c["ok"] for c in bad_sums_rec["checks"]
    )

    # 0.4.0+ requires Linux CUDA 12 binary + companion runtime + CycloneDX SBOM assets.
    ok_040 = _mock_ok("0.4.0")
    assert verify_live_release("0.4.0", fetch_fn=ok_040)["ok"] is True
    for req_040 in (
        "erallm-v0.4.0-x86_64-unknown-linux-gnu-cuda12.tar.gz",
        "erallm-v0.4.0-x86_64-unknown-linux-gnu-cuda12-runtime.tar.gz",
        "erallm-v0.4.0-sbom.cdx.json",
    ):
        miss_040 = verify_live_release(
            "0.4.0",
            fetch_fn=_mutate_gh(
                lambda p, drop=req_040: p.__setitem__(
                    "assets", [a for a in p["assets"] if a["name"] != drop]
                ),
                base_fn=ok_040,
            ),
        )
        assert miss_040["ok"] is False and any(
            c["surface"] == "github-release" and req_040 in c["detail"] for c in miss_040["checks"]
        )

    # 6. ADR-0005 / ADR-0007 device gate receipt verifier & version-derived surface matrix.
    with tempfile.TemporaryDirectory() as td:
        groot = Path(td)
        ok_g, errs_g = verify_device_gate_receipts(groot, "0.4.0")
        assert not ok_g and errs_g
        sha_ok = "a" * 40
        msl_sha = "1" * 64
        cuda_ref = "eval/published/results/v0.4.0-cuda.json"
        metal_ref = "eval/published/results/v0.4.0-metal.json"
        _write_text(groot / cuda_ref, '{"ok": true}\n')
        _write_text(groot / metal_ref, '{"ok": true}\n')
        valid_receipt: dict[str, Any] = {
            "version": "0.4.0",
            "tag": "v0.4.0",
            "commit_sha": sha_ok,
            "gates": {
                "cuda": {
                    "status": "pass",
                    "device": "NVIDIA GeForce RTX 4090",
                    "receipt_ref": cuda_ref,
                },
                "metal": {
                    "status": "pass",
                    "device": "Apple M3 Max",
                    "shader_manifest_zero_ulp": True,
                    "shader_manifest_sha256": msl_sha,
                    "receipt_ref": metal_ref,
                },
            },
        }
        receipt_file = groot / "eval/published/release_gates/v0.4.0.json"
        _write_text(receipt_file, json.dumps(valid_receipt))
        assert verify_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok) == (True, [])
        info = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert info["ready"] is True and info["gates"]["metal"]["shader_manifest_sha256"] == msl_sha
        assert not verify_device_gate_receipts(groot, "0.4.0", expected_sha="b" * 40)[0]

        # Negative cases: fake CPU devices, missing/escaping receipt_ref, missing shader_manifest_sha256.
        for mutate_name, bad_doc in (
            (
                "cpu-cuda",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {**valid_receipt["gates"]["cuda"], "device": "CPU"},
                    },
                },
            ),
            (
                "cpu-metal",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "metal": {**valid_receipt["gates"]["metal"], "device": "CPU"},
                    },
                },
            ),
            (
                "missing-ref",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {
                            **valid_receipt["gates"]["cuda"],
                            "receipt_ref": "eval/published/missing.json",
                        },
                    },
                },
            ),
            (
                "escape-ref",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "metal": {**valid_receipt["gates"]["metal"], "receipt_ref": "../README.md"},
                    },
                },
            ),
            (
                "bad-msl-sha",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "metal": {
                            **valid_receipt["gates"]["metal"],
                            "shader_manifest_sha256": "short",
                        },
                    },
                },
            ),
        ):
            _write_text(receipt_file, json.dumps(bad_doc))
            ok_bad, errs_bad = verify_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
            assert not ok_bad and errs_bad, f"expected device gate rejection for {mutate_name}"

        # Surface rules derive Linux CUDA platform claims from version (> 0.3.0 vs <= 0.3.0).
        sroot = groot / "surf"
        for rel, body in base_seed.items():
            _write_text(sroot / rel, body)
        ed_030 = plan_surface_edits(sroot, rel_mod.SemVer(0, 3, 0))
        assert "land in the next release" in ed_030[sroot / "README.md"]
        assert "Linux nocuda" in ed_030[sroot / "website/public/llms.txt"]
        ed_040 = plan_surface_edits(sroot, rel_mod.SemVer(0, 4, 0))
        assert "Linux x86_64 CUDA 12/`-nocuda`" in ed_040[sroot / "README.md"]
        assert "land in the next release" not in ed_040[sroot / "README.md"]
        assert "Linux x86_64 CUDA 12/nocuda" in ed_040[sroot / "website/public/llms.txt"]
        assert "CycloneDX SBOM" in ed_040[sroot / "website/public/llms.txt"]

    # Missing any Windows ZIP asset MUST fail github-release.
    for omitted in (
        "erallm-v0.3.0-x86_64-pc-windows-msvc-nocuda.zip",
        "erallm-v0.3.0-x86_64-pc-windows-msvc-cuda12.zip",
        "erallm-v0.3.0-x86_64-pc-windows-msvc-cuda12-runtime.zip",
    ):

        def _drop_win(url: str, timeout: float, drop: str = omitted) -> tuple[int, str]:
            st, body = ok_f(url, timeout)
            if "api.github.com" in url:
                payload = json.loads(body)
                payload["assets"] = [a for a in payload["assets"] if a["name"] != drop]
                return st, json.dumps(payload)
            return st, body

        w_rec = verify_live_release("0.3.0", fetch_fn=_drop_win)
        assert w_rec["ok"] is False and any(
            c["surface"] == "github-release" and not c["ok"] and omitted in c["detail"]
            for c in w_rec["checks"]
        ), w_rec["checks"]

    # Stale llms.txt fails.
    bad_rec = verify_live_release(
        "0.3.0",
        fetch_fn=lambda u, t: (200, "stale v0.1.4") if "llms.txt" in u else ok_f(u, t),
    )
    assert bad_rec["ok"] is False and any(
        c["surface"] == "site:llms.txt" and not c["ok"] for c in bad_rec["checks"]
    )

    # Yanked PyPI, missing `yanked` flag, empty `urls: [{}]`, or missing url/filename MUST fail.
    for yanked_body in (
        json.dumps(
            {
                "info": {"version": "0.3.0", "yanked": True},
                "urls": [
                    {
                        "filename": "erallm-0.3.0.whl",
                        "url": "https://files.pythonhosted.org/erallm-0.3.0.whl",
                        "yanked": False,
                    }
                ],
            }
        ),
        json.dumps(
            {
                "info": {"version": "0.3.0"},
                "urls": [
                    {
                        "filename": "erallm-0.3.0.whl",
                        "url": "https://files.pythonhosted.org/erallm-0.3.0.whl",
                        "yanked": False,
                    }
                ],
            }
        ),
        json.dumps(
            {
                "info": {"version": "0.3.0", "yanked": False},
                "urls": [
                    {
                        "filename": "erallm-0.3.0.whl",
                        "url": "https://files.pythonhosted.org/erallm-0.3.0.whl",
                        "yanked": True,
                    }
                ],
            }
        ),
        json.dumps({"info": {"version": "0.3.0", "yanked": False}, "urls": [{}]}),
        json.dumps(
            {
                "info": {"version": "0.3.0", "yanked": False},
                "urls": [
                    {
                        "filename": "erallm-0.3.0.whl",
                        "url": "https://files.pythonhosted.org/erallm-0.3.0.whl",
                    }
                ],
            }
        ),
        json.dumps({"info": {"version": "0.3.0", "yanked": False}, "urls": []}),
    ):
        y_rec = verify_live_release(
            "0.3.0",
            fetch_fn=lambda u, t, b=yanked_body: (
                (200, b) if "pypi.org/pypi/erallm/" in u else ok_f(u, t)
            ),
        )
        assert y_rec["ok"] is False and any(
            c["surface"] == "pypi:erallm" and not c["ok"] for c in y_rec["checks"]
        )

    # Strict version boundaries: `v0.2.10` must NOT match `v0.2.1`.
    ok_021 = _mock_ok("0.2.1")
    b_rec = verify_live_release(
        "0.2.1",
        fetch_fn=lambda u, t: (
            (200, "v0.2.10 https://github.com/erallm/erallm/releases/tag/v0.2.10")
            if ("erallm.dev" in u and "sitemap.xml" not in u) or "raw.githubusercontent.com" in u
            else ok_021(u, t)
        ),
    )
    assert b_rec["ok"] is False
    for surf in ("site:home", "site:llms.txt", "org:profile-readme"):
        assert any(c["surface"] == surf and not c["ok"] for c in b_rec["checks"]), b_rec["checks"]
