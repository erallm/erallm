"""Hardening tests for installer crash/signal/startup safety, release integrity, and website surfaces."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _release_surfaces as release_surfaces  # noqa: E402
import reconcile_release_assets as reconcile_mod  # noqa: E402
import release as release_mod  # noqa: E402
import test_distribution as dist_tests  # noqa: E402


def _seed_prior_cuda_install(dest: Path) -> None:
    (dest / "lib").mkdir(parents=True, exist_ok=True)
    (dest / "erallm").write_text(
        "#!/usr/bin/env bash\necho 'erallm 0.3.0 (prior)'\n", encoding="utf-8"
    )
    (dest / "erallm").chmod(0o755)
    (dest / "lib/libcublas.so.12").write_bytes(b"PRIOR_CUBLAS\n")
    (dest / "lib/libcublasLt.so.12").write_bytes(b"PRIOR_CUBLASLT\n")
    (dest / "lib/NVIDIA_CUDA_EULA.txt").write_bytes(b"PRIOR_EULA\n")


def test_install_sh_preserves_live_binary_on_sigterm_and_failed_restore(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    home.mkdir()
    dist_tests._seed_release_dir(rel, version="0.4.0")
    real_mv = shutil.which("mv") or "/bin/mv"

    # Case 1: SIGTERM delivered during Phase 2b swap of erallm -> trap restores prior live binary & libs.
    dest_sig = tmp_path / "sigterm-dest"
    _seed_prior_cuda_install(dest_sig)
    shim_sig = tmp_path / "shim-sig"
    shim_sig.mkdir()
    mv_sig = shim_sig / "mv"
    mv_sig.write_text(
        f"""#!/usr/bin/env bash
"{real_mv}" "$@" || exit $?
case "${{@: -1}}" in
  */erallm) kill -TERM "$PPID" ;;
esac
""",
        encoding="utf-8",
    )
    mv_sig.chmod(0o755)
    r_sig = dist_tests._run_install_sh(
        [
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--version",
            "0.4.0",
            "--cuda",
            "--local-dir",
            str(rel),
            "--install-dir",
            str(dest_sig),
            "--no-modify-path",
        ],
        home=home,
        extra_env={"PATH": f"{shim_sig}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
    )
    assert r_sig.returncode != 0
    assert (dest_sig / "erallm").is_file()
    assert "prior" in subprocess.check_output([str(dest_sig / "erallm"), "--version"], text=True)
    assert (dest_sig / "lib/libcublas.so.12").read_bytes() == b"PRIOR_CUBLAS\n"
    assert (dest_sig / "lib/libcublasLt.so.12").read_bytes() == b"PRIOR_CUBLASLT\n"

    # Case 2: Persistent restore failure on an already-mutated file AND same-PID retry ->
    # live erallm stays intact, AND two consecutive failures sharing `$$` preserve PRIOR_CUBLAS
    # in an exclusive backup directory without overwriting it.
    dest_fail = tmp_path / "restore-fail-dest"
    _seed_prior_cuda_install(dest_fail)
    shim_fail = tmp_path / "shim-fail"
    shim_fail.mkdir()
    mv_fail = shim_fail / "mv"
    mv_fail.write_text(
        f"""#!/usr/bin/env bash
case "$*" in
  *"erallm.new."*) exit 73 ;;
  *".erallm-backup-"*"-libcublas.so.12 "*) exit 75 ;;
esac
exec "{real_mv}" "$@"
""",
        encoding="utf-8",
    )
    mv_fail.chmod(0o755)
    retry_cmd = (
        f'set -- --os Linux --arch x86_64 --version 0.4.0 --cuda --local-dir "{rel}" '
        f'--install-dir "{dest_fail}" --no-modify-path; '
        f'(source "{REPO_ROOT / "scripts/install.sh"}"); rc1=$?; '
        f'(source "{REPO_ROOT / "scripts/install.sh"}"); rc2=$?; '
        f'printf "rc1=%s rc2=%s\\n" "$rc1" "$rc2"'
    )
    r_fail = subprocess.run(
        ["bash", "-c", retry_cmd],
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{shim_fail}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert "rc1=73 rc2=73" in r_fail.stdout, (r_fail.stdout, r_fail.stderr)
    assert (dest_fail / "erallm").is_file()
    assert "prior" in subprocess.check_output([str(dest_fail / "erallm"), "--version"], text=True)
    assert (dest_fail / "lib/libcublasLt.so.12").read_bytes() == b"PRIOR_CUBLASLT\n"
    baks = sorted(dest_fail.glob(".erallm-backup-*/*-libcublas.so.12"))
    assert len(baks) == 2, baks
    assert any(p.read_bytes() == b"PRIOR_CUBLAS\n" for p in baks)
    assert "original backup preserved at" in r_fail.stderr


def test_install_sh_blocks_incompatible_binary_before_commit(tmp_path: Path) -> None:
    rel = tmp_path / "rel-bad-glibc"
    home = tmp_path / "home"
    dest = tmp_path / "dest-live"
    home.mkdir()
    _seed_prior_cuda_install(dest)

    pkg = "erallm-v0.4.0-x86_64-unknown-linux-gnu-nocuda"
    archive = rel / f"{pkg}.tar.gz"
    sha = dist_tests._make_tar_gz(
        archive,
        {
            f"{pkg}/erallm": b"#!/bin/sh\necho 'GLIBC_2.39 not found' >&2\nexit 1\n",
            f"{pkg}/LICENSE": b"Apache-2.0\n",
        },
    )
    (rel / "SHA256SUMS.txt").write_text(f"{sha}  {archive.name}\n", encoding="utf-8")

    proc = dist_tests._run_install_sh(
        [
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--version",
            "0.4.0",
            "--nocuda",
            "--local-dir",
            str(rel),
            "--install-dir",
            str(dest),
            "--no-modify-path",
        ],
        home=home,
    )
    assert proc.returncode != 0
    assert "failed startup verification" in proc.stderr
    assert "glibc >= 2.39" in proc.stderr
    assert "cargo install --locked erallm" in proc.stderr
    # Working prior binary MUST remain completely untouched.
    assert "prior" in subprocess.check_output([str(dest / "erallm"), "--version"], text=True)


def test_device_gate_cli_rejects_h100_failed_archive_and_wrong_msl_sha(tmp_path: Path) -> None:
    sha = "a" * 40
    msl_path = REPO_ROOT / "runtime/crates/erallm-metal/shaders/MSL_MANIFEST.sha256"
    real_msl = hashlib.sha256(msl_path.read_bytes()).hexdigest()
    receipt_root = tmp_path / ".receipt-main"
    pub = receipt_root / "eval/published"
    (pub / "release_gates").mkdir(parents=True)

    for label, dev, arch_status, msl_digest, expect_ok in (
        ("valid-rtx4090", "NVIDIA GeForce RTX 4090", "pass", real_msl, True),
        ("cpu-rejected", "CPU", "pass", real_msl, False),
        ("h100-rejected", "NVIDIA H100", "pass", real_msl, False),
        ("failed-archived-json", "NVIDIA GeForce RTX 4090", "fail", real_msl, False),
        ("wrong-shader-hash", "NVIDIA GeForce RTX 4090", "pass", "1" * 64, False),
    ):
        c = {"device": dev, "status": "pass", "receipt_ref": "eval/published/cuda.json"}
        m = {
            "device": "Apple M4 Max",
            "status": "pass",
            "receipt_ref": "eval/published/metal.json",
            "shader_manifest_sha256": msl_digest,
            "shader_manifest_zero_ulp": True,
        }
        (pub / "cuda.json").write_text(
            json.dumps({**c, "commit_sha": sha, "status": arch_status}), encoding="utf-8"
        )
        (pub / "metal.json").write_text(
            json.dumps({**m, "commit_sha": sha, "status": arch_status}), encoding="utf-8"
        )
        (pub / "release_gates/v0.4.0.json").write_text(
            json.dumps(
                {
                    "version": "0.4.0",
                    "tag": "v0.4.0",
                    "commit_sha": sha,
                    "gates": {"cuda": c, "metal": m},
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/release.py"),
                "check-gates",
                "--repo",
                str(receipt_root),
                "--tag-repo",
                str(REPO_ROOT),
                "--version",
                "0.4.0",
                "--sha",
                sha,
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        out = json.loads(proc.stdout)
        assert (proc.returncode == 0) is expect_ok, f"{label}: {out}"
        assert out["ready"] is expect_ok, f"{label}: {out}"


def test_stable_release_pending_notes_refreshed_and_promotion_needs_no_rebuild(
    tmp_path: Path,
) -> None:
    gate_doc = {
        "version": "0.4.0",
        "tag": "v0.4.0",
        "commit_sha": "a" * 40,
        "receipt_manifest": "eval/published/release_gates/v0.4.0.json",
        "ready": True,
        "errors": [],
        "gates": {
            "cuda": {
                "device": "NVIDIA GeForce RTX 4090",
                "receipt_ref": "eval/published/cuda.json",
            },
            "metal": {
                "device": "Apple M4 Max",
                "shader_manifest_sha256": "c" * 64,
                "receipt_ref": "eval/published/metal.json",
            },
        },
    }
    asset_file = tmp_path / "erallm-v0.4.0-aarch64-apple-darwin.tar.gz"
    asset_file.write_bytes(b"original-tarball")
    asset_sha = hashlib.sha256(asset_file.read_bytes()).hexdigest()
    receipt_sha = "d" * 40

    # Existing stable release with body="PENDING" and valid receipts MUST refresh notes independently.
    plan = reconcile_mod.reconcile_existing_release(
        {
            "tag_name": "v0.4.0",
            "prerelease": False,
            "body": "PENDING",
            "assets": [
                {
                    "name": asset_file.name,
                    "state": "uploaded",
                    "size": asset_file.stat().st_size,
                    "digest": f"sha256:{asset_sha}",
                }
            ],
        },
        [asset_file],
        gate_ready=True,
        gate_doc=gate_doc,
        repo="erallm/erallm",
        commit_sha="a" * 40,
        receipt_sha=receipt_sha,
    )
    assert plan["should_promote"] is False
    assert plan["should_update_notes"] is True
    assert "PENDING" not in plan["updated_body"]
    assert (
        f"https://github.com/erallm/erallm/blob/{receipt_sha}/eval/published/cuda.json"
        in plan["updated_body"]
    )
    assert (
        f"https://github.com/erallm/erallm/blob/{receipt_sha}/eval/published/metal.json"
        in plan["updated_body"]
    )


def test_website_separates_benchmark_revision_from_release_version_and_platforms(
    tmp_path: Path,
) -> None:
    ed_030 = release_surfaces.plan_surface_edits(REPO_ROOT, release_mod.SemVer(0, 3, 0))
    ed_040 = release_surfaces.plan_surface_edits(REPO_ROOT, release_mod.SemVer(0, 4, 0))

    metrics_030 = ed_030[REPO_ROOT / "website/src/data/metrics.ts"]
    metrics_040 = ed_040[REPO_ROOT / "website/src/data/metrics.ts"]
    assert 'export const VERSION = "v0.3.0";' in metrics_030
    assert 'export const VERSION = "v0.4.0";' in metrics_040
    assert 'RTX4090_MEASURED = { version: "v0.3.0", git: "93ac691" }' in metrics_040
    assert "Linux x86_64 CUDA 12/nocuda" in metrics_040
    assert "Linux x86_64 CUDA 12/nocuda" not in metrics_030
    llms_040 = ed_040[REPO_ROOT / "website/public/llms.txt"]
    assert "## v0.3.0 release highlights (measured baseline)" in llms_040
    assert "What's new in v0.4.0" not in llms_040

    # promote-release workflow MUST set GH_REPO and pass --repo to gh release download/edit
    # because both checkouts live in subdirectories without a root .git directory.
    wf_text = (REPO_ROOT / ".github/workflows/release-binaries.yml").read_text(encoding="utf-8")
    promo_section = wf_text.split("  promote-release:", 1)[1]
    assert "GH_REPO: ${{ github.repository }}" in promo_section
    assert 'gh release download "$TAG" --repo "${GITHUB_REPOSITORY}"' in promo_section
    assert 'gh release edit "$TAG" --repo "${GITHUB_REPOSITORY}"' in promo_section

    # If bun + website/node_modules exist locally, render real React components for both 0.3.0 & 0.4.0.
    bun = shutil.which("bun")
    node_mods = REPO_ROOT / "website/node_modules"
    if not bun or not node_mods.is_dir():
        return

    site_dir = tmp_path / "site-ssr"
    (site_dir / "data").mkdir(parents=True)
    (site_dir / "components").mkdir(parents=True)
    shutil.copyfile(
        REPO_ROOT / "website/src/components/sections.tsx",
        site_dir / "components/sections.tsx",
    )
    os.symlink(node_mods, site_dir / "node_modules")

    for ver_label, metrics_src, expect_cuda in (
        ("v0.3.0", metrics_030, False),
        ("v0.4.0", metrics_040, True),
    ):
        (site_dir / "data/metrics.ts").write_text(metrics_src, encoding="utf-8")
        proc = subprocess.run(
            [
                bun,
                "--no-install",
                "-e",
                (
                    'import {renderToStaticMarkup as render} from "react-dom/server"; '
                    'import {Rtx4090, NextSteps} from "./components/sections.tsx"; '
                    "console.log(JSON.stringify({rtx: render(Rtx4090()), next: render(NextSteps())}));"
                ),
            ],
            cwd=str(site_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        rendered = json.loads(proc.stdout)
        # Benchmark attribution MUST remain bound to v0.3.0 (93ac691) even when VERSION is v0.4.0.
        assert "erallm v0.3.0 (93ac691)" in rendered["rtx"]
        assert "v0.4.0" not in rendered["rtx"]
        # Release card MUST track VERSION and version-derived platform list.
        assert f"{ver_label} live" in rendered["next"]
        if expect_cuda:
            assert "Linux x86_64 CUDA 12/nocuda" in rendered["next"]
        else:
            assert "Linux x86_64 CUDA 12/nocuda" not in rendered["next"]
            assert "Linux nocuda" in rendered["next"]


def test_install_sh_preserves_symlinks_on_sigterm(tmp_path: Path) -> None:
    rel = tmp_path / "rel-symlink"
    home = tmp_path / "home"
    home.mkdir()
    dist_tests._seed_release_dir(rel)
    real_mv = shutil.which("mv")
    real_ln = shutil.which("ln")
    assert real_mv and real_ln

    for physical_ln in (False, True):
        dest = tmp_path / f"dest-sym-{int(physical_ln)}"
        _seed_prior_cuda_install(dest)
        # Replace both erallm and companion libcublas.so.12 with relative symlinks.
        (dest / "erallm").rename(dest / "erallm.prior")
        (dest / "erallm").symlink_to("erallm.prior")
        (dest / "lib/libcublas.so.12").rename(dest / "lib/libcublas.prior")
        (dest / "lib/libcublas.so.12").symlink_to("libcublas.prior")

        shim = tmp_path / f"shim-sym-{int(physical_ln)}"
        shim.mkdir()
        if physical_ln:
            ln_shim = shim / "ln"
            ln_shim.write_text(
                f'#!/usr/bin/env bash\nfor a in "$@"; do\n  if [[ "$a" == "-s" ]]; then exec "{real_ln}" "$@"; fi\ndone\nexec "{real_ln}" -P "$@"\n',
                encoding="utf-8",
            )
            ln_shim.chmod(0o755)
        mv_shim = shim / "mv"
        mv_shim.write_text(
            f'#!/usr/bin/env bash\n"{real_mv}" "$@" || exit $?\ncase "$*" in *"erallm.new."*) kill -TERM "$PPID" ;; esac\n',
            encoding="utf-8",
        )
        mv_shim.chmod(0o755)

        r = dist_tests._run_install_sh(
            [
                "--os",
                "Linux",
                "--arch",
                "x86_64",
                "--version",
                "0.4.0",
                "--cuda",
                "--local-dir",
                str(rel),
                "--install-dir",
                str(dest),
                "--no-modify-path",
            ],
            home=home,
            extra_env={"PATH": f"{shim}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
        )
        assert r.returncode != 0
        assert (dest / "erallm").is_symlink()
        assert os.readlink(dest / "erallm") == "erallm.prior"
        assert "prior" in subprocess.check_output([str(dest / "erallm"), "--version"], text=True)
        assert (dest / "lib/libcublas.so.12").is_symlink()
        assert os.readlink(dest / "lib/libcublas.so.12") == "libcublas.prior"
        assert (dest / "lib/libcublas.so.12").read_bytes() == b"PRIOR_CUBLAS\n"
        assert not list(dest.glob(".erallm-backup-*")), list(dest.glob(".erallm-backup-*"))

    # Dangling symlink at live destination is also preserved intact on SIGTERM.
    dest_dang = tmp_path / "dest-dangling"
    _seed_prior_cuda_install(dest_dang)
    (dest_dang / "erallm").unlink()
    (dest_dang / "erallm").symlink_to("missing-target")
    shim_d = tmp_path / "shim-dang"
    shim_d.mkdir()
    mv_d = shim_d / "mv"
    mv_d.write_text(
        f'#!/usr/bin/env bash\n"{real_mv}" "$@" || exit $?\ncase "$*" in *"erallm.new."*) kill -TERM "$PPID" ;; esac\n',
        encoding="utf-8",
    )
    mv_d.chmod(0o755)
    r_d = dist_tests._run_install_sh(
        [
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--version",
            "0.4.0",
            "--cuda",
            "--local-dir",
            str(rel),
            "--install-dir",
            str(dest_dang),
            "--no-modify-path",
        ],
        home=home,
        extra_env={"PATH": f"{shim_d}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
    )
    assert r_d.returncode != 0
    assert (dest_dang / "erallm").is_symlink()
    assert os.readlink(dest_dang / "erallm") == "missing-target"
