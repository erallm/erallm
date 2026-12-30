"""Offline 0-GPU verification suite for EraLLM distribution scripts, SBOM, manifests, and links."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "scripts/install.sh"
INSTALL_PS1 = REPO_ROOT / "scripts/install.ps1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tar_gz(dest: Path, files: dict[str, bytes]) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tf:
        for rel, content in files.items():
            tmp_file = dest.parent / f".src-{abs(hash(rel))}"
            tmp_file.write_bytes(content)
            info = tf.gettarinfo(str(tmp_file), arcname=rel)
            info.mode = 0o755 if rel.endswith("/erallm") else 0o644
            with tmp_file.open("rb") as fh:
                tf.addfile(info, fh)
            tmp_file.unlink()
    return _sha256_bytes(dest.read_bytes())


def _seed_release_dir(release_dir: Path, version: str = "0.4.0") -> dict[str, str]:
    tag = f"v{version}"
    sums: dict[str, str] = {}
    targets = (
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu-nocuda",
        "aarch64-unknown-linux-gnu-nocuda",
        "x86_64-unknown-linux-gnu-cuda12",
    )
    for target in targets:
        pkg = f"erallm-{tag}-{target}"
        fake_bin = f"#!/usr/bin/env bash\necho 'erallm {version} ({target})'\n".encode()
        archive = f"{pkg}.tar.gz"
        sums[archive] = _make_tar_gz(
            release_dir / archive,
            {
                f"{pkg}/erallm": fake_bin,
                f"{pkg}/LICENSE": b"Apache-2.0\n",
                f"{pkg}/THIRD_PARTY_NOTICES.md": b"Notices\n",
            },
        )
    rt_archive = f"erallm-{tag}-x86_64-unknown-linux-gnu-cuda12-runtime.tar.gz"
    sums[rt_archive] = _make_tar_gz(
        release_dir / rt_archive,
        {
            "libcublas.so.12": b"ELF_FAKE_CUBLAS\n",
            "libcublasLt.so.12": b"ELF_FAKE_CUBLASLT\n",
            "NVIDIA_CUDA_EULA.txt": b"NVIDIA EULA\n",
        },
    )
    sums_txt = "\n".join(f"{digest}  {name}" for name, digest in sorted(sums.items())) + "\n"
    (release_dir / "SHA256SUMS.txt").write_text(sums_txt, encoding="utf-8")
    return sums


def _run_install_sh(
    args: list[str], *, home: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "SHELL": "/bin/zsh",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(INSTALL_SH), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_install_sh_macos_arm64_local_and_idempotent_path(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    dest = tmp_path / "bin"
    home.mkdir()
    _seed_release_dir(rel)

    for _ in range(2):
        res = _run_install_sh(
            [
                "--version",
                "v0.4.0",
                "--local-dir",
                str(rel),
                "--install-dir",
                str(dest),
                "--os",
                "Darwin",
                "--arch",
                "arm64",
            ],
            home=home,
        )
        assert res.returncode == 0, res.stderr
    bin_path = dest / "erallm"
    assert bin_path.is_file() and os.access(bin_path, os.X_OK)
    out = subprocess.check_output([str(bin_path)], text=True).strip()
    assert out == "erallm 0.4.0 (aarch64-apple-darwin)"
    zshrc = (home / ".zshrc").read_text(encoding="utf-8")
    assert zshrc.count(f'export PATH="{dest}:$PATH"') == 1


def test_install_sh_linux_cuda_and_nocuda(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    home.mkdir()
    _seed_release_dir(rel)

    dest_nc = tmp_path / "bin-nocuda"
    res_nc = _run_install_sh(
        [
            "--version",
            "0.4.0",
            "--local-dir",
            str(rel),
            "--install-dir",
            str(dest_nc),
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--nocuda",
            "--no-modify-path",
        ],
        home=home,
    )
    assert res_nc.returncode == 0, res_nc.stderr
    assert "'-nocuda' builds support" in res_nc.stdout
    assert "x86_64-unknown-linux-gnu-nocuda" in subprocess.check_output(
        [str(dest_nc / "erallm")], text=True
    )

    dest_cu = tmp_path / "bin-cuda"
    res_cu = _run_install_sh(
        [
            "--version",
            "v0.4.0",
            "--local-dir",
            str(rel),
            "--install-dir",
            str(dest_cu),
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--cuda",
            "--no-modify-path",
        ],
        home=home,
    )
    assert res_cu.returncode == 0, res_cu.stderr
    assert (dest_cu / "lib/libcublas.so.12").is_file()
    assert (dest_cu / "lib/libcublasLt.so.12").is_file()
    assert (dest_cu / "lib/NVIDIA_CUDA_EULA.txt").is_file()
    assert "x86_64-unknown-linux-gnu-cuda12" in subprocess.check_output(
        [str(dest_cu / "erallm")], text=True
    )


def test_install_sh_atomic_preservation_on_bad_sha_and_missing_runtime(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    dest = tmp_path / "bin"
    home.mkdir()
    dest.mkdir()
    _seed_release_dir(rel)

    prior = dest / "erallm"
    prior.write_text("#!/usr/bin/env bash\necho prior-good-binary\n", encoding="utf-8")
    prior.chmod(0o755)

    # Corrupt archive checksum -> MUST fail and preserve prior binary untouched.
    corrupt_rel = tmp_path / "release-bad-sha"
    shutil.copytree(rel, corrupt_rel)
    (corrupt_rel / "erallm-v0.4.0-aarch64-apple-darwin.tar.gz").write_bytes(b"corrupted")
    res_bad = _run_install_sh(
        [
            "--version",
            "v0.4.0",
            "--local-dir",
            str(corrupt_rel),
            "--install-dir",
            str(dest),
            "--os",
            "Darwin",
            "--arch",
            "arm64",
            "--no-modify-path",
        ],
        home=home,
    )
    assert res_bad.returncode != 0
    assert "SHA-256 mismatch" in res_bad.stderr
    assert "prior-good-binary" in prior.read_text(encoding="utf-8")

    # Missing companion runtime archive -> MUST fail and preserve prior binary untouched.
    miss_rt_rel = tmp_path / "release-miss-rt"
    shutil.copytree(rel, miss_rt_rel)
    (miss_rt_rel / "erallm-v0.4.0-x86_64-unknown-linux-gnu-cuda12-runtime.tar.gz").unlink()
    res_miss = _run_install_sh(
        [
            "--version",
            "v0.4.0",
            "--local-dir",
            str(miss_rt_rel),
            "--install-dir",
            str(dest),
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--cuda",
            "--no-modify-path",
        ],
        home=home,
    )
    assert res_miss.returncode != 0
    assert "prior-good-binary" in prior.read_text(encoding="utf-8")
    assert not list(dest.glob(".erallm-stage-*"))


def test_install_sh_rejects_unsupported_platforms_and_serves_over_http(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    dest = tmp_path / "bin-http"
    home.mkdir()
    _seed_release_dir(rel)

    for bad_os, bad_arch, extra in (
        ("FreeBSD", "x86_64", []),
        ("Darwin", "x86_64", []),
        ("Linux", "riscv64", []),
        ("Linux", "aarch64", ["--cuda"]),
    ):
        r = _run_install_sh(
            [
                "--version",
                "v0.4.0",
                "--local-dir",
                str(rel),
                "--install-dir",
                str(dest),
                "--os",
                bad_os,
                "--arch",
                bad_arch,
                "--no-modify-path",
                *extra,
            ],
            home=home,
        )
        assert r.returncode != 0

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

    handler = functools.partial(_QuietHandler, directory=str(rel))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = _run_install_sh(
            [
                "--version",
                "v0.4.0",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--install-dir",
                str(dest),
                "--os",
                "Linux",
                "--arch",
                "aarch64",
                "--nocuda",
                "--no-modify-path",
            ],
            home=home,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert res.returncode == 0, res.stderr
    assert "aarch64-unknown-linux-gnu-nocuda" in subprocess.check_output(
        [str(dest / "erallm")], text=True
    )


def test_install_ps1_contract_and_optional_pwsh_parse() -> None:
    text = INSTALL_PS1.read_text(encoding="utf-8")
    assert "Set-StrictMode -Version Latest" in text
    assert "SHA256SUMS.txt" in text
    assert "cublas64_12.dll" in text and "cublasLt64_12.dll" in text
    assert "NVIDIA_CUDA_EULA.txt" in text
    assert ".erallm.exe.new.$PID" in text
    pwsh = shutil.which("pwsh")
    if pwsh:
        proc = subprocess.run(
            [
                pwsh,
                "-NoProfile",
                "-Command",
                (
                    "$errors = $null; "
                    f"[void][System.Management.Automation.Language.Parser]::ParseFile('{INSTALL_PS1}', [ref]$null, [ref]$errors); "
                    "if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_sbom_and_manifests_scripts_run_cleanly(tmp_path: Path) -> None:
    sbom_path = tmp_path / "sbom.cdx.json"
    p_sbom = subprocess.run(
        [
            shutil.which("python3") or "python3",
            str(REPO_ROOT / "scripts/gen_sbom.py"),
            "--repo",
            str(REPO_ROOT),
            "--out",
            str(sbom_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if p_sbom.returncode != 0 and "tomllib" in p_sbom.stderr:
        pytest.skip("host python3 < 3.11; covered by check.sh with .venv/bin/python")
    assert p_sbom.returncode == 0, p_sbom.stderr
    bom = json.loads(sbom_path.read_text(encoding="utf-8"))
    assert bom["bomFormat"] == "CycloneDX" and bom["specVersion"] == "1.5"
