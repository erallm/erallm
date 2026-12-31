"""Offline 0-GPU verification suite for EraLLM distribution scripts, completions, SBOM, and audits."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import pty
import select
import shutil
import subprocess
import sys
import tarfile
import threading
import time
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


def _seed_release_dir(
    release_dir: Path, version: str = "0.4.0", *, include_linux_cuda: bool = True
) -> dict[str, str]:
    tag = f"v{version}"
    sums: dict[str, str] = {}
    targets = [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu-nocuda",
        "aarch64-unknown-linux-gnu-nocuda",
    ]
    if include_linux_cuda:
        targets.append("x86_64-unknown-linux-gnu-cuda12")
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
    if include_linux_cuda:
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
    expected_line = f"export PATH='{dest.resolve()}':\"$PATH\""
    assert zshrc.count(expected_line) == 1


def test_install_sh_safe_path_quoting_special_chars(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    dest = tmp_path / "literal $USD 'q'"
    home.mkdir()
    _seed_release_dir(rel)

    for shell_name, rc_name in (("zsh", ".zshrc"), ("bash", ".bashrc")):
        sh_bin = shutil.which(shell_name)
        if not sh_bin:
            continue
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
            extra_env={"SHELL": sh_bin},
        )
        assert res.returncode == 0, res.stderr
        probe = subprocess.run(
            [sh_bin, "-c", f'source "$HOME/{rc_name}" && command -v erallm && erallm'],
            capture_output=True,
            text=True,
            env={"HOME": str(home), "PATH": "/usr/bin:/bin", "USD": "EXPANDED_BUG"},
            check=False,
        )
        assert probe.returncode == 0, probe.stderr
        assert "EXPANDED_BUG" not in probe.stdout
        assert "erallm 0.4.0 (aarch64-apple-darwin)" in probe.stdout


def test_install_sh_bash_login_and_non_login_path(tmp_path: Path) -> None:
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        pytest.skip("bash not available")
        return
    rel = tmp_path / "release"
    _seed_release_dir(rel)

    def _run_bash(home: Path, flags: list[str], cmd: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [bash_bin, *flags, cmd],
            capture_output=True,
            text=True,
            env={"HOME": str(home), "SHELL": bash_bin, "PATH": "/usr/bin:/bin", "TERM": "xterm"},
            check=False,
        )

    # 1. Clean HOME: creates .bash_profile + .bashrc, works in both -ic and -ilc, reinstall idempotent.
    home_clean = tmp_path / "home_clean"
    home_clean.mkdir()
    dest = home_clean / ".local" / "bin"
    args = ["--version", "v0.4.0", "--local-dir", str(rel), "--os", "Darwin", "--arch", "arm64"]
    for _ in range(2):
        res = _run_install_sh(args, home=home_clean, extra_env={"SHELL": bash_bin})
        assert res.returncode == 0, res.stderr
        assert f"export PATH='{dest.resolve()}':\"$PATH\"" in res.stdout
    for rc in (".bash_profile", ".bashrc"):
        txt = (home_clean / rc).read_text(encoding="utf-8")
        assert txt.count(f"export PATH='{dest.resolve()}':\"$PATH\"") == 1
    for mode in (["-ic"], ["-ilc"]):
        p = _run_bash(home_clean, mode, "erallm --version")
        assert p.returncode == 0, f"{mode}: {p.stderr}"
        assert "erallm 0.4.0 (aarch64-apple-darwin)" in p.stdout

    # 2. Existing .profile (no .bash_profile/.bash_login): updates .profile without shadowing it.
    home_prof = tmp_path / "home_prof"
    home_prof.mkdir()
    (home_prof / ".profile").write_text("export EXISTING_PROFILE_MARKER=ok\n", encoding="utf-8")
    res = _run_install_sh(args, home=home_prof, extra_env={"SHELL": bash_bin})
    assert res.returncode == 0, res.stderr
    assert not (home_prof / ".bash_profile").exists()
    assert not (home_prof / ".bash_login").exists()
    p_login = _run_bash(home_prof, ["-ilc"], 'printf "%s|" "$EXISTING_PROFILE_MARKER"; erallm')
    assert p_login.returncode == 0, p_login.stderr
    assert "ok|erallm 0.4.0 (aarch64-apple-darwin)" in p_login.stdout
    assert _run_bash(home_prof, ["-ic"], "erallm").returncode == 0

    # 3. Existing .bash_login (no .bash_profile): updates .bash_login without shadowing it.
    home_bl = tmp_path / "home_bl"
    home_bl.mkdir()
    (home_bl / ".bash_login").write_text("export BL_MARKER=yes\n", encoding="utf-8")
    res = _run_install_sh(args, home=home_bl, extra_env={"SHELL": bash_bin})
    assert res.returncode == 0, res.stderr
    assert not (home_bl / ".bash_profile").exists()
    p_bl = _run_bash(home_bl, ["-ilc"], 'printf "%s|" "$BL_MARKER"; erallm')
    assert p_bl.returncode == 0, p_bl.stderr
    assert "yes|erallm 0.4.0 (aarch64-apple-darwin)" in p_bl.stdout

    # 4. --no-modify-path: writes no rc files, still prints quoted current-session PATH command.
    home_nomod = tmp_path / "home_nomod"
    home_nomod.mkdir()
    res = _run_install_sh(
        [*args, "--no-modify-path"], home=home_nomod, extra_env={"SHELL": bash_bin}
    )
    assert res.returncode == 0, res.stderr
    for rc in (".bashrc", ".bash_profile", ".bash_login", ".profile"):
        assert not (home_nomod / rc).exists()
    assert f"export PATH='{(home_nomod / '.local' / 'bin').resolve()}':\"$PATH\"" in res.stdout


def test_install_sh_linux_v030_nvidia_fallback_and_flag_conflicts(tmp_path: Path) -> None:
    rel_030 = tmp_path / "release-030"
    home = tmp_path / "home"
    shims = tmp_path / "shims"
    home.mkdir()
    shims.mkdir()
    _seed_release_dir(rel_030, version="0.3.0", include_linux_cuda=False)

    # Fake nvidia-smi and fake curl serving latest=v0.3.0 + local release files.
    fake_nv = shims / "nvidia-smi"
    fake_nv.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_nv.chmod(0o755)
    fake_curl = shims / "curl"
    fake_curl.write_text(
        f"""#!/usr/bin/env bash
out=""
url=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -H|--retry) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
if [[ "$url" == *"/releases/latest" ]]; then
  printf '{{"tag_name":"v0.3.0"}}\\n'
  exit 0
fi
fname="${{url##*/}}"
src="{rel_030}/$fname"
[[ -f "$src" ]] || exit 22
cp -f "$src" "$out"
""",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)
    shim_path = f"{shims}:{os.environ.get('PATH', '/usr/bin:/bin')}"

    # 1. Conflicting --cuda and --nocuda MUST exit 2.
    r_conflict = _run_install_sh(
        ["--version", "v0.3.0", "--local-dir", str(rel_030), "--cuda", "--nocuda"],
        home=home,
    )
    assert r_conflict.returncode == 2
    assert "mutually exclusive" in r_conflict.stderr

    # 2. Auto mode on NVIDIA host when latest=v0.3.0 MUST fall back cleanly to -nocuda with notice.
    dest_auto = tmp_path / "dest-auto-030"
    r_auto = _run_install_sh(
        [
            "--install-dir",
            str(dest_auto),
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--no-modify-path",
        ],
        home=home,
        extra_env={"PATH": shim_path},
    )
    assert r_auto.returncode == 0, r_auto.stderr
    assert "not available for v0.3.0" in r_auto.stderr
    assert "x86_64-unknown-linux-gnu-nocuda" in subprocess.check_output(
        [str(dest_auto / "erallm")], text=True
    )

    # 3. Explicit --cuda on v0.3.0 MUST fail with actionable guidance.
    dest_cuda = tmp_path / "dest-cuda-030"
    r_cuda = _run_install_sh(
        [
            "--version",
            "v0.3.0",
            "--local-dir",
            str(rel_030),
            "--install-dir",
            str(dest_cuda),
            "--os",
            "Linux",
            "--arch",
            "x86_64",
            "--cuda",
            "--no-modify-path",
        ],
        home=home,
    )
    assert r_cuda.returncode != 0
    assert "cargo install --locked erallm --features cuda" in r_cuda.stderr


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


def test_install_sh_atomic_cuda_rollback_on_copy_and_swap_failures(tmp_path: Path) -> None:
    rel = tmp_path / "release"
    home = tmp_path / "home"
    dest = tmp_path / "bin-cuda-upgrade"
    home.mkdir()
    (dest / "lib").mkdir(parents=True)
    _seed_release_dir(rel, version="0.4.0")

    def _seed_prior() -> None:
        (dest / "erallm").write_text("#!/usr/bin/env bash\necho prior-bin\n", encoding="utf-8")
        (dest / "erallm").chmod(0o755)
        (dest / "lib/libcublas.so.12").write_bytes(b"PRIOR_CUBLAS\n")
        (dest / "lib/libcublasLt.so.12").write_bytes(b"PRIOR_CUBLASLT\n")
        (dest / "lib/NVIDIA_CUDA_EULA.txt").write_bytes(b"PRIOR_EULA\n")

    def _assert_all_prior() -> None:
        assert "prior-bin" in (dest / "erallm").read_text(encoding="utf-8")
        assert (dest / "lib/libcublas.so.12").read_bytes() == b"PRIOR_CUBLAS\n"
        assert (dest / "lib/libcublasLt.so.12").read_bytes() == b"PRIOR_CUBLASLT\n"
        assert (dest / "lib/NVIDIA_CUDA_EULA.txt").read_bytes() == b"PRIOR_EULA\n"
        assert not list(dest.rglob("*.new.*"))
        assert not list(dest.rglob("*.bak.*"))
        assert not list(dest.glob(".erallm-stage-*"))

    # Case 1: cp fails with exit 73 on the 2nd library during Phase 1 staging -> zero live files touched.
    _seed_prior()
    cp_shim_dir = tmp_path / "cp-shim"
    cp_shim_dir.mkdir()
    real_cp = shutil.which("cp") or "/bin/cp"
    cp_shim = cp_shim_dir / "cp"
    cp_shim.write_text(
        f"""#!/usr/bin/env bash
for arg in "$@"; do
  if [[ "$arg" == *"libcublasLt.so.12.new."* ]]; then
    exit 73
  fi
done
exec "{real_cp}" "$@"
""",
        encoding="utf-8",
    )
    cp_shim.chmod(0o755)
    r_cp = _run_install_sh(
        [
            "--version",
            "v0.4.0",
            "--local-dir",
            str(rel),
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
        extra_env={"PATH": f"{cp_shim_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
    )
    assert r_cp.returncode == 73
    _assert_all_prior()

    # Case 2: mv fails mid-Phase 2 swap when moving erallm -> already-swapped libraries roll back cleanly.
    _seed_prior()
    mv_shim_dir = tmp_path / "mv-shim"
    mv_shim_dir.mkdir()
    real_mv = shutil.which("mv") or "/bin/mv"
    mv_shim = mv_shim_dir / "mv"
    mv_shim.write_text(
        f"""#!/usr/bin/env bash
for arg in "$@"; do
  if [[ "$arg" == *"erallm.new."* ]]; then
    exit 74
  fi
done
exec "{real_mv}" "$@"
""",
        encoding="utf-8",
    )
    mv_shim.chmod(0o755)
    r_mv = _run_install_sh(
        [
            "--version",
            "v0.4.0",
            "--local-dir",
            str(rel),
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
        extra_env={"PATH": f"{mv_shim_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
    )
    assert r_mv.returncode == 74
    _assert_all_prior()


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


def _extract_zsh_completion_script() -> str:
    src = (REPO_ROOT / "runtime/crates/erallm/src/completions.rs").read_text(encoding="utf-8")
    marker = 'const ZSH_COMPLETION: &str = r#"'
    start = src.index(marker) + len(marker)
    end = src.index('"#;', start)
    return src[start:end]


def _pty_complete_in_zsh(zdotdir: Path, zfunc: Path, prefix: str) -> str:
    (zdotdir / ".zshrc").write_text(
        f'fpath=("{zfunc}" $fpath)\nautoload -Uz compinit\ncompinit -D -u\nPROMPT="READY> "\nRPROMPT=""\n',
        encoding="utf-8",
    )
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        ["zsh", "-i"],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(zdotdir),
            "ZDOTDIR": str(zdotdir),
            "TERM": "xterm-256color",
        },
        close_fds=True,
    )
    os.close(slave_fd)

    try:
        ready_buf = b""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and b"READY> " not in ready_buf:
            if select.select([master_fd], [], [], 0.1)[0]:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                ready_buf += chunk
        os.write(master_fd, (prefix + "\t").encode("utf-8"))
        out = b""
        t1 = time.monotonic()
        while time.monotonic() - t1 < 2.0:
            if select.select([master_fd], [], [], 0.25)[0]:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                out += chunk
            elif out and time.monotonic() - t1 > 0.35:
                break
        os.write(master_fd, b"\x03exit\n")
        return out.decode("utf-8", errors="replace")
    finally:
        os.close(master_fd)
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_zsh_autoload_interactive_completions(tmp_path: Path) -> None:
    if not shutil.which("zsh"):
        pytest.skip("zsh not available on this host")
    zdotdir = tmp_path / "zdot"
    zfunc = tmp_path / "zfunc"
    zdotdir.mkdir()
    zfunc.mkdir()
    (zfunc / "_erallm").write_text(_extract_zsh_completion_script(), encoding="utf-8")

    # Verify first-Tab autoload completion for top-level subcommand and subcommand arguments.
    for prefix, expected in (
        ("erallm com", "completions"),
        ("erallm completions b", "bash"),
        ("erallm help s", "serve"),
        ("erallm run --bac", "--backend"),
    ):
        out = _pty_complete_in_zsh(zdotdir, zfunc, prefix)
        assert expected in out, f"zsh first-Tab completion failed for {prefix!r}; got:\n{out!r}"


def test_install_ps1_contract_and_optional_pwsh_parse() -> None:
    text = INSTALL_PS1.read_text(encoding="utf-8")
    assert "Set-StrictMode -Version Latest" in text
    assert "$matchedHashes" in text
    assert "$matches =" not in text
    assert "-ceq $FileName" in text
    assert "SHA256SUMS.txt" in text
    assert "cublas64_12.dll" in text and "cublasLt64_12.dll" in text
    assert "NVIDIA_CUDA_EULA.txt" in text
    assert ".erallm.exe.new.$RunId" in text
    assert ".erallm-backup-$RunId" in text
    assert "[System.IO.File]::Replace(" in text
    assert "[System.Management.Automation.Language.NullString]::Value" in text
    assert "$verifyExe" in text
    assert "original backup preserved" in text
    assert (REPO_ROOT / "scripts/tests/test_install_ps1.ps1").is_file()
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


def test_sbom_reconcile_and_audit_scripts_run_cleanly(tmp_path: Path) -> None:
    py = sys.executable
    sbom_path = tmp_path / "sbom.cdx.json"
    p_sbom = subprocess.run(
        [
            py,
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
    assert p_sbom.returncode == 0, p_sbom.stderr
    bom = json.loads(sbom_path.read_text(encoding="utf-8"))
    assert bom["bomFormat"] == "CycloneDX" and bom["specVersion"] == "1.5"

    for script_args in (
        ["scripts/gen_sbom.py", "--self-test", "--repo", str(REPO_ROOT)],
        ["scripts/reconcile_release_assets.py", "--self-test"],
        ["scripts/audit_python_deps.py", "--self-test"],
    ):
        p = subprocess.run(
            [py, str(REPO_ROOT / script_args[0]), *script_args[1:]],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == 0, p.stderr
