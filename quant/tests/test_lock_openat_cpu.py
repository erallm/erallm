"""Lock-file opening via a `dir_fd` walk (no ancestor TOCTOU) and strict macOS root system-link allowance."""

from __future__ import annotations

import errno
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from erallm_quant.config import guards
from erallm_quant.driver import env_lock


def _outside_victim(tmp_path: Path) -> tuple[Path, Path]:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "site.lock"
    victim.write_text("keep-me\n", encoding="utf-8")
    return outside, victim


def test_open_lock_rejects_symlinked_ancestor_and_keeps_outside_file(tmp_path: Path) -> None:
    outside, victim = _outside_victim(tmp_path)
    locks = tmp_path / "locks"
    locks.mkdir()
    (locks / "swapped").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked or non-directory ancestor"):
        env_lock._open_lock_fd_nofollow(locks / "swapped" / "site.lock")
    assert victim.read_text(encoding="utf-8") == "keep-me\n"


def test_open_lock_rejects_symlinked_leaf(tmp_path: Path) -> None:
    _outside, victim = _outside_victim(tmp_path)
    locks = tmp_path / "locks"
    locks.mkdir()
    (locks / "site.lock").symlink_to(victim)
    with pytest.raises(ValueError, match="symlink target rejected"):
        env_lock._open_lock_fd_nofollow(locks / "site.lock")
    assert victim.read_text(encoding="utf-8") == "keep-me\n"


def test_open_lock_creates_missing_ancestors_one_level_at_a_time(tmp_path: Path) -> None:
    lock_p = tmp_path / "a" / "b" / "c" / "site.lock"
    fd = env_lock._open_lock_fd_nofollow(lock_p)
    try:
        os.write(fd, b"x")
    finally:
        os.close(fd)
    assert lock_p.read_bytes() == b"x"
    assert not any(p.is_symlink() for p in (tmp_path / "a", tmp_path / "a" / "b"))


def test_open_lock_requires_absolute_path() -> None:
    with pytest.raises(ValueError, match="absolute"):
        env_lock._open_lock_fd_nofollow(Path("relative") / "site.lock")


def test_acquire_site_lock_ancestor_swap_after_validation_never_truncates_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation passes, then an ancestor is swapped for a symlink before the open."""
    outside, victim = _outside_victim(tmp_path)
    locks = tmp_path / "locks"
    (locks / "gpu").mkdir(parents=True)
    lock_p = locks / "gpu" / "site.lock"

    def _validate_then_swap(raw: Path, *_a: object, **_k: object) -> Path:
        (locks / "gpu").rmdir()
        (locks / "gpu").symlink_to(outside, target_is_directory=True)
        return Path(raw)

    monkeypatch.setattr(env_lock, "check_lock_write_path", _validate_then_swap)
    monkeypatch.setattr(env_lock, "check_vram_admission", lambda _dev: None)
    cfg = SimpleNamespace(
        launch=SimpleNamespace(lock_path=str(lock_p)),
        forbidden_write_roots=lambda: (),
        site_allowed_lock_paths=(),
        site_allowed_write_roots=(),
        device="cpu",
    )
    with pytest.raises(ValueError, match="symlink"), env_lock.acquire_site_lock(cfg):  # type: ignore[arg-type]
        pass
    assert victim.read_text(encoding="utf-8") == "keep-me\n"


def test_acquire_site_lock_still_writes_holder_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_p = tmp_path / "locks" / "site.lock"
    monkeypatch.setattr(env_lock, "check_lock_write_path", lambda raw, *_a, **_k: Path(raw))
    monkeypatch.setattr(env_lock, "check_vram_admission", lambda _dev: None)
    cfg = SimpleNamespace(
        launch=SimpleNamespace(lock_path=str(lock_p)),
        forbidden_write_roots=lambda: (),
        site_allowed_lock_paths=(),
        site_allowed_write_roots=(),
        device="cpu",
    )
    with env_lock.acquire_site_lock(cfg) as held:  # type: ignore[arg-type]
        assert held == lock_p
        assert lock_p.read_text(encoding="utf-8").startswith(f"pid={os.getpid()} ")


def test_macos_root_system_link_requires_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guards.sys, "platform", "linux")
    assert guards._is_macos_root_system_link(Path("/var")) is False
    assert guards._is_macos_root_system_link(Path("/etc")) is False


def test_macos_root_system_link_rejects_unknown_top_level_names() -> None:
    for name in ("tmp", "home", "opt", "Users", "usr"):
        assert guards._is_macos_root_system_link(Path("/") / name) is False
    assert guards._is_macos_root_system_link(Path("/var") / "folders") is False
    assert frozenset({"var", "etc"}) == guards.MACOS_ROOT_SYSTEM_LINK_NAMES


def test_macos_root_system_link_allows_only_real_darwin_var() -> None:
    expected = sys.platform == "darwin" and Path("/var").is_symlink()
    assert guards._is_macos_root_system_link(Path("/var")) is expected


def test_open_root_child_dir_follows_only_allowed_system_links() -> None:
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        fd = env_lock._open_root_child_dir("var", root_fd, dir_flags)
        os.close(fd)
        tmp_name = "t" + "mp"
        if sys.platform == "darwin" and (Path("/") / tmp_name).is_symlink():
            with pytest.raises(OSError) as ei:
                env_lock._open_root_child_dir(tmp_name, root_fd, dir_flags)
            assert ei.value.errno in (errno.ELOOP, errno.ENOTDIR)
        else:
            fd = env_lock._open_root_child_dir(tmp_name, root_fd, dir_flags)
            os.close(fd)
    finally:
        os.close(root_fd)
