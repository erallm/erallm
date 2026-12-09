"""CPU regression tests for site locks, NVML VRAM admission, read roots, and write scopes."""

from __future__ import annotations

import copy
import ctypes
import fcntl
import io
import json
import os
import sys
import types
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from erallm_quant import calib, cli, config, driver
from erallm_quant.config import PRESETS_DIR, SITE_ENV, SiteProfile, load_config, parse_config
from erallm_quant.driver import env_lock as driver_env_lock


def _make_local_site(scratch: Path) -> tuple[SiteProfile, Path]:
    cand = scratch / "cand_root"
    cache = scratch / "cache_root"
    research = scratch / "research"
    calib_dir = scratch / "calib"
    lock_p = scratch / "locks" / "gpu.lock"
    for d in (cand, cache, research, calib_dir, lock_p.parent):
        d.mkdir(parents=True, exist_ok=True)
    site_obj = {
        "schema_version": 1,
        "name": "locks_scopes_site",
        "vars": {
            "research_root": str(research),
            "calib_root": str(calib_dir),
            "cache_root": str(cache),
            "candidate_root": str(cand),
            "lock_path": str(lock_p),
        },
        "allowed_read_roots": [str(research), str(calib_dir)],
        "allowed_write_roots": [str(cand)],
        "allowed_cache_roots": [str(cache)],
        "allowed_lock_paths": [str(lock_p)],
        "forbidden_write_roots": [str(research), str(calib_dir)],
    }
    site_p = scratch / "site.json"
    site_p.write_text(json.dumps(site_obj, indent=2), encoding="utf-8")
    prof = SiteProfile(
        name=site_obj["name"],
        vars=tuple(sorted(site_obj["vars"].items())),
        allowed_read_roots=tuple(site_obj["allowed_read_roots"]),
        allowed_write_roots=tuple(site_obj["allowed_write_roots"]),
        allowed_cache_roots=tuple(site_obj["allowed_cache_roots"]),
        allowed_lock_paths=tuple(site_obj["allowed_lock_paths"]),
        forbidden_write_roots=tuple(site_obj["forbidden_write_roots"]),
    )
    return prof, site_p


def test_vram_admission_inside_lock_pynvml_ctypes_and_cli_exit75(tmp_path: Path) -> None:
    """VRAM admission runs inside flock via pynvml or ctypes libnvidia-ml; >1500 MiB yields exit 75."""
    site, site_p = _make_local_site(tmp_path)
    cfg = load_config(PRESETS_DIR / "3.3bpw.json", site=site)
    lock_file = Path(cfg.launch.lock_path)

    def _make_fake_pynvml(
        used_mib: float, *, fail_init: bool = False, check_lock_held: bool = False
    ) -> types.ModuleType:
        mod = types.ModuleType("pynvml")
        mod.seen_indices = []  # type: ignore[attr-defined]
        mod.seen_uuids = []  # type: ignore[attr-defined]
        mod.shutdown_called = False  # type: ignore[attr-defined]

        def _init() -> None:
            if check_lock_held:
                probe_fd = os.open(str(lock_file), os.O_RDWR)
                try:
                    try:
                        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        pass
                    else:
                        fcntl.flock(probe_fd, fcntl.LOCK_UN)
                        raise AssertionError("VRAM check ran BEFORE flock was acquired")
                finally:
                    os.close(probe_fd)
            if fail_init:
                raise RuntimeError("NVML init failed")

        def _by_idx(idx: int) -> str:
            mod.seen_indices.append(int(idx))  # type: ignore[attr-defined]
            return f"handle:{idx}"

        def _by_uuid(u: str | bytes) -> str:
            s = u.decode("utf-8") if isinstance(u, bytes) else str(u)
            mod.seen_uuids.append(s)  # type: ignore[attr-defined]
            return f"handle:{s}"

        def _mem_info(_h: Any) -> Any:
            total = 24 * 1024 * 1024 * 1024
            used = int(used_mib * 1024 * 1024)
            return types.SimpleNamespace(total=total, free=total - used, used=used)

        def _shutdown() -> None:
            mod.shutdown_called = True  # type: ignore[attr-defined]

        mod.nvmlInit = _init  # type: ignore[attr-defined]
        mod.nvmlDeviceGetHandleByIndex = _by_idx  # type: ignore[attr-defined]
        mod.nvmlDeviceGetHandleByUUID = _by_uuid  # type: ignore[attr-defined]
        mod.nvmlDeviceGetMemoryInfo = _mem_info  # type: ignore[attr-defined]
        mod.nvmlShutdown = _shutdown  # type: ignore[attr-defined]
        return mod

    # 1. Exact boundary 1500 MiB passes while lock is held and torch is absent.
    fake_ok = _make_fake_pynvml(1500.0, check_lock_held=True)
    with (
        mock.patch.dict(sys.modules, {"pynvml": fake_ok}),
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=False),
    ):
        os.environ.pop(driver_env_lock.VRAM_ADMISSION_ENV, None)
        with driver.acquire_site_lock(cfg) as lp:
            assert lp == lock_file.resolve()
    assert fake_ok.seen_indices == [2]  # type: ignore[attr-defined]
    assert fake_ok.shutdown_called  # type: ignore[attr-defined]

    # 2. >1500 MiB raises VramBusyError, releases flock, and CLI exits with EXIT_LOCK_BUSY (75).
    fake_busy = _make_fake_pynvml(1501.0, check_lock_held=True)
    with (
        mock.patch.dict(sys.modules, {"pynvml": fake_busy}),
        mock.patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        os.environ.pop(driver_env_lock.VRAM_ADMISSION_ENV, None)
        with pytest.raises(driver.VramBusyError), driver.acquire_site_lock(cfg):
            pass
        probe_fd = os.open(str(lock_file), os.O_RDWR)
        try:
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe_fd, fcntl.LOCK_UN)
        finally:
            os.close(probe_fd)

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc = cli.main(
                [
                    "run",
                    "--config",
                    str(PRESETS_DIR / "3.3bpw.json"),
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(tmp_path / "cand_root" / "vram_busy_out"),
                    "--stage",
                    "experts",
                    "--stop-after",
                    "pass1",
                    "--layers",
                    "0",
                ]
            )
        assert rc == driver.EXIT_LOCK_BUSY
        assert "1500" in err_buf.getvalue()

    # 3. Query failure aborts with VramQueryError (not exit 75).
    fake_fail = _make_fake_pynvml(0.0, fail_init=True)
    with (
        mock.patch.dict(sys.modules, {"pynvml": fake_fail}),
        pytest.raises(driver.VramQueryError),
        driver.acquire_site_lock(cfg),
    ):
        pass

    # 4. Fallback to ctypes libnvidia-ml.so.1 when pynvml is unavailable.
    class _FakeNvmlLib:
        def __init__(self, used_bytes: int, *, rc_mem: int = 0) -> None:
            self.used_bytes = used_bytes
            self.rc_mem = rc_mem
            self.inited = False
            self.shutdown = False
            self.seen_idx: list[int] = []

        def nvmlInit_v2(self) -> int:
            self.inited = True
            return 0

        def nvmlDeviceGetHandleByIndex_v2(self, idx: Any, out_h: Any) -> int:
            self.seen_idx.append(int(idx.value if hasattr(idx, "value") else idx))
            out_h._obj.value = 0x1234
            return 0

        def nvmlDeviceGetMemoryInfo(self, _h: Any, mem_ptr: Any) -> int:
            if self.rc_mem != 0:
                return self.rc_mem
            mem_ptr._obj.total = 24 * 1024 * 1024 * 1024
            mem_ptr._obj.used = self.used_bytes
            mem_ptr._obj.free = mem_ptr._obj.total - self.used_bytes
            return 0

        def nvmlShutdown(self) -> int:
            self.shutdown = True
            return 0

    lib_ok = _FakeNvmlLib(512 * 1024 * 1024)
    with (
        mock.patch.object(driver_env_lock, "try_import_pynvml", return_value=None),
        mock.patch.object(ctypes, "CDLL", return_value=lib_ok) as m_cdll,
        mock.patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        with driver.acquire_site_lock(cfg):
            pass
    m_cdll.assert_called_once_with("libnvidia-ml.so.1")
    assert lib_ok.inited and lib_ok.shutdown
    assert lib_ok.seen_idx == [0]

    for lib, exc_cls in (
        (_FakeNvmlLib(1600 * 1024 * 1024), driver.VramBusyError),
        (_FakeNvmlLib(0, rc_mem=9), driver.VramQueryError),
    ):
        with (
            mock.patch.object(driver_env_lock, "try_import_pynvml", return_value=None),
            mock.patch.object(ctypes, "CDLL", return_value=lib),
            pytest.raises(exc_cls),
            driver.acquire_site_lock(cfg),
        ):
            pass

    with (
        mock.patch.object(driver_env_lock, "try_import_pynvml", return_value=None),
        mock.patch.object(ctypes, "CDLL", side_effect=OSError("libnvidia-ml.so.1 not found")),
        pytest.raises(driver.VramQueryError),
        driver.acquire_site_lock(cfg),
    ):
        pass


def test_calib_and_manifest_paths_enforce_read_roots(tmp_path: Path) -> None:
    """Calibration loaders and path read guards reject symlink and out-of-root escapes."""
    outside_path = Path("/etc/hosts")
    assert outside_path.is_file()

    allowed_dir = tmp_path / "allowed_calib"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="allowed_read_roots"):
        calib._load_public_kld_16grams(outside_path, allowed_read_roots=(allowed_dir,))

    sym_kld = allowed_dir / "escape_kld.npz"
    sym_kld.symlink_to(outside_path)
    with pytest.raises(ValueError, match="allowed_read_roots"):
        calib._load_public_kld_16grams(sym_kld, allowed_read_roots=(allowed_dir,))

    fake_infra = allowed_dir / "infra"
    fake_infra.mkdir(parents=True, exist_ok=True)
    (fake_infra / "calib4x_ml_ids.npz").symlink_to(outside_path)
    with pytest.raises(ValueError, match="allowed_read_roots"):
        calib.load_calib4x_ml(fake_infra, allowed_read_roots=(allowed_dir,))
    with pytest.raises(ValueError, match="allowed_read_roots"):
        calib.select_calib_sequences_audited(fake_infra, 4, allowed_read_roots=(allowed_dir,))
    with pytest.raises(ValueError, match="allowed_read_roots"):
        config.check_read_path(outside_path, (allowed_dir,), "manifest_or_calib")


def test_cli_inproc_dry_run_dispatch_and_fcntl_flock(tmp_path: Path) -> None:
    """CLI dry-run, fcntl.flock contention/symlink rejection, and live in-process dispatch."""
    site, site_p = _make_local_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    lock_file = Path(site.vars_dict()["lock_path"])

    # 1. Dry-run succeeds without touching disk and enforces cross_layer all-layers check.
    for preset_name in ("4.2bpw.json", "3.3bpw.json"):
        out_dry = cand_root / f"dry_{preset_name[:-5]}"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "run",
                    "--config",
                    str(PRESETS_DIR / preset_name),
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(out_dry),
                    "--stage",
                    "experts",
                    "--dry-run",
                ]
            )
        assert rc == 0
        spec = json.loads(buf.getvalue())
        assert spec["lock_path"] == str(lock_file)
        assert spec["inprocess_experts"]["layers"] == list(range(40))
        assert not out_dry.exists()

    with pytest.raises(ValueError, match="all layers"):
        cli.main(
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "dry_partial"),
                "--stage",
                "experts",
                "--layers",
                "0,1",
                "--dry-run",
            ]
        )

    # 2. Direct fcntl.flock: acquires, blocks concurrent holder with LockBusyError, releases cleanly, rejects symlink.
    cfg_b = load_config(PRESETS_DIR / "3.3bpw.json", site=site)
    with mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=128.0):
        with driver.acquire_site_lock(cfg_b) as lp:
            assert lp == lock_file.resolve()
            with pytest.raises(driver.LockBusyError), driver.acquire_site_lock(cfg_b):
                pass
        with driver.acquire_site_lock(cfg_b):
            pass

    sym_lock = tmp_path / "sym.lock"
    sym_target = tmp_path / "sym_target.txt"
    sym_target.write_text("do not touch", encoding="utf-8")
    sym_lock.symlink_to(sym_target)
    sym_site = SiteProfile(
        name=site.name,
        vars=tuple((k, str(sym_lock) if k == "lock_path" else v) for k, v in site.vars),
        allowed_read_roots=site.allowed_read_roots,
        allowed_write_roots=site.allowed_write_roots,
        allowed_cache_roots=site.allowed_cache_roots,
        allowed_lock_paths=(str(sym_lock), str(sym_target)),
        forbidden_write_roots=site.forbidden_write_roots,
    )
    with pytest.raises(ValueError, match="symlink"):
        load_config(PRESETS_DIR / "3.3bpw.json", site=sym_site)
    # Also verify TOCTOU symlink swap after config load is rejected by acquire_site_lock.
    toctou_lock = tmp_path / "toctou.lock"
    toctou_site = SiteProfile(
        name=site.name,
        vars=tuple((k, str(toctou_lock) if k == "lock_path" else v) for k, v in site.vars),
        allowed_read_roots=site.allowed_read_roots,
        allowed_write_roots=site.allowed_write_roots,
        allowed_cache_roots=site.allowed_cache_roots,
        allowed_lock_paths=(str(toctou_lock), str(sym_target)),
        forbidden_write_roots=site.forbidden_write_roots,
    )
    cfg_sym = load_config(PRESETS_DIR / "3.3bpw.json", site=toctou_site)
    toctou_lock.symlink_to(sym_target)
    with pytest.raises(ValueError, match="symlink"), driver.acquire_site_lock(cfg_sym):
        pass

    # 3. External flock holder causes CLI exit 75 (EXIT_LOCK_BUSY).
    holder_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc_busy = cli.main(
                [
                    "run",
                    "--config",
                    str(PRESETS_DIR / "3.3bpw.json"),
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand_root / "busy_out"),
                    "--stage",
                    "experts",
                    "--stop-after",
                    "pass1",
                    "--layers",
                    "0,1",
                ]
            )
        assert rc_busy == driver.EXIT_LOCK_BUSY
        assert "lock" in err_buf.getvalue().lower()
    finally:
        fcntl.flock(holder_fd, fcntl.LOCK_UN)
        os.close(holder_fd)

    # 4. Unlocked live CLI dispatches directly to driver.run_experts(..., acquire_lock=True) and releases lock.
    seen_inproc: list[dict[str, Any]] = []

    def _fake_inproc(
        c: Any,
        *,
        out_dir: Path,
        arm_name: str | None = None,
        layers: Any = None,
        force: bool = False,
        acquire_lock: bool = True,
        stop_after: str | None = None,
    ) -> dict[str, Any]:
        with driver.acquire_site_lock(c):
            with pytest.raises(driver.LockBusyError), driver.acquire_site_lock(c):
                pass
            seen_inproc.append(
                {
                    "arm_name": arm_name,
                    "out_dir": Path(out_dir),
                    "layers": layers,
                    "force": force,
                    "acquire_lock": acquire_lock,
                    "stop_after": stop_after,
                }
            )
            return {
                "mode": "quant-experts",
                "arm_name": c.name,
                "total_units": 4768,
                "layers": {},
                "backends": {},
            }

    out_ok = cand_root / "inproc_ok"
    buf_ok = io.StringIO()
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=128.0),
        mock.patch.object(driver, "run_experts", side_effect=_fake_inproc),
        redirect_stdout(buf_ok),
    ):
        rc_ok = cli.main(
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(out_ok),
                "--stage",
                "experts",
                "--stop-after",
                "pass1",
                "--layers",
                "0,1",
                "--force",
            ]
        )
    assert rc_ok == 0
    assert len(seen_inproc) == 1
    assert seen_inproc[0]["out_dir"] == out_ok
    assert seen_inproc[0]["layers"] == "0,1"
    assert seen_inproc[0]["force"] and seen_inproc[0]["acquire_lock"]
    assert seen_inproc[0]["stop_after"] == "pass1"
    res_ok = json.loads(buf_ok.getvalue())
    assert res_ok["stages"] == ["experts"]
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=128.0),
        driver.acquire_site_lock(cfg_b),
    ):
        pass


def test_site_allowed_read_write_roots_enforced(tmp_path: Path) -> None:
    """Allowed read/write roots and forbidden write roots from SiteProfile are enforced."""
    good_site = SiteProfile(
        name="strict-site",
        vars=(
            ("cache_root", "/srv/s/cache"),
            ("calib_root", "/srv/s/calib"),
            ("candidate_root", "/srv/s/runs"),
            ("lock_path", "/srv/s/locks/s.lock"),
            ("research_root", "/srv/s/data"),
        ),
        allowed_read_roots=("/srv/s/data", "/srv/s/calib"),
        allowed_write_roots=("/srv/s/runs",),
        allowed_cache_roots=(
            "/srv/s/cache/_triton",
            "/srv/s/cache/_inductor",
            "/srv/s/cache/_torch_ext",
            "/srv/s/cache/_fast_viterbi",
            "/srv/s/cache/_cuda_cache",
        ),
        allowed_lock_paths=("/srv/s/locks/s.lock",),
        forbidden_write_roots=("/srv/s/data", "/srv/s/calib"),
    )
    cfg = load_config(PRESETS_DIR / "3.3bpw.json", site=good_site)
    assert cfg.launch.candidate_root == "/srv/s/runs"

    with pytest.raises(ValueError, match="allowed_write_roots"):
        load_config(
            PRESETS_DIR / "3.3bpw.json",
            site=good_site,
            overrides={"candidate_root": "/srv/other/runs"},
        )
    with pytest.raises(ValueError, match="allowed_read_roots"):
        load_config(
            PRESETS_DIR / "3.3bpw.json",
            site=good_site,
            overrides={"research_root": "/srv/other/data"},
        )

    bad_site_p = tmp_path / "bad_env_site.json"
    bad_site_p.write_text(
        json.dumps({"vars": {"lock_path": "/var/lock/wrong.lock"}}), encoding="utf-8"
    )
    good_site_p = tmp_path / "good_site.json"
    good_site_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "vars": good_site.vars_dict(),
                "allowed_read_roots": list(good_site.allowed_read_roots),
                "allowed_write_roots": list(good_site.allowed_write_roots),
                "allowed_cache_roots": list(good_site.allowed_cache_roots),
                "allowed_lock_paths": list(good_site.allowed_lock_paths),
                "forbidden_write_roots": list(good_site.forbidden_write_roots),
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {SITE_ENV: str(bad_site_p)}, clear=False):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "validate",
                    "--config",
                    str(PRESETS_DIR / "3.3bpw.json"),
                    "--site",
                    str(good_site_p),
                ]
            )
        assert rc == 0


def test_site_cache_and_lock_write_scopes_enforced() -> None:
    """Site schema enforces exact write scopes for cache dirs, lock path, and structural forbidden roots."""
    unscoped_site = SiteProfile(
        name="unscoped-site",
        vars=(
            ("cache_root", "/srv/s/readonly_cache"),
            ("calib_root", "/srv/s/calib"),
            ("candidate_root", "/srv/s/runs"),
            ("lock_path", "/var/lock/unscoped.lock"),
            ("research_root", "/srv/s/data"),
        ),
        allowed_read_roots=("/srv/s/data", "/srv/s/calib"),
        allowed_write_roots=("/srv/s/runs",),
        forbidden_write_roots=("/srv/s/data", "/srv/s/calib", "/srv/s/readonly_cache"),
    )
    with pytest.raises(ValueError, match=r"cache|allowed_write_roots|allowed_cache_roots|lock"):
        load_config(PRESETS_DIR / "3.3bpw.json", site=unscoped_site)

    scoped_site = SiteProfile(
        name="scoped-site",
        vars=(
            ("cache_root", "/srv/s/cache_parent"),
            ("calib_root", "/srv/s/calib"),
            ("candidate_root", "/srv/s/runs"),
            ("lock_path", "/srv/s/locks/s.lock"),
            ("research_root", "/srv/s/data"),
        ),
        allowed_read_roots=("/srv/s/data", "/srv/s/calib"),
        allowed_write_roots=("/srv/s/runs",),
        allowed_cache_roots=(
            "/srv/s/cache_parent/_triton",
            "/srv/s/cache_parent/_inductor",
            "/srv/s/cache_parent/_torch_ext",
            "/srv/s/cache_parent/_fast_viterbi",
            "/srv/s/cache_parent/_cuda_cache",
        ),
        allowed_lock_paths=("/srv/s/locks/s.lock",),
        forbidden_write_roots=("/srv/s/data/reference_model", "/srv/s/cache_parent"),
    )
    cfg = load_config(PRESETS_DIR / "3.3bpw.json", site=scoped_site)
    assert cfg.launch.lock_path == "/srv/s/locks/s.lock"

    with pytest.raises(ValueError, match="allowed_cache_roots"):
        load_config(
            PRESETS_DIR / "3.3bpw.json",
            site=scoped_site,
            overrides={"cache_root": "/srv/other/cache"},
        )

    raw_bad_env = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw_bad_env["launch"]["env"]["TRITON_CACHE_DIR"] = "${cache_root}/_escape"
    with pytest.raises(ValueError, match="allowed_cache_roots"):
        parse_config(raw_bad_env, site=scoped_site)

    for env_key in ("TORCH_EXTENSIONS_DIR", "FAST_VITERBI_CACHE"):
        raw_bad = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
        raw_bad["launch"]["env"][env_key] = "/srv/s/runs/unauthorized_cache"
        with pytest.raises(ValueError, match="allowed_cache_roots"):
            parse_config(raw_bad, site=scoped_site)

    with pytest.raises(ValueError, match="allowed_lock_paths"):
        load_config(
            PRESETS_DIR / "3.3bpw.json",
            site=scoped_site,
            overrides={"lock_path": "/srv/s/locks/other.lock"},
        )

    # Structural forbidden check still blocks bf16_dir even if misconfigured into allowed_cache_roots.
    bad_struct_site = SiteProfile(
        name="bad-struct",
        vars=scoped_site.vars,
        allowed_read_roots=scoped_site.allowed_read_roots,
        allowed_write_roots=scoped_site.allowed_write_roots,
        allowed_cache_roots=(*scoped_site.allowed_cache_roots, "/srv/s/data/reference_model"),
        allowed_lock_paths=scoped_site.allowed_lock_paths,
        forbidden_write_roots=scoped_site.forbidden_write_roots,
    )
    raw_bf16_cache = copy.deepcopy(
        json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    )
    raw_bf16_cache["launch"]["env"]["TRITON_CACHE_DIR"] = "${research_root}/reference_model"
    with pytest.raises(ValueError, match=r"forbidden|overlaps"):
        parse_config(raw_bf16_cache, site=bad_struct_site)


def test_vram_admission_env_and_kwarg_overrides(tmp_path: Path) -> None:
    """ERALLM_VRAM_ADMISSION_MAX_USED_MIB and explicit max_vram_used_mib override default 1500 MiB cap."""
    site, _ = _make_local_site(tmp_path)
    cfg = load_config(PRESETS_DIR / "3.3bpw.json", site=site)

    # Env override allows resident desktop/sidecar VRAM (e.g., 2654 MiB) under 3200 MiB cap.
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=2654.0),
        mock.patch.dict(os.environ, {driver_env_lock.VRAM_ADMISSION_ENV: "3200"}, clear=False),
        driver.acquire_site_lock(cfg) as lp,
    ):
        assert lp == Path(cfg.launch.lock_path).resolve()

    # Above env cap still fails closed with VramBusyError.
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=3201.0),
        mock.patch.dict(os.environ, {driver_env_lock.VRAM_ADMISSION_ENV: "3200"}, clear=False),
        pytest.raises(driver.VramBusyError, match="3200"),
        driver.acquire_site_lock(cfg),
    ):
        pass

    # Explicit kwarg takes precedence over env override.
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=2654.0),
        mock.patch.dict(os.environ, {driver_env_lock.VRAM_ADMISSION_ENV: "1000"}, clear=False),
        driver.acquire_site_lock(cfg, max_vram_used_mib=3000.0),
    ):
        pass

    # Invalid env values abort with VramQueryError (never silently fallback or exit 75).
    for bad_val in ("abc", "-1", "nan", "inf"):
        with (
            mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=0.0),
            mock.patch.dict(os.environ, {driver_env_lock.VRAM_ADMISSION_ENV: bad_val}, clear=False),
            pytest.raises(driver.VramQueryError, match=driver_env_lock.VRAM_ADMISSION_ENV),
            driver.acquire_site_lock(cfg),
        ):
            pass

    # Invalid explicit kwarg raises ValueError.
    for bad_kw in (True, -5.0, float("nan"), float("inf")):
        with (
            mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=0.0),
            pytest.raises(ValueError, match="max_used_mib"),
            driver.acquire_site_lock(cfg, max_vram_used_mib=bad_kw),
        ):
            pass
