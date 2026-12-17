"""NVML VRAM admission, non-blocking `fcntl.flock` site lock, scoped in-proc env, and atomic file helpers."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import export, kernels
from erallm_quant._deps import try_import_pynvml
from erallm_quant._io import atomic_write_text as _atomic_write_text
from erallm_quant._io import file_sha256 as _sha256_file
from erallm_quant.config import (
    CACHE_ENV_KEYS,
    PATH_ENV_KEYS,
    REQUIRED_FAST_ENV_KEYS,
    RecipeConfig,
    check_cache_write_path,
    check_lock_write_path,
    check_read_path,
    check_write_path_strict,
    validate_safe_component,
)
from erallm_quant.config.guards import MACOS_ROOT_SYSTEM_LINK_NAMES

EXIT_LOCK_BUSY = 75
VRAM_ADMISSION_MAX_USED_MIB = 1500.0
VRAM_ADMISSION_ENV = "ERALLM_VRAM_ADMISSION_MAX_USED_MIB"
_STATE_MMAP_THRESHOLD_BYTES = 256 * 1024 * 1024


class LockBusyError(RuntimeError):
    """Raised when the site GPU lock file is already held by another process."""


class VramBusyError(RuntimeError):
    """Raised when the target GPU exceeds the VRAM admission ceiling."""


class VramQueryError(RuntimeError):
    """Raised when the NVML VRAM admission query fails (must abort, not exit 75)."""


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def _resolve_nvml_device_spec(device: str) -> tuple[str, int | str]:
    """Map a torch-style CUDA device string + `CUDA_VISIBLE_DEVICES` to an NVML index or UUID without initializing CUDA."""
    dev_s = str(device).strip()
    if dev_s == "cuda":
        logical_idx = 0
    elif dev_s.startswith("cuda:"):
        idx_s = dev_s.split(":", 1)[1].strip()
        try:
            logical_idx = int(idx_s)
        except ValueError as exc:
            raise VramQueryError(f"invalid CUDA device specifier {device!r}") from exc
        if logical_idx < 0:
            raise VramQueryError(f"negative CUDA device index in {device!r}")
    else:
        raise VramQueryError(f"expected CUDA device specifier, got {device!r}")

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return ("index", logical_idx)
    raw_items = [tok.strip() for tok in cvd.split(",") if tok.strip()]
    if not raw_items:
        raise VramQueryError(f"CUDA_VISIBLE_DEVICES={cvd!r} hides all CUDA devices")
    if logical_idx >= len(raw_items):
        raise VramQueryError(
            f"CUDA device {device!r} out of range for CUDA_VISIBLE_DEVICES={cvd!r}"
        )
    tok = raw_items[logical_idx]
    if tok.startswith(("GPU-", "MIG-")):
        return ("uuid", tok)
    try:
        phys_idx = int(tok)
    except ValueError as exc:
        raise VramQueryError(f"invalid CUDA_VISIBLE_DEVICES entry {tok!r}") from exc
    if phys_idx < 0:
        raise VramQueryError(f"CUDA_VISIBLE_DEVICES entry {tok!r} hides CUDA device {logical_idx}")
    return ("index", phys_idx)


def query_nvml_device_count() -> int:
    """Query CUDA GPU device count via NVML without initializing CUDA.

    Respects `CUDA_VISIBLE_DEVICES` (hiding all devices raises `VramQueryError`).
    Tries `pynvml` first, then falls back to `ctypes.CDLL("libnvidia-ml.so.1")`.
    """
    cvd_spec: tuple[str, int | str] | None = None
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        cvd_spec = _resolve_nvml_device_spec("cuda")

    pynvml = try_import_pynvml()

    count = 0
    if pynvml is not None:
        inited = False
        try:
            pynvml.nvmlInit()
            inited = True
            count = int(pynvml.nvmlDeviceGetCount())
        except VramQueryError:
            raise
        except Exception as exc:
            raise VramQueryError(f"NVML (pynvml) device-count query failed: {exc}") from exc
        finally:
            if inited:
                with contextlib.suppress(Exception):
                    pynvml.nvmlShutdown()
    else:
        lib = None
        inited = False
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            if init_fn is None:
                raise VramQueryError("libnvidia-ml.so.1 missing nvmlInit_v2/nvmlInit")
            rc = int(init_fn())
            if rc != 0:
                raise VramQueryError(f"nvmlInit failed with return code {rc}")
            inited = True
            get_cnt = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(
                lib, "nvmlDeviceGetCount", None
            )
            if get_cnt is None:
                raise VramQueryError(
                    "libnvidia-ml.so.1 missing nvmlDeviceGetCount_v2/nvmlDeviceGetCount"
                )
            c_cnt = ctypes.c_uint(0)
            rc = int(get_cnt(ctypes.byref(c_cnt)))
            if rc != 0:
                raise VramQueryError(f"nvmlDeviceGetCount failed with return code {rc}")
            count = int(c_cnt.value)
        except VramQueryError:
            raise
        except Exception as exc:
            raise VramQueryError(
                f"NVML (libnvidia-ml.so.1) device-count query failed: {exc}"
            ) from exc
        finally:
            if inited and lib is not None:
                shut_fn = getattr(lib, "nvmlShutdown", None)
                if shut_fn is not None:
                    with contextlib.suppress(Exception):
                        shut_fn()

    if count < 0:
        raise VramQueryError(f"NVML reported negative GPU count {count}")
    if cvd_spec is not None and cvd_spec[0] == "index" and int(cvd_spec[1]) >= count:
        raise VramQueryError(
            f"CUDA_VISIBLE_DEVICES selects physical index {cvd_spec[1]}, but NVML reports only {count} GPU(s)"
        )
    return count


def query_gpu_vram_used_mib(device: str = "cuda") -> float:
    """Query used VRAM in MiB via NVML without initializing CUDA.

    Tries `pynvml` first, then falls back to `ctypes.CDLL("libnvidia-ml.so.1")`.
    Any failure raises `VramQueryError`.
    """
    kind, ident = _resolve_nvml_device_spec(device)
    pynvml = try_import_pynvml()

    if pynvml is not None:
        inited = False
        try:
            pynvml.nvmlInit()
            inited = True
            if kind == "uuid":
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(str(ident))
                except TypeError:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(str(ident).encode("utf-8"))
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(ident))
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_bytes = int(info.used)
            if used_bytes < 0:
                raise VramQueryError(f"NVML reported negative used VRAM {used_bytes}")
            return used_bytes / float(1024 * 1024)
        except VramQueryError:
            raise
        except Exception as exc:
            raise VramQueryError(f"NVML (pynvml) VRAM query failed for {device!r}: {exc}") from exc
        finally:
            if inited:
                with contextlib.suppress(Exception):
                    pynvml.nvmlShutdown()

    lib = None
    inited = False
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
        if init_fn is None:
            raise VramQueryError("libnvidia-ml.so.1 missing nvmlInit_v2/nvmlInit")
        rc = int(init_fn())
        if rc != 0:
            raise VramQueryError(f"nvmlInit failed with return code {rc}")
        inited = True
        handle = ctypes.c_void_p()
        if kind == "uuid":
            get_h = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
            if get_h is None:
                raise VramQueryError("libnvidia-ml.so.1 missing nvmlDeviceGetHandleByUUID")
            rc = int(get_h(ctypes.c_char_p(str(ident).encode("utf-8")), ctypes.byref(handle)))
        else:
            get_h = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                lib, "nvmlDeviceGetHandleByIndex", None
            )
            if get_h is None:
                raise VramQueryError("libnvidia-ml.so.1 missing nvmlDeviceGetHandleByIndex")
            rc = int(get_h(ctypes.c_uint(int(ident)), ctypes.byref(handle)))
        if rc != 0:
            raise VramQueryError(f"nvmlDeviceGetHandle failed for {kind}={ident!r} (rc={rc})")
        get_mem = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
        if get_mem is None:
            raise VramQueryError("libnvidia-ml.so.1 missing nvmlDeviceGetMemoryInfo")
        mem = _NvmlMemory()
        rc = int(get_mem(handle, ctypes.byref(mem)))
        if rc != 0:
            raise VramQueryError(f"nvmlDeviceGetMemoryInfo failed for {device!r} (rc={rc})")
        return int(mem.used) / float(1024 * 1024)
    except VramQueryError:
        raise
    except Exception as exc:
        raise VramQueryError(
            f"NVML (libnvidia-ml.so.1) VRAM query failed for {device!r}: {exc}"
        ) from exc
    finally:
        if inited and lib is not None:
            shut_fn = getattr(lib, "nvmlShutdown", None)
            if shut_fn is not None:
                with contextlib.suppress(Exception):
                    shut_fn()


def _resolve_vram_admission_cap(max_used_mib: float | None) -> float:
    """Resolve VRAM admission cap (MiB): explicit argument > `ERALLM_VRAM_ADMISSION_MAX_USED_MIB` > default."""
    if max_used_mib is not None:
        if isinstance(max_used_mib, bool):
            raise ValueError(
                f"max_used_mib must be a non-negative finite float, got {max_used_mib!r}"
            )
        cap = float(max_used_mib)
        if not math.isfinite(cap) or cap < 0.0:
            raise ValueError(
                f"max_used_mib must be a non-negative finite float, got {max_used_mib!r}"
            )
        return cap
    raw = os.environ.get(VRAM_ADMISSION_ENV)
    if raw is None or not raw.strip():
        return VRAM_ADMISSION_MAX_USED_MIB
    try:
        cap = float(raw.strip())
    except ValueError as exc:
        raise VramQueryError(
            f"{VRAM_ADMISSION_ENV} must be a non-negative finite number (MiB), got {raw!r}"
        ) from exc
    if not math.isfinite(cap) or cap < 0.0:
        raise VramQueryError(
            f"{VRAM_ADMISSION_ENV} must be a non-negative finite number (MiB), got {raw!r}"
        )
    return cap


def check_vram_admission(
    device: str,
    *,
    max_used_mib: float | None = None,
) -> float | None:
    """Enforce GPU VRAM admission (`used <= cap`) for CUDA devices without CUDA init."""
    if not str(device).strip().startswith("cuda"):
        return None
    cap = _resolve_vram_admission_cap(max_used_mib)
    used_mib = float(query_gpu_vram_used_mib(device))
    if not math.isfinite(used_mib) or used_mib < 0.0:
        raise VramQueryError(f"NVML returned invalid used VRAM {used_mib!r} MiB for {device!r}")
    if used_mib > cap:
        raise VramBusyError(
            f"GPU VRAM busy on {device}: {used_mib:.1f} MiB used > {cap:.0f} MiB admission cap"
        )
    return used_mib


def _file_stat_sig(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def _resolve_checked_arm_layout(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    arm_name: str | None = None,
    include_pool: bool = False,
) -> tuple[str, Path, Path, Path | None, tuple[Path, ...]]:
    """Validate arm name, output/arm dirs, and required subdirs before lock acquisition or mkdir."""
    eff_arm = validate_safe_component(arm_name if arm_name is not None else cfg.name, "name")
    cand_root = cfg.launch.candidate_root
    allowed_w = cfg.site_allowed_write_roots
    forbidden = tuple(cfg.forbidden_write_roots())

    def _chk(p: str | Path, field: str) -> Path:
        return check_write_path_strict(
            p,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            field_name=field,
        )

    out_p = _chk(out_dir, "out_dir")
    arm_dir = _chk(out_p / "arms" / eff_arm, "arm_dir")
    sub_names = (
        ("codes", "marks", "mckp_costs", "pool")
        if include_pool
        else ("codes", "marks", "mckp_costs")
    )
    for sub_nm in sub_names:
        _chk(arm_dir / sub_nm, f"arm_dir/{sub_nm}")
    return eff_arm, out_p, arm_dir, (arm_dir / "pool") if include_pool else None, forbidden


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
    *,
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> Path:
    p = check_write_path_strict(
        path,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name="json write target",
    )
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(p, text)
    return p


def _atomic_savez(
    path: Path,
    *,
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
    **arrays: Any,
) -> Path:
    """Write a `.npz` archive atomically via exclusive temp file + `fsync` + `os.replace`."""
    p = check_write_path_strict(
        path,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name="npz write target",
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".part.npz", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return p


def _compute_bf16_source_sig(
    model_dir: Path, *, allowed_read_roots: Iterable[str | Path] = ()
) -> str:
    """Content/shard fingerprint for `bf16_dir` over config, shard index, and shard metadata."""
    roots = tuple(allowed_read_roots) or (model_dir.resolve(strict=False),)
    cfg_p = check_read_path(model_dir / "config.json", roots, "bf16_dir/config.json")
    parts = [f"cfg={_sha256_file(cfg_p)[:16]}"]
    idx_p = model_dir / "model.safetensors.index.json"
    single_p = model_dir / "model.safetensors"
    if idx_p.is_file():
        idx_real = check_read_path(idx_p, roots, "bf16_dir/model.safetensors.index.json")
        parts.append(f"idx={_sha256_file(idx_real)[:16]}")
        wm = json.loads(idx_real.read_text(encoding="utf-8")).get("weight_map") or {}
        for sf_name in sorted(set(wm.values())):
            sf = model_dir / sf_name
            if sf.is_file():
                sf_real = check_read_path(sf, roots, f"bf16_dir/{sf_name}")
                parts.append(f"shard={_file_stat_sig(sf_real)}")
    elif single_p.is_file():
        sp_real = check_read_path(single_p, roots, "bf16_dir/model.safetensors")
        if sp_real.stat().st_size <= 64 * 1024 * 1024:
            parts.append(f"st={_sha256_file(sp_real)[:16]}")
        else:
            parts.append(f"st={_file_stat_sig(sp_real)}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def _compute_bf16_content_sig(
    model_dir: Path, *, allowed_read_roots: Iterable[str | Path] = ()
) -> str:
    """Strict BF16 fingerprint hashing shards <=64 MiB fully and >64 MiB via size+mtime+header+1 MiB head/mid/tail."""
    roots = tuple(allowed_read_roots) or (model_dir.resolve(strict=False),)
    cfg_p = check_read_path(model_dir / "config.json", roots, "bf16_dir/config.json")
    parts = [f"cfg={_sha256_file(cfg_p)[:16]}"]
    idx_p = model_dir / "model.safetensors.index.json"
    single_p = model_dir / "model.safetensors"
    if idx_p.is_file():
        idx_real = check_read_path(idx_p, roots, "bf16_dir/model.safetensors.index.json")
        parts.append(f"idx={_sha256_file(idx_real)[:16]}")
        wm = json.loads(idx_real.read_text(encoding="utf-8")).get("weight_map") or {}
        for sf_name in sorted(set(wm.values())):
            sf = model_dir / sf_name
            if sf.is_file():
                sf_real = check_read_path(sf, roots, f"bf16_dir/{sf_name}")
                st = sf_real.stat()
                if st.st_size <= 64 * 1024 * 1024:
                    parts.append(f"shard={sf_name}:{_sha256_file(sf_real)[:16]}")
                else:
                    sample_sha = export.safetensors_large_file_digest(sf_real)[:20]
                    parts.append(f"shard={sf_name}:{st.st_size}:{st.st_mtime_ns}:{sample_sha}")
    elif single_p.is_file():
        sp_real = check_read_path(single_p, roots, "bf16_dir/model.safetensors")
        st = sp_real.stat()
        if st.st_size <= 64 * 1024 * 1024:
            parts.append(f"st={_sha256_file(sp_real)[:16]}")
        else:
            sample_sha = export.safetensors_large_file_digest(sp_real)[:20]
            parts.append(f"st={st.st_size}:{st.st_mtime_ns}:{sample_sha}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def _open_root_child_dir(part: str, root_fd: int, dir_flags: int) -> int:
    """Open a top-level directory under `/`, following only the macOS `/var` and `/etc` system links."""
    try:
        return os.open(part, dir_flags, dir_fd=root_fd)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENOTDIR) or not (
            sys.platform == "darwin" and part in MACOS_ROOT_SYSTEM_LINK_NAMES
        ):
            raise
        target = os.readlink(part, dir_fd=root_fd)
        if target not in (f"private/{part}", f"/private/{part}"):
            raise ValueError(
                f"launch.lock_path: unexpected system link /{part} -> {target!r}"
            ) from exc
        priv_fd = os.open("private", dir_flags, dir_fd=root_fd)
        try:
            return os.open(part, dir_flags, dir_fd=priv_fd)
        finally:
            os.close(priv_fd)


def _open_lock_fd_nofollow(lock_p: Path) -> int:
    """Open (creating if needed) the lock file through a `dir_fd` walk from `/`.

    Every ancestor is opened with `O_DIRECTORY | O_NOFOLLOW` relative to its parent fd, and the leaf with
    `O_NOFOLLOW`, so swapping any ancestor for a symlink after path validation cannot redirect the open or
    the later `ftruncate` outside the allowed root. Missing ancestors are created one level at a time.
    """
    if not lock_p.is_absolute():
        raise ValueError(f"launch.lock_path must be absolute after validation: {str(lock_p)!r}")
    parts = lock_p.parts[1:]
    if not parts:
        raise ValueError("launch.lock_path must name a file")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cur = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for depth, part in enumerate(parts[:-1]):
            try:
                if depth == 0:
                    nxt = _open_root_child_dir(part, cur, dir_flags)
                else:
                    nxt = os.open(part, dir_flags, dir_fd=cur)
            except FileNotFoundError:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, dir_fd=cur)
                nxt = os.open(part, dir_flags, dir_fd=cur)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(
                        f"launch.lock_path: symlinked or non-directory ancestor {part!r} rejected"
                    ) from exc
                raise
            os.close(cur)
            cur = nxt
        try:
            return os.open(parts[-1], os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644, dir_fd=cur)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(
                    f"launch.lock_path: symlink target rejected: {str(lock_p)!r}"
                ) from exc
            raise
    finally:
        os.close(cur)


@contextlib.contextmanager
def acquire_site_lock(
    cfg: RecipeConfig, *, max_vram_used_mib: float | None = None
) -> Iterator[Path]:
    """Acquire non-blocking exclusive `fcntl.flock` on `cfg.launch.lock_path`, then verify NVML VRAM admission."""
    raw_lock = Path(cfg.launch.lock_path).expanduser()
    lock_p = check_lock_write_path(
        raw_lock,
        "launch.lock_path",
        forbidden_roots=cfg.forbidden_write_roots(),
        allowed_lock_paths=cfg.site_allowed_lock_paths,
        allowed_write_roots=cfg.site_allowed_write_roots,
    )
    fd = _open_lock_fd_nofollow(lock_p)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN):
                raise LockBusyError(f"GPU lock busy: {lock_p}") from exc
            raise
        try:
            vram_used_mib = (
                check_vram_admission(cfg.device)
                if max_vram_used_mib is None
                else check_vram_admission(cfg.device, max_used_mib=max_vram_used_mib)
            )
            vram_note = f" vram_used_mib={vram_used_mib:.1f}" if vram_used_mib is not None else ""
            os.ftruncate(fd, 0)
            os.write(
                fd,
                f"pid={os.getpid()} ts={time.strftime('%Y-%m-%dT%H:%M:%S')} engine=inproc{vram_note}\n".encode(),
            )
            yield lock_p
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


@contextlib.contextmanager
def _scoped_inproc_env(cfg: RecipeConfig, *, is_cuda: bool) -> Iterator[None]:
    """Bind validated launch env knobs & cache roots for the duration of an in-process run."""
    env_map = cfg.launch.env_dict()
    struct_forbidden = cfg._structural_forbidden_write_roots()
    for k in PATH_ENV_KEYS:
        checked = check_cache_write_path(
            env_map[k],
            f"launch.env[{k!r}]",
            structural_forbidden_roots=struct_forbidden,
            site_forbidden_roots=cfg.site_forbidden_write_roots,
            allowed_cache_roots=cfg.site_allowed_cache_roots,
            allowed_write_roots=cfg.site_allowed_write_roots,
        )
        if k in CACHE_ENV_KEYS:
            checked.mkdir(parents=True, exist_ok=True)

    bind_keys: list[str] = [*REQUIRED_FAST_ENV_KEYS, *PATH_ENV_KEYS]
    opt_cc = env_map.get("CC")
    if is_cuda or (opt_cc is not None and Path(opt_cc).exists()):
        for opt_k in ("CUDA_HOME", "CC", "CXX", "TORCH_CUDA_ARCH_LIST", "PATH"):
            if opt_k in env_map:
                bind_keys.append(opt_k)

    prev: dict[str, str | None] = {k: os.environ.get(k) for k in bind_keys}
    try:
        for k in bind_keys:
            os.environ[k] = env_map[k]
        with kernels.scoped_allowed_cache_roots(cfg.site_allowed_cache_roots):
            yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
