"""Unified JIT kernel loader (`load_kernel`), per-key locks, error cache, and Triton cache binding."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from erallm_quant._deps import (
    require_torch,
    require_torch_cpp_extension,
    require_triton,
    try_import_torch,
)
from erallm_quant.config import check_cache_write_path
from erallm_quant.kernels.dispatch import (
    _STATE_LOCK,
    _effective_allowed_cache_roots,
    resolve_kernel_cache_dir,
)
from erallm_quant.kernels.registry import (
    FV128_CPP_DECL,
    FV128_EXTRA_CFLAGS,
    FV128_EXTRA_CUDA_CFLAGS,
    FV128_KERNEL_CORE,
    FV128_LAUNCHER_SRC,
    FV_ALL_CONFIGS,
    FV_CPP_DECL,
    FV_EXTRA_CFLAGS,
    FV_EXTRA_CUDA_CFLAGS,
    FV_KERNEL_CORE,
    FV_LAUNCHER_SRC,
    FWHT_CPP_DECL,
    FWHT_CUDA_SRC,
    FWHT_EXTRA_CUDA_CFLAGS,
    KERNEL_NAMES,
    QP_CPP_SRC,
    QP_EXTRA_CFLAGS,
    QP_EXTRA_LDFLAGS,
    VITERBI_NG_CUDA_SRC,
    VITERBI_NG_EXTRA_CUDA_CFLAGS,
    fv_cfg,
    fv_config_macro,
    fv_source_md5,
    fv_valid_lut_modes,
)
from erallm_quant.kernels.triton_ops import _build_fv_triton_kernel, _build_gdn_triton_kernel

_KEY_LOCKS: dict[Any, threading.Lock] = {}
_CACHE: dict[Any, Any] = {}
_LAST_ERRORS: dict[str, str | None] = {k: None for k in KERNEL_NAMES}
_LAST_EXC: dict[str, BaseException | None] = {k: None for k in KERNEL_NAMES}
_TRITON_BOUND_CACHE_DIR: Path | None = None


def _lock_for_key(ckey: Any) -> threading.Lock:
    with _STATE_LOCK:
        lk = _KEY_LOCKS.get(ckey)
        if lk is None:
            lk = threading.Lock()
            _KEY_LOCKS[ckey] = lk
        return lk


def _record_kernel_ok(name: str, ckey: Any, mod: Any) -> None:
    with _STATE_LOCK:
        _CACHE[ckey] = mod
        _LAST_ERRORS[name] = None
        _LAST_EXC[name] = None


def _record_kernel_error(name: str, ckey: Any, exc: BaseException) -> None:
    try:
        stored: BaseException = type(exc)(*exc.args)
    except Exception:
        stored = RuntimeError(f"{type(exc).__name__}: {exc}")
    with _STATE_LOCK:
        _CACHE.pop(ckey, None)
        _LAST_ERRORS[name] = f"{type(exc).__name__}: {exc}"
        _LAST_EXC[name] = stored


def last_kernel_error(name: str) -> str | None:
    if name not in KERNEL_NAMES:
        raise KeyError(f"unknown kernel {name!r}; expected one of {KERNEL_NAMES}")
    with _STATE_LOCK:
        return _LAST_ERRORS[name]


def last_kernel_exception(name: str) -> BaseException | None:
    if name not in KERNEL_NAMES:
        raise KeyError(f"unknown kernel {name!r}; expected one of {KERNEL_NAMES}")
    with _STATE_LOCK:
        return _LAST_EXC[name]


def reset_kernel_cache(name: str | None = None) -> None:
    global _TRITON_BOUND_CACHE_DIR
    with _STATE_LOCK:
        if name is None:
            _CACHE.clear()
            for k in KERNEL_NAMES:
                _LAST_ERRORS[k] = None
                _LAST_EXC[k] = None
            _TRITON_BOUND_CACHE_DIR = None
            return
        if name not in KERNEL_NAMES:
            raise KeyError(f"unknown kernel {name!r}; expected one of {KERNEL_NAMES}")
        for key in [
            k for k in _CACHE if k == name or (isinstance(k, tuple) and k and k[0] == name)
        ]:
            _CACHE.pop(key, None)
        _LAST_ERRORS[name] = None
        _LAST_EXC[name] = None
        if name in ("fast_viterbi_triton", "triton_gdn"):
            has_other_triton = any(
                isinstance(k, tuple) and k and k[0] in ("fast_viterbi_triton", "triton_gdn")
                for k in _CACHE
            )
            if not has_other_triton:
                _TRITON_BOUND_CACHE_DIR = None


def _default_torch_ext_root() -> Path:
    """Compute PyTorch's default extension build root without creating directories."""
    torch = try_import_torch()
    if torch is not None:
        try:
            ce = require_torch_cpp_extension()
            root = Path(ce.get_default_build_root())
            hip = getattr(getattr(torch, "version", None), "hip", None)
            cuda = getattr(getattr(torch, "version", None), "cuda", None)
            if hip is not None:
                hip_key = str(hip).split("-", maxsplit=1)[0].replace(".", "")
                rocm_ver = getattr(torch.version, "rocm", None)
                accel = (
                    f"rocm{str(rocm_ver).split('-', maxsplit=1)[0].replace('.', '')}_hip{hip_key}"
                    if rocm_ver
                    else f"rocm{hip_key}"
                )
            elif cuda is not None:
                accel = f"cu{str(cuda).replace('.', '')}"
            else:
                accel = "cpu"
            py_tag = (
                f"py{sys.version_info.major}{sys.version_info.minor}{getattr(sys, 'abiflags', '')}"
            )
            return root / f"{py_tag}_{accel}"
        except Exception:
            pass
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "torch_extensions"


def _resolve_final_build_dir(
    base: Path | None,
    ext_name: str,
    kernel_name: str,
    *,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> Path:
    """Resolve the final extension build directory (following child symlinks) and validate it."""
    parent = _default_torch_ext_root() if base is None else base
    return check_cache_write_path(
        parent / ext_name,
        f"kernel.{kernel_name}.build_directory",
        allowed_cache_roots=allowed_cache_roots,
    )


def _active_triton_cache_dir(triton_mod: Any) -> Path | None:
    knobs = getattr(triton_mod, "knobs", None)
    cache_knob = getattr(knobs, "cache", None)
    knob_dir = getattr(cache_knob, "dir", None)
    if knob_dir:
        return Path(str(knob_dir)).expanduser().resolve(strict=False)
    rt = getattr(triton_mod, "runtime", None)
    cache_mod = getattr(rt, "cache", None)
    default_fn = getattr(cache_mod, "default_cache_dir", None)
    if callable(default_fn):
        d = default_fn()
        if d:
            return Path(str(d)).expanduser().resolve(strict=False)
    return None


def _bind_and_verify_triton_cache(
    name: str,
    resolved: Path,
    *,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> Path:
    """Bind TRITON_CACHE_DIR and verify Triton's active cache root before first JIT; raise ValueError on conflict."""
    global _TRITON_BOUND_CACHE_DIR
    checked = check_cache_write_path(
        resolved,
        f"kernel.{name}.cache_dir",
        allowed_cache_roots=allowed_cache_roots,
    )
    with _STATE_LOCK:
        if _TRITON_BOUND_CACHE_DIR is not None and checked != _TRITON_BOUND_CACHE_DIR:
            raise ValueError(
                f"{name}: requested Triton cache dir {str(checked)!r} conflicts with "
                f"bound Triton cache root {str(_TRITON_BOUND_CACHE_DIR)!r}"
            )
        prev_bound = _TRITON_BOUND_CACHE_DIR

    prev_env = os.environ.get("TRITON_CACHE_DIR")
    if prev_env:
        prev_res = Path(prev_env).expanduser().resolve(strict=False)
        if prev_res != checked:
            raise ValueError(
                f"{name}: requested Triton cache dir {str(checked)!r} conflicts with "
                f"TRITON_CACHE_DIR {str(prev_res)!r}"
            )

    def _restore_env() -> None:
        if prev_env is None:
            os.environ.pop("TRITON_CACHE_DIR", None)
        else:
            os.environ["TRITON_CACHE_DIR"] = prev_env

    os.environ["TRITON_CACHE_DIR"] = str(checked)
    try:
        triton = require_triton()
    except Exception:
        _restore_env()
        raise

    actual = _active_triton_cache_dir(triton)
    if actual is not None and actual != checked:
        if prev_bound is None:
            knobs = getattr(triton, "knobs", None)
            cache_knob = getattr(knobs, "cache", None)
            if cache_knob is not None and hasattr(cache_knob, "dir"):
                with contextlib.suppress(Exception):
                    cache_knob.dir = str(checked)
                actual = _active_triton_cache_dir(triton)
        if actual != checked:
            _restore_env()
            raise ValueError(
                f"{name}: active Triton cache root {str(actual)!r} conflicts with requested {str(checked)!r}"
            )
    if actual is not None:
        try:
            check_cache_write_path(
                actual,
                f"kernel.{name}.active_triton_cache_dir",
                allowed_cache_roots=allowed_cache_roots,
            )
        except Exception:
            _restore_env()
            raise

    checked.mkdir(parents=True, exist_ok=True)
    with _STATE_LOCK:
        if _TRITON_BOUND_CACHE_DIR is not None and checked != _TRITON_BOUND_CACHE_DIR:
            _restore_env()
            raise ValueError(
                f"{name}: requested Triton cache dir {str(checked)!r} conflicts with "
                f"bound Triton cache root {str(_TRITON_BOUND_CACHE_DIR)!r}"
            )
        _TRITON_BOUND_CACHE_DIR = checked
    return checked


def load_kernel(
    name: str,
    *,
    configs: Iterable[tuple[int, int, int]] | None = None,
    cache_dir: str | Path | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
    verbose: bool = False,
    force_reload: bool = False,
    raise_on_error: bool = False,
) -> Any:
    """Compile/load a named kernel with exact flags and cache-dir semantics."""
    if name not in KERNEL_NAMES:
        raise KeyError(f"unknown kernel {name!r}; expected one of {KERNEL_NAMES}")
    allowed_cache_roots = _effective_allowed_cache_roots(allowed_cache_roots)

    if name == "fwht128":
        if os.environ.get("W3_FAST_NO_FWHT_EXT", "0") == "1":
            return None
        base = resolve_kernel_cache_dir(
            name, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
        )
        bdir = _resolve_final_build_dir(
            base, "w3_fwht128_v2", name, allowed_cache_roots=allowed_cache_roots
        )
        ckey = (name, str(bdir))
        with _lock_for_key(ckey):
            if not force_reload:
                with _STATE_LOCK:
                    if ckey in _CACHE:
                        return _CACHE[ckey]
            bdir = _resolve_final_build_dir(
                base, "w3_fwht128_v2", name, allowed_cache_roots=allowed_cache_roots
            )
            try:
                load_inline = require_torch_cpp_extension().load_inline
                bdir.mkdir(parents=True, exist_ok=True)
                mod = load_inline(
                    name="w3_fwht128_v2",
                    cpp_sources=[FWHT_CPP_DECL],
                    cuda_sources=[FWHT_CUDA_SRC],
                    functions=["fwht128"],
                    build_directory=str(bdir),
                    extra_cuda_cflags=list(FWHT_EXTRA_CUDA_CFLAGS),
                    verbose=bool(verbose),
                )
                _record_kernel_ok(name, ckey, mod)
                return mod
            except Exception as exc:
                _record_kernel_error(name, ckey, exc)
                if raise_on_error:
                    raise
                return None

    if name == "simplex_qp":
        if os.environ.get("W3_FAST_QP_NO_EXT", "0") == "1":
            return None
        base = resolve_kernel_cache_dir(
            name, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
        )
        bdir = _resolve_final_build_dir(
            base, "w3_simplex_qp_v1", name, allowed_cache_roots=allowed_cache_roots
        )
        ckey = (name, str(bdir))
        with _lock_for_key(ckey):
            if not force_reload:
                with _STATE_LOCK:
                    if ckey in _CACHE:
                        return _CACHE[ckey]
            bdir = _resolve_final_build_dir(
                base, "w3_simplex_qp_v1", name, allowed_cache_roots=allowed_cache_roots
            )
            try:
                load_inline = require_torch_cpp_extension().load_inline
                bdir.mkdir(parents=True, exist_ok=True)
                mod = load_inline(
                    name="w3_simplex_qp_v1",
                    cpp_sources=[QP_CPP_SRC],
                    functions=["simplex_qp_batch"],
                    build_directory=str(bdir),
                    extra_cflags=list(QP_EXTRA_CFLAGS),
                    extra_ldflags=list(QP_EXTRA_LDFLAGS),
                    verbose=bool(verbose),
                )
                _record_kernel_ok(name, ckey, mod)
                return mod
            except Exception as exc:
                _record_kernel_error(name, ckey, exc)
                if raise_on_error:
                    raise
                return None

    if name == "fast_viterbi":
        cfgs = tuple(
            sorted(
                set(
                    (int(L), int(f), int(lm))
                    for L, f, lm in (FV_ALL_CONFIGS if configs is None else configs)
                )
            )
        )
        if not cfgs:
            raise ValueError("fast_viterbi configs must be non-empty")
        for L, f, lm in cfgs:
            fv_cfg(L, f)
            if lm not in fv_valid_lut_modes(L):
                raise ValueError(f"fast_viterbi invalid (L, f, lm)={(L, f, lm)}")
        base = resolve_kernel_cache_dir(
            name, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
        )
        assert base is not None
        torch = require_torch()
        tag = hashlib.md5(
            (fv_source_md5() + repr(cfgs) + torch.__version__ + str(torch.version.cuda)).encode()
        ).hexdigest()[:12]
        ext_name = f"fast_viterbi_{tag}"
        bdir = _resolve_final_build_dir(
            base, ext_name, name, allowed_cache_roots=allowed_cache_roots
        )
        ckey = (name, tag, str(bdir))
        with _lock_for_key(ckey):
            if not force_reload:
                with _STATE_LOCK:
                    if ckey in _CACHE:
                        return _CACHE[ckey]
            bdir = _resolve_final_build_dir(
                base, ext_name, name, allowed_cache_roots=allowed_cache_roots
            )
            try:
                load_inline = require_torch_cpp_extension().load_inline
                bdir.mkdir(parents=True, exist_ok=True)
                mod = load_inline(
                    name=ext_name,
                    cpp_sources=[FV_CPP_DECL],
                    cuda_sources=[fv_config_macro(cfgs) + FV_KERNEL_CORE + FV_LAUNCHER_SRC],
                    functions=["fv_launch"],
                    build_directory=str(bdir),
                    extra_cflags=list(FV_EXTRA_CFLAGS),
                    extra_cuda_cflags=list(FV_EXTRA_CUDA_CFLAGS),
                    verbose=bool(verbose),
                )
                _record_kernel_ok(name, ckey, mod)
                return mod
            except Exception as exc:
                _record_kernel_error(name, ckey, exc)
                if raise_on_error:
                    raise
                return None

    if name == "fv128":
        base = resolve_kernel_cache_dir(
            name, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
        )
        assert base is not None
        torch = require_torch()
        tag = hashlib.md5(
            (
                FV128_KERNEL_CORE + FV128_LAUNCHER_SRC + torch.__version__ + str(torch.version.cuda)
            ).encode()
        ).hexdigest()[:12]
        ext_name = f"fv128_{tag}"
        bdir = _resolve_final_build_dir(
            base, ext_name, name, allowed_cache_roots=allowed_cache_roots
        )
        ckey = (name, tag, str(bdir))
        with _lock_for_key(ckey):
            if not force_reload:
                with _STATE_LOCK:
                    if ckey in _CACHE:
                        return _CACHE[ckey]
            bdir = _resolve_final_build_dir(
                base, ext_name, name, allowed_cache_roots=allowed_cache_roots
            )
            try:
                load_inline = require_torch_cpp_extension().load_inline
                bdir.mkdir(parents=True, exist_ok=True)
                mod = load_inline(
                    name=ext_name,
                    cpp_sources=[FV128_CPP_DECL],
                    cuda_sources=[FV128_KERNEL_CORE + FV128_LAUNCHER_SRC],
                    functions=["fv128_launch"],
                    build_directory=str(bdir),
                    extra_cflags=list(FV128_EXTRA_CFLAGS),
                    extra_cuda_cflags=list(FV128_EXTRA_CUDA_CFLAGS),
                    verbose=bool(verbose),
                )
                _record_kernel_ok(name, ckey, mod)
                return mod
            except Exception as exc:
                _record_kernel_error(name, ckey, exc)
                if raise_on_error:
                    raise
                return None

    if name == "viterbi_ng":
        base = resolve_kernel_cache_dir(
            name, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
        )
        assert base is not None
        ext_name = "viterbi_ng_cuda_ext_v4"
        bdir = _resolve_final_build_dir(
            base, ext_name, name, allowed_cache_roots=allowed_cache_roots
        )
        ckey = (name, str(bdir))
        with _lock_for_key(ckey):
            if not force_reload:
                with _STATE_LOCK:
                    if ckey in _CACHE:
                        return _CACHE[ckey]
            bdir = _resolve_final_build_dir(
                base, ext_name, name, allowed_cache_roots=allowed_cache_roots
            )
            try:
                load_inline = require_torch_cpp_extension().load_inline
                bdir.mkdir(parents=True, exist_ok=True)
                mod = load_inline(
                    name=ext_name,
                    cpp_sources=[],
                    cuda_sources=[VITERBI_NG_CUDA_SRC],
                    extra_cuda_cflags=list(VITERBI_NG_EXTRA_CUDA_CFLAGS),
                    build_directory=str(bdir),
                    verbose=bool(verbose),
                )
                _record_kernel_ok(name, ckey, mod)
                return mod
            except Exception as exc:
                _record_kernel_error(name, ckey, exc)
                if raise_on_error:
                    raise
                return None

    resolved_triton = resolve_kernel_cache_dir(
        name, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
    )
    assert resolved_triton is not None
    with _STATE_LOCK:
        if _TRITON_BOUND_CACHE_DIR is not None and resolved_triton != _TRITON_BOUND_CACHE_DIR:
            raise ValueError(
                f"{name}: requested Triton cache dir {str(resolved_triton)!r} conflicts with "
                f"bound Triton cache root {str(_TRITON_BOUND_CACHE_DIR)!r}"
            )
    ckey = (name, str(resolved_triton))
    builder = _build_fv_triton_kernel if name == "fast_viterbi_triton" else _build_gdn_triton_kernel
    with _lock_for_key(ckey):
        if not force_reload:
            with _STATE_LOCK:
                if ckey in _CACHE:
                    return _CACHE[ckey]
        try:
            _bind_and_verify_triton_cache(
                name, resolved_triton, allowed_cache_roots=allowed_cache_roots
            )
        except ValueError:
            raise
        except Exception as exc:
            _record_kernel_error(name, ckey, exc)
            if raise_on_error:
                raise
            return None
        try:
            kern = builder()
            _record_kernel_ok(name, ckey, kern)
            return kern
        except Exception as exc:
            _record_kernel_error(name, ckey, exc)
            if raise_on_error:
                raise
            return None
