"""Cache-dir policy, backend selection, usage counters, and scoped cache roots."""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from erallm_quant._deps import try_import_torch, try_import_triton
from erallm_quant.config import check_cache_write_path
from erallm_quant.kernels.registry import BACKEND_COUNTER_NAMES, KERNEL_NAMES, fv_valid_lut_modes


def is_cuda_device(device: Any) -> bool:
    if device is None:
        return False
    if hasattr(device, "type"):
        return str(device.type) == "cuda"
    if isinstance(device, str):
        return device == "cuda" or device.startswith("cuda:")
    return False


def has_triton() -> bool:
    return try_import_triton() is not None


def _is_f32_or_f64_dtype(dtype: Any) -> bool:
    if isinstance(dtype, str):
        return dtype in ("float32", "float64", "torch.float32", "torch.float64")
    torch = try_import_torch()
    if torch is not None and dtype in (torch.float32, torch.float64):
        return True
    return str(dtype) in ("float32", "float64", "torch.float32", "torch.float64")


def resolve_kernel_cache_dir(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> Path | None:
    """Resolve and validate kernel build/cache root against structural forbidden zones and site cache roots."""
    e = os.environ if env is None else env
    raw: Path | None = None
    field_name = f"kernel.{name}.cache_dir"
    if name in ("fast_viterbi_triton", "triton_gdn"):
        env_triton = e.get("TRITON_CACHE_DIR")
        if cache_dir is not None:
            resolved = check_cache_write_path(
                cache_dir,
                field_name,
                allowed_cache_roots=allowed_cache_roots,
            )
            if env_triton:
                env_res = Path(env_triton).expanduser().resolve(strict=False)
                if env_res != resolved:
                    raise ValueError(
                        f"{name}: explicit cache_dir {str(resolved)!r} conflicts with "
                        f"TRITON_CACHE_DIR {str(env_res)!r}"
                    )
            return resolved
        if env_triton:
            return check_cache_write_path(
                env_triton,
                "TRITON_CACHE_DIR",
                allowed_cache_roots=allowed_cache_roots,
            )
        if allowed_cache_roots:
            raise ValueError(
                f"{name} kernel requires TRITON_CACHE_DIR or explicit cache_dir under allowed_cache_roots"
            )
        triton_home = Path(e.get("TRITON_HOME") or "~").expanduser()
        return check_cache_write_path(
            triton_home / ".triton" / "cache",
            f"kernel.{name}.default_cache_dir",
        )

    if cache_dir is not None:
        raw = Path(cache_dir)
    elif name in ("fast_viterbi", "fv128", "viterbi_ng"):
        if e.get("TORCH_EXTENSIONS_DIR"):
            raw = Path(e["TORCH_EXTENSIONS_DIR"])
            field_name = "TORCH_EXTENSIONS_DIR"
        elif e.get("FAST_VITERBI_CACHE"):
            raw = Path(e["FAST_VITERBI_CACHE"]) / "torch_extensions"
            field_name = "FAST_VITERBI_CACHE"
        else:
            raise ValueError(
                f"{name} kernel requires FAST_VITERBI_CACHE, TORCH_EXTENSIONS_DIR, or explicit cache_dir"
            )
    elif name in ("fwht128", "simplex_qp"):
        if e.get("TORCH_EXTENSIONS_DIR"):
            raw = Path(e["TORCH_EXTENSIONS_DIR"])
            field_name = "TORCH_EXTENSIONS_DIR"
        elif allowed_cache_roots:
            raise ValueError(
                f"{name} kernel requires TORCH_EXTENSIONS_DIR or explicit cache_dir under allowed_cache_roots"
            )
        else:
            return None
    else:
        raise KeyError(f"unknown kernel {name!r}; expected one of {KERNEL_NAMES}")

    return check_cache_write_path(raw, field_name, allowed_cache_roots=allowed_cache_roots)


def select_viterbi_lut_mode(L: int, has_fp16_plan: bool, lut_mode: int | None = None) -> int:
    """Match `FastViterbi.__init__` LUT mode dispatch."""
    valid = fv_valid_lut_modes(L)
    chosen = (0 if L == 15 else (1 if has_fp16_plan else 2)) if lut_mode is None else int(lut_mode)
    if chosen not in valid:
        raise ValueError(f"invalid lut_mode={chosen} for L={L}; valid={valid}")
    if chosen == 1 and not has_fp16_plan:
        raise ValueError("lut_mode 1 needs an exact FP16 plan (pass lut_raw and c)")
    return chosen


def select_viterbi_backend(
    *,
    device: Any = "cpu",
    requested: str = "cuda",
    has_triton_mod: bool | None = None,
) -> str:
    """Select Viterbi backend for `(device, requested)`."""
    req = str(requested)
    if req not in ("auto", "cuda", "triton", "compile", "eager", "oracle"):
        raise ValueError(f"unknown viterbi backend {req!r}")
    cuda = is_cuda_device(device)
    triton_ok = has_triton() if has_triton_mod is None else bool(has_triton_mod)
    if req == "cuda":
        if not cuda:
            raise ValueError("backend 'cuda' needs a CUDA device")
        return "cuda"
    if req == "triton":
        if not cuda:
            raise ValueError("backend 'triton' needs a CUDA device")
        if not triton_ok:
            raise ValueError("backend 'triton' requested but triton is not installed")
        return "triton"
    if req == "auto":
        return "cuda" if cuda else "eager"
    return req


def select_fwht_backend(
    *,
    is_cuda: bool,
    dtype: Any,
    ndim: int,
    dim_len: int,
    env: Mapping[str, str] | None = None,
) -> str:
    """Select FWHT-128 backend matching `W3_FAST_NO_FWHT_EXT` dispatch."""
    e = os.environ if env is None else env
    if e.get("W3_FAST_NO_FWHT_EXT", "0") == "1":
        return "torch"
    if bool(is_cuda) and _is_f32_or_f64_dtype(dtype) and int(ndim) >= 2 and int(dim_len) % 128 == 0:
        return "cuda_ext"
    return "torch"


def select_qp_backend(
    *,
    force_np: bool = False,
    env: Mapping[str, str] | None = None,
) -> str:
    """Select Simplex-QP backend matching `W3_FAST_QP_NO_EXT` dispatch."""
    e = os.environ if env is None else env
    if force_np or e.get("W3_FAST_QP_NO_EXT", "0") == "1":
        return "numpy"
    return "cpp_ext"


def select_gdn_backend(
    *,
    is_cuda: bool,
    use_triton: bool = True,
    dk: int = 128,
    dv: int = 128,
    has_triton_mod: bool | None = None,
) -> str:
    """Select GDN recurrence backend."""
    if not (bool(use_triton) and bool(is_cuda)):
        return "torch"
    dk_i, dv_i = int(dk), int(dv)
    if dk_i <= 0 or dv_i <= 0:
        return "torch"
    block_v = 32 if dv_i % 32 == 0 else dv_i
    if dv_i % block_v != 0 or (dk_i & (dk_i - 1)) != 0 or (block_v & (block_v - 1)) != 0:
        return "torch"
    triton_ok = has_triton() if has_triton_mod is None else bool(has_triton_mod)
    return "triton" if triton_ok else "torch"


def select_backend(kind: str, **kwargs: Any) -> str:
    """Unified explicit backend selector for all kernel paths."""
    if kind == "viterbi":
        return select_viterbi_backend(**kwargs)
    if kind == "fwht128":
        return select_fwht_backend(**kwargs)
    if kind == "simplex_qp":
        return select_qp_backend(**kwargs)
    if kind == "gdn":
        return select_gdn_backend(**kwargs)
    raise KeyError(f"unknown backend kind {kind!r}")


_STATE_LOCK = threading.Lock()
_BACKEND_USAGE: dict[str, int] = {k: 0 for k in BACKEND_COUNTER_NAMES}
_SCOPED_CACHE_ROOTS = threading.local()


def record_backend_usage(name: str, count: int = 1) -> None:
    """Increment the live in-process invocation counter for an accelerated backend."""
    if name not in BACKEND_COUNTER_NAMES:
        raise KeyError(f"unknown backend counter {name!r}; expected one of {BACKEND_COUNTER_NAMES}")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError(f"backend usage count must be a positive int, got {count!r}")
    with _STATE_LOCK:
        _BACKEND_USAGE[name] += count


def get_backend_usage() -> dict[str, int]:
    """Return a snapshot of accelerated backend invocation counters."""
    with _STATE_LOCK:
        return dict(_BACKEND_USAGE)


def reset_backend_usage() -> None:
    """Reset accelerated backend invocation counters to zero."""
    with _STATE_LOCK:
        for k in BACKEND_COUNTER_NAMES:
            _BACKEND_USAGE[k] = 0


def backend_usage_delta(
    before: Mapping[str, int],
    after: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Compute per-backend invocation deltas between two snapshots."""
    cur = get_backend_usage() if after is None else after
    return {k: int(cur.get(k, 0)) - int(before.get(k, 0)) for k in BACKEND_COUNTER_NAMES}


@contextlib.contextmanager
def scoped_allowed_cache_roots(roots: Iterable[str | Path]) -> Iterator[None]:
    """Bind a thread-local default `allowed_cache_roots` allowlist for nested kernel loads."""
    prev = getattr(_SCOPED_CACHE_ROOTS, "roots", None)
    _SCOPED_CACHE_ROOTS.roots = tuple(roots)
    try:
        yield
    finally:
        if prev is None:
            if hasattr(_SCOPED_CACHE_ROOTS, "roots"):
                delattr(_SCOPED_CACHE_ROOTS, "roots")
        else:
            _SCOPED_CACHE_ROOTS.roots = prev


def _effective_allowed_cache_roots(
    allowed_cache_roots: Iterable[str | Path],
) -> tuple[str | Path, ...]:
    explicit = tuple(allowed_cache_roots)
    if explicit:
        return explicit
    scoped = getattr(_SCOPED_CACHE_ROOTS, "roots", None)
    return tuple(scoped) if scoped else ()
