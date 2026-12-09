"""Centralized lazy optional dependency loaders (`torch`, `triton`, `pynvml`).

Importing `erallm_quant` and running pure-NumPy CPU paths requires none of these optional
dependencies. Missing dependencies fail loudly at call time with actionable error messages.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


def _load_optional(module_name: str, install_hint: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency {module_name!r} is required for this operation ({install_hint})."
        ) from exc


def require_torch() -> Any:
    """Import and return `torch`, raising a clear ImportError if unavailable."""
    return _load_optional(
        "torch",
        "install with `uv sync --extra torch` or `pip install 'erallm-quant[torch]'`",
    )


def require_torch_nn_functional() -> Any:
    """Import and return `torch.nn.functional`, raising a clear ImportError if unavailable."""
    return _load_optional(
        "torch.nn.functional",
        "install with `uv sync --extra torch` or `pip install 'erallm-quant[torch]'`",
    )


def require_torch_cpp_extension() -> Any:
    """Import and return `torch.utils.cpp_extension`, raising a clear ImportError if unavailable."""
    return _load_optional(
        "torch.utils.cpp_extension",
        "install with `uv sync --extra torch` or `pip install 'erallm-quant[torch]'`",
    )


def require_triton() -> Any:
    """Import and return `triton`, raising a clear ImportError if unavailable."""
    return _load_optional("triton", "install `triton` on a supported CUDA host")


def require_triton_language() -> Any:
    """Import and return `triton.language`, raising a clear ImportError if unavailable."""
    return _load_optional("triton.language", "install `triton` on a supported CUDA host")


def require_pynvml() -> Any:
    """Import and return `pynvml`, raising a clear ImportError if unavailable."""
    return _load_optional("pynvml", "install `nvidia-ml-py` / `pynvml` on a CUDA host")


def try_import_torch() -> Any | None:
    """Return `torch` if installed, else `None` (for dtype/device inspection only)."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def try_import_triton() -> Any | None:
    """Return `triton` if installed, else `None` (for explicit backend capability checks)."""
    try:
        return importlib.import_module("triton")
    except ImportError:
        return None


def try_import_pynvml() -> Any | None:
    """Return `pynvml` if installed, else `None` (before explicit ctypes NVML binding)."""
    try:
        return importlib.import_module("pynvml")
    except ImportError:
        return None
