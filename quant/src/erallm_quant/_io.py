"""Internal stdlib-only atomic text writer, streaming SHA-256, and root-iterable helpers."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to an already-checked path via sibling mkstemp + fsync + replace."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def file_sha256(path: str | Path, chunk: int = 1 << 22) -> str:
    """Compute hex SHA-256 of a file using streaming reads of `chunk` bytes."""
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0:
        raise ValueError(f"chunk must be a positive int, got {chunk!r}")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while blk := fh.read(chunk):
            h.update(blk)
    return h.hexdigest()


_RootTuple = tuple[str | Path, ...]


def materialize_root_lists(
    read_roots: Iterable[str | Path],
    write_roots: Iterable[str | Path],
    cache_roots: Iterable[str | Path],
    calib_roots: Iterable[str | Path] | None = None,
) -> tuple[_RootTuple, _RootTuple, _RootTuple, _RootTuple | None]:
    """Materialize root iterables once per call, preserving shared-generator aliasing and `None`."""
    seen: dict[int, _RootTuple] = {}

    def _mat(it: Iterable[str | Path]) -> _RootTuple:
        k = id(it)
        if k not in seen:
            seen[k] = tuple(it)
        return seen[k]

    return (
        _mat(read_roots),
        _mat(write_roots),
        _mat(cache_roots),
        None if calib_roots is None else _mat(calib_roots),
    )
