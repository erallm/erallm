"""0-torch CPU regression tests for `_io.file_sha256` chunk validation and `cli_alloc` atomic JSON writes."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from erallm_quant import _io, cli_alloc, export
from erallm_quant.export import io_atomic


def test_cli_alloc_atomic_write_json_preserves_exact_bytes_and_creates_parents(
    tmp_path: Path,
) -> None:
    target = tmp_path / "nested" / "dir" / "alloc_plan.json"
    payload: dict[str, Any] = {
        "z_key": "caf\u00e9",
        "a_key": [1, 2, 3],
        "nested": {"b": True, "a": None},
    }
    cli_alloc._atomic_write_json(target, payload)

    raw = target.read_bytes()
    expected = (json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    assert raw == expected
    assert b"\\u00e9" in raw
    assert b"caf\xc3\xa9" not in raw
    assert raw.endswith(b"\n")
    assert raw.index(b'"z_key"') < raw.index(b'"a_key"')
    assert list(target.parent.iterdir()) == [target]
    assert "torch" not in sys.modules


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_cli_alloc_atomic_write_json_rejects_nonfinite_without_side_effects(
    tmp_path: Path, bad_val: float
) -> None:
    parent = tmp_path / "never_created"
    target = parent / "alloc_plan.json"
    with pytest.raises(ValueError):
        cli_alloc._atomic_write_json(target, {"bad": bad_val})
    assert not target.exists()
    assert not parent.exists()


def test_cli_alloc_atomic_write_json_cleans_sibling_part_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "alloc_plan.json"
    original_bytes = b'{"keep": true}\n'
    target.write_bytes(original_bytes)

    seen_temps: list[Path] = []

    def _boom_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        src_p = Path(src)
        seen_temps.append(src_p)
        assert Path(dst) == target
        assert src_p.parent == target.parent
        assert src_p.name.startswith(f".{target.name}.")
        assert src_p.name.endswith(".part")
        assert src_p.is_file()
        raise OSError("simulated os.replace failure")

    monkeypatch.setattr(_io.os, "replace", _boom_replace)

    with pytest.raises(OSError, match=r"simulated os\.replace failure"):
        cli_alloc._atomic_write_json(target, {"updated": 1})

    assert len(seen_temps) == 1
    assert not seen_temps[0].exists()
    assert target.read_bytes() == original_bytes
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("chunk", [1, 7, None])
def test_file_sha256_matches_hashlib_across_chunk_sizes(tmp_path: Path, chunk: int | None) -> None:
    assert io_atomic.file_sha256 is _io.file_sha256
    assert export.file_sha256 is _io.file_sha256

    sample = bytes(range(256)) + b"erallm-quant-sha256-guard\n"
    sample_path = tmp_path / "payload.bin"
    sample_path.write_bytes(sample)
    expected = hashlib.sha256(sample).hexdigest()

    empty_path = tmp_path / "empty.bin"
    empty_path.write_bytes(b"")
    expected_empty = hashlib.sha256(b"").hexdigest()

    for fn in (_io.file_sha256, io_atomic.file_sha256):
        if chunk is None:
            assert fn(sample_path) == expected
            assert fn(empty_path) == expected_empty
        else:
            assert fn(sample_path, chunk=chunk) == expected
            assert fn(empty_path, chunk=chunk) == expected_empty


@pytest.mark.parametrize("bad_chunk", [0, -1, -4096, False, True, 1.5, "4", None])
def test_file_sha256_rejects_nonpositive_or_non_int_chunk(tmp_path: Path, bad_chunk: Any) -> None:
    sample_path = tmp_path / "nonempty.bin"
    sample_path.write_bytes(b"nonempty payload")

    for fn in (_io.file_sha256, io_atomic.file_sha256):
        with pytest.raises(ValueError, match="chunk must be a positive int"):
            fn(sample_path, chunk=bad_chunk)
