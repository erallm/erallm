"""CPU coverage for file-backed Stage B shard assembly."""

from __future__ import annotations

import os
import tracemalloc
from pathlib import Path
from unittest import mock

import pytest

from erallm_format import CODEC_ID
from erallm_quant import export
from erallm_quant.dense.stage_b_assemble import _assemble_stage_b_shards
from erallm_quant.export import io_atomic


def test_stage_b_bounds_payload_memory_and_matches_bytes_writer(tmp_path: Path) -> None:
    src = tmp_path / "stage"
    src.mkdir()
    (src / "tokenizer.json").write_text("{}")
    out = tmp_path / "out"
    expected = tmp_path / "expected"
    size = (24 << 20) + 3
    groups = {
        "root": {"z": ("U8", [size], b"x" * size), "a": ("I32", [1], b"abcd")},
        "dense_L00": {"y": ("BF16", [2], b"1234")},
        "experts_L00": {"b": ("U16", [2], b"5678")},
        "mtp": {"c": ("F32", [0], b"")},
    }
    with export.ShardedSafetensorsWriter(
        expected,
        max_shard_gb=0.01,
        metadata={"format": "pt", "codec": CODEC_ID},
        allowed_write_roots=(tmp_path,),
    ) as writer:
        for name, tensors in groups.items():
            export.write_safetensors_atomic(
                src / f"{name}.safetensors", tensors, allowed_write_roots=(tmp_path,)
            )
            writer.add_group(tensors)
        reference = writer.finalize()
    assert reference["n_shards"] == 2

    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        info, _, _ = _assemble_stage_b_shards(
            md=src,
            out_dir=out,
            job_dir=tmp_path / "job",
            sa_dir=src,
            stage_b_dir=src,
            n_layers=1,
            cfg={},
            src_cfg={"eos_token_id": 1},
            embed_bits=8,
            mtp_layer0_dense="trellis",
            max_shard_gb=0.01,
            tokenizer_src_dir=None,
            emit_manifest=False,
            stage_read_roots=(src,),
            model_read_roots=(src,),
            allowed_read_roots=(src,),
            allowed_write_roots=(tmp_path,),
            writer_cls=export.ShardedSafetensorsWriter,
        )
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not tracing:
            tracemalloc.stop()
    assert peak < 16 << 20
    assert info == reference
    for name in info["shard_sizes"]:
        assert export.file_sha256(out / name) == export.file_sha256(expected / name)


@pytest.mark.parametrize("failure", ["truncate", "replace", "fsync", "publish"])
def test_file_group_failure_keeps_previous_shards(tmp_path: Path, failure: str) -> None:
    out = tmp_path / "out"
    out.mkdir()
    previous = {f"model-{i:05d}-of-00002.safetensors": bytes([i]) for i in (1, 2)}
    for name, data in previous.items():
        (out / name).write_bytes(data)
    source = tmp_path / "source.safetensors"
    size = 1 << 20
    export.write_safetensors_atomic(
        source, {"x": ("U8", [size], b"x" * size)}, allowed_write_roots=(tmp_path,)
    )
    replace = os.replace

    def fail_second(src: Path, dst: Path) -> None:
        if src.name.startswith(".staged_shard_") and dst.name.startswith("model-00002"):
            raise OSError("second replacement")
        replace(src, dst)

    with (
        export.ShardedSafetensorsWriter(
            out, max_shard_gb=0.001, allowed_write_roots=(tmp_path,)
        ) as writer,
        source.open("rb") as held,
        mock.patch.object(io_atomic, "open", create=True, return_value=held),
    ):
        writer.add_file_group(source, allowed_read_roots=(tmp_path,))
        assert not held.closed
        if failure == "truncate":
            os.truncate(source, size // 2)
            with pytest.raises(EOFError, match="Short safetensors payload"):
                writer.finalize()
        elif failure == "fsync":
            with (
                mock.patch.object(os, "fsync", side_effect=OSError("staging failed")),
                pytest.raises(OSError, match="staging failed"),
            ):
                writer.finalize()
        else:
            writer.add_group({"y": ("U8", [1], b"y")})
            assert held.closed
            if failure == "replace":
                other = tmp_path / "new.safetensors"
                other.write_bytes(source.read_bytes())
                other.replace(source)
                with pytest.raises(ValueError, match="input changed"):
                    writer.finalize()
            else:
                with (
                    mock.patch.object(os, "replace", side_effect=fail_second),
                    pytest.raises(OSError, match="second replacement"),
                ):
                    writer.finalize()
        assert held.closed
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous
