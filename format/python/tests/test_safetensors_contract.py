"""R2 regression tests: unconditional Safetensors validation regardless of shard extension."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
from _st_fixtures import write_raw_st

from erallm_format import (
    CHECKPOINT_FORMAT_ID,
    CHECKPOINT_FORMAT_VERSION,
    CODEBOOK_DIGEST_PREFIX,
    CODEBOOK_DIGEST_SHA256,
    CODEC_AFFINE,
    CODEC_ID,
    CODEC_RAW,
    CONTAINER_Q4PLES1,
    Q4PLES1_HEAD_DIM,
    Q4PLES1_N_HEADS,
    Q4PLES1_SCALE_BITS,
    Q4PLES1_VERSION,
    ArchitectureSpec,
    AuxContainerSpec,
    CodecDeclaration,
    EncodedTensorSpec,
    Manifest,
    open_checkpoint,
    pack_q4ples1_bytes,
    write_checkpoint_manifest,
)
from erallm_format.q4ples1 import sha256_file

_AFFINE_HDR = (
    '{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]},'
    '"x.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[32,36]},'
    '"x.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[36,40]}}'
)
_RAW_HDR = '{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]}}'


def _base_manifest(
    tensors: dict[str, EncodedTensorSpec],
    *,
    topology: dict[str, object] | None = None,
    aux_containers: dict[str, AuxContainerSpec] | None = None,
) -> Manifest:
    return Manifest(
        format=CHECKPOINT_FORMAT_ID,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=ArchitectureSpec(
            id="qwen4_moe",
            num_layers=2,
            hidden_size=128,
            topology=topology or {"vocab_size": 1024, "rms_norm_eps": 1e-6},
        ),
        codecs={
            CODEC_ID: CodecDeclaration(
                codebook_digest=CODEBOOK_DIGEST_SHA256,
                digest_prefix=CODEBOOK_DIGEST_PREFIX,
            ),
            CODEC_AFFINE: CodecDeclaration(),
            CODEC_RAW: CodecDeclaration(),
        },
        tensors=tensors,
        eos_token_ids=(248046,),
        aux_containers=aux_containers or {},
    )


@pytest.mark.parametrize(
    ("affine_shard", "raw_shard"),
    [
        ("affine.safetensors", "raw.bin"),
        ("affine.safetensors", "raw.SAFETENSORS"),
        ("affine.bin", "raw.bin"),
    ],
)
def test_r2_rejects_cross_shard_duplicate_key_for_any_extension(
    tmp_path: Path, affine_shard: str, raw_shard: str
) -> None:
    ckpt = tmp_path / f"dup_{affine_shard}_{raw_shard}".replace(".", "_")
    ckpt.mkdir()
    # Start from `.safetensors` filenames and rename to the target non-lowercase extension.
    write_raw_st(ckpt / "affine.safetensors", _AFFINE_HDR, 40)
    write_raw_st(ckpt / "raw.safetensors", _RAW_HDR, 32)
    if affine_shard != "affine.safetensors":
        (ckpt / "affine.safetensors").rename(ckpt / affine_shard)
    if raw_shard != "raw.safetensors":
        (ckpt / "raw.safetensors").rename(ckpt / raw_shard)

    manifest = _base_manifest(
        {
            "x": EncodedTensorSpec(
                codec=CODEC_AFFINE, shape=(2, 32), shard=affine_shard, bits=4, group_size=32
            ),
            "x.weight": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(2, 4), shard=raw_shard, dtype="U32"
            ),
        }
    )
    write_checkpoint_manifest(manifest, ckpt)

    first, second = sorted((affine_shard, raw_shard))
    pattern = (
        rf"duplicate tensor key 'x\.weight' across safetensors shards "
        rf"'{re.escape(first)}' and '{re.escape(second)}'"
    )
    with pytest.raises(ValueError, match=pattern):
        open_checkpoint(ckpt)


@pytest.mark.parametrize(
    ("shard_name", "payload"),
    [
        ("raw.bin", b"NOT_ST"),
        ("raw.bin", b"NOT_A_VALID_SAFETENSORS_HEADER"),
        ("raw.SAFETENSORS", b"NOT_ST"),
    ],
)
def test_r2_rejects_non_safetensors_dummy_shard_regardless_of_extension(
    tmp_path: Path, shard_name: str, payload: bytes
) -> None:
    ckpt = tmp_path / f"dummy_{shard_name}_{len(payload)}".replace(".", "_")
    ckpt.mkdir()
    (ckpt / shard_name).write_bytes(payload)
    manifest = _base_manifest(
        {
            "layers.0.norm": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(4,), shard=shard_name, dtype="BF16"
            )
        }
    )
    write_checkpoint_manifest(manifest, ckpt)
    with pytest.raises(ValueError, match=r"safetensors shard"):
        open_checkpoint(ckpt)


@pytest.mark.parametrize("shard_name", ["weights.bin", "weights.SAFETENSORS"])
def test_r2_validates_trellis_dtype_metadata_and_extra_keys_on_non_safetensors_ext(
    tmp_path: Path, shard_name: str
) -> None:
    ckpt = tmp_path / f"trellis_{shard_name}".replace(".", "_")
    ckpt.mkdir()
    manifest = _base_manifest(
        {
            "layers.0.proj": EncodedTensorSpec(
                codec=CODEC_ID, rate_n=64, shape=(128, 128), shard=shard_name
            )
        }
    )
    write_checkpoint_manifest(manifest, ckpt)

    def _build_hdr(
        suh_dtype: str = "F16",
        meta: dict[str, str] | None = None,
        extra: bool = False,
    ) -> tuple[str, int]:
        hdr: dict[str, object] = {}
        if meta is not None:
            hdr["__metadata__"] = meta
        off = 0
        for key, dt, shape, nbytes in (
            ("layers.0.proj.trellis", "U16", [8, 8, 64], 8192),
            ("layers.0.proj.suh", suh_dtype, [128], 256),
            ("layers.0.proj.svh", "F16", [128], 256),
        ):
            hdr[key] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nbytes]}
            off += nbytes
        if extra:
            hdr["stray.tensor"] = {"dtype": "BF16", "shape": [1], "data_offsets": [off, off + 2]}
            off += 2
        return json.dumps(hdr, sort_keys=True, separators=(",", ":")), off

    hdr_ok, sz_ok = _build_hdr("F16", {"codec": CODEC_ID})
    write_raw_st(ckpt / shard_name, hdr_ok, sz_ok)
    open_checkpoint(ckpt)

    hdr_dt, sz_dt = _build_hdr("BF16", {"codec": CODEC_ID})
    write_raw_st(ckpt / shard_name, hdr_dt, sz_dt)
    with pytest.raises(ValueError, match="expected F16"):
        open_checkpoint(ckpt)

    hdr_leg, sz_leg = _build_hdr("F16", {"codec": "spec" + "1"})
    write_raw_st(ckpt / shard_name, hdr_leg, sz_leg)
    with pytest.raises(ValueError, match="legacy"):
        open_checkpoint(ckpt)

    hdr_extra, sz_extra = _build_hdr("F16", {"codec": CODEC_ID}, extra=True)
    write_raw_st(ckpt / shard_name, hdr_extra, sz_extra)
    with pytest.raises(ValueError, match="not declared by the manifest"):
        open_checkpoint(ckpt)


def test_r2_aux_container_validation_runs_before_safetensors_shards(tmp_path: Path) -> None:
    # 1. Missing aux_containers.ple when ple_layer_ids is non-empty fails before shard header I/O.
    ckpt_missing = tmp_path / "order_missing_ple"
    ckpt_missing.mkdir()
    (ckpt_missing / "raw.bin").write_bytes(b"NOT_ST")
    manifest_missing = _base_manifest(
        {
            "layers.0.norm": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(4,), shard="raw.bin", dtype="BF16"
            )
        },
        topology={"vocab_size": 1024, "ple_layer_ids": [1], "ple_eos_token_id": 1023},
        aux_containers={},
    )
    write_checkpoint_manifest(manifest_missing, ckpt_missing)
    with pytest.raises(ValueError, match=r"aux_containers\.ple"):
        open_checkpoint(ckpt_missing)

    # 2. Corrupt Q4PLES1 magic fails before Safetensors parsing on a dummy shard.
    ckpt_corrupt = tmp_path / "order_corrupt_ple"
    ckpt_corrupt.mkdir()
    (ckpt_corrupt / "raw.bin").write_bytes(b"NOT_ST")
    ple_path = ckpt_corrupt / "ple_table.bin"
    ple_raw = bytearray(pack_q4ples1_bytes(code_bits=256, total_rows=16))
    ple_raw[0:8] = b"BADMAGIC"
    ple_path.write_bytes(bytes(ple_raw))
    manifest_corrupt = _base_manifest(
        {
            "layers.0.norm": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(4,), shard="raw.bin", dtype="BF16"
            )
        },
        topology={"vocab_size": 1024, "ple_layer_ids": [1], "ple_eos_token_id": 1023},
        aux_containers={
            "ple": AuxContainerSpec(
                container=CONTAINER_Q4PLES1,
                version=Q4PLES1_VERSION,
                file="ple_table.bin",
                codec=CODEC_ID,
                codebook_digest=CODEBOOK_DIGEST_SHA256,
                code_bits=256,
                scale_bits=Q4PLES1_SCALE_BITS,
                total_rows=16,
                n_heads=Q4PLES1_N_HEADS,
                head_dim=Q4PLES1_HEAD_DIM,
                sha256=sha256_file(ple_path),
            )
        },
    )
    write_checkpoint_manifest(manifest_corrupt, ckpt_corrupt)
    with pytest.raises(ValueError, match="invalid Q4PLES1 magic"):
        open_checkpoint(ckpt_corrupt)


def test_r1_huge_shape_dims_rejected_instantly(tmp_path: Path) -> None:
    from erallm_format._safetensors import _parse_safetensors_header

    cases = [
        '{"a":{"dtype":"BF16","shape":[1000000000,1000000000,1000000000],"data_offsets":[0,2]}}',
        '{"a":{"dtype":"BF16","shape":[' + ",".join(["20000"] * 5000) + '],"data_offsets":[0,2]}}',
        '{"a":{"dtype":"BF16","shape":['
        + "1"
        + "0" * 4000
        + ","
        + "1"
        + "0" * 4000
        + '],"data_offsets":[0,2]}}',
        '{"a":{"dtype":"BF16","shape":['
        + "1"
        + "0" * 20000
        + ","
        + "1"
        + "0" * 20000
        + '],"data_offsets":[0,2]}}',
    ]
    for idx, hdr_json in enumerate(cases):
        shard = tmp_path / f"huge_{idx}.safetensors"
        write_raw_st(shard, hdr_json, 2)
        t0 = time.perf_counter()
        with pytest.raises(ValueError):
            _parse_safetensors_header(shard, shard.name)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 10.0, f"case {idx} took {elapsed_ms:.2f}ms"


def test_r1_safetensors_offset_coverage_and_overlap_checks(tmp_path: Path) -> None:
    from erallm_format._safetensors import _parse_safetensors_header

    ckpt = tmp_path / "r1_offsets"
    ckpt.mkdir()
    shard = ckpt / "s.safetensors"
    st_manifest = _base_manifest(
        {
            "a": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(1,), shard="s.safetensors", dtype="BF16"
            ),
            "b": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(1,), shard="s.safetensors", dtype="BF16"
            ),
        },
        aux_containers={},
    )
    write_checkpoint_manifest(st_manifest, ckpt)

    # Valid contiguous [0, 2] + [2, 4] with data_len = 4 passes.
    write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}',
        4,
    )
    open_checkpoint(ckpt)

    # (a) Overlapping [0, 2] + [0, 2] with data_len = 4 rejected.
    write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}',
        4,
    )
    with pytest.raises(ValueError, match="overlapping"):
        open_checkpoint(ckpt)

    # (b) Gap [0, 2] + [4, 6] with data_len = 6 rejected.
    write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}',
        6,
    )
    with pytest.raises(ValueError, match="gap"):
        open_checkpoint(ckpt)

    # (c) Trailing unreferenced bytes [0, 2] + [2, 4] with data_len = 6 rejected.
    write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}',
        6,
    )
    with pytest.raises(ValueError, match="trailing"):
        open_checkpoint(ckpt)

    # (d) Leading gap [2, 4] + [4, 6] with data_len = 6 rejected.
    write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}',
        6,
    )
    with pytest.raises(ValueError, match="gap"):
        open_checkpoint(ckpt)

    # (e) 0-byte tensors at boundaries pass header check; interior 0-byte fails as overlap.
    ok_zero = tmp_path / "zero_ok.safetensors"
    write_raw_st(
        ok_zero,
        '{"z0":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"z1":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]}}',
        2,
    )
    assert set(_parse_safetensors_header(ok_zero, ok_zero.name)) == {"z0", "a", "z1"}
    bad_zero = tmp_path / "zero_bad.safetensors"
    write_raw_st(
        bad_zero,
        '{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"z":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]}}',
        4,
    )
    with pytest.raises(ValueError, match="overlapping"):
        _parse_safetensors_header(bad_zero, bad_zero.name)
