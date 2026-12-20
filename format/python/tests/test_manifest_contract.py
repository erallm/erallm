"""Fail-closed contract tests for native `erallm-checkpoint` v1 in Python."""

from __future__ import annotations

import json
import os
import struct
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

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
    Q4PLES1_HEADER_BYTES,
    Q4PLES1_N_HEADS,
    Q4PLES1_SCALE_BITS,
    Q4PLES1_VERSION,
    ArchitectureSpec,
    AuxContainerSpec,
    CodecDeclaration,
    EncodedTensorSpec,
    Manifest,
    RaggedGroupSpec,
    open_checkpoint,
    pack_q4ples1_bytes,
    parse_q4ples1_header,
    validate_manifest,
    validate_q4ples1_file,
    write_checkpoint_manifest,
)
from erallm_format.q4ples1 import sha256_file


def _build_valid_moe_ckpt(root: Path) -> tuple[Path, Manifest]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "shard_00001.bin").write_bytes(b"SHARD_A")
    (root / "shard_00002.bin").write_bytes(b"SHARD_B")
    ple_path = root / "ple_table.bin"
    ple_path.write_bytes(pack_q4ples1_bytes(code_bits=256, total_rows=16))
    gu = (
        RaggedGroupSpec(group_id=0, count=2, rate_n=48, shard="shard_00001.bin"),
        RaggedGroupSpec(group_id=1, count=2, rate_n=64, shard="shard_00002.bin"),
    )
    dn = (
        RaggedGroupSpec(group_id=0, count=1, rate_n=32, shard="shard_00001.bin"),
        RaggedGroupSpec(group_id=1, count=3, rate_n=64, shard="shard_00002.bin"),
    )
    manifest = Manifest(
        format=CHECKPOINT_FORMAT_ID,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=ArchitectureSpec(
            id="qwen4_moe",
            num_layers=2,
            hidden_size=256,
            topology={"num_experts": 4, "vocab_size": 1024, "rms_norm_eps": 1e-6},
        ),
        codecs={
            CODEC_ID: CodecDeclaration(
                codebook_digest=CODEBOOK_DIGEST_SHA256,
                digest_prefix=CODEBOOK_DIGEST_PREFIX,
            ),
            CODEC_AFFINE: CodecDeclaration(),
            CODEC_RAW: CodecDeclaration(),
        },
        tensors={
            "layers.0.norm": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(256,), shard="shard_00001.bin", dtype="BF16"
            ),
            "layers.0.conv1d": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(256, 4, 1), shard="shard_00001.bin", dtype="U16"
            ),
            "layers.0.dense": EncodedTensorSpec(
                codec=CODEC_ID, rate_n=64, shape=(128, 256), shard="shard_00001.bin"
            ),
            "layers.0.mlp.switch_mlp.gate_proj": EncodedTensorSpec(
                codec=CODEC_ID, shape=(4, 128, 256), groups=gu
            ),
            "layers.0.mlp.switch_mlp.up_proj": EncodedTensorSpec(
                codec=CODEC_ID, shape=(4, 128, 256), groups=gu
            ),
            "layers.0.mlp.switch_mlp.down_proj": EncodedTensorSpec(
                codec=CODEC_ID, shape=(4, 256, 128), groups=dn
            ),
            "lm_head": EncodedTensorSpec(
                codec=CODEC_AFFINE,
                shape=(1024, 256),
                shard="shard_00001.bin",
                bits=8,
                group_size=64,
            ),
        },
        eos_token_ids=(248046,),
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
    write_checkpoint_manifest(manifest, root)
    return root, manifest


def _mutate_json(ckpt: Path, mutator: Any) -> None:
    p = ckpt / "manifest.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    mutator(obj)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_valid_moe_and_optional_sha256_and_empty_aux(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "ok")
    assert open_checkpoint(ckpt) == manifest

    _mutate_json(ckpt, lambda o: o["aux_containers"]["ple"].pop("sha256"))
    loaded_no_sha = open_checkpoint(ckpt)
    assert loaded_no_sha.aux_containers["ple"].sha256 is None

    _mutate_json(ckpt, lambda o: o["aux_containers"].clear())
    loaded_empty_aux = open_checkpoint(ckpt)
    assert loaded_empty_aux.aux_containers == {}


def test_rejects_missing_required_native_v1_keys_and_bool_ints(tmp_path: Path) -> None:
    ckpt, _ = _build_valid_moe_ckpt(tmp_path / "missing_topo")
    _mutate_json(ckpt, lambda o: o["architecture"].pop("topology"))
    with pytest.raises(ValueError, match="topology"):
        open_checkpoint(ckpt)

    ckpt2, _ = _build_valid_moe_ckpt(tmp_path / "missing_aux")
    _mutate_json(ckpt2, lambda o: o.pop("aux_containers"))
    with pytest.raises(ValueError, match="aux_containers"):
        open_checkpoint(ckpt2)

    ckpt3, _ = _build_valid_moe_ckpt(tmp_path / "bool_ver")
    _mutate_json(ckpt3, lambda o: o.__setitem__("format_version", True))
    with pytest.raises(ValueError, match="format_version"):
        open_checkpoint(ckpt3)

    ckpt4, _ = _build_valid_moe_ckpt(tmp_path / "bool_experts")
    _mutate_json(ckpt4, lambda o: o["architecture"]["topology"].__setitem__("num_experts", True))
    with pytest.raises(ValueError, match="num_experts"):
        open_checkpoint(ckpt4)


def test_rejects_codec_and_dense_trellis_errors(tmp_path: Path) -> None:
    ckpt, _ = _build_valid_moe_ckpt(tmp_path / "bad_trellis_digest")
    _mutate_json(ckpt, lambda o: o["codecs"][CODEC_ID].pop("codebook_digest"))
    with pytest.raises(ValueError, match="digest"):
        open_checkpoint(ckpt)

    ckpt2, _ = _build_valid_moe_ckpt(tmp_path / "affine_digest")
    _mutate_json(
        ckpt2,
        lambda o: o["codecs"][CODEC_AFFINE].__setitem__("codebook_digest", CODEBOOK_DIGEST_SHA256),
    )
    with pytest.raises(ValueError, match="codebook_digest"):
        open_checkpoint(ckpt2)

    ckpt3, _ = _build_valid_moe_ckpt(tmp_path / "unknown_codec")
    _mutate_json(ckpt3, lambda o: o["codecs"].__setitem__("bogus", {}))
    with pytest.raises(ValueError, match="unsupported codec"):
        open_checkpoint(ckpt3)

    ckpt4, _ = _build_valid_moe_ckpt(tmp_path / "odd_rate")
    _mutate_json(ckpt4, lambda o: o["tensors"]["layers.0.dense"].__setitem__("rate_n", 63))
    with pytest.raises(ValueError, match="rate_n"):
        open_checkpoint(ckpt4)

    ckpt5, _ = _build_valid_moe_ckpt(tmp_path / "bad_shape")
    _mutate_json(ckpt5, lambda o: o["tensors"]["layers.0.dense"].__setitem__("shape", [128, 200]))
    with pytest.raises(ValueError, match="shape"):
        open_checkpoint(ckpt5)


def test_rejects_ragged_moe_errors(tmp_path: Path) -> None:
    # Non-contiguous group_id
    ckpt, _ = _build_valid_moe_ckpt(tmp_path / "gap")
    _mutate_json(
        ckpt,
        lambda o: o["tensors"]["layers.0.mlp.switch_mlp.down_proj"]["groups"][1].__setitem__(
            "group_id", 2
        ),
    )
    with pytest.raises(ValueError, match="group index"):
        open_checkpoint(ckpt)

    # Expert count sum mismatch
    ckpt2, _ = _build_valid_moe_ckpt(tmp_path / "sum_bad")
    _mutate_json(
        ckpt2,
        lambda o: o["tensors"]["layers.0.mlp.switch_mlp.down_proj"]["groups"][0].__setitem__(
            "count", 2
        ),
    )
    with pytest.raises(ValueError, match="expert sum"):
        open_checkpoint(ckpt2)

    # G > 32
    ckpt3, _ = _build_valid_moe_ckpt(tmp_path / "too_many_groups")

    def _make_33(o: dict[str, Any]) -> None:
        o["architecture"]["topology"]["num_experts"] = 33
        g33 = [
            {"group_id": i, "count": 1, "rate_n": 32, "shard": "shard_00001.bin"} for i in range(33)
        ]
        for k in (
            "layers.0.mlp.switch_mlp.gate_proj",
            "layers.0.mlp.switch_mlp.up_proj",
            "layers.0.mlp.switch_mlp.down_proj",
        ):
            o["tensors"][k]["shape"][0] = 33
            o["tensors"][k]["groups"] = g33

    _mutate_json(ckpt3, _make_33)
    with pytest.raises(ValueError, match="group count"):
        open_checkpoint(ckpt3)

    # Mismatched gate_proj vs up_proj
    ckpt4, _ = _build_valid_moe_ckpt(tmp_path / "gate_up_mismatch")
    _mutate_json(
        ckpt4,
        lambda o: o["tensors"]["layers.0.mlp.switch_mlp.up_proj"]["groups"][0].__setitem__(
            "rate_n", 32
        ),
    )
    with pytest.raises(ValueError, match="group splits do not match"):
        open_checkpoint(ckpt4)

    # Outer shard forbidden alongside groups
    ckpt5, _ = _build_valid_moe_ckpt(tmp_path / "outer_shard")
    _mutate_json(
        ckpt5,
        lambda o: o["tensors"]["layers.0.mlp.switch_mlp.down_proj"].__setitem__(
            "shard", "shard_00001.bin"
        ),
    )
    with pytest.raises(ValueError, match="omit top-level rate_n and shard"):
        open_checkpoint(ckpt5)


def test_rejects_affine_and_raw_errors(tmp_path: Path) -> None:
    ckpt, _ = _build_valid_moe_ckpt(tmp_path / "affine_bits")
    _mutate_json(ckpt, lambda o: o["tensors"]["lm_head"].__setitem__("bits", 6))
    with pytest.raises(ValueError, match="bits"):
        open_checkpoint(ckpt)

    ckpt2, _ = _build_valid_moe_ckpt(tmp_path / "affine_gs")
    _mutate_json(ckpt2, lambda o: o["tensors"]["lm_head"].__setitem__("group_size", 16))
    with pytest.raises(ValueError, match="group_size"):
        open_checkpoint(ckpt2)

    ckpt3, _ = _build_valid_moe_ckpt(tmp_path / "raw_dtype")
    _mutate_json(ckpt3, lambda o: o["tensors"]["layers.0.norm"].__setitem__("dtype", "F32"))
    with pytest.raises(ValueError, match="dtype"):
        open_checkpoint(ckpt3)


def test_rejects_q4ples1_binary_and_path_safety_errors(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "q4_err")
    ple_path = ckpt / "ple_table.bin"
    orig = ple_path.read_bytes()

    # Path traversal
    _mutate_json(ckpt, lambda o: o["aux_containers"]["ple"].__setitem__("file", "../ple_table.bin"))
    with pytest.raises(ValueError, match="safe relative filename"):
        open_checkpoint(ckpt)
    write_checkpoint_manifest(manifest, ckpt)

    # Symlink rejection
    link_path = ckpt / "ple_link.bin"
    os.symlink(ple_path, link_path)
    _mutate_json(ckpt, lambda o: o["aux_containers"]["ple"].__setitem__("file", "ple_link.bin"))
    with pytest.raises(ValueError, match="symlink forbidden"):
        open_checkpoint(ckpt)
    write_checkpoint_manifest(manifest, ckpt)

    # Bad magic
    bad_magic = bytearray(orig)
    bad_magic[0:8] = b"BADMAGIC"
    ple_path.write_bytes(bytes(bad_magic))
    with pytest.raises(ValueError, match="invalid Q4PLES1 magic"):
        validate_manifest(manifest, ckpt)

    # Bad digest_u32
    bad_dig = bytearray(orig)
    struct.pack_into("<I", bad_dig, 48, 0xDEADBEEF)
    ple_path.write_bytes(bytes(bad_dig))
    with pytest.raises(ValueError, match="header digest"):
        validate_manifest(manifest, ckpt)

    # Bad offset
    bad_off = bytearray(orig)
    struct.pack_into("<Q", bad_off, 32, 128)
    ple_path.write_bytes(bytes(bad_off))
    with pytest.raises(ValueError, match="offsets mismatch"):
        validate_manifest(manifest, ckpt)

    # Corrupt metadata CRC32
    bad_crc = bytearray(orig)
    bad_crc[Q4PLES1_HEADER_BYTES] ^= 0x01
    ple_path.write_bytes(bytes(bad_crc))
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        validate_manifest(manifest, ckpt)

    # Invalid scale_step <= 0 with recomputed valid CRC32
    bad_meta = bytearray(orig)
    meta_end = Q4PLES1_HEADER_BYTES + Q4PLES1_N_HEADS * (8 + Q4PLES1_HEAD_DIM + 4 + 8)
    lo_step_off = meta_end - Q4PLES1_N_HEADS * 8
    struct.pack_into("<ff", bad_meta, lo_step_off, -2.0, 0.0)
    new_crc = zlib.crc32(bytes(bad_meta[Q4PLES1_HEADER_BYTES:meta_end])) & 0xFFFFFFFF
    struct.pack_into("<I", bad_meta, 56, new_crc)
    ple_path.write_bytes(bytes(bad_meta))
    with pytest.raises(ValueError, match="scale parameters invalid"):
        validate_manifest(manifest, ckpt)

    # SHA-256 mismatch
    ple_path.write_bytes(orig)
    _mutate_json(ckpt, lambda o: o["aux_containers"]["ple"].__setitem__("sha256", "0" * 64))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        open_checkpoint(ckpt)


def test_rejects_non_object_and_explicit_null_codec_declarations(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "codec_strict")

    _mutate_json(ckpt, lambda o: o["codecs"].__setitem__(CODEC_RAW, []))
    with pytest.raises(ValueError, match="must be a JSON object"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["codecs"].__setitem__(CODEC_RAW, {"codebook_digest": None}))
    with pytest.raises(ValueError, match="must be a string"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["codecs"].__setitem__(CODEC_AFFINE, {"digest_prefix": None}))
    with pytest.raises(ValueError, match="must be a string"):
        open_checkpoint(ckpt)


def test_rejects_float_and_rust_out_of_range_integers(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "int_bounds")

    _mutate_json(ckpt, lambda o: o.__setitem__("format_version", 1.0))
    with pytest.raises(ValueError, match="format_version"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["architecture"].__setitem__("hidden_size", 1 << 64))
    with pytest.raises(ValueError, match="unsigned range"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["architecture"].__setitem__("num_layers", 1.0))
    with pytest.raises(ValueError, match="must be an integer"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o.__setitem__("eos_token_ids", [1 << 32]))
    with pytest.raises(ValueError, match="unsigned range"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["aux_containers"]["ple"].__setitem__("total_rows", 1 << 64))
    with pytest.raises(ValueError, match="unsigned range"):
        open_checkpoint(ckpt)

    bad_arch_manifest = replace(
        manifest, architecture=replace(manifest.architecture, hidden_size=1 << 64)
    )
    with pytest.raises(ValueError, match="unsigned range"):
        validate_manifest(bad_arch_manifest, ckpt)


def test_rejects_duplicate_json_keys_and_non_finite_constants(tmp_path: Path) -> None:
    ckpt, _ = _build_valid_moe_ckpt(tmp_path / "json_strict")
    manifest_path = ckpt / "manifest.json"
    orig_text = manifest_path.read_text(encoding="utf-8")

    dup_text = orig_text.replace('"num_layers": 2,', '"num_layers": 2, "num_layers": 3,', 1)
    manifest_path.write_text(dup_text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        open_checkpoint(ckpt)

    for needle, repl in (
        ('"raw": {}', '"raw": {"codebook_digest": "bad"}, "raw": {}'),
        ('"raw": {}', '"raw": {"x": 1, "x": 2}'),
        ('"num_experts": 4,', '"num_experts": 4, "num_experts": 8,'),
    ):
        assert needle in orig_text
        manifest_path.write_text(orig_text.replace(needle, repl, 1), encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate JSON key"):
            open_checkpoint(ckpt)

    # Single unique unknown key inside codec matches Rust behavior.
    manifest_path.write_text(orig_text.replace('"raw": {}', '"raw": {"x": 1}', 1), encoding="utf-8")
    open_checkpoint(ckpt)

    for bad_const in ("NaN", "Infinity", "-Infinity"):
        nan_text = orig_text.replace('"rms_norm_eps": 1e-06', f'"rms_norm_eps": {bad_const}', 1)
        manifest_path.write_text(nan_text, encoding="utf-8")
        with pytest.raises(ValueError, match="non-standard JSON constant"):
            open_checkpoint(ckpt)


def test_rejects_q4ples1_reserved_words_and_direct_validate_spec_errors(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "q4_direct")
    ple_path = ckpt / "ple_table.bin"
    ple_spec = manifest.aux_containers["ple"]
    orig = ple_path.read_bytes()

    validate_q4ples1_file(ple_path, ple_spec)

    for offset in (52, 60):
        bad_res = bytearray(orig)
        struct.pack_into("<I", bad_res, offset, 1)
        with pytest.raises(ValueError, match="reserved header words"):
            parse_q4ples1_header(bytes(bad_res))
        ple_path.write_bytes(bytes(bad_res))
        with pytest.raises(ValueError, match="reserved header words"):
            validate_q4ples1_file(ple_path, ple_spec)

    ple_path.write_bytes(orig)
    with pytest.raises(ValueError, match="unsupported aux container"):
        validate_q4ples1_file(ple_path, replace(ple_spec, container="OTHER"))
    with pytest.raises(ValueError, match="unsupported Q4PLES1 codec"):
        validate_q4ples1_file(ple_path, replace(ple_spec, codec=CODEC_RAW))
    with pytest.raises(ValueError, match="codebook_digest mismatch"):
        validate_q4ples1_file(ple_path, replace(ple_spec, codebook_digest="0" * 64))


def test_rejects_trailing_and_double_slash_paths(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "slash_paths")
    for bad_path in ("ple_table.bin/", "ple_table.bin\\", "sub//ple_table.bin"):
        write_checkpoint_manifest(manifest, ckpt)
        _mutate_json(ckpt, lambda o, p=bad_path: o["aux_containers"]["ple"].__setitem__("file", p))
        with pytest.raises(ValueError, match="safe relative filename"):
            open_checkpoint(ckpt)


def test_rejects_symlinked_manifest_json(tmp_path: Path) -> None:
    ckpt, _ = _build_valid_moe_ckpt(tmp_path / "sym_manifest")
    real_manifest = tmp_path / "real_manifest.json"
    (ckpt / "manifest.json").rename(real_manifest)
    os.symlink(real_manifest, ckpt / "manifest.json")
    with pytest.raises(ValueError, match="symlink forbidden"):
        open_checkpoint(ckpt)


def test_rejects_legacy_sidecars_eos_conflict_and_legacy_naming(tmp_path: Path) -> None:
    legacy_tok = "spec" + "1"
    for sidecar in (
        "config.json",
        "model.safetensors.index.json",
        f"q4_ple_{legacy_tok}.bin",
        f"q4_ple_{legacy_tok}.json",
    ):
        ckpt, _ = _build_valid_moe_ckpt(tmp_path / f"sidecar_{sidecar}")
        (ckpt / sidecar).write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="legacy sidecar"):
            open_checkpoint(ckpt)

    ckpt_eos, _ = _build_valid_moe_ckpt(tmp_path / "gen_eos_conflict")
    (ckpt_eos / "generation_config.json").write_text('{"eos_token_id": [99]}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"generation_config\.json"):
        open_checkpoint(ckpt_eos)
    (ckpt_eos / "generation_config.json").write_text('{"eos_token_id": [248046]}', encoding="utf-8")
    open_checkpoint(ckpt_eos)

    ckpt_key, _ = _build_valid_moe_ckpt(tmp_path / "legacy_key")
    _mutate_json(ckpt_key, lambda o: o.__setitem__(f"q4_ple_{legacy_tok}", {"version": 1}))
    with pytest.raises(ValueError, match="legacy"):
        open_checkpoint(ckpt_key)

    ckpt_codec_key, _ = _build_valid_moe_ckpt(tmp_path / "legacy_codec_key")
    _mutate_json(ckpt_codec_key, lambda o: o["codecs"][CODEC_ID].__setitem__(legacy_tok, True))
    with pytest.raises(ValueError, match="legacy"):
        open_checkpoint(ckpt_codec_key)

    ckpt_fname, _ = _build_valid_moe_ckpt(tmp_path / "legacy_shard_name")
    (ckpt_fname / "shard_00001.bin").rename(ckpt_fname / f"{legacy_tok}.bin")
    _mutate_json(
        ckpt_fname,
        lambda o: o["tensors"]["layers.0.norm"].__setitem__("shard", f"{legacy_tok}.bin"),
    )
    with pytest.raises(ValueError, match="legacy"):
        open_checkpoint(ckpt_fname)


def test_rejects_invalid_ple_topology_and_norm_convention(tmp_path: Path) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "topo_checks")
    _mutate_json(ckpt, lambda o: o["architecture"]["topology"].__setitem__("ple_layer_ids", [0]))
    with pytest.raises(ValueError, match="1-based range"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["architecture"]["topology"].__setitem__("ple_layer_ids", [1]))
    with pytest.raises(ValueError, match="ple_eos_token_id"):
        open_checkpoint(ckpt)

    write_checkpoint_manifest(manifest, ckpt)
    _mutate_json(ckpt, lambda o: o["architecture"]["topology"].__setitem__("ple_eos_token_id", -1))
    with pytest.raises(ValueError, match="ple_eos_token_id"):
        open_checkpoint(ckpt)

    for bad_nc in ("unknown", None):
        write_checkpoint_manifest(manifest, ckpt)
        _mutate_json(
            ckpt,
            lambda o, v=bad_nc: o["architecture"]["topology"].__setitem__("norm_convention", v),
        )
        with pytest.raises(ValueError, match="norm_convention"):
            open_checkpoint(ckpt)


def test_rejects_empty_tensors_empty_shards_bad_safetensors_and_neg_mu_scale(
    tmp_path: Path,
) -> None:
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "empty_tensors")
    _mutate_json(ckpt, lambda o: o.__setitem__("tensors", {}))
    with pytest.raises(ValueError, match="must not be empty"):
        open_checkpoint(ckpt)

    ckpt_zero, _ = _build_valid_moe_ckpt(tmp_path / "zero_shard")
    (ckpt_zero / "shard_00001.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="0 bytes"):
        open_checkpoint(ckpt_zero)

    # Safetensors shard with BF16 suh/svh fails closed while F16 passes.
    ckpt_st = tmp_path / "st_trellis"
    ckpt_st.mkdir()
    shard = ckpt_st / "model-00001-of-00001.safetensors"
    st_manifest = replace(
        manifest,
        tensors={
            "layers.0.proj": EncodedTensorSpec(
                codec=CODEC_ID, rate_n=64, shape=(128, 128), shard=shard.name
            )
        },
        aux_containers={},
    )
    write_checkpoint_manifest(st_manifest, ckpt_st)

    def _write_st(dtype: str, meta: dict[str, str] | None = None) -> None:
        hdr: dict[str, Any] = {}
        if meta is not None:
            hdr["__metadata__"] = meta
        data = b""
        for k, ty, shape, n in (
            ("trellis", "U16", [8, 8, 64], 4096),
            ("suh", dtype, [128], 128),
            ("svh", dtype, [128], 128),
        ):
            hdr[f"layers.0.proj.{k}"] = {
                "dtype": ty,
                "shape": shape,
                "data_offsets": [len(data), len(data) + 2 * n],
            }
            data += bytes(2 * n)
        hb = json.dumps(hdr).encode("utf-8")
        hb += b" " * (-len(hb) % 8)
        shard.write_bytes(struct.pack("<Q", len(hb)) + hb + data)

    _write_st("F16", {"codec": CODEC_ID})
    open_checkpoint(ckpt_st)

    _write_st("BF16", {"codec": CODEC_ID})
    with pytest.raises(ValueError, match="expected F16"):
        open_checkpoint(ckpt_st)

    _write_st("F16", {"codec": "spec" + "1"})
    with pytest.raises(ValueError, match="legacy"):
        open_checkpoint(ckpt_st)

    # F06: negative mu_scale in Q4PLES1 must fail closed.
    ckpt_ple, ple_man = _build_valid_moe_ckpt(tmp_path / "neg_mu_scale")
    ple_path = ckpt_ple / "ple_table.bin"
    raw = bytearray(ple_path.read_bytes())
    meta_end = Q4PLES1_HEADER_BYTES + Q4PLES1_N_HEADS * (8 + Q4PLES1_HEAD_DIM + 4 + 8)
    mu_scale_off = Q4PLES1_HEADER_BYTES + Q4PLES1_N_HEADS * (8 + Q4PLES1_HEAD_DIM)
    struct.pack_into("<f", raw, mu_scale_off, -1.0)
    struct.pack_into(
        "<I", raw, 56, zlib.crc32(bytes(raw[Q4PLES1_HEADER_BYTES:meta_end])) & 0xFFFFFFFF
    )
    ple_path.write_bytes(bytes(raw))
    ple_spec = replace(ple_man.aux_containers["ple"], sha256=sha256_file(ple_path))
    with pytest.raises(ValueError, match="mu_scale invalid"):
        validate_q4ples1_file(ple_path, ple_spec)


def _write_raw_st(path: Path, hdr_json: str, data_len: int) -> None:
    hb = hdr_json.encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(data_len))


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
        _write_raw_st(shard, hdr_json, 2)
        t0 = time.perf_counter()
        with pytest.raises(ValueError):
            _parse_safetensors_header(shard, shard.name)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 10.0, f"case {idx} took {elapsed_ms:.2f}ms"


def test_r1_safetensors_offset_coverage_and_overlap_checks(tmp_path: Path) -> None:
    from erallm_format._safetensors import _parse_safetensors_header

    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "r1_offsets")
    shard = ckpt / "s.safetensors"
    st_manifest = replace(
        manifest,
        tensors={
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
    _write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}',
        4,
    )
    open_checkpoint(ckpt)

    # (a) Overlapping [0, 2] + [0, 2] with data_len = 4 rejected.
    _write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}',
        4,
    )
    with pytest.raises(ValueError, match="overlapping"):
        open_checkpoint(ckpt)

    # (b) Gap [0, 2] + [4, 6] with data_len = 6 rejected.
    _write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}',
        6,
    )
    with pytest.raises(ValueError, match="gap"):
        open_checkpoint(ckpt)

    # (c) Trailing unreferenced bytes [0, 2] + [2, 4] with data_len = 6 rejected.
    _write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}',
        6,
    )
    with pytest.raises(ValueError, match="trailing"):
        open_checkpoint(ckpt)

    # (d) Leading gap [2, 4] + [4, 6] with data_len = 6 rejected.
    _write_raw_st(
        shard,
        '{"a":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}',
        6,
    )
    with pytest.raises(ValueError, match="gap"):
        open_checkpoint(ckpt)

    # (e) 0-byte tensors at boundaries pass header check; interior 0-byte fails as overlap.
    ok_zero = tmp_path / "zero_ok.safetensors"
    _write_raw_st(
        ok_zero,
        '{"z0":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"z1":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]}}',
        2,
    )
    assert set(_parse_safetensors_header(ok_zero, ok_zero.name)) == {"z0", "a", "z1"}
    bad_zero = tmp_path / "zero_bad.safetensors"
    _write_raw_st(
        bad_zero,
        '{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"z":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]}}',
        4,
    )
    with pytest.raises(ValueError, match="overlapping"):
        _parse_safetensors_header(bad_zero, bad_zero.name)


def test_r1_cross_shard_duplicate_physical_keys_and_missing_ple_aux(tmp_path: Path) -> None:
    # Finding 3: duplicate physical tensor key `x.weight` across affine and raw shards.
    ckpt, manifest = _build_valid_moe_ckpt(tmp_path / "r1_dup_keys")
    _write_raw_st(
        ckpt / "affine.safetensors",
        '{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]},"x.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[32,36]},"x.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[36,40]}}',
        40,
    )
    _write_raw_st(
        ckpt / "raw.safetensors",
        '{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]}}',
        32,
    )
    dup_manifest = replace(
        manifest,
        tensors={
            "x": EncodedTensorSpec(
                codec=CODEC_AFFINE, shape=(2, 32), shard="affine.safetensors", bits=4, group_size=32
            ),
            "x.weight": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(2, 4), shard="raw.safetensors", dtype="U32"
            ),
        },
        aux_containers={},
    )
    write_checkpoint_manifest(dup_manifest, ckpt)
    with pytest.raises(
        ValueError, match=r"duplicate tensor key 'x\.weight'.*affine\.safetensors.*raw\.safetensors"
    ):
        open_checkpoint(ckpt)

    # Same-shard alias (`x` affine + `x.weight` raw in the same shard) must also fail.
    same_manifest = replace(
        dup_manifest,
        tensors={
            **dup_manifest.tensors,
            "x.weight": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(2, 4), shard="affine.safetensors", dtype="U32"
            ),
        },
    )
    write_checkpoint_manifest(same_manifest, ckpt)
    with pytest.raises(ValueError, match="claimed by multiple"):
        open_checkpoint(ckpt)

    # Finding 4: removing aux_containers.ple when ple_layer_ids is declared must fail.
    ckpt_ple, _ = _build_valid_moe_ckpt(tmp_path / "r1_missing_ple_aux")
    _mutate_json(
        ckpt_ple,
        lambda o: (
            o["architecture"]["topology"].__setitem__("ple_layer_ids", [1]),
            o["architecture"]["topology"].__setitem__("ple_eos_token_id", 1023),
            o["aux_containers"].pop("ple"),
        ),
    )
    with pytest.raises(ValueError, match=r"aux_containers\.ple"):
        open_checkpoint(ckpt_ple)

    # Clearing ple_layer_ids allows empty aux_containers.
    _mutate_json(ckpt_ple, lambda o: o["architecture"]["topology"].__setitem__("ple_layer_ids", []))
    open_checkpoint(ckpt_ple)
