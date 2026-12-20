"""0-GPU format contract, conformance vector, and Rust CLI cross-language tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from _st_fixtures import write_manifest_safetensors_shards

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
    RaggedGroupSpec,
    open_checkpoint,
    pack_q4ples1_bytes,
    trellis_w15_pair,
    verify_builtin_trellis_w15,
    write_checkpoint_manifest,
)
from erallm_format.q4ples1 import sha256_file
from erallm_format.vectors import generate_vectors, verify_vectors

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_builtin_trellis_w15_digest_and_lookup() -> None:
    digest = verify_builtin_trellis_w15()
    assert digest == CODEBOOK_DIGEST_SHA256
    assert digest.startswith(CODEBOOK_DIGEST_PREFIX)
    assert CODEBOOK_DIGEST_PREFIX == "37f72431"
    assert trellis_w15_pair(16) == (0x84D1CF89, 0x8FE08947)
    assert trellis_w15_pair(17) is None
    assert trellis_w15_pair(128) == (0x80003811, 0x8FFC8FFC)


def test_checked_in_vectors_match_deterministic_regeneration(tmp_path: Path) -> None:
    vectors_dir = REPO_ROOT / "format/vectors"
    verify_vectors(vectors_dir)
    regen_dir = tmp_path / "regen"
    regen_index = generate_vectors(regen_dir)
    checked_manifest = (vectors_dir / "MANIFEST.json").read_text(encoding="utf-8")
    regen_manifest = (regen_dir / "MANIFEST.json").read_text(encoding="utf-8")
    assert regen_manifest == checked_manifest
    assert regen_index["codebook_digest_sha256"] == CODEBOOK_DIGEST_SHA256
    minimal_text = (vectors_dir / "minimal_checkpoint/manifest.json").read_text(encoding="utf-8")
    assert ("spec" + "1") not in minimal_text.lower()


def test_open_checkpoint_rejects_bad_format(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_ckpt"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text('{"format": "wrong", "format_version": 1}')
    with pytest.raises(ValueError, match="unsupported format"):
        open_checkpoint(bad_dir)


def test_python_full_moe_checkpoint_passes_rust_erallm_cli(tmp_path: Path) -> None:
    """Cross-language round-trip: Python writes full MoE+affine+raw+Q4PLES1, Rust CLI validates."""
    ckpt = tmp_path / "moe_ckpt"
    ckpt.mkdir()
    ple_path = ckpt / "ple_table.bin"
    ple_path.write_bytes(pack_q4ples1_bytes(code_bits=256, total_rows=16))
    digest = verify_builtin_trellis_w15()

    gu_groups = (
        RaggedGroupSpec(group_id=0, count=2, rate_n=48, shard="shard_00001.bin"),
        RaggedGroupSpec(group_id=1, count=2, rate_n=64, shard="shard_00002.bin"),
    )
    dn_groups = (
        RaggedGroupSpec(group_id=0, count=1, rate_n=32, shard="shard_00001.bin"),
        RaggedGroupSpec(group_id=1, count=2, rate_n=48, shard="shard_00002.bin"),
        RaggedGroupSpec(group_id=2, count=1, rate_n=64, shard="shard_00002.bin"),
    )
    manifest = Manifest(
        format=CHECKPOINT_FORMAT_ID,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=ArchitectureSpec(
            id="qwen4_moe",
            num_layers=2,
            hidden_size=256,
            topology={
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "ple_eos_token_id": 248044,
                "ple_layer_ids": [2],
            },
        ),
        codecs={
            CODEC_ID: CodecDeclaration(
                codebook_digest=digest,
                digest_prefix=CODEBOOK_DIGEST_PREFIX,
            ),
            CODEC_AFFINE: CodecDeclaration(),
            CODEC_RAW: CodecDeclaration(),
        },
        tensors={
            "layers.0.input_layernorm": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(256,), shard="shard_00001.bin", dtype="BF16"
            ),
            "layers.0.linear_attn.conv1d": EncodedTensorSpec(
                codec=CODEC_RAW, shape=(256, 4, 1), shard="shard_00001.bin", dtype="BF16"
            ),
            "layers.0.mlp.shared_expert.gate_proj": EncodedTensorSpec(
                codec=CODEC_ID, rate_n=64, shape=(128, 256), shard="shard_00001.bin"
            ),
            "layers.0.mlp.switch_mlp.gate_proj": EncodedTensorSpec(
                codec=CODEC_ID, shape=(4, 128, 256), groups=gu_groups
            ),
            "layers.0.mlp.switch_mlp.up_proj": EncodedTensorSpec(
                codec=CODEC_ID, shape=(4, 128, 256), groups=gu_groups
            ),
            "layers.0.mlp.switch_mlp.down_proj": EncodedTensorSpec(
                codec=CODEC_ID, shape=(4, 256, 128), groups=dn_groups
            ),
            "lm_head": EncodedTensorSpec(
                codec=CODEC_AFFINE,
                shape=(1024, 256),
                shard="shard_00001.bin",
                bits=8,
                group_size=64,
            ),
            "mtp.0.proj": EncodedTensorSpec(
                codec=CODEC_AFFINE,
                shape=(256, 256),
                shard="shard_00002.bin",
                bits=4,
                group_size=128,
            ),
        },
        eos_token_ids=(248046, 248044),
        aux_containers={
            "ple": AuxContainerSpec(
                container=CONTAINER_Q4PLES1,
                version=Q4PLES1_VERSION,
                file="ple_table.bin",
                codec=CODEC_ID,
                codebook_digest=digest,
                code_bits=256,
                scale_bits=Q4PLES1_SCALE_BITS,
                total_rows=16,
                n_heads=Q4PLES1_N_HEADS,
                head_dim=Q4PLES1_HEAD_DIM,
                sha256=sha256_file(ple_path),
            )
        },
    )
    legacy_tok = "spec" + "1"
    write_manifest_safetensors_shards(manifest, ckpt)
    mpath = write_checkpoint_manifest(manifest, ckpt)
    assert legacy_tok not in mpath.read_text(encoding="utf-8").lower()
    loaded = open_checkpoint(ckpt)
    assert loaded == manifest

    proc = subprocess.run(
        [
            "cargo",
            "run",
            "--locked",
            "--quiet",
            "--bin",
            "erallm",
            "--",
            "check",
            "--checkpoint",
            str(ckpt),
            "--json",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert legacy_tok not in proc.stdout.lower()
    out = json.loads(proc.stdout)
    assert out["status"] == "ok"
    assert out["format"] == CHECKPOINT_FORMAT_ID
    assert out["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert out["architecture"] == "qwen4_moe"
    assert out["tensor_count"] == len(manifest.tensors)
