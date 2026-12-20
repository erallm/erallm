"""Deterministic conformance vector generator and verifier for `format/vectors/`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from erallm_format._trellis_w15_table import (
    CODEBOOK_DIGEST_PREFIX,
    CODEC_ID,
)
from erallm_format.manifest import (
    CHECKPOINT_FORMAT_ID,
    CHECKPOINT_FORMAT_VERSION,
    CODEC_AFFINE,
    CODEC_RAW,
    ArchitectureSpec,
    CodecDeclaration,
    EncodedTensorSpec,
    Manifest,
    open_checkpoint,
    verify_builtin_trellis_w15,
    write_checkpoint_manifest,
)
from erallm_format.q4ples1 import (
    CONTAINER_Q4PLES1,
    Q4PLES1_HEAD_DIM,
    Q4PLES1_N_HEADS,
    Q4PLES1_SCALE_BITS,
    Q4PLES1_VERSION,
    AuxContainerSpec,
    pack_q4ples1_bytes,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_vectors(vectors_dir: Path) -> dict[str, object]:
    """Generate the deterministic minimal native v1 conformance vector."""
    digest = verify_builtin_trellis_w15()
    ckpt_dir = vectors_dir / "minimal_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "weights_00001.bin"
    ple_name = "ple_table.bin"
    shard_bytes = b"ERALLM_SYNTH_SHARD_V1\0" + bytes(range(64))
    (ckpt_dir / shard_name).write_bytes(shard_bytes)
    ple_bytes = pack_q4ples1_bytes(code_bits=256, total_rows=16)
    (ckpt_dir / ple_name).write_bytes(ple_bytes)
    ple_sha = hashlib.sha256(ple_bytes).hexdigest()

    manifest = Manifest(
        format=CHECKPOINT_FORMAT_ID,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=ArchitectureSpec(
            id="synthetic_moe_v1",
            num_layers=1,
            hidden_size=128,
            topology={
                "vocab_size": 1024,
                "layer_types": ["full_attention"],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "head_dim": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "ple_eos_token_id": 1023,
                "ple_layer_ids": [1],
                "rms_norm_eps": 1e-6,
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
            "layers.0.proj": EncodedTensorSpec(
                codec=CODEC_ID,
                rate_n=64,
                shape=(128, 128),
                shard=shard_name,
            )
        },
        eos_token_ids=(248046, 248044),
        aux_containers={
            "ple": AuxContainerSpec(
                container=CONTAINER_Q4PLES1,
                version=Q4PLES1_VERSION,
                file=ple_name,
                codec=CODEC_ID,
                codebook_digest=digest,
                code_bits=256,
                scale_bits=Q4PLES1_SCALE_BITS,
                total_rows=16,
                n_heads=Q4PLES1_N_HEADS,
                head_dim=Q4PLES1_HEAD_DIM,
                sha256=ple_sha,
            )
        },
    )
    manifest_path = write_checkpoint_manifest(manifest, ckpt_dir)
    open_checkpoint(ckpt_dir)

    index: dict[str, object] = {
        "schema_version": 1,
        "codec": CODEC_ID,
        "codebook_digest_sha256": digest,
        "files": {
            "minimal_checkpoint/manifest.json": _sha256_file(manifest_path),
            f"minimal_checkpoint/{ple_name}": ple_sha,
            f"minimal_checkpoint/{shard_name}": _sha256_file(ckpt_dir / shard_name),
        },
    }
    (vectors_dir / "MANIFEST.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index


def verify_vectors(vectors_dir: Path) -> None:
    """Verify checked-in conformance vectors match MANIFEST.json SHA-256 hashes."""
    index = json.loads((vectors_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    if index["codebook_digest_sha256"] != verify_builtin_trellis_w15():
        raise ValueError("vector MANIFEST codebook digest mismatch")
    for rel, expected_sha in index["files"].items():
        path = vectors_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"missing vector file: {rel}")
        got = _sha256_file(path)
        if got != expected_sha:
            raise ValueError(f"vector SHA-256 mismatch for {rel}: {got} != {expected_sha}")
    open_checkpoint(vectors_dir / "minimal_checkpoint")
