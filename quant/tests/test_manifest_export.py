"""0-GPU tests for native `erallm-checkpoint` v1 manifest emission and Python/Rust CLI conformance."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _fixtures import add_affine_entries

import erallm_format
from erallm_quant import export, trellis
from erallm_quant.export.manifest_adapter import (
    build_checkpoint_manifest,
    collect_checkpoint_tensors,
    resolve_eos_token_ids,
    write_and_validate_checkpoint_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_rust_check(ckpt_dir: Path) -> subprocess.CompletedProcess[str]:
    cargo = shutil.which("cargo")
    assert cargo is not None, "cargo executable required for @pytest.mark.rust_cli test"
    return subprocess.run(
        [
            cargo,
            "run",
            "--locked",
            "--quiet",
            "--bin",
            "erallm",
            "--",
            "check",
            "--checkpoint",
            str(ckpt_dir),
            "--json",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _write_valid_ple_table(path: Path, *, code_bits: int = 512, total_rows: int = 32) -> Path:
    rng = np.random.default_rng(20261208)
    n_heads = 16
    code_bytes = code_bits // 8
    mult, mask = trellis.trellis_w15_pair_strict((code_bits // 128) * 16)
    pairs = np.tile(np.array([mult, mask], dtype="<u4"), (n_heads, 1))
    hdr = export.pack_ple_bin_header(
        code_bits=code_bits,
        total_rows=total_rows,
        uniform_f=4,
        trellis_pairs_16=pairs,
        mu_fp8_u8=np.zeros((n_heads, 128), dtype=np.uint8),
        mu_scale_f32=np.full((n_heads,), 0.01, dtype=np.float32),
        scale_lo_f32=np.full((n_heads,), -4.0, dtype=np.float32),
        scale_step_f32=np.full((n_heads,), 0.03, dtype=np.float32),
    )
    codes = rng.integers(0, 256, size=(total_rows, code_bytes), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(total_rows,), dtype=np.uint8)
    path.write_bytes(hdr + codes.tobytes() + scales.tobytes())
    return path


def _write_synthetic_full_checkpoint(ckpt_dir: Path) -> tuple[Path, erallm_format.Manifest]:
    """Build a multi-shard synthetic v1 checkpoint covering every codec, raw dtype, ragged MoE, and Q4PLES1."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard1: dict[str, tuple[str, list[int], bytes]] = {
        # Dense trellis-w15
        "layers.0.self_attn.o_proj.trellis": export.tensor_entry(
            np.zeros((8, 8, 64), dtype=np.uint16), "U16"
        ),
        "layers.0.self_attn.o_proj.suh": export.tensor_entry(
            np.ones((128,), dtype=np.float16), "F16"
        ),
        "layers.0.self_attn.o_proj.svh": export.tensor_entry(
            np.ones((128,), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.shared_expert.gate_proj.trellis": export.tensor_entry(
            np.zeros((8, 16, 96), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.shared_expert.gate_proj.suh": export.tensor_entry(
            np.ones((128,), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.shared_expert.gate_proj.svh": export.tensor_entry(
            np.ones((256,), dtype=np.float16), "F16"
        ),
        # Ragged MoE group 0
        "layers.0.mlp.switch_mlp.gate_proj.g0.trellis": export.tensor_entry(
            np.zeros((2, 8, 8, 48), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.switch_mlp.gate_proj.g0.suh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.gate_proj.g0.svh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.up_proj.g0.trellis": export.tensor_entry(
            np.zeros((2, 8, 8, 48), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.switch_mlp.up_proj.g0.suh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.up_proj.g0.svh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.down_proj.g0.trellis": export.tensor_entry(
            np.zeros((1, 8, 8, 32), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.switch_mlp.down_proj.g0.suh": export.tensor_entry(
            np.ones((1, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.down_proj.g0.svh": export.tensor_entry(
            np.ones((1, 128), dtype=np.float16), "F16"
        ),
        # Raw tensors covering all 5 allowed dtypes (BF16, F16, I64, U16, U32)
        "layers.0.norm.bf16": export.tensor_entry(np.full((128,), 0x3F80, dtype=np.uint16), "BF16"),
        "layers.0.norm.f16": export.tensor_entry(np.ones((128,), dtype=np.float16), "F16"),
        "layers.0.ple.multipliers": export.tensor_entry(np.array([1, 2, 3], dtype=np.int64), "I64"),
        "layers.0.aux.u16": export.tensor_entry(np.arange(16, dtype=np.uint16), "U16"),
        "layers.0.aux.u32": export.tensor_entry(np.arange(8, dtype=np.uint32), "U32"),
    }
    add_affine_entries(shard1, "language_model.model.embed_tokens", 64, 128, bits=4, group_size=64)
    add_affine_entries(shard1, "layers.0.linear_attn.in_proj_a", 16, 128, bits=8, group_size=128)

    shard2: dict[str, tuple[str, list[int], bytes]] = {
        # Ragged MoE group 1 in second shard
        "layers.0.mlp.switch_mlp.gate_proj.g1.trellis": export.tensor_entry(
            np.zeros((2, 8, 8, 64), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.switch_mlp.gate_proj.g1.suh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.gate_proj.g1.svh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.up_proj.g1.trellis": export.tensor_entry(
            np.zeros((2, 8, 8, 64), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.switch_mlp.up_proj.g1.suh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.up_proj.g1.svh": export.tensor_entry(
            np.ones((2, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.down_proj.g1.trellis": export.tensor_entry(
            np.zeros((3, 8, 8, 64), dtype=np.uint16), "U16"
        ),
        "layers.0.mlp.switch_mlp.down_proj.g1.suh": export.tensor_entry(
            np.ones((3, 128), dtype=np.float16), "F16"
        ),
        "layers.0.mlp.switch_mlp.down_proj.g1.svh": export.tensor_entry(
            np.ones((3, 128), dtype=np.float16), "F16"
        ),
    }

    meta = {"format": "pt", "codec": erallm_format.CODEC_ID}
    export.write_safetensors_atomic(
        ckpt_dir / "model-00001-of-00002.safetensors",
        shard1,
        metadata=meta,
        allowed_write_roots=(ckpt_dir.parent,),
    )
    export.write_safetensors_atomic(
        ckpt_dir / "model-00002-of-00002.safetensors",
        shard2,
        metadata=meta,
        allowed_write_roots=(ckpt_dir.parent,),
    )
    _write_valid_ple_table(ckpt_dir / "ple_table.bin", code_bits=512, total_rows=32)

    return write_and_validate_checkpoint_manifest(
        ckpt_dir,
        architecture_id="synthetic_moe_v1",
        num_layers=1,
        hidden_size=128,
        eos_token_ids=(248046, 248044),
        topology={
            "num_experts": 4,
            "vocab_size": 64,
            "layer_types": ["full_attention"],
            "rms_norm_eps": 1e-6,
        },
        affine_specs={
            "language_model.model.embed_tokens": (4, 64),
            "layers.0.linear_attn.in_proj_a": (8, 128),
        },
        allowed_raw_tensors=(
            "layers.0.norm.bf16",
            "layers.0.norm.f16",
            "layers.0.ple.multipliers",
            "layers.0.aux.u16",
            "layers.0.aux.u32",
        ),
        ple_file="ple_table.bin",
        require_ple=True,
        allowed_read_roots=(ckpt_dir,),
        allowed_write_roots=(ckpt_dir.parent,),
    )


def test_full_synthetic_v1_checkpoint_passes_open_checkpoint_and_verify(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_full_v1"
    manifest_path, manifest = _write_synthetic_full_checkpoint(ckpt_dir)

    assert manifest_path == ckpt_dir / "manifest.json"
    assert manifest_path.is_file()
    assert (ckpt_dir / "ple_table.bin").is_file()
    assert not (ckpt_dir / "config.json").exists()
    assert not (ckpt_dir / "model.safetensors.index.json").exists()

    reopened = erallm_format.open_checkpoint(ckpt_dir)
    assert reopened == manifest
    assert reopened.format == erallm_format.CHECKPOINT_FORMAT_ID
    assert reopened.format_version == erallm_format.CHECKPOINT_FORMAT_VERSION
    assert reopened.architecture.id == "synthetic_moe_v1"
    assert reopened.architecture.topology["num_experts"] == 4
    assert set(reopened.codecs.keys()) == {
        erallm_format.CODEC_TRELLIS_W15,
        erallm_format.CODEC_AFFINE,
        erallm_format.CODEC_RAW,
    }
    assert (
        reopened.codecs[erallm_format.CODEC_TRELLIS_W15].codebook_digest
        == erallm_format.CODEBOOK_DIGEST_SHA256
    )
    assert (
        reopened.codecs[erallm_format.CODEC_TRELLIS_W15].digest_prefix
        == erallm_format.CODEBOOK_DIGEST_PREFIX
    )
    assert len(reopened.tensors) == 12
    assert reopened.tensors["layers.0.self_attn.o_proj"].rate_n == 64
    assert reopened.tensors["layers.0.mlp.shared_expert.gate_proj"].rate_n == 96
    assert reopened.tensors["layers.0.mlp.switch_mlp.gate_proj"].groups is not None
    assert len(reopened.tensors["layers.0.mlp.switch_mlp.gate_proj"].groups) == 2
    assert reopened.tensors["language_model.model.embed_tokens"].bits == 4
    assert reopened.tensors["language_model.model.embed_tokens"].group_size == 64
    assert reopened.tensors["layers.0.linear_attn.in_proj_a"].bits == 8
    assert reopened.tensors["layers.0.linear_attn.in_proj_a"].group_size == 128
    assert reopened.tensors["layers.0.norm.bf16"].dtype == "BF16"
    assert reopened.tensors["layers.0.norm.f16"].dtype == "F16"
    assert reopened.tensors["layers.0.ple.multipliers"].dtype == "I64"
    assert reopened.tensors["layers.0.aux.u16"].dtype == "U16"
    assert reopened.tensors["layers.0.aux.u32"].dtype == "U32"
    assert "ple" in reopened.aux_containers
    assert reopened.aux_containers["ple"].file == "ple_table.bin"
    assert reopened.aux_containers["ple"].code_bits == 512
    assert reopened.aux_containers["ple"].total_rows == 32
    assert reopened.eos_token_ids == (248046, 248044)

    ver = export.verify_exported_checkpoint(
        ckpt_dir,
        require_ple=True,
        require_tokenizer=False,
        write_summary=False,
        allowed_read_roots=(ckpt_dir,),
    )
    assert ver["verdict"] == "PASS"
    assert ver["n_shards"] == 2
    assert ver["n_manifest_tensors"] == 12
    assert ver["n_affine_tensors"] == 2


@pytest.mark.rust_cli
def test_full_synthetic_v1_python_rust_consistency_and_negatives(tmp_path: Path) -> None:
    """Full synthetic v1 checkpoint passes Python and Rust with identical contract; mutations fail both."""
    ckpt_dir = tmp_path / "ckpt_rust_full"
    _write_synthetic_full_checkpoint(ckpt_dir)

    py_man = erallm_format.open_checkpoint(ckpt_dir)
    raw_man: dict[str, Any] = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    proc = _run_rust_check(ckpt_dir)
    assert proc.returncode == 0, f"erallm check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    rust_out = json.loads(proc.stdout)

    # Python / Rust consistency assertions.
    assert rust_out["status"] == "ok"
    assert (
        rust_out["format"]
        == py_man.format
        == raw_man["format"]
        == erallm_format.CHECKPOINT_FORMAT_ID
    )
    assert (
        rust_out["format_version"]
        == py_man.format_version
        == raw_man["format_version"]
        == erallm_format.CHECKPOINT_FORMAT_VERSION
    )
    assert rust_out["architecture"] == py_man.architecture.id == raw_man["architecture"]["id"]
    assert rust_out["tensor_count"] == len(py_man.tensors) == len(raw_man["tensors"]) == 12
    assert rust_out["trellis_w15_digest"] == erallm_format.CODEBOOK_DIGEST_SHA256
    assert sorted(py_man.tensors.keys()) == sorted(raw_man["tensors"].keys())
    assert (
        sorted(py_man.aux_containers.keys()) == sorted(raw_man["aux_containers"].keys()) == ["ple"]
    )
    assert (
        py_man.aux_containers["ple"].file
        == raw_man["aux_containers"]["ple"]["file"]
        == "ple_table.bin"
    )
    assert list(py_man.eos_token_ids) == raw_man["eos_token_ids"] == [248046, 248044]
    assert erallm_format.manifest_to_dict(py_man) == raw_man

    def _clone(tag: str) -> Path:
        dst = tmp_path / f"neg_{tag}"
        shutil.copytree(ckpt_dir, dst)
        return dst

    def _assert_both_reject(bad_dir: Path) -> None:
        with pytest.raises((ValueError, FileNotFoundError)):
            erallm_format.open_checkpoint(bad_dir)
        r_bad = _run_rust_check(bad_dir)
        assert r_bad.returncode != 0, (
            f"Rust erallm check unexpectedly accepted {bad_dir.name}: {r_bad.stdout}"
        )

    # Negative 1: Corrupted ple_table.bin (CRC/sha256 violation)
    d_ple = _clone("corrupt_ple")
    ple_bytes = bytearray((d_ple / "ple_table.bin").read_bytes())
    ple_bytes[-1] ^= 0xFF
    (d_ple / "ple_table.bin").write_bytes(bytes(ple_bytes))
    _assert_both_reject(d_ple)

    # Negative 2: Missing shard referenced by manifest
    d_shard = _clone("missing_shard")
    (d_shard / "model-00002-of-00002.safetensors").unlink()
    _assert_both_reject(d_shard)

    # Negative 3: Undeclared codec referenced by tensor
    d_codec = _clone("undeclared_codec")
    man_bad_codec = json.loads((d_codec / "manifest.json").read_text(encoding="utf-8"))
    del man_bad_codec["codecs"][erallm_format.CODEC_AFFINE]
    (d_codec / "manifest.json").write_text(json.dumps(man_bad_codec, indent=2), encoding="utf-8")
    _assert_both_reject(d_codec)

    # Negative 4: Empty eos_token_ids (confirms Rust enforces eos_token_ids identically)
    d_eos = _clone("empty_eos")
    man_bad_eos = json.loads((d_eos / "manifest.json").read_text(encoding="utf-8"))
    man_bad_eos["eos_token_ids"] = []
    (d_eos / "manifest.json").write_text(json.dumps(man_bad_eos, indent=2), encoding="utf-8")
    _assert_both_reject(d_eos)

    # Negative 5: Broken paired ragged tensor name (confirms Rust validates tensor names identically)
    d_pair = _clone("bad_tensor_name")
    man_bad_pair = json.loads((d_pair / "manifest.json").read_text(encoding="utf-8"))
    man_bad_pair["tensors"]["layers.0.mlp.switch_mlp.up_proj_renamed"] = man_bad_pair[
        "tensors"
    ].pop("layers.0.mlp.switch_mlp.up_proj")
    (d_pair / "manifest.json").write_text(json.dumps(man_bad_pair, indent=2), encoding="utf-8")
    _assert_both_reject(d_pair)


def test_manifest_adapter_rejects_invalid_shapes_rates_eos_and_missing_shards(
    tmp_path: Path,
) -> None:
    bad_dir = tmp_path / "ckpt_bad_shape"
    bad_dir.mkdir()
    export.write_safetensors_atomic(
        bad_dir / "model-00001-of-00001.safetensors",
        {"layers.0.bad.trellis": export.tensor_entry(np.zeros((4, 8, 64), dtype=np.uint16), "U16")},
        allowed_write_roots=(bad_dir,),
    )
    with pytest.raises(ValueError, match="multiples of 128"):
        collect_checkpoint_tensors(bad_dir, allowed_read_roots=(bad_dir,))

    bad_rate_dir = tmp_path / "ckpt_bad_rate"
    bad_rate_dir.mkdir()
    export.write_safetensors_atomic(
        bad_rate_dir / "model-00001-of-00001.safetensors",
        {"layers.0.bad.trellis": export.tensor_entry(np.zeros((8, 8, 63), dtype=np.uint16), "U16")},
        allowed_write_roots=(bad_rate_dir,),
    )
    with pytest.raises(ValueError, match="invalid trellis-w15 rate_n"):
        collect_checkpoint_tensors(bad_rate_dir, allowed_read_roots=(bad_rate_dir,))

    empty_dir = tmp_path / "ckpt_empty_eos"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="eos_token_ids"):
        build_checkpoint_manifest(
            empty_dir,
            architecture_id="synthetic_moe_v1",
            num_layers=1,
            hidden_size=128,
            eos_token_ids=(),
            tensors={},
        )

    assert resolve_eos_token_ids({"eos_token_id": 248046}) == (248046,)
    assert resolve_eos_token_ids({"text_config": {"eos_token_id": [1, 2]}}) == (1, 2)
    gen_dir = tmp_path / "gen_cfg"
    gen_dir.mkdir()
    (gen_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [248046, 248044]}), encoding="utf-8"
    )
    assert resolve_eos_token_ids({}, model_dir=gen_dir, allowed_read_roots=(gen_dir,)) == (
        248046,
        248044,
    )
    with pytest.raises(ValueError, match="eos_token_ids"):
        resolve_eos_token_ids({})


def test_manifest_write_rejects_symlinked_checkpoint_dir_and_ancestors(tmp_path: Path) -> None:
    """write_and_validate_checkpoint_manifest rejects symlinks on checkpoint_dir and ancestors."""
    cand = tmp_path / "cand_root"
    real_ckpt = cand / "real_ckpt"
    real_ckpt.mkdir(parents=True)
    export.write_safetensors_atomic(
        real_ckpt / "model-00001-of-00001.safetensors",
        {
            "layers.0.self_attn.o_proj.trellis": export.tensor_entry(
                np.zeros((8, 8, 64), dtype=np.uint16), "U16"
            ),
            "layers.0.self_attn.o_proj.suh": export.tensor_entry(
                np.ones((128,), dtype=np.float16), "F16"
            ),
            "layers.0.self_attn.o_proj.svh": export.tensor_entry(
                np.ones((128,), dtype=np.float16), "F16"
            ),
        },
        allowed_write_roots=(cand,),
    )

    sym_to_cand = tmp_path / "sym_to_cand"
    sym_to_cand.symlink_to(cand)
    sym_ckpt = cand / "sym_ckpt"
    sym_ckpt.symlink_to(real_ckpt)

    for bad_dir in (sym_to_cand / "real_ckpt", sym_ckpt):
        with pytest.raises(ValueError, match="symlink"):
            write_and_validate_checkpoint_manifest(
                bad_dir,
                architecture_id="synthetic_moe_v1",
                num_layers=1,
                hidden_size=128,
                eos_token_ids=(1,),
                allowed_read_roots=(cand,),
                allowed_write_roots=(cand,),
            )

    sys_tmp_ckpt = Path(tempfile.gettempdir()) / "erallm_b4_manifest_tmp_reject"
    with pytest.raises(ValueError, match="forbidden tmp root"):
        write_and_validate_checkpoint_manifest(
            sys_tmp_ckpt,
            architecture_id="synthetic_moe_v1",
            num_layers=1,
            hidden_size=128,
            eos_token_ids=(1,),
        )

    mp, validated = write_and_validate_checkpoint_manifest(
        real_ckpt,
        architecture_id="synthetic_moe_v1",
        num_layers=1,
        hidden_size=128,
        eos_token_ids=(1,),
        allowed_read_roots=(cand,),
        allowed_write_roots=(cand,),
    )
    assert mp == real_ckpt / "manifest.json"
    assert len(validated.tensors) == 1


def test_manifest_adapter_rejects_malformed_trellis_affine_and_zero_tensors(tmp_path: Path) -> None:
    """Malformed dense/ragged trellis, orphan scales, incomplete affine, and 0-tensor dirs fail closed."""
    # 1. Wrong dtype (F16 instead of U16)
    bad_dtype_dir = tmp_path / "ckpt_bad_dtype"
    bad_dtype_dir.mkdir()
    export.write_safetensors_atomic(
        bad_dtype_dir / "model-00001-of-00001.safetensors",
        {
            "layers.0.self_attn.o_proj.trellis": export.tensor_entry(
                np.zeros((8, 8, 64), dtype=np.float16), "F16"
            )
        },
        allowed_write_roots=(bad_dtype_dir,),
    )
    with pytest.raises(ValueError, match=r"layers\.0\.self_attn\.o_proj\.trellis.*U16"):
        collect_checkpoint_tensors(bad_dtype_dir, allowed_read_roots=(bad_dtype_dir,))

    # 2. Wrong rank (rank-2 and rank-4 non-switch_mlp dense trellis)
    for bad_name, bad_arr in (
        ("rank2", np.zeros((8, 64), dtype=np.uint16)),
        ("rank4", np.zeros((1, 8, 8, 64), dtype=np.uint16)),
    ):
        bad_rank_dir = tmp_path / f"ckpt_bad_{bad_name}"
        bad_rank_dir.mkdir()
        export.write_safetensors_atomic(
            bad_rank_dir / "model-00001-of-00001.safetensors",
            {"layers.0.self_attn.q_proj.trellis": export.tensor_entry(bad_arr, "U16")},
            allowed_write_roots=(bad_rank_dir,),
        )
        with pytest.raises(ValueError, match=r"layers\.0\.self_attn\.q_proj\.trellis.*rank-3"):
            collect_checkpoint_tensors(bad_rank_dir, allowed_read_roots=(bad_rank_dir,))

    # 3. Missing companion .suh/.svh on trellis tensor
    no_scales_dir = tmp_path / "ckpt_no_suh"
    no_scales_dir.mkdir()
    export.write_safetensors_atomic(
        no_scales_dir / "model-00001-of-00001.safetensors",
        {
            "layers.0.self_attn.k_proj.trellis": export.tensor_entry(
                np.zeros((8, 8, 64), dtype=np.uint16), "U16"
            )
        },
        allowed_write_roots=(no_scales_dir,),
    )
    with pytest.raises(ValueError, match="missing companion"):
        collect_checkpoint_tensors(no_scales_dir, allowed_read_roots=(no_scales_dir,))

    # 4. Incomplete affine triplet (scales without biases/weight)
    bad_aff_dir = tmp_path / "ckpt_bad_aff"
    bad_aff_dir.mkdir()
    export.write_safetensors_atomic(
        bad_aff_dir / "model-00001-of-00001.safetensors",
        {"layers.0.fc.scales": export.tensor_entry(np.ones((8, 2), dtype=np.uint16), "BF16")},
        allowed_write_roots=(bad_aff_dir,),
    )
    with pytest.raises(ValueError, match="incomplete affine triplet"):
        collect_checkpoint_tensors(bad_aff_dir, allowed_read_roots=(bad_aff_dir,))

    # 5. Zero encoded tensors rejected by both collect and build_checkpoint_manifest
    zero_dir = tmp_path / "ckpt_zero"
    zero_dir.mkdir()
    with pytest.raises(ValueError, match="no safetensors tensors"):
        collect_checkpoint_tensors(zero_dir, allowed_read_roots=(zero_dir,))
    with pytest.raises(ValueError, match=r"at least 1|0|empty"):
        build_checkpoint_manifest(
            zero_dir,
            architecture_id="synthetic_moe_v1",
            num_layers=1,
            hidden_size=128,
            eos_token_ids=(1,),
            tensors={},
        )

    # 6. Single-group ungrouped switch_mlp (MTP layout) is collected as 1 ragged group
    mtp_dir = tmp_path / "ckpt_mtp_moe"
    mtp_dir.mkdir()
    export.write_safetensors_atomic(
        mtp_dir / "model-00001-of-00001.safetensors",
        {
            "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.trellis": export.tensor_entry(
                np.zeros((4, 8, 8, 64), dtype=np.uint16), "U16"
            ),
            "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.suh": export.tensor_entry(
                np.ones((4, 128), dtype=np.float16), "F16"
            ),
            "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.svh": export.tensor_entry(
                np.ones((4, 128), dtype=np.float16), "F16"
            ),
        },
        allowed_write_roots=(mtp_dir,),
    )
    got = collect_checkpoint_tensors(mtp_dir, allowed_read_roots=(mtp_dir,))
    sp = got["language_model.mtp.layers.0.mlp.switch_mlp.down_proj"]
    assert sp.shape == (4, 128, 128)
    assert sp.groups is not None and len(sp.groups) == 1
    assert sp.groups[0].group_id == 0 and sp.groups[0].count == 4 and sp.groups[0].rate_n == 64


def test_manifest_adapter_validates_eos_token_ids_as_strict_u32(tmp_path: Path) -> None:
    """EOS token IDs enforce strict int u32 range [0, 0xFFFFFFFF] for scalar and list forms."""
    u32_max = 0xFFFFFFFF
    assert resolve_eos_token_ids({"eos_token_id": 0}) == (0,)
    assert resolve_eos_token_ids({"eos_token_id": u32_max}) == (u32_max,)
    assert resolve_eos_token_ids({"eos_token_id": [0, u32_max]}) == (0, u32_max)

    bad_scalars: tuple[object, ...] = (True, False, 1.0, 1.5, "1", -1, 2**32, u32_max + 1, -100)
    for bad in bad_scalars:
        with pytest.raises(ValueError):
            resolve_eos_token_ids({"eos_token_id": bad})
        with pytest.raises(ValueError):
            resolve_eos_token_ids({"eos_token_id": [bad]})

    ckpt_dir = tmp_path / "ckpt_eos_bounds"
    ckpt_dir.mkdir()
    export.write_safetensors_atomic(
        ckpt_dir / "model-00001-of-00001.safetensors",
        {
            "layers.0.self_attn.o_proj.trellis": export.tensor_entry(
                np.zeros((8, 8, 64), dtype=np.uint16), "U16"
            ),
            "layers.0.self_attn.o_proj.suh": export.tensor_entry(
                np.ones((128,), dtype=np.float16), "F16"
            ),
            "layers.0.self_attn.o_proj.svh": export.tensor_entry(
                np.ones((128,), dtype=np.float16), "F16"
            ),
        },
        allowed_write_roots=(ckpt_dir,),
    )
    for bad in bad_scalars:
        with pytest.raises(ValueError):
            build_checkpoint_manifest(
                ckpt_dir,
                architecture_id="synthetic_moe_v1",
                num_layers=1,
                hidden_size=128,
                eos_token_ids=[bad],  # type: ignore[list-item]
                allowed_read_roots=(ckpt_dir,),
            )

    _mp, validated = write_and_validate_checkpoint_manifest(
        ckpt_dir,
        architecture_id="synthetic_moe_v1",
        num_layers=1,
        hidden_size=128,
        eos_token_ids=(0, u32_max),
        allowed_read_roots=(ckpt_dir,),
        allowed_write_roots=(tmp_path,),
    )
    assert validated.eos_token_ids == (0, u32_max)


def test_verify_exported_checkpoint_rejects_legacy_shard_metadata(tmp_path: Path) -> None:
    """F03: legacy codec identifier in Safetensors __metadata__ must fail Stage D & erallm-format."""
    import struct

    ckpt_dir = tmp_path / "ckpt_legacy_meta"
    _write_synthetic_full_checkpoint(ckpt_dir)
    shard = ckpt_dir / "model-00001-of-00002.safetensors"
    raw = shard.read_bytes()
    n = struct.unpack_from("<Q", raw)[0]
    hdr = json.loads(raw[8 : 8 + n].decode("utf-8"))
    hdr["__metadata__"]["codec"] = "spec" + "1"
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    shard.write_bytes(struct.pack("<Q", len(hb)) + hb + raw[8 + n :])

    with pytest.raises(ValueError, match="legacy"):
        erallm_format.open_checkpoint(ckpt_dir)
    with pytest.raises(ValueError, match="legacy"):
        export.verify._scan_and_verify_shards(
            ckpt_dir, ["model-00001-of-00002.safetensors"], (ckpt_dir,)
        )
    with pytest.raises(ValueError, match="legacy"):
        export.verify_exported_checkpoint(
            ckpt_dir,
            require_ple=True,
            require_tokenizer=False,
            write_summary=False,
            allowed_read_roots=(ckpt_dir,),
        )
