"""CPU torch regression tests for export staging order, atomic rollback, Stage D integrity, symlinks, and first export."""

from __future__ import annotations

import copy
import io
import json
import shutil
import struct
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from _synth_export_world import (
    FastViterbi128Stub,
    build_export_2layer_world,
    build_fast_stq_qz,
    make_export_recipe,
)

from erallm_quant import calib, capture, cli, dense, driver, export
from erallm_quant._deps import require_torch
from erallm_quant.config import DenseConfig
from erallm_quant.dense import export_runner as dense_export_runner
from erallm_quant.dense import stage_b as dense_stage_b
from erallm_quant.export import ple_export

pytestmark = pytest.mark.torch


def test_stage_c_before_stage_b_order_and_reuse_ple_parity(tmp_path: Path) -> None:
    """Default export order runs B then C; stage_c_before_stage_b=True runs C first and matches reuse-PLE."""
    fx = build_export_2layer_world(tmp_path, seed=20261310)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    cal_ret = (fx["cal_ids"], fx["cal_audit"])

    d_default = DenseConfig(
        stage_a_dir="/a",
        expert_arm="exp_3p10_loost",
        ple_arm="u_3p10_f3",
        embed_bits=8,
        mtp_expert_bpw=3.0,
        expert_max_k=5,
    )
    assert d_default.stage_c_before_stage_b is False
    assert "stage_c_before_stage_b" not in d_default.to_dict()
    d_cfirst = DenseConfig(
        stage_a_dir="/a",
        expert_arm="exp_3p10_loost",
        ple_arm="u_3p10_f3",
        embed_bits=8,
        mtp_expert_bpw=3.0,
        expert_max_k=5,
        stage_c_before_stage_b=True,
    )
    assert d_cfirst.to_dict()["stage_c_before_stage_b"] is True

    order_default: list[str] = []
    order_cfirst: list[str] = []
    orig_sb = dense_export_runner.run_stage_b_trunk_and_assembly
    orig_sc = dense_export_runner.run_stage_c_ple

    def _make_spies(log: list[str], seen_ple: list[Path | None]) -> tuple[Any, Any]:
        def _spy_sb(*args: Any, **kwargs: Any) -> dict[str, Any]:
            log.append("B")
            seen_ple.append(kwargs.get("ple_bin_path"))
            return orig_sb(*args, **kwargs)

        def _spy_sc(*args: Any, **kwargs: Any) -> dict[str, Any]:
            log.append("C")
            kwargs["fit_rows_per_head"] = 8
            kwargs["chunk_rows"] = 64
            return orig_sc(*args, **kwargs)

        return _spy_sb, _spy_sc

    ple_seen_def: list[Path | None] = []
    spy_sb_d, spy_sc_d = _make_spies(order_default, ple_seen_def)
    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        mock.patch.object(
            ple_export, "Viterbi128Engine", side_effect=lambda **_kw: FastViterbi128Stub()
        ),
        mock.patch.object(
            dense_export_runner, "run_stage_b_trunk_and_assembly", side_effect=spy_sb_d
        ),
        mock.patch.object(dense_export_runner, "run_stage_c_ple", side_effect=spy_sc_d),
    ):
        res_def = dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job10_def",
            out_dir=cand / "out10_def",
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=None,
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    assert order_default == ["B", "C"]
    assert ple_seen_def == [None]
    assert "stage_c_before_stage_b" not in res_def

    ple_seen_cf: list[Path | None] = []
    spy_sb_c, spy_sc_c = _make_spies(order_cfirst, ple_seen_cf)
    out_cf = cand / "out10_cfirst"
    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        mock.patch.object(
            ple_export, "Viterbi128Engine", side_effect=lambda **_kw: FastViterbi128Stub()
        ),
        mock.patch.object(
            dense_export_runner, "run_stage_b_trunk_and_assembly", side_effect=spy_sb_c
        ),
        mock.patch.object(dense_export_runner, "run_stage_c_ple", side_effect=spy_sc_c),
    ):
        res_cf = dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job10_cf",
            out_dir=out_cf,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=None,
            device="cpu",
            stage_c_before_stage_b=True,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    assert order_cfirst == ["C", "B"]
    assert ple_seen_cf[0] is not None
    assert Path(ple_seen_cf[0]).name == "ple_table.bin"
    assert res_cf["stage_c_before_stage_b"] is True

    out_reuse = cand / "out10_reuse"
    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
    ):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job10_reuse",
            out_dir=out_reuse,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=out_cf / "ple_table.bin",
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    for st_name in ("dense_L00.safetensors", "dense_L01.safetensors", "root.safetensors"):
        assert (cand / "job10_cf" / "stage_b" / st_name).read_bytes() == (
            cand / "job10_reuse" / "stage_b" / st_name
        ).read_bytes()


def test_export_atomic_staging_preserves_existing_checkpoint_on_failure(tmp_path: Path) -> None:
    """run_export_inprocess stages and verifies before switching out_dir, preserving v1 on Stage D failure."""
    fx = build_export_2layer_world(tmp_path, seed=20261311)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    cal_ret = (fx["cal_ids"], fx["cal_audit"])
    out_p = cand / "ckpt_live"

    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
    ):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job11_v1",
            out_dir=out_p,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    v1_snapshot = {p.name: p.read_bytes() for p in sorted(out_p.iterdir()) if p.is_file()}
    assert len(v1_snapshot) >= 5
    assert {"manifest.json", "ple_table.bin", "tokenizer.json", "generation_config.json"} <= set(
        v1_snapshot
    )

    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        mock.patch.object(
            dense_export_runner,
            "verify_exported_checkpoint",
            side_effect=AssertionError("simulated Stage D fail"),
        ),
        pytest.raises(AssertionError, match="simulated Stage D fail"),
    ):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job11_v2",
            out_dir=out_p,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=False,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            force=True,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    v1_after = {p.name: p.read_bytes() for p in sorted(out_p.iterdir()) if p.is_file()}
    assert v1_after == v1_snapshot
    assert [p.name for p in cand.glob(".ckpt_live.staging.*")] == []
    sd = export.verify_exported_checkpoint(
        out_p, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
    )
    assert sd["verdict"] == "PASS"


def test_stage_d_verifies_per_key_weight_map_offsets_dtype_len_and_layout(tmp_path: Path) -> None:
    """Stage D catches swapped weight_map shards, negative o0, dtype/shape len mismatch, overlap, trailing bytes, orphan shards."""
    fx = build_export_2layer_world(tmp_path, seed=20261312)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    cal_ret = (fx["cal_ids"], fx["cal_audit"])
    base_out = cand / "ckpt12_base"

    orig_writer = dense_stage_b.ShardedSafetensorsWriter

    def _small_shard_writer(out_dir: Any, max_shard_gb: float = 4.0, *a: Any, **kw: Any) -> Any:
        _ = max_shard_gb
        return orig_writer(out_dir, 0.001, *a, **kw)

    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        mock.patch.object(
            dense_stage_b, "ShardedSafetensorsWriter", side_effect=_small_shard_writer
        ),
    ):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job12",
            out_dir=base_out,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )

    man0 = json.loads((base_out / "manifest.json").read_text(encoding="utf-8"))
    tmap0: dict[str, dict[str, Any]] = man0["tensors"]
    shards = sorted(
        {
            s
            for spec in tmap0.values()
            for s in (
                ([spec["shard"]] if "shard" in spec else [])
                + [g["shard"] for g in spec.get("groups", [])]
            )
        }
    )
    assert len(shards) >= 2

    def _clone(tag: str) -> Path:
        dst = cand / f"ckpt12_{tag}"
        shutil.copytree(base_out, dst)
        return dst

    def _rewrite_shard_header(sp: Path, mutate_fn: Any, *, append_bytes: bytes = b"") -> None:
        raw = sp.read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
        payload = raw[8 + hlen :] + append_bytes
        mutate_fn(hdr)
        nh = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        pad = (-len(nh)) % 8
        if pad:
            nh += b" " * pad
        sp.write_bytes(struct.pack("<Q", len(nh)) + nh + payload)

    # 1. Swapped manifest tensor shard assignment (supports both top-level shard and ragged group shard)
    d_swap = _clone("swap")
    man_swap = copy.deepcopy(man0)

    def _find_shard_ref(target_shard: str) -> tuple[str, int | None]:
        for k, spec in man_swap["tensors"].items():
            if spec.get("shard") == target_shard:
                return k, None
            for gi, grp in enumerate(spec.get("groups", [])):
                if grp.get("shard") == target_shard:
                    return k, gi
        raise AssertionError(f"no manifest tensor references {target_shard!r}")

    def _set_shard_ref(ref: tuple[str, int | None], new_shard: str) -> None:
        k, gi = ref
        if gi is None:
            man_swap["tensors"][k]["shard"] = new_shard
        else:
            man_swap["tensors"][k]["groups"][gi]["shard"] = new_shard

    ref0 = _find_shard_ref(shards[0])
    ref1 = _find_shard_ref(shards[1])
    _set_shard_ref(ref0, shards[1])
    _set_shard_ref(ref1, shards[0])
    (d_swap / "manifest.json").write_text(json.dumps(man_swap, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            d_swap, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
        )

    # 2. Negative o0 offset
    d_neg = _clone("neg")

    def _mut_neg(hdr: dict[str, Any]) -> None:
        tk = next(k for k in hdr if k != "__metadata__")
        hdr[tk]["data_offsets"][0] = -2

    _rewrite_shard_header(d_neg / shards[0], _mut_neg)
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            d_neg, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
        )

    # 3. dtype/shape byte length mismatch
    d_len = _clone("len")

    def _mut_len(hdr: dict[str, Any]) -> None:
        tks = sorted(
            [k for k in hdr if k != "__metadata__"], key=lambda k: hdr[k]["data_offsets"][0]
        )
        hdr[tks[0]]["data_offsets"][1] -= 2
        hdr[tks[1]]["data_offsets"][0] -= 2

    _rewrite_shard_header(d_len / shards[0], _mut_len)
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            d_len, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
        )

    # 4. Overlapping spans
    d_ov = _clone("ov")

    def _mut_ov(hdr: dict[str, Any]) -> None:
        tks = sorted(
            [k for k in hdr if k != "__metadata__"], key=lambda k: hdr[k]["data_offsets"][0]
        )
        o0, o1 = hdr[tks[1]]["data_offsets"]
        hdr[tks[1]]["data_offsets"] = [o0 - 2, o1 - 2]

    _rewrite_shard_header(d_ov / shards[0], _mut_ov)
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            d_ov, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
        )

    # 5. Trailing unindexed bytes
    d_trail = _clone("trail")
    _rewrite_shard_header(d_trail / shards[0], lambda _h: None, append_bytes=b"\x00" * 16)
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            d_trail, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
        )

    # 6. Orphan .safetensors file
    d_orph = _clone("orphan")
    shutil.copyfile(d_orph / shards[0], d_orph / "model-99999-of-99999.safetensors")
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            d_orph, require_ple=True, write_summary=False, allowed_read_roots=(tmp_path,)
        )


def test_dense_stage_b_and_export_reject_symlink_before_resolve(tmp_path: Path) -> None:
    """Stage B and run_export_inprocess check symlinks on path and parents before resolve()."""
    torch = require_torch()
    fx = build_export_2layer_world(tmp_path, seed=20261402)
    cand = tmp_path / "cand_root"
    real_inner = cand / "real_inner"
    real_inner.mkdir(parents=True, exist_ok=True)

    sym_job = cand / "sym_job_inner"
    sym_job.symlink_to(real_inner)
    with pytest.raises(ValueError, match="symlink"):
        dense.run_stage_b_trunk_and_assembly(
            model_dir=fx["bf16_dir"],
            out_dir=cand / "sb_out_ok",
            job_dir=sym_job,
            stage_a_dir=cand / "sa_dummy",
            cfg=fx["tc"],
            src_cfg=fx["src_cfg"],
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=torch,
            device="cpu",
            infra_dir=fx["infra_dir"],
            calib_seqs=0,
            assemble_shards=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )

    real_job2 = cand / "real_job2"
    real_job2.mkdir(parents=True, exist_ok=True)
    (real_job2 / "stage_b").symlink_to(real_inner)
    with pytest.raises(ValueError, match="symlink"):
        dense.run_stage_b_trunk_and_assembly(
            model_dir=fx["bf16_dir"],
            out_dir=cand / "sb_out_ok2",
            job_dir=real_job2,
            stage_a_dir=cand / "sa_dummy",
            cfg=fx["tc"],
            src_cfg=fx["src_cfg"],
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=torch,
            device="cpu",
            infra_dir=fx["infra_dir"],
            calib_seqs=0,
            assemble_shards=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )

    sym_out = cand / "sym_export_out"
    sym_out.symlink_to(real_inner)
    with pytest.raises(ValueError, match="symlink"):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "exp_job_ok",
            out_dir=sym_out,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=False,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )


def test_export_refuses_nonempty_dir_unless_force_true(tmp_path: Path) -> None:
    """run_export_inprocess refuses non-empty out_dir without force=True and atomically swaps with force=True."""
    fx = build_export_2layer_world(tmp_path, seed=20261405)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    cal_ret = (fx["cal_ids"], fx["cal_audit"])
    out_p = cand / "ckpt_r2_swap"

    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
    ):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job5_v1",
            out_dir=out_p,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    v1_snapshot = {p.name: p.read_bytes() for p in sorted(out_p.iterdir()) if p.is_file()}

    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        pytest.raises(FileExistsError),
    ):
        dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job5_refuse",
            out_dir=out_p,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=False,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    assert {p.name: p.read_bytes() for p in sorted(out_p.iterdir()) if p.is_file()} == v1_snapshot

    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
    ):
        res_v2 = dense.run_export_inprocess(
            bf16_dir=fx["bf16_dir"],
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job5_v2",
            out_dir=out_p,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=False,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            force=True,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    assert res_v2["stage_d"]["verdict"] == "PASS"
    assert [p.name for p in cand.glob(".ckpt_r2_swap.*")] == []


def test_first_export_default_job_dir_without_force_succeeds_e2e(tmp_path: Path) -> None:
    """First export with default sibling job_dir and force=False succeeds via driver.run_export and cli.main."""
    root = tmp_path / "exp_first"
    world = build_export_2layer_world(root, seed=20261502)
    cal_ret = (world["cal_ids"], world["cal_audit"])
    cfg = make_export_recipe(
        world,
        root,
        stage_a_dir=root / "stage_a_placeholder",
        sequential_quant_path=True,
        affine_gptq=True,
        polish_scales=True,
        no_assemble=False,
        use_fisher=True,
        use_ple_bin=True,
        calib_seqs=168,
        device="cpu",
    )
    cand = Path(cfg.launch.candidate_root)
    out_drv = cand / "first_export_drv"
    expected_sib_drv = cand / ".first_export_drv._export_job"

    # 1. Direct driver.run_export with job_dir=None and force=False (native v1).
    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
    ):
        res1 = driver.run_export(
            cfg,
            wave3_experts_dir=world["wave3_dir"],
            out_dir=out_drv,
            job_dir=None,
            acquire_lock=True,
            force=False,
            validate_35b_geometry=False,
        )
    assert res1["stage_d"]["verdict"] == "PASS"
    assert (out_drv / "manifest.json").is_file()
    assert (out_drv / "ple_table.bin").is_file()
    assert not (out_drv / "config.json").exists()
    assert not (out_drv / "model.safetensors.index.json").exists()
    assert (expected_sib_drv / "export_report.json").is_file()
    assert not (out_drv / "_export_job").exists()
    assert expected_sib_drv.is_dir()
    assert (expected_sib_drv / "stage_a" / "stage_a_summary.json").is_file()
    sd_check = export.verify_exported_checkpoint(
        out_drv, require_ple=True, write_summary=False, allowed_read_roots=(root, cand)
    )
    assert sd_check["verdict"] == "PASS"

    # 2. Second export to same non-empty out_dir without force=True refuses with FileExistsError.
    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        pytest.raises(FileExistsError),
    ):
        driver.run_export(
            cfg,
            wave3_experts_dir=world["wave3_dir"],
            out_dir=out_drv,
            job_dir=None,
            acquire_lock=True,
            force=False,
            validate_35b_geometry=False,
        )

    # 3. CLI --stage export WITHOUT --job-dir and WITHOUT --force succeeds (native v1).
    cfg_p = root / "export_recipe.json"
    cfg_p.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    site_p = root / "export_site.json"
    site_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "r3-export-site",
                "vars": {},
                "allowed_read_roots": list(cfg.site_allowed_read_roots),
                "allowed_write_roots": list(cfg.site_allowed_write_roots),
                "allowed_cache_roots": list(cfg.site_allowed_cache_roots),
                "allowed_lock_paths": list(cfg.site_allowed_lock_paths),
                "forbidden_write_roots": list(cfg.site_forbidden_write_roots),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    out_cli = cand / "first_export_cli"
    expected_sib_cli = cand / ".first_export_cli._export_job"
    buf = io.StringIO()
    with (
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda d: dict(d["text_config"])
        ),
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
        redirect_stdout(buf),
    ):
        rc = cli.main(
            [
                "run",
                "--config",
                str(cfg_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(out_cli),
                "--stage",
                "export",
                "--experts-dir",
                str(world["wave3_dir"]),
            ]
        )
    assert rc == 0
    cli_res = json.loads(buf.getvalue())
    assert cli_res["verdict"] == "PASS"
    assert (out_cli / "manifest.json").is_file()
    assert (out_cli / "ple_table.bin").is_file()
    assert not (out_cli / "config.json").exists()
    assert not (out_cli / "model.safetensors.index.json").exists()
    assert not (out_cli / "_export_job").exists()
    assert expected_sib_cli.is_dir()

    # 4. Explicitly placing job_dir inside out_dir fails closed cleanly before writing.
    with pytest.raises(ValueError, match="job_dir"):
        dense.run_export_inprocess(
            bf16_dir=world["bf16_dir"],
            infra_dir=world["infra_dir"],
            wave3_experts_dir=world["wave3_dir"],
            job_dir=cand / "bad_nested_out" / "_export_job",
            out_dir=cand / "bad_nested_out",
            expert_arm=world["expert_arm"],
            ple_arm=world["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=world["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=True,
            public_kld_npz=world["pub_npz"],
            reuse_ple_bin=world["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(root,),
            allowed_write_roots=(cand,),
        )
