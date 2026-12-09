"""CPU torch regression tests for Stage A/B/C resume digests, EXDEV, calib_override removal, Fisher checks, and hardening."""

from __future__ import annotations

import errno
import hashlib
import inspect
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
from _synth_export_world import (
    FastViterbi128Stub,
    build_export_2layer_world,
    build_fast_stq_qz,
    make_export_recipe,
)

from erallm_quant import calib, capture, dense, driver, export
from erallm_quant._deps import require_torch
from erallm_quant.dense import stage_a as dense_stage_a
from erallm_quant.dense import stage_b as dense_stage_b
from erallm_quant.export import ple_export

pytestmark = pytest.mark.torch


def test_stage_c_cross_mount_exdev_fallback(tmp_path: Path) -> None:
    """run_stage_c_ple catches EXDEV on os.replace(raw_bin, final_bin) and falls back to atomic_copy_file."""
    fx = build_export_2layer_world(tmp_path, seed=20261315)
    job_dir = tmp_path / "cand_root" / "exdev_job"
    out_dir = tmp_path / "cand_root" / "exdev_out"
    job_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_replace = os.replace
    exdev_triggered = [False]

    def _fake_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "ple_table.bin" and Path(src).parent.name == "stage_c":
            exdev_triggered[0] = True
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        orig_replace(src, dst)

    with (
        mock.patch.object(os, "replace", side_effect=_fake_replace),
        mock.patch.object(
            ple_export, "Viterbi128Engine", side_effect=lambda **_kw: FastViterbi128Stub()
        ),
    ):
        rec = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=out_dir,
            job_dir=job_dir,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=None,
            fit_rows_per_head=8,
            chunk_rows=64,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(tmp_path / "cand_root",),
        )
    assert exdev_triggered[0] is True
    assert (out_dir / "ple_table.bin").is_file()
    assert (job_dir / "stage_c" / "ple_table.json").is_file()
    assert list((job_dir / "stage_c").glob("*.bin")) == []
    assert rec["verified"]["code_bits"] == int(export.PLE_ARM_META[fx["ple_arm"]]["code_bits"])


def test_stage_abc_resume_binds_bf16_codec_params_and_file_digests(tmp_path: Path) -> None:
    """Stage A/B/C resume verifies source BF16, effective codec params, and published file digests."""
    torch = require_torch()
    fx = build_export_2layer_world(tmp_path, seed=20261307)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    sa_dir = cand / "job_abc" / "stage_a"
    sb_job = cand / "job_abc"
    sb_out = cand / "out_abc"
    cal_ret = (fx["cal_ids"], fx["cal_audit"])
    dev = torch.device("cpu")

    # --- Stage A ---
    dense.pack_layer_experts_stage_a(
        0,
        fx["wave3_dir"],
        fx["expert_arm"],
        sa_dir,
        fx["tc"],
        torch,
        dev,
        allowed_read_roots=(tmp_path,),
        allowed_write_roots=(cand,),
    )
    st_a = sa_dir / "experts_L00.safetensors"
    orig_sa_bytes = st_a.read_bytes()
    st_a.write_bytes(orig_sa_bytes[:-1] + bytes([orig_sa_bytes[-1] ^ 0xFF]))
    with mock.patch.object(
        dense_stage_a,
        "_verify_layer_expert_checksums_torch",
        wraps=dense_stage_a._verify_layer_expert_checksums_torch,
    ) as spy_sa:
        dense.pack_layer_experts_stage_a(
            0,
            fx["wave3_dir"],
            fx["expert_arm"],
            sa_dir,
            fx["tc"],
            torch,
            dev,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert spy_sa.call_count == 1
    assert st_a.read_bytes() == orig_sa_bytes

    dense.pack_layer_experts_stage_a(
        1,
        fx["wave3_dir"],
        fx["expert_arm"],
        sa_dir,
        fx["tc"],
        torch,
        dev,
        allowed_read_roots=(tmp_path,),
        allowed_write_roots=(cand,),
    )

    # --- Stage B ---
    def _run_sb(*, col_chunk: int = 8192) -> dict[str, Any]:
        with (
            mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
            mock.patch.object(
                dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz
            ),
        ):
            return dense.run_stage_b_trunk_and_assembly(
                model_dir=fx["bf16_dir"],
                out_dir=sb_out,
                job_dir=sb_job,
                stage_a_dir=sa_dir,
                cfg=fx["tc"],
                src_cfg=fx["src_cfg"],
                expert_arm=fx["expert_arm"],
                ple_arm=fx["ple_arm"],
                embed_bits=8,
                mtp_expert_bpw=4.0,
                mtp_layer0_dense="stq_k6",
                max_shard_gb=4.0,
                torch_mod=torch,
                device=dev,
                infra_dir=fx["infra_dir"],
                calib_seqs=168,
                col_chunk=col_chunk,
                dense_fisher=dense.load_dense_fisher_npz(
                    fx["fisher_npz"], allowed_read_roots=(tmp_path,)
                ),
                sequential_quant_path=True,
                affine_gptq=True,
                polish_scales=True,
                ple_bin_path=fx["ple_bin"],
                calib_selector=calib.CALIB_SELECTOR_V3,
                public_kld_npz=fx["pub_npz"],
                assemble_shards=False,
                allowed_read_roots=(tmp_path,),
                allowed_write_roots=(cand,),
            )

    _run_sb()
    sb_dir = sb_job / "stage_b"
    l0_st = sb_dir / "dense_L00.safetensors"
    orig_l0_bytes = l0_st.read_bytes()
    l0_st.write_bytes(orig_l0_bytes[:-1] + bytes([orig_l0_bytes[-1] ^ 0xFF]))
    with mock.patch.object(
        dense_stage_b,
        "_export_single_main_layer_stage_b_seq_quant",
        wraps=dense_stage_b._export_single_main_layer_stage_b_seq_quant,
    ) as spy_sb:
        _run_sb()
        assert spy_sb.call_count >= 1
    assert l0_st.read_bytes() == orig_l0_bytes

    with mock.patch.object(
        dense_stage_b, "_export_root_stage_b", wraps=dense_stage_b._export_root_stage_b
    ) as spy_root:
        _run_sb(col_chunk=256)
        assert spy_root.call_count == 1

    _run_sb(col_chunk=8192)
    bf_shard = sorted(fx["bf16_dir"].glob("*.safetensors"))[0]
    orig_bf = bf_shard.read_bytes()
    bf_shard.write_bytes(orig_bf[:-1] + bytes([orig_bf[-1] ^ 0x01]))
    try:
        with mock.patch.object(
            dense_stage_b, "_export_mtp_stage_b", wraps=dense_stage_b._export_mtp_stage_b
        ) as spy_mtp:
            _run_sb(col_chunk=8192)
            assert spy_mtp.call_count == 1
    finally:
        bf_shard.write_bytes(orig_bf)

    # --- Stage C ---
    sc_job = cand / "job_c"
    sc_out = cand / "out_c"
    sc_job.mkdir(parents=True, exist_ok=True)
    sc_out.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(
        ple_export, "Viterbi128Engine", side_effect=lambda **_kw: FastViterbi128Stub()
    ):
        r_c0 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=sc_out,
            job_dir=sc_job,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=None,
            fit_rows_per_head=8,
            chunk_rows=64,
            seed=2026,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r_c0["resumed"] is False
        r_c1 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=sc_out,
            job_dir=sc_job,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=None,
            fit_rows_per_head=8,
            chunk_rows=64,
            seed=2026,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r_c1["resumed"] is True

        r_c_seed = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=sc_out,
            job_dir=sc_job,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=None,
            fit_rows_per_head=8,
            chunk_rows=64,
            seed=2027,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r_c_seed["resumed"] is False

        pbin = sc_out / "ple_table.bin"
        raw_p = bytearray(pbin.read_bytes())
        raw_p[-1] ^= 0x01
        pbin.write_bytes(bytes(raw_p))
        r_c_corrupt = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=sc_out,
            job_dir=sc_job,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=None,
            fit_rows_per_head=8,
            chunk_rows=64,
            seed=2027,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r_c_corrupt["resumed"] is False


def test_frozen_export_rejects_calib_override_and_validates_calib_audit(tmp_path: Path) -> None:
    """Export / Stage B entry points reject calib_override and validate calib_audit zero_leakage."""
    torch = require_torch()
    for fn in (
        dense.run_export_inprocess,
        dense.run_stage_b_trunk_and_assembly,
        dense.run_stage_b,
        driver.run_export,
        driver.run_stage_b,
    ):
        sig = inspect.signature(fn)
        assert "calib_override" not in sig.parameters, (
            f"{fn.__qualname__} still accepts calib_override"
        )

    with pytest.raises(TypeError):
        dense.run_export_inprocess(calib_override=(np.zeros((2, 16), dtype=np.int64), None))  # type: ignore[call-arg]

    fx = build_export_2layer_world(tmp_path, seed=20261308)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    sa_dir = cand / "sa8"
    for l_idx in range(2):
        dense.pack_layer_experts_stage_a(
            l_idx,
            fx["wave3_dir"],
            fx["expert_arm"],
            sa_dir,
            fx["tc"],
            torch,
            torch.device("cpu"),
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
    bad_audit = dict(fx["cal_audit"])
    bad_audit["zero_leakage_verified"] = False
    with (
        mock.patch.object(
            calib, "select_calib_sequences_audited", return_value=(fx["cal_ids"], bad_audit)
        ),
        pytest.raises(ValueError, match="zero_leakage"),
    ):
        dense.run_stage_b_trunk_and_assembly(
            model_dir=fx["bf16_dir"],
            out_dir=cand / "out8",
            job_dir=cand / "job8",
            stage_a_dir=sa_dir,
            cfg=fx["tc"],
            src_cfg=fx["src_cfg"],
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=torch,
            device=torch.device("cpu"),
            infra_dir=fx["infra_dir"],
            calib_seqs=168,
            calib_selector=calib.CALIB_SELECTOR_V3,
            public_kld_npz=fx["pub_npz"],
            assemble_shards=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )


def test_cs_enabled_hard_checks_dense_fisher_keys_shapes_and_mode_params(tmp_path: Path) -> None:
    """CS dense Fisher hard-checks required keys, exact shapes, non-negativity, and rejects missing keys in export."""
    fx = build_export_2layer_world(tmp_path, seed=20261309)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    base_df = dense.load_dense_fisher_npz(fx["fisher_npz"], allowed_read_roots=(tmp_path,))

    dense.validate_dense_fisher(base_df, fx["tc"])
    df_no_idx = {k: v for k, v in base_df.items() if "index_qk_proj" not in k}
    dense.validate_dense_fisher(df_no_idx, fx["tc"])

    for miss_key in ("L00.linear_attn.out_proj", "L01.self_attn.q_proj", "lm_head"):
        df_miss = {k: v for k, v in base_df.items() if k != miss_key}
        p_miss = tmp_path / f"df_miss_{miss_key.replace('.', '_')}.npz"
        np.savez(p_miss, **cast(Any, df_miss))
        with pytest.raises((KeyError, ValueError)):
            dense.validate_dense_fisher(df_miss, fx["tc"])
        with pytest.raises((KeyError, ValueError), match=miss_key.replace(".", "\\.")):
            dense.run_export_inprocess(
                bf16_dir=fx["bf16_dir"],
                infra_dir=fx["infra_dir"],
                wave3_experts_dir=fx["wave3_dir"],
                job_dir=cand / f"job_miss_{miss_key.replace('.', '_')}",
                out_dir=cand / f"out_miss_{miss_key.replace('.', '_')}",
                expert_arm=fx["expert_arm"],
                ple_arm=fx["ple_arm"],
                calib_seqs=168,
                dense_fisher_npz=p_miss,
                cs_mode="block128",
                cs_eps=0.015,
                sequential_quant_path=True,
                public_kld_npz=fx["pub_npz"],
                reuse_ple_bin=fx["ple_bin"],
                device="cpu",
                validate_35b_geometry=False,
                allowed_read_roots=(tmp_path,),
                allowed_write_roots=(cand,),
            )

    df_bad_shape = dict(base_df)
    df_bad_shape["L00.linear_attn.out_proj"] = np.ones((16,), dtype=np.float64)
    with pytest.raises(ValueError):
        dense.validate_dense_fisher(df_bad_shape, fx["tc"])

    df_bad_idx = dict(base_df)
    df_bad_idx["L01.self_attn.indexer.index_qk_proj"] = np.ones((3,), dtype=np.float64)
    with pytest.raises(ValueError):
        dense.validate_dense_fisher(df_bad_idx, fx["tc"])

    df_neg = dict(base_df)
    df_neg["lm_head"] = -np.abs(base_df["lm_head"])
    with pytest.raises(ValueError):
        dense.validate_dense_fisher(df_neg, fx["tc"])


def test_stage_c_sidecar_binds_eval_exclusion_id_files(tmp_path: Path) -> None:
    """Stage C sidecar records existence+digest of all 4 eval-exclusion ID & meta files."""
    fx = build_export_2layer_world(tmp_path, seed=20261404)
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)
    out_p = cand / "sc_out"
    job_p = cand / "sc_job"

    infra_c = tmp_path / "infra_stage_c"
    infra_c.mkdir(parents=True, exist_ok=True)
    (infra_c / "s5_teacher300_meta.json").write_text(
        '{"docs":[],"sha256_ids_u32":"a"}\n', encoding="utf-8"
    )
    (infra_c / "s5_multilingual_dev60_meta.json").write_text(
        '{"docs":[],"sha256":"b"}\n', encoding="utf-8"
    )

    fake_ids_f3 = np.arange(16, dtype=np.int64).reshape(2, 8)
    fake_ids_ml = np.arange(16, 32, dtype=np.int64).reshape(2, 8)

    with (
        mock.patch.object(ple_export, "Viterbi128Engine", return_value=FastViterbi128Stub()),
        mock.patch.object(calib, "load_full300", return_value=(fake_ids_f3, {}, {})),
        mock.patch.object(calib, "load_ml_dev60", return_value=(fake_ids_ml, {}, {})),
        mock.patch.object(
            ple_export,
            "_unique_ple_indices_incremental",
            return_value=np.array([0, 1], dtype=np.int64),
        ),
    ):
        r1 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=out_p,
            job_dir=job_p,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=infra_c,
            fit_rows_per_head=8,
            chunk_rows=64,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r1["resumed"] is False

        sidecar = json.loads(
            (job_p / "stage_c" / ".resume_stage_c.json").read_text(encoding="utf-8")
        )
        ef = sidecar["eval_exclusion_files"]
        for fn in (
            "s5_teacher300_ids.u32",
            "s5_teacher300_meta.json",
            "s5_multilingual_dev60_ids.u32",
            "s5_multilingual_dev60_meta.json",
        ):
            assert fn in ef
        assert ef["s5_teacher300_ids.u32"]["exists"] is False
        assert ef["s5_multilingual_dev60_ids.u32"]["exists"] is False
        assert ef["s5_teacher300_meta.json"]["exists"] is True

        r2 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=out_p,
            job_dir=job_p,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=infra_c,
            fit_rows_per_head=8,
            chunk_rows=64,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r2["resumed"] is True

        f3_bytes_v1 = b"\x01\x02\x03\x04" * 16
        ml_bytes_v1 = b"\x05\x06\x07\x08" * 16
        (infra_c / "s5_teacher300_ids.u32").write_bytes(f3_bytes_v1)
        (infra_c / "s5_multilingual_dev60_ids.u32").write_bytes(ml_bytes_v1)
        r3 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=out_p,
            job_dir=job_p,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=infra_c,
            fit_rows_per_head=8,
            chunk_rows=64,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r3["resumed"] is False
        sc3 = json.loads((job_p / "stage_c" / ".resume_stage_c.json").read_text(encoding="utf-8"))
        assert (
            sc3["eval_exclusion_files"]["s5_teacher300_ids.u32"]["sha256"]
            == hashlib.sha256(f3_bytes_v1).hexdigest()
        )
        assert (
            sc3["eval_exclusion_files"]["s5_multilingual_dev60_ids.u32"]["sha256"]
            == hashlib.sha256(ml_bytes_v1).hexdigest()
        )

        (infra_c / "s5_teacher300_ids.u32").write_bytes(b"\x09\x0a\x0b\x0c" * 16)
        r4 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=out_p,
            job_dir=job_p,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=infra_c,
            fit_rows_per_head=8,
            chunk_rows=64,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r4["resumed"] is False

        (infra_c / "s5_multilingual_dev60_ids.u32").unlink()
        r5 = export.run_stage_c_ple(
            model_dir=fx["bf16_dir"],
            out_dir=out_p,
            job_dir=job_p,
            ple_arm=fx["ple_arm"],
            device_str="cpu",
            infra_dir=infra_c,
            fit_rows_per_head=8,
            chunk_rows=64,
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )
        assert r5["resumed"] is False


def test_step5_hardening_invariants(tmp_path: Path) -> None:
    """Hardening regressions: non-finite inputs, root/symlink escapes, mkstemp, unavailable CUDA, TF32 guard."""
    torch = require_torch()
    root = tmp_path / "hardening_world"
    world = build_export_2layer_world(root, seed=707)
    sa_dir = root / "stage_a_h"
    sa_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_export_recipe(world, root, stage_a_dir=sa_dir, device="cpu")
    cand_root = Path(cfg.launch.candidate_root)

    # 1. Non-finite dense_fisher_npz fails closed.
    bad_f = root / "bad_fisher.npz"
    np.savez(bad_f, lm_head=np.array([1.0, float("nan")], dtype=np.float64))
    with pytest.raises(FloatingPointError):
        dense.load_dense_fisher_npz(bad_f, allowed_read_roots=(root,))

    # 2. Non-finite weights fail closed in pack_affine and quantize_matrix_stq_trellis.
    nan_u16 = np.full((128, 128), 0x7FC0, dtype=np.uint16)
    with pytest.raises(FloatingPointError):
        export.pack_affine_bf16_u16(nan_u16)
    qz = dense.build_stq_tile_quantizer(96, torch, torch.device("cpu"), viterbi_backend="eager")
    with pytest.raises(FloatingPointError):
        dense.quantize_matrix_stq_trellis(nan_u16, "bad.nan", qz, torch, torch.device("cpu"))

    # 3. Symlink & out-of-root read/write escapes fail closed.
    outside = tmp_path / "outside_dir"
    outside.mkdir(parents=True, exist_ok=True)
    secret_f = outside / "secret.npz"
    np.savez(secret_f, lm_head=np.ones((4,), dtype=np.float64))
    sym_f = root / "escape_fisher.npz"
    sym_f.symlink_to(secret_f)
    with pytest.raises(ValueError, match="allowed_read_roots"):
        dense.load_dense_fisher_npz(sym_f, allowed_read_roots=(root,))

    outside_st = outside / "out.safetensors"
    export.write_safetensors_atomic(
        outside_st, {"x": export.tensor_entry(np.zeros((4,), dtype=np.float32), "F32")}
    )
    with pytest.raises(ValueError, match="allowed_read_roots"):
        capture.ShardedSafetensorsReader.from_files((outside_st,), allowed_read_roots=(root,))

    with pytest.raises(ValueError):
        driver.run_stage_b(cfg, out_dir=outside / "bad_out")
    with pytest.raises(ValueError):
        driver.run_export(cfg, wave3_experts_dir=world["wave3_dir"], out_dir=outside / "bad_exp")

    # 4. Exclusive temp file (`tempfile.mkstemp`) never follows predictable `.part` symlink.
    victim = tmp_path / "victim_do_not_touch.bin"
    victim.write_bytes(b"ORIGINAL_BYTES")
    st_target = cand_root / "atomic_check.safetensors"
    (cand_root / "atomic_check.safetensors.part").symlink_to(victim)
    mkstemp_hits = 0
    orig_mkstemp = tempfile.mkstemp

    def _spy_mkstemp(*a: Any, **kw: Any) -> tuple[int, str]:
        nonlocal mkstemp_hits
        mkstemp_hits += 1
        return orig_mkstemp(*a, **kw)

    with mock.patch.object(tempfile, "mkstemp", side_effect=_spy_mkstemp):
        export.write_safetensors_atomic(
            st_target, {"t": export.tensor_entry(np.arange(4, dtype=np.uint16), "U16")}
        )
        export.atomic_write_json(cand_root / "atomic_check.json", {"ok": True})
    assert victim.read_bytes() == b"ORIGINAL_BYTES"
    assert mkstemp_hits == 2

    # 5. Fail-closed on unavailable requested backends.
    with pytest.raises(ValueError):
        dense.build_stq_tile_quantizer(96, torch, torch.device("cpu"), viterbi_backend="cuda")
    with pytest.raises(RuntimeError):
        export.Viterbi128Engine(backend="cuda", device="cuda")
    cfg_cuda = make_export_recipe(world, root, stage_a_dir=sa_dir, device="cuda")
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA is unavailable"):
            driver.run_stage_b(cfg_cuda, out_dir=cand_root / "fail_cuda_sb")
        with pytest.raises(RuntimeError, match="CUDA is unavailable"):
            driver.run_export(
                cfg_cuda, wave3_experts_dir=world["wave3_dir"], out_dir=cand_root / "fail_cuda_exp"
            )

    # 6. TF32-off guard triggers when CUDA device enters pack_affine_gptq or quantize_matrix_stq_trellis.
    cuda_dev = torch.device("cuda")
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="TF32"):
            dense.pack_affine_gptq_bf16_u16(
                np.zeros((16, 64), dtype=np.uint16),
                torch.eye(64, dtype=torch.float64),
                torch_mod=torch,
                device=cuda_dev,
            )
        with pytest.raises(RuntimeError, match="TF32"):
            dense.quantize_matrix_stq_trellis(
                np.zeros((128, 128), dtype=np.uint16),
                "tf32.test",
                qz,
                torch,
                cuda_dev,
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
