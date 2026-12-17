"""0-GPU regression tests for PR 2 R1 guards: seq norm_delta, expert calib resume digest, and upfront PLE width check."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_format import (
    CODEBOOK_DIGEST_U32,
    Q4PLES1_HEADER_FMT,
    Q4PLES1_MAGIC,
    Q4PLES1_VERSION,
    trellis_w15_pair,
)
from erallm_quant.calib import DOC_LEN
from erallm_quant.calib_bundle import CALIB_BUNDLE_SCHEMA_VERSION
from erallm_quant.config import PRESETS_DIR, UNIFIED_SCHEMA_VERSION, parse_config
from erallm_quant.dense import (
    DenseExportPolicy,
    run_export_inprocess,
    run_stage_b_trunk_and_assembly,
)
from erallm_quant.driver.calib_wiring import load_expert_calib_bundle
from erallm_quant.driver.experts_layer import _build_layer_resume_fingerprints
from erallm_quant.seq.state import resolve_norm_delta, resolve_override_norm_delta


def _write_q4ples1(path: Path, *, code_bits: int, total_rows: int = 16) -> None:
    n_heads, head_dim = 16, 128
    code_bytes = code_bits // 8
    pair = trellis_w15_pair(96)
    assert pair is not None
    pairs = np.tile(np.array([[pair[0], pair[1]]], dtype="<u4"), (n_heads, 1))
    shared_meta = (
        pairs.tobytes()
        + np.zeros((n_heads, head_dim), dtype=np.uint8).tobytes()
        + np.ones((n_heads,), dtype="<f4").tobytes()
        + np.tile(np.array([[0.0, 0.01]], dtype="<f4"), (n_heads, 1)).tobytes()
    )
    meta_crc = zlib.crc32(shared_meta) & 0xFFFFFFFF
    codes_off = 64 + len(shared_meta)
    scales_off = codes_off + total_rows * code_bytes
    hdr = struct.pack(
        Q4PLES1_HEADER_FMT,
        Q4PLES1_MAGIC,
        Q4PLES1_VERSION,
        n_heads,
        head_dim,
        15,
        code_bits,
        code_bytes,
        8,
        7,
        total_rows,
        codes_off,
        scales_off,
        CODEBOOK_DIGEST_U32,
        0,
        meta_crc,
        0,
    )
    path.write_bytes(hdr + shared_meta + bytes(total_rows * code_bytes) + bytes(total_rows))


def test_seq_state_norm_delta_and_override_marker_resolution(tmp_path: Path) -> None:
    """resolve_norm_delta & resolve_override_norm_delta handle legacy, zero_centred, and reject mixed/bad."""
    assert resolve_norm_delta(None) is False
    assert resolve_norm_delta("plus_one_bf16") is False
    assert resolve_norm_delta("zero_centred") is True
    with pytest.raises(ValueError, match="unsupported norm_convention"):
        resolve_norm_delta("plus_one")

    ov_zc = tmp_path / "ov_zc"
    ov_zc.mkdir()
    for l_idx in range(2):
        (ov_zc / f"done_L{l_idx:02d}.json").write_text(
            json.dumps({"layer": l_idx, "norm_convention": "zero_centred"}), encoding="utf-8"
        )
    assert resolve_override_norm_delta(ov_zc, 2, default_delta=False) is True

    ov_leg = tmp_path / "ov_leg"
    ov_leg.mkdir()
    for l_idx in range(2):
        (ov_leg / f"done_L{l_idx:02d}.json").write_text(
            json.dumps({"layer": l_idx}), encoding="utf-8"
        )
    assert resolve_override_norm_delta(ov_leg, 2, default_delta=True) is False

    ov_empty = tmp_path / "ov_empty"
    ov_empty.mkdir()
    assert resolve_override_norm_delta(ov_empty, 2, default_delta=True) is True

    ov_mix = tmp_path / "ov_mix"
    ov_mix.mkdir()
    (ov_mix / "done_L00.json").write_text(
        json.dumps({"layer": 0, "norm_convention": "zero_centred"}), encoding="utf-8"
    )
    (ov_mix / "done_L01.json").write_text(json.dumps({"layer": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes plus_one_bf16 and zero_centred"):
        resolve_override_norm_delta(ov_mix, 2, default_delta=False)


def test_expert_resume_fingerprint_tracks_bundle_domain_ordered_digest(tmp_path: Path) -> None:
    """Identical token bytes with different domain boundaries/names produce distinct expert resume fingerprints."""
    base = tmp_path / "site"
    sv = {
        "research_root": str(base / "res"),
        "calib_root": str(base / "cal"),
        "lock_path": str(base / "locks" / "quant.lock"),
        "candidate_root": str(base / "out"),
        "cache_root": str(base / "cache"),
    }
    for k in ("research_root", "calib_root", "candidate_root", "cache_root"):
        Path(sv[k]).mkdir(parents=True, exist_ok=True)
    Path(sv["lock_path"]).parent.mkdir(parents=True, exist_ok=True)
    site_p = tmp_path / "site.json"
    site_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "sd",
                "vars": sv,
                "allowed_read_roots": [sv["research_root"], sv["calib_root"]],
                "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
                "allowed_cache_roots": [sv["cache_root"]],
                "allowed_lock_paths": [sv["lock_path"]],
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(99)
    same_toks = rng.integers(100, 20_000, size=(6, DOC_LEN), dtype=np.int64)
    ev_toks = rng.integers(30_000, 60_000, size=(2, DOC_LEN), dtype=np.int64)
    pub_p = Path(sv["calib_root"]) / "pub.npz"
    np.savez(pub_p, input_ids=ev_toks)

    def _load_for_mix(tag: str, mix: dict[str, int]) -> dict[str, Any]:
        bdir = Path(sv["calib_root"]) / tag
        bdir.mkdir(parents=True, exist_ok=True)
        tp = bdir / "tokens.npz"
        np.savez(tp, input_ids=same_toks)
        mp = bdir / "bundle.json"
        mp.write_text(
            json.dumps(
                {
                    "schema_version": CALIB_BUNDLE_SCHEMA_VERSION,
                    "bundle_id": tag,
                    "tokens_file": "tokens.npz",
                    "tokens_sha256": hashlib.sha256(tp.read_bytes()).hexdigest(),
                    "n_seqs": 6,
                    "window_len": DOC_LEN,
                    "domain_mixture": mix,
                    "tokenizer_revision": "qwen4-35b-a3b-r1",
                    "generation": {"seed": 1, "temperature": 0.7, "top_p": 0.95},
                    "source_license": "Apache-2.0",
                    "source_provenance": "test",
                }
            ),
            encoding="utf-8",
        )
        raw = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
        raw["schema_version"] = UNIFIED_SCHEMA_VERSION
        raw["calib"].update({"public_kld_npz": str(pub_p), "expert_calib_bundle": str(mp)})
        raw["dense"].update({"norm_convention": "zero_centred", "ple_bits": 4})
        cfg = parse_config(raw, site=site_p)
        res = load_expert_calib_bundle(cfg, pub_p, cfg.site_allowed_read_roots)
        assert res is not None
        return res[2]

    aud_a = _load_for_mix("b_a", {"code": 2, "math": 4})
    aud_b = _load_for_mix("b_b", {"code": 3, "math": 3})
    aud_c = _load_for_mix("b_c", {"code": 2, "multilingual": 4})
    assert aud_a["calib_digest"] == aud_b["calib_digest"] == aud_c["calib_digest"]
    assert (
        len(
            {
                aud_a["domain_ordered_calib_digest"],
                aud_b["domain_ordered_calib_digest"],
                aud_c["domain_ordered_calib_digest"],
            }
        )
        == 3
    )

    e_cfg = SimpleNamespace(
        pair_grid="grid_9pair_gu2to4_dn2to4",
        h_in_mode="w64_pbunion_cold",
        loost_cold_thresh=8192,
        yaqa_fisher=True,
        safe_yaqa=True,
        cs_svh=False,
        cs_eps=0.015,
        cs_mode="block128",
        cs_max_block_rms=2.0,
        polish_scales=True,
        polish_lam_u=0.1,
        polish_lam_v=0.01,
        chain_quant_gu=True,
        comp_alpha_max=0.0,
        lam_ood=0.25,
        max_groups=8,
    )
    kw: dict[str, Any] = dict(
        eff_arm="arm0",
        e_cfg=e_cfg,
        units_for_fp=2384,
        ov_stage_b=None,
        fisher_sig="fsig",
        impl="fast",
        fast_knobs={},
        use_seq_q=False,
        bf16_source_sig="src",
        bf16_content_sig="cnt",
        seq_base_sig=None,
        seq_upstream_sig=None,
        sb_l_sha=None,
        alloc_fp_extra={},
        ood_per_dom=256,
        stop_after=None,
    )
    fp_a, strict_a = _build_layer_resume_fingerprints(0, cal_audit=aud_a, **kw)
    fp_b, strict_b = _build_layer_resume_fingerprints(0, cal_audit=aud_b, **kw)
    fp_c, strict_c = _build_layer_resume_fingerprints(0, cal_audit=aud_c, **kw)
    assert len({fp_a, fp_b, fp_c}) == 3
    assert len({strict_a, strict_b, strict_c}) == 3


def test_upfront_ple_width_validation_blocks_before_stage_a_and_stage_b(tmp_path: Path) -> None:
    """Mismatched ple_bin_path / reuse_ple_bin width fails before calibration or Stage A/B GPU work."""
    ple_4b = tmp_path / "ple_4b.bin"
    _write_q4ples1(ple_4b, code_bits=512)
    pol_6b = DenseExportPolicy(norm_convention="zero_centred", ple_bits=6)

    # 1. Standalone run_stage_b_trunk_and_assembly rejects 4-bit PLE for ple_bits=6 before reading bf16/calib.
    sa_dir = tmp_path / "sa"
    sa_dir.mkdir()
    (sa_dir / "perm_L00.json").write_text(json.dumps({"perm": [0, 1]}), encoding="utf-8")
    fake_torch = SimpleNamespace(device=lambda d: SimpleNamespace(type="cpu"))
    with pytest.raises(ValueError, match="code_bits 512 != expected 768"):
        run_stage_b_trunk_and_assembly(
            model_dir=tmp_path / "missing_bf16",
            out_dir=tmp_path / "out_sb",
            job_dir=tmp_path / "job_sb",
            stage_a_dir=sa_dir,
            cfg={"num_hidden_layers": 1},
            src_cfg={},
            expert_arm="exp",
            ple_arm="u_6p10_f6",
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=fake_torch,
            device="cpu",
            calib_seqs=0,
            ple_bin_path=ple_4b,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(tmp_path,),
            policy=pol_6b,
        )

    # 2. run_export_inprocess rejects 4-bit reuse_ple_bin before running Stage A or Stage B.
    fake_torch_ex = SimpleNamespace(
        device=lambda d: SimpleNamespace(type="cpu"),
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=False),
        ),
    )
    with (
        mock.patch("erallm_quant.dense.export_runner.require_torch", return_value=fake_torch_ex),
        mock.patch("erallm_quant.dense.export_runner.run_stage_a_experts") as m_sa,
        pytest.raises(ValueError, match="code_bits 512 != expected 768"),
    ):
        run_export_inprocess(
            bf16_dir=tmp_path / "missing_bf16",
            infra_dir=tmp_path / "missing_infra",
            wave3_experts_dir=tmp_path / "missing_w3",
            job_dir=tmp_path / "job_ex",
            out_dir=tmp_path / "out_ex",
            expert_arm="exp",
            ple_arm="u_6p10_f6",
            reuse_ple_bin=ple_4b,
            device="cpu",
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(tmp_path,),
            policy=pol_6b,
        )
    assert m_sa.call_count == 0


def test_stage_b_calib_bundle_zero_seqs_and_read_root_isolation(tmp_path: Path) -> None:
    """Stage B rejects calib_bundle with calib_seqs=0 and enforces unextended calib_read_roots."""
    from erallm_quant.dense.export_runner import run_export_inprocess
    from erallm_quant.dense.stage_b import run_stage_b_trunk_and_assembly

    site_ro = tmp_path / "site_ro"
    site_ro.mkdir()
    job_rw = tmp_path / "job_rw"
    job_rw.mkdir()
    bundle_in_job = job_rw / "rogue.bundle.json"
    bundle_in_job.write_text("{}", encoding="utf-8")
    sa_dir = site_ro / "sa"
    sa_dir.mkdir()
    (sa_dir / "perm_L00.json").write_text(json.dumps({"perm": [0, 1]}), encoding="utf-8")
    bf16_dir = site_ro / "bf16"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text("{}", encoding="utf-8")
    pub_npz = site_ro / "pub.npz"
    pub_npz.write_bytes(b"")
    fake_torch = SimpleNamespace(device=lambda d: SimpleNamespace(type="cpu"))

    # 1. calib_bundle + calib_seqs=0 must fail closed instead of silently skipping audit.
    with pytest.raises(ValueError, match="calib_bundle requires calib_seqs >= 1"):
        run_stage_b_trunk_and_assembly(
            model_dir=bf16_dir,
            out_dir=job_rw / "out",
            job_dir=job_rw,
            stage_a_dir=sa_dir,
            cfg={"num_hidden_layers": 1},
            src_cfg={},
            expert_arm="exp",
            ple_arm="u_4p10_f4",
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=fake_torch,
            device="cpu",
            calib_seqs=0,
            allowed_read_roots=(site_ro, job_rw),
            allowed_write_roots=(job_rw,),
            calib_bundle=bundle_in_job,
            calib_read_roots=(site_ro,),
        )

    # 2. Bundle placed inside writable job_dir is rejected even when job_dir is in allowed_read_roots.
    with (
        mock.patch("erallm_quant.dense.stage_b.compute_bf16_resume_sig", return_value="0" * 16),
        pytest.raises(ValueError, match="outside site allowed_read_roots"),
    ):
        run_stage_b_trunk_and_assembly(
            model_dir=bf16_dir,
            out_dir=job_rw / "out",
            job_dir=job_rw,
            stage_a_dir=sa_dir,
            cfg={"num_hidden_layers": 1},
            src_cfg={},
            expert_arm="exp",
            ple_arm="u_4p10_f4",
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=fake_torch,
            device="cpu",
            calib_seqs=2,
            public_kld_npz=pub_npz,
            allowed_read_roots=(site_ro, job_rw),
            allowed_write_roots=(job_rw,),
            calib_bundle=bundle_in_job,
            calib_read_roots=(site_ro,),
        )

    # 3. Single-pass generator read roots are materialized at entry and not exhausted before bundle check.
    with (
        mock.patch("erallm_quant.dense.stage_b.compute_bf16_resume_sig", return_value="0" * 16),
        pytest.raises(ValueError, match="outside site allowed_read_roots"),
    ):
        run_stage_b_trunk_and_assembly(
            model_dir=bf16_dir,
            out_dir=job_rw / "out",
            job_dir=job_rw,
            stage_a_dir=sa_dir,
            cfg={"num_hidden_layers": 1},
            src_cfg={},
            expert_arm="exp",
            ple_arm="u_4p10_f4",
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=fake_torch,
            device="cpu",
            calib_seqs=2,
            public_kld_npz=pub_npz,
            allowed_read_roots=(r for r in (site_ro, job_rw)),
            allowed_write_roots=(r for r in (job_rw,)),
            calib_bundle=bundle_in_job,
            calib_read_roots=(r for r in (site_ro,)),
        )

    # 4. run_export_inprocess materializes generator allowed_read_roots before forwarding calib_read_roots.
    fake_torch_ex = SimpleNamespace(
        device=lambda d: SimpleNamespace(type="cpu"),
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=False),
        ),
    )
    (bf16_dir / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 1}}))
    w3_dir = site_ro / "w3"
    w3_dir.mkdir()
    captured: dict[str, Any] = {}

    def _capture_sb(**kwargs: Any) -> dict[str, Any]:
        captured["calib_read_roots"] = kwargs["calib_read_roots"]
        raise RuntimeError("stop_after_sb_capture")

    with (
        mock.patch("erallm_quant.dense.export_runner.require_torch", return_value=fake_torch_ex),
        mock.patch("erallm_quant.dense.export_runner.run_stage_a_experts", return_value={}),
        mock.patch(
            "erallm_quant.dense.export_runner.run_stage_b_trunk_and_assembly",
            side_effect=_capture_sb,
        ),
        pytest.raises(RuntimeError, match="stop_after_sb_capture"),
    ):
        run_export_inprocess(
            bf16_dir=bf16_dir,
            infra_dir=site_ro,
            wave3_experts_dir=w3_dir,
            job_dir=job_rw / "job_gen",
            out_dir=job_rw / "out_gen",
            expert_arm="exp",
            ple_arm="u_4p10_f4",
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(r for r in (site_ro,)),
            allowed_write_roots=(r for r in (job_rw,)),
            calib_bundle=bundle_in_job,
        )
    assert captured["calib_read_roots"] == (site_ro,)

    # 5. Same generator object shared across root arguments must not exhaust later arguments.
    shared_ro = (r for r in (site_ro,))
    with (
        mock.patch("erallm_quant.dense.stage_b.compute_bf16_resume_sig", return_value="0" * 16),
        pytest.raises(ValueError, match="outside site allowed_read_roots"),
    ):
        run_stage_b_trunk_and_assembly(
            model_dir=bf16_dir,
            out_dir=job_rw / "out",
            job_dir=job_rw,
            stage_a_dir=sa_dir,
            cfg={"num_hidden_layers": 1},
            src_cfg={},
            expert_arm="exp",
            ple_arm="u_4p10_f4",
            embed_bits=8,
            mtp_expert_bpw=4.0,
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=fake_torch,
            device="cpu",
            calib_seqs=2,
            public_kld_npz=pub_npz,
            allowed_read_roots=shared_ro,
            allowed_write_roots=(job_rw,),
            calib_bundle=bundle_in_job,
            calib_read_roots=shared_ro,
        )
    shared_ex = (r for r in (site_ro, job_rw))
    captured.clear()
    with (
        mock.patch("erallm_quant.dense.export_runner.require_torch", return_value=fake_torch_ex),
        mock.patch("erallm_quant.dense.export_runner.run_stage_a_experts", return_value={}),
        mock.patch(
            "erallm_quant.dense.export_runner.run_stage_b_trunk_and_assembly",
            side_effect=_capture_sb,
        ),
        pytest.raises(RuntimeError, match="stop_after_sb_capture"),
    ):
        run_export_inprocess(
            bf16_dir=bf16_dir,
            infra_dir=site_ro,
            wave3_experts_dir=w3_dir,
            job_dir=job_rw / "job_gen2",
            out_dir=job_rw / "out_gen2",
            expert_arm="exp",
            ple_arm="u_4p10_f4",
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=shared_ex,
            allowed_write_roots=shared_ex,
            calib_bundle=bundle_in_job,
        )
    assert captured["calib_read_roots"] == (site_ro, job_rw)
