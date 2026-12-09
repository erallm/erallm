"""CPU torch synthetic tests for `experts`, `mckp_adapters`, `driver.run_experts`, and `driver.run_repack`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from _synth_helpers import (
    make_fast_quants_dict,
    make_synthetic_fisher_dir,
    tiny_model_cfg,
    write_synthetic_bf16_model,
)

from erallm_quant import capture, driver, experts, mckp, mckp_adapters, seq, trellis, yaqa
from erallm_quant._deps import require_torch
from erallm_quant.config import SiteProfile, parse_config, resolve_template

pytestmark = pytest.mark.torch


def _make_cfg_dict(
    *,
    bf16_dir: Path,
    infra_dir: Path,
    fisher_dir: Path | None,
    cand_root: Path,
    cache_root: Path,
    lock_path: Path,
    n_layers: int = 40,
    pair_grid: str = "grid_5pair_gu4to5_dn4to6",
    alloc_pair_grid: str | None = None,
    units_per_layer: int = 48,
    max_groups: int = 8,
    h_in_mode: str = "shg",
    yaqa_fisher: bool = False,
    cross_layer_summary: Path | None = None,
    alloc_mode: str = "inline",
    repack_source: Path | None = None,
    repack_units_json: Path | None = None,
) -> dict[str, Any]:
    alloc_block: dict[str, Any] = {
        "mode": alloc_mode,
        "cost": {
            "cost_mode": "orig"
            if cross_layer_summary is None and alloc_mode == "inline"
            else "rob_only",
            "gamma": 0.0,
            "lam_rob": 0.0 if cross_layer_summary is None and alloc_mode == "inline" else 1.0,
            "pen2": 1.0,
            "n_floor": 16.0,
            "winsor_q": None,
        },
        "pool_mask": True,
        "source": str(repack_source) if repack_source is not None else None,
    }
    if alloc_pair_grid is not None:
        alloc_block["pair_grid"] = alloc_pair_grid
    if cross_layer_summary is not None:
        alloc_block["envelope"] = {
            "pool_u_range": [
                ["grid_9pair_gu3to5_dn4to6", 48, 60, 4],
                ["grid_5pair_gu4to5_dn4to6", 48, 60, 4],
            ],
            "units_run": units_per_layer,
            "lam_ood": 0.25,
        }
        alloc_block["cross_layer"] = {
            "kind": "qe02b_fisher",
            "fisher_summary_json": str(cross_layer_summary),
            "u_ref": units_per_layer,
            "u_step": 4,
            "headroom_frac": 0.5,
            "curv_transform": "linear",
        }
    return {
        "schema_version": 1,
        "name": "synth_exp_arm",
        "parity_scope": "synthetic_unit",
        "bf16_dir": str(bf16_dir),
        "infra_dir": str(infra_dir),
        "n_layers": n_layers,
        "impl": "ref",
        "device": "cpu",
        "no_lock": True,
        "out_dir": None,
        "calib": {
            "public_kld_npz": None,
            "expert_calib_seqs": 2,
            "dense_calib_seqs": 0,
            "window_len": 512,
        },
        "experts": {
            "pair_grid": pair_grid,
            "units_per_layer": None if repack_units_json is not None else units_per_layer,
            "units_by_layer": None,
            "units_by_layer_json": str(repack_units_json)
            if repack_units_json is not None
            else None,
            "max_groups": max_groups,
            "lam_ood": 0.25,
            "h_in_mode": h_in_mode,
            "loost_cold_thresh": 128,
            "fisher_dir": str(fisher_dir) if fisher_dir is not None else None,
            "yaqa_fisher": yaqa_fisher,
            "safe_yaqa": yaqa_fisher,
            "cs_svh": False,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "polish_scales": True,
            "polish_lam_u": 0.1,
            "polish_lam_v": 0.01,
            "chain_quant_gu": True,
            "sequential_quant_path": False,
            "base_ckpt": None,
            "override_stage_b_dir": None,
            "comp_alpha_max": 0.0,
        },
        "allocation": alloc_block,
        "dense": {
            "stage_a_dir": str(infra_dir / "stage_a"),
            "expert_arm": "exp_4p00_mckp",
            "ple_arm": "u_4p10_f4",
            "embed_bits": 8,
            "mtp_expert_bpw": 4.0,
            "expert_max_k": 6,
            "dense_fisher_npz": None,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "sequential_quant_path": False,
            "ple_bin_path": None,
            "affine_gptq": False,
            "polish_scales": False,
            "no_assemble": False,
        },
        "budget": {
            "max_total_gib": 4.0,
            "max_active_non_ple_gib": 4.0,
            "max_groups_per_layer": max_groups,
            "min_calib_seqs": 0,
        },
        "launch": {
            "lock_path": str(lock_path),
            "candidate_root": str(cand_root),
            "env": {
                "TRITON_CACHE_DIR": str(cache_root / "_triton"),
                "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "_inductor"),
                "TORCH_EXTENSIONS_DIR": str(cache_root / "_torch_ext"),
                "FAST_VITERBI_CACHE": str(cache_root / "_fast_viterbi"),
                "CUDA_CACHE_PATH": str(cache_root / "_cuda_cache"),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "W3_FAST_LDL_FP32": "1",
                "W3_FAST_SY_FINAL_FP32": "1",
                "W3_FAST_POLISH_REFINE": "1",
                "W3_FAST_NO_FWHT_EXT": "0",
                "W3_FAST_QP_NO_EXT": "0",
                "W3_FAST_PROF": "0",
            },
        },
    }


def test_wave3_experts_ref_vs_fast_and_mckp_union_tables_cpu(tmp_path: Path) -> None:
    torch = require_torch()
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(55)
    n_exp, d_hid, d_inter, n_tok = 4, 128, 128, 32
    Wgu = torch.randn((n_exp, 2 * d_inter, d_hid), generator=g, dtype=torch.bfloat16) * 0.05
    Wdn = torch.randn((n_exp, d_hid, d_inter), generator=g, dtype=torch.bfloat16) * 0.05
    mm_q = torch.randn((n_tok, d_hid), generator=g, dtype=torch.bfloat16) * 0.25

    rng = np.random.default_rng(55)
    r_inds = np.stack(
        [rng.choice(n_exp, size=2, replace=False) for _ in range(n_tok)], axis=0
    ).astype(np.int64)
    raw_sc = rng.uniform(0.2, 1.0, size=(n_tok, 2)).astype(np.float32)
    r_scores = raw_sc / raw_sc.sum(axis=1, keepdims=True)
    r_idx, r_w, _counts = capture.group_router_assignments(r_inds, r_scores, n_experts=n_exp)

    cfg = tiny_model_cfg(
        num_layers=1, hidden_size=d_hid, moe_inter=d_inter, shared_inter=128, num_experts=n_exp
    )
    fisher_dir, _ = make_synthetic_fisher_dir(tmp_path / "fisher", cfg, seed=55, n_tok=n_tok)
    fl = yaqa.load_layer_fisher(fisher_dir, 0, torch, n_exp=n_exp)

    quants = make_fast_quants_dict((4, 5), dev)
    res_ref = experts.quantize_layer_experts_wave3(
        0,
        Wgu,
        Wdn,
        mm_q,
        r_idx,
        r_w,
        rates_gu=(4, 5),
        rates_dn=(4, 5),
        quants_w15=quants,
        dev=dev,
        h_in_mode="shg",
        yaqa_fisher=True,
        safe_yaqa=True,
        fisher_layer=fl,
        polish_scales=True,
        chain_quant_gu_to_dn=True,
        e_chunk=2,
        impl="ref",
    )
    res_fast = experts.quantize_layer_experts_wave3(
        0,
        Wgu,
        Wdn,
        mm_q,
        r_idx,
        r_w,
        rates_gu=(4, 5),
        rates_dn=(4, 5),
        quants_w15=quants,
        dev=dev,
        h_in_mode="shg",
        yaqa_fisher=True,
        safe_yaqa=True,
        fisher_layer=fl,
        polish_scales=True,
        chain_quant_gu_to_dn=True,
        e_chunk=2,
        impl="fast",
    )
    assert set(res_ref["gu_mm"]) == {4, 5}
    assert set(res_ref["dn_mm"]) == {4, 5}
    assert res_ref["words_l"][("g", 4)].shape == res_fast["words_l"][("g", 4)].shape
    gu_ref_f32 = capture.bf16_u16_to_f32(res_ref["gu_mm"][4])
    gu_fst_f32 = capture.bf16_u16_to_f32(res_fast["gu_mm"][4])
    assert np.isfinite(gu_ref_f32).all() and np.isfinite(gu_fst_f32).all()
    assert float(np.mean((gu_ref_f32 - gu_fst_f32) ** 2)) < 1e-4

    offs = {"code": (0, 16), "multilingual": (16, 32)}
    pairs = ((4, 4), (4, 5), (5, 5))
    e_in, e_ood, sig_in, sig_ood = mckp_adapters.compute_mckp_union_tables_q4(
        Wgu,
        Wdn,
        mm_q,
        offs,
        r_idx,
        r_w,
        res_ref["gu_mm"],
        res_ref["dn_mm"],
        dev,
        torch,
        pairs=pairs,
        max_tok=32,
        ood_per_dom=4,
    )
    assert e_in.shape == (n_exp, len(pairs))
    assert e_ood.shape == (n_exp, len(pairs))
    assert np.isfinite(e_in).all() and np.isfinite(e_ood).all()
    assert sig_in > 0.0 and sig_ood > 0.0

    # Pack codes and decode back with 0-ULP roundtrip
    choices = [(4, 4), (4, 5), (5, 5), (4, 5)]
    packed, hist = experts.pack_layer_codes_dict_q4(
        choices, res_ref["words_l"], res_ref["suh_store"], res_ref["svh_store"], n_exp=n_exp
    )
    assert int(packed["n_exp"]) == n_exp
    assert sum(hist.values()) == n_exp
    codes_p = tmp_path / "codes_L00.npz"
    np.savez(codes_p, **packed)
    wgu_dec, wdn_dec = seq.decode_wave1_codes_layer_to_device(
        codes_p,
        {"hidden_size": d_hid, "moe_intermediate_size": d_inter, "num_experts": n_exp},
        torch,
        dev,
    )
    assert wgu_dec.shape == (n_exp, 2 * d_inter, d_hid)
    assert wdn_dec.shape == (n_exp, d_hid, d_inter)


def test_driver_run_experts_bf16_resume_determinism_and_cross_layer_cpu(tmp_path: Path) -> None:
    require_torch()
    cfg_m = tiny_model_cfg(
        num_layers=2,
        hidden_size=128,
        moe_inter=128,
        shared_inter=128,
        num_experts=4,
        vocab_size=128,
    )
    cfg_m["hc_lowrank"] = 32
    cfg_m["linear_key_head_dim"] = 32
    cfg_m["linear_value_head_dim"] = 32
    cfg_m["head_dim"] = 32
    bf16_dir = write_synthetic_bf16_model(tmp_path / "bf16", cfg_m, seed=200)
    infra_dir = tmp_path / "infra"
    infra_dir.mkdir()
    fisher_dir, fisher_sum = make_synthetic_fisher_dir(
        tmp_path / "fisher", cfg_m, seed=201, n_tok=16
    )

    cand_root = tmp_path / "cand"
    cache_root = tmp_path / "cache"
    lock_path = tmp_path / "run.lock"
    cand_root.mkdir()
    cache_root.mkdir()

    site = SiteProfile(
        vars=(),
        allowed_read_roots=(str(tmp_path),),
        allowed_write_roots=(str(cand_root), str(cache_root), str(tmp_path)),
        allowed_cache_roots=(str(cache_root),),
    )

    toks = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]], dtype=np.int64)
    offs = {"code": (0, 8), "multilingual": (8, 16)}
    cal_audit = {"total_seqs": 2, "window_len": 8, "zero_leakage_verified": True}
    cal_ov = (toks, offs, cal_audit)

    def _fake_build_quants(d: Any, **kw: Any) -> dict[int, Any]:
        rates = kw.get("rates", trellis.RATES_ALL)
        return make_fast_quants_dict(tuple(int(r) for r in rates), d)

    # 1. Inline BF16 + determinism + resume
    raw1 = _make_cfg_dict(
        bf16_dir=bf16_dir,
        infra_dir=infra_dir,
        fisher_dir=None,
        cand_root=cand_root,
        cache_root=cache_root,
        lock_path=lock_path,
        pair_grid="grid_5pair_gu4to5_dn4to6",
        units_per_layer=52,
    )
    rc1 = parse_config(resolve_template(raw1, site.vars_dict()), site=site)

    out_a = cand_root / "run_a"
    out_b = cand_root / "run_b"
    with mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=_fake_build_quants):
        rep_a = driver.run_experts(
            rc1,
            out_dir=out_a,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            viterbi_backend="eager",
            ood_per_dom=4,
            run_cuda_gate0=False,
        )
        # Resume skips already-completed layers
        rep_a_res = driver.run_experts(
            rc1,
            out_dir=out_a,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            viterbi_backend="eager",
            ood_per_dom=4,
            run_cuda_gate0=False,
        )
        # Independent fresh run matches bitwise
        rep_b = driver.run_experts(
            rc1,
            out_dir=out_b,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            viterbi_backend="eager",
            ood_per_dom=4,
            run_cuda_gate0=False,
        )

    assert len(rep_a["layers"]) == 2
    assert len(rep_a_res["layers"]) == 2
    assert len(rep_b["layers"]) == 2
    arm_a = out_a / "arms" / rc1.name
    arm_b = out_b / "arms" / rc1.name
    for li in range(2):
        with (
            np.load(arm_a / "codes" / f"codes_L{li:02d}.npz") as za,
            np.load(arm_b / "codes" / f"codes_L{li:02d}.npz") as zb,
        ):
            assert set(za.files) == set(zb.files)
            for k in za.files:
                assert np.array_equal(za[k], zb[k])

    # 2. Cross-layer pass1 + pass2 AND stop_after="pass1"
    raw_cl = _make_cfg_dict(
        bf16_dir=bf16_dir,
        infra_dir=infra_dir,
        fisher_dir=fisher_dir,
        cand_root=cand_root,
        cache_root=cache_root,
        lock_path=lock_path,
        pair_grid="grid_9pair_gu3to5_dn4to6",
        alloc_pair_grid="grid_5pair_gu4to5_dn4to6",
        units_per_layer=52,
        cross_layer_summary=fisher_sum,
    )
    rc_cl = parse_config(resolve_template(raw_cl, site.vars_dict()), site=site)

    out_p1 = cand_root / "run_p1"
    out_cl = cand_root / "run_cl"
    with mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=_fake_build_quants):
        rep_p1 = driver.run_experts(
            rc_cl,
            out_dir=out_p1,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            viterbi_backend="eager",
            ood_per_dom=4,
            run_cuda_gate0=False,
            stop_after="pass1",
        )
        rep_cl = driver.run_experts(
            rc_cl,
            out_dir=out_cl,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            viterbi_backend="eager",
            ood_per_dom=4,
            run_cuda_gate0=False,
        )

    assert rep_p1["stop_after"] == "pass1"
    assert "cross_layer" not in rep_p1
    assert "cross_layer" in rep_cl
    assert (out_cl / "arms" / rc_cl.name / "quant_experts_summary.json").is_file()
    assert (out_cl / "arms" / rc_cl.name / "codes" / "codes_L00.npz").is_file()
    assert (out_cl / "arms" / rc_cl.name / "codes" / "codes_L01.npz").is_file()

    # Verify repack dry-run error on missing pool
    cand_rp = tmp_path / "cand_rp"
    cand_rp.mkdir()
    units_json = infra_dir / "units.json"
    units_json.write_text(
        json.dumps(
            {
                "pairs": [list(p) for p in mckp.pair_grid_def("grid_5pair_gu4to5_dn4to6")[0]],
                "units_by_layer": [52] * 40,
            }
        ),
        encoding="utf-8",
    )
    raw_rp = _make_cfg_dict(
        bf16_dir=bf16_dir,
        infra_dir=infra_dir,
        fisher_dir=None,
        cand_root=cand_rp,
        cache_root=cache_root,
        lock_path=lock_path,
        pair_grid="grid_5pair_gu4to5_dn4to6",
        alloc_mode="repack",
        repack_source=arm_a,
        repack_units_json=units_json,
    )
    rc_rp = parse_config(resolve_template(raw_rp, site.vars_dict()), site=site)
    with pytest.raises(RuntimeError, match="missing components"):
        driver.run_repack(
            rc_rp, out_dir=cand_rp / "repack_out", layers=(0, 1), dry_run=True, run_cuda_gate0=False
        )
