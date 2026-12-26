"""2-layer CPU torch tests for Gate 2B streaming `probe_mode='two_point'` in `driver.run_experts`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from _synth_experts_world import (
    build_experts_2layer_world,
    build_fast_w15_quants,
    make_experts_recipe,
)

from erallm_quant import capture, config, driver, experts, mckp, trellis
from erallm_quant.mckp.two_point import _choices_digest

pytestmark = pytest.mark.torch


def _make_v3_two_point_cfg(
    world: dict[str, Any],
    root: Path,
    *,
    name: str,
    units_per_layer: int = 76,
    pair_grid: str = config.GRID_17PAIR_GU2TO5_DN2TO6,
    alloc_pair_grid: str | None = None,
    probe_mode: str = "two_point",
    probe_tail_frac: float | None = 0.25,
    cold_min_bits: int | None = 0,
    cost_mode: str = "rob_only",
    envelope: Any = "none",
    polish_scales: bool = False,
) -> config.RecipeConfig:
    alloc_dict: dict[str, Any] = {
        "mode": "inline",
        "cost": {"cost_mode": cost_mode},
        "envelope": envelope,
    }
    if alloc_pair_grid is not None:
        alloc_dict["pair_grid"] = alloc_pair_grid
    base = make_experts_recipe(
        world,
        root,
        name=name,
        pair_grid=pair_grid,
        units_per_layer=units_per_layer,
        allocation=alloc_dict,
        yaqa_fisher=False,
        safe_yaqa=False,
        polish_scales=polish_scales,
        h_in_mode="shg",
        device="cpu",
    )
    d = base.to_dict()
    d["schema_version"] = config.PLANNER_SCHEMA_VERSION
    d["n_layers"] = 2
    d["experts"]["units_per_layer"] = None
    d["experts"]["units_by_layer"] = [int(units_per_layer), int(units_per_layer)]
    d["experts"]["probe_mode"] = probe_mode
    if probe_tail_frac is not None:
        d["experts"]["probe_tail_frac"] = probe_tail_frac
    if cold_min_bits is not None:
        d["experts"]["cold_min_bits"] = cold_min_bits
    d["dense"]["norm_convention"] = "zero_centred"
    d["dense"]["bf16_prefix_layers"] = 0
    d["dense"]["ple_arm"] = "ple4_all"
    d["dense"]["trunk_codecs"] = ["affine", "affine"]
    d["dense"]["lm_head_codec"] = "affine"
    d["dense"]["embed_bits"] = 8
    d["planner"] = {
        "plan_sha256": "a" * 64,
        "provenance_kind": "streaming",
        "provenance_sha256": "b" * 64,
        "bank_sha256": None,
        "units_by_layer": [int(units_per_layer), int(units_per_layer)],
        "trunk_codecs": ["affine", "affine"],
        "aux_codecs": None,
        "lm_head_codec": "affine",
        "embed_codec": "affine",
        "embed_bits": 8,
        "embed_group_size": 64,
        "ple_bits": 4,
        "budget_caps": {"disk_budget_bytes": 1000000000},
        "kappa": {},
        "rho": 0.0,
    }
    site = config.SiteProfile(
        name="two-point-torch-local",
        vars=(),
        allowed_read_roots=base.site_allowed_read_roots,
        allowed_write_roots=base.site_allowed_write_roots,
        allowed_cache_roots=base.site_allowed_cache_roots,
        allowed_lock_paths=base.site_allowed_lock_paths,
        forbidden_write_roots=base.site_forbidden_write_roots,
    )
    return config.parse_config(d, site=site)


def _unpack_codes_per_expert(codes_npz: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with np.load(codes_npz, allow_pickle=False) as cz:
        for gi in range(int(cz["n_groups"])):
            exs = np.asarray(cz[f"g{gi}__experts"], dtype=np.int64).tolist()
            k_gu = int(cz[f"g{gi}__k_gu"])
            k_d = int(cz[f"g{gi}__k_d"])
            for pos, e_idx in enumerate(exs):
                rec: dict[str, Any] = {"k_gu": k_gu, "k_d": k_d}
                for nm in ("g", "u", "d"):
                    for part in ("words", "suh", "svh"):
                        rec[f"{nm}_{part}"] = np.asarray(cz[f"g{gi}__{nm}_{part}"][pos]).tobytes()
                out[int(e_idx)] = rec
    return out


def test_two_point_streaming_savings_bit_exact_parity_and_resume(tmp_path: Path) -> None:
    """Two-point driver encodes fewer matrices than full grid, matches full grid bit-for-bit, and resumes cleanly."""
    world = build_experts_2layer_world(tmp_path, seed=20261601)
    cal_ov = (world["seqs"], world["offs"], world["cal_audit"])

    # 8 experts, U=76 -> b = 76 // 24 = 3; 17-pair grid has 4 gu rates (8 mats) + 5 dn rates (5 mats) = 13 mats/exp.
    cfg_tp = _make_v3_two_point_cfg(
        world, tmp_path, name="tp_stream", units_per_layer=76, probe_tail_frac=0.25, cold_min_bits=0
    )
    out_tp = Path(cfg_tp.launch.candidate_root) / "tp_stream"
    out_ref = Path(cfg_tp.launch.candidate_root) / "tp_ref_grid"

    # Patch slope bounds wide enough for synthetic tiny 128x128 fast-quantizer tiles so no accidental fallback.
    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
        ),
        mock.patch.object(mckp, "SLOPE_FALLBACK_LO", 0.1),
        mock.patch.object(mckp, "SLOPE_FALLBACK_HI", 100.0),
    ):
        res1 = driver.run_experts(
            cfg_tp,
            out_dir=out_tp,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
        arm_dir_tp = out_tp / "arms" / str(cfg_tp.name)
        for lk in ("L00", "L01"):
            ls = res1["layers"][lk]
            assert ls["resumed"] is False
            assert ls["used_units"] == 76 and ls["n_groups"] <= 8
            rcpt = ls["two_point_receipt"]
            assert rcpt["fallback_triggered"] is False
            assert rcpt["zero_probe"] is False
            assert rcpt["cold_min_bits"] == 0
            assert rcpt["encoded_mats"] < rcpt["full_grid_mats"]
            mark = json.loads(
                (arm_dir_tp / "marks" / f"done_{lk}.json").read_text(encoding="utf-8")
            )
            assert mark["decode_roundtrip_0ulp"] is True
            assert mark["probe_mode"] == "two_point"
            with np.load(
                arm_dir_tp / "mckp_costs" / f"mckp_costs_{lk}.npz", allow_pickle=False
            ) as cz:
                assert str(cz["probe_mode"]) == "two_point"
                assert bool(cz["fallback_triggered"]) is False
                assert cz["probe_e_in"].shape == (8, 2)
                assert cz["cost_matrix"].shape == (8, 17)

        # Bit-for-bit identity against full-grid quantize_layer_experts_wave3 with ref_k_gu=3 (b=3).
        orig_quant = experts.quantize_layer_experts_wave3
        captured_ref: dict[int, dict[str, Any]] = {}

        def _cap_ref(l_idx: int, *args: Any, **kwargs: Any) -> dict[str, Any]:
            kwargs["ref_k_gu"] = 3
            r = orig_quant(l_idx, *args, **kwargs)
            captured_ref[int(l_idx)] = r
            return r

        cfg_grid = _make_v3_two_point_cfg(
            world,
            tmp_path,
            name="tp_ref_grid",
            units_per_layer=76,
            probe_mode="grid",
            probe_tail_frac=None,
            cold_min_bits=None,
        )
        with mock.patch.object(experts, "quantize_layer_experts_wave3", side_effect=_cap_ref):
            driver.run_experts(
                cfg_grid,
                out_dir=out_ref,
                calib_override=cal_ov,
                validate_35b_geometry=False,
                run_cuda_gate0=False,
            )

        for l_idx in (0, 1):
            unpacked = _unpack_codes_per_expert(arm_dir_tp / "codes" / f"codes_L{l_idx:02d}.npz")
            ref_q = captured_ref[l_idx]
            for e_idx, rec in unpacked.items():
                kg, kd = rec["k_gu"], rec["k_d"]
                for nm, k in (("g", kg), ("u", kg), ("d", kd)):
                    assert rec[f"{nm}_words"] == ref_q["words_l"][(nm, k)][e_idx].tobytes()
                    assert rec[f"{nm}_suh"] == ref_q["suh_store"][(nm, k)][e_idx].tobytes()
                    assert rec[f"{nm}_svh"] == ref_q["svh_store"][(nm, k)][e_idx].tobytes()

        # Identical re-run resumes cleanly without recomputing and preserves two_point_receipt.
        res2 = driver.run_experts(
            cfg_tp,
            out_dir=out_tp,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
        assert res2["layers"]["L00"]["resumed"] is True
        assert res2["layers"]["L01"]["resumed"] is True
        assert (
            res2["layers"]["L00"]["two_point_receipt"] == res1["layers"]["L00"]["two_point_receipt"]
        )
        assert (
            res2["layers"]["L01"]["two_point_receipt"] == res1["layers"]["L01"]["two_point_receipt"]
        )

        # Bumping TWO_POINT_ALGO_VERSION invalidates stale two-point caches and recomputes.
        with mock.patch("erallm_quant.driver.experts_layer.TWO_POINT_ALGO_VERSION", 99):
            res_bump = driver.run_experts(
                cfg_tp,
                out_dir=out_tp,
                layers=[0],
                calib_override=cal_ov,
                validate_35b_geometry=False,
                run_cuda_gate0=False,
            )
        assert res_bump["layers"]["L00"]["resumed"] is False
        assert (
            res_bump["layers"]["L00"]["resume_fingerprint"]
            != res1["layers"]["L00"]["resume_fingerprint"]
        )

        # Changing cold_min_bits invalidates resume fingerprints and re-runs cleanly.
        cfg_tp_c3 = _make_v3_two_point_cfg(
            world,
            tmp_path,
            name="tp_stream",
            units_per_layer=76,
            probe_tail_frac=0.25,
            cold_min_bits=3,
        )
        res3 = driver.run_experts(
            cfg_tp_c3,
            out_dir=out_tp,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
        assert res3["layers"]["L00"]["resumed"] is False
        assert res3["layers"]["L00"]["two_point_receipt"]["cold_min_bits"] == 3


def test_two_point_zero_probe_fallback_and_fail_closed_guards(tmp_path: Path) -> None:
    """Zero-probe b==6 fast path, slope-guard full-grid fallback, and fail-closed config guards."""
    world = build_experts_2layer_world(tmp_path, seed=20261602)
    cal_ov = (world["seqs"], world["offs"], world["cal_audit"])

    # 1. b == 6 zero-probe fast path (U = 18 * 8 = 144 on 9-pair [4..6]x[4..6]).
    cfg_b6 = _make_v3_two_point_cfg(
        world,
        tmp_path,
        name="tp_b6",
        units_per_layer=144,
        pair_grid=config.GRID_9PAIR_GU4TO6_DN4TO6,
    )
    out_b6 = Path(cfg_b6.launch.candidate_root) / "tp_b6"
    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
        ),
    ):
        res_b6 = driver.run_experts(
            cfg_b6,
            out_dir=out_b6,
            layers=[0],
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    rcpt_b6 = res_b6["layers"]["L00"]["two_point_receipt"]
    assert rcpt_b6["zero_probe"] is True and rcpt_b6["fallback_triggered"] is False
    assert rcpt_b6["encoded_mats"] == 3 * 8

    # 2. Forced slope-guard fallback with cold_min_bits=3 preserves cold guard and updates receipt.
    cfg_fb = _make_v3_two_point_cfg(
        world,
        tmp_path,
        name="tp_fb",
        units_per_layer=76,
        cold_min_bits=3,
        polish_scales=True,
    )
    out_fb = Path(cfg_fb.launch.candidate_root) / "tp_fb"
    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
        ),
        mock.patch.object(mckp, "SLOPE_FALLBACK_LO", 99.0),
        mock.patch.object(mckp, "SLOPE_FALLBACK_HI", 100.0),
    ):
        res_fb = driver.run_experts(
            cfg_fb,
            out_dir=out_fb,
            layers=[0],
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    rcpt_fb = res_fb["layers"]["L00"]["two_point_receipt"]
    assert rcpt_fb["fallback_triggered"] is True
    assert rcpt_fb["fallback_reason"] is not None
    assert rcpt_fb["encoded_mats"] == rcpt_fb["full_grid_mats"]
    assert rcpt_fb["cold_guard_dropped"] is False
    assert "rejected_two_point_choices_sha256" in rcpt_fb
    assert res_fb["layers"]["L00"]["used_units"] == 76
    arm_dir_fb = out_fb / "arms" / str(cfg_fb.name)
    unpacked_fb = _unpack_codes_per_expert(arm_dir_fb / "codes" / "codes_L00.npz")
    actual_fb_choices = [(unpacked_fb[e]["k_gu"], unpacked_fb[e]["k_d"]) for e in range(8)]
    assert all(min(kg, kd) >= 3 for kg, kd in actual_fb_choices)
    assert rcpt_fb["choices_sha256"] == _choices_digest(actual_fb_choices)
    assert rcpt_fb["n_groups"] == len(set(actual_fb_choices))
    mark_fb = json.loads((arm_dir_fb / "marks" / "done_L00.json").read_text(encoding="utf-8"))
    assert mark_fb["wave3_diag"]["two_point_subcalls"] >= 2
    assert mark_fb["wave3_diag"]["polish_total"]["g"] > 8
    with np.load(arm_dir_fb / "mckp_costs" / "mckp_costs_L00.npz", allow_pickle=False) as cz_fb:
        assert bool(cz_fb["fallback_triggered"]) is True
        assert cz_fb["e_in"].shape == (8, 17) and cz_fb["e_ood"].shape == (8, 17)

    # 2b. Narrowed allocation.pair_grid is respected on both normal and fallback paths.
    sub_pairs, _, _ = mckp.pair_grid_def(config.GRID_9PAIR_GU2TO4_DN2TO4)
    sub_pair_set = set(sub_pairs)
    for tag, lo, hi in (("norm", 0.1, 100.0), ("fb", 99.0, 100.0)):
        cfg_sub = _make_v3_two_point_cfg(
            world,
            tmp_path,
            name=f"tp_sub_{tag}",
            units_per_layer=76,
            pair_grid=config.GRID_17PAIR_GU2TO5_DN2TO6,
            alloc_pair_grid=config.GRID_9PAIR_GU2TO4_DN2TO4,
            cold_min_bits=0,
        )
        out_sub = Path(cfg_sub.launch.candidate_root) / f"tp_sub_{tag}"
        with (
            mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
            mock.patch.object(
                capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
            ),
            mock.patch.object(mckp, "SLOPE_FALLBACK_LO", lo),
            mock.patch.object(mckp, "SLOPE_FALLBACK_HI", hi),
        ):
            res_sub = driver.run_experts(
                cfg_sub,
                out_dir=out_sub,
                layers=[0],
                calib_override=cal_ov,
                validate_35b_geometry=False,
                run_cuda_gate0=False,
            )
        rcpt_sub = res_sub["layers"]["L00"]["two_point_receipt"]
        assert rcpt_sub["pool_name"] == config.GRID_9PAIR_GU2TO4_DN2TO4
        assert rcpt_sub["full_grid_mats"] == 8 * (2 * 3 + 3)
        unpacked_sub = _unpack_codes_per_expert(
            out_sub / "arms" / f"tp_sub_{tag}" / "codes" / "codes_L00.npz"
        )
        assert all((r["k_gu"], r["k_d"]) in sub_pair_set for r in unpacked_sub.values())

    # 3. Fail-closed guards before GPU work.
    with pytest.raises(ValueError, match="save_pool"):
        driver.run_experts(
            cfg_fb,
            out_dir=out_fb,
            save_pool=True,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    with pytest.raises(ValueError, match="stop_after"):
        driver.run_experts(
            cfg_fb,
            out_dir=out_fb,
            stop_after="pass1",
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    cfg_orig = _make_v3_two_point_cfg(
        world, tmp_path, name="tp_bad_cost", units_per_layer=76, cost_mode="orig"
    )
    with pytest.raises(ValueError, match="rob_only"):
        driver.run_experts(
            cfg_orig,
            out_dir=out_fb,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    cfg_narrow = _make_v3_two_point_cfg(
        world,
        tmp_path,
        name="tp_bad_grid_range",
        units_per_layer=76,
        pair_grid=config.GRID_9PAIR_GU4TO6_DN4TO6,
    )
    with pytest.raises(ValueError, match="outside feasible range"):
        driver.run_experts(
            cfg_narrow,
            out_dir=out_fb,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    # U=84 is in [80, 128] for GRID_9PAIR_GU3TO5_DN4TO6, but b=3 requires (3, 3) which is absent.
    cfg_miss_probe = _make_v3_two_point_cfg(
        world,
        tmp_path,
        name="tp_bad_grid_probe",
        units_per_layer=84,
        pair_grid=config.GRID_9PAIR_GU3TO5_DN4TO6,
    )
    with pytest.raises(ValueError, match="missing required two_point probe pair"):
        driver.run_experts(
            cfg_miss_probe,
            out_dir=out_fb,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )


def test_wave3_disjoint_subset_fails_closed_and_subset_diag_denominator(tmp_path: Path) -> None:
    """Disjoint GU/DN subsets fail closed on uninitialized gu_mm; subset diag averages over active experts."""
    from erallm_quant._deps import require_torch

    torch = require_torch()

    world = build_experts_2layer_world(tmp_path, seed=20261603)
    dev = torch.device("cpu")
    quants = build_fast_w15_quants(dev, rates=(3, 4))
    raw_cfg = json.loads((world["bf16_dir"] / "config.json").read_text(encoding="utf-8"))
    model_cfg = raw_cfg["text_config"]
    with capture.open_bf16_reader(world["bf16_dir"], allowed_read_roots=(tmp_path,)) as bf_r:
        lw = capture.load_layer_to_device(bf_r, 0, model_cfg, torch, dev)
        h0 = capture.embed_tokens_u16(
            bf_r,
            world["seqs"],
            hc_count=int(model_cfg["hc_count"]),
        )
        moe, _ = capture.capture_layer_moe_inputs(
            0, h0, None, lw, model_cfg, torch, dev, mb=4, delta=True, use_triton=False
        )

    gu_mm: dict[int, np.ndarray] = {}
    dn_mm: dict[int, np.ndarray] = {}
    r1 = experts.quantize_layer_experts_wave3(
        0,
        lw["W_gu"],
        lw["W_dn"],
        moe.x_moe,
        moe.r_idx,
        moe.r_w,
        (3,),
        (),
        quants,
        dev,
        h_in_mode="shg",
        polish_scales=False,
        expert_indices=[0, 1],
        gu_mm=gu_mm,
        dn_mm=dn_mm,
    )
    assert r1["diag"]["cs_mean_pred_ratio_vs_rms"] == {"g": 1.0, "u": 1.0, "d": 1.0}

    # Expert 2 has never had GU quantized at ref_k_gu=3; chained DN must fail closed on qNaN sentinel.
    with pytest.raises(ValueError, match="non-finite/uninitialized"):
        experts.quantize_layer_experts_wave3(
            0,
            lw["W_gu"],
            lw["W_dn"],
            moe.x_moe,
            moe.r_idx,
            moe.r_w,
            (),
            (4,),
            quants,
            dev,
            h_in_mode="shg",
            polish_scales=False,
            chain_quant_gu_to_dn=True,
            expert_indices=[2, 3],
            ref_k_gu=3,
            gu_mm=gu_mm,
            dn_mm=dn_mm,
        )


def test_plan_streaming_v3_recipe_runs_end_to_end_in_driver(tmp_path: Path) -> None:
    """Recipe materialized by `plan_streaming` with custom `units_by_layer` runs through `driver.run_experts`."""
    from erallm_quant.planner import ModelInventory, plan_streaming

    world = build_experts_2layer_world(tmp_path, seed=20261609)
    cal_ov = (world["seqs"], world["offs"], world["cal_audit"])
    # `build_experts_2layer_world` omits `lm_head.weight` (experts-only fixture);
    # mark `tie_word_embeddings=True` so `ModelInventory.from_model_dir` validates the directory.
    cfg_path = world["bf16_dir"] / "config.json"
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_doc["text_config"]["tie_word_embeddings"] = True
    cfg_path.write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
    inv = ModelInventory.from_model_dir(world["bf16_dir"])
    base_plan = plan_streaming(inv, "7.0", probe_mode="two_point")
    assert base_plan.budget.units_by_layer is not None
    total_units = sum(base_plan.budget.units_by_layer)
    custom_units = (total_units // 2 - 2, total_units - (total_units // 2 - 2))
    sp = plan_streaming(
        inv,
        "7.0",
        probe_mode="two_point",
        probe_tail_frac=0.25,
        cold_min_bits=0,
        units_by_layer=custom_units,
        pair_grid=config.GRID_17PAIR_GU2TO5_DN2TO6,
    )
    ref_cfg = make_experts_recipe(world, tmp_path, name="tp_planned_e2e_ref")
    ref_d = ref_cfg.to_dict()
    raw = sp.to_recipe_dict(
        name="tp_planned_e2e",
        bf16_dir=str(world["bf16_dir"]),
        expert_calib_bundle=ref_d["calib"].get("expert_calib_bundle"),
        dense_calib_bundle=ref_d["calib"].get("dense_calib_bundle"),
        public_kld_npz=ref_d["calib"].get("public_kld_npz"),
        base_ckpt=ref_d["experts"].get("base_ckpt"),
    )
    raw["device"] = "cpu"
    raw["impl"] = "ref"
    raw["infra_dir"] = ref_d["infra_dir"]
    raw["experts"]["h_in_mode"] = "shg"
    raw["experts"]["polish_scales"] = False
    raw["dense"]["stage_a_dir"] = ref_d["dense"]["stage_a_dir"]
    raw["launch"] = dict(ref_d["launch"])
    site = config.SiteProfile(
        name="two-point-torch-local",
        vars=(),
        allowed_read_roots=ref_cfg.site_allowed_read_roots,
        allowed_write_roots=ref_cfg.site_allowed_write_roots,
        allowed_cache_roots=ref_cfg.site_allowed_cache_roots,
        allowed_lock_paths=ref_cfg.site_allowed_lock_paths,
        forbidden_write_roots=ref_cfg.site_forbidden_write_roots,
    )
    cfg = config.parse_config(raw, site=site)
    out_dir = Path(cfg.launch.candidate_root) / "tp_planned_e2e"

    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw_c: raw_c["text_config"]
        ),
    ):
        res = driver.run_experts(
            cfg,
            out_dir=out_dir,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            run_cuda_gate0=False,
        )
    assert res["layers"]["L00"]["used_units"] == custom_units[0]
    assert res["layers"]["L01"]["used_units"] == custom_units[1]
    assert res["layers"]["L00"]["two_point_receipt"]["cold_min_bits"] == 0
    assert res["layers"]["L01"]["two_point_receipt"]["cold_min_bits"] == 0
