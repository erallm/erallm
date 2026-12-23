"""0-GPU Gate 2 PR 2A tests: 2-point MCKP allocator, header-only inventory, exact budget resolver, and plan-model CLI."""

from __future__ import annotations

import copy
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from _gate2a_fixtures import (
    FIXTURES_DIR,
    build_dense_specs,
    build_full_qwen4_header_dir,
    build_synthetic_qwen4_dir,
    expand_qwen4_fixture,
    expand_qwen4_specs,
    make_site,
    write_header_only_safetensors,
)

from erallm_quant import cli, mckp
from erallm_quant.capture import io as capture_io
from erallm_quant.config import (
    GRID_9PAIR_GU4TO6_DN4TO6,
    GRID_17PAIR_GU2TO5_DN2TO6,
    PAIR_GRID_PAIRS,
    PLANNER_SCHEMA_VERSION,
    PRESETS_DIR,
    SiteProfile,
    load_config,
    parse_config,
)
from erallm_quant.planner import (
    BudgetInfeasibleError,
    ModelInventory,
    experts_layer_bytes,
    mtp_experts_bytes,
    parse_target_bpw,
    plan_streaming,
    ple_bytes,
    resolve_budget,
)
from erallm_quant.policy import UNIFIED_POLICY_TABLE, build_unified_recipe_dict, resolve_recipe


def test_inventory_model_classes_and_fail_closed_guards(tmp_path: Path) -> None:
    """Inventory reads safetensors headers only, classifies classes, handles ties, and fails closed."""
    # 2-layer hidden=256 synthetic Qwen4 dir fails capture.geometry topology check -> executable=False.
    q4_dir = build_synthetic_qwen4_dir(tmp_path / "q4_mini")
    inv_q4 = ModelInventory.from_model_dir(q4_dir)
    assert inv_q4.architecture == "qwen4_moe"
    assert inv_q4.executable is False
    assert inv_q4.executable_reason is not None and "topology" in inv_q4.executable_reason
    assert inv_q4.has_experts and inv_q4.has_ple and inv_q4.has_aux
    assert inv_q4.asset_bytes > 0
    assert len(inv_q4.inventory_sha256) == 64

    # Full 40-layer Qwen4-35B-A3B header-only dir passes validate_text_config -> executable=True.
    full_q4_dir = build_full_qwen4_header_dir(tmp_path / "q4_full")
    inv_full = ModelInventory.from_model_dir(full_q4_dir)
    assert inv_full.architecture == "qwen4_moe"
    assert inv_full.executable is True
    assert inv_full.executable_reason is None

    # Single-file safetensors MoE-only (OLMoE-style per-expert 2D tensors, no PLE).
    olmoe_dir = tmp_path / "olmoe_mini"
    olmoe_dir.mkdir()
    olmoe_cfg = {
        "model_type": "olmoe",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "tie_word_embeddings": False,
    }
    (olmoe_dir / "config.json").write_text(json.dumps(olmoe_cfg), encoding="utf-8")
    olmoe_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((2048, 512), "BF16"),
        "model.norm.weight": ((512,), "BF16"),
        "lm_head.weight": ((2048, 512), "BF16"),
    }
    for l_idx in range(4):
        p = f"model.layers.{l_idx}."
        olmoe_specs[f"{p}input_layernorm.weight"] = ((512,), "BF16")
        olmoe_specs[f"{p}post_attention_layernorm.weight"] = ((512,), "BF16")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            olmoe_specs[f"{p}self_attn.{proj}.weight"] = ((512, 512), "BF16")
        olmoe_specs[f"{p}mlp.gate.weight"] = ((16, 512), "BF16")
        for e in range(16):
            olmoe_specs[f"{p}mlp.experts.{e}.gate_proj.weight"] = ((256, 512), "BF16")
            olmoe_specs[f"{p}mlp.experts.{e}.up_proj.weight"] = ((256, 512), "BF16")
            olmoe_specs[f"{p}mlp.experts.{e}.down_proj.weight"] = ((512, 256), "BF16")
    write_header_only_safetensors(olmoe_dir / "model.safetensors", olmoe_specs)
    inv_olmoe = ModelInventory.from_model_dir(olmoe_dir)
    assert inv_olmoe.has_experts and not inv_olmoe.has_ple
    assert inv_olmoe.executable is False
    assert inv_olmoe.executable_reason is not None and "olmoe" in inv_olmoe.executable_reason

    hdr, _ = capture_io.read_safetensors_header(olmoe_dir / "model.safetensors")
    assert "model.embed_tokens.weight" in hdr

    # Tied embeddings counted once even when lm_head.weight is duplicated in safetensors headers.
    cfg_t1, specs_t1 = build_dense_specs(
        n_layers=2, hidden=256, kv_dim=128, ffn=512, vocab=1024, tied=True
    )
    cfg_t2, specs_t2 = build_dense_specs(
        n_layers=2,
        hidden=256,
        kv_dim=128,
        ffn=512,
        vocab=1024,
        tied=True,
        duplicate_tied_lm_head=True,
    )
    inv_t1 = ModelInventory.from_header_specs(cfg_t1, specs_t1)
    inv_t2 = ModelInventory.from_header_specs(cfg_t2, specs_t2)
    assert inv_t1.lm_head is None and inv_t2.lm_head is None
    assert inv_t1.total_params == inv_t2.total_params
    assert inv_t1.executable is False and "llama" in (inv_t1.executable_reason or "")

    # qwen4_exp is not supported by erallm_quant end-to-end capture/export -> executable=False.
    exp_cfg = {
        "model_type": "qwen4_exp",
        "num_hidden_layers": 1,
        "hidden_size": 256,
        "tie_word_embeddings": False,
    }
    exp_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((512, 256), "BF16"),
        "lm_head.weight": ((512, 256), "BF16"),
        "model.layers.0.self_attn.q_proj.weight": ((256, 256), "BF16"),
        "model.layers.0.mlp.experts.gate_up_proj": ((16, 256, 256), "BF16"),
        "model.layers.0.mlp.experts.down_proj": ((16, 256, 128), "BF16"),
    }
    inv_exp = ModelInventory.from_header_specs(exp_cfg, exp_specs)
    assert inv_exp.executable is False and "qwen4_exp" in (inv_exp.executable_reason or "")

    # Unknown weight tensor fails closed.
    bad_specs = dict(specs_t1)
    bad_specs["model.layers.0.mystery_projection.weight"] = ((256, 256), "BF16")
    with pytest.raises(ValueError, match="unclassified"):
        ModelInventory.from_header_specs(cfg_t1, bad_specs)


def test_resolver_moe_only_dense_demotions_and_heterogeneous() -> None:
    """Resolver covers MoE-only, dense untied/tied, non-128 demotions, non-128 expert rejection, and heterogeneous layers."""
    # 1. MoE without PLE (OLMoE-shaped: L=16, E=64, H=2048, I=1024, V=50304).
    olmoe_cfg = {
        "model_type": "olmoe",
        "num_hidden_layers": 16,
        "hidden_size": 2048,
        "tie_word_embeddings": False,
    }
    olmoe_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((50304, 2048), "BF16"),
        "model.norm.weight": ((2048,), "BF16"),
        "lm_head.weight": ((50304, 2048), "BF16"),
    }
    for l_idx in range(16):
        p = f"model.layers.{l_idx}."
        olmoe_specs[f"{p}input_layernorm.weight"] = ((2048,), "BF16")
        olmoe_specs[f"{p}post_attention_layernorm.weight"] = ((2048,), "BF16")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            olmoe_specs[f"{p}self_attn.{proj}.weight"] = ((2048, 2048), "BF16")
        olmoe_specs[f"{p}mlp.gate.weight"] = ((64, 2048), "BF16")
        olmoe_specs[f"{p}mlp.experts.gate_up_proj"] = ((64, 2048, 2048), "BF16")
        olmoe_specs[f"{p}mlp.experts.down_proj"] = ((64, 2048, 1024), "BF16")
    inv_olmoe = ModelInventory.from_header_specs(olmoe_cfg, olmoe_specs, model_id="olmoe-7b")
    res_ol = resolve_budget(inv_olmoe, "4.2")
    assert res_ol.ple_bits is None and res_ol.mtp_expert_k is None
    assert res_ol.units_by_layer is not None and len(res_ol.units_by_layer) == 16
    assert res_ol.achieved_bytes <= res_ol.disk_budget_bytes
    assert res_ol.target_bpw - res_ol.achieved_bpw <= Fraction(1, 20)

    # 2. Dense untied & tied (8B-shaped, L=32): floor near 6.17 bpw, outermost-inward affine8 upgrade.
    cfg_u, specs_u = build_dense_specs(tied=False)
    inv_du = ModelInventory.from_header_specs(cfg_u, specs_u, model_id="llama-8b-untied")
    with pytest.raises(BudgetInfeasibleError, match=r"feasible bpw range.*\[6\.1[67]"):
        resolve_budget(inv_du, "4.2")
    with pytest.raises(BudgetInfeasibleError, match="feasible bpw range"):
        resolve_budget(inv_du, "9.0")
    res_du_lo = resolve_budget(inv_du, "6.2")
    assert all(c == "trellis-w15" for c in res_du_lo.trunk_codecs)
    assert res_du_lo.lm_head_codec == "trellis-w15"
    res_du_mid = resolve_budget(inv_du, "7.0")
    assert res_du_mid.achieved_bytes <= res_du_mid.disk_budget_bytes
    assert res_du_mid.target_bpw - res_du_mid.achieved_bpw <= Fraction(1, 20)
    assert res_du_mid.trunk_codecs[0] == "affine" and res_du_mid.trunk_codecs[31] == "affine"
    assert res_du_mid.trunk_codecs[16] == "trellis-w15"

    cfg_t, specs_t = build_dense_specs(tied=True)
    inv_dt = ModelInventory.from_header_specs(cfg_t, specs_t, model_id="llama-8b-tied")
    res_dt = resolve_budget(inv_dt, "7.0")
    assert res_dt.lm_head_codec is None
    assert res_dt.embed_codec == "affine" and res_dt.embed_bits == 8
    assert res_dt.trunk_codecs[0] == "affine" and res_dt.trunk_codecs[31] == "affine"
    assert res_dt.trunk_codecs[15] == "trellis-w15"
    with pytest.raises(BudgetInfeasibleError, match="feasible bpw range"):
        resolve_budget(inv_dt, "6.1")

    # 3. Non-128 dense demotions: in%64==0 -> affine, in%64!=0 -> raw.
    cfg_d64, specs_d64 = build_dense_specs(
        n_layers=4,
        hidden=256,
        kv_dim=128,
        ffn=512,
        vocab=1024,
        tied=True,
        bad_trunk_layer=1,
        bad_trunk_in_dim=192,
    )
    inv_d64 = ModelInventory.from_header_specs(cfg_d64, specs_d64)
    with pytest.raises(BudgetInfeasibleError) as exc_d64:
        resolve_budget(inv_d64, "1.0")
    m64_lo = float(str(exc_d64.value).split("[")[1].split(",")[0])
    res_d64 = resolve_budget(inv_d64, Fraction(int(m64_lo * 100) + 2, 100))
    assert res_d64.trunk_codecs[1] == "affine"
    assert any(
        d["site"] == "trunk_l.1" and d["actual"] == "affine" for d in res_d64.codec_demotions
    )

    cfg_d48, specs_d48 = build_dense_specs(
        n_layers=4,
        hidden=256,
        kv_dim=128,
        ffn=512,
        vocab=1024,
        tied=True,
        bad_trunk_layer=2,
        bad_trunk_in_dim=150,
    )
    inv_d48 = ModelInventory.from_header_specs(cfg_d48, specs_d48)
    with pytest.raises(BudgetInfeasibleError) as exc_info:
        resolve_budget(inv_d48, "1.0")
    m_lo = float(str(exc_info.value).split("[")[1].split(",")[0])
    res_d48_ok = resolve_budget(inv_d48, Fraction(int(m_lo * 100) + 2, 100))
    assert res_d48_ok.trunk_codecs[2] == "raw"
    assert any(
        d["site"] == "trunk_l.2" and d["actual"] == "raw" for d in res_d48_ok.codec_demotions
    )

    # 4. Non-128 expert matrices fail closed with ValueError.
    bad_exp_cfg = {
        "model_type": "qwen4_moe",
        "num_hidden_layers": 1,
        "hidden_size": 256,
        "tie_word_embeddings": False,
    }
    bad_exp_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((512, 256), "BF16"),
        "lm_head.weight": ((512, 256), "BF16"),
        "model.layers.0.self_attn.q_proj.weight": ((256, 256), "BF16"),
        "model.layers.0.mlp.experts.gate_up_proj": ((8, 384, 256), "BF16"),
        "model.layers.0.mlp.experts.down_proj": ((8, 256, 192), "BF16"),
    }
    inv_bad_exp = ModelInventory.from_header_specs(bad_exp_cfg, bad_exp_specs)
    assert inv_bad_exp.executable is False
    with pytest.raises(ValueError, match="not divisible by 128"):
        resolve_budget(inv_bad_exp, "4.0")

    # 5. Heterogeneous-layer MoE: varying E_l and intermediate_size across layers.
    het_cfg = {
        "model_type": "olmoe",
        "num_hidden_layers": 3,
        "hidden_size": 512,
        "tie_word_embeddings": False,
    }
    het_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((4096, 512), "BF16"),
        "lm_head.weight": ((4096, 512), "BF16"),
    }
    het_layers = [(16, 256), (32, 256), (32, 512)]
    for l_idx, (e_l, i_l) in enumerate(het_layers):
        p = f"model.layers.{l_idx}."
        het_specs[f"{p}self_attn.q_proj.weight"] = ((512, 512), "BF16")
        het_specs[f"{p}mlp.gate.weight"] = ((e_l, 512), "BF16")
        het_specs[f"{p}mlp.experts.gate_up_proj"] = ((e_l, 2 * i_l, 512), "BF16")
        het_specs[f"{p}mlp.experts.down_proj"] = ((e_l, 512, i_l), "BF16")
    inv_het = ModelInventory.from_header_specs(het_cfg, het_specs, model_id="het-moe")
    res_het = resolve_budget(inv_het, "4.0")
    assert res_het.units_by_layer is not None
    assert res_het.achieved_bytes <= res_het.disk_budget_bytes
    assert res_het.target_bpw - res_het.achieved_bpw <= Fraction(1, 20)
    for l_idx, (e_l, _i_l) in enumerate(het_layers):
        assert 6 * e_l <= res_het.units_by_layer[l_idx] <= 18 * e_l
    assert res_het.units_by_layer[1] > res_het.units_by_layer[0]


def test_qwen4_byte_model_within_1mb_and_001_bpw_sweep() -> None:
    """Qwen4 compact shape fixture matches published manifests within 1 MB and sweeps 2.96..6.27."""
    raw, inv = expand_qwen4_fixture()
    assert inv.total_params == int(raw["expected_total_params"])
    assert inv.executable is True and inv.ple is not None

    r33 = resolve_budget(inv, "3.3")
    bd = r33.byte_breakdown
    fixed_plus_lean_dense = bd["total"] - bd["experts"] - bd["mtp_experts"] - bd["ple"]
    for variant, ref in raw["published_reference_bytes"].items():
        pred = (
            fixed_plus_lean_dense
            + ple_bytes(inv.ple.total_rows, int(ref["ple_bits"]), head_dim=inv.ple.head_dim)
            + mtp_experts_bytes(int(ref["mtp_k"]), 256, 2048, 512)
            + 40 * experts_layer_bytes(int(ref["units_per_layer"]), 256, 2048, 512)
        )
        assert abs(pred - int(ref["total_bytes"])) < 1_000_000, f"{variant} diff >= 1 MB"

    expected_pts = {
        "3.3": (3, "lean", 3, (2376, 2377), GRID_17PAIR_GU2TO5_DN2TO6),
        "4.2": (4, "lean", 4, (3078, 3079), GRID_17PAIR_GU2TO5_DN2TO6),
        "5.1": (5, "rich", 4, (3620, 3621), GRID_17PAIR_GU2TO5_DN2TO6),
        "6.1": (6, "rich", 5, (4457, 4458), GRID_9PAIR_GU4TO6_DN4TO6),
    }
    for bpw_s, (exp_ple, exp_tier, exp_mtp, exp_u_rng, exp_grid) in expected_pts.items():
        res = resolve_budget(inv, bpw_s)
        assert res.ple_bits == exp_ple and res.tier == exp_tier and res.mtp_expert_k == exp_mtp
        assert res.units_by_layer is not None
        assert (min(res.units_by_layer), max(res.units_by_layer)) == exp_u_rng
        assert res.pair_grid == exp_grid

    assert parse_target_bpw("3.3") == parse_target_bpw(3.3) == Fraction(33, 10)

    prev_ple = 0
    for step in range(296, 628):
        target = Fraction(step, 100)
        res = resolve_budget(inv, target)
        assert res.achieved_bytes <= res.disk_budget_bytes
        assert res.achieved_bpw <= target
        assert target - res.achieved_bpw <= Fraction(1, 20)
        assert res.ple_bits is not None and res.ple_bits >= prev_ple
        prev_ple = res.ple_bits

    p1 = plan_streaming(inv, "4.2")
    p2 = plan_streaming(inv, Fraction(42, 10))
    assert p1.plan_sha256 == p2.plan_sha256 and p1.provenance_sha256 == p2.provenance_sha256

    for bad_bpw in ("2.95", "6.28"):
        with pytest.raises(BudgetInfeasibleError, match=r"feasible bpw range.*\[2\.95.*, 6\.27"):
            resolve_budget(inv, bad_bpw)


def test_two_point_writeback_tail_cold_guard_and_slope_monitoring() -> None:
    """2-point write-back + 2% tail <= 1.005 vs exact MCKP across 4-layer fixture, plus cold guard & b>=5/6."""
    pairs_hi, r_gu, r_dn = mckp.pair_grid_def(GRID_9PAIR_GU4TO6_DN4TO6)
    assert len(pairs_hi) == 9 and r_gu == (4, 5, 6) and r_dn == (4, 5, 6)
    assert PAIR_GRID_PAIRS[GRID_9PAIR_GU4TO6_DN4TO6] == pairs_hi

    data = json.loads((FIXTURES_DIR / "gate2_two_point_4layer.json").read_text(encoding="utf-8"))
    pairs_wide: tuple[tuple[int, int], ...] = tuple(
        (int(p[0]), int(p[1])) for p in data["pairs_wide"]
    )
    pairs_box: tuple[tuple[int, int], ...] = tuple(
        (int(p[0]), int(p[1])) for p in data["pairs_box"]
    )
    layers = data["layers"]

    e_in0 = np.asarray(layers["L00"]["e_in"], dtype=np.float64)
    e_ood0 = np.asarray(layers["L00"]["e_ood"], dtype=np.float64)
    cnt0 = np.asarray(layers["L00"]["counts"], dtype=np.float64)
    c_def, d_def = mckp.compute_robust_layer_costs(
        e_in0, e_ood0, 1.0, 1.0, cnt0, pairs_wide, pairs_wide, mode="rob_only"
    )
    c_r4, d_r4 = mckp.compute_robust_layer_costs(
        e_in0, e_ood0, 1.0, 1.0, cnt0, pairs_wide, pairs_wide, mode="rob_only", ref_pair=(4, 4)
    )
    assert d_def["ref_pair"] == [3, 3] and d_r4["ref_pair"] == [4, 4]
    assert not np.allclose(c_def, c_r4)

    for units in (2384, 3079):
        for lname in ("L00", "L19", "L31", "L33"):
            ei = np.asarray(layers[lname]["e_in"], dtype=np.float64)
            eo = np.asarray(layers[lname]["e_ood"], dtype=np.float64)
            cnt = np.asarray(layers[lname]["counts"], dtype=np.int64)
            b = units // (3 * ei.shape[0])
            c_true, _ = mckp.compute_robust_layer_costs(
                ei, eo, 1.0, 1.0, cnt, pairs_wide, pairs_wide, mode="rob_only", ref_pair=(b, b)
            )
            pidx = {p: j for j, p in enumerate(pairs_wide)}
            orc_ch, _, _ = mckp.enforce_max_groups_mckp(c_true, pairs_wide, units, max_groups=8)
            orc_obj = sum(float(c_true[e, pidx[ch]]) for e, ch in enumerate(orc_ch))

            res_ng = mckp.allocate_two_point(
                units, cnt, full_e_in=ei, full_e_ood=eo, full_pairs=pairs_wide, cold_min_bits=0
            )
            got_obj = sum(float(c_true[e, pidx[ch]]) for e, ch in enumerate(res_ng.choices))
            assert sum(2 * g + d for g, d in res_ng.choices) == units and res_ng.n_groups <= 8
            assert got_obj / orc_obj <= 1.005, f"{lname} U={units}: ratio={got_obj / orc_obj:.5f}"
            assert res_ng.measured_slope_median is not None
            assert 3.4 <= res_ng.measured_slope_median <= 4.6
            assert res_ng.receipt["measured_slope_median"] == res_ng.measured_slope_median

            forbid, is_cold = mckp.cold_mask(cnt, pairs_wide, cold_tok_thresh=8192, cold_min_bits=3)
            c_true_g = np.where(forbid, mckp.INFEASIBLE_COST, c_true)
            orc_g_ch, _, _ = mckp.enforce_max_groups_mckp(c_true_g, pairs_wide, units, max_groups=8)
            orc_g_obj = sum(float(c_true[e, pidx[ch]]) for e, ch in enumerate(orc_g_ch))

            res_g = mckp.allocate_two_point(
                units, cnt, full_e_in=ei, full_e_ood=eo, full_pairs=pairs_wide, cold_min_bits=3
            )
            assert res_g.cold_guard_dropped is False
            for e_idx in np.flatnonzero(is_cold):
                assert min(res_g.choices[int(e_idx)]) >= 3
            got_g_obj = sum(float(c_true[e, pidx[ch]]) for e, ch in enumerate(res_g.choices))
            assert got_g_obj / orc_g_obj <= 1.005

    # Streaming callback mode matches full-table mode bit-for-bit and only probes tail indices.
    ei33 = np.asarray(layers["L33"]["e_in"], dtype=np.float64)
    eo33 = np.asarray(layers["L33"]["e_ood"], dtype=np.float64)
    cnt33 = np.asarray(layers["L33"]["counts"], dtype=np.int64)
    pidx_w = {p: j for j, p in enumerate(pairs_wide)}
    probe_in = np.stack([ei33[:, pidx_w[(3, 3)]], ei33[:, pidx_w[(3, 4)]]], axis=1)
    probe_ood = np.stack([eo33[:, pidx_w[(3, 3)]], eo33[:, pidx_w[(3, 4)]]], axis=1)
    cb_calls: list[int] = []

    def _measure_tail(
        idx: np.ndarray, active_p: tuple[tuple[int, int], ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        assert active_p == pairs_wide
        cb_calls.append(int(idx.size))
        return ei33[idx], eo33[idx]

    res_full = mckp.allocate_two_point(
        2384, cnt33, full_e_in=ei33, full_e_ood=eo33, full_pairs=pairs_wide
    )
    res_cb = mckp.allocate_two_point(
        2384, cnt33, probe_e_in=probe_in, probe_e_ood=probe_ood, measure_tail_fn=_measure_tail
    )
    assert cb_calls == [len(res_full.tail_indices)]
    assert res_cb.choices_sha256 == res_full.choices_sha256 and res_cb.receipt == res_full.receipt

    # Degenerate L33_box case: write-back + tail rescues fit-only blowup (> 1.05 -> <= 1.005).
    ei_b = np.asarray(layers["L33_box"]["e_in"], dtype=np.float64)
    eo_b = np.asarray(layers["L33_box"]["e_ood"], dtype=np.float64)
    cnt_b = np.asarray(layers["L33_box"]["counts"], dtype=np.int64)
    c_b_true, _ = mckp.compute_robust_layer_costs(
        ei_b, eo_b, 1.0, 1.0, cnt_b, pairs_box, pairs_box, mode="rob_only", ref_pair=(3, 3)
    )
    pidx_b = {p: j for j, p in enumerate(pairs_box)}
    orc_b, _, _ = mckp.enforce_max_groups_mckp(c_b_true, pairs_box, 2384, max_groups=8)
    orc_b_obj = sum(float(c_b_true[e, pidx_b[ch]]) for e, ch in enumerate(orc_b))
    c_no_wb, _, _ = mckp.fit_two_point(
        c_b_true[:, pidx_b[(3, 3)]], c_b_true[:, pidx_b[(3, 4)]], 3, pairs_box, write_back=False
    )
    ch_no_wb, _, _ = mckp.enforce_max_groups_mckp(c_no_wb, pairs_box, 2384, max_groups=8)
    no_wb_obj = sum(float(c_b_true[e, pidx_b[ch]]) for e, ch in enumerate(ch_no_wb))
    assert no_wb_obj / orc_b_obj > 1.05

    res_box = mckp.allocate_two_point(
        2384,
        cnt_b,
        full_e_in=ei_b,
        full_e_ood=eo_b,
        full_pairs=pairs_box,
        pairs=pairs_box,
        cold_min_bits=0,
    )
    box_obj = sum(float(c_b_true[e, pidx_b[ch]]) for e, ch in enumerate(res_box.choices))
    assert len(res_box.degenerate_indices) >= 1 and box_obj / orc_b_obj <= 1.005

    # Infeasible cold guard gracefully drops with receipt flag.
    all_cold = np.full(ei33.shape[0], 100, dtype=np.int64)
    low_u = 8 * ei33.shape[0]
    res_drop = mckp.allocate_two_point(
        low_u, all_cold, full_e_in=ei33, full_e_ood=eo33, full_pairs=pairs_wide, cold_min_bits=3
    )
    assert res_drop.cold_guard_dropped is True and res_drop.receipt["cold_guard_dropped"] is True
    assert sum(2 * g + d for g, d in res_drop.choices) == low_u and res_drop.n_groups <= 8

    # b >= 6 zero-probe fast path & b == 5 pool selection.
    res_b6 = mckp.allocate_two_point(18 * 16, np.full(16, 10000, dtype=np.int64))
    assert res_b6.choices == [(6, 6)] * 16 and res_b6.n_groups == 1
    assert res_b6.receipt["zero_probe"] is True
    b5, pool5, _ = mckp.select_two_point_pool(15 * 16 + 4, 16)
    assert b5 == 5 and pool5 == GRID_9PAIR_GU4TO6_DN4TO6


def test_cli_plan_model_roundtrip_and_v1_v2_fingerprint_freeze(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan-model CLI emits canonical v3 recipe roundtripping parse_config while v1/v2 stay frozen."""
    monkeypatch.delenv("ERALLM_QUANT_SITE", raising=False)
    q4_dir = build_full_qwen4_header_dir(tmp_path / "q4_cli")
    site_p = make_site(tmp_path, extra_read_roots=(q4_dir,))
    out_recipe = tmp_path / "recipe_v3.json"

    rc = cli.main(
        [
            "plan-model",
            "--model",
            str(q4_dir),
            "--bpw",
            "4.2",
            "--probe",
            "two-point",
            "--out",
            str(out_recipe),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"recipe", "planner", "metadata"}
    assert payload["metadata"]["executable"] is True
    assert payload["metadata"]["executable_reason"] is None
    assert payload["planner"]["provenance_kind"] == "streaming"
    assert payload["planner"]["bank_sha256"] is None
    assert payload["planner"]["kappa"] == {} and payload["planner"]["rho"] == 0.0
    assert payload["planner"]["budget_caps"] == {
        "disk_budget_bytes": payload["metadata"]["disk_budget_bytes"]
    }

    written_recipe = json.loads(out_recipe.read_text(encoding="utf-8"))
    assert written_recipe == payload["recipe"]
    cfg = parse_config(written_recipe, site=site_p)
    assert cfg.schema_version == PLANNER_SCHEMA_VERSION and cfg.planner is not None
    assert cfg.planner.provenance_kind == "streaming" and cfg.planner.bank_sha256 is None
    assert cfg.experts.units_per_layer is None and cfg.experts.fisher_dir is None
    assert cfg.experts.yaqa_fisher is False and cfg.dense.bf16_prefix_layers == 0
    assert cfg.experts.probe_mode == "two_point"
    assert cfg.experts.probe_tail_frac == pytest.approx(0.02)
    assert cfg.experts.cold_min_bits == 3
    assert cfg.allocation.mode == "inline" and cfg.allocation.cost.cost_mode == "rob_only"
    assert cfg.allocation.envelope == "none" and cfg.allocation.cross_layer is None
    assert parse_config(cfg.to_dict(), site=site_p).fingerprint() == cfg.fingerprint()

    # --probe grid mode roundtrips cleanly too.
    rc_g = cli.main(
        ["plan-model", "--model", str(q4_dir), "--bpw", "4.2", "--probe", "grid", "--json"]
    )
    assert rc_g == 0
    pl_g = json.loads(capsys.readouterr().out)
    cfg_g = parse_config(pl_g["recipe"], site=site_p)
    assert cfg_g.experts.probe_mode == "grid" and cfg_g.experts.probe_tail_frac is None
    assert parse_config(cfg_g.to_dict(), site=site_p).fingerprint() == cfg_g.fingerprint()

    # Non-executable dense tied model dir: CLI prints executable: False and roundtrips parse_config.
    dense_dir = tmp_path / "dense_cli"
    dense_dir.mkdir()
    cfg_d, specs_d = build_dense_specs(n_layers=32, tied=True)
    (dense_dir / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")
    write_header_only_safetensors(dense_dir / "model.safetensors", specs_d)
    site_d = make_site(tmp_path / "dense_site_wrap", extra_read_roots=(dense_dir,))
    rc_txt = cli.main(["plan-model", "--model", str(dense_dir), "--bpw", "7.0"])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "executable: False" in txt and "llama" in txt
    rc_dj = cli.main(["plan-model", "--model", str(dense_dir), "--bpw", "7.0", "--json"])
    assert rc_dj == 0
    pl_d = json.loads(capsys.readouterr().out)
    assert pl_d["metadata"]["executable"] is False
    cfg_d_rt = parse_config(pl_d["recipe"], site=site_d)
    assert cfg_d_rt.experts.units_by_layer is None and cfg_d_rt.experts.units_per_layer is None
    assert parse_config(cfg_d_rt.to_dict(), site=site_d).fingerprint() == cfg_d_rt.fingerprint()

    # v1 and v2 reject probe_mode/probe_tail_frac/cold_min_bits fail-closed and freeze RecipeConfig fingerprints.
    expected_v2_spec_fps = {
        "3.3bpw": "9a1f447eeaa4cd021914fcf51630474ba24b621a91bc28f7fbf2d7ac57ce77e5",
        "4.2bpw": "f6f4bf76be16aa3ce2120889765adfc17de83fb76511bca2442c86413f2e14d8",
        "5.1bpw": "1dae0ddb4f5d49faa5cda0a436427442aae8a2ee5d604cbf2d2106890ae0bd03",
        "6.1bpw": "5449939c17e1729c5a0798f48e76a23dd750656148f28b62b2b04e76d7d064bf",
    }
    sv_pin = {
        "research_root": "/srv/erallm/res",
        "calib_root": "/srv/erallm/cal",
        "lock_path": "/srv/erallm/locks/quant.lock",
        "candidate_root": "/srv/erallm/out",
        "cache_root": "/srv/erallm/cache",
    }
    pin_prof = SiteProfile(
        name="pin_site",
        vars=tuple(sorted(sv_pin.items())),
        allowed_read_roots=(sv_pin["research_root"], sv_pin["calib_root"]),
        allowed_write_roots=(sv_pin["candidate_root"], "/srv/erallm/locks"),
        allowed_cache_roots=(sv_pin["cache_root"],),
        allowed_lock_paths=(sv_pin["lock_path"],),
    )
    expected_v1_cfg_fps = {
        "3.3bpw.json": "c10bcc27edafe4de1582b44be3e1fed24d0e51b168df89bc26fe095675ae3d85",
        "4.2bpw.json": "00b07ebdd68d527dc498272583f8e8a40f6339a1cfb1a777972bbca794bc5580",
    }
    expected_v2_cfg_fps = {
        "3.3bpw": "6421481ebe8a8aa592893f01b26c7149fb647c7fddea366b6c42a18c1397856f",
        "4.2bpw": "a1e703e865489fbda39814f30414b43e91871a00046428642d791b60c668d76a",
        "5.1bpw": "330c05149f810cf441b845523e42d85cae9999304b992d766f40dfe9b0fa47e4",
        "6.1bpw": "67b9f26abda72bcfa21d7bd9012906bfe866de1af8ee707e58950d48a6e2995f",
    }
    for preset_name, exp_fp in expected_v1_cfg_fps.items():
        assert load_config(PRESETS_DIR / preset_name, site=pin_prof).fingerprint() == exp_fp
    for spec in UNIFIED_POLICY_TABLE:
        assert spec.fingerprint() == expected_v2_spec_fps[spec.variant]
        cfg_v2_pin = parse_config(build_unified_recipe_dict(spec), site=pin_prof)
        assert cfg_v2_pin.fingerprint() == expected_v2_cfg_fps[spec.variant]

    raw_v1 = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    cfg_v1 = parse_config(raw_v1, site=site_p)
    v1_exp_dict = cfg_v1.to_dict()["experts"]
    for k in ("probe_mode", "probe_tail_frac", "cold_min_bits"):
        assert k not in v1_exp_dict
        bad_v1 = copy.deepcopy(raw_v1)
        bad_v1["experts"][k] = (
            "grid" if k == "probe_mode" else (0.02 if k == "probe_tail_frac" else 3)
        )
        with pytest.raises(ValueError, match="schema_version=1 forbids"):
            parse_config(bad_v1, site=site_p)

    raw_v2 = build_unified_recipe_dict(resolve_recipe(4.2))
    cfg_v2 = parse_config(raw_v2, site=site_p)
    v2_exp_dict = cfg_v2.to_dict()["experts"]
    for k in ("probe_mode", "probe_tail_frac", "cold_min_bits"):
        assert k not in v2_exp_dict
        bad_v2 = copy.deepcopy(raw_v2)
        bad_v2["experts"][k] = (
            "two_point" if k == "probe_mode" else (0.02 if k == "probe_tail_frac" else 3)
        )
        with pytest.raises(ValueError, match="schema_version=2 forbids"):
            parse_config(bad_v2, site=site_p)


def test_round1_review_regressions_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regressions for sharded headers, hybrid MoE, non-64 embed, negative costs, and bad bpw CLI."""
    # 1. Sharded safetensors: reject unindexed tensor inside shard, cross-shard duplicate, and extra shard file.
    base_dir = build_synthetic_qwen4_dir(tmp_path / "sharded_extra")
    sh2_p = base_dir / "model-00002-of-00002.safetensors"
    hdr2, _ = capture_io.read_safetensors_header(sh2_p)
    sh2_specs = {k: (tuple(v["shape"]), str(v["dtype"])) for k, v in hdr2.items()}
    sh2_specs["model.language_model.layers.1.rogue_unindexed.weight"] = ((256, 256), "BF16")
    write_header_only_safetensors(sh2_p, sh2_specs)
    with pytest.raises(ValueError, match="unindexed tensor"):
        ModelInventory.from_model_dir(base_dir)

    dup_dir = build_synthetic_qwen4_dir(tmp_path / "sharded_dup")
    d_sh2_p = dup_dir / "model-00002-of-00002.safetensors"
    d_hdr2, _ = capture_io.read_safetensors_header(d_sh2_p)
    d_sh2_specs = {k: (tuple(v["shape"]), str(v["dtype"])) for k, v in d_hdr2.items()}
    d_sh2_specs["lm_head.weight"] = ((2048, 256), "BF16")
    write_header_only_safetensors(d_sh2_p, d_sh2_specs)
    with pytest.raises(ValueError, match="duplicate tensor key"):
        ModelInventory.from_model_dir(dup_dir)

    orphan_dir = build_synthetic_qwen4_dir(tmp_path / "sharded_orphan")
    write_header_only_safetensors(
        orphan_dir / "model-00003-of-00003.safetensors", {"extra.weight": ((64, 64), "BF16")}
    )
    with pytest.raises(ValueError, match="unindexed safetensors shard"):
        ModelInventory.from_model_dir(orphan_dir)

    # 2. Hybrid dense/MoE (layer 0 MoE, layer 1 dense) fails closed instead of emitting (u, 0).
    hyb_cfg = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "tie_word_embeddings": False,
    }
    hyb_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((2048, 256), "BF16"),
        "lm_head.weight": ((2048, 256), "BF16"),
        "model.layers.0.self_attn.q_proj.weight": ((256, 256), "BF16"),
        "model.layers.0.mlp.gate.weight": ((64, 256), "BF16"),
        "model.layers.0.mlp.experts.gate_up_proj": ((64, 512, 256), "BF16"),
        "model.layers.0.mlp.experts.down_proj": ((64, 256, 256), "BF16"),
        "model.layers.1.self_attn.q_proj.weight": ((256, 256), "BF16"),
        "model.layers.1.mlp.gate_proj.weight": ((512, 256), "BF16"),
        "model.layers.1.mlp.up_proj.weight": ((512, 256), "BF16"),
        "model.layers.1.mlp.down_proj.weight": ((256, 512), "BF16"),
    }
    inv_hyb = ModelInventory.from_header_specs(hyb_cfg, hyb_specs)
    with pytest.raises(ValueError, match="hybrid dense/MoE"):
        resolve_budget(inv_hyb, "4.2")

    # 3. Embedding with in_dim % 64 != 0 fails closed before emitting invalid v3 recipe.
    emb_cfg, emb_specs = build_dense_specs(
        n_layers=2, hidden=513, kv_dim=128, ffn=512, vocab=1024, tied=True
    )
    inv_emb = ModelInventory.from_header_specs(emb_cfg, emb_specs)
    with pytest.raises(ValueError, match="not divisible by 64"):
        resolve_budget(inv_emb, "7.0")

    # 4. Negative measured errors & token counts in allocate_two_point fail closed.
    pairs_17 = PAIR_GRID_PAIRS[GRID_17PAIR_GU2TO5_DN2TO6]
    e_in_neg = np.ones((1, len(pairs_17)), dtype=np.float64)
    e_ood_pos = np.ones((1, len(pairs_17)), dtype=np.float64)
    e_in_neg[0, pairs_17.index((2, 5))] = -10.0
    with pytest.raises(ValueError, match="non-negative"):
        mckp.allocate_two_point(
            9,
            np.asarray([8192], dtype=np.int64),
            full_e_in=e_in_neg,
            full_e_ood=e_ood_pos,
            full_pairs=pairs_17,
        )
    with pytest.raises(ValueError, match="non-negative"):
        mckp.allocate_two_point(
            9,
            np.asarray([-1], dtype=np.int64),
            probe_e_in=np.ones((1, 2)),
            probe_e_ood=np.ones((1, 2)),
            tail_e_in=np.ones((1, len(pairs_17))),
            tail_e_ood=np.ones((1, len(pairs_17))),
        )
    with pytest.raises(ValueError, match="non-negative"):
        mckp.allocate_two_point(
            9,
            np.asarray([8192], dtype=np.int64),
            probe_e_in=np.asarray([[1.0, -0.5]]),
            probe_e_ood=np.ones((1, 2)),
            tail_e_in=np.ones((1, len(pairs_17))),
            tail_e_ood=np.ones((1, len(pairs_17))),
        )

    # 5. Malformed / huge / underflow bpw raises ValueError in Python API and readable argparse error in CLI.
    for bad in (
        "1/0",
        "1e400",
        "1e1000000",
        "1e-1000000",
        "1e-324",
        Fraction(10**400, 1),
        Fraction(1, 10**400),
    ):
        with pytest.raises(ValueError):
            parse_target_bpw(bad)
    mini_dir = build_synthetic_qwen4_dir(tmp_path / "cli_bad_bpw")
    for bad_cli in ("1/0", "1e400", "1e-1000000"):
        with pytest.raises(SystemExit) as exc_sys:
            cli.main(["plan-model", "--model", str(mini_dir), "--bpw", bad_cli])
        assert exc_sys.value.code == 2
        err = capsys.readouterr().err
        assert "--bpw" in err and bad_cli in err

    # 6. Round 2 regressions: incomplete/mutated Qwen4 decoder tensors -> executable=False; hidden .safetensors rejected.
    raw_q4, full_specs = expand_qwen4_specs()
    missing_q = dict(full_specs)
    del missing_q["model.language_model.layers.3.self_attn.q_proj.weight"]
    inv_missing_q = ModelInventory.from_header_specs(raw_q4["config"], missing_q)
    assert inv_missing_q.executable is False and "q_proj" in (inv_missing_q.executable_reason or "")

    bad_shape_q = dict(full_specs)
    bad_shape_q["model.language_model.layers.3.self_attn.q_proj.weight"] = ((64, 64), "BF16")
    inv_bad_q = ModelInventory.from_header_specs(raw_q4["config"], bad_shape_q)
    assert inv_bad_q.executable is False and "q_proj" in (inv_bad_q.executable_reason or "")

    # Hidden .extra.safetensors rejected in both indexed sharded dir and single-file dir.
    hid_idx_dir = build_synthetic_qwen4_dir(tmp_path / "hid_idx")
    write_header_only_safetensors(
        hid_idx_dir / ".extra.safetensors", {"extra.weight": ((64, 64), "BF16")}
    )
    with pytest.raises(ValueError, match="unindexed safetensors shard"):
        ModelInventory.from_model_dir(hid_idx_dir)

    hid_single_dir = tmp_path / "hid_single"
    hid_single_dir.mkdir()
    d_cfg, d_specs = build_dense_specs(
        n_layers=2, hidden=256, kv_dim=128, ffn=512, vocab=1024, tied=True
    )
    (hid_single_dir / "config.json").write_text(json.dumps(d_cfg), encoding="utf-8")
    write_header_only_safetensors(hid_single_dir / "model.safetensors", d_specs)
    write_header_only_safetensors(
        hid_single_dir / ".extra.safetensors", {"extra.weight": ((64, 64), "BF16")}
    )
    with pytest.raises(ValueError, match="multiple safetensors files"):
        ModelInventory.from_model_dir(hid_single_dir)

    # 7. Round 3 regressions: conflicting root/text_config tie_word_embeddings & symlink alias / nested hidden shards.
    bad_tie_cfg = copy.deepcopy(raw_q4["config"])
    bad_tie_cfg["tie_word_embeddings"] = False
    bad_tie_cfg["text_config"]["tie_word_embeddings"] = True
    with pytest.raises(ValueError, match="conflicting tie_word_embeddings"):
        ModelInventory.from_header_specs(bad_tie_cfg, full_specs)

    # Symlink alias .extra.safetensors -> existing shard rejected in indexed and single-file dirs.
    sym_idx_dir = build_synthetic_qwen4_dir(tmp_path / "sym_idx")
    (sym_idx_dir / ".extra.safetensors").symlink_to(
        sym_idx_dir / "model-00001-of-00002.safetensors"
    )
    with pytest.raises(ValueError, match="unindexed safetensors shard"):
        ModelInventory.from_model_dir(sym_idx_dir)

    sym_single_dir = tmp_path / "sym_single"
    sym_single_dir.mkdir()
    (sym_single_dir / "config.json").write_text(json.dumps(d_cfg), encoding="utf-8")
    write_header_only_safetensors(sym_single_dir / "model.safetensors", d_specs)
    (sym_single_dir / ".extra.safetensors").symlink_to(sym_single_dir / "model.safetensors")
    with pytest.raises(ValueError, match="multiple safetensors files"):
        ModelInventory.from_model_dir(sym_single_dir)

    # Symlinked model.safetensors -> nested/model.safetensors rejects nested/.extra.safetensors.
    nested_dir = tmp_path / "nested_single"
    (nested_dir / "nested").mkdir(parents=True)
    (nested_dir / "config.json").write_text(json.dumps(d_cfg), encoding="utf-8")
    write_header_only_safetensors(nested_dir / "nested" / "model.safetensors", d_specs)
    (nested_dir / "model.safetensors").symlink_to(nested_dir / "nested" / "model.safetensors")
    write_header_only_safetensors(
        nested_dir / "nested" / ".extra.safetensors", {"extra.weight": ((64, 64), "BF16")}
    )
    with pytest.raises(ValueError, match="multiple safetensors files"):
        ModelInventory.from_model_dir(nested_dir)
