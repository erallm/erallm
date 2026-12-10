"""CPU regression tests for RecipeConfig schema, budgets, fingerprints, and allocation guards."""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from erallm_quant import config, experts, export, mckp
from erallm_quant.config import (
    PRESETS_DIR,
    BudgetConfig,
    DenseConfig,
    SiteProfile,
    load_config,
    parse_config,
)

_TMP_ROOT = "/" + "tmp"
_VAR_TMP = "/" + "var/" + "tmp"


def _make_site(scratch: Path) -> tuple[SiteProfile, Path]:
    cand = scratch / "cand_root"
    cache = scratch / "cache_root"
    research = scratch / "research"
    calib_dir = scratch / "calib"
    lock_p = scratch / "locks" / "gpu.lock"
    for d in (cand, cache, research, calib_dir, lock_p.parent):
        d.mkdir(parents=True, exist_ok=True)
    site_obj = {
        "schema_version": 1,
        "name": "cfg_schema_site",
        "vars": {
            "research_root": str(research),
            "calib_root": str(calib_dir),
            "cache_root": str(cache),
            "candidate_root": str(cand),
            "lock_path": str(lock_p),
        },
        "allowed_read_roots": [str(research), str(calib_dir)],
        "allowed_write_roots": [str(cand)],
        "allowed_cache_roots": [str(cache)],
        "allowed_lock_paths": [str(lock_p)],
        "forbidden_write_roots": [str(research), str(calib_dir)],
    }
    site_p = scratch / "site.json"
    site_p.write_text(json.dumps(site_obj, indent=2), encoding="utf-8")
    prof = SiteProfile(
        name=site_obj["name"],
        vars=tuple(sorted(site_obj["vars"].items())),
        allowed_read_roots=tuple(site_obj["allowed_read_roots"]),
        allowed_write_roots=tuple(site_obj["allowed_write_roots"]),
        allowed_cache_roots=tuple(site_obj["allowed_cache_roots"]),
        allowed_lock_paths=tuple(site_obj["allowed_lock_paths"]),
        forbidden_write_roots=tuple(site_obj["forbidden_write_roots"]),
    )
    return prof, site_p


def _resolved_preset(name: str, site: SiteProfile) -> dict[str, Any]:
    raw = json.loads((PRESETS_DIR / name).read_text(encoding="utf-8"))
    return config.resolve_template(raw, site.vars_dict())


def test_budget_and_verify_caps_reject_nan_neg_bool_and_wrong_type(tmp_path: Path) -> None:
    """BudgetConfig, RecipeConfig.validate_export_budget, and Stage D cap checks reject bad numeric/bool types."""
    site, _ = _make_site(tmp_path)
    cfg = load_config(PRESETS_DIR / "4.2bpw.json", site=site)
    res_ok = cfg.validate_export_budget(
        total_disk_gib=25.0,
        active_non_ple_gib=16.0,
        max_groups_per_layer=8,
        embed_bits=8,
        calib_seqs=588,
    )
    assert res_ok["budget_ok"] is True

    # Bad float values in BudgetConfig and validate_export_budget must fail closed.
    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.1, True, False, "10.0"):
        with pytest.raises(ValueError):
            BudgetConfig(max_total_gib=bad_val, max_active_non_ple_gib=10.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BudgetConfig(max_total_gib=28.0, max_active_non_ple_gib=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cfg.validate_export_budget(total_disk_gib=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cfg.validate_export_budget(active_non_ple_gib=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            export.verify_exported_checkpoint(tmp_path / "missing", max_total_gib=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            export.verify_exported_checkpoint(tmp_path / "missing", max_active_non_ple_gib=bad_val)  # type: ignore[arg-type]

    # Active cap exceeding total cap or runtime totals exceeding configured caps fail closed.
    with pytest.raises(ValueError, match="cannot exceed"):
        BudgetConfig(max_total_gib=15.0, max_active_non_ple_gib=16.0)
    with pytest.raises(ValueError, match="exceeds cap"):
        cfg.validate_export_budget(total_disk_gib=28.5)
    with pytest.raises(ValueError, match="exceeds cap"):
        cfg.validate_export_budget(active_non_ple_gib=19.0)

    # Strict integer validation on max_groups_per_layer, embed_bits, calib_seqs.
    bad_mgs: tuple[Any, ...] = (True, False, 4.5, "8", 0, -1, 9)
    for bad_mg in bad_mgs:
        with pytest.raises(ValueError):
            BudgetConfig(
                max_total_gib=28.0, max_active_non_ple_gib=18.0, max_groups_per_layer=bad_mg
            )
        with pytest.raises(ValueError):
            cfg.validate_export_budget(max_groups_per_layer=bad_mg)
    for bad_emb in (True, 8.0, 4, "8"):
        with pytest.raises(ValueError):
            cfg.validate_export_budget(embed_bits=bad_emb)  # type: ignore[arg-type]
    for bad_cal in (True, 168.0, 167, -1, "168"):
        with pytest.raises(ValueError):
            cfg.validate_export_budget(calib_seqs=bad_cal)  # type: ignore[arg-type]


def test_schema_allocation_pair_grid_and_subset_guards(tmp_path: Path) -> None:
    """Schema validates allocation.pair_grid and envelope pool_u_range grids are subsets of experts.pair_grid."""
    site, _ = _make_site(tmp_path)

    for gname in config.VALID_PAIR_GRIDS:
        assert config.PAIR_GRID_PAIRS[gname] == mckp.pair_grid_def(gname)[0], gname

    raw_42 = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    raw_33 = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))

    # 1. Envelope grid not a subset of experts.pair_grid must fail.
    broken_env = copy.deepcopy(raw_42)
    broken_env["experts"]["pair_grid"] = "grid_5pair_gu4to5_dn4to6"
    with pytest.raises(
        ValueError, match=r"pool_u_range.*grid_9pair_gu3to5_dn4to6.*grid_5pair_gu4to5_dn4to6"
    ):
        parse_config(broken_env, site=site)

    # 2. allocation.pair_grid not a subset of experts.pair_grid must fail.
    broken_alloc = copy.deepcopy(raw_42)
    broken_alloc["experts"]["pair_grid"] = "grid_5pair_gu4to5_dn4to6"
    broken_alloc["allocation"]["pair_grid"] = "grid_9pair_gu3to5_dn4to6"
    broken_alloc["allocation"]["envelope"]["pool_u_range"] = [
        ["grid_5pair_gu4to5_dn4to6", 3072, 3584, 32]
    ]
    with pytest.raises(ValueError, match="allocation\\.pair_grid='grid_9pair_gu3to5_dn4to6'"):
        parse_config(broken_alloc, site=site)

    # 3. Disjoint allocation.pair_grid or envelope grid on 3.3bpw must fail.
    broken_disjoint = copy.deepcopy(raw_33)
    broken_disjoint["allocation"]["pair_grid"] = "grid_5pair_gu4to5_dn4to6"
    with pytest.raises(ValueError, match="allocation\\.pair_grid='grid_5pair_gu4to5_dn4to6'"):
        parse_config(broken_disjoint, site=site)

    broken_env_b = copy.deepcopy(raw_33)
    broken_env_b["allocation"]["envelope"]["pool_u_range"] = [
        ["grid_9pair_gu3to5_dn4to6", 2560, 3584, 32]
    ]
    with pytest.raises(ValueError, match=r"pool_u_range.*grid_9pair_gu3to5_dn4to6"):
        parse_config(broken_env_b, site=site)

    # 4. Unknown allocation.pair_grid fails clearly.
    bad_grid = copy.deepcopy(raw_42)
    bad_grid["allocation"]["pair_grid"] = "nonexistent_grid"
    with pytest.raises(ValueError, match="allocation\\.pair_grid"):
        parse_config(bad_grid, site=site)

    # 5. Repack mode rejects allocation.pair_grid.
    raw_repack = copy.deepcopy(raw_33)
    raw_repack["allocation"] = {
        "mode": "repack",
        "source": str(Path(site.vars_dict()["research_root"]) / "pool_src"),
        "pair_grid": "grid_5pair_gu4to5_dn4to6",
    }
    with pytest.raises(ValueError, match=r"allocation\.pair_grid.*inline"):
        parse_config(raw_repack, site=site)

    # 6. Valid shipped 4.2bpw.json and 3.3bpw.json parse cleanly with expected fields and to_dict behavior.
    cfg_a = load_config(PRESETS_DIR / "4.2bpw.json", site=site)
    assert cfg_a.experts.pair_grid == "grid_9pair_gu3to5_dn4to6"
    assert cfg_a.experts.units_per_layer == 3072
    assert cfg_a.experts.loost_cold_thresh == 8192
    assert cfg_a.allocation.pair_grid == "grid_5pair_gu4to5_dn4to6"
    assert cfg_a.effective_allocation_pair_grid() == "grid_5pair_gu4to5_dn4to6"
    assert cfg_a.to_dict()["allocation"]["pair_grid"] == "grid_5pair_gu4to5_dn4to6"

    cfg_b = load_config(PRESETS_DIR / "3.3bpw.json", site=site)
    assert cfg_b.experts.pair_grid == "grid_9pair_gu2to4_dn2to4"
    assert cfg_b.experts.units_per_layer == 2384
    assert cfg_b.experts.loost_cold_thresh == 8192
    assert cfg_b.allocation.pair_grid is None
    assert cfg_b.effective_allocation_pair_grid() == "grid_9pair_gu2to4_dn2to4"
    assert "pair_grid" not in cfg_b.to_dict()["allocation"]

    # 7. Distinct allocation.pair_grid with cost_mode="orig" triggers inline_needs_non_orig_pass().
    raw_split = copy.deepcopy(raw_33)
    raw_split["experts"]["pair_grid"] = "grid_9pair_gu3to5_dn4to6"
    raw_split["experts"]["units_per_layer"] = 3072
    raw_split["allocation"] = {"mode": "inline", "pair_grid": "grid_5pair_gu4to5_dn4to6"}
    cfg_split = parse_config(raw_split, site=site)
    assert cfg_split.inline_needs_non_orig_pass() is True


def test_load_v2_presets_data_only_diff(tmp_path: Path) -> None:
    """Shipped 4.2bpw and 3.3bpw presets are frozen dataclasses sharing exact top-level schema."""
    site, _ = _make_site(tmp_path)
    cfg_a = load_config(PRESETS_DIR / "4.2bpw.json", site=site)
    cfg_b = load_config(PRESETS_DIR / "3.3bpw.json", site=site)
    assert (cfg_a.name, cfg_b.name) == ("4.2bpw", "3.3bpw")
    assert cfg_a.fingerprint() != cfg_b.fingerprint()
    with pytest.raises(FrozenInstanceError):
        cfg_a.name = "other"  # type: ignore[misc]
    da, db = cfg_a.to_dict(), cfg_b.to_dict()
    assert set(da) == set(db)
    for sec in ("calib", "experts", "dense", "launch", "budget"):
        assert set(da[sec]) == set(db[sec])


def test_strict_unknown_keys_production_constants_and_write_guards(tmp_path: Path) -> None:
    """Schema rejects unknown keys, non-production constants, unsafe names, and forbidden write/cache paths."""
    site, _ = _make_site(tmp_path)
    base = _resolved_preset("3.3bpw.json", site)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])

    for path in (
        ("bad_top",),
        ("site_allowed_write_roots",),
        ("site_allowed_cache_roots",),
        ("site_allowed_lock_paths",),
        ("calib", "bad_c"),
        ("experts", "bad_e"),
        ("dense", "bad_d"),
        ("launch", "bad_l"),
    ):
        bad = copy.deepcopy(base)
        node = bad if len(path) == 1 else bad[path[0]]
        node[path[-1]] = 1
        with pytest.raises(ValueError, match="unknown keys"):
            parse_config(bad, site=site)

    for mut in (
        lambda d: d["calib"].__setitem__("window_len", 256),
        lambda d: d["experts"].__setitem__("max_groups", 4),
        lambda d: d.__setitem__("n_layers", 2),
        lambda d: d.__setitem__("no_lock", False),
        lambda d: d["experts"].__setitem__("units_by_layer_json", str(research / "plan.json")),
        lambda d: d["experts"].__setitem__("units_per_layer", None),
        lambda d: d["dense"].__setitem__("embed_bits", 4),
        lambda d: d["experts"].__setitem__("units_per_layer", True),
        lambda d: d["experts"].__setitem__("sequential_quant_path", True),
    ):
        bad = copy.deepcopy(base)
        mut(bad)
        with pytest.raises(ValueError):
            parse_config(bad, site=site)

    for bad_name in ("/abs", "../escape", "a/b", "a\\b", "..", ".", "", "bad..name"):
        bad = copy.deepcopy(base)
        bad["name"] = bad_name
        with pytest.raises(ValueError):
            parse_config(bad, site=site)
        bad_d = copy.deepcopy(base)
        bad_d["dense"]["expert_arm"] = bad_name
        with pytest.raises(ValueError):
            parse_config(bad_d, site=site)

    pkg_src = Path(config.__file__).resolve().parent
    for bad_root in (
        f"{_TMP_ROOT}/cand",
        f"{_VAR_TMP}/cand",
        "/dev/shm/cand",
        str(pkg_src),
        str(research),
        "relative/cand",
    ):
        bad = copy.deepcopy(base)
        bad["launch"]["candidate_root"] = bad_root
        with pytest.raises(ValueError):
            parse_config(bad, site=site)

    for bad_out in (
        f"{_TMP_ROOT}/forbidden",
        f"{_VAR_TMP}/forbidden",
        "/dev/shm/forbidden",
        str(pkg_src / "evil"),
        str(research / "evil"),
        str(cand),
        f"{cand}/../research/evil",
    ):
        bad = copy.deepcopy(base)
        bad["out_dir"] = bad_out
        with pytest.raises(ValueError):
            parse_config(bad, site=site)

    bad_env = copy.deepcopy(base)
    del bad_env["launch"]["env"]["W3_FAST_LDL_FP32"]
    with pytest.raises(ValueError, match="missing required keys"):
        parse_config(bad_env, site=site)
    bad_tmp = copy.deepcopy(base)
    bad_tmp["launch"]["env"]["TRITON_CACHE_DIR"] = f"{_TMP_ROOT}/bad_cache"
    with pytest.raises(ValueError, match="tmp"):
        parse_config(bad_tmp, site=site)

    # Stage A write guards reject out-of-root and unsafe arm names, then fail cleanly on missing codes.
    with pytest.raises(ValueError):
        experts.pack_stage_a_experts(
            str(cand / "w3"),
            "exp_ok",
            str(pkg_src / "sa"),
            {},
            candidate_root=str(cand),
            torch_mod=None,
            device="cpu",
        )
    with pytest.raises(ValueError):
        experts.pack_stage_a_experts(
            str(cand / "w3"),
            "../bad",
            str(cand / "sa"),
            {},
            candidate_root=str(cand),
            torch_mod=None,
            device="cpu",
        )
    with pytest.raises(FileNotFoundError):
        experts.pack_stage_a_experts(
            str(cand / "w3"),
            "exp_ok",
            str(cand / "sa"),
            {
                "num_hidden_layers": 1,
                "hidden_size": 256,
                "moe_intermediate_size": 128,
                "num_experts": 32,
            },
            candidate_root=str(cand),
            torch_mod=None,
            device="cpu",
        )


def test_fingerprint_stability(tmp_path: Path) -> None:
    """Recipe fingerprint is key-order invariant, ignores runtime out_dir, and sensitive to recipe/env knobs."""
    site, _ = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    raw = _resolved_preset("4.2bpw.json", site)
    c1 = parse_config(raw, site=site)
    c2 = parse_config({k: raw[k] for k in reversed(list(raw))}, site=site)
    assert c1.fingerprint() == c2.fingerprint()
    assert len(c1.fingerprint()) == 64

    r_out = copy.deepcopy(raw)
    r_out["out_dir"] = str(cand / "custom_out")
    assert c1.fingerprint() == parse_config(r_out, site=site).fingerprint()

    r_pol = copy.deepcopy(raw)
    r_pol["experts"]["polish_scales"] = False
    assert c1.fingerprint() != parse_config(r_pol, site=site).fingerprint()

    r_env = copy.deepcopy(raw)
    r_env["launch"]["env"]["W3_FAST_LDL_FP32"] = "0"
    assert c1.fingerprint() != parse_config(r_env, site=site).fingerprint()


def test_allocation_schema_rejections_and_fingerprint(tmp_path: Path) -> None:
    """Strict allocation/envelope/cross_layer schema validation and fingerprint sensitivity."""
    site, _ = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    base_b = _resolved_preset("3.3bpw.json", site)
    base_orig = copy.deepcopy(base_b)
    base_orig["allocation"] = {"mode": "inline", "cost": {"cost_mode": "orig"}}
    qe_repack = copy.deepcopy(base_b)
    qe_repack["allocation"] = {
        "mode": "repack",
        "source": str(research / "repack_src"),
        "pool_mask": True,
        "cost": {"cost_mode": "robust", "gamma": 0.35, "lam_rob": 1.0, "pen2": 2.0},
    }

    for bad_exp_key, val in (
        ("save_pool", "auto"),
        ("pool_u_range", "grid_9pair_gu2to4_dn2to4:2224:2544:32"),
    ):
        bad = copy.deepcopy(base_orig)
        bad["experts"][bad_exp_key] = val
        with pytest.raises(ValueError, match="unknown keys"):
            parse_config(bad, site=site)

    for mut in (
        lambda d: d["allocation"].__setitem__("bad_a", 1),
        lambda d: d["allocation"].__setitem__("cost_mode", "robust"),
        lambda d: d["allocation"]["cost"].__setitem__("bad_c", 1),
    ):
        bad = copy.deepcopy(qe_repack)
        mut(bad)
        with pytest.raises(ValueError, match="unknown keys"):
            parse_config(bad, site=site)

    for mut in (
        lambda d: d.__setitem__("allocation", None),
        lambda d: d["allocation"].__setitem__("cost", None),
        lambda d: d["allocation"].__setitem__("mode", "dp"),
        lambda d: d["allocation"]["cost"].__setitem__("cost_mode", "weird"),
        lambda d: d["allocation"]["cost"].__setitem__("gamma", -0.1),
        lambda d: d["allocation"]["cost"].__setitem__("gamma", True),
        lambda d: d["allocation"]["cost"].__setitem__("gamma", float("nan")),
        lambda d: d["allocation"]["cost"].__setitem__("lam_rob", -1.0),
        lambda d: d["allocation"]["cost"].__setitem__("pen2", 0.0),
        lambda d: d["allocation"]["cost"].__setitem__("n_floor", 0.0),
        lambda d: d["allocation"]["cost"].__setitem__("winsor_q", 0.5),
        lambda d: d["allocation"]["cost"].__setitem__("winsor_q", 1.0),
        lambda d: d["allocation"].__setitem__("pool_mask", "yes"),
        lambda d: d["allocation"].__setitem__("source", None),
        lambda d: d["allocation"].__setitem__("source", "relative/arm"),
        lambda d: d["allocation"].__setitem__("source", f"{_TMP_ROOT}/bad_arm"),
        lambda d: d["allocation"].__setitem__("source", "/"),
        lambda d: d["allocation"].__setitem__("source", str(cand / "inside_cand")),
        lambda d: d["allocation"].__setitem__(
            "envelope", {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]]}
        ),
        lambda d: d["allocation"].__setitem__("costs_dir", str(research / "costs")),
    ):
        bad = copy.deepcopy(qe_repack)
        mut(bad)
        with pytest.raises(ValueError):
            parse_config(bad, site=site)

    # Inline non-orig cost requires envelope or explicit "none".
    for cm in ("robust", "rob_only", "pen2_only"):
        for env_missing in (None, "OMIT"):
            bad_no_env = copy.deepcopy(base_orig)
            bad_no_env["allocation"] = {
                "mode": "inline",
                "cost": {"cost_mode": cm, "gamma": 0.35, "lam_rob": 1.0, "pen2": 2.0},
            }
            if env_missing is None:
                bad_no_env["allocation"]["envelope"] = None
            with pytest.raises(ValueError, match="envelope"):
                parse_config(bad_no_env, site=site)

        ok_none = copy.deepcopy(base_orig)
        ok_none["allocation"] = {
            "mode": "inline",
            "cost": {"cost_mode": cm, "gamma": 0.35, "lam_rob": 1.0, "pen2": 2.0},
            "envelope": "none",
        }
        cfg_none = parse_config(ok_none, site=site)
        assert cfg_none.allocation.envelope == "none"
        assert cfg_none.inline_needs_non_orig_pass() is True

        inl = copy.deepcopy(base_orig)
        inl["allocation"] = {
            "mode": "inline",
            "cost": {"cost_mode": cm, "gamma": 0.35, "lam_rob": 1.0, "pen2": 2.0},
            "envelope": {
                "pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]],
                "units_run": 2384,
                "lam_ood": 0.25,
            },
        }
        cfg_inl = parse_config(inl, site=site)
        assert cfg_inl.fingerprint() != cfg_none.fingerprint()

    for bad_env in (
        "off",
        "skip",
        {"pool_u_range": []},
        {"pool_u_range": [["bad_grid", 2224, 2544, 32]]},
        {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2544, 2224, 32]]},
        {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 0]]},
        {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]], "units_run": -1},
        {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]], "units_run": [2384, 2384]},
        {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]], "lam_ood": -0.1},
        {"pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]], "bad_key": 1},
    ):
        bad = copy.deepcopy(base_orig)
        bad["allocation"] = {"mode": "inline", "envelope": bad_env}
        with pytest.raises(ValueError):
            parse_config(bad, site=site)

    # Cross-layer fingerprint coverage & schema rejections.
    fp_cl = parse_config(base_b, site=site).fingerprint()
    for mut in (
        lambda d: d["allocation"]["cross_layer"].__setitem__("u_ref", 2416),
        lambda d: d["allocation"]["cross_layer"].__setitem__("u_step", 64),
        lambda d: d["allocation"]["cross_layer"].__setitem__("headroom_frac", 0.25),
        lambda d: d["allocation"]["cross_layer"].__setitem__("curv_transform", "sqrt"),
        lambda d: d["allocation"]["cross_layer"].__setitem__("u_min", 2352),
        lambda d: d["allocation"]["cross_layer"].__setitem__("u_max", 2512),
        lambda d: d["allocation"]["cross_layer"].__setitem__("total_units", 95360),
        lambda d: d["allocation"]["cross_layer"].__setitem__("max_layer_2b_share", 0.15),
    ):
        mod = copy.deepcopy(base_b)
        mut(mod)
        assert fp_cl != parse_config(mod, site=site).fingerprint()

    for mut in (
        lambda d: d["allocation"]["cross_layer"].__setitem__("bad_cl", 1),
        lambda d: d["allocation"]["cross_layer"].__setitem__("kind", "other"),
        lambda d: d["allocation"]["cross_layer"].__setitem__("curv_transform", "exp"),
        lambda d: d["allocation"]["cross_layer"].__setitem__("u_ref", 0),
        lambda d: d["allocation"]["cross_layer"].__setitem__("u_step", 0),
        lambda d: d["allocation"]["cross_layer"].__setitem__("headroom_frac", 1.5),
        lambda d: d["allocation"]["cross_layer"].__setitem__(
            "fisher_summary_json", "relative/f.json"
        ),
        lambda d: d["allocation"]["cross_layer"].__setitem__(
            "fisher_summary_json", f"{_TMP_ROOT}/f.json"
        ),
        lambda d: d["allocation"]["cross_layer"].update({"u_min": 2400, "u_max": 2368}),
        lambda d: d["allocation"]["cross_layer"].update({"u_min": 2352, "u_max": 2370}),
        lambda d: d["allocation"]["cross_layer"].__setitem__("max_layer_2b_share", -0.1),
        lambda d: d["allocation"]["cross_layer"].pop("fisher_summary_json"),
        lambda d: d["allocation"]["cross_layer"].pop("u_ref"),
    ):
        bad = copy.deepcopy(base_b)
        mut(bad)
        with pytest.raises(ValueError):
            parse_config(bad, site=site)

    for extra in ({"source": str(research / "repack_src")}, {"pool_mask": False}):
        bad = copy.deepcopy(base_orig)
        bad["allocation"] = {"mode": "inline", **extra}
        with pytest.raises(ValueError):
            parse_config(bad, site=site)


def test_dense_config_mtp_expert_bpw_bounds(tmp_path: Path) -> None:
    for ok_bpw in (2.0, 3.0, 4.0, 5.0, 6.0):
        cfg_d = DenseConfig(
            stage_a_dir="stage_a",
            expert_arm="exp_arm",
            ple_arm="ple_arm",
            mtp_expert_bpw=ok_bpw,
        )
        assert cfg_d.mtp_expert_bpw == ok_bpw
    for bad_bpw in (0.5, 1.0, 1.4, 6.6, 7.0):
        with pytest.raises(ValueError, match="mtp_expert_bpw"):
            DenseConfig(
                stage_a_dir="stage_a",
                expert_arm="exp_arm",
                ple_arm="ple_arm",
                mtp_expert_bpw=bad_bpw,
            )

    site, _ = _make_site(tmp_path)
    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["dense"]["mtp_expert_bpw"] = 1.0
    with pytest.raises(ValueError, match="mtp_expert_bpw"):
        parse_config(raw, site=site)
