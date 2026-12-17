"""0-GPU unit tests for unified policy resolver, schema_version=2 configs, and calib bundle audit."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from erallm_quant import cli
from erallm_quant.calib import DOC_LEN, FORBIDDEN_IN_DOCS, SPECIAL_FLAG_CHANGED_IDS, VOCAB
from erallm_quant.calib_bundle import CALIB_BUNDLE_SCHEMA_VERSION, validate_calib_bundle
from erallm_quant.config import (
    GRID_4PAIR_GU5TO6_DN5TO6,
    GRID_5PAIR_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4,
    PRESETS_DIR,
    SCHEMA_VERSION,
    UNIFIED_SCHEMA_VERSION,
    DenseConfig,
    SiteProfile,
    assert_clean_public_text,
    find_forbidden_public_terms,
    load_config,
    parse_config,
)
from erallm_quant.policy import (
    QWEN4_35B_GEOMETRY,
    UNIFIED_POLICY_TABLE,
    ModelGeometry,
    resolve_recipe,
)

# Pinned pre-PR origin/main@1a8e890 SHA-256 fingerprints for shipped v1 presets.
_PINNED_V1_FINGERPRINTS: dict[str, str] = {
    "4.2bpw.json": "00b07ebdd68d527dc498272583f8e8a40f6339a1cfb1a777972bbca794bc5580",
    "3.3bpw.json": "c10bcc27edafe4de1582b44be3e1fed24d0e51b168df89bc26fe095675ae3d85",
}


def _make_site(tmp_path: Path, name: str = "unified_site") -> tuple[Path, dict[str, str]]:
    base = tmp_path / name
    sv = {
        "research_root": str(base / "res"),
        "calib_root": str(base / "cal"),
        "lock_path": str(base / "locks" / "quant.lock"),
        "candidate_root": str(base / "out"),
        "cache_root": str(base / "cache"),
    }
    for key in ("research_root", "calib_root", "candidate_root", "cache_root"):
        Path(sv[key]).mkdir(parents=True, exist_ok=True)
    Path(sv["lock_path"]).parent.mkdir(parents=True, exist_ok=True)
    site_obj = {
        "schema_version": 1,
        "name": name,
        "vars": sv,
        "allowed_read_roots": [sv["research_root"], sv["calib_root"]],
        "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
        "allowed_cache_roots": [sv["cache_root"]],
        "allowed_lock_paths": [sv["lock_path"]],
    }
    sp = tmp_path / f"{name}.json"
    sp.write_text(json.dumps(site_obj), encoding="utf-8")
    return sp, sv


def _make_v2_raw_from_preset(preset_name: str, resolved_bpw: float) -> dict[str, Any]:
    raw = json.loads((PRESETS_DIR / preset_name).read_text(encoding="utf-8"))
    pol = resolve_recipe(resolved_bpw)
    raw["schema_version"] = UNIFIED_SCHEMA_VERSION
    raw["dense"]["norm_convention"] = pol.norm_convention
    raw["dense"]["trunk_codec"] = pol.trunk_codec
    raw["dense"]["trunk_group_size"] = pol.trunk_group_size
    raw["dense"]["lm_head_codec"] = pol.lm_head_codec
    raw["dense"]["lm_head_group_size"] = pol.lm_head_group_size
    raw["dense"]["bf16_prefix_layers"] = pol.bf16_prefix_layers
    raw["dense"]["aux_codec"] = pol.aux_codec
    raw["dense"]["aux_group_size"] = pol.aux_group_size
    raw["dense"]["ple_bits"] = pol.ple_bits
    return raw


def _write_calib_bundle(
    root: Path,
    *,
    tokens: np.ndarray,
    fmt: str = ".npz",
    domain_mixture: dict[str, int] | None = None,
    override_sha: str | None = None,
    tokens_file: str | None = None,
    extra_fields: dict[str, Any] | None = None,
    raw_dtype: bool = False,
) -> Path:
    bdir = root / "bundle"
    bdir.mkdir(parents=True, exist_ok=True)
    fname = tokens_file or f"tokens{fmt}"
    tpath = bdir / fname
    tpath.parent.mkdir(parents=True, exist_ok=True)
    arr_to_save = tokens if raw_dtype else tokens.astype(np.int64)
    if fmt == ".npz":
        np.savez(tpath, input_ids=arr_to_save)
    elif fmt == ".npy":
        np.save(tpath, arr_to_save)
    elif fmt == ".u32":
        tpath.write_bytes(tokens.astype("<u4").tobytes())
    else:
        raise ValueError(fmt)
    sha = override_sha or hashlib.sha256(tpath.read_bytes()).hexdigest()
    n_seqs, w_len = tokens.shape
    manifest: dict[str, Any] = {
        "schema_version": CALIB_BUNDLE_SCHEMA_VERSION,
        "bundle_id": "onpolicy_e_ap_v1",
        "tokens_file": fname,
        "tokens_sha256": sha,
        "n_seqs": int(n_seqs),
        "window_len": int(w_len),
        "domain_mixture": domain_mixture or {"code": n_seqs // 2, "text": n_seqs - (n_seqs // 2)},
        "tokenizer_revision": "qwen4-35b-a3b-r1",
        "generation": {"seed": 42, "temperature": 0.7, "top_p": 0.95},
        "source_license": "Apache-2.0",
        "source_provenance": "self-generated on-policy completions from base bf16 model",
    }
    if extra_fields:
        manifest.update(extra_fields)
    mp = bdir / "bundle.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mp


def test_unified_policy_table_golden_points_and_monotonicity() -> None:
    """All 4 operating points resolve deterministically with monotonic bytes, PLE bits, and u_ref."""
    expected = [
        (3.3, "3.3bpw", 3, "trellis-w15", "affine", 0, GRID_9PAIR_GU2TO4_DN2TO4, 2384, 3.0),
        (4.2, "4.2bpw", 4, "trellis-w15", "affine", 0, GRID_5PAIR_GU4TO5_DN4TO6, 3136, 4.0),
        (5.1, "5.1bpw", 5, "affine", "raw", 6, GRID_5PAIR_GU4TO5_DN4TO6, 3584, 4.0),
        (6.1, "6.1bpw", 6, "affine", "raw", 6, GRID_4PAIR_GU5TO6_DN5TO6, 4480, 5.0),
    ]
    assert len(UNIFIED_POLICY_TABLE) == 4
    prev_total = 0
    prev_ple = 0
    prev_uref = 0
    fps: set[str] = set()
    for bpw, var, ple_b, codec, aux_c, prefix_l, alloc_grid, u_ref, mtp in expected:
        rec = resolve_recipe(bpw)
        assert rec.schema_version == UNIFIED_SCHEMA_VERSION
        assert rec.variant == var
        assert rec.norm_convention == "zero_centred"
        assert rec.ple_bits == ple_b
        assert rec.trunk_codec == codec
        assert rec.lm_head_codec == codec
        assert rec.aux_codec == aux_c
        assert rec.bf16_prefix_layers == prefix_l
        assert rec.allocation_pair_grid == alloc_grid
        assert rec.u_ref == u_ref
        assert rec.mtp_expert_bpw == mtp

        pb = rec.predicted_bytes(QWEN4_35B_GEOMETRY)
        assert pb.total_bytes == pb.ple_bytes + pb.non_ple_bytes
        assert pb.total_bytes > prev_total
        assert pb.ple_bytes > prev_ple
        assert rec.u_ref > prev_uref
        assert abs(pb.predicted_bpw - bpw) <= 0.15
        assert pb.total_bytes / (1024**3) <= rec.max_total_gib
        assert pb.non_ple_bytes / (1024**3) <= rec.max_active_non_ple_gib
        prev_total, prev_ple, prev_uref = pb.total_bytes, pb.ple_bytes, rec.u_ref

        payload = rec.to_dict()
        assert payload["routing"]["probit_default_enabled"] is False
        assert_clean_public_text(json.dumps(payload), context=var)
        fp = rec.fingerprint()
        assert len(fp) == 64
        assert fp == resolve_recipe(bpw + 0.02).fingerprint()
        fps.add(fp)
    assert len(fps) == 4


def test_unified_policy_rejects_unsupported_ambiguous_and_bad_geometry() -> None:
    """Resolver fails closed on out-of-range rates, ties, bad floats, and any geometry mismatch."""
    for bad in (0.0, -3.3, float("nan"), float("inf"), 2.5, 3.75, 7.0):
        with pytest.raises(ValueError) as exc:
            resolve_recipe(bad)
        assert find_forbidden_public_terms(str(exc.value)) == []

    # Midpoint between 3.3 and 4.2 with wide tolerance must report both tied variants.
    with pytest.raises(ValueError, match=r"3\.3bpw, 4\.2bpw"):
        resolve_recipe(3.75, tolerance_bpw=0.5)

    for bad_geom in (
        ModelGeometry(arch_id="other_moe", n_layers=40),
        ModelGeometry(n_layers=32),
        ModelGeometry(total_params=10_000_000_000),
        ModelGeometry(max_groups=4),
    ):
        with pytest.raises(ValueError, match="unsupported geometry"):
            resolve_recipe(4.2, bad_geom)
        with pytest.raises(ValueError, match="unsupported geometry"):
            resolve_recipe(4.2).predicted_bytes(bad_geom)


def test_pinned_v1_fingerprints_and_bpw_dry_run_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Shipped v1 presets keep exact pre-PR fingerprints and expose clean policy in --bpw --dry-run."""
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
    for preset_name, expected_fp in _PINNED_V1_FINGERPRINTS.items():
        cfg = load_config(PRESETS_DIR / preset_name, site=pin_prof)
        assert cfg.fingerprint() == expected_fp

    site_p, sv = _make_site(tmp_path)
    out_d = Path(sv["candidate_root"]) / "dry_42"
    rc = cli.main(
        ["run", "--bpw", "4.2", "--site", str(site_p), "--out-dir", str(out_d), "--dry-run"]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert find_forbidden_public_terms(raw_out) == []
    obj = json.loads(raw_out)
    assert obj["policy"] == {
        "schema_version": SCHEMA_VERSION,
        "norm_convention": "plus_one_bf16",
        "ple_bits": None,
        "trunk_codec": "trellis-w15",
        "trunk_group_size": 64,
        "lm_head_codec": "trellis-w15",
        "lm_head_group_size": 64,
        "bf16_prefix_layers": 0,
        "aux_codec": "affine",
        "aux_group_size": 64,
        "expert_calib_bundle_configured": False,
        "dense_calib_bundle_configured": False,
    }


def test_schema_v1_strict_and_v2_validation_and_run_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """v1 forbids explicit v2 keys even at legacy defaults; v2 validates/plans cleanly and blocks run."""
    site_p, sv = _make_site(tmp_path)
    cfg_v1 = load_config(PRESETS_DIR / "4.2bpw.json", site=site_p)
    assert cfg_v1.schema_version == SCHEMA_VERSION
    d_v1 = cfg_v1.to_dict()
    for v2_key in ("norm_convention", "trunk_codec", "bf16_prefix_layers", "ple_bits"):
        assert v2_key not in d_v1["dense"]
    assert "expert_calib_bundle" not in d_v1["calib"]
    assert "dense_calib_bundle" not in d_v1["calib"]

    # v1 must reject explicit v2 keys even when carrying legacy default values.
    for mut in (
        lambda r: r["dense"].__setitem__("norm_convention", "plus_one_bf16"),
        lambda r: r["dense"].__setitem__("trunk_codec", "trellis-w15"),
        lambda r: r["dense"].__setitem__("bf16_prefix_layers", 0),
        lambda r: r["dense"].__setitem__("ple_bits", None),
        lambda r: r["calib"].__setitem__("expert_calib_bundle", None),
        lambda r: r["dense"].__setitem__("norm_convention", "zero_centred"),
    ):
        raw_v1_mix = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
        mut(raw_v1_mix)
        with pytest.raises(ValueError, match="schema_version=1 forbids"):
            parse_config(raw_v1_mix, site=site_p)

    # v2 valid configs for both trellis-w15 (4.2bpw) and affine + bf16_prefix=6 (5.1bpw).
    raw_v2_42 = _make_v2_raw_from_preset("4.2bpw.json", 4.2)
    bundle_path = str(Path(sv["calib_root"]) / "onpolicy_bundle.json")
    raw_v2_42["calib"]["expert_calib_bundle"] = bundle_path
    cfg_v2_42 = parse_config(raw_v2_42, site=site_p)
    assert cfg_v2_42.schema_version == UNIFIED_SCHEMA_VERSION
    assert cfg_v2_42.dense.norm_convention == "zero_centred"
    assert cfg_v2_42.dense.ple_bits == 4
    assert cfg_v2_42.fingerprint() != cfg_v1.fingerprint()

    raw_v2_51 = _make_v2_raw_from_preset("4.2bpw.json", 5.1)
    cfg_v2_51 = parse_config(raw_v2_51, site=site_p)
    assert cfg_v2_51.dense.trunk_codec == "affine"
    assert cfg_v2_51.dense.bf16_prefix_layers == 6
    assert cfg_v2_51.dense.ple_bits == 5
    assert cfg_v2_51.fingerprint() != cfg_v2_42.fingerprint()

    # Changing any v2 policy field must change fingerprint.
    raw_v2_51_prefix4 = copy.deepcopy(raw_v2_51)
    raw_v2_51_prefix4["dense"]["bf16_prefix_layers"] = 4
    assert parse_config(raw_v2_51_prefix4, site=site_p).fingerprint() != cfg_v2_51.fingerprint()

    # v2 fail-closed invariants: plus_one_bf16 norm, missing ple_bits, bad affine group_size, prefix > n_layers.
    for mut in (
        lambda r: r["dense"].__setitem__("norm_convention", "plus_one_bf16"),
        lambda r: r["dense"].__setitem__("norm_convention", "plus_one"),
        lambda r: r["dense"].__setitem__("ple_bits", None),
        lambda r: r["dense"].__setitem__("ple_bits", 7),
        lambda r: r["dense"].__setitem__("trunk_group_size", 128),
        lambda r: r["dense"].__setitem__("bf16_prefix_layers", 41),
        lambda r: r["calib"].__setitem__("dense_calib_bundle", "relative/bundle.json"),
        lambda r: r["calib"].__setitem__("expert_calib_bundle", str(tmp_path / "outside.json")),
    ):
        bad = copy.deepcopy(raw_v2_51)
        mut(bad)
        with pytest.raises(ValueError):
            parse_config(bad, site=site_p)

    raw_v3 = copy.deepcopy(raw_v2_51)
    raw_v3["schema_version"] = 3
    with pytest.raises(ValueError, match="schema_version"):
        parse_config(raw_v3, site=site_p)

    with pytest.raises(ValueError, match="must be 64"):
        DenseConfig(
            stage_a_dir="/a",
            expert_arm="exp",
            ple_arm="ple",
            lm_head_codec="affine",
            lm_head_group_size=32,
        )

    with pytest.raises(ValueError, match="aux_codec"):
        DenseConfig(
            stage_a_dir="/a",
            expert_arm="exp",
            ple_arm="ple",
            aux_codec="trellis-w15",
        )

    # CLI validate and plan surface the typed policy summary cleanly, while run fails closed.
    cfg_v2_file = tmp_path / "v2_51.json"
    cfg_v2_file.write_text(json.dumps(raw_v2_51, indent=2), encoding="utf-8")
    assert cli.main(["validate", "--config", str(cfg_v2_file), "--site", str(site_p)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True
    assert val_out["policy"]["norm_convention"] == "zero_centred"
    assert val_out["policy"]["trunk_codec"] == "affine"
    assert val_out["policy"]["bf16_prefix_layers"] == 6
    assert val_out["policy"]["ple_bits"] == 5

    assert cli.main(["plan", "--config", str(cfg_v2_file), "--site", str(site_p)]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["policy"] == val_out["policy"]
    assert find_forbidden_public_terms(json.dumps(plan_out["policy"])) == []

    for stage in ("experts", "dense", "all"):
        rc = cli.main(
            [
                "run",
                "--config",
                str(cfg_v2_file),
                "--site",
                str(site_p),
                "--out-dir",
                str(Path(sv["candidate_root"]) / f"v2_{stage}"),
                "--stage",
                stage,
                "--dry-run",
            ]
        )
        assert rc == 0
        run_out = json.loads(capsys.readouterr().out)
        if stage in ("dense", "all"):
            assert run_out["inprocess_dense"]["policy"] == val_out["policy"]


def test_calib_bundle_validation_decontamination_and_security(tmp_path: Path) -> None:
    """Calibration bundle enforces hashes, integer bounds, containment, and non-vacuous n-gram audit."""
    rng = np.random.default_rng(12345)
    cal_tokens = rng.integers(100, 50_000, size=(4, DOC_LEN), dtype=np.int64)
    # Include a valid chat special token (> 248046, < VOCAB, not in SPECIAL_FLAG_CHANGED_IDS).
    cal_tokens[0, 0] = 248_047
    ev_tokens_2d = rng.integers(60_000, 120_000, size=(3, DOC_LEN), dtype=np.int64)
    ev_tokens_1d = rng.integers(130_000, 180_000, size=(64,), dtype=np.int64)
    ev_2d_path = tmp_path / "eval_public.npz"
    ev_1d_path = tmp_path / "eval_chat_1d.npy"
    np.savez(ev_2d_path, input_ids=ev_tokens_2d)
    np.save(ev_1d_path, ev_tokens_1d)

    for fmt in (".npz", ".npy", ".u32"):
        sub = tmp_path / f"ok_{fmt[1:]}"
        mp = _write_calib_bundle(sub, tokens=cal_tokens, fmt=fmt)
        meta, ids = validate_calib_bundle(
            mp, eval_exclusion_paths=(ev_2d_path, ev_1d_path), allowed_read_roots=(tmp_path,)
        )
        assert meta.bundle_id == "onpolicy_e_ap_v1"
        assert meta.n_seqs == 4
        assert meta.window_len == DOC_LEN
        assert meta.decontamination_audited is True
        assert len(meta.eval_exclusion_sha256) == 2
        assert dict(meta.domain_mixture) == {"code": 2, "text": 2}
        assert np.array_equal(ids, cal_tokens)
        d_meta = meta.to_dict()
        assert d_meta["decontamination_audited"] is True
        assert len(d_meta["eval_exclusion_sha256"]) == 2

    # Missing eval exclusions fails closed by default; explicit allow_unaudited marks metadata.
    mp_un = _write_calib_bundle(tmp_path / "unaudited", tokens=cal_tokens)
    with pytest.raises(ValueError, match="eval_exclusion_paths must be non-empty"):
        validate_calib_bundle(mp_un, allowed_read_roots=(tmp_path,))
    meta_un, _ = validate_calib_bundle(mp_un, allowed_read_roots=(tmp_path,), allow_unaudited=True)
    assert meta_un.decontamination_audited is False
    assert meta_un.eval_exclusion_sha256 == ()

    # Bad ngram_n bounds fail closed.
    for bad_n in (0, -1, DOC_LEN + 1):
        with pytest.raises(ValueError, match="ngram_n"):
            validate_calib_bundle(
                mp_un,
                eval_exclusion_paths=(ev_2d_path,),
                allowed_read_roots=(tmp_path,),
                ngram_n=bad_n,
            )

    # Empty or undersized eval exclusion corpora fail closed.
    ev_empty = tmp_path / "ev_empty.npy"
    np.save(ev_empty, np.empty((0, DOC_LEN), dtype=np.int64))
    with pytest.raises(ValueError, match="non-empty"):
        validate_calib_bundle(
            mp_un, eval_exclusion_paths=(ev_empty,), allowed_read_roots=(tmp_path,)
        )
    ev_short = tmp_path / "ev_short.npy"
    np.save(ev_short, np.arange(8, dtype=np.int64))
    with pytest.raises(ValueError, match="sequence length"):
        validate_calib_bundle(
            mp_un, eval_exclusion_paths=(ev_short,), allowed_read_roots=(tmp_path,)
        )

    # Multi-split eval exclusion .npz (like public_kld_blocks512.npz) validates and audits all splits.
    ev_multi_a = rng.integers(180_000, 200_000, size=(2, DOC_LEN), dtype=np.int32)
    ev_multi_b = rng.integers(200_000, 220_000, size=(2, DOC_LEN), dtype=np.int32)
    ev_multi_path = tmp_path / "public_kld_blocks512.npz"
    np.savez(ev_multi_path, wikitext2_test=ev_multi_a, flores_zh=ev_multi_b)
    meta_m, _ = validate_calib_bundle(
        mp_un, eval_exclusion_paths=(ev_multi_path,), allowed_read_roots=(tmp_path,)
    )
    assert meta_m.decontamination_audited is True
    leaky_multi = cal_tokens.copy()
    leaky_multi[3, 12:28] = ev_multi_b[1, 30:46]
    mp_leak_m = _write_calib_bundle(tmp_path / "leak_multi", tokens=leaky_multi)
    with pytest.raises(ValueError, match="overlapping 16-grams"):
        validate_calib_bundle(
            mp_leak_m, eval_exclusion_paths=(ev_multi_path,), allowed_read_roots=(tmp_path,)
        )

    # 1D and 2D eval overlap both fail closed.
    leaky_2d = cal_tokens.copy()
    leaky_2d[2, 20:36] = ev_tokens_2d[1, 40:56]
    mp_leak2 = _write_calib_bundle(tmp_path / "leak2", tokens=leaky_2d)
    with pytest.raises(ValueError, match="overlapping 16-grams"):
        validate_calib_bundle(
            mp_leak2, eval_exclusion_paths=(ev_2d_path,), allowed_read_roots=(tmp_path,)
        )
    leaky_1d = cal_tokens.copy()
    leaky_1d[1, 10:26] = ev_tokens_1d[5:21]
    mp_leak1 = _write_calib_bundle(tmp_path / "leak1", tokens=leaky_1d)
    with pytest.raises(ValueError, match="overlapping 16-grams"):
        validate_calib_bundle(
            mp_leak1, eval_exclusion_paths=(ev_1d_path,), allowed_read_roots=(tmp_path,)
        )

    # SHA-256 mismatch, domain sum mismatch, unknown generation key fail closed.
    mp_bad_sha = _write_calib_bundle(tmp_path / "bad_sha", tokens=cal_tokens, override_sha="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_calib_bundle(mp_bad_sha, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    mp_bad_mix = _write_calib_bundle(
        tmp_path / "bad_mix", tokens=cal_tokens, domain_mixture={"code": 1, "text": 1}
    )
    with pytest.raises(ValueError, match="domain_mixture sum"):
        validate_calib_bundle(mp_bad_mix, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    mp_bad_gen = _write_calib_bundle(
        tmp_path / "bad_gen",
        tokens=cal_tokens,
        extra_fields={"generation": {"seed": 1, "temperature": 0.7, "top_p": 0.9, "extra": 1}},
    )
    with pytest.raises(ValueError, match="generation has unknown keys"):
        validate_calib_bundle(mp_bad_gen, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    # Lossy float/bool dtypes and signed/unsigned boundary overflows fail closed before casting.
    float_toks = cal_tokens.astype(np.float64) + 0.5
    mp_float = _write_calib_bundle(tmp_path / "float_toks", tokens=float_toks, raw_dtype=True)
    with pytest.raises(ValueError, match="integer dtype"):
        validate_calib_bundle(mp_float, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    bool_toks = np.ones((4, DOC_LEN), dtype=np.bool_)
    mp_bool = _write_calib_bundle(tmp_path / "bool_toks", tokens=bool_toks, raw_dtype=True)
    with pytest.raises(ValueError, match="integer dtype"):
        validate_calib_bundle(mp_bool, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    td_toks = cal_tokens.astype("timedelta64[ns]")
    mp_td = _write_calib_bundle(tmp_path / "td_toks", tokens=td_toks, raw_dtype=True)
    with pytest.raises(ValueError, match="integer dtype"):
        validate_calib_bundle(mp_td, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    ev_td = tmp_path / "ev_td.npy"
    np.save(ev_td, ev_tokens_1d.astype("timedelta64[ns]"))
    with pytest.raises(ValueError, match="integer dtype"):
        validate_calib_bundle(mp_un, eval_exclusion_paths=(ev_td,), allowed_read_roots=(tmp_path,))

    neg_toks = cal_tokens.copy()
    neg_toks[0, 1] = -1
    mp_neg = _write_calib_bundle(tmp_path / "neg_toks", tokens=neg_toks)
    with pytest.raises(ValueError, match="out of vocab"):
        validate_calib_bundle(mp_neg, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    u64_toks = cal_tokens.astype(np.uint64)
    u64_toks[0, 1] = np.uint64((1 << 63) + 7)
    mp_u64 = _write_calib_bundle(tmp_path / "u64_toks", tokens=u64_toks, raw_dtype=True)
    with pytest.raises(ValueError, match="out of vocab"):
        validate_calib_bundle(mp_u64, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    # Chat/thinking specials (e.g. <|endoftext|>, <|im_start|>, <think>) are valid by default
    # for on-policy calibration bundles; opt-in check_forbidden_specials=True rejects them, and
    # out-of-vocab IDs always fail closed.
    chat_toks = cal_tokens.copy()
    chat_toks[0, 10:15] = [248_044, 248_045, 248_046, 248_068, 248_069]
    mp_chat = _write_calib_bundle(tmp_path / "tok_chat_specials", tokens=chat_toks)
    _, ids_chat = validate_calib_bundle(
        mp_chat, allowed_read_roots=(tmp_path,), allow_unaudited=True
    )
    assert np.array_equal(ids_chat, chat_toks)
    for bad_id in (FORBIDDEN_IN_DOCS[0], SPECIAL_FLAG_CHANGED_IDS[0]):
        t_bad = cal_tokens.copy()
        t_bad[0, 10] = bad_id
        mp_b = _write_calib_bundle(tmp_path / f"tok_{bad_id}", tokens=t_bad)
        with pytest.raises(ValueError, match="forbidden token"):
            validate_calib_bundle(
                mp_b,
                allowed_read_roots=(tmp_path,),
                allow_unaudited=True,
                check_forbidden_specials=True,
            )
    t_oov = cal_tokens.copy()
    t_oov[0, 10] = VOCAB
    mp_oov = _write_calib_bundle(tmp_path / f"tok_{VOCAB}", tokens=t_oov)
    with pytest.raises(ValueError, match="out of vocab"):
        validate_calib_bundle(mp_oov, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    # Path traversal and symlink escaping bundle dir to another allowed root both fail closed.
    mp_trav = _write_calib_bundle(tmp_path / "trav", tokens=cal_tokens)
    raw_t = json.loads(mp_trav.read_text(encoding="utf-8"))
    raw_t["tokens_file"] = "../escape.npz"
    mp_trav.write_text(json.dumps(raw_t), encoding="utf-8")
    with pytest.raises(ValueError, match="safe relative path"):
        validate_calib_bundle(mp_trav, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    other_dir = tmp_path / "other_allowed"
    other_dir.mkdir()
    outside_npz = other_dir / "outside.npz"
    np.savez(outside_npz, input_ids=cal_tokens)
    b_sym = tmp_path / "sym_bundle" / "bundle"
    b_sym.mkdir(parents=True)
    (b_sym / "tokens.npz").symlink_to(outside_npz)
    mp_sym = b_sym / "bundle.json"
    mp_sym.write_text(
        json.dumps(
            {
                "schema_version": CALIB_BUNDLE_SCHEMA_VERSION,
                "bundle_id": "sym_escape",
                "tokens_file": "tokens.npz",
                "tokens_sha256": hashlib.sha256(outside_npz.read_bytes()).hexdigest(),
                "n_seqs": 4,
                "window_len": DOC_LEN,
                "domain_mixture": {"code": 2, "text": 2},
                "tokenizer_revision": "qwen4-35b-a3b-r1",
                "generation": {"seed": 1, "temperature": 0.7, "top_p": 0.95},
                "source_license": "Apache-2.0",
                "source_provenance": "test",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink"):
        validate_calib_bundle(mp_sym, allowed_read_roots=(tmp_path,), allow_unaudited=True)

    # System temp paths fail closed via check_not_tmp.
    with pytest.raises(ValueError, match="forbidden tmp root"):
        validate_calib_bundle(Path(tempfile.gettempdir()) / "bundle.json", allow_unaudited=True)
