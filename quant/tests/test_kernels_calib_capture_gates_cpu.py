"""CPU regression tests for split gates, kernel loader/cache security, calib, and capture IO."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from erallm_quant import calib, capture, hessian, hin, kernels, mckp, seq
from erallm_quant.capture import forward as capture_forward
from erallm_quant.config import PKG_DIR

MAX_LINES = 800

FROZEN_KERNEL_SHA256: dict[str, str] = {
    "FV_KERNEL_CORE": "e47e5e8b7b48297a977bf6e862dd7537a93250d6d8618dc4b0c6262be0d178ce",
    "FV_LAUNCHER_SRC": "2c4d4f64012dd27245ed74f4df6f6c1748b250483ecec1cff5df089a01611b17",
    "FV_CPU_EMU_DRIVER": "5d271a6c5f3d1a76ad6930b281a84c3981ee1d2b7c393caf2decbc49d99a554f",
    "FWHT_CUDA_SRC": "b66e37246bfd319c0d9eb0c6a5f5dbe5f794854bde466bb65a3e881cb1e0ceb0",
    "FWHT_CPP_DECL": "a263e899ed21a134826aa95023b2bd39702d19938a93578d9e390776e7b3ee65",
    "QP_CPP_SRC": "858f345f64e2ffd4bb428486d5193683307fc4fba1a9194c2abf8481719c439b",
    "FV128_KERNEL_CORE": "09c2975507aa5146aa74c8b5361456e57b7076538357e847b2f2c99ea487d9a5",
    "FV128_LAUNCHER_SRC": "338b101918780d849c1909843d10e79be4e495c63051653d663a1eb93cbc0df4",
    "VITERBI_NG_CUDA_SRC": "b90c10fcbb668af4a7f3b39b5ee62e989c66eea18a876d0ab26e739336398c41",
}
FROZEN_FV_SOURCE_MD5 = "a65186df32f9cd05f59b9f10e63e81e1"


def test_all_quant_py_and_kernel_csrc_at_most_800_lines() -> None:
    """Every source .py and kernel csrc file under erallm_quant/ (and test file) is <= 800 lines."""
    csrc_dir = PKG_DIR / "kernels" / "csrc"
    assert csrc_dir.is_dir(), f"missing kernel csrc dir: {csrc_dir}"
    quant_root = PKG_DIR.parent.parent
    checked = 0
    oversized: list[str] = []
    for path in sorted(quant_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(quant_root)
        if "__pycache__" in rel.parts or any(part.startswith(".") for part in rel.parts):
            continue
        in_csrc = "csrc" in rel.parts and "kernels" in rel.parts
        if path.suffix != ".py" and not in_csrc:
            continue
        n_lines = path.read_bytes().count(b"\n")
        checked += 1
        if n_lines > MAX_LINES:
            oversized.append(f"{rel}: {n_lines} lines (> {MAX_LINES})")
    assert checked >= 75
    assert oversized == [], "files exceeding 800 lines:\n" + "\n".join(oversized)


def test_kernel_csrc_sha256sums_and_frozen_presplit_byte_identity() -> None:
    """kernels/csrc/SHA256SUMS.json matches files on disk and loaded strings match frozen SHA-256 digests."""
    csrc_dir = PKG_DIR / "kernels" / "csrc"
    sums_path = csrc_dir / "SHA256SUMS.json"
    assert sums_path.is_file()
    manifest = json.loads(sums_path.read_text(encoding="utf-8"))
    assert set(manifest.keys()) == set(kernels.KERNEL_SOURCE_FILES.values())

    disk_src_files = sorted(
        p.name for p in csrc_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.json"
    )
    assert disk_src_files == sorted(manifest.keys())
    assert kernels.verify_kernel_sources_sha256() == manifest

    for attr, expected_sha in FROZEN_KERNEL_SHA256.items():
        loaded = getattr(kernels, attr)
        actual_sha = hashlib.sha256(loaded.encode("utf-8")).hexdigest()
        assert actual_sha == expected_sha, f"{attr} sha256 drifted"
        if attr in kernels.KERNEL_SOURCE_FILES:
            fname = kernels.KERNEL_SOURCE_FILES[attr]
            assert manifest[fname] == expected_sha

    assert kernels.fv_source_md5() == FROZEN_FV_SOURCE_MD5


def test_static_privacy_guard() -> None:
    """Every file under erallm_quant/ has zero hits for forbidden host, user, or tmp literals."""
    forbidden = (
        "/" + "mnt/",
        "/" + "home/",
        "/" + "Users/",
        "fan" + "zzzd",
        "omar" + "chy",
        "evo" + "stack",
        "evo" + "quant",
        "/" + "tmp/",
    )
    scanned = 0
    hits: list[str] = []
    for path in sorted(PKG_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(PKG_DIR)
        if "__pycache__" in rel.parts or path.suffix in (".pyc", ".pyo"):
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for tok in forbidden:
                if tok in line:
                    hits.append(f"{rel}:{lineno}: matched {tok!r}")
    assert scanned >= 70
    assert hits == [], "privacy guard hits:\n" + "\n".join(hits)


def test_public_kld_archive_requires_at_least_one_16gram(tmp_path: Path) -> None:
    """Empty or short public_kld_npz archives with zero 16-grams are rejected by all calib loaders."""
    infra_dir = tmp_path / "infra"
    infra_dir.mkdir()
    dom_arr = np.broadcast_to(np.arange(512, dtype=np.int64)[None, :], (256, 512))
    ml_arr = np.broadcast_to(np.arange(512, dtype=np.int64)[None, :], (368, 512))
    np.savez_compressed(
        infra_dir / "calib4x_ml_ids.npz",
        wiki=dom_arr,
        code=dom_arr,
        chat=dom_arr,
        math=dom_arr,
        longctx=dom_arr,
        prose=dom_arr,
        multilingual=ml_arr,
    )

    empty_npz = tmp_path / "empty_kld.npz"
    np.savez(empty_npz)
    with pytest.raises(ValueError, match="16-gram"):
        calib._load_public_kld_16grams(empty_npz, allowed_read_roots=(tmp_path,))
    with pytest.raises(ValueError, match="16-gram"):
        calib.select_calib_sequences_audited(
            infra_dir,
            4,
            window_len=512,
            verify_leakage=False,
            public_kld_npz=empty_npz,
            allowed_read_roots=(tmp_path,),
        )
    with pytest.raises(ValueError, match="16-gram"):
        calib.select_calib_sequences_domain_ordered(
            infra_dir,
            4,
            window_len=512,
            verify_leakage=False,
            public_kld_npz=empty_npz,
            allowed_read_roots=(tmp_path,),
        )

    short_npz = tmp_path / "short_kld.npz"
    np.savez(
        short_npz,
        short=np.arange(30, dtype=np.int64).reshape(2, 15),
        zero_rows=np.empty((0, 512), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="16-gram"):
        calib._load_public_kld_16grams(short_npz, allowed_read_roots=(tmp_path,))
    with pytest.raises(ValueError, match="16-gram"):
        calib.select_calib_sequences_domain_ordered(
            infra_dir,
            4,
            window_len=512,
            verify_leakage=False,
            public_kld_npz=short_npz,
            allowed_read_roots=(tmp_path,),
        )

    valid_npz = tmp_path / "one_16gram.npz"
    np.savez(valid_npz, blocks=np.arange(16, dtype=np.int64).reshape(1, 16))
    grams = calib._load_public_kld_16grams(valid_npz, allowed_read_roots=(tmp_path,))
    assert len(grams) == 1


def test_validate_text_config_synthetic_and_mismatches(tmp_path: Path) -> None:
    """validate_text_config / validate_model_config validate geometry and reject mismatches and symlink escapes."""
    raw_ok = {"model_type": capture.MODEL_TYPE, "text_config": copy.deepcopy(capture.Q4_35B_CFG)}
    tc = capture.validate_text_config(raw_ok)
    assert tc["hidden_size"] == capture.HID
    assert capture.validate_text_config(capture.Q4_35B_CFG) == tc

    mdir = tmp_path / "model_cfg"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps(raw_ok), encoding="utf-8")
    assert capture.validate_model_config(mdir) == tc
    assert capture.validate_model_config(mdir, allowed_read_roots=(tmp_path,)) == tc

    for mutator in (
        lambda d: d["text_config"].__setitem__("hidden_size", 1024),
        lambda d: d["text_config"].__setitem__("num_experts", 128),
        lambda d: d["text_config"].__setitem__("ple_layer_ids", [1]),
        lambda d: d["text_config"].__setitem__("output_gate_type", "silu"),
        lambda d: d["text_config"].__setitem__("layer_types", ["linear_attention"] * 10),
    ):
        bad = copy.deepcopy(raw_ok)
        mutator(bad)
        with pytest.raises(ValueError):
            capture.validate_text_config(bad)

    outside = tmp_path / "outside_secret"
    outside.mkdir()
    ext_cfg = outside / "config.json"
    ext_cfg.write_text(json.dumps(raw_ok), encoding="utf-8")
    esc_dir = tmp_path / "esc_model"
    esc_dir.mkdir()
    (esc_dir / "config.json").symlink_to(ext_cfg)
    with pytest.raises(ValueError, match="allowed_read_roots"):
        capture.validate_model_config(esc_dir)
    with pytest.raises(ValueError, match="allowed_read_roots"):
        capture.validate_model_config(esc_dir, allowed_read_roots=(esc_dir,))


def test_sharded_safetensors_reader_guards_and_embed(tmp_path: Path) -> None:
    """ShardedSafetensorsReader rejects symlink/traversal shard escapes and non-finite BF16 embeddings."""
    rng = np.random.default_rng(1208)
    emb_u16 = capture.f32_to_bf16_u16(rng.standard_normal((32, 16)).astype(np.float32) * 0.25)
    w1_u16 = capture.f32_to_bf16_u16(rng.standard_normal((8, 16)).astype(np.float32) * 0.25)

    mdir = tmp_path / "sharded_model"
    mdir.mkdir()
    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    capture.write_safetensors_file(
        mdir / s1, {"model.language_model.embed_tokens.weight": (emb_u16, "BF16")}
    )
    capture.write_safetensors_file(mdir / s2, {"layer0.w_bf16": (w1_u16, "BF16")})
    (mdir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.language_model.embed_tokens.weight": s1,
                    "layer0.w_bf16": s2,
                },
            }
        ),
        encoding="utf-8",
    )
    with capture.open_bf16_reader(mdir, allowed_read_roots=(tmp_path,)) as rdr:
        rows = np.array([29, 0, 5, 5, 31, 1, 2, 15, 0], dtype=np.int64)
        got = rdr.read_rows_2d(
            "model.language_model.embed_tokens.weight",
            rows,
            expected_dtype="BF16",
            coalesce_gap_bytes=32,
            max_chunk_bytes=96,
        )
        np.testing.assert_array_equal(got, emb_u16[rows])
        h = capture.embed_bf16_tokens(
            rdr, np.array([[0, 5, 31], [7, 7, 1]], dtype=np.int64), hc_count=4
        )
        assert h.shape == (2, 3, 64)

    outside = tmp_path / "outside_shards"
    outside.mkdir()
    capture.write_safetensors_file(outside / "secret.safetensors", {"x": (w1_u16, "BF16")})

    sym_dir = tmp_path / "sym_escape"
    sym_dir.mkdir()
    (sym_dir / "shard_link.safetensors").symlink_to(outside / "secret.safetensors")
    (sym_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "shard_link.safetensors"}}), encoding="utf-8"
    )
    with (
        capture.open_bf16_reader(sym_dir) as r_esc,
        pytest.raises(ValueError, match="allowed_read_roots"),
    ):
        r_esc.read_tensor("x", "BF16")

    trav_dir = tmp_path / "trav_escape"
    trav_dir.mkdir()
    (trav_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "../outside_shards/secret.safetensors"}}), encoding="utf-8"
    )
    with (
        capture.open_bf16_reader(trav_dir) as r_trav,
        pytest.raises(ValueError, match="escapes model_dir"),
    ):
        r_trav.read_tensor("x", "BF16")

    bad_emb = emb_u16.copy()
    bad_emb[3, 2] = np.uint16(0x7FC0)
    bad_dir = tmp_path / "bad_emb"
    bad_dir.mkdir()
    capture.write_safetensors_file(
        bad_dir / "model.safetensors",
        {"model.language_model.embed_tokens.weight": (bad_emb, "BF16")},
    )
    with (
        capture.open_bf16_reader(bad_dir) as r_bad,
        pytest.raises(ValueError, match="non-finite"),
    ):
        capture.embed_bf16_tokens(r_bad, np.array([[0, 3]], dtype=np.int64), hc_count=4)


def test_write_safetensors_validates_dtype_byteorder_and_declared_type(tmp_path: Path) -> None:
    """write_safetensors_file rejects dtype mismatches, big-endian arrays, and unsupported types."""
    out_p = tmp_path / "bad.safetensors"
    for arr, st_dt in (
        (np.zeros((2, 4), dtype=np.float32), "BF16"),
        (np.zeros((2, 4), dtype=np.int32), "F32"),
        (np.zeros((2, 4), dtype=np.int16), "BF16"),
        (np.zeros((2, 4), dtype=np.float64), "F32"),
        (np.zeros((2, 4), dtype=np.uint16), "F16"),
    ):
        with pytest.raises(ValueError, match=r"dtype|match"):
            capture.write_safetensors_file(out_p, {"t": (arr, st_dt)})
        assert not out_p.exists()

    for arr, st_dt in (
        (np.array([1.0, 2.0], dtype=">f4"), "F32"),
        (np.array([0x3F80, 0x4000], dtype=">u2"), "BF16"),
        (np.array([1, 2], dtype=">i8"), "I64"),
    ):
        with pytest.raises(ValueError, match=r"byte order|little-endian"):
            capture.write_safetensors_file(out_p, {"t": (arr, st_dt)})
        assert not out_p.exists()

    with pytest.raises(ValueError, match="ndarray"):
        capture.write_safetensors_file(out_p, {"t": ([1.0, 2.0], "F32")})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="unsupported"):
        capture.write_safetensors_file(out_p, {"t": (np.zeros(2, dtype=np.float64), "F64")})

    good_dir = tmp_path / "good_st"
    good_dir.mkdir()
    a_bf16 = np.array([[0x3F80, 0x4000]], dtype="<u2")
    a_f32 = np.array([1.25, -2.5], dtype="<f4")
    a_u8 = np.array([0, 7, 255], dtype=np.uint8)
    capture.write_safetensors_file(
        good_dir / "model.safetensors",
        {"bf": (a_bf16, "BF16"), "f": (a_f32, "F32"), "b": (a_u8, "U8")},
    )
    with capture.open_bf16_reader(good_dir) as rdr:
        assert rdr.read_tensor("bf", "BF16").tobytes() == a_bf16.tobytes()
        assert rdr.read_tensor("f", "F32").tobytes() == a_f32.tobytes()
        assert rdr.read_tensor("b", "U8").tobytes() == a_u8.tobytes()


def test_capture_defaults_and_seq_affine_helpers_cpu() -> None:
    """propagate_bf16_layer defaults, router grouping, and seq affine helpers behave cleanly on CPU."""
    sig = inspect.signature(capture.propagate_bf16_layer)
    assert sig.parameters["mb"].default == 6
    assert sig.parameters["in_place"].default is False
    seen: dict[str, object] = {}

    def _fake_prop(l_idx: int, h_u16: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        seen.update(kwargs)
        return h_u16 + 1 if not kwargs["in_place"] else h_u16

    buf = np.zeros((2, 4), dtype=np.uint16)
    with mock.patch.object(capture_forward, "propagate_layer_u16", side_effect=_fake_prop):
        res = capture.propagate_bf16_layer(0, buf, None, {}, {}, None, "cpu")
    assert seen["mb"] == 6
    assert seen["in_place"] is False
    assert seen["delta"] is True
    np.testing.assert_array_equal(buf, np.zeros((2, 4), dtype=np.uint16))
    np.testing.assert_array_equal(res, np.ones((2, 4), dtype=np.uint16))

    pairs, r_gu, r_dn = mckp.pair_grid_def("grid_5pair_gu4to5_dn4to6")
    assert (r_gu, r_dn) == ((4, 5), (4, 5, 6))
    rng = np.random.default_rng(7)
    costs = mckp.combine_costs(
        rng.uniform(0.1, 1.0, (8, len(pairs))), rng.uniform(0.1, 1.0, (8, len(pairs))), 1.0, 2.0
    )
    choices, opt_cost, ng = mckp.solve_layer_mckp(costs, pairs, target_units=104, max_groups=8)
    assert sum(2 * kg + kd for kg, kd in choices) == 104
    assert ng <= 8 and opt_cost > 0.0

    r_idx, r_w, counts = capture.group_router_assignments(
        np.array([[0, 2], [2, 1], [0, 1]], dtype=np.int64),
        np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=np.float32),
        n_experts=4,
    )
    np.testing.assert_array_equal(counts, np.array([2, 2, 2, 0]))
    np.testing.assert_array_equal(r_idx[0], np.array([0, 2]))
    np.testing.assert_allclose(r_w[2], np.array([0.4, 0.7], dtype=np.float32))

    assert seq._infer_affine_gs_bits(16, 2, 64) == (64, 4)
    assert seq._infer_affine_gs_bits(32, 2, 64) == (64, 8)
    w_u32 = np.zeros((2, 4), dtype=np.uint32)
    sc_u16 = capture.f32_to_bf16_u16(np.ones((2, 1), dtype=np.float32))
    bi_u16 = capture.f32_to_bf16_u16(np.full((2, 1), 0.5, dtype=np.float32))
    dq = seq.dequant_affine_to_f32(w_u32, sc_u16, bi_u16, bits=4, group_size=32)
    assert dq.shape == (2, 32)
    np.testing.assert_allclose(dq, 0.5)


def test_kernel_build_dir_rejects_forbidden_zones_and_child_symlinks(tmp_path: Path) -> None:
    """Kernel build dir rejects structural forbidden zones and child symlinks before load_inline."""
    for kname in ("fwht128", "simplex_qp", "fast_viterbi", "triton_gdn", "fast_viterbi_triton"):
        with pytest.raises(ValueError, match=r"forbidden|overlaps"):
            kernels.resolve_kernel_cache_dir(kname, cache_dir=PKG_DIR / "_evil_cache")

    allowed_base = tmp_path / "allowed_ext"
    allowed_base.mkdir()
    outside_target = tmp_path / "outside_escape"
    outside_target.mkdir()

    fake_load_inline = mock.MagicMock(
        side_effect=AssertionError("load_inline must not run on symlink escape")
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.15.0"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.4")  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("torch.utils")
    fake_ce = types.ModuleType("torch.utils.cpp_extension")
    fake_ce.load_inline = fake_load_inline  # type: ignore[attr-defined]
    fake_utils.cpp_extension = fake_ce  # type: ignore[attr-defined]
    fake_torch.utils = fake_utils  # type: ignore[attr-defined]
    mod_patch = (
        {"torch.utils.cpp_extension": fake_ce}
        if "torch" in sys.modules
        else {"torch": fake_torch, "torch.utils": fake_utils, "torch.utils.cpp_extension": fake_ce}
    )

    try:
        with (
            mock.patch.dict(sys.modules, mod_patch),
            mock.patch.dict(
                os.environ, {"W3_FAST_NO_FWHT_EXT": "0", "W3_FAST_QP_NO_EXT": "0"}, clear=False
            ),
        ):
            (allowed_base / "w3_fwht128_v2").symlink_to(outside_target)
            kernels.reset_kernel_cache("fwht128")
            with pytest.raises(ValueError, match="symlink"):
                kernels.load_kernel(
                    "fwht128", cache_dir=allowed_base, allowed_cache_roots=(allowed_base,)
                )
            assert fake_load_inline.call_count == 0

            (allowed_base / "w3_simplex_qp_v1").symlink_to(PKG_DIR)
            kernels.reset_kernel_cache("simplex_qp")
            with pytest.raises(ValueError, match="symlink"):
                kernels.load_kernel("simplex_qp", cache_dir=allowed_base)
            assert fake_load_inline.call_count == 0

            t_mod = sys.modules["torch"]
            cfgs = ((15, 4, 0),)
            tag = hashlib.md5(
                (
                    kernels.fv_source_md5()
                    + repr(cfgs)
                    + t_mod.__version__
                    + str(t_mod.version.cuda)
                ).encode()
            ).hexdigest()[:12]
            (allowed_base / f"fast_viterbi_{tag}").symlink_to(outside_target)
            kernels.reset_kernel_cache("fast_viterbi")
            with pytest.raises(ValueError, match="symlink"):
                kernels.load_kernel(
                    "fast_viterbi",
                    configs=cfgs,
                    cache_dir=allowed_base,
                    allowed_cache_roots=(allowed_base,),
                )
            assert fake_load_inline.call_count == 0
    finally:
        kernels.reset_kernel_cache()


def test_triton_kernel_loader_binds_verifies_cache_and_rejects_conflicts(tmp_path: Path) -> None:
    """Both Triton load branches enforce cache_dir/allowed_cache_roots, bind before JIT, and reject stuck knobs."""
    dir_a = (tmp_path / "triton_a").resolve()
    dir_b = (tmp_path / "triton_b").resolve()
    dir_a.mkdir()
    dir_b.mkdir()
    seen_env_at_jit: list[str | None] = []

    def _make_fake_triton(
        fixed_dir: str | None = None,
    ) -> tuple[types.ModuleType, types.ModuleType]:
        tr_mod = types.ModuleType("triton")
        tl_mod = types.ModuleType("triton.language")
        tl_mod.constexpr = object  # type: ignore[attr-defined]

        class _CacheKnob:
            @property
            def dir(self) -> str:
                return (
                    fixed_dir if fixed_dir is not None else os.environ.get("TRITON_CACHE_DIR", "")
                )

            @dir.setter
            def dir(self, value: str) -> None:
                if fixed_dir is None:
                    os.environ["TRITON_CACHE_DIR"] = value

        tr_mod.knobs = types.SimpleNamespace(cache=_CacheKnob())  # type: ignore[attr-defined]

        def _fake_jit(fn: object) -> object:
            seen_env_at_jit.append(os.environ.get("TRITON_CACHE_DIR"))
            return fn

        tr_mod.jit = _fake_jit  # type: ignore[attr-defined]
        tr_mod.language = tl_mod  # type: ignore[attr-defined]
        return tr_mod, tl_mod

    try:
        tr_ok, tl_ok = _make_fake_triton()
        for kname in ("triton_gdn", "fast_viterbi_triton"):
            kernels.reset_kernel_cache()
            with (
                mock.patch.dict(sys.modules, {"triton": tr_ok, "triton.language": tl_ok}),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("TRITON_CACHE_DIR", None)
                with pytest.raises(ValueError, match="allowed_cache_roots"):
                    kernels.load_kernel(kname, cache_dir=dir_b, allowed_cache_roots=(dir_a,))
                with pytest.raises(ValueError, match=r"TRITON_CACHE_DIR|cache_dir"):
                    kernels.load_kernel(kname, allowed_cache_roots=(dir_a,))
                with pytest.raises(ValueError, match=r"forbidden|overlaps"):
                    kernels.load_kernel(kname, cache_dir=PKG_DIR / "_triton_bad")

                seen_env_at_jit.clear()
                kern = kernels.load_kernel(kname, cache_dir=dir_a, allowed_cache_roots=(dir_a,))
                assert kern is not None
                assert seen_env_at_jit == [str(dir_a)]
                assert os.environ.get("TRITON_CACHE_DIR") == str(dir_a)

                with pytest.raises(ValueError, match="conflict"):
                    kernels.load_kernel(kname, cache_dir=dir_b, allowed_cache_roots=(dir_a, dir_b))

        tr_stuck, tl_stuck = _make_fake_triton(fixed_dir=str(dir_b))
        kernels.reset_kernel_cache()
        with (
            mock.patch.dict(sys.modules, {"triton": tr_stuck, "triton.language": tl_stuck}),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("TRITON_CACHE_DIR", None)
            with pytest.raises(ValueError, match=r"Triton cache|conflict|match"):
                kernels.load_kernel("triton_gdn", cache_dir=dir_a, allowed_cache_roots=(dir_a,))
    finally:
        kernels.reset_kernel_cache()


def test_kernel_loader_per_key_lock_concurrent_share_and_retry(tmp_path: Path) -> None:
    """Per-key locking shares one build across concurrent readers, runs distinct keys in parallel, and retries transient errors."""
    assert not hasattr(hessian, "_FWHT_TRIED")
    assert not hasattr(hessian, "_FWHT_EXT")
    assert not hasattr(hin, "_QP_EXT_TRIED")
    assert not hasattr(hin, "_QP_EXT")
    assert not hasattr(kernels, "_TRIED")

    build_started = threading.Event()
    allow_finish = threading.Event()
    build_calls = 0
    built_sentinel = object()

    def _slow_load_inline(**_kwargs: object) -> object:
        nonlocal build_calls
        build_calls += 1
        build_started.set()
        allow_finish.wait(timeout=5.0)
        return built_sentinel

    fake_ce = types.ModuleType("torch.utils.cpp_extension")
    fake_ce.load_inline = _slow_load_inline  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("torch.utils")
    fake_utils.cpp_extension = fake_ce  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.utils = fake_utils  # type: ignore[attr-defined]
    mod_patch = (
        {"torch.utils.cpp_extension": fake_ce}
        if "torch" in sys.modules
        else {"torch": fake_torch, "torch.utils": fake_utils, "torch.utils.cpp_extension": fake_ce}
    )

    kernels.reset_kernel_cache()
    try:
        with (
            mock.patch.dict(sys.modules, mod_patch),
            mock.patch.dict(
                os.environ,
                {
                    "W3_FAST_NO_FWHT_EXT": "0",
                    "W3_FAST_QP_NO_EXT": "0",
                    "TORCH_EXTENSIONS_DIR": str(tmp_path),
                },
                clear=False,
            ),
        ):
            results: list[object] = [None, None, None]

            def _worker(idx: int) -> None:
                results[idx] = hessian._load_fwht_ext()

            t0 = threading.Thread(target=_worker, args=(0,))
            t0.start()
            assert build_started.wait(timeout=5.0)
            t1 = threading.Thread(target=_worker, args=(1,))
            t2 = threading.Thread(target=_worker, args=(2,))
            t1.start()
            t2.start()
            allow_finish.set()
            for t in (t0, t1, t2):
                t.join(timeout=5.0)
            assert build_calls == 1
            assert all(r is built_sentinel for r in results)

            # Different cache keys build concurrently (barrier proves non-blocking cross-key locks).
            kernels.reset_kernel_cache()
            both_inside = threading.Barrier(2, timeout=5.0)
            mod_fwht, mod_qp = object(), object()

            def _parallel_load_inline(**kwargs: object) -> object:
                both_inside.wait()
                return mod_fwht if kwargs.get("name") == "w3_fwht128_v2" else mod_qp

            fake_ce.load_inline = _parallel_load_inline  # type: ignore[attr-defined]
            par_res: dict[str, object] = {}

            def _run_k(k: str) -> None:
                par_res[k] = kernels.load_kernel(k, cache_dir=tmp_path)

            ta = threading.Thread(target=_run_k, args=("fwht128",))
            tb = threading.Thread(target=_run_k, args=("simplex_qp",))
            ta.start()
            tb.start()
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            assert par_res.get("fwht128") is mod_fwht
            assert par_res.get("simplex_qp") is mod_qp

            # Transient build failure does not poison cache: next call retries and succeeds.
            kernels.reset_kernel_cache("simplex_qp")
            attempt = 0
            qp_ok = object()

            def _flaky_load_inline(**_kwargs: object) -> object:
                nonlocal attempt
                attempt += 1
                if attempt == 1:
                    raise RuntimeError("transient ninja lock")
                return qp_ok

            fake_ce.load_inline = _flaky_load_inline  # type: ignore[attr-defined]
            assert hin._load_qp_ext() is None
            assert "transient ninja lock" in str(kernels.last_kernel_error("simplex_qp"))
            assert hin._load_qp_ext() is qp_ok
            assert kernels.last_kernel_error("simplex_qp") is None
            assert hin._load_qp_ext() is qp_ok
            assert attempt == 2
    finally:
        kernels.reset_kernel_cache()
