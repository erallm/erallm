"""CPU regression tests for the 2-layer GPU parity harness (no torch required)."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
import test_gpu_parity_2layer as P2L
from _synth_helpers import (
    FakeCudaArray,
    make_fake_gdn_observer_inputs,
    make_fake_torch_for_observer,
)

from erallm_quant import capture, cli, driver, hessian, hin, kernels, trellis
from erallm_quant.config import PRESETS_DIR, SiteProfile, load_config
from erallm_quant.driver import env_lock as driver_env_lock


def _make_local_site(scratch: Path) -> tuple[SiteProfile, Path]:
    cand_root = scratch / "cand_root"
    cache_root = scratch / "cache_root"
    research_root = scratch / "research"
    calib_root = scratch / "calib"
    lock_path = scratch / "locks" / "gpu.lock"
    for d in (cand_root, cache_root, research_root, calib_root, lock_path.parent):
        d.mkdir(parents=True, exist_ok=True)
    site_dict = {
        "schema_version": 1,
        "name": "unit_parity_site",
        "vars": {
            "research_root": str(research_root),
            "calib_root": str(calib_root),
            "cache_root": str(cache_root),
            "candidate_root": str(cand_root),
            "lock_path": str(lock_path),
        },
        "allowed_read_roots": [str(research_root), str(calib_root)],
        "allowed_write_roots": [str(cand_root)],
        "allowed_cache_roots": [str(cache_root)],
        "allowed_lock_paths": [str(lock_path)],
        "forbidden_write_roots": [str(research_root), str(calib_root)],
    }
    site_p = scratch / "site.json"
    site_p.write_text(json.dumps(site_dict, indent=2), encoding="utf-8")
    return SiteProfile(
        name=site_dict["name"],
        vars=tuple(sorted(site_dict["vars"].items())),
        allowed_read_roots=tuple(site_dict["allowed_read_roots"]),
        allowed_write_roots=tuple(site_dict["allowed_write_roots"]),
        allowed_cache_roots=tuple(site_dict["allowed_cache_roots"]),
        allowed_lock_paths=tuple(site_dict["allowed_lock_paths"]),
        forbidden_write_roots=tuple(site_dict["forbidden_write_roots"]),
    ), site_p


def _make_single_mode_config(scratch: Path, site_p: Path) -> Path:
    raw = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    raw["name"] = "single_orig"
    raw["parity_scope"] = "single_2l_orig"
    raw["experts"]["pair_grid"] = "grid_5pair_gu4to5_dn4to6"
    raw["allocation"] = {"mode": "inline", "cost": {"cost_mode": "orig"}}
    cfg_p = scratch / "single_orig.json"
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return cfg_p


def _write_valid_codes_npz(path: Path, *, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_exp = P2L.PROD_N_EXP
    g0 = np.arange(0, 128, dtype=np.int32)
    g1 = np.arange(128, n_exp, dtype=np.int32)
    rate_gu = np.where(np.arange(n_exp) < 128, 4, 5).astype(np.int32)
    rate_dn = np.where(np.arange(n_exp) < 128, 4, 6).astype(np.int32)
    d: dict[str, Any] = {
        "n_exp": np.int32(n_exp),
        "n_groups": np.int32(2),
        "rate_gu": rate_gu,
        "rate_dn": rate_dn,
    }
    for gi, (exs, kg, kd) in enumerate(((g0, 4, 4), (g1, 5, 6))):
        d[f"g{gi}__experts"] = exs
        d[f"g{gi}__k_gu"] = np.int32(kg)
        d[f"g{gi}__k_d"] = np.int32(kd)
        for nm in ("g", "u", "d"):
            d[f"g{gi}__{nm}_words"] = rng.integers(0, 1000, size=(exs.size, 4), dtype=np.uint32)
            d[f"g{gi}__{nm}_suh"] = rng.standard_normal((exs.size, 16)).astype(np.float16)
            d[f"g{gi}__{nm}_svh"] = rng.standard_normal((exs.size, 16)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)


def _write_valid_costs_npz(path: Path, *, seed: int) -> None:
    rng = np.random.default_rng(seed + 100)
    n_exp = P2L.PROD_N_EXP
    pairs = np.array([[4, 4], [4, 5], [4, 6], [5, 5], [5, 6]], dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        e_in=rng.uniform(0.1, 1.0, size=(n_exp, len(pairs))).astype(np.float64),
        e_ood=rng.uniform(0.1, 1.0, size=(n_exp, len(pairs))).astype(np.float64),
        sig_in=np.float64(1.0),
        sig_ood=np.float64(2.0),
        pairs=pairs,
        expert_tok_counts=rng.integers(100, 10000, size=(n_exp,), dtype=np.int64),
        n_calib_tok=np.int64(4096),
    )


def _write_valid_2layer_arm(arm_dir: Path, *, seed: int) -> None:
    for l_idx in (0, 1):
        _write_valid_codes_npz(arm_dir / "codes" / f"codes_L{l_idx:02d}.npz", seed=seed + l_idx)
        _write_valid_costs_npz(
            arm_dir / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz", seed=seed + l_idx
        )


def test_parity_gate0_counter_exclusion_and_simplex_qp_assertion() -> None:
    """Parity harness asserts simplex_qp alongside GPU backends and excludes Gate-0 calls."""
    assert "simplex_qp" in P2L.REQUIRED_GPU_BACKENDS

    base_ok = {"cuda_viterbi": 4, "cuda_fwht": 4, "triton_gdn": 2, "simplex_qp": 3}
    for bad_kwargs in (
        {
            "run_report": {"backends": {**base_ok, "simplex_qp": 0}},
            "observed": base_ok,
            "loader_counts": base_ok,
        },
        {
            "run_report": {"backends": base_ok},
            "observed": {**base_ok, "simplex_qp": 0},
            "loader_counts": base_ok,
        },
        {
            "run_report": {"backends": base_ok},
            "observed": base_ok,
            "loader_counts": {**base_ok, "simplex_qp": 0},
        },
    ):
        with pytest.raises(AssertionError, match="simplex_qp"):
            P2L.validate_gpu_backend_usage(**bad_kwargs)
    assert (
        P2L.validate_gpu_backend_usage(
            {"backends": base_ok}, observed=base_ok, loader_counts=base_ok
        )
        == base_ok
    )

    class _DummyFV:
        backend = "cuda"
        ext = object()

        def __call__(self, y: Any) -> Any:
            return trellis.FastViterbi.__call__(cast(Any, self), y)

    def _fake_fv_call(_self: Any, _y: Any) -> Any:
        kernels.record_backend_usage("cuda_viterbi", 1)
        return np.zeros((1, trellis.TW), dtype=np.int64)

    tq = object.__new__(trellis.TileQuantizer)
    tq.c = 1.0
    tq.n_tiles = 0
    tq._fv = cast(Any, _DummyFV())
    tq.lut_raw = np.zeros(16, dtype=np.float64)
    tile_in = FakeCudaArray(np.zeros((1, trellis.TW), dtype=np.float32), "float32")

    def _fake_gate0(*_a: Any, **_kw: Any) -> dict[str, Any]:
        for _ in range(5):
            tq(tile_in)
        return {"ok": True}

    class _FakeFwhtExt:
        def fwht128(self, x: Any, _axis: int) -> Any:
            return x

    class _FakeTritonKern:
        def __getitem__(self, _grid: Any) -> Any:
            return lambda *_a, **_kw: None

    class _FakeQpExt:
        def simplex_qp_batch(self, ms: Any, _lip: Any, _max_iter: int, _tol: float) -> Any:
            return types.SimpleNamespace(
                numpy=lambda: np.full(
                    (ms.shape[0], ms.shape[1]), 1.0 / ms.shape[1], dtype=np.float64
                )
            )

    fake_torch_min, fake_f_min = make_fake_torch_for_observer()
    gdn_x, gdn_w, gdn_cfg = make_fake_gdn_observer_inputs()
    h_mat = FakeCudaArray(np.eye(128, dtype=np.float64), "float64")
    h_sgn = FakeCudaArray(np.ones((128,), dtype=np.float64), "float64")

    with (
        mock.patch.object(trellis.FastViterbi, "__call__", _fake_fv_call),
        mock.patch.object(trellis, "verify_fastvit_and_pack_gate", _fake_gate0),
        mock.patch.object(hessian, "_check_cuda_tf32_off"),
        mock.patch.object(hessian, "_load_fwht_ext", return_value=_FakeFwhtExt()),
        mock.patch.object(kernels, "load_kernel", return_value=_FakeTritonKern()),
        mock.patch.object(hin.w64_fast, "_load_qp_ext", return_value=_FakeQpExt()),
        mock.patch.dict(sys.modules, {"torch": fake_torch_min, "torch.nn.functional": fake_f_min}),
    ):
        be0 = kernels.get_backend_usage()
        with P2L.track_gpu_backends() as obs:
            trellis.verify_fastvit_and_pack_gate("cuda")
            tq(tile_in)
            hessian.rotate_h_exact(h_mat, h_sgn)
            capture.gdn_forward(gdn_x, gdn_w, gdn_cfg, use_triton=True)
            hin.w64_fast.solve_simplex_qp_batch(
                np.eye(3, dtype=np.float64)[None, :, :], force_np=False
            )
        raw_delta = kernels.backend_usage_delta(be0)
        net_loader = {
            k: int(raw_delta.get(k, 0)) - int(obs.gate0_loader_delta.get(k, 0)) for k in raw_delta
        }
        assert obs.gate0_loader_delta["cuda_viterbi"] == 5
        assert obs["cuda_viterbi"] == 1 and net_loader["cuda_viterbi"] == 1
        assert obs["cuda_fwht"] == 2 and net_loader["cuda_fwht"] == 2
        assert obs["triton_gdn"] == 1 and net_loader["triton_gdn"] == 1
        assert obs["simplex_qp"] == 1 and net_loader["simplex_qp"] == 1
        P2L.validate_gpu_backend_usage(
            {"backends": net_loader}, observed=obs, loader_counts=net_loader
        )


def test_parity_2layer_v2_pass1_modes_and_fail_closed(tmp_path: Path) -> None:
    """Parity harness supports single and combined v2 pass-1 modes via site vars and fails closed."""
    site, site_p = _make_local_site(tmp_path)
    vars_d = site.vars_dict()
    cand_root = Path(vars_d["candidate_root"])
    research_root = Path(vars_d["research_root"])

    doc = str(P2L.__doc__ or "")
    for tok in ("ERALLM_PARITY_REF_MODE", "4.2bpw.json", "3.3bpw.json", 'stop_after="pass1"'):
        assert tok in doc, f"docstring missing {tok!r}"

    ref_a = research_root / "reference_arms" / "4.2bpw_pass1"
    ref_b = research_root / "reference_arms" / "3.3bpw_pass1"
    _write_valid_2layer_arm(ref_a, seed=11)
    _write_valid_2layer_arm(ref_b, seed=22)

    assert P2L.resolve_v2_pass1_ref_arm("4.2bpw_pass1", site_p) == ref_a
    assert P2L.resolve_v2_pass1_ref_arm("3.3bpw_pass1", site_p) == ref_b

    def _forbid_cuda_init() -> bool:
        raise AssertionError(
            "check_gpu_parity_ready must not call torch.cuda.is_available() before lock"
        )

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=_forbid_cuda_init))

    @contextlib.contextmanager
    def _fake_tracker_ok():
        yield P2L._ObservedBackendCounts(
            {"cuda_viterbi": 12, "cuda_fwht": 8, "triton_gdn": 2, "simplex_qp": 4}
        )

    for mode, seed, exp_name in (("4.2bpw_pass1", 11, "4.2bpw"), ("3.3bpw_pass1", 22, "3.3bpw")):
        out_m = cand_root / f"p2l_{mode}"
        calls: list[dict[str, Any]] = []

        def _fake_v2_run(
            c: Any,
            *,
            out_dir: Path,
            layers: tuple[int, ...],
            force: bool = False,
            acquire_lock: bool = True,
            stop_after: str | None = None,
            _seed: int = seed,
            _calls: list[dict[str, Any]] = calls,
        ) -> dict[str, Any]:
            _calls.append(
                {
                    "name": c.name,
                    "out_dir": Path(out_dir),
                    "layers": tuple(layers),
                    "force": bool(force),
                    "acquire_lock": bool(acquire_lock),
                    "stop_after": stop_after,
                }
            )
            _write_valid_2layer_arm(Path(out_dir) / "arms" / c.name, seed=_seed)
            for be, cnt in (
                ("cuda_viterbi", 12),
                ("cuda_fwht", 8),
                ("triton_gdn", 2),
                ("simplex_qp", 4),
            ):
                kernels.record_backend_usage(be, cnt)
            return {
                "backends": {"cuda_viterbi": 12, "cuda_fwht": 8, "triton_gdn": 2, "simplex_qp": 4}
            }

        env_m = {
            "ERALLM_RUN_GPU_PARITY": "1",
            "ERALLM_PARITY_REF_MODE": mode,
            "ERALLM_QUANT_SITE": str(site_p),
            "ERALLM_PARITY_OUT_DIR": str(out_m),
        }
        with (
            mock.patch.dict(os.environ, env_m, clear=True),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(driver, "query_nvml_device_count", return_value=1),
            mock.patch.object(cli, "main", side_effect=AssertionError("must not invoke cli.main")),
            mock.patch.object(driver, "run_experts", side_effect=_fake_v2_run),
            mock.patch.object(P2L, "track_gpu_backends", side_effect=_fake_tracker_ok),
        ):
            P2L.test_gpu_2layer_bitwise_parity()

        assert len(calls) == 1
        assert calls[0]["name"] == exp_name
        assert calls[0]["layers"] == (0, 1)
        assert calls[0]["stop_after"] == "pass1"
        assert calls[0]["force"] and calls[0]["acquire_lock"]

    out_both = cand_root / "p2l_v2_both"
    both_calls: list[tuple[str, str | None, Path]] = []
    both_lock_flags: list[bool] = []
    site_lock_calls: list[str] = []

    @contextlib.contextmanager
    def _fake_site_lock(c: Any):
        site_lock_calls.append(c.name)
        yield Path(c.launch.lock_path)

    def _fake_both(
        c: Any,
        *,
        out_dir: Path,
        layers: tuple[int, ...],
        force: bool = False,
        acquire_lock: bool = True,
        stop_after: str | None = None,
    ) -> dict[str, Any]:
        both_calls.append((c.name, stop_after, Path(out_dir)))
        both_lock_flags.append(acquire_lock)
        s = 11 if c.name == "4.2bpw" else 22
        _write_valid_2layer_arm(Path(out_dir) / "arms" / c.name, seed=s)
        for be, cnt in (
            ("cuda_viterbi", 12),
            ("cuda_fwht", 8),
            ("triton_gdn", 2),
            ("simplex_qp", 4),
        ):
            kernels.record_backend_usage(be, cnt)
        return {"backends": {"cuda_viterbi": 12, "cuda_fwht": 8, "triton_gdn": 2, "simplex_qp": 4}}

    env_both = {
        "ERALLM_RUN_GPU_PARITY": "1",
        "ERALLM_PARITY_REF_MODE": "v2_pass1",
        "ERALLM_QUANT_SITE": str(site_p),
        "ERALLM_PARITY_OUT_DIR": str(out_both),
    }
    with (
        mock.patch.dict(os.environ, env_both, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch.object(driver, "query_nvml_device_count", return_value=1),
        mock.patch.object(cli, "main", side_effect=AssertionError("must not invoke cli.main")),
        mock.patch.object(driver, "run_experts", side_effect=_fake_both),
        mock.patch.object(driver, "acquire_site_lock", side_effect=_fake_site_lock),
        mock.patch.object(P2L, "track_gpu_backends", side_effect=_fake_tracker_ok),
    ):
        P2L.test_gpu_2layer_bitwise_parity()

    assert site_lock_calls == ["4.2bpw"]
    assert both_lock_flags == [False, False]
    assert both_calls == [
        ("4.2bpw", "pass1", out_both / "4.2bpw"),
        ("3.3bpw", "pass1", out_both / "3.3bpw"),
    ]

    for bad_env, pat in (
        (
            {
                "ERALLM_RUN_GPU_PARITY": "1",
                "ERALLM_PARITY_REF_MODE": "bogus_mode",
                "ERALLM_QUANT_SITE": str(site_p),
                "ERALLM_PARITY_OUT_DIR": str(cand_root / "bad_m"),
            },
            "ERALLM_PARITY_REF_MODE",
        ),
        (
            {
                "ERALLM_RUN_GPU_PARITY": "1",
                "ERALLM_PARITY_REF_MODE": "4.2bpw_pass1",
                "ERALLM_PARITY_CONFIG": str(PRESETS_DIR / "3.3bpw.json"),
                "ERALLM_QUANT_SITE": str(site_p),
                "ERALLM_PARITY_OUT_DIR": str(cand_root / "bad_cfg"),
            },
            "4\\.2bpw\\.json",
        ),
        (
            {
                "ERALLM_RUN_GPU_PARITY": "1",
                "ERALLM_PARITY_REF_MODE": "v2_pass1",
                "ERALLM_PARITY_CONFIG": str(PRESETS_DIR / "4.2bpw.json"),
                "ERALLM_QUANT_SITE": str(site_p),
                "ERALLM_PARITY_OUT_DIR": str(cand_root / "bad_ov"),
            },
            "v2_pass1",
        ),
    ):
        with (
            mock.patch.dict(os.environ, bad_env, clear=True),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(driver, "query_nvml_device_count", return_value=1),
            pytest.raises(ValueError, match=pat),
        ):
            P2L.test_gpu_2layer_bitwise_parity()


def test_parity_2layer_nvml_check_no_cuda_init_and_reference_contract(tmp_path: Path) -> None:
    """check_gpu_parity_ready queries NVML count without initializing CUDA, including ctypes fallback."""
    site, site_p = _make_local_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    cfg_p = _make_single_mode_config(tmp_path, site_p)
    ref_arm = tmp_path / "ref_single"
    _write_valid_2layer_arm(ref_arm, seed=3)

    def _forbid_cuda_init() -> bool:
        raise AssertionError(
            "check_gpu_parity_ready must not call torch.cuda.is_available() before lock"
        )

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=_forbid_cuda_init))

    def _make_fake_pynvml(count: int) -> types.ModuleType:
        mod = types.ModuleType("pynvml")
        mod.shutdown_called = False  # type: ignore[attr-defined]
        mod.nvmlInit = lambda: None  # type: ignore[attr-defined]
        mod.nvmlDeviceGetCount = lambda: int(count)  # type: ignore[attr-defined]
        mod.nvmlShutdown = lambda: setattr(mod, "shutdown_called", True)  # type: ignore[attr-defined]
        return mod

    base_env = {
        "ERALLM_RUN_GPU_PARITY": "1",
        "ERALLM_QUANT_SITE": str(site_p),
        "ERALLM_PARITY_CONFIG": str(cfg_p),
        "ERALLM_PARITY_REF_ARM": str(ref_arm),
        "ERALLM_PARITY_OUT_DIR": str(cand_root / "p2l_out"),
        "ERALLM_PARITY_LAYERS": "0,1",
    }

    nv_ok = _make_fake_pynvml(1)
    with (
        mock.patch.dict(os.environ, base_env, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch, "pynvml": nv_ok}),
    ):
        assert P2L.check_gpu_parity_ready() == "single"
    assert nv_ok.shutdown_called  # type: ignore[attr-defined]

    nv_zero = _make_fake_pynvml(0)
    with (
        mock.patch.dict(os.environ, base_env, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch, "pynvml": nv_zero}),
        pytest.raises(RuntimeError, match=r"NVML|GPU|CUDA"),
    ):
        P2L.check_gpu_parity_ready()

    class _FakeNvmlCountLib:
        def __init__(self, count: int) -> None:
            self.count = count
            self.inited = False
            self.shutdown = False

        def nvmlInit_v2(self) -> int:
            self.inited = True
            return 0

        def nvmlDeviceGetCount_v2(self, out_ptr: Any) -> int:
            out_ptr._obj.value = self.count
            return 0

        def nvmlShutdown(self) -> int:
            self.shutdown = True
            return 0

    lib_ok = _FakeNvmlCountLib(1)
    with (
        mock.patch.dict(os.environ, base_env, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch, "pynvml": None}),
        mock.patch.object(driver_env_lock, "try_import_pynvml", return_value=None),
        mock.patch.object(ctypes, "CDLL", return_value=lib_ok) as m_cdll,
    ):
        assert P2L.check_gpu_parity_ready() == "single"
    m_cdll.assert_called_once_with("libnvidia-ml.so.1")
    assert lib_ok.inited and lib_ok.shutdown

    # Incompatible single-mode config (e.g., 3.3bpw with cross_layer and bf16 path) is rejected.
    cfg_33 = load_config(PRESETS_DIR / "3.3bpw.json", site=site)
    with pytest.raises(ValueError, match="incompatible config"):
        P2L.validate_parity_config(cfg_33, mode="single")
    cfg_single = load_config(cfg_p, site=site)
    P2L.validate_parity_config(cfg_single, mode="single")


def test_v2_pass1_two_arms_take_site_lock_once() -> None:
    """v2_pass1 runs both arms under one acquire_site_lock; arms run with acquire_lock=False."""
    lock_calls: list[object] = []
    arm_calls: list[tuple[str, bool]] = []
    held = {"n": 0}

    @contextlib.contextmanager
    def _fake_lock(cfg: object):
        lock_calls.append(cfg)
        held["n"] += 1
        try:
            yield Path("/srv/lock")
        finally:
            held["n"] -= 1

    def _fake_arm(
        cfg: Any,
        _out_p: Path,
        _ref_p: Path,
        *,
        stop_after: str | None = None,
        acquire_lock: bool = True,
    ):
        assert held["n"] == 1, "arm must run while the single site lock is held"
        assert stop_after == "pass1"
        arm_calls.append((cfg.name, acquire_lock))
        return {k: [] for k in P2L.EXPECTED_REPORT_ENTRIES}

    def _cfg(name: str, lock: str = "/srv/gpu.lock", device: str = "cuda") -> types.SimpleNamespace:
        return types.SimpleNamespace(
            name=name, launch=types.SimpleNamespace(lock_path=lock), device=device
        )

    prepared = [
        ("4.2bpw_pass1", _cfg("a"), Path("/srv/out/a"), Path("/srv/ref/a")),
        ("3.3bpw_pass1", _cfg("b"), Path("/srv/out/b"), Path("/srv/ref/b")),
    ]
    with (
        mock.patch.object(P2L.driver, "acquire_site_lock", side_effect=_fake_lock),
        mock.patch.object(P2L, "_run_parity_arm", side_effect=_fake_arm),
        mock.patch.object(P2L, "_release_cuda_cache") as rel,
    ):
        reps = P2L._run_v2_pass1_arms(prepared)  # type: ignore[arg-type]
    assert len(lock_calls) == 1
    assert arm_calls == [("a", False), ("b", False)]
    assert rel.call_count == 1
    assert list(reps) == ["4.2bpw_pass1", "3.3bpw_pass1"]

    for bad in (
        [
            prepared[0],
            (
                "3.3bpw_pass1",
                _cfg("b", lock="/srv/other.lock"),
                Path("/srv/out/b"),
                Path("/srv/ref/b"),
            ),
        ],
        [
            prepared[0],
            ("3.3bpw_pass1", _cfg("b", device="cpu"), Path("/srv/out/b"), Path("/srv/ref/b")),
        ],
    ):
        with (
            mock.patch.object(P2L.driver, "acquire_site_lock", side_effect=_fake_lock),
            pytest.raises(ValueError, match="share one lock_path and device"),
        ):
            P2L._run_v2_pass1_arms(bad)  # type: ignore[arg-type]
    assert len(lock_calls) == 1


def test_parity_dirs_layers_schema_and_readiness_fail_closed(tmp_path: Path) -> None:
    """Parity directory, layer count, NPZ schema, and readiness prerequisites all fail closed."""
    site, site_p = _make_local_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    cfg_p = _make_single_mode_config(tmp_path, site_p)
    cfg = load_config(cfg_p, site=site_p)
    ref_arm = tmp_path / "ref_arm"
    _write_valid_2layer_arm(ref_arm, seed=1)

    nonempty = cand_root / "nonempty"
    nonempty.mkdir()
    (nonempty / "stale.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="fresh and empty"):
        P2L.validate_parity_dirs(nonempty, ref_arm, cfg)
    a_file = cand_root / "a_file"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        P2L.validate_parity_dirs(a_file, ref_arm, cfg)
    overlap_cand = cand_root / "overlap"
    with pytest.raises(ValueError, match="overlaps"):
        P2L.validate_parity_dirs(overlap_cand, overlap_cand / "arms" / cfg.name, cfg)
    with pytest.raises(ValueError, match="overlaps"):
        P2L.validate_parity_dirs(overlap_cand / "sub", overlap_cand, cfg)

    cand_arm = tmp_path / "cand_arm"
    _write_valid_2layer_arm(cand_arm, seed=1)
    for bad_layers in ((), (0,), (0, 0), (0, 1, 2)):
        with pytest.raises(ValueError, match="layers="):
            P2L.compare_2layer_arms(cand_arm, ref_arm, layers=bad_layers)
    rep = P2L.compare_2layer_arms(cand_arm, ref_arm)
    assert tuple(rep) == P2L.EXPECTED_REPORT_ENTRIES
    assert {k: v for k, v in rep.items() if v} == {}

    # Incomplete schema and missing single keys fail validation on both sides.
    inc_cand, inc_ref = tmp_path / "inc_cand", tmp_path / "inc_ref"
    for arm in (inc_cand, inc_ref):
        for l_idx in (0, 1):
            (arm / "codes").mkdir(parents=True, exist_ok=True)
            (arm / "mckp_costs").mkdir(parents=True, exist_ok=True)
            np.savez(arm / "codes" / f"codes_L{l_idx:02d}.npz", w=np.arange(8, dtype=np.uint8))
            np.savez(arm / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz", e_in=np.ones((2, 2)))
    inc_rep = P2L.compare_2layer_arms(inc_cand, inc_ref)
    for entry in P2L.EXPECTED_REPORT_ENTRIES:
        assert inc_rep[entry], f"expected schema failure for {entry}"

    for arm in (inc_cand, inc_ref):
        _write_valid_2layer_arm(arm, seed=1)
        for l_idx in (0, 1):
            cp = arm / "codes" / f"codes_L{l_idx:02d}.npz"
            with np.load(cp) as z:
                d = {k: z[k] for k in z.files if k != "g1__d_svh"}
            np.savez(cp, **d)
            mp = arm / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz"
            with np.load(mp) as z:
                d = {k: z[k] for k in z.files if k != "n_calib_tok"}
            np.savez(mp, **d)
    near_rep = P2L.compare_2layer_arms(inc_cand, inc_ref)
    for entry in P2L.EXPECTED_REPORT_ENTRIES:
        assert near_rep[entry], f"expected missing-key failure for {entry}"

    _write_valid_codes_npz(cand_arm / "codes" / "codes_L01.npz", seed=99)
    assert P2L.compare_2layer_arms(cand_arm, ref_arm)["codes/codes_L01.npz"]

    def _forbid_cuda_init() -> bool:
        raise AssertionError(
            "check_gpu_parity_ready must not call torch.cuda.is_available() before lock"
        )

    fake_torch_no_init = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=_forbid_cuda_init)
    )
    base_env = {
        "ERALLM_RUN_GPU_PARITY": "1",
        "ERALLM_QUANT_SITE": str(site_p),
        "ERALLM_PARITY_CONFIG": str(cfg_p),
        "ERALLM_PARITY_REF_ARM": str(ref_arm),
        "ERALLM_PARITY_OUT_DIR": str(cand_root / "fresh_out"),
    }
    with (
        mock.patch.dict(os.environ, base_env, clear=True),
        mock.patch.dict(sys.modules, {"torch": None}),
        pytest.raises(RuntimeError, match="torch"),
    ):
        P2L.test_gpu_2layer_bitwise_parity()
    with (
        mock.patch.dict(os.environ, base_env, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch_no_init}),
        mock.patch.object(driver, "query_nvml_device_count", return_value=0),
        pytest.raises(RuntimeError, match="CUDA"),
    ):
        P2L.test_gpu_2layer_bitwise_parity()
    for drop_key in ("ERALLM_PARITY_OUT_DIR", "ERALLM_QUANT_SITE"):
        miss_env = dict(base_env)
        miss_env.pop(drop_key)
        with (
            mock.patch.dict(os.environ, miss_env, clear=True),
            mock.patch.dict(sys.modules, {"torch": fake_torch_no_init}),
            mock.patch.object(driver, "query_nvml_device_count", return_value=1),
            pytest.raises(RuntimeError, match=drop_key),
        ):
            P2L.test_gpu_2layer_bitwise_parity()
    with (
        mock.patch.dict(
            os.environ,
            {**base_env, "ERALLM_QUANT_SITE": str(tmp_path / "missing_site.json")},
            clear=True,
        ),
        mock.patch.dict(sys.modules, {"torch": fake_torch_no_init}),
        mock.patch.object(driver, "query_nvml_device_count", return_value=1),
        pytest.raises(RuntimeError, match="ERALLM_QUANT_SITE"),
    ):
        P2L.test_gpu_2layer_bitwise_parity()
    with (
        mock.patch.dict(os.environ, {**base_env, "ERALLM_PARITY_LAYERS": "0,0"}, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch_no_init}),
        mock.patch.object(driver, "query_nvml_device_count", return_value=1),
        pytest.raises(ValueError, match="0,1"),
    ):
        P2L.test_gpu_2layer_bitwise_parity()


def test_parity_2layer_uses_inprocess_entrypoint_and_asserts_gpu_backends(tmp_path: Path) -> None:
    """2L GPU parity calls driver.run_experts directly and asserts report, observed, and loader counters."""
    site, site_p = _make_local_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    cfg_p = _make_single_mode_config(tmp_path, site_p)
    ref_arm = tmp_path / "p6_ref_arm"
    _write_valid_2layer_arm(ref_arm, seed=1)

    def _forbid_cuda_init() -> bool:
        raise AssertionError(
            "check_gpu_parity_ready must not call torch.cuda.is_available() before lock"
        )

    fake_torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=_forbid_cuda_init)
    )
    env_base = {
        "ERALLM_RUN_GPU_PARITY": "1",
        "ERALLM_QUANT_SITE": str(site_p),
        "ERALLM_PARITY_CONFIG": str(cfg_p),
        "ERALLM_PARITY_REF_ARM": str(ref_arm),
        "ERALLM_PARITY_OUT_DIR": str(cand_root / "p6_base"),
    }

    @contextlib.contextmanager
    def _fake_tracker_all_ok():
        yield P2L._ObservedBackendCounts(
            {"cuda_viterbi": 4, "cuda_fwht": 4, "triton_gdn": 4, "simplex_qp": 4}
        )

    for missing_be in ("cuda_viterbi", "cuda_fwht", "triton_gdn", "simplex_qp"):
        out_miss = cand_root / f"p6_miss_{missing_be}"
        env_miss = {**env_base, "ERALLM_PARITY_OUT_DIR": str(out_miss)}
        counts = {"cuda_viterbi": 4, "cuda_fwht": 4, "triton_gdn": 4, "simplex_qp": 4}
        counts[missing_be] = 0

        def _fake_missing(
            c: Any,
            *,
            out_dir: Path,
            layers: tuple[int, ...],
            force: bool = False,
            acquire_lock: bool = True,
            _cnt: dict[str, int] = counts,
        ) -> dict[str, Any]:
            _write_valid_2layer_arm(Path(out_dir) / "arms" / c.name, seed=1)
            for k_be, v_be in _cnt.items():
                if v_be > 0:
                    kernels.record_backend_usage(k_be, v_be)
            return {"backends": dict(_cnt)}

        with (
            mock.patch.dict(os.environ, env_miss, clear=True),
            mock.patch.dict(sys.modules, {"torch": fake_torch_cuda}),
            mock.patch.object(driver, "query_nvml_device_count", return_value=1),
            mock.patch.object(cli, "main", side_effect=AssertionError("must not invoke cli.main")),
            mock.patch.object(driver, "run_experts", side_effect=_fake_missing),
            mock.patch.object(P2L, "track_gpu_backends", side_effect=_fake_tracker_all_ok),
            pytest.raises(AssertionError, match=missing_be),
        ):
            P2L.test_gpu_2layer_bitwise_parity()

    # Passing run verifies driver.run_experts is called directly with all 4 backends > 0.
    out_ok = cand_root / "p6_ok"
    calls: list[dict[str, Any]] = []

    def _fake_ok(
        c: Any,
        *,
        out_dir: Path,
        layers: tuple[int, ...],
        force: bool = False,
        acquire_lock: bool = True,
    ) -> dict[str, Any]:
        calls.append(
            {
                "out_dir": Path(out_dir),
                "layers": tuple(layers),
                "force": force,
                "acquire_lock": acquire_lock,
            }
        )
        _write_valid_2layer_arm(Path(out_dir) / "arms" / c.name, seed=1)
        for be in P2L.REQUIRED_GPU_BACKENDS:
            kernels.record_backend_usage(be, 4)
        return {"backends": {be: 4 for be in P2L.REQUIRED_GPU_BACKENDS}}

    with (
        mock.patch.dict(os.environ, {**env_base, "ERALLM_PARITY_OUT_DIR": str(out_ok)}, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch_cuda}),
        mock.patch.object(driver, "query_nvml_device_count", return_value=1),
        mock.patch.object(cli, "main", side_effect=AssertionError("must not invoke cli.main")),
        mock.patch.object(driver, "run_experts", side_effect=_fake_ok),
        mock.patch.object(P2L, "track_gpu_backends", side_effect=_fake_tracker_all_ok),
    ):
        P2L.test_gpu_2layer_bitwise_parity()
    assert len(calls) == 1
    assert calls[0]["layers"] == (0, 1)
    assert calls[0]["force"] and calls[0]["acquire_lock"]
