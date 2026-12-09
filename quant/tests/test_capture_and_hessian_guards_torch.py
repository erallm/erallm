"""CPU torch guard tests for `capture`, `hessian`, `hin`, and `yaqa` (TF32, Triton GDN, capture_router, mb, FWHT, QP ext)."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from _synth_helpers import tiny_model_cfg, write_synthetic_bf16_model

from erallm_quant import capture, hessian, hin, kernels, yaqa
from erallm_quant._deps import require_torch, require_torch_cpp_extension
from erallm_quant.capture import forward as capture_forward
from erallm_quant.hin import w64_fast as hin_w64_fast
from erallm_quant.kernels import loader as kernels_loader

pytestmark = pytest.mark.torch


def _make_spd(g: Any, d: int, eps: float = 0.05) -> Any:
    torch = require_torch()
    a = torch.randn((d, d), generator=g, dtype=torch.float64)
    return (a @ a.T) / float(d) + eps * torch.eye(d, dtype=torch.float64)


def test_capture_tf32_cuda_guards_and_non_finite_rejections() -> None:
    """CUDA entry points in capture enforce TF32 off; non-finite BF16 and >budget QSA fail closed."""
    torch = require_torch()
    cfg = tiny_model_cfg(
        num_layers=4, hidden_size=64, moe_inter=32, shared_inter=32, num_experts=4, vocab_size=64
    )
    orig_cuda = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    orig_prec = torch.get_float32_matmul_precision()
    try:

        class _FakeCudaTensor:
            is_cuda = True
            device = torch.device("cuda:0")
            dtype = torch.float32
            shape = (1, 4, 64)

        fake = _FakeCudaTensor()
        torch.backends.cuda.matmul.allow_tf32 = True
        h_ok = np.zeros((1, 4, int(cfg["hc_count"]) * int(cfg["hidden_size"])), dtype=np.uint16)
        for label, call in (
            (
                "propagate_layer_u16",
                lambda: capture.propagate_layer_u16(
                    0, h_ok, None, {}, cfg, torch, torch.device("cuda:0")
                ),
            ),
            (
                "propagate_bf16_layer",
                lambda: capture.propagate_bf16_layer(0, h_ok, None, {}, cfg, torch, "cuda:0"),
            ),
            (
                "capture_layer_moe_inputs",
                lambda: capture.capture_layer_moe_inputs(
                    0, h_ok, None, {}, cfg, torch, torch.device("cuda:0")
                ),
            ),
            (
                "head_hidden_to_x",
                lambda: capture.head_hidden_to_x(h_ok, {}, cfg, torch, torch.device("cuda:0")),
            ),
            ("hc_forward", lambda: capture.hc_forward(fake, fake, fake, fake, fake, cfg)),
            ("gdn_forward", lambda: capture.gdn_forward(fake, {}, cfg)),
            ("qsa_attn_forward", lambda: capture.qsa_attn_forward(fake, {}, cfg)),
            ("moe_router_forward", lambda: capture.moe_router_forward(fake, fake)),
            (
                "moe_forward",
                lambda: capture.moe_forward(fake, fake, fake, fake, fake, fake, fake, fake),
            ),
            ("layer_forward", lambda: capture.layer_forward(0, fake, None, {}, cfg)),
        ):
            with pytest.raises(RuntimeError, match="TF32"):
                call()
            _ = label

        hessian.enforce_tf32_off(torch)
        h_nan = np.zeros((1, 4, int(cfg["hc_count"]) * int(cfg["hidden_size"])), dtype=np.uint16)
        h_nan[0, 1, 3] = np.uint16(0x7FC0)
        with pytest.raises(ValueError, match="non-finite"):
            capture.propagate_layer_u16(0, h_nan, None, {}, cfg, torch, torch.device("cpu"))
        with pytest.raises(ValueError, match="non-finite"):
            capture.capture_layer_moe_inputs(0, h_nan, None, {}, cfg, torch, torch.device("cpu"))
        with pytest.raises(ValueError, match="non-finite"):
            capture.head_hidden_to_x(h_nan, {}, cfg, torch, torch.device("cpu"))

        cfg_tight = dict(cfg)
        cfg_tight["indexer_budget"] = 4
        with pytest.raises(AssertionError, match="indexer"):
            capture.qsa_attn_forward(torch.zeros((1, 8, 64), dtype=torch.float32), {}, cfg_tight)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda
        torch.backends.cudnn.allow_tf32 = orig_cudnn
        torch.set_float32_matmul_precision(orig_prec)


def test_gdn_triton_raises_on_load_failure_and_keeps_shape_fallback(tmp_path: Path) -> None:
    """With real GDN dims and use_triton=True, missing/failing Triton raises original error; bad dims keep Torch fallback."""
    torch = require_torch()
    orig_cuda = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    orig_prec = torch.get_float32_matmul_precision()
    try:
        hessian.enforce_tf32_off(torch)

        class _FakeCudaF32:
            is_cuda = True
            device = torch.device("cuda:0")
            dtype = torch.float32

            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

        q_real = _FakeCudaF32((1, 4, 16, 128))
        k_real = _FakeCudaF32((1, 4, 16, 128))
        v_real = _FakeCudaF32((1, 4, 32, 128))
        g_real = _FakeCudaF32((1, 4, 32))
        b_real = _FakeCudaF32((1, 4, 32))

        kernels.reset_kernel_cache("triton_gdn")
        with (
            mock.patch.dict(sys.modules, {"triton": None, "triton.language": None}),
            mock.patch.object(
                capture_forward,
                "gdn_recurrence_torch",
                side_effect=AssertionError("must not fall back to Torch"),
            ),
            pytest.raises(ImportError),
        ):
            capture.gdn_recurrence_triton(q_real, k_real, v_real, g_real, b_real)

        tr_cache = (tmp_path / "triton_cache").resolve()
        tr_cache.mkdir(parents=True, exist_ok=True)
        fake_tr = types.ModuleType("triton")
        fake_tl = types.ModuleType("triton.language")
        fake_tr.knobs = types.SimpleNamespace(cache=types.SimpleNamespace(dir=str(tr_cache)))  # type: ignore[attr-defined]
        kernels.reset_kernel_cache("triton_gdn")
        with (
            mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": str(tr_cache)}, clear=False),
            mock.patch.dict(sys.modules, {"triton": fake_tr, "triton.language": fake_tl}),
            mock.patch.object(
                kernels_loader,
                "_build_gdn_triton_kernel",
                side_effect=RuntimeError("triton compiler crash"),
            ),
            mock.patch.object(
                capture_forward,
                "gdn_recurrence_torch",
                side_effect=AssertionError("must not fall back to Torch"),
            ),
            pytest.raises(RuntimeError, match="triton compiler crash"),
        ):
            capture.gdn_recurrence_triton(q_real, k_real, v_real, g_real, b_real)

        q_odd = _FakeCudaF32((1, 4, 16, 96))
        k_odd = _FakeCudaF32((1, 4, 16, 96))
        sentinel_y = torch.zeros((1, 4, 32, 128), dtype=torch.float32)
        with (
            mock.patch.object(
                capture_forward, "gdn_recurrence_torch", return_value=sentinel_y
            ) as m_torch,
            mock.patch.object(
                kernels,
                "load_kernel",
                side_effect=AssertionError("should not load triton for non-pow2 dk"),
            ),
        ):
            got = capture.gdn_recurrence_triton(q_odd, k_odd, v_real, g_real, b_real)
        assert got is sentinel_y
        assert m_torch.call_count == 1
    finally:
        kernels.reset_kernel_cache("triton_gdn")
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda
        torch.backends.cudnn.allow_tf32 = orig_cudnn
        torch.set_float32_matmul_precision(orig_prec)


def test_capture_layer_moe_inputs_explicit_capture_router(tmp_path: Path) -> None:
    """Sequential-quant capture accepts explicit BF16 capture_router even when lw_q omits w_rtr."""
    torch = require_torch()
    cfg = tiny_model_cfg(
        num_layers=2, hidden_size=64, moe_inter=32, shared_inter=32, num_experts=4, vocab_size=64
    )
    dev = torch.device("cpu")
    rng = np.random.default_rng(505)
    d_hid = int(cfg["hidden_size"])
    hc = int(cfg["hc_count"])
    topk = int(cfg["num_experts_per_tok"])
    n_exp = int(cfg["num_experts"])
    h_u16 = capture.f32_to_bf16_u16(
        rng.standard_normal((3, 8, hc * d_hid)).astype(np.float32) * 0.25
    )

    dir_q = write_synthetic_bf16_model(tmp_path / "m_q", cfg, seed=71)
    dir_bf = write_synthetic_bf16_model(tmp_path / "m_bf", cfg, seed=99)
    with (
        capture.open_bf16_reader(dir_q, allowed_read_roots=(tmp_path,)) as rq,
        capture.open_bf16_reader(dir_bf, allowed_read_roots=(tmp_path,)) as rbf,
    ):
        lw_q = capture.load_layer_to_device(rq, 0, cfg, torch, dev)
        lw_bf16 = capture.load_layer_to_device(rbf, 0, cfg, torch, dev)
    w_rtr_bf16 = lw_bf16["w_rtr"].clone()
    assert not torch.equal(lw_q["w_rtr"], w_rtr_bf16)

    n_seq, sl = int(h_u16.shape[0]), int(h_u16.shape[1])
    mm_np = np.empty((n_seq * sl, d_hid), dtype=np.uint16)
    r_inds_list: list[np.ndarray] = []
    r_w_list: list[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, n_seq, 2):
            i1 = min(i0 + 2, n_seq)
            hb = capture._u16_to_bf16_tensor(h_u16[i0:i1], torch, dev).float()
            xa, ia = capture.hc_forward(
                hb, lw_q["ha_norm"], lw_q["ha_dn"], lw_q["ha_up"], lw_q["ha_inj"], cfg, delta=False
            )
            ba = capture.gdn_forward(xa, lw_q["mix"], cfg, use_triton=False)
            hm = capture.hc_write(hb, ba, ia)
            xm, _ = capture.hc_forward(
                hm, lw_q["hm_norm"], lw_q["hm_dn"], lw_q["hm_up"], lw_q["hm_inj"], cfg, delta=False
            )
            mm_np[i0 * sl : i1 * sl] = capture._bf16_tensor_to_u16(xm.reshape(-1, d_hid), torch)
            _, sc, ind = capture.moe_router_forward(xm.reshape(-1, d_hid), w_rtr_bf16, topk=topk)
            r_inds_list.append(ind.cpu().numpy().astype(np.int64))
            r_w_list.append(sc.float().cpu().numpy())
    x_ref = torch.from_numpy(mm_np.view(np.int16)).view(torch.bfloat16)
    ri_ref, rw_ref, cnt_ref = capture.group_router_assignments(
        np.concatenate(r_inds_list, axis=0),
        np.concatenate(r_w_list, axis=0),
        n_experts=n_exp,
    )

    moe_q_rtr, _ = capture.capture_layer_moe_inputs(
        0,
        h_u16,
        None,
        lw_q,
        cfg,
        torch,
        dev,
        mb=2,
        delta=False,
        use_triton=False,
        advance_hidden=False,
    )
    assert not all(np.array_equal(moe_q_rtr.r_idx[e], ri_ref[e]) for e in range(n_exp))

    lw_q_no_rtr = {k: v for k, v in lw_q.items() if k != "w_rtr"}
    moe_bf, h_none = capture.capture_layer_moe_inputs(
        0,
        h_u16,
        None,
        lw_q_no_rtr,
        cfg,
        torch,
        dev,
        mb=2,
        delta=False,
        use_triton=False,
        advance_hidden=False,
        capture_router=w_rtr_bf16,
    )
    assert h_none is None
    assert torch.equal(moe_bf.x_moe, x_ref)
    np.testing.assert_array_equal(moe_bf.token_counts, cnt_ref)
    for e in range(n_exp):
        np.testing.assert_array_equal(moe_bf.r_idx[e], ri_ref[e])
        np.testing.assert_array_equal(moe_bf.r_w[e], rw_ref[e])


def test_capture_rejects_nonpositive_or_nonint_mb() -> None:
    """propagate_layer_u16, propagate_bf16_layer, capture_layer_moe_inputs reject mb <= 0 or non-int."""
    torch = require_torch()
    cfg = tiny_model_cfg(
        num_layers=2, hidden_size=64, moe_inter=32, shared_inter=32, num_experts=4, vocab_size=64
    )
    dev = torch.device("cpu")
    h_u16 = np.zeros((2, 4, int(cfg["hc_count"]) * int(cfg["hidden_size"])), dtype=np.uint16)
    for bad_mb in (-1, 0, False, True, 1.5):
        with pytest.raises(ValueError, match="mb"):
            capture.propagate_layer_u16(0, h_u16, None, {}, cfg, torch, dev, mb=bad_mb)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mb"):
            capture.propagate_bf16_layer(0, h_u16, None, {}, cfg, torch, dev, mb=bad_mb)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mb"):
            capture.capture_layer_moe_inputs(0, h_u16, None, {}, cfg, torch, dev, mb=bad_mb)  # type: ignore[arg-type]


def test_cuda_numeric_entry_points_enforce_tf32_off() -> None:
    """All 3 TF32 flags and every CUDA numeric entry point in hessian/hin/yaqa fail closed when TF32 is on."""
    torch = require_torch()
    orig_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    orig_prec = torch.get_float32_matmul_precision()
    try:
        hessian.enforce_tf32_off(torch)
        hessian.assert_tf32_off(torch)

        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match=r"cuda\.matmul\.allow_tf32"):
            hessian.assert_tf32_off(torch)
        torch.backends.cuda.matmul.allow_tf32 = False

        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match=r"cudnn\.allow_tf32"):
            hessian.assert_tf32_off(torch)
        torch.backends.cudnn.allow_tf32 = False

        for bad_prec in ("high", "medium"):
            with (
                mock.patch.object(torch, "get_float32_matmul_precision", return_value=bad_prec),
                pytest.raises(RuntimeError, match="get_float32_matmul_precision"),
            ):
                hessian.assert_tf32_off(torch)

        class _FakeCudaTensor:
            is_cuda = True
            device = torch.device("cuda:0")
            dtype = torch.float32
            shape = (16, 16)

        fake_cuda = _FakeCudaTensor()
        torch.backends.cuda.matmul.allow_tf32 = True
        for _label, call in (
            ("gram32_acc_", lambda: hessian.gram32_acc_(fake_cuda, fake_cuda)),
            (
                "weighted_gram_rows_",
                lambda: hessian.weighted_gram_rows_(fake_cuda, fake_cuda, None),
            ),
            (
                "compute_hp_gu_q4",
                lambda: hessian.compute_hp_gu_q4(
                    torch.zeros((4, 4)), torch.device("cuda:0"), fp32_gram=True
                ),
            ),
            (
                "expert_h_in_shg_q4",
                lambda: hessian.expert_h_in_shg_q4(
                    np.empty((0,), dtype=np.int64),
                    np.empty((0,), dtype=np.float32),
                    torch.zeros((4, 4)),
                    fake_cuda,
                    torch.zeros((4, 4)),
                    fake_cuda,
                    fp32_gram=True,
                ),
            ),
            ("chol_ex", lambda: hessian.chol_ex(fake_cuda)),
            ("chol_blocked_ex", lambda: hessian.chol_blocked_ex(fake_cuda, 16)),
            ("tri_inv_lower", lambda: hessian.tri_inv_lower(fake_cuda)),
            ("ldl16_batched_fp64", lambda: hessian.ldl16_batched_fp64(fake_cuda, fp32_chol=True)),
            (
                "compute_w64_pbunion_L_fast",
                lambda: hin.compute_w64_pbunion_L_fast(
                    fake_cuda,
                    fake_cuda,
                    fake_cuda,
                    np.empty((0,), dtype=np.int64),
                ),
            ),
            (
                "build_input_ldl",
                lambda: hin.build_input_ldl("shg", fake_cuda, fake_cuda, fake_cuda, fake_cuda),
            ),
            (
                "expert_h_out_fisher_q4",
                lambda: yaqa.expert_h_out_fisher_q4(
                    torch.zeros((4, 4)),
                    torch.zeros((4, 4)),
                    np.empty((0,), dtype=np.int64),
                    np.empty((0,), dtype=np.float32),
                    fake_cuda,
                    fake_cuda,
                    torch.zeros((4, 4)),
                    torch.zeros((4, 4)),
                    fake_cuda,
                ),
            ),
            (
                "safe_yaqa_select_lo_batched_fast",
                lambda: yaqa.safe_yaqa_select_lo_batched_fast(
                    [
                        {
                            "H_o_prior": fake_cuda,
                            "H_o_even_emp": None,
                            "H_o_odd_emp": None,
                            "n_even": 0,
                            "n_odd": 0,
                        }
                    ],
                ),
            ),
        ):
            with pytest.raises(RuntimeError, match="TF32"):
                call()

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with mock.patch.object(torch, "get_float32_matmul_precision", return_value="high"):
            with pytest.raises(RuntimeError, match="get_float32_matmul_precision"):
                hessian.gram32_acc_(fake_cuda, fake_cuda)
            with pytest.raises(RuntimeError, match="get_float32_matmul_precision"):
                yaqa.safe_yaqa_select_lo_batched_fast(
                    [
                        {
                            "H_o_prior": fake_cuda,
                            "H_o_even_emp": None,
                            "H_o_odd_emp": None,
                            "n_even": 0,
                            "n_odd": 0,
                        }
                    ],
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
        torch.set_float32_matmul_precision(orig_prec)


def test_fast_hin_and_yaqa_dispatch_to_exact_fwht_rotations() -> None:
    """Fast HIN and YAQA paths dispatch through had_cols_exact / had_rows_exact; ref stays on plain had_*."""
    torch = require_torch()
    g = torch.Generator().manual_seed(707)
    d, n_sub = 128, 32
    X = torch.randn((n_sub, d), generator=g, dtype=torch.float64)
    w = torch.rand((n_sub,), generator=g, dtype=torch.float64) + 0.1
    wids = np.arange(n_sub, dtype=np.int64) // 2
    Hp = _make_spd(g, d)
    suh = (torch.randint(0, 2, (d,), generator=g).double() * 2.0 - 1.0) * torch.linspace(
        0.7, 1.3, d, dtype=torch.float64
    )

    with (
        mock.patch.object(hessian, "had_cols_exact", wraps=hessian.had_cols_exact) as m_cols,
        mock.patch.object(hessian, "had_rows_exact", wraps=hessian.had_rows_exact) as m_rows,
    ):
        r_ex = hessian.rotate_h_exact(Hp.unsqueeze(0), suh.unsqueeze(0))
        assert m_cols.call_count == 1
        assert m_rows.call_count == 1
    assert torch.equal(r_ex, hessian.rotate_h(Hp.unsqueeze(0), suh.unsqueeze(0)))

    with mock.patch.dict(os.environ, {"W3_FAST_QP_NO_EXT": "1"}, clear=False):
        for mode, cold_th in (
            ("w64_pbunion_cold", 128),
            ("loost_cold", 128),
            ("w64_pbunion_cold", 16),
        ):
            with (
                mock.patch.object(
                    hessian, "had_cols_exact", wraps=hessian.had_cols_exact
                ) as m_cols,
                mock.patch.object(
                    hessian, "had_rows_exact", wraps=hessian.had_rows_exact
                ) as m_rows,
            ):
                hin.build_input_ldl(
                    mode, X, w, Hp, suh, window_ids=wids, cold_thresh=cold_th, impl="fast"
                )
            assert m_cols.call_count >= 1
            assert m_rows.call_count >= 1

        with (
            mock.patch.object(hessian, "had_cols_exact", wraps=hessian.had_cols_exact) as m_cols,
            mock.patch.object(hessian, "had_rows_exact", wraps=hessian.had_rows_exact) as m_rows,
        ):
            hin.build_input_ldl(
                "w64_pbunion_cold", X, w, Hp, suh, window_ids=wids, cold_thresh=128, impl="ref"
            )
        assert m_cols.call_count == 0
        assert m_rows.call_count == 0

    H_ev = _make_spd(g, d)
    H_od = _make_spd(g, d)
    item = {
        "H_o_even_emp": H_ev,
        "H_o_odd_emp": H_od,
        "n_even": 64,
        "n_odd": 64,
        "H_o_prior": Hp,
        "svh": suh,
        "H_o_prior_0": Hp,
        "H_o_prior_1": Hp,
        "svh_0": suh,
        "svh_1": suh,
    }
    for tie_abs in (yaqa.SAFE_YAQA_TIE_ABS, 10.0):
        with (
            mock.patch.object(hessian, "had_cols_exact", wraps=hessian.had_cols_exact) as m_cols,
            mock.patch.object(hessian, "had_rows_exact", wraps=hessian.had_rows_exact) as m_rows,
        ):
            yaqa.safe_yaqa_select_lo_batched_fast(
                [item], S_mod=None, tau=64.0, damp=0.01, tie_abs=tie_abs
            )
        assert m_cols.call_count >= 1
        assert m_rows.call_count >= 1

    ho_wrap = {"HO_d": Hp}
    with (
        mock.patch.object(hessian, "had_cols_exact", wraps=hessian.had_cols_exact) as m_cols,
        mock.patch.object(hessian, "had_rows_exact", wraps=hessian.had_rows_exact) as m_rows,
    ):
        yaqa.select_output_ldl(ho_wrap, suh, proj="d", safe_cv=False, impl="fast")
    assert m_cols.call_count >= 1
    assert m_rows.call_count >= 1

    with (
        mock.patch.object(hessian, "had_cols_exact", wraps=hessian.had_cols_exact) as m_cols,
        mock.patch.object(hessian, "had_rows_exact", wraps=hessian.had_rows_exact) as m_rows,
    ):
        yaqa.select_output_ldl(ho_wrap, suh, proj="d", safe_cv=False, impl="ref")
    assert m_cols.call_count == 0
    assert m_rows.call_count == 0


def test_had_cols_and_had_rows_reject_invalid_transform_axis() -> None:
    """had_cols/had_rows and exact variants check transform-axis length is a positive multiple of 128."""
    torch = require_torch()
    for bad_shape in ((2, 64), (4, 32), (2, 0), ()):
        x = torch.zeros(bad_shape, dtype=torch.float32)
        with pytest.raises(ValueError, match="128"):
            hessian.had_cols(x)
        with pytest.raises(ValueError, match="128"):
            hessian.had_cols_exact(x)
    for bad_shape in ((64, 2), (32, 4), (0, 128), (128,), ()):
        x = torch.zeros(bad_shape, dtype=torch.float32)
        with pytest.raises(ValueError, match="128"):
            hessian.had_rows(x)
        with pytest.raises(ValueError, match="128"):
            hessian.had_rows_exact(x)
    ok = torch.randn((2, 128, 256), dtype=torch.float32)
    assert tuple(hessian.had_cols(ok).shape) == (2, 128, 256)
    assert tuple(hessian.had_rows(ok).shape) == (2, 128, 256)


def _preflight_qp_cpp_toolchain(scratch: Path) -> str | None:
    """Return None if Ninja + OpenMP C++ toolchain are confirmed present, else reason string."""
    ce = require_torch_cpp_extension()

    if not ce.is_ninja_available():
        return "Ninja build tool not available"
    cxx_raw = os.environ.get("CXX", "").strip()
    cxx_cmd = shlex.split(cxx_raw) if cxx_raw else []
    if cxx_cmd:
        if shutil.which(cxx_cmd[0]) is None and not Path(cxx_cmd[0]).is_file():
            return f"CXX compiler {cxx_cmd[0]!r} not found"
    else:
        found = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if found is None:
            return "C++ compiler not found on PATH"
        cxx_cmd = [found]
    probe_cpp = scratch / "_omp_probe.cpp"
    probe_bin = scratch / "_omp_probe"
    probe_cpp.write_text(
        "#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            *cxx_cmd,
            *kernels.QP_EXTRA_CFLAGS,
            str(probe_cpp),
            "-o",
            str(probe_bin),
            *kernels.QP_EXTRA_LDFLAGS,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_line = (
            (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-1]
        )
        return f"C++ OpenMP toolchain unavailable ({cxx_cmd[0]}: {err_line})"
    return None


def test_hin_cpp_qp_extension_vs_numpy_reference(tmp_path: Path) -> None:
    """Verify simplex QP solver parity: builds real C++ ext when Ninja+OpenMP exist, else tests numpy+bridge (0 skips)."""
    torch = require_torch()
    rng = np.random.default_rng(1212)
    missing_reason = _preflight_qp_cpp_toolchain(tmp_path)
    try:
        if missing_reason is None:
            kernels.reset_kernel_cache("simplex_qp")
            with mock.patch.dict(
                os.environ,
                {"W3_FAST_QP_NO_EXT": "0", "TORCH_EXTENSIONS_DIR": str(tmp_path)},
                clear=False,
            ):
                ext = hin._load_qp_ext()
                assert ext is not None, (
                    f"C++ QP build failed despite preflight: {kernels.last_kernel_error('simplex_qp')}"
                )
                for k_dim in (5, 19):
                    A = rng.standard_normal((12, k_dim, k_dim + 2))
                    M_blk = np.einsum("pik,pjk->pij", A, A) + 0.05 * np.eye(k_dim)[None, :, :]
                    with mock.patch.object(
                        ext, "simplex_qp_batch", wraps=ext.simplex_qp_batch
                    ) as spy_ext:
                        res_cpp = hin.solve_simplex_qp_batch(M_blk, force_np=False)
                        assert spy_ext.call_count == 1
                    res_np = hin.solve_simplex_qp_batch(M_blk, force_np=True)
                    res_scalar = np.stack(
                        [hin._solve_simplex_qp_np(M_blk[p]) for p in range(M_blk.shape[0])], axis=0
                    )
                    np.testing.assert_allclose(res_cpp, res_np, rtol=1e-11, atol=1e-11)
                    np.testing.assert_allclose(res_cpp, res_scalar, rtol=1e-11, atol=1e-11)
                    np.testing.assert_allclose(res_cpp.sum(axis=1), 1.0, atol=1e-12)
                    assert bool((res_cpp >= -1e-15).all())
        else:
            # Toolchain absent (e.g. no Ninja/OpenMP): verify numpy vs scalar parity + _load_qp_ext dispatch bridge.
            calls: list[int] = []

            def _mock_ext_batch(ms_n: Any, lip: Any, max_it: int, tol: float) -> Any:
                _ = (lip, max_it, tol)
                calls.append(int(ms_n.shape[0]))
                arr = ms_n.detach().cpu().numpy()
                return torch.from_numpy(
                    np.stack(
                        [hin._solve_simplex_qp_np(arr[p]) for p in range(arr.shape[0])], axis=0
                    )
                )

            fake_ext = types.SimpleNamespace(simplex_qp_batch=_mock_ext_batch)
            for k_dim in (5, 19):
                A = rng.standard_normal((12, k_dim, k_dim + 2))
                M_blk = np.einsum("pik,pjk->pij", A, A) + 0.05 * np.eye(k_dim)[None, :, :]
                with mock.patch.object(hin_w64_fast, "_load_qp_ext", return_value=fake_ext):
                    res_ext = hin.solve_simplex_qp_batch(M_blk, force_np=False)
                res_np = hin.solve_simplex_qp_batch(M_blk, force_np=True)
                res_scalar = np.stack(
                    [hin._solve_simplex_qp_np(M_blk[p]) for p in range(M_blk.shape[0])], axis=0
                )
                np.testing.assert_allclose(res_ext, res_np, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(res_ext, res_scalar, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(res_np.sum(axis=1), 1.0, atol=1e-12)
                assert bool((res_np >= -1e-15).all())
            assert calls == [12, 12]
    finally:
        kernels.reset_kernel_cache("simplex_qp")


def test_qp_ext_fails_when_toolchain_preflight_passes_and_build_fails(tmp_path: Path) -> None:
    """When preflight passes and load_inline raises, build error is recorded and surfaces as failure (never silent)."""
    kernels.reset_kernel_cache("simplex_qp")
    try:
        with (
            mock.patch.dict(
                os.environ,
                {"W3_FAST_QP_NO_EXT": "0", "TORCH_EXTENSIONS_DIR": str(tmp_path)},
                clear=False,
            ),
            mock.patch(
                "torch.utils.cpp_extension.load_inline",
                side_effect=RuntimeError("synthetic compile error"),
            ),
        ):
            ext = hin._load_qp_ext()
            assert ext is None
            err = kernels.last_kernel_error("simplex_qp")
            assert err is not None and "synthetic compile error" in err

        # Preflight reports missing toolchain clearly when Ninja is absent.
        with mock.patch("torch.utils.cpp_extension.is_ninja_available", return_value=False):
            reason = _preflight_qp_cpp_toolchain(tmp_path)
            assert reason is not None and "Ninja" in reason
    finally:
        kernels.reset_kernel_cache("simplex_qp")
