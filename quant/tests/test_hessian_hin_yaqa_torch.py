"""CPU torch synthetic tests for `hessian`, `hin`, and `yaqa`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_quant import hessian, hin, yaqa
from erallm_quant._deps import require_torch

pytestmark = pytest.mark.torch


def _make_spd(torch: Any, g: Any, d: int, batch: int | None = None) -> Any:
    shape = (d, d) if batch is None else (batch, d, d)
    A = torch.randn(shape, generator=g, dtype=torch.float64)
    H = A @ A.transpose(-1, -2) / float(d) + 0.1 * torch.eye(d, dtype=torch.float64)
    return 0.5 * (H + H.transpose(-1, -2))


def test_hessian_fwht_chol_ldl_and_shg_ctrl_cpu() -> None:
    torch = require_torch()
    g = torch.Generator().manual_seed(11)
    dev = torch.device("cpu")

    x = torch.randn((2, 128, 128), generator=g, dtype=torch.float64)
    # Normalized Hadamard transform is an exact involution
    torch.testing.assert_close(hessian.had_cols(hessian.had_cols(x)), x, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(hessian.had_rows(hessian.had_rows(x)), x, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        hessian.had_cols(torch.randn((10,), generator=g))

    H_b = _make_spd(torch, g, 128, batch=2)
    C, info = hessian.chol_blocked_ex(H_b.float(), 64)
    assert int(info.abs().sum().item()) == 0
    inv_c = hessian.tri_inv_lower_blocked(C, 64)
    eye = torch.eye(128, dtype=torch.float32).unsqueeze(0).expand(2, -1, -1)
    torch.testing.assert_close(inv_c @ C, eye, rtol=1e-3, atol=1e-3)

    L_fp64 = hessian.ldl16_batched_fp64(H_b, fp32_chol=False)
    L_fp32 = hessian.ldl16_batched_fp64(H_b, fp32_chol=True)
    assert L_fp64.shape == (2, 128, 128)
    assert L_fp32.shape == (2, 128, 128)
    assert torch.isfinite(L_fp64).all() and torch.isfinite(L_fp32).all()

    # SH_G and ctrl input Hessian
    d_hid, d_inter, n_tok = 64, 32, 192
    mm = torch.randn((n_tok, d_hid), generator=g, dtype=torch.bfloat16)
    Wgu = torch.randn((2 * d_inter, d_hid), generator=g, dtype=torch.bfloat16)
    Hp = hessian.compute_layer_prior_gu(mm, dev, chunk=64, fp32_gram=False)
    rng = np.random.default_rng(11)
    idx = rng.integers(0, n_tok, size=96, dtype=np.int64)
    wts = rng.uniform(0.1, 1.0, size=96).astype(np.float32)

    shg = hessian.compute_expert_shg(idx, wts, mm, Wgu, mm[:32], Hp, tau=1024.0, damp=0.01)
    assert shg["H_gu"].shape == (d_hid, d_hid)
    assert shg["H_dn"].shape == (d_inter, d_inter)
    ctrl = hessian.expert_h_in_ctrl_q4(idx, mm, Wgu, sigma_ctrl=0.01, min_hits=8)
    assert ctrl["H_gu"].shape == (d_hid, d_hid)
    assert ctrl["H_dn"].shape == (d_inter, d_inter)


def test_hin_w64_ref_vs_fast_and_loost_cpu() -> None:
    torch = require_torch()
    g = torch.Generator().manual_seed(22)
    d = 128
    n_sub = 64
    X_rot = torch.randn((n_sub, d), generator=g, dtype=torch.float64)
    w_tok = torch.rand((n_sub,), generator=g, dtype=torch.float64) + 0.1
    Hp_rot = _make_spd(torch, g, d)
    wids = np.repeat(np.arange(16, dtype=np.int64), 4)

    with mock.patch.dict(os.environ, {"W3_FAST_QP_NO_EXT": "1"}, clear=False):
        T_ref, L_ref, risk_ref, tau_ref = hin.compute_w64_pbunion_L_torch(
            X_rot, w_tok, Hp_rot, wids
        )
        T_fst, L_fst, risk_fst, tau_fst = hin.compute_w64_pbunion_L_fast(X_rot, w_tok, Hp_rot, wids)
    torch.testing.assert_close(T_fst, T_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(L_fst, L_ref, rtol=1e-5, atol=1e-5)
    assert np.isclose(risk_fst, risk_ref, rtol=1e-5)
    assert tau_fst == tau_ref

    H_emp = (X_rot * w_tok[:, None]).T @ X_rot
    suh = torch.ones((d,), dtype=torch.float64)
    L_loost, info_loost = hin.compute_loost_L(
        H_emp, X_rot, w_tok, float(w_tok.sum().item()), Hp_rot, suh
    )
    assert L_loost.shape == (d, d)
    assert torch.isfinite(L_loost).all()
    assert "alpha" in info_loost


def test_yaqa_fisher_and_safe_yaqa_ref_vs_fast_cpu(tmp_path: Path) -> None:
    torch = require_torch()
    g = torch.Generator().manual_seed(33)
    d_hid, d_inter, n_exp, n_tok = 64, 32, 4, 64
    fp = tmp_path / "fisher_experts_L00.npz"
    rng = np.random.default_rng(33)
    mm_u16 = (
        torch.randn((n_tok, d_hid), generator=g)
        .bfloat16()
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
        .copy()
    )
    g_u16 = (
        torch.randn((n_tok, d_hid), generator=g)
        .bfloat16()
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
        .copy()
    )
    r_inds = np.stack(
        [rng.choice(n_exp, size=2, replace=False) for _ in range(n_tok)], axis=0
    ).astype(np.int64)
    raw_sc = rng.uniform(0.2, 1.0, size=(n_tok, 2)).astype(np.float32)
    r_scores = raw_sc / raw_sc.sum(axis=1, keepdims=True)
    np.savez(fp, mm_bf16_u16=mm_u16, g_bf16_u16=g_u16, r_inds=r_inds, r_scores=r_scores)

    fl = yaqa.load_fisher_layer_for_wave3(fp, torch, n_exp=n_exp)
    assert fl["mm"].shape == (n_tok, d_hid)
    assert len(fl["r_idx"]) == n_exp

    Wgu = torch.randn((2 * d_inter, d_hid), generator=g, dtype=torch.bfloat16) * 0.05
    Wdn = torch.randn((d_hid, d_inter), generator=g, dtype=torch.bfloat16) * 0.05
    ho_prior = _make_spd(torch, g, d_hid)
    ho_res = yaqa.expert_h_out_fisher_q4(
        fl["mm"],
        fl["g"],
        fl["r_idx"][0],
        fl["r_w"][0],
        Wgu,
        Wdn,
        fl["mm"][:16],
        fl["g"][:16],
        ho_prior,
        return_cv_splits=True,
        seq_len=8,
    )
    assert ho_res["HO_d"].shape == (d_hid, d_hid)
    assert ho_res["HO_g"].shape == (d_inter, d_inter)
    assert ho_res["HO_u"].shape == (d_inter, d_inter)

    # Compare safe_yaqa ref vs batched fast on 128-d SPD Hessians
    d_out = 128
    svh = torch.from_numpy(rng.choice([-1.0, 1.0], size=(d_out,)).astype(np.float64))
    H_even = _make_spd(torch, g, d_out) * 20.0
    H_odd = _make_spd(torch, g, d_out) * 20.0
    H_prior = _make_spd(torch, g, d_out)
    L_ref, a_ref, cv_ref = yaqa.safe_yaqa_select_lo_torch(H_even, H_odd, 64, 64, H_prior, svh)
    res_fast, _stats = yaqa.safe_yaqa_select_lo_batched_fast(
        [
            {
                "H_o_even_emp": H_even,
                "H_o_odd_emp": H_odd,
                "n_even": 64,
                "n_odd": 64,
                "H_o_prior": H_prior,
                "H_o_prior_0": None,
                "H_o_prior_1": None,
                "svh": svh,
                "svh_0": None,
                "svh_1": None,
            }
        ]
    )
    assert len(res_fast) == 1
    L_fst, a_fst, cv_fst = res_fast[0]
    assert a_fst == a_ref
    assert np.isclose(cv_fst, cv_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(L_fst, L_ref, rtol=1e-4, atol=1e-4)
