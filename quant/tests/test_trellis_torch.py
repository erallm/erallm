"""CPU torch synthetic tests for `trellis` TileQuantizer, LDLQ, regularize, polish, and pack."""

from __future__ import annotations

import numpy as np
import pytest
from _synth_helpers import FastSyntheticTileQuantizer

from erallm_quant import hessian, trellis
from erallm_quant._deps import require_torch

pytestmark = pytest.mark.torch


def test_trellis_ldlq_regularize_polish_and_pack_roundtrip_cpu() -> None:
    torch = require_torch()
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(44)
    k, n = 128, 128
    Wt = torch.randn((1, k, n), generator=g, dtype=torch.float64) * 0.5
    A = torch.randn((k, k), generator=g, dtype=torch.float64)
    H = (A @ A.T) / float(k) + 0.1 * torch.eye(k, dtype=torch.float64)
    L_k, _ = hessian.ldl16(H)
    Lp = (L_k - torch.eye(k, dtype=torch.float64)).unsqueeze(0)

    qz = FastSyntheticTileQuantizer(64, dev)
    reg = trellis.regularize_wave3(Wt, [(101, 202)])
    g_opt = trellis.gscale(reg["inner"], qz, n_tiles=8)
    fin = trellis.finalize_su(reg, g_opt, qz)
    suh, svh, target = fin["suh"], fin["svh"], fin["target"]
    assert suh.shape == (1, k) and svh.shape == (1, n)

    res1 = trellis.ldlq16(target, Lp, qz)
    Q1, st1 = res1["Q"], res1["states"]
    assert Q1.shape == (1, k, n)
    assert st1.shape == (1, k // 16, n // 16, 256)
    trellis.assert_tailbiting(st1.reshape(-1, 256), L=15, f=4)

    # 2-sided LDLQ2 with identity output factor
    L_out = torch.eye(n, dtype=torch.float64).unsqueeze(0)
    res2 = trellis.ldlq2_16(target, L_k.unsqueeze(0), L_out, qz)
    assert res2["Q"].shape == (1, k, n)
    trellis.assert_tailbiting(res2["states"].reshape(-1, 256), L=15, f=4)

    # Scale polish ref vs batched fast
    W_nk = Wt[0].T.contiguous()
    su_pol, sv_pol, pinfo = trellis.polish_stq_scales_post_viterbi_torch(
        W_nk, Q1[0], suh[0], svh[0], H
    )
    assert su_pol.shape == (k,) and sv_pol.shape == (n,)
    assert "h_risk_ratio" in pinfo
    su_b, sv_b, pinfo_b, _pstats = trellis.polish_stq_scales_batched_fast(
        W_nk.unsqueeze(0), Q1, suh, svh, H.unsqueeze(0)
    )
    torch.testing.assert_close(su_b[0], su_pol, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sv_b[0], sv_pol, rtol=1e-4, atol=1e-4)
    assert len(pinfo_b) == 1

    # Reconstruct & pack -> decode 0-ULP roundtrip
    W_rec, words = trellis.reconstruct_and_pack(Q1, st1, suh, svh, nw=64)
    assert words.shape == (1, k // 16, n // 16, 32)
    decoded_st = trellis.decode_states_torch(
        torch.from_numpy(words.reshape(-1, 32).astype(np.int64)), nw=64, L=15
    )
    assert torch.equal(decoded_st, st1.reshape(-1, 256).to(torch.int64))
    W_dec = trellis.codes_to_weights(
        torch.from_numpy(words.reshape(1, -1, 32).astype(np.int64)),
        suh,
        svh,
        k=k,
        n=n,
        n_words=64,
        lut_raw=qz.lut_raw,
    )
    assert W_dec.shape == (1, n, k)
    torch.testing.assert_close(W_dec[0], W_rec[0].T, rtol=1e-6, atol=1e-6)


def test_tile_quantizer_rejects_bad_scale_and_pack_rejects_bad_sub_tiles() -> None:
    torch = require_torch()
    dev = torch.device("cpu")
    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.TileQuantizer(64, dev, "eager", lut_raw=np.zeros(1 << 15, dtype=np.float64))
    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.FastViterbi(
            trellis.trellis_w15_lut_raw(64).astype(np.float32), 15, 4, dev, backend="oracle", c=0.0
        )
    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.FastViterbi(
            trellis.trellis_w15_lut_raw(64).astype(np.float32),
            15,
            4,
            dev,
            backend="oracle",
            c=float("nan"),
        )

    dummy_st = torch.zeros((4, 256), dtype=torch.int64)
    with pytest.raises(ValueError, match="positive int"):
        trellis.pack_words_gpu(dummy_st, 64, sub_tiles=0)
    with pytest.raises(ValueError, match="positive int"):
        trellis.pack_words_gpu(dummy_st, 64, sub_tiles=True)  # type: ignore[arg-type]
