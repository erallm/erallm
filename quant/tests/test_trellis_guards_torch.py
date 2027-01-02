"""CPU torch guard tests for `trellis` (TF32, finite checks, FastViterbi loader/stream isolation, LUT scale, pack_words_gpu)."""

from __future__ import annotations

import hashlib
import os
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_quant import hessian, kernels, trellis
from erallm_quant._deps import require_torch

pytestmark = pytest.mark.torch


def test_trellis_tf32_cuda_guards_finite_checks_and_fast_viterbi_loader_invocation(
    tmp_path: Path,
) -> None:
    """TF32-off guards on mocked CUDA entry points, finite checks, and load_kernel('fast_viterbi') compile flags."""
    torch = require_torch()
    orig_cuda = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    orig_prec = torch.get_float32_matmul_precision()
    try:

        class _FakeCudaTensor:
            is_cuda = True
            device = torch.device("cuda:0")
            dtype = torch.float32
            shape = (1, 16, 16)

        fake = _FakeCudaTensor()
        torch.backends.cuda.matmul.allow_tf32 = True
        for _label, call in (
            ("regularize_wave3", lambda: trellis.regularize_wave3(fake, [(1, 2)])),
            ("ldlq16", lambda: trellis.ldlq16(fake, None, None)),
            ("ldlq2_16", lambda: trellis.ldlq2_16(fake, fake, fake, None)),
            (
                "polish_post_viterbi",
                lambda: trellis.polish_stq_scales_post_viterbi_torch(fake, fake, fake, fake, fake),
            ),
            (
                "polish_batched_fast",
                lambda: trellis.polish_stq_scales_batched_fast(fake, fake, fake, fake, fake),
            ),
            ("reconstruct", lambda: trellis.reconstruct(fake, fake, fake)),
        ):
            with pytest.raises(RuntimeError, match="TF32"):
                call()

        hessian.enforce_tf32_off(torch)
        bad_w = torch.zeros((1, 16, 16), dtype=torch.float64)
        bad_w[0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            trellis.regularize_wave3(bad_w, [(1, 2)])
        with pytest.raises(ValueError, match="non-finite"):
            trellis.ldlq16(bad_w, None, None)
        with pytest.raises(ValueError, match="non-finite"):
            trellis.reconstruct(bad_w, torch.ones((1, 16)), torch.ones((1, 16)))

        seen_kwargs: dict[str, object] = {}
        sentinel_mod = object()

        def _fake_load_inline(**kwargs: object) -> object:
            seen_kwargs.update(kwargs)
            return sentinel_mod

        cfgs = ((15, 4, 0),)
        expected_tag = hashlib.md5(
            (
                kernels.fv_source_md5() + repr(cfgs) + torch.__version__ + str(torch.version.cuda)
            ).encode()
        ).hexdigest()[:12]
        kernels.reset_kernel_cache("fast_viterbi")
        with (
            mock.patch("torch.utils.cpp_extension.load_inline", side_effect=_fake_load_inline),
            mock.patch.dict(os.environ, {"FAST_VITERBI_CACHE": str(tmp_path)}, clear=False),
        ):
            os.environ.pop("TORCH_EXTENSIONS_DIR", None)
            mod = kernels.load_kernel("fast_viterbi", configs=cfgs, force_reload=True)
        assert mod is sentinel_mod
        assert seen_kwargs["name"] == f"fast_viterbi_{expected_tag}"
        assert seen_kwargs["extra_cflags"] == ["-O2"]
        assert seen_kwargs["extra_cuda_cflags"] == ["-O3", "--fmad=false", "-Xptxas=-warn-spills"]
        assert seen_kwargs["functions"] == ["fv_launch"]
        assert seen_kwargs["cpp_sources"] == [kernels.FV_CPP_DECL]
        assert seen_kwargs["cuda_sources"] == [
            kernels.fv_config_macro(cfgs) + kernels.FV_KERNEL_CORE + kernels.FV_LAUNCHER_SRC
        ]
        assert (
            Path(str(seen_kwargs["build_directory"]))
            == (tmp_path / "torch_extensions" / f"fast_viterbi_{expected_tag}").resolve()
        )
    finally:
        kernels.reset_kernel_cache("fast_viterbi")
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda
        torch.backends.cudnn.allow_tf32 = orig_cudnn
        torch.set_float32_matmul_precision(orig_prec)


def test_pack_words_gpu_rejects_nonpositive_or_nonint_sub_tiles() -> None:
    """pack_words_gpu rejects sub_tiles <= 0 or non-int before allocating output."""
    torch = require_torch()
    st = torch.zeros((2, trellis.TW), dtype=torch.int64)
    for bad_st in (-1, 0, False, True, 2.5):
        with pytest.raises(ValueError, match=r"sub_tiles.*positive int"):
            trellis.pack_words_gpu(st, 32, sub_tiles=bad_st)  # type: ignore[arg-type]


def test_fast_viterbi_isolates_backtrace_buffers_per_stream() -> None:
    """FastViterbi allocates/reuses backtrace buffers per (device, stream) rather than sharing across streams."""
    torch = require_torch()
    lut = trellis.trellis_w15_lut_raw(32)
    lut_n = (lut / float(np.sqrt(np.mean(lut * lut)))).astype(np.float32)

    seen_bps: list[Any] = []

    def _fake_fv_launch(y, lut_t, lut16_t, r_hi, r_lo, bp, out, L, f, lm, p, tb_mode, grid) -> None:
        _ = (y, lut_t, lut16_t, r_hi, r_lo, L, f, lm, p, tb_mode, grid)
        seen_bps.append(bp)
        out.zero_()

    fake_ext = types.SimpleNamespace(fv_launch=_fake_fv_launch)
    stream_a = types.SimpleNamespace(cuda_stream=101)
    stream_b = types.SimpleNamespace(cuda_stream=202)
    cur_stream = [stream_a]

    fv = trellis.FastViterbi(lut_n, 15, 2, "cpu", backend="oracle")
    fv.backend = "cuda"
    fv.device = torch.device("cpu")
    fv.lut_t = torch.from_numpy(lut_n)
    fv.lut16_t = torch.from_numpy(fv.raw16.view(np.int16).copy())
    fv.n_blocks = 8
    fv.ext = fake_ext

    Y2 = torch.zeros((2, trellis.TW), dtype=torch.float32)
    Y5 = torch.zeros((5, trellis.TW), dtype=torch.float32)
    with (
        mock.patch.object(hessian, "_check_cuda_tf32_off"),
        mock.patch.object(torch.cuda, "current_stream", side_effect=lambda dev=None: cur_stream[0]),
    ):
        cur_stream[0] = stream_a
        fv(Y2)
        cur_stream[0] = stream_b
        fv(Y2)
        cur_stream[0] = stream_a
        fv(Y2)
        cur_stream[0] = stream_a
        fv(Y5)
        cur_stream[0] = stream_b
        fv(Y2)

    bp_a1, bp_b1, bp_a2, bp_a_grow, bp_b2 = seen_bps
    assert bp_a1 is not bp_b1
    assert bp_a2 is bp_a1
    assert bp_a_grow.numel() > bp_a1.numel()
    assert bp_a_grow is not bp_b1
    assert bp_b2 is bp_b1


def test_zero_and_nonfinite_scale_lut_rejected_eager_and_accelerated() -> None:
    """All-zero or non-finite-scale custom LUT fails closed in eager and accelerated backends."""
    torch = require_torch()
    zero_lut15 = np.zeros(1 << 15, dtype=np.float64)
    huge_lut15 = np.full(1 << 15, 1e200, dtype=np.float64)
    valid_lut15 = trellis.trellis_w15_lut_raw(32)
    valid_lut_n = (valid_lut15 / float(np.sqrt(np.mean(valid_lut15 * valid_lut15)))).astype(
        np.float32
    )

    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.TileQuantizer(32, "cpu", lut_raw=zero_lut15, L=15)
    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.TileQuantizer(32, "cpu", lut_raw=huge_lut15, L=15)

    for bad_c in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and > 0"):
            trellis.plan_fp16_lut(valid_lut_n, valid_lut15, bad_c)
        with pytest.raises(ValueError, match="finite and > 0"):
            trellis.FastViterbi(
                valid_lut_n, 15, 2, "cpu", backend="oracle", lut_raw=valid_lut15, c=bad_c
            )
        with pytest.raises(ValueError, match="finite and > 0"):
            trellis.FastViterbi(valid_lut_n, 15, 2, "cpu", backend="oracle", c=bad_c)
    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.FastViterbi(valid_lut_n, 15, 2, "cpu", backend="oracle", lut_raw=zero_lut15, c=None)

    q = trellis.TileQuantizer(32, "cpu", lut_raw=valid_lut15, L=15)
    q.c = 0.0
    with pytest.raises(ValueError, match="finite and > 0"):
        q(torch.zeros((1, trellis.TW), dtype=torch.float64))
    with pytest.raises(ValueError, match="finite and > 0"):
        trellis.attach_backend(q, "oracle")
