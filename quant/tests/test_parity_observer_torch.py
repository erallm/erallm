"""Torch CPU regression tests verifying `track_gpu_backends` through real internal call chains."""

from __future__ import annotations

import types
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
import test_gpu_parity_2layer as P2L

from erallm_quant import capture, hessian, hin, kernels, trellis
from erallm_quant._deps import require_torch

pytestmark = pytest.mark.torch


def _make_fake_cuda_tensor_cls(torch: Any) -> type:
    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: Any) -> Any:
            return torch.Tensor._make_subclass(cls, data.detach(), require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

        @classmethod
        def __torch_function__(
            cls,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            raw_args = tuple(a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args)
            raw_kw = {
                k: (v.as_subclass(torch.Tensor) if isinstance(v, cls) else v)
                for k, v in (kwargs or {}).items()
            }
            res = func(*raw_args, **raw_kw)
            if isinstance(res, torch.Tensor):
                return cls(res)
            if isinstance(res, tuple):
                return tuple(cls(x) if isinstance(x, torch.Tensor) else x for x in res)
            return res

    return _FakeCudaTensor


def test_track_gpu_backends_real_internal_call_chains_torch() -> None:
    """All 4 accelerated hooks increment `track_gpu_backends()` when reached via real internal callers."""
    torch = require_torch()
    FakeCudaTensor = _make_fake_cuda_tensor_cls(torch)

    # 1. cuda_viterbi via attach_backend -> TileQuantizer.__call__ -> FastViterbi.__call__ (plus Gate-0).
    tq = trellis.TileQuantizer(32, device="cpu", L=15)

    class _FakeFvExt:
        def fv_launch(self, _y: Any, *_rest: Any) -> None:
            out = _rest[5]
            out.zero_()

    with (
        mock.patch.object(kernels, "select_viterbi_backend", return_value="cuda"),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(multi_processor_count=1),
        ),
        mock.patch.object(kernels, "load_kernel", return_value=_FakeFvExt()),
    ):
        trellis.attach_backend(tq, "cuda")
    tile_in = torch.zeros((2, trellis.TW), dtype=torch.float32)

    def _fake_gate0(*_a: Any, **_kw: Any) -> dict[str, Any]:
        for _ in range(3):
            tq(tile_in)
        return {"ok": True}

    # 2. cuda_fwht via hessian.rotate_h_exact -> had_cols_exact + had_rows_exact.
    class _FakeFwhtExt:
        def fwht128(self, x: Any, _axis: int) -> Any:
            return x

    h_mat = FakeCudaTensor(torch.eye(128, dtype=torch.float64))
    h_sgn = FakeCudaTensor(torch.ones((128,), dtype=torch.float64))

    # 3. triton_gdn via capture.gdn_forward -> capture.forward.gdn_recurrence_triton.
    class _FakeTritonKern:
        def __getitem__(self, _grid: Any) -> Any:
            return lambda *_a, **_kw: None

    gdn_cfg = {
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 2,
        "rms_norm_eps": 1e-6,
    }
    h_dim, qkv_dim = 16, 2 * 16 + 32
    gdn_w = {
        "in_proj_qkv": torch.zeros((qkv_dim, h_dim), dtype=torch.bfloat16),
        "conv1d": torch.zeros((qkv_dim, 1, 2), dtype=torch.float32),
        "in_proj_z": torch.zeros((32, h_dim), dtype=torch.bfloat16),
        "in_proj_b": torch.zeros((1, h_dim), dtype=torch.bfloat16),
        "in_proj_a": torch.zeros((1, h_dim), dtype=torch.bfloat16),
        "A_log": torch.zeros((1,), dtype=torch.float32),
        "dt_bias": torch.zeros((1,), dtype=torch.float32),
        "norm": torch.ones((32,), dtype=torch.float32),
        "out_proj": torch.zeros((h_dim, 32), dtype=torch.bfloat16),
    }
    gdn_x = FakeCudaTensor(torch.zeros((1, 2, h_dim), dtype=torch.float32))

    # 4. simplex_qp via hin.compute_w64_pbunion_L_fast -> hin.w64_fast.solve_simplex_qp_batch.
    class _FakeQpExt:
        def simplex_qp_batch(self, ms: Any, _lip: Any, _max_iter: int, _tol: float) -> Any:
            return torch.full((ms.shape[0], ms.shape[1]), 1.0 / ms.shape[1], dtype=torch.float64)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    x_rot = torch.randn((6, 32), generator=gen, dtype=torch.float64)
    w_tok = torch.ones((6,), dtype=torch.float64)
    hp_rot = torch.eye(32, dtype=torch.float64)
    wids = np.arange(6, dtype=np.int64)

    with (
        mock.patch.object(
            torch.cuda, "current_stream", return_value=types.SimpleNamespace(cuda_stream=0)
        ),
        mock.patch.object(trellis, "verify_fastvit_and_pack_gate", _fake_gate0),
        mock.patch.object(hessian, "_check_cuda_tf32_off"),
        mock.patch.object(hessian, "_load_fwht_ext", return_value=_FakeFwhtExt()),
        mock.patch.object(kernels, "load_kernel", return_value=_FakeTritonKern()),
        mock.patch.object(hin.w64_fast, "_load_qp_ext", return_value=_FakeQpExt()),
    ):
        be0 = kernels.get_backend_usage()
        with P2L.track_gpu_backends() as obs:
            trellis.verify_fastvit_and_pack_gate("cuda")
            tq(tile_in)
            hessian.rotate_h_exact(h_mat, h_sgn)
            capture.gdn_forward(gdn_x, gdn_w, gdn_cfg, use_triton=True)
            hin.compute_w64_pbunion_L_fast(
                x_rot, w_tok, hp_rot, wids, taus=(1.0, float("inf")), B=16
            )
        raw_delta = kernels.backend_usage_delta(be0)
        net_loader = {
            k: int(raw_delta.get(k, 0)) - int(obs.gate0_loader_delta.get(k, 0)) for k in raw_delta
        }
        assert obs.gate0_loader_delta["cuda_viterbi"] == 3
        assert obs["cuda_viterbi"] == 1 and net_loader["cuda_viterbi"] == 1
        assert obs["cuda_fwht"] == 2 and net_loader["cuda_fwht"] == 2
        assert obs["triton_gdn"] == 1 and net_loader["triton_gdn"] == 1
        assert obs["simplex_qp"] == 1 and net_loader["simplex_qp"] == 1
        assert cast(Any, P2L.validate_gpu_backend_usage)(
            {"backends": net_loader}, observed=obs, loader_counts=net_loader
        )
