"""0-GPU CPU unit tests for `kernels` registry/dispatch/loader and `trellis` NumPy codec/pack."""

from __future__ import annotations

import os
import threading
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from erallm_quant import kernels, trellis
from erallm_quant.kernels import loader as kernel_loader


def test_kernel_registry_sha256_and_dispatch_policies(tmp_path: Path) -> None:
    verified = kernels.verify_kernel_sources_sha256()
    assert len(verified) == 8
    assert kernels.fv_source_md5() == "a65186df32f9cd05f59b9f10e63e81e1"
    for attr in ("FV_KERNEL_CORE", "FV_LAUNCHER_SRC", "FV128_KERNEL_CORE", "FV128_LAUNCHER_SRC"):
        src = getattr(kernels, attr)
        assert src.startswith("\n") and src.endswith("\n"), (
            f"{attr} lost load_inline boundary newlines"
        )

    cfg15_4 = kernels.fv_cfg(15, 4)
    assert cfg15_4["NLOW"] == 2048 and cfg15_4["NHI"] == 16 and cfg15_4["BB"] == 4
    assert kernels.fv128_word_bytes(4) == 2
    with pytest.raises(ValueError):
        kernels.fv_cfg(14, 4)
    with pytest.raises(ValueError):
        kernels.fv128_word_bytes(7)

    assert kernels.select_viterbi_backend(device="cpu", requested="auto") == "eager"
    assert kernels.select_viterbi_backend(device="cuda:0", requested="auto") == "cuda"
    assert (
        kernels.select_viterbi_backend(device="cuda", requested="triton", has_triton_mod=True)
        == "triton"
    )
    with pytest.raises(ValueError, match="CUDA device"):
        kernels.select_viterbi_backend(device="cpu", requested="cuda")
    with pytest.raises(ValueError, match="triton is not installed"):
        kernels.select_viterbi_backend(device="cuda", requested="triton", has_triton_mod=False)

    assert (
        kernels.select_fwht_backend(is_cuda=True, dtype="float32", ndim=2, dim_len=256, env={})
        == "cuda_ext"
    )
    assert (
        kernels.select_fwht_backend(
            is_cuda=True, dtype="float32", ndim=2, dim_len=256, env={"W3_FAST_NO_FWHT_EXT": "1"}
        )
        == "torch"
    )
    assert (
        kernels.select_fwht_backend(is_cuda=False, dtype="float32", ndim=2, dim_len=256, env={})
        == "torch"
    )

    assert kernels.select_qp_backend(env={}) == "cpp_ext"
    assert kernels.select_qp_backend(force_np=True, env={}) == "numpy"
    assert kernels.select_qp_backend(env={"W3_FAST_QP_NO_EXT": "1"}) == "numpy"

    assert kernels.select_gdn_backend(is_cuda=True, dk=128, dv=128, has_triton_mod=True) == "triton"
    assert kernels.select_gdn_backend(is_cuda=True, dk=96, dv=128, has_triton_mod=True) == "torch"
    assert kernels.select_gdn_backend(is_cuda=False, dk=128, dv=128, has_triton_mod=True) == "torch"

    c_root = (tmp_path / "kcache").resolve()
    c_root.mkdir()
    assert (
        kernels.resolve_kernel_cache_dir(
            "fast_viterbi",
            env={"TORCH_EXTENSIONS_DIR": str(c_root / "ext")},
            allowed_cache_roots=(c_root,),
        )
        == c_root / "ext"
    )
    with pytest.raises(ValueError, match="outside site allowed_cache_roots"):
        kernels.resolve_kernel_cache_dir(
            "fast_viterbi",
            env={"TORCH_EXTENSIONS_DIR": str(tmp_path / "outside_ext")},
            allowed_cache_roots=(c_root,),
        )

    # Backend usage counters
    kernels.reset_backend_usage()
    before = kernels.get_backend_usage()
    kernels.record_backend_usage("cuda_viterbi", 3)
    kernels.record_backend_usage("simplex_qp", 2)
    delta = kernels.backend_usage_delta(before)
    assert delta["cuda_viterbi"] == 3 and delta["simplex_qp"] == 2
    with pytest.raises(KeyError):
        kernels.record_backend_usage("unknown_backend")


def test_triton_cache_binding_conflict_and_per_key_loader_lock(tmp_path: Path) -> None:
    kernels.reset_kernel_cache()
    c1 = (tmp_path / "triton_c1").resolve()
    c2 = (tmp_path / "triton_c2").resolve()
    c1.mkdir()
    c2.mkdir()

    class _CacheKnob:
        def __init__(self, d: str) -> None:
            self.dir = d

    fake_triton = types.SimpleNamespace(knobs=types.SimpleNamespace(cache=_CacheKnob(str(c1))))
    calls = 0
    barrier = threading.Barrier(2)

    def _fake_builder() -> str:
        nonlocal calls
        calls += 1
        return "fake_gdn_kernel"

    with (
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(kernel_loader, "require_triton", return_value=fake_triton),
        mock.patch.object(kernel_loader, "_build_gdn_triton_kernel", side_effect=_fake_builder),
    ):
        os.environ.pop("TRITON_CACHE_DIR", None)
        out: list[object] = []

        def _worker() -> None:
            barrier.wait()
            out.append(
                kernels.load_kernel("triton_gdn", cache_dir=c1, allowed_cache_roots=(c1, c2))
            )

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert out == ["fake_gdn_kernel", "fake_gdn_kernel"]
        assert calls == 1

        with pytest.raises(ValueError, match="conflicts with"):
            kernels.load_kernel("triton_gdn", cache_dir=c2, allowed_cache_roots=(c1, c2))

    kernels.reset_kernel_cache()


def test_numpy_viterbi_oracle_fp16_lut_planner_and_pack_roundtrip() -> None:
    rng = np.random.default_rng(42)
    for k in (2, 3, 4, 5, 6):
        nw = trellis.NW_BY_K[k]
        lut_raw = trellis.trellis_w15_lut_raw(nw)
        c_scale = float(np.sqrt(np.mean(lut_raw * lut_raw)))
        lut_f32 = (lut_raw / c_scale).astype(np.float32)

        plan = trellis.plan_fp16_lut(lut_f32, lut_raw=lut_raw, c=c_scale)
        assert plan is not None
        assert np.array_equal(
            trellis.fma_norm_np(plan["raw16"], np.float32(plan["r_hi"]), np.float32(plan["r_lo"])),
            lut_f32,
        )

    # Small synthetic L=8 Viterbi check for speed in pure NumPy
    lut_small = rng.standard_normal(1 << 8).astype(np.float32)
    y_small = rng.standard_normal((2, 256)).astype(np.float32)
    for tb in ("w9c", "c22"):
        st = trellis.viterbi_oracle_np(y_small, lut_small, L=8, f=2, tb=tb, pin_pass=32)
        assert st.shape == (2, 256)
        trellis.assert_tailbiting(st, L=8, f=2)

    # Exact bit-packing roundtrip on real L=15 window across all rates
    for k in (2, 3, 4, 5, 6):
        nw = trellis.NW_BY_K[k]
        bits = rng.integers(0, 2, size=(4, 256 * k), dtype=np.uint32)
        states = np.zeros((4, 256), dtype=np.int64)
        for pos in range(256):
            end = (pos + 1) * k
            win = np.zeros(4, dtype=np.int64)
            for b in range(15):
                bit_idx = (end - 15 + b) % (256 * k)
                win = (win << 1) | bits[:, bit_idx].astype(np.int64)
            states[:, pos] = win
        trellis.assert_tailbiting(states, L=15, f=k)
        words = trellis.pack_words(states, nw)
        assert words.shape == (4, nw // 2)
        assert words.dtype == np.uint32
        decoded = trellis.decode_states_np(words, nw, L=15)
        assert np.array_equal(decoded, states)


def test_cuda_kernels_include_torch_extension_first() -> None:
    """All 4 CUDA kernel sources keep `<torch/extension.h>` first under clang-format off/on guards."""
    expected_includes: dict[str, list[str]] = {
        "FV_LAUNCHER_SRC": [
            "#include <torch/extension.h>",
            "#include <ATen/cuda/CUDAContext.h>",
            "#include <c10/cuda/CUDAGuard.h>",
            "#include <c10/cuda/CUDAException.h>",
        ],
        "FV128_LAUNCHER_SRC": [
            "#include <torch/extension.h>",
            "#include <ATen/cuda/CUDAContext.h>",
            "#include <c10/cuda/CUDAGuard.h>",
            "#include <c10/cuda/CUDAException.h>",
        ],
        "FWHT_CUDA_SRC": [
            "#include <torch/extension.h>",
            "#include <ATen/cuda/CUDAContext.h>",
            "#include <c10/cuda/CUDAGuard.h>",
            "#include <cuda_runtime.h>",
        ],
        "VITERBI_NG_CUDA_SRC": [
            "#include <torch/extension.h>",
            "#include <ATen/cuda/CUDAContext.h>",
            "#include <c10/cuda/CUDAGuard.h>",
            "#include <cuda_runtime.h>",
            "#include <limits.h>",
            "#include <math.h>",
            "#include <stdint.h>",
        ],
    }
    for attr, want in expected_includes.items():
        src = str(getattr(kernels, attr))
        lines = [ln.strip() for ln in src.splitlines()]
        inc_lines = [ln for ln in lines if ln.startswith("#include")]
        assert inc_lines == want, f"{attr} include order mismatch: {inc_lines} != {want}"
        off_idxs = [i for i, ln in enumerate(lines) if ln == "// clang-format off"]
        on_idxs = [i for i, ln in enumerate(lines) if ln == "// clang-format on"]
        assert len(off_idxs) == 1 and len(on_idxs) == 1, f"{attr} must guard only the include block"
        guarded = [ln for ln in lines[off_idxs[0] + 1 : on_idxs[0]] if ln]
        assert guarded == want, f"{attr} clang-format off/on block must wrap only #include lines"
