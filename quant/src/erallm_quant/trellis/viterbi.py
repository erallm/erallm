"""Viterbi backends (eager/compile/Triton/CUDA `FastViterbi`), `TileQuantizer`, and Gate-0 verification."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import hessian, kernels
from erallm_quant._deps import require_torch

from .codec import (
    NW_BY_K,
    RATES_ALL,
    TRELLIS_W15_DIGEST,
    TRELLIS_W15_WINDOW,
    TW,
    VIT_BP_BYTES,
    VIT_BUCKETS,
    _check_finite_np,
    _check_finite_torch,
    _require_positive_finite_scale,
    _require_positive_int,
    plan_fp16_lut,
    trellis_w15_lut_raw,
    viterbi_oracle_np,
)


def bucket_cap(L: int, f: int) -> int:
    return max(
        [b for b in VIT_BUCKETS if TW * b * (1 << (L - f)) <= VIT_BP_BYTES] or [VIT_BUCKETS[0]]
    )


def _step_eager(M: Any, y: Any, lutv: Any) -> tuple[Any, Any]:
    torch = require_torch()

    B = M.shape[0]
    e = (y[:, 0, None, None, None] - lutv[0]).square()
    for p in range(1, lutv.shape[0]):
        e = e + (y[:, p, None, None, None] - lutv[p]).square()
    tot = e + M.unsqueeze(-1)
    val, arg = tot.min(dim=1)
    return val.reshape(B, -1), arg.reshape(B, -1).to(torch.uint8)


_STEP_FN: dict[str, Callable[..., Any]] = {"eager": _step_eager}


def get_step(mode: str) -> Callable[..., Any]:
    if mode not in _STEP_FN:
        if mode != "compile":
            raise ValueError(f"unknown viterbi step mode {mode!r}; expected 'eager' or 'compile'")
        torch = require_torch()

        _STEP_FN[mode] = torch.compile(_step_eager, dynamic=False, fullgraph=True)
    return _STEP_FN[mode]


def viterbi_pass(
    Y: Any,
    lut: Any,
    L: int,
    f: int,
    fixed: Any | None,
    step: Callable[..., Any] = _step_eager,
) -> tuple[Any, Any]:
    """Single Viterbi pass (`Y [B, T, P]`, `lut [P, 2^L]`, `fixed [B] | None` -> `states [B, T]`, `err [B]`)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Y, lut)
    with torch.no_grad():
        B, T, P = Y.shape
        sh = L - f
        nlow, nhi, nw = 1 << sh, 1 << f, 1 << (L - 2 * f)
        dev = Y.device
        lutv = lut.reshape(P, nhi, nw, nhi)
        bp = torch.empty((T, B, nlow), device=dev, dtype=torch.uint8)
        if fixed is None:
            M = torch.zeros((B, nlow), device=dev, dtype=Y.dtype)
            bp[0].zero_()
        else:
            M = torch.full((B, nlow), float("inf"), device=dev, dtype=Y.dtype)
            M[torch.arange(B, device=dev), fixed & (nlow - 1)] = 0.0
            bp[0] = (fixed >> sh).to(torch.uint8).unsqueeze(1).expand(B, nlow)
        for t in range(T - 1):
            M, bp[t + 1] = step(M.view(B, nhi, nw), Y[:, t], lutv)
        yl = Y[:, T - 1]
        e = (yl[:, 0, None] - lut[0]).square()
        for p in range(1, P):
            e = e + (yl[:, p, None] - lut[p]).square()
        cost = M.repeat_interleave(nhi, dim=1) + e
        if fixed is None:
            err, s = cost.min(dim=1)
        else:
            s = fixed.clone()
            err = cost.gather(1, s.unsqueeze(1)).squeeze(1)
        states = torch.empty((B, T), device=dev, dtype=torch.int64)
        ar = torch.arange(B, device=dev)
        for t in range(T - 1, -1, -1):
            states[:, t] = s
            lo = s >> f
            s = (bp[t][ar, lo].long() << sh) | lo
        return states, err


def viterbi_tb(
    Y: Any,
    lut: Any,
    L: int,
    f: int,
    step: Callable[..., Any] = _step_eager,
    batch: int = 4096,
) -> tuple[Any, Any]:
    """EXL3 / QTIP 2-pass tail-biting Viterbi (`Y [B, T, P]`, `lut [P, 2^L]`)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Y, lut)
    batch_i = _require_positive_int(batch, "batch")
    with torch.no_grad():
        B, T, P = Y.shape
        h = T // 2
        st_all = torch.empty((B, T), device=Y.device, dtype=torch.int64)
        err_all = torch.empty((B,), device=Y.device, dtype=Y.dtype)
        for b0 in range(0, B, batch_i):
            b1 = min(b0 + batch_i, B)
            y = Y[b0:b1]
            n = b1 - b0
            if n < batch_i and batch_i < B:
                y = torch.cat([y, y[:1].expand(batch_i - n, T, P)], 0)
            st1, _ = viterbi_pass(torch.roll(y, shifts=-h, dims=1), lut, L, f, None, step)
            s0 = st1[:, h - 1]
            st2, e2 = viterbi_pass(y, lut, L, f, s0, step)
            st_all[b0:b1], err_all[b0:b1] = st2[:n], e2[:n]
        return st_all, err_all


def viterbi_bucketed(Y: Any, lut: Any, L: int, f: int, step: Callable[..., Any]) -> Any:
    """Run `viterbi_tb` on fixed bucket shapes so compiled steps never recompile."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Y, lut)
    B = int(Y.shape[0])
    if B == 0:
        return torch.empty((0, Y.shape[1]), dtype=torch.int64, device=Y.device)
    cap = bucket_cap(L, f)
    out = torch.empty((B, Y.shape[1]), dtype=torch.int64, device=Y.device)
    b0 = 0
    while b0 < B:
        n = min(B - b0, cap)
        bs = next(b for b in VIT_BUCKETS if b >= n)
        y = Y[b0 : b0 + n]
        if n < bs:
            y = torch.cat([y, y[:1].expand(bs - n, *y.shape[1:])], 0)
        st, _ = viterbi_tb(y, lut, L, f, step, batch=bs)
        out[b0 : b0 + n] = st[:n]
        b0 += n
    return out


def run_triton_viterbi(
    Y: Any,
    lut_f32: Any,
    L: int,
    f: int,
    tb: str = "w9c",
    pin_pass: int = 128,
    chunk: int = 2048,
    num_warps: int = 16,
    *,
    cache_dir: str | Path | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> Any:
    torch = require_torch()

    hessian._check_cuda_tf32_off(Y, lut_f32)
    chunk_i = _require_positive_int(chunk, "chunk")
    kern = kernels.load_kernel(
        "fast_viterbi_triton",
        cache_dir=cache_dir,
        allowed_cache_roots=allowed_cache_roots,
    )
    if kern is None:
        raise RuntimeError(
            f"triton viterbi kernel unavailable: {kernels.last_kernel_error('fast_viterbi_triton')}"
        )
    B = int(Y.shape[0])
    dev = Y.device
    nlow = 1 << (L - f)
    out = torch.empty((B, TW), dtype=torch.int32, device=dev)
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    kw: dict[str, Any] = {} if interp else {"num_warps": num_warps, "enable_fp_fusion": False}
    for b0 in range(0, B, chunk_i):
        b1 = min(B, b0 + chunk_i)
        n = b1 - b0
        ms = torch.empty((n, 2, nlow), dtype=torch.float32, device=dev)
        bp = torch.empty((n, TW, nlow), dtype=torch.uint8, device=dev)
        kern[(n,)](
            Y[b0:b1].contiguous(),
            lut_f32,
            ms,
            bp,
            out[b0:b1],
            pin_pass,
            L=L,
            F=f,
            TB=kernels.FV_TB_MODES[tb],
            **kw,
        )
    return out.long()


class FastViterbi:
    """In-process FastViterbi driver preserving exact production CUDA, Triton, and NumPy oracle paths."""

    def __init__(
        self,
        lut_f32: Any,
        L: int,
        f: int,
        device: Any,
        backend: str = "cuda",
        tb: str = "w9c",
        pin_pass: int = 128,
        lut_raw: Any | None = None,
        c: float | None = None,
        lut_mode: int | None = None,
        n_blocks: int | None = None,
        *,
        cache_dir: str | Path | None = None,
        allowed_cache_roots: Iterable[str | Path] = (),
    ) -> None:
        torch = require_torch()

        self.L, self.f, self.tb, self.p = int(L), int(f), str(tb), int(pin_pass)
        self.cfg = kernels.fv_cfg(self.L, self.f)
        if self.tb not in kernels.FV_TB_MODES or not (1 <= self.p <= 128):
            raise ValueError(f"invalid FastViterbi tb={self.tb!r} or pin_pass={self.p}")
        self.device = torch.device(device)
        lut_np = (
            (lut_f32.detach().cpu().numpy() if torch.is_tensor(lut_f32) else np.asarray(lut_f32))
            .astype(np.float32)
            .reshape(-1)
        )
        if lut_np.size != (1 << self.L) or not bool(np.isfinite(lut_np).all()):
            raise ValueError(
                f"invalid lut_f32: size={lut_np.size}, expected={1 << self.L}, finite={bool(np.isfinite(lut_np).all())}"
            )
        if c is not None:
            c = _require_positive_finite_scale(c, "FastViterbi c")
        self.lut_np = lut_np
        raw_np = (
            None
            if lut_raw is None
            else (
                lut_raw.detach().cpu().numpy() if torch.is_tensor(lut_raw) else np.asarray(lut_raw)
            )
        )
        if raw_np is not None:
            _check_finite_np(np.asarray(raw_np, dtype=np.float64), "lut_raw")
            if c is None:
                raw_rms = float(np.sqrt(np.mean(np.square(np.asarray(raw_np, dtype=np.float64)))))
                _require_positive_finite_scale(raw_rms, "FastViterbi lut_raw rms")
        self.plan = plan_fp16_lut(lut_np, raw_np, c) if self.L == 16 else None
        self.lut_mode = kernels.select_viterbi_lut_mode(self.L, self.plan is not None, lut_mode)
        self.raw16 = self.plan["raw16"] if self.plan else lut_np.astype(np.float16)
        self.r_hi = self.plan["r_hi"] if self.plan else 1.0
        self.r_lo = self.plan["r_lo"] if self.plan else 0.0

        eff_backend = kernels.select_viterbi_backend(device=self.device, requested=backend)
        if eff_backend not in ("cuda", "triton", "oracle"):
            raise ValueError(
                f"FastViterbi backend must be 'cuda', 'triton', or 'oracle', got {backend!r}"
            )
        self.backend = eff_backend
        self._cache_dir = cache_dir
        self._allowed_cache_roots = tuple(allowed_cache_roots)
        self._bp_by_stream: dict[tuple[Any, int], Any] = {}
        self._bp_lock = threading.Lock()
        self.n_tiles = 0
        self.ext: Any = None
        if self.backend in ("cuda", "triton"):
            hessian._check_cuda_tf32_off(self.device)
            self.lut_t = torch.from_numpy(lut_np).to(self.device)
            self.lut16_t = torch.from_numpy(self.raw16.view(np.int16).copy()).to(self.device)
            self.n_blocks = (
                n_blocks or torch.cuda.get_device_properties(self.device).multi_processor_count
            )
            if self.backend == "cuda":
                self.ext = kernels.load_kernel(
                    "fast_viterbi",
                    configs=[(self.L, self.f, self.lut_mode)],
                    cache_dir=cache_dir,
                    allowed_cache_roots=allowed_cache_roots,
                )
                if self.ext is None:
                    raise RuntimeError(
                        f"fast_viterbi CUDA kernel build/load failed: {kernels.last_kernel_error('fast_viterbi')}"
                    )
            else:
                kern = kernels.load_kernel(
                    "fast_viterbi_triton",
                    cache_dir=cache_dir,
                    allowed_cache_roots=allowed_cache_roots,
                )
                if kern is None:
                    raise RuntimeError(
                        f"triton viterbi kernel unavailable: {kernels.last_kernel_error('fast_viterbi_triton')}"
                    )

    def _get_bp_buffer(self, need: int, torch_mod: Any) -> Any:
        stream = torch_mod.cuda.current_stream(self.device)
        stream_id = int(getattr(stream, "cuda_stream", id(stream)))
        key = (self.device, stream_id)
        with self._bp_lock:
            bp = self._bp_by_stream.get(key)
            if bp is None or int(bp.numel()) < need:
                bp = torch_mod.empty(need, dtype=torch_mod.uint8, device=self.device)
                self._bp_by_stream[key] = bp
            return bp

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "L": self.L,
            "f": self.f,
            "tb": self.tb,
            "pin_pass": self.p,
            "lut_mode": kernels.FV_LUT_MODES[self.lut_mode],
            "fp16_plan": None if self.plan is None else self.plan["kind"],
            "source_md5": kernels.fv_source_md5(),
        }

    def __call__(self, Y: Any) -> Any:
        torch = require_torch()

        with torch.no_grad():
            B = int(Y.shape[0])
            self.n_tiles += B
            if self.backend == "oracle":
                y_np = (
                    (Y.detach().cpu().numpy() if torch.is_tensor(Y) else np.asarray(Y))
                    .astype(np.float32)
                    .reshape(B, TW)
                )
                if B == 0:
                    st = np.empty((0, TW), dtype=np.int64)
                else:
                    st = viterbi_oracle_np(y_np, self.lut_np, self.L, self.f, self.tb, self.p)
                out = torch.from_numpy(st)
                return out.to(Y.device) if torch.is_tensor(Y) else out

            hessian._check_cuda_tf32_off(self.device, Y)
            y = Y.to(self.device, torch.float32).reshape(B, TW).contiguous()
            if B == 0:
                return torch.empty((0, TW), dtype=torch.int64, device=self.device)
            _check_finite_torch(y, "Y")
            if self.backend == "triton":
                out_t = run_triton_viterbi(
                    y,
                    self.lut_t,
                    self.L,
                    self.f,
                    self.tb,
                    self.p,
                    cache_dir=self._cache_dir,
                    allowed_cache_roots=self._allowed_cache_roots,
                )
                kernels.record_backend_usage("triton_viterbi")
                return out_t
            grid = min(B, int(self.n_blocks))
            need = grid * TW * kernels.FV_NT * self.cfg["WORD_BYTES"]
            bp = self._get_bp_buffer(need, torch)
            out = torch.empty((B, TW), dtype=torch.int32, device=self.device)
            self.ext.fv_launch(
                y,
                self.lut_t,
                self.lut16_t,
                float(self.r_hi),
                float(self.r_lo),
                bp,
                out,
                self.L,
                self.f,
                self.lut_mode,
                self.p,
                kernels.FV_TB_MODES[self.tb],
                grid,
            )
            kernels.record_backend_usage("cuda_viterbi")
            return out.long()


class TileQuantizer:
    """16x16-tile (256-step tail-biting trellis) quantizer for one `trellis-w15` rate."""

    def __init__(
        self,
        n_words: int,
        device: Any,
        step_mode: str = "eager",
        lut_raw: np.ndarray | None = None,
        L: int = TRELLIS_W15_WINDOW,
    ) -> None:
        torch = require_torch()

        self.n = int(n_words)
        self.L = int(L)
        if self.n <= 0 or self.n % 16 != 0:
            raise ValueError(f"n_words must be a positive multiple of 16, got {n_words}")
        self.f = self.n // 16
        if 2 * self.f > self.L or self.f > 8:
            raise ValueError(f"unsupported (L, f) = ({self.L}, {self.f})")
        lut = trellis_w15_lut_raw(self.n) if lut_raw is None else np.asarray(lut_raw, np.float64)
        if lut.shape != (1 << self.L,):
            raise ValueError(f"lut_raw shape {lut.shape} != ({1 << self.L},)")
        _check_finite_np(lut, "lut_raw")
        self.lut_raw = torch.from_numpy(lut).to(device, torch.float64)
        self.c = _require_positive_finite_scale(
            float(self.lut_raw.square().mean().sqrt()), "TileQuantizer c"
        )
        self.lut_n = (self.lut_raw / self.c).float()
        _check_finite_torch(self.lut_n, "lut_n")
        self.step = get_step(step_mode)
        self.n_tiles = 0
        self._fv: FastViterbi | None = None

    def __call__(self, T_raw: Any) -> tuple[Any, Any]:
        torch = require_torch()

        hessian._check_cuda_tf32_off(T_raw, self.lut_raw)
        c_val = _require_positive_finite_scale(self.c, "TileQuantizer c")
        with torch.no_grad():
            _check_finite_torch(T_raw, "T_raw")
            if self._fv is not None:
                Yn = (T_raw.double() / c_val).float().reshape(T_raw.shape[0], TW)
                st = self._fv(Yn)
                self.n_tiles += int(T_raw.shape[0])
                return self.lut_raw[st], st
            Yn = (T_raw.double() / c_val).float().reshape(T_raw.shape[0], TW, 1)
            st = viterbi_bucketed(Yn, self.lut_n.unsqueeze(0), self.L, self.f, self.step)
            self.n_tiles += int(T_raw.shape[0])
            return self.lut_raw[st], st


def attach_backend(
    q: TileQuantizer,
    backend: str,
    *,
    cache_dir: str | Path | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> TileQuantizer:
    """Attach a `FastViterbi` backend (`cuda`, `triton`, or `oracle`) to `TileQuantizer`."""
    c_val = _require_positive_finite_scale(q.c, "TileQuantizer c")
    q._fv = FastViterbi(
        q.lut_n,
        q.L,
        q.f,
        q.lut_raw.device,
        backend=backend,
        tb="w9c",
        pin_pass=128,
        lut_raw=q.lut_raw.detach().cpu().numpy(),
        c=c_val,
        cache_dir=cache_dir,
        allowed_cache_roots=allowed_cache_roots,
    )
    return q


def build_quants_w15_wave1(
    dev: Any,
    *,
    backend: str = "cuda",
    rates: tuple[int, ...] = RATES_ALL,
    cache_dir: str | Path | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> dict[int, TileQuantizer]:
    """Build `trellis-w15` (`L=15`) tile quantizers for all configured bitwidths (`K in {2,3,4,5,6}`)."""
    eff_backend = kernels.select_viterbi_backend(device=dev, requested=backend)
    step_mode = "compile" if eff_backend == "compile" else "eager"
    quants: dict[int, TileQuantizer] = {}
    for k in rates:
        nw = NW_BY_K[int(k)]
        qz = TileQuantizer(
            nw, dev, step_mode, lut_raw=trellis_w15_lut_raw(nw), L=TRELLIS_W15_WINDOW
        )
        if eff_backend in ("cuda", "triton", "oracle"):
            attach_backend(
                qz, eff_backend, cache_dir=cache_dir, allowed_cache_roots=allowed_cache_roots
            )
        if qz.L != TRELLIS_W15_WINDOW or qz.f != int(k):
            raise AssertionError(f"unexpected quantizer geometry: L={qz.L}, f={qz.f} vs K={k}")
        quants[nw] = qz
    return quants


def build_quantizers(
    dev: Any,
    *,
    backend: str = "cuda",
    rates: tuple[int, ...] = RATES_ALL,
    cache_dir: str | Path | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> dict[int, TileQuantizer]:
    return build_quants_w15_wave1(
        dev,
        backend=backend,
        rates=rates,
        cache_dir=cache_dir,
        allowed_cache_roots=allowed_cache_roots,
    )


def gate_tiles(n_tiles: int, q: TileQuantizer, seed: int) -> Any:
    """Deterministic Gate-0 test tile batch for FastViterbi verification."""
    torch = require_torch()

    n_t = _require_positive_int(n_tiles, "n_tiles")
    g = torch.Generator().manual_seed(int(seed))
    T = torch.randn(n_t, TW, generator=g, dtype=torch.float64) * q.c
    if n_t >= 8:
        T[0] = 0.0
        T[1, :32], T[1, 32:64] = 7.5 * q.c, -7.5 * q.c
        T[2] = q.lut_raw.cpu()[torch.randint(0, 1 << q.L, (TW,), generator=g)]
        T[3] = torch.round(T[3] / q.c * 4) / 4 * q.c
        T[4] *= 0.05
        T[5] *= 3.0
    return T


def verify_fastvit_and_pack_gate(
    dev: Any,
    *,
    n_tiles: int = 256,
    backend: str = "cuda",
    rates: tuple[int, ...] = RATES_ALL,
    cache_dir: str | Path | None = None,
    allowed_cache_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Gate-0: verify `trellis-w15` FastViterbi == eager + GPU pack_words + decode 0-ULP across rates."""
    import time

    torch = require_torch()

    from .pack import decode_states_torch, pack_words, pack_words_gpu

    hessian._check_cuda_tf32_off(dev)
    res: dict[str, Any] = {
        "codebook": f"trellis-w15 (L={TRELLIS_W15_WINDOW}, digest {TRELLIS_W15_DIGEST})",
        "backend": str(backend),
        "n_tiles": int(n_tiles),
        "rates": {},
    }
    for k in rates:
        nw = NW_BY_K[int(k)]
        lut_raw = trellis_w15_lut_raw(nw)
        q_ref = TileQuantizer(nw, dev, "eager", lut_raw=lut_raw, L=TRELLIS_W15_WINDOW)
        q_fast = attach_backend(
            TileQuantizer(nw, dev, "eager", lut_raw=lut_raw, L=TRELLIS_W15_WINDOW),
            backend,
            cache_dir=cache_dir,
            allowed_cache_roots=allowed_cache_roots,
        )
        T_in = gate_tiles(int(n_tiles), q_ref, 7000 + nw).to(dev)
        t0 = time.perf_counter()
        _, st_ref = q_ref(T_in)
        if getattr(dev, "type", str(dev)) == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        vals_f, st_fast = q_fast(T_in)
        if getattr(dev, "type", str(dev)) == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        mism_vit = int((st_ref != st_fast).sum().item())
        w_cpu = pack_words(st_fast, nw)
        w_gpu = pack_words_gpu(st_fast, nw)
        mism_pack = int((w_cpu != w_gpu).sum())
        st_dec = decode_states_torch(
            torch.from_numpy(w_gpu.astype(np.int64)).to(dev), nw, TRELLIS_W15_WINDOW
        )
        mism_dec = int((st_dec != st_fast.to(torch.int64)).sum().item())
        val_err = float((q_fast.lut_raw[st_dec] - vals_f).abs().max().item())
        assert q_fast._fv is not None
        rec = {
            "L": TRELLIS_W15_WINDOW,
            "f": int(k),
            "nw": nw,
            "mismatch_viterbi": mism_vit,
            "mismatch_gpu_pack": mism_pack,
            "mismatch_w2_decode": mism_dec,
            "max_abs_val_err": val_err,
            "eager_s": round(t1 - t0, 3),
            "fast_s": round(t2 - t1, 3),
            **q_fast._fv.describe(),
        }
        res["rates"][f"K{int(k)}_nw{nw}"] = rec
        if mism_vit != 0 or mism_pack != 0 or mism_dec != 0 or val_err != 0.0:
            res["verdict"] = "FAIL"
            raise AssertionError(f"Wave-1 Gate-0 FAILED at K={k} (nw={nw}): {rec}")
    res["verdict"] = "PASS"
    return res
