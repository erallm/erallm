"""In-process SH_G input Hessian, Hadamard rotation, and batched Cholesky/block-LDL primitives.

Pure in-process implementation with zero external pipeline wrappers.
Torch is imported lazily so this module remains CPU-importable under numpy-only environments.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from erallm_quant import kernels
from erallm_quant._deps import require_torch, require_torch_nn_functional

DEFAULT_TAU_SHG = 1024.0
DEFAULT_DAMP = 0.01
N_PRIOR_TOK = 2048
SIGMA_CTRL = 0.025
MIN_HITS_CTRL = 64
GRAM_CHUNK = 1024
BLOCKED_MIN_D = 1024
BLOCKED_NB = 256
_INV_SQRT128 = 1.0 / math.sqrt(128.0)


def ldl16_fp32_enabled() -> bool:
    return os.environ.get("W3_FAST_LDL_FP32", "1") == "1"


def assert_tf32_off(torch_mod: Any = None) -> None:
    """Fail closed if any PyTorch TF32 flag or non-highest FP32 matmul precision is active."""
    if torch_mod is None:
        torch_mod = require_torch()

    if bool(torch_mod.backends.cuda.matmul.allow_tf32):
        raise RuntimeError(
            "TF32 must be disabled for exact IEEE-FP32 CUDA numerics: "
            "torch.backends.cuda.matmul.allow_tf32 is True"
        )
    if bool(torch_mod.backends.cudnn.allow_tf32):
        raise RuntimeError(
            "TF32 must be disabled for exact IEEE-FP32 CUDA numerics: "
            "torch.backends.cudnn.allow_tf32 is True"
        )
    if hasattr(torch_mod, "get_float32_matmul_precision"):
        prec = str(torch_mod.get_float32_matmul_precision())
        if prec != "highest":
            raise RuntimeError(
                "TF32 must be disabled for exact IEEE-FP32 CUDA numerics: "
                f"torch.get_float32_matmul_precision()={prec!r} != 'highest'"
            )


def enforce_tf32_off(torch_mod: Any = None) -> None:
    """Disable TF32 flags and set FP32 matmul precision to 'highest', then verify via `assert_tf32_off`."""
    if torch_mod is None:
        torch_mod = require_torch()

    torch_mod.backends.cuda.matmul.allow_tf32 = False
    torch_mod.backends.cudnn.allow_tf32 = False
    if hasattr(torch_mod, "set_float32_matmul_precision"):
        torch_mod.set_float32_matmul_precision("highest")
    assert_tf32_off(torch_mod)


def _check_cuda_tf32_off(*tensors_or_devices: Any) -> None:
    """Hard-check TF32 is disabled whenever a CUDA tensor or CUDA device enters an in-process numeric routine."""
    is_cuda = False
    for obj in tensors_or_devices:
        if obj is None:
            continue
        if hasattr(obj, "is_cuda") and bool(obj.is_cuda):
            is_cuda = True
            break
        if hasattr(obj, "type") and obj.type == "cuda":
            is_cuda = True
            break
        if isinstance(obj, str) and obj.startswith("cuda"):
            is_cuda = True
            break
    if is_cuda:
        assert_tf32_off()


def _eye_like(d: int, dtype: Any, dev: Any) -> Any:
    torch = require_torch()

    return torch.eye(d, dtype=dtype, device=dev)


# =============================================================================
# 1. Exact Sylvester H128 FWHT Butterfly & Hessian Rotation (CPU + optional CUDA)
# =============================================================================
_FWHT_CUDA = kernels.FWHT_CUDA_SRC
_FWHT_CPP = kernels.FWHT_CPP_DECL


def _load_fwht_ext() -> Any:
    return kernels.load_kernel("fwht128")


def _fwht_ok(x: Any, dim_len: int) -> bool:
    return (
        kernels.select_fwht_backend(
            is_cuda=bool(x.is_cuda),
            dtype=x.dtype,
            ndim=int(x.dim()),
            dim_len=int(dim_len),
        )
        == "cuda_ext"
    )


def had_cols(x: Any) -> Any:
    """Blockwise Sylvester H128 / sqrt(128) along last dim via exact IEEE add/sub butterfly."""
    torch = require_torch()

    s = x.shape
    if len(s) < 1 or int(s[-1]) <= 0 or int(s[-1]) % 128 != 0:
        raise ValueError(
            f"had_cols requires last dim to be a positive multiple of 128, got shape {tuple(s)}"
        )
    y = x.reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return (y.reshape(s) * _INV_SQRT128).contiguous()


def had_rows(x: Any) -> Any:
    s = x.shape
    if len(s) < 2 or int(s[-2]) <= 0 or int(s[-2]) % 128 != 0:
        raise ValueError(
            f"had_rows requires dim -2 to be a positive multiple of 128, got shape {tuple(s)}"
        )
    return had_cols(x.transpose(-1, -2)).transpose(-1, -2)


def had_cols_exact(x: Any) -> Any:
    """Bit-identical `had_cols` (uses fused CUDA FWHT-128 kernel on CUDA when available)."""
    s = x.shape
    if len(s) < 1 or int(s[-1]) <= 0 or int(s[-1]) % 128 != 0:
        raise ValueError(
            f"had_cols_exact requires last dim to be a positive multiple of 128, got shape {tuple(s)}"
        )
    if _fwht_ok(x, int(s[-1])):
        ext = _load_fwht_ext()
        if ext is not None:
            out = ext.fwht128(x.contiguous(), 0)
            kernels.record_backend_usage("cuda_fwht")
            return out
    return had_cols(x)


def had_rows_exact(x: Any) -> Any:
    """Bit-identical `had_rows` (uses fused CUDA FWHT-128 kernel on CUDA when available)."""
    s = x.shape
    if len(s) < 2 or int(s[-2]) <= 0 or int(s[-2]) % 128 != 0:
        raise ValueError(
            f"had_rows_exact requires dim -2 to be a positive multiple of 128, got shape {tuple(s)}"
        )
    if _fwht_ok(x, int(s[-2])):
        ext = _load_fwht_ext()
        if ext is not None:
            out = ext.fwht128(x.contiguous(), 1)
            kernels.record_backend_usage("cuda_fwht")
            return out
    return had_rows(x)


def rotate_h(H: Any, s: Any) -> Any:
    """H [..., d, d] original basis -> Had diag(s) H diag(s) Had."""
    return had_rows(had_cols(H * s[..., :, None] * s[..., None, :]))


def rotate_h_exact(H: Any, s: Any) -> Any:
    """Bit-identical `rotate_h` using `had_cols_exact` / `had_rows_exact` (fused CUDA FWHT-128 when available)."""
    return had_rows_exact(had_cols_exact(H * s[..., :, None] * s[..., None, :]))


# =============================================================================
# 2. SH_G Normalization, Shrinkage, Damping, and Gram Accumulators
# =============================================================================
def nrm_h(H: Any) -> Any:
    torch = require_torch()

    d = torch.diagonal(H, dim1=-2, dim2=-1).mean(-1)
    return H / d.clamp(min=1e-300)[..., None, None]


def shrink_h(H_e: Any | None, n_e: float, H_prior: Any, tau: float) -> Any:
    if H_e is None or n_e <= 0:
        return nrm_h(H_prior)
    if tau <= 0:
        return nrm_h(H_e)
    return nrm_h(
        (float(n_e) * nrm_h(H_e) + float(tau) * nrm_h(H_prior)) / (float(n_e) + float(tau))
    )


def shrink_h_batched(H_e: Any, n_e: Any, H_prior: Any, tau: float) -> Any:
    """Batched `shrink_h` for `n_e [E] > 0`."""
    if tau <= 0:
        return nrm_h(H_e)
    n = n_e.to(H_e.dtype)[:, None, None]
    return nrm_h((n * nrm_h(H_e) + float(tau) * nrm_h(H_prior)) / (n + float(tau)))


def damped_h(H: Any, rel: float) -> Any:
    torch = require_torch()

    A = H.clone()
    d = torch.diagonal(A, dim1=-2, dim2=-1)
    d.add_(float(rel) * d.mean(-1, keepdim=True))
    return A


def gram32_acc_(H64: Any, A32: Any, B32: Any | None = None, chunk: int = GRAM_CHUNK) -> Any:
    """In-place `H64 += A32^T @ B32` via FP32 GEMMs over <= `chunk` rows with FP64 cross-chunk accumulation."""
    _check_cuda_tf32_off(H64, A32, B32)
    B = A32 if B32 is None else B32
    n = int(A32.shape[0])
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        H64.add_((A32[c0:c1].T @ B[c0:c1]).double())
    return H64


def weighted_gram_rows_(H64: Any, X: Any, p2: Any | None, chunk: int = GRAM_CHUNK) -> Any:
    """`H64 += sum_t p2_t x_t x_t^T` for `X [n, d]` (FP32 chunked GEMMs + FP64 cross-chunk sum)."""
    _check_cuda_tf32_off(H64, X, p2)
    n = int(X.shape[0])
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        Xc = X[c0:c1]
        Xd = Xc.double()
        A = (Xd * p2[c0:c1, None]).float() if p2 is not None else Xd.float()
        H64.add_((A.T @ Xd.float()).double())
        del Xc, Xd, A
    return H64


def _wgram_acc_(H64: Any, X: Any, p2: Any | None, fp32_gram: bool) -> Any:
    """`H64 += (X64 * p2)^T @ X64` (reference FP64 `addmm_`) or its FP32-chunked fast equivalent."""
    _check_cuda_tf32_off(H64, X, p2)
    if not fp32_gram:
        Xd = X.double()
        H64.addmm_((Xd * p2[:, None]).T if p2 is not None else Xd.T, Xd)
        return H64
    Xd = X.double()
    A32 = (Xd * p2[:, None]).float() if p2 is not None else Xd.float()
    return gram32_acc_(H64, A32, Xd.float())


def compute_hp_gu_q4(mm_cpu: Any, dev: Any, chunk: int = 32768, fp32_gram: bool = False) -> Any:
    """All-token layer-shared prior Gram `E[x x^T]` for gate/up (`[D, D]` FP64)."""
    torch = require_torch()

    _check_cuda_tf32_off(dev, mm_cpu)
    d = int(mm_cpu.shape[1])
    n = int(mm_cpu.shape[0])
    H = torch.zeros((d, d), dtype=torch.float64, device=dev)
    with torch.no_grad():
        for i0 in range(0, n, chunk):
            if fp32_gram:
                X32 = mm_cpu[i0 : i0 + chunk].to(dev, dtype=torch.float32)
                gram32_acc_(H, X32)
                del X32
                continue
            X = mm_cpu[i0 : i0 + chunk].to(dev, dtype=torch.float32).double()
            H.addmm_(X.T, X)
            del X
    return H / max(float(n), 1.0)


def expert_h_in_shg_q4(
    idx: np.ndarray,
    wts: np.ndarray,
    mm_h: Any,
    Wgu_e: Any,
    X_prior: Any,
    Hp_gu: Any,
    tau: float = DEFAULT_TAU_SHG,
    damp: float = DEFAULT_DAMP,
    acc_chunk: int = 16384,
    Wgu_e_for_dn: Any | None = None,
    need_gu: bool = True,
    need_dn: bool = True,
    fp32_gram: bool = False,
) -> dict[str, Any]:
    """Dimension-generic `SH_G` p^2-weighted cold-expert-shrunk input Hessians."""
    torch = require_torch()
    F = require_torch_nn_functional()

    _check_cuda_tf32_off(Wgu_e, Wgu_e_for_dn, Hp_gu)
    dev = Wgu_e.device
    d_hid = int(mm_h.shape[1])
    d_inter = int(Wgu_e.shape[0]) // 2
    n_e = int(idx.size)
    Wgu_dn = Wgu_e if Wgu_e_for_dn is None else Wgu_e_for_dn

    def _mid(X: Any, W_use: Any) -> Any:
        gu = (X.to(W_use.dtype) @ W_use.T).float()
        return F.silu(gu[:, :d_inter]) * gu[:, d_inter:]

    with torch.no_grad():
        Hp_dn = None
        if need_dn:
            mp = _mid(X_prior.float(), Wgu_dn)
            if fp32_gram:
                Hp_dn = gram32_acc_(
                    torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev), mp.float()
                )
                Hp_dn = Hp_dn / max(float(mp.shape[0]), 1.0)
            else:
                Hp_dn = (mp.double().T @ mp.double()) / max(float(mp.shape[0]), 1.0)
            del mp

        if n_e > 0:
            He_gu = (
                torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev) if need_gu else None
            )
            He_dn = (
                torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
                if need_dn
                else None
            )
            for c0 in range(0, n_e, acc_chunk):
                c1 = min(c0 + acc_chunk, n_e)
                X = mm_h[torch.from_numpy(idx[c0:c1])].to(dev, dtype=torch.float32)
                p2 = torch.from_numpy(wts[c0:c1]).to(dev, dtype=torch.float32).square().double()
                if need_gu:
                    _wgram_acc_(He_gu, X, p2, fp32_gram)
                if need_dn:
                    _wgram_acc_(He_dn, _mid(X, Wgu_dn), p2, fp32_gram)
                del X, p2
        else:
            He_gu = He_dn = None

        H_gu = damped_h(shrink_h(He_gu, n_e, Hp_gu, tau), damp) if need_gu else None
        H_dn = damped_h(shrink_h(He_dn, n_e, Hp_dn, tau), damp) if need_dn else None
    return {"H_gu": H_gu, "H_dn": H_dn, "n_e": n_e, "fallback_I": False}


# =============================================================================
# 3. Cholesky & Block-LDL Factors (ref FP64 + fast batched/blocked FP32)
# =============================================================================
def chol_spd_torch(A: Any) -> Any:
    """Lower Cholesky `A = C C^T` in FP64 with escalating tiny ridge fallback on near-singular input."""
    torch = require_torch()

    As = 0.5 * (A + A.T)
    d = int(As.shape[0])
    md = max(float(torch.diagonal(As).mean().item()), 1e-12)
    eye = torch.eye(d, dtype=torch.float64, device=As.device)
    for mult in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
        cand = As if mult == 0.0 else (As + (mult * md) * eye)
        try:
            return torch.linalg.cholesky(cand)
        except RuntimeError:
            continue
    raise RuntimeError("chol_spd_torch failed even after 1e-2 ridge escalation")


def block_ldl_L_from_chol_torch(C: Any, B: int = 16) -> Any:
    """Extract unit block-lower `L in L_1(m, B)` from lower Cholesky `C` (`C C^T = L D L^T`)."""
    torch = require_torch()

    d = int(C.shape[0])
    m = d // B
    L = torch.zeros_like(C)
    for b in range(m):
        s, e = b * B, (b + 1) * B
        Cbb = C[s:e, s:e]
        L[s:, s:e] = torch.linalg.solve_triangular(Cbb.T, C[s:, s:e].T, upper=True).T
    return L


def block_ldl_T_from_chol_torch(C: Any, B: int = 16) -> Any:
    """Extract `T = L^{-1} in L_1(m, B)` from lower Cholesky `C`."""
    torch = require_torch()

    d = int(C.shape[0])
    m = d // B
    eye = torch.eye(d, dtype=torch.float64, device=C.device)
    Cinv = torch.linalg.solve_triangular(C, eye, upper=False)
    T = torch.zeros_like(Cinv)
    for b in range(m):
        s, e = b * B, (b + 1) * B
        T[s:e, :e] = C[s:e, s:e] @ Cinv[s:e, :e]
    return T


def chol_blocked_ex(A: Any, nb: int) -> tuple[Any, Any]:
    """Right-looking blocked Cholesky of `A [..., d, d]` (any dtype / device; `chol_ex` dispatch target)."""
    torch = require_torch()

    _check_cuda_tf32_off(A)
    d = int(A.shape[-1])
    shp = A.shape
    M = A.reshape(-1, d, d).clone()
    info = torch.zeros(M.shape[0], dtype=torch.int32, device=A.device)
    for j in range(0, d, nb):
        e = min(j + nb, d)
        L11, inf = torch.linalg.cholesky_ex(M[:, j:e, j:e])
        info = torch.where((info == 0) & (inf != 0), inf + j, info)
        M[:, j:e, j:e] = L11
        if e < d:
            L21 = torch.linalg.solve_triangular(
                L11.transpose(-1, -2), M[:, e:, j:e], upper=True, left=False
            )
            M[:, e:, j:e] = L21
            M[:, e:, e:].baddbmm_(L21, L21.transpose(-1, -2), beta=1.0, alpha=-1.0)
    return torch.tril(M).reshape(shp), info.reshape(shp[:-2])


def chol_ex(A: Any) -> tuple[Any, Any]:
    """`torch.linalg.cholesky_ex` for `[..., d, d]`; CUDA FP32 with `d >= BLOCKED_MIN_D` uses blocked factor."""
    torch = require_torch()

    _check_cuda_tf32_off(A)
    d = int(A.shape[-1])
    if A.dtype != torch.float32 or d < BLOCKED_MIN_D or not A.is_cuda:
        return torch.linalg.cholesky_ex(A)
    return chol_blocked_ex(A, BLOCKED_NB)


def tri_inv_lower_blocked(C: Any, nb: int) -> Any:
    """Blocked forward-substitution inverse of lower-triangular `C [..., d, d]`."""
    torch = require_torch()

    _check_cuda_tf32_off(C)
    d = int(C.shape[-1])
    shp = C.shape
    L = C.reshape(-1, d, d)
    Bt = L.shape[0]
    X = torch.zeros_like(L)
    for j in range(0, d, nb):
        e = min(j + nb, d)
        Dinv = torch.linalg.solve_triangular(
            L[:, j:e, j:e], _eye_like(e - j, L.dtype, L.device).expand(Bt, -1, -1), upper=False
        )
        X[:, j:e, j:e] = Dinv
        if j:
            X[:, j:e, :j] = torch.bmm(Dinv, -torch.bmm(L[:, j:e, :j], X[:, :j, :j]))
    return X.reshape(shp)


def tri_inv_lower(C: Any) -> Any:
    """Inverse of lower-triangular `C [..., d, d]`; CUDA FP32 `d >= BLOCKED_MIN_D` uses blocked substitution."""
    torch = require_torch()

    _check_cuda_tf32_off(C)
    d = int(C.shape[-1])
    if C.dtype != torch.float32 or d < BLOCKED_MIN_D or not C.is_cuda:
        return torch.linalg.solve_triangular(
            C, _eye_like(d, C.dtype, C.device).expand_as(C), upper=False
        )
    return tri_inv_lower_blocked(C, BLOCKED_NB)


def block_T_from_chol_batched(C: Any, B: int = 16) -> Any:
    """Batched `T = blockdiag(C_bb) @ C^{-1}` for `C [..., d, d]` lower."""
    torch = require_torch()

    _check_cuda_tf32_off(C)
    d = int(C.shape[-1])
    m = d // B
    Cinv = tri_inv_lower(C)
    Cb = C.reshape(*C.shape[:-2], m, B, m, B)
    idx = torch.arange(m, device=C.device)
    Cbb = Cb[..., idx, :, idx, :]
    if Cbb.dim() > 3:
        Cbb = Cbb.movedim(0, -3)
    Ci = Cinv.reshape(*Cinv.shape[:-2], m, B, d)
    return torch.matmul(Cbb, Ci).reshape(C.shape)


def block_L_from_chol_batched(C: Any, B: int = 16) -> Any:
    """Batched `L = C @ blockdiag(C_bb)^{-1}` for `C [..., d, d]` lower."""
    torch = require_torch()

    _check_cuda_tf32_off(C)
    d = int(C.shape[-1])
    m = d // B
    Cb = C.reshape(*C.shape[:-2], d, m, B)
    idx = torch.arange(m, device=C.device)
    Cbb = C.reshape(*C.shape[:-2], m, B, m, B)[..., idx, :, idx, :]
    if Cbb.dim() > 3:
        Cbb = Cbb.movedim(0, -3)
    eyeB = _eye_like(B, C.dtype, C.device).expand_as(Cbb)
    Cbb_inv = torch.linalg.solve_triangular(Cbb, eyeB, upper=False)
    L = torch.einsum("...rjb,...jbc->...rjc", Cb, Cbb_inv)
    return L.reshape(C.shape)


def chol_spd_batched(A: Any) -> tuple[Any, Any]:
    """Batched Cholesky with per-item FP64 `chol_spd_torch` escalation fallback on failure."""
    torch = require_torch()

    _check_cuda_tf32_off(A)
    As = 0.5 * (A + A.transpose(-1, -2))
    Cc, info = chol_ex(As)
    ok = info == 0
    if not bool(ok.all()):
        flat_C = Cc.reshape(-1, *Cc.shape[-2:])
        flat_A = As.reshape(-1, *As.shape[-2:])
        for i in torch.nonzero(~ok.reshape(-1)).flatten().tolist():
            flat_C[i] = chol_spd_torch(flat_A[i].double()).to(Cc.dtype)
        Cc = flat_C.reshape(Cc.shape)
    return Cc, ok


def ldl16_batched_fp64(H_rot: Any, fp32_chol: bool = False) -> Any:
    """Batched unit block-lower `L` (FP64 output, matching `ldl16` damping escalation semantics)."""
    torch = require_torch()

    _check_cuda_tf32_off(H_rot)

    Hd = H_rot.double()
    md = torch.diagonal(Hd, dim1=-2, dim2=-1).mean(-1)
    bad = ~torch.isfinite(md) | (md <= 1e-300) | ~torch.isfinite(Hd).all(-1).all(-1)
    if bool(bad.any()):
        eye = _eye_like(Hd.shape[-1], Hd.dtype, Hd.device)
        Hd = torch.where(bad[..., None, None], eye, Hd)
        md = torch.diagonal(Hd, dim1=-2, dim2=-1).mean(-1)
    out = torch.empty_like(Hd)
    pending = torch.ones(Hd.shape[0], dtype=torch.bool, device=Hd.device)
    if fp32_chol:
        C32, info32 = chol_ex(Hd.float())
        good = info32 == 0
        if bool(good.all()):
            return block_L_from_chol_batched(C32, 16).double()
        if bool(good.any()):
            out[good] = block_L_from_chol_batched(C32[good], 16).double()
            pending[good] = False
        del C32
    for damp_mult in (0.0, 1e-8, 3e-8, 1e-7, 3e-7):
        if not bool(pending.any()):
            break
        idx = torch.nonzero(pending).flatten()
        A = Hd[idx].clone()
        if damp_mult > 0.0:
            torch.diagonal(A, dim1=-2, dim2=-1).add_((damp_mult * md[idx])[:, None])
        Cc, info = torch.linalg.cholesky_ex(A)
        good = info == 0
        if bool(good.any()):
            gi = idx[good]
            out[gi] = block_L_from_chol_batched(Cc[good], 16)
            pending[gi] = False
    if bool(pending.any()):
        raise RuntimeError("ldl16_batched_fp64: Cholesky failed after damping x30")
    return out


def block_ldl_lower(H: Any, g: int = 16, damp: float = DEFAULT_DAMP) -> tuple[Any, Any]:
    """FP64 reference unit block-lower LDL^T (`H + damp*mean(diag)*I = L D L^T`)."""
    torch = require_torch()

    _check_cuda_tf32_off(H)
    n = int(H.shape[-1])
    if n <= 0 or n % int(g) != 0:
        raise ValueError(f"block_ldl_lower requires dim % {g} == 0, got {n}")
    Hf = H.to(torch.float64)
    md = torch.diagonal(Hf, dim1=-2, dim2=-1).mean(-1)
    Cc = None
    for mult in (1.0, 3.0, 10.0, 30.0):
        A = Hf.clone()
        torch.diagonal(A, dim1=-2, dim2=-1).add_((float(damp) * mult * md)[..., None])
        Cc_try, info = torch.linalg.cholesky_ex(A)
        del A
        if int(info.max().item()) == 0:
            Cc = Cc_try
            break
    if Cc is None:
        raise RuntimeError("block_ldl_lower: Cholesky failed after damping x30")
    del Hf
    nb = n // int(g)
    Cb = Cc.reshape(*Cc.shape[:-2], nb, int(g), nb, int(g))
    idx = torch.arange(nb, device=H.device)
    Cbb = Cb[..., idx, :, idx, :]
    if Cbb.dim() > 3:
        Cbb = Cbb.movedim(0, -3)
    Dbb = Cbb @ Cbb.transpose(-1, -2)
    Cinv = torch.linalg.solve_triangular(
        Cbb, torch.eye(int(g), dtype=torch.float64, device=H.device).expand_as(Cbb), upper=False
    )
    for j in range(nb):
        Cb[..., :, :, j, :] = Cb[..., :, :, j, :] @ Cinv[..., j, :, :].unsqueeze(-3)
    return Cc, Dbb


def ldl16(H: Any) -> tuple[Any, Any]:
    """Reference FP64 block-16 unit lower LDL^T, replacing dead or non-finite H with I."""
    torch = require_torch()

    _check_cuda_tf32_off(H)
    Hd = H.double()
    md = torch.diagonal(Hd, dim1=-2, dim2=-1).mean(-1)
    bad = ~torch.isfinite(md) | (md <= 1e-300) | ~torch.isfinite(Hd).all(-1).all(-1)
    if bool(bad.any()):
        eye = torch.eye(Hd.shape[-1], dtype=Hd.dtype, device=Hd.device)
        Hd = torch.where(bad[..., None, None], eye, Hd)
    try:
        return block_ldl_lower(Hd, 16, 0.0)
    except RuntimeError:
        return block_ldl_lower(Hd, 16, 1e-8)


def expert_h_in_ctrl_q4(
    idx: np.ndarray,
    mm_h: Any,
    Wgu_e: Any,
    sigma_ctrl: float = SIGMA_CTRL,
    min_hits: int = MIN_HITS_CTRL,
    acc_chunk: int = 16384,
) -> dict[str, Any]:
    """Dimension-generic EXL3 `ctrl` unweighted routed Hessian."""
    torch = require_torch()
    F = require_torch_nn_functional()

    _check_cuda_tf32_off(Wgu_e, mm_h)
    dev = Wgu_e.device
    d_hid = int(mm_h.shape[1])
    d_inter = int(Wgu_e.shape[0]) // 2
    n_e = int(idx.size)
    if n_e < int(min_hits):
        return {
            "H_gu": torch.eye(d_hid, dtype=torch.float64, device=dev),
            "H_dn": torch.eye(d_inter, dtype=torch.float64, device=dev),
            "n_e": n_e,
            "fallback_I": True,
        }
    H_gu = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev)
    H_dn = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
    with torch.no_grad():
        for c0 in range(0, n_e, acc_chunk):
            c1 = min(c0 + acc_chunk, n_e)
            X = mm_h[torch.from_numpy(idx[c0:c1])].to(dev).float()
            gu = (X.to(Wgu_e.dtype) @ Wgu_e.T).float()
            mid = F.silu(gu[:, :d_inter]) * gu[:, d_inter:]
            Xd = X.double()
            md = mid.double()
            H_gu.addmm_(Xd.T, Xd)
            H_dn.addmm_(md.T, md)
            del X, gu, mid, Xd, md
    return {
        "H_gu": damped_h(H_gu, float(sigma_ctrl)),
        "H_dn": damped_h(H_dn, float(sigma_ctrl)),
        "n_e": n_e,
        "fallback_I": False,
    }


# =============================================================================
# 4. High-Level `erallm_quant.hessian` Public Aliases
# =============================================================================
def compute_layer_prior_gu(
    mm_cpu: Any, dev: Any, *, chunk: int = 32768, fp32_gram: bool = False
) -> Any:
    return compute_hp_gu_q4(mm_cpu, dev, chunk=int(chunk), fp32_gram=bool(fp32_gram))


def compute_expert_shg(
    idx: np.ndarray,
    wts: np.ndarray,
    mm_h: Any,
    wgu_e: Any,
    x_prior: Any,
    hp_gu: Any,
    *,
    tau: float = DEFAULT_TAU_SHG,
    damp: float = DEFAULT_DAMP,
    acc_chunk: int = 16384,
    wgu_e_for_dn: Any | None = None,
    need_gu: bool = True,
    need_dn: bool = True,
    fp32_gram: bool = False,
) -> dict[str, Any]:
    return expert_h_in_shg_q4(
        idx,
        wts,
        mm_h,
        wgu_e,
        x_prior,
        hp_gu,
        tau=float(tau),
        damp=float(damp),
        acc_chunk=int(acc_chunk),
        Wgu_e_for_dn=wgu_e_for_dn,
        need_gu=bool(need_gu),
        need_dn=bool(need_dn),
        fp32_gram=bool(fp32_gram),
    )


def shrink_and_damp(
    h_emp: Any | None,
    n_e: float,
    h_prior: Any,
    *,
    tau: float = DEFAULT_TAU_SHG,
    damp: float = DEFAULT_DAMP,
) -> Any:
    return damped_h(shrink_h(h_emp, float(n_e), h_prior, float(tau)), float(damp))
