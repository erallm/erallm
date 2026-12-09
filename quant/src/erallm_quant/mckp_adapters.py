"""In-process MCKP SwiGLU output-error tables and cross-layer allocation entry points.

Pure in-process implementation with zero external pipeline wrappers.
Torch is passed lazily via `torch_mod` so this module stays CPU-importable in numpy-only environments.
"""

from __future__ import annotations

import contextlib
import math
import mmap
import os
from typing import Any

import numpy as np

from erallm_quant import hessian, mckp
from erallm_quant.mckp import MAX_GROUPS_PER_LAYER, UNION_PAIRS

OOD_PER_DOMAIN = 96


def _drop_mmap_pages(mm: Any) -> None:
    """Flush dirty pages and advise OS kernel to evict mapped pages from resident RSS/page cache."""
    if mm is None:
        return
    with contextlib.suppress(Exception):
        mm.flush()
    raw_mm = getattr(mm, "_mmap", None)
    if raw_mm is not None and hasattr(raw_mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        with contextlib.suppress(Exception):
            raw_mm.madvise(mmap.MADV_DONTNEED)
    fname = getattr(mm, "filename", None)
    posix_fadvise = getattr(os, "posix_fadvise", None)
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fname and callable(posix_fadvise) and fadv_dontneed is not None:
        try:
            fd = os.open(str(fname), os.O_RDONLY)
            try:
                posix_fadvise(fd, 0, 0, fadv_dontneed)
            finally:
                os.close(fd)
        except Exception:
            pass


def domain_macro_weights(offs: dict[str, tuple[int, int]], total_tokens: int) -> np.ndarray:
    """Per-token weights alpha[t] so each calibration domain contributes equal 1/n_dom total weight."""
    n_dom = len(offs)
    if n_dom < 1:
        raise ValueError("empty domain offsets")
    alpha = np.empty(int(total_tokens), dtype=np.float64)
    seen = 0
    for d, (s, e) in offs.items():
        cnt = int(e - s)
        if cnt <= 0 or s < 0 or e > total_tokens:
            raise AssertionError(f"invalid offset for {d}: {(s, e)} vs total {total_tokens}")
        alpha[s:e] = (float(total_tokens) / float(n_dom)) / float(cnt)
        seen += cnt
    if seen != int(total_tokens):
        raise AssertionError(f"offset coverage {seen} != {total_tokens}")
    return alpha


def domain_macro_weights_ml(offs: dict[str, tuple[int, int]], total_tokens: int) -> np.ndarray:
    """Macro token weights ensuring `multilingual` gets exact 1/6 and remaining domains share 5/6 equally."""
    if "multilingual" not in offs:
        return domain_macro_weights(offs, total_tokens)
    other = [d for d in offs if d != "multilingual"]
    if not other:
        return domain_macro_weights(offs, total_tokens)
    w_dom = {"multilingual": 1.0 / 6.0}
    for d in other:
        w_dom[d] = (5.0 / 6.0) / float(len(other))
    alpha = np.empty(int(total_tokens), dtype=np.float64)
    seen = 0
    for d, (s, e) in offs.items():
        cnt = int(e - s)
        if cnt <= 0 or s < 0 or e > total_tokens:
            raise AssertionError((d, s, e, total_tokens))
        alpha[s:e] = (float(total_tokens) * w_dom[d]) / float(cnt)
        seen += cnt
    if seen != int(total_tokens):
        raise AssertionError((seen, total_tokens))
    return alpha


def domain_stratified_ood_indices(
    offs: dict[str, tuple[int, int]], per_dom: int = OOD_PER_DOMAIN
) -> np.ndarray:
    """Deterministic stratified token indices sampling `per_dom` evenly spaced tokens from every domain."""
    if isinstance(per_dom, bool) or not isinstance(per_dom, int) or per_dom <= 0:
        raise ValueError(f"per_dom must be a positive int, got {per_dom!r}")
    if not offs:
        raise ValueError("empty domain offsets")
    parts = []
    for d, (s, e) in offs.items():
        if e - s < per_dom:
            raise AssertionError(f"domain {d} has {e - s} < {per_dom} tokens")
        parts.append(np.linspace(s, e - 1, per_dom, dtype=np.int64))
    return np.concatenate(parts)


def domain_macro_ood_weights_ml(
    offs: dict[str, tuple[int, int]],
    total_tokens: int,
    ood_per_dom: int = OOD_PER_DOMAIN,
) -> np.ndarray:
    """Per-sample normalized OOD weights matching `domain_macro_weights_ml` exactly (sum == 1.0)."""
    if isinstance(ood_per_dom, bool) or not isinstance(ood_per_dom, int) or ood_per_dom <= 0:
        raise ValueError(f"ood_per_dom must be a positive int, got {ood_per_dom!r}")
    alpha_tok = domain_macro_weights_ml(offs, total_tokens)
    parts: list[np.ndarray] = []
    for d, (s, e) in offs.items():
        if e - s < ood_per_dom:
            raise AssertionError(f"domain {d} has {e - s} < {ood_per_dom} tokens")
        w_d = float(alpha_tok[s:e].sum()) / float(total_tokens)
        parts.append(np.full(ood_per_dom, w_d / float(ood_per_dom), dtype=np.float64))
    w_ood = np.concatenate(parts)
    if abs(float(w_ood.sum()) - 1.0) > 1e-12:
        raise AssertionError(f"OOD domain weights do not sum to 1.0: {float(w_ood.sum())}")
    return w_ood


def compute_mckp_union_tables_q4(
    Wgu: Any,
    Wdn: Any,
    mm: Any,
    offs: dict[str, tuple[int, int]],
    r_idx: list[np.ndarray],
    r_w: list[np.ndarray],
    gu_by_k: dict[int, Any],
    dn_by_k: dict[int, Any],
    dev: Any,
    torch_mod: Any,
    pairs: tuple[tuple[int, int], ...] = UNION_PAIRS,
    max_tok: int = 16384,
    ood_per_dom: int = OOD_PER_DOMAIN,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute empirical nonlinear SwiGLU MSE tables across `pairs` with `domain_macro_weights_ml`
    (1/6 ML, 5/6 shared equally across remaining domains) on both routed and OOD terms.
    """
    hessian._check_cuda_tf32_off(dev, Wgu, Wdn, mm)
    if isinstance(max_tok, bool) or not isinstance(max_tok, int) or max_tok <= 0:
        raise ValueError(f"max_tok must be a positive int, got {max_tok!r}")
    if isinstance(ood_per_dom, bool) or not isinstance(ood_per_dom, int) or ood_per_dom <= 0:
        raise ValueError(f"ood_per_dom must be a positive int, got {ood_per_dom!r}")
    if not pairs:
        raise ValueError("pairs must be non-empty")

    F_nn = torch_mod.nn.functional
    n_exp = int(Wgu.shape[0])
    d_inter = int(Wgu.shape[1]) // 2
    total_tok = int(mm.shape[0])
    if len(r_idx) != n_exp or len(r_w) != n_exp:
        raise ValueError(f"r_idx/r_w length ({len(r_idx)}/{len(r_w)}) != n_exp={n_exp}")

    alpha_tok = domain_macro_weights_ml(offs, total_tok)
    idx_ood = domain_stratified_ood_indices(offs, ood_per_dom)
    w_ood_np = domain_macro_ood_weights_ml(offs, total_tok, ood_per_dom)
    if w_ood_np.size != idx_ood.size:
        raise AssertionError(f"OOD weight len {w_ood_np.size} != idx_ood len {idx_ood.size}")
    for di, (d, (s, e)) in enumerate(offs.items()):
        seg = idx_ood[di * ood_per_dom : (di + 1) * ood_per_dom]
        if int(seg.min()) < s or int(seg.max()) >= e:
            raise AssertionError(
                f"idx_ood domain alignment mismatch for {d}: [{seg.min()}, {seg.max()}] vs [{s}, {e})"
            )
    X_ood = mm[torch_mod.from_numpy(idx_ood)].to(dev).float()
    if not bool(torch_mod.isfinite(X_ood).all().item()):
        raise ValueError("compute_mckp_union_tables_q4: X_ood contains non-finite values")
    w_ood = torch_mod.from_numpy(w_ood_np).to(dev, dtype=torch_mod.float64)

    ks_gu = sorted(set(kg for kg, _ in pairs))
    ks_dn = sorted(set(kd for _, kd in pairs))
    pair_to_idx = {pr: pi for pi, pr in enumerate(pairs)}

    e_in = np.zeros((n_exp, len(pairs)), dtype=np.float64)
    e_ood = np.zeros((n_exp, len(pairs)), dtype=np.float64)
    sig_in_sum = 0.0
    sig_ood_sum = 0.0

    with torch_mod.no_grad():
        for e in range(n_exp):
            Wg_r, Wu_r, Wd_r = Wgu[e, :d_inter].float(), Wgu[e, d_inter:].float(), Wdn[e].float()
            ys_ood = (F_nn.silu(X_ood @ Wg_r.T) * (X_ood @ Wu_r.T)) @ Wd_r.T
            sig_ood_sum += float((w_ood * ys_ood.square().mean(dim=1).double()).sum().item())

            idx_e, w_e = r_idx[e], r_w[e]
            has_in = int(idx_e.size) > 0
            X_in: Any = None
            w2_in: Any = None
            ys_in: Any = None
            if has_in:
                if not bool(np.isfinite(w_e).all()):
                    raise ValueError(
                        f"compute_mckp_union_tables_q4: r_w[{e}] contains non-finite values"
                    )
                if idx_e.size > max_tok:
                    pick = np.linspace(0, idx_e.size - 1, max_tok, dtype=np.int64)
                    scale_in = float(idx_e.size) / float(pick.size)
                    sel_idx, sel_w = idx_e[pick], w_e[pick]
                else:
                    scale_in, sel_idx, sel_w = 1.0, idx_e, w_e
                X_in = mm[torch_mod.from_numpy(sel_idx)].to(dev).float()
                w2_in = torch_mod.from_numpy(
                    ((sel_w.astype(np.float64) ** 2) * alpha_tok[sel_idx] * scale_in).astype(
                        np.float32
                    )
                ).to(dev)
                ys_in = (F_nn.silu(X_in @ Wg_r.T) * (X_in @ Wu_r.T)) @ Wd_r.T
                sig_in_sum += float((w2_in[:, None] * ys_in.square()).sum().item())

            z_in_k: dict[int, Any] = {}
            z_ood_k: dict[int, Any] = {}
            for k_gu in ks_gu:
                ge = (
                    torch_mod.from_numpy(np.array(gu_by_k[k_gu][e], copy=True).view(np.int16))
                    .to(dev)
                    .view(torch_mod.bfloat16)
                    .float()
                )
                z_ood_k[k_gu] = F_nn.silu(X_ood @ ge[:d_inter].T) * (X_ood @ ge[d_inter:].T)
                if has_in:
                    z_in_k[k_gu] = F_nn.silu(X_in @ ge[:d_inter].T) * (X_in @ ge[d_inter:].T)
                del ge

            for k_d in ks_dn:
                wdq = (
                    torch_mod.from_numpy(np.array(dn_by_k[k_d][e], copy=True).view(np.int16))
                    .to(dev)
                    .view(torch_mod.bfloat16)
                    .float()
                )
                for k_gu in ks_gu:
                    pr = (k_gu, k_d)
                    if pr not in pair_to_idx:
                        continue
                    pi = pair_to_idx[pr]
                    e_ood[e, pi] = float(
                        (w_ood * (z_ood_k[k_gu] @ wdq.T - ys_ood).square().mean(dim=1).double())
                        .sum()
                        .item()
                    )
                    if has_in:
                        e_in[e, pi] = float(
                            (w2_in[:, None] * (z_in_k[k_gu] @ wdq.T - ys_in).square()).sum().item()
                        )
                del wdq

            del z_in_k, z_ood_k, ys_ood
            if has_in:
                del X_in, w2_in, ys_in
            if ((e + 1) & 31) == 0 or (e + 1) == n_exp:
                for k_gu in ks_gu:
                    _drop_mmap_pages(gu_by_k[k_gu])
                for k_d in ks_dn:
                    _drop_mmap_pages(dn_by_k[k_d])
    del X_ood, w_ood

    if not (bool(np.isfinite(e_in).all()) and bool(np.isfinite(e_ood).all())):
        raise ValueError("compute_mckp_union_tables_q4 produced non-finite error table")
    if not (math.isfinite(sig_in_sum) and math.isfinite(sig_ood_sum)):
        raise ValueError(
            f"compute_mckp_union_tables_q4 produced non-finite signal sums: {sig_in_sum}, {sig_ood_sum}"
        )
    return e_in, e_ood, sig_in_sum, sig_ood_sum


def compute_output_error_tables(
    wgu: Any,
    wdn: Any,
    mm: Any,
    offs: dict[str, tuple[int, int]],
    r_idx: list[np.ndarray],
    r_w: list[np.ndarray],
    gu_by_k: dict[int, Any],
    dn_by_k: dict[int, Any],
    dev: Any,
    torch_mod: Any,
    *,
    pairs: tuple[tuple[int, int], ...],
    max_tok: int = 16384,
    ood_per_dom: int = OOD_PER_DOMAIN,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """In-process SwiGLU output-error tables (replaces production adapter)."""
    return compute_mckp_union_tables_q4(
        wgu,
        wdn,
        mm,
        offs,
        r_idx,
        r_w,
        gu_by_k,
        dn_by_k,
        dev,
        torch_mod,
        pairs=pairs,
        max_tok=int(max_tok),
        ood_per_dom=int(ood_per_dom),
    )


def solve_cross_layer_allocation(
    layer_costs: list[np.ndarray],
    pairs: tuple[tuple[int, int], ...],
    layer_sensitivities: np.ndarray | list[float],
    total_units: int,
    u_ref_per_layer: int,
    u_min: int,
    u_max: int,
    *,
    step: int = 32,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> dict[str, Any]:
    """In-process legacy sensitivity-weighted cross-layer DP (delegates to pure `erallm_quant.mckp`)."""
    return mckp.solve_cross_layer_unit_allocation(
        layer_costs,
        pairs,
        layer_sensitivities,
        int(total_units),
        int(u_ref_per_layer),
        int(u_min),
        int(u_max),
        step=int(step),
        max_groups=int(max_groups),
    )
