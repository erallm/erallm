"""Verbatim Triton kernel builders (lazy triton import via `_deps`)."""

from __future__ import annotations

from typing import Any

from erallm_quant._deps import require_triton, require_triton_language


def _build_fv_triton_kernel() -> Any:
    triton = require_triton()
    tl = require_triton_language()

    @triton.jit
    def _fv_triton_kernel(
        Y,
        LUT,
        MS,
        BP,
        OUT,
        p,
        L: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        F: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        TB: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
    ):
        SH: tl.constexpr = L - F  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        NLOW: tl.constexpr = 1 << (L - F)  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        NHI: tl.constexpr = 1 << F  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        WB: tl.constexpr = L - 2 * F  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        pid = tl.program_id(0).to(tl.int64)
        e = tl.arange(0, NLOW)
        w = e >> F
        yb = Y + pid * 256
        mb = MS + pid * (2 * NLOW)
        bpb = BP + pid * (256 * NLOW)
        start = 256 - p
        tl.store(mb + e, tl.zeros([NLOW], tl.float32))
        tl.debug_barrier()
        if TB == 0:
            nf = 2 * p - 1
            klo = p - 1
            khi = 2 * p - 2
        else:
            nf = 2 * p
            klo = p
            khi = 2 * p - 1
        for i in range(0, nf):
            ri = (start + i) & 255
            y = tl.load(yb + ri)
            src = mb + (i & 1) * NLOW
            dst = mb + ((i + 1) & 1) * NLOW
            best = tl.full([NLOW], float("inf"), tl.float32)
            idx = tl.zeros([NLOW], tl.int32)
            for hi in range(0, NHI):
                c = tl.load(src + ((hi << WB) | w))
                v = tl.load(LUT + ((hi << SH) | e))
                d = y - v
                cand = c + d * d
                better = cand < best
                best = tl.where(better, cand, best)
                idx = tl.where(better, hi, idx)
            tl.store(dst + e, best)
            iv = tl.zeros([NLOW], tl.int32) + i
            tl.store(bpb + ri * NLOW + e, idx.to(tl.uint8), mask=(iv >= klo) & (iv <= khi))
            tl.debug_barrier()
        cur = mb + (nf & 1) * NLOW
        if TB == 0:
            rf = (start + nf) & 255
            y = tl.load(yb + rf)
            bm = tl.full([], float("inf"), tl.float32)
            bs = tl.full([], 0, tl.int32)
            for hi in range(0, NHI):
                c = tl.load(cur + ((hi << WB) | w))
                v = tl.load(LUT + ((hi << SH) | e))
                d = y - v
                cost = c + d * d
                m_h = tl.min(cost, axis=0)
                s_h = tl.min(tl.where(cost == m_h, (hi << SH) | e, 1 << 30), axis=0)
                upd = m_h < bm
                bm = tl.where(upd, m_h, bm)
                bs = tl.where(upd, s_h, bs)
            s = bs
            for k in range(0, p):
                i2 = 2 * p - 1 - k
                lo = s >> F
                rr = (start + i2 - 1) & 255
                hb = tl.load(bpb + rr * NLOW + lo).to(tl.int32)
                s = (hb << SH) | lo
            s0 = s
            pe = s & (NLOW - 1)
        else:
            mv = tl.load(cur + e)
            m = tl.min(mv, axis=0)
            eb = tl.min(tl.where(mv == m, e, 1 << 30), axis=0)
            for k in range(0, p):
                i2 = 2 * p - 1 - k
                rr = (start + i2) & 255
                hb = tl.load(bpb + rr * NLOW + eb).to(tl.int32)
                eb = (hb << WB) | (eb >> F)
            pe = eb
            s0 = eb
        tl.store(mb + e, tl.where(e == pe, 0.0, float("inf")))
        tl.debug_barrier()
        if TB == 0:
            nfb = 255
        else:
            nfb = 256
        for ri in range(0, nfb):
            y = tl.load(yb + ri)
            src = mb + (ri & 1) * NLOW
            dst = mb + ((ri + 1) & 1) * NLOW
            best = tl.full([NLOW], float("inf"), tl.float32)
            idx = tl.zeros([NLOW], tl.int32)
            for hi in range(0, NHI):
                c = tl.load(src + ((hi << WB) | w))
                v = tl.load(LUT + ((hi << SH) | e))
                d = y - v
                cand = c + d * d
                better = cand < best
                best = tl.where(better, cand, best)
                idx = tl.where(better, hi, idx)
            tl.store(dst + e, best)
            tl.store(bpb + ri * NLOW + e, idx.to(tl.uint8))
            tl.debug_barrier()
        if TB == 0:
            s = s0
        else:
            hb = tl.load(bpb + 255 * NLOW + pe).to(tl.int32)
            s = (hb << SH) | pe
        ob = OUT + pid * 256
        tl.store(ob + 255, s)
        for k in range(0, 255):
            ri = 255 - k
            lo = s >> F
            hb = tl.load(bpb + (ri - 1) * NLOW + lo).to(tl.int32)
            s = (hb << SH) | lo
            tl.store(ob + ri - 1, s)

    return _fv_triton_kernel


def _build_gdn_triton_kernel() -> Any:
    triton = require_triton()
    tl = require_triton_language()

    @triton.jit
    def _gdn_recurrence_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        B_ptr,
        Y_ptr,
        T: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        HK: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        HV: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        DK: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        DV: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        BLOCK_V: tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
    ):
        pid_b = tl.program_id(0)
        pid_hv = tl.program_id(1)
        pid_vb = tl.program_id(2)
        ratio: tl.constexpr = HV // HK  # pyright: ignore[reportInvalidTypeForm]  # Triton tl.constexpr
        hk = pid_hv // ratio
        offs_k = tl.arange(0, DK)
        offs_v = pid_vb * BLOCK_V + tl.arange(0, BLOCK_V)
        q_base = Q_ptr + pid_b * T * HK * DK + hk * DK
        k_base = K_ptr + pid_b * T * HK * DK + hk * DK
        v_base = V_ptr + pid_b * T * HV * DV + pid_hv * DV
        g_base = G_ptr + pid_b * T * HV + pid_hv
        b_base = B_ptr + pid_b * T * HV + pid_hv
        y_base = Y_ptr + pid_b * T * HV * DV + pid_hv * DV
        state = tl.zeros((DK, BLOCK_V), dtype=tl.float32)
        for ti in range(T):
            qt = tl.load(q_base + ti * HK * DK + offs_k)
            kt = tl.load(k_base + ti * HK * DK + offs_k)
            vt = tl.load(v_base + ti * HV * DV + offs_v)
            gt = tl.load(g_base + ti * HV)
            bt = tl.load(b_base + ti * HV)
            state = state * gt
            kv_mem = tl.sum(state * kt[:, None], axis=0)
            delta = (vt - kv_mem) * bt
            state = state + kt[:, None] * delta[None, :]
            yt = tl.sum(state * qt[:, None], axis=0)
            tl.store(y_base + ti * HV * DV + offs_v, yt)

    return _gdn_recurrence_kernel
