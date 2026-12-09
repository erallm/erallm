"""BF16 device transfer, GDN/QSA/PLE/MoE layer forward, propagation, and MoE input capture."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from erallm_quant import hessian, kernels
from erallm_quant._deps import require_torch, require_torch_nn_functional

from .geometry import (
    N_EXP,
    QSA_BUDGET,
    TOPK,
    LayerMoeInputs,
    _require_positive_int,
    bf16_u16_all_finite,
)
from .io import (
    ShardedSafetensorsReader,
    read_layer_host,
)


def _u16_to_bf16_tensor(arr: np.ndarray, torch_mod: Any, device: Any) -> Any:
    return (
        torch_mod.from_numpy(np.ascontiguousarray(arr).view(np.int16))
        .view(torch_mod.bfloat16)
        .to(device)
    )


def _bf16_tensor_to_u16(t: Any, torch_mod: Any) -> np.ndarray:
    return t.bfloat16().detach().cpu().view(torch_mod.int16).numpy().view(np.uint16)


def host_layer_to_device(host: dict[str, Any], torch_mod: Any, device: Any) -> dict[str, Any]:
    f32_keys = {"ha_norm", "hm_norm"}
    mix_f32_keys = {"A_log", "dt_bias", "norm", "conv1d", "q_norm", "k_norm"}
    ple_f32_keys = {"norm_key", "norm_query", "norm_conv", "conv1d"}

    out: dict[str, Any] = {
        "layer": host["layer"],
        "is_linear": host["is_linear"],
        "has_ple": host["has_ple"],
        "mix": {},
        "ple": None,
    }
    for k, v in host.items():
        if k in ("layer", "is_linear", "has_ple", "mix", "ple"):
            continue
        t = _u16_to_bf16_tensor(v, torch_mod, device)
        out[k] = t.float() if k in f32_keys else t
    for k, v in host["mix"].items():
        t = _u16_to_bf16_tensor(v, torch_mod, device)
        out["mix"][k] = t.float() if k in mix_f32_keys else t
    if host["ple"] is not None:
        out["ple"] = {}
        for k, v in host["ple"].items():
            t = _u16_to_bf16_tensor(v, torch_mod, device)
            out["ple"][k] = t.float() if k in ple_f32_keys else t
    return out


def host_head_to_device(
    head_host: dict[str, np.ndarray], torch_mod: Any, device: Any
) -> dict[str, Any]:
    return {
        "hc_norm": _u16_to_bf16_tensor(head_host["hc_norm"], torch_mod, device).float(),
        "hc_dn": _u16_to_bf16_tensor(head_host["hc_dn"], torch_mod, device),
        "hc_up": _u16_to_bf16_tensor(head_host["hc_up"], torch_mod, device),
        "lm_head": _u16_to_bf16_tensor(head_host["lm_head"], torch_mod, device),
    }


def load_layer_to_device(
    reader: ShardedSafetensorsReader,
    layer_idx: int,
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
) -> dict[str, Any]:
    return host_layer_to_device(read_layer_host(reader, int(layer_idx), cfg), torch_mod, device)


def rms1p(x: Any, w: Any, eps: float, group: int | None = None, delta: bool = True) -> Any:
    torch = require_torch()

    xf = x.float()
    sc = w.float() + (1.0 if delta else 0.0)
    if group is None:
        r = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        return xf * r * sc
    orig = xf.shape
    y = xf.reshape(*orig[:-1], -1, group)
    r = torch.rsqrt(torch.mean(y * y, dim=-1, keepdim=True) + eps)
    y = y * r * sc.reshape(-1, group)
    return y.reshape(orig)


def rms_gated(x: Any, gate: Any, w: Any, eps: float, activation: str = "sigmoid") -> Any:
    torch = require_torch()
    F = require_torch_nn_functional()

    xf = x.float()
    r = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    gf = gate.float()
    act = torch.sigmoid(gf) if activation == "sigmoid" else F.silu(gf)
    return xf * r * w.float() * act


def hc_forward(
    h: Any,
    w_norm: Any,
    w_down: Any,
    w_up: Any,
    w_inj: Any | None,
    cfg: dict[str, Any],
    delta: bool = True,
) -> tuple[Any, ...]:
    """Exact BF16 Qwen4ExpTextGatedResidual forward."""
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(h, w_norm, w_down, w_up, w_inj)
    n, d, eps = int(cfg["hc_count"]), int(cfg["hidden_size"]), float(cfg["rms_norm_eps"])
    normed = rms1p(h, w_norm, eps, group=d, delta=delta).bfloat16()
    mix = F.silu(F.linear(normed, w_down.bfloat16()) / float(n))
    mix_g = torch.sigmoid(F.linear(mix, w_up.bfloat16())).reshape(*h.shape[:-1], n, d)
    streams = normed.reshape(*h.shape[:-1], n, d)
    mixed = (mix_g * streams).mean(dim=-2)
    if w_inj is None:
        return (mixed,)
    inj = 2.0 * torch.sigmoid(F.linear(normed, w_inj.bfloat16()) / float(n))
    return mixed, inj


def hc_write(h: Any, branch: Any, inj: Any) -> Any:
    inj_term = (branch.bfloat16().unsqueeze(-2) * inj.bfloat16().unsqueeze(-1)).reshape(h.shape)
    return h.bfloat16() + inj_term


def gdn_recurrence_torch(q: Any, k: Any, v: Any, g: Any, beta: Any) -> Any:
    """Exact FP32 sequential Gated DeltaNet recurrence on CPU or CUDA."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(q, k, v, g, beta)
    if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
        raise AssertionError(
            f"GDN recurrence requires FP32 q/k/v, got {q.dtype}/{k.dtype}/{v.dtype}"
        )
    bsz, seq_len, hk, dk = q.shape
    hv, dv = v.shape[2], v.shape[3]
    ratio = hv // hk
    if ratio > 1:
        q_exp = q.repeat_interleave(ratio, dim=2)
        k_exp = k.repeat_interleave(ratio, dim=2)
    else:
        q_exp, k_exp = q, k
    state = torch.zeros((bsz, hv, dk, dv), device=q.device, dtype=torch.float32)
    out = torch.empty((bsz, seq_len, hv, dv), device=q.device, dtype=torch.float32)
    for t in range(seq_len):
        qt = q_exp[:, t]
        kt = k_exp[:, t]
        vt = v[:, t]
        gt = g[:, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, t].unsqueeze(-1)
        state = state * gt
        kv_mem = torch.einsum("bhkv,bhk->bhv", state, kt)
        delta = (vt - kv_mem) * bt
        state = state + torch.einsum("bhk,bhv->bhkv", kt, delta)
        out[:, t] = torch.einsum("bhkv,bhk->bhv", state, qt)
    return out


def gdn_recurrence_triton(q: Any, k: Any, v: Any, g: Any, beta: Any) -> Any:
    torch = require_torch()

    hessian._check_cuda_tf32_off(q, k, v, g, beta)
    if not q.is_cuda:
        return gdn_recurrence_torch(q, k, v, g, beta)
    if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
        raise AssertionError("GDN Triton recurrence requires FP32 q/k/v")
    bsz, seq_len, hk, dk = q.shape
    hv, dv = v.shape[2], v.shape[3]
    # Keep shape-based fallback (non-power-of-2 dk or block_v),
    # while never silently falling back to Torch if requested Triton fails to import or compile.
    if (
        kernels.select_gdn_backend(
            is_cuda=True, use_triton=True, dk=int(dk), dv=int(dv), has_triton_mod=True
        )
        != "triton"
    ):
        return gdn_recurrence_torch(q, k, v, g, beta)
    kern = kernels.load_kernel("triton_gdn", raise_on_error=True)
    if kern is None:
        prev_exc = kernels.last_kernel_exception("triton_gdn")
        if prev_exc is not None:
            raise prev_exc
        raise RuntimeError(
            f"triton_gdn kernel unavailable: {kernels.last_kernel_error('triton_gdn')}"
        )
    block_v = 32 if dv % 32 == 0 else dv
    q, k, v, g, beta = (
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
    )
    y = torch.empty((bsz, seq_len, hv, dv), device=q.device, dtype=torch.float32)
    grid = (bsz, hv, dv // block_v)
    kern[grid](
        q, k, v, g, beta, y, T=seq_len, HK=hk, HV=hv, DK=dk, DV=dv, BLOCK_V=block_v, num_warps=4
    )
    kernels.record_backend_usage("triton_gdn")
    return y


def gdn_forward(x: Any, w: dict[str, Any], cfg: dict[str, Any], use_triton: bool = True) -> Any:
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(x)
    bsz, seq_len, _ = x.shape
    nk, nv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
    dk, dv = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
    klen = int(cfg["linear_conv_kernel_dim"])
    key_dim = nk * dk
    conv_dim = 2 * key_dim + nv * dv

    mixed_qkv = (x.bfloat16() @ w["in_proj_qkv"].bfloat16().T).float()
    cw = w["conv1d"].reshape(conv_dim, 1, klen).float()
    inp = F.pad(mixed_qkv.transpose(1, 2), (klen - 1, 0))
    conv_out = F.silu(F.conv1d(inp, cw, groups=conv_dim).transpose(1, 2))

    z = (x.bfloat16() @ w["in_proj_z"].bfloat16().T).float().reshape(bsz, seq_len, nv, dv)
    b = (x.bfloat16() @ w["in_proj_b"].bfloat16().T).float()
    a = (x.bfloat16() @ w["in_proj_a"].bfloat16().T).float()

    q = conv_out[:, :, :key_dim].reshape(bsz, seq_len, nk, dk)
    k = conv_out[:, :, key_dim : 2 * key_dim].reshape(bsz, seq_len, nk, dk)
    v = conv_out[:, :, 2 * key_dim :].reshape(bsz, seq_len, nv, dv)

    q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + 1e-6) * (dk**-0.5)
    k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-6)

    a_exp = torch.exp(w["A_log"].float())
    g = torch.exp(-a_exp[None, None, :] * F.softplus(a + w["dt_bias"].float()[None, None, :]))
    beta = torch.sigmoid(b)

    if use_triton and x.is_cuda:
        yc = gdn_recurrence_triton(q, k, v, g, beta)
    else:
        yc = gdn_recurrence_torch(q, k, v, g, beta)

    act = str(cfg.get("output_gate_type") or cfg.get("hidden_act") or "sigmoid")
    out_in = rms_gated(yc, z, w["norm"], float(cfg["rms_norm_eps"]), activation=act).reshape(
        bsz, seq_len, nv * dv
    )
    return (out_in.bfloat16() @ w["out_proj"].bfloat16().T).float()


def apply_partial_rope(x: Any, rot_dim: int, theta: float) -> Any:
    torch = require_torch()

    _, _, seq_len, dim = x.shape
    half = rot_dim // 2
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float64) / float(rot_dim))
    )
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float64)[:, None] * inv_freq[None, :]
    cos = torch.cos(pos).float()[None, None, :, :]
    sin = torch.sin(pos).float()[None, None, :, :]
    xr = x[..., :rot_dim]
    x1, x2 = xr[..., :half], xr[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    if rot_dim == dim:
        return torch.cat([y1, y2], dim=-1)
    return torch.cat([y1, y2, x[..., rot_dim:]], dim=-1)


def qsa_attn_forward(x: Any, w: dict[str, Any], cfg: dict[str, Any], delta: bool = True) -> Any:
    """Exact full-attention QSA forward for `S <= indexer_budget` (hard-asserted)."""
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(x)
    bsz, seq_len, _ = x.shape
    budget = int(cfg.get("indexer_budget", QSA_BUDGET))
    if seq_len > budget:
        raise AssertionError(
            f"QSA sparse indexer (budget={budget}) required for S={seq_len} > {budget}"
        )
    nq, nkv, hd = (
        int(cfg["num_attention_heads"]),
        int(cfg["num_key_value_heads"]),
        int(cfg["head_dim"]),
    )
    eps = float(cfg["rms_norm_eps"])
    rp = cfg["rope_parameters"]
    rot_dim = int(hd * float(rp["partial_rotary_factor"]))
    theta = float(rp["rope_theta"])

    qp = (x.bfloat16() @ w["q_proj"].bfloat16().T).float().reshape(bsz, seq_len, nq, 2 * hd)
    queries = rms1p(qp[..., :hd], w["q_norm"], eps, delta=delta).transpose(1, 2)
    gate = qp[..., hd:].reshape(bsz, seq_len, nq * hd)
    keys = rms1p(
        (x.bfloat16() @ w["k_proj"].bfloat16().T).float().reshape(bsz, seq_len, nkv, hd),
        w["k_norm"],
        eps,
        delta=delta,
    ).transpose(1, 2)
    values = (
        (x.bfloat16() @ w["v_proj"].bfloat16().T)
        .float()
        .reshape(bsz, seq_len, nkv, hd)
        .transpose(1, 2)
    )

    queries = apply_partial_rope(queries, rot_dim, theta)
    keys = apply_partial_rope(keys, rot_dim, theta)

    gqa = nq // nkv
    k_rep = keys.repeat_interleave(gqa, dim=1)
    v_rep = values.repeat_interleave(gqa, dim=1)
    o = F.scaled_dot_product_attention(queries, k_rep, v_rep, is_causal=True)
    o_flat = o.transpose(1, 2).reshape(bsz, seq_len, nq * hd) * torch.sigmoid(gate)
    return (o_flat.bfloat16() @ w["o_proj"].bfloat16().T).float()


def ple_forward(
    h: Any, emb: Any, w: dict[str, Any], cfg: dict[str, Any], delta: bool = True
) -> Any:
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(h, emb)
    n, d, eps = int(cfg["hc_count"]), int(cfg["hidden_size"]), float(cfg["rms_norm_eps"])
    keys = rms1p(
        (emb.bfloat16() @ w["key_proj"].bfloat16().T).float(),
        w["norm_key"],
        eps,
        group=d,
        delta=delta,
    )
    keys = keys.reshape(*h.shape[:-1], n, d)
    values = (emb.bfloat16() @ w["value_proj"].bfloat16().T).float()
    queries = rms1p(h, w["norm_query"], eps, group=d, delta=delta).reshape(*h.shape[:-1], n, d)
    gate = torch.sum(keys * queries, dim=-1, keepdim=True) / math.sqrt(float(d))
    gate = torch.sign(gate) * torch.sqrt(torch.clamp(torch.abs(gate), min=1e-6))
    gated = (torch.sigmoid(gate) * values.unsqueeze(-2)).reshape(h.shape)
    normed = rms1p(gated, w["norm_conv"], eps, group=d, delta=delta)
    dil = int(cfg["ngram_size"])
    klen = int(cfg["ple_conv_kernel_size"])
    _, _, chans = normed.shape
    cw = w["conv1d"].reshape(chans, 1, klen).float()
    pad = (klen - 1) * dil
    inp = F.pad(normed.transpose(1, 2), (pad, 0))
    conv = F.conv1d(inp, cw, dilation=dil, groups=chans).transpose(1, 2)
    return gated + F.silu(conv)


def moe_router_forward(
    x: Any,
    w_router: Any,
    topk: int = TOPK,
    norm_topk_prob: bool = True,
) -> tuple[Any, Any, Any]:
    """Exact BF16 router linear -> FP32 softmax -> top-k -> FP32 renorm -> BF16 weights."""
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(x, w_router)
    x_bf16 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
    router_logits = F.linear(x_bf16, w_router.to(torch.bfloat16))
    router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    router_scores, router_indices = torch.topk(router_probs, k=int(topk), dim=-1)
    if norm_topk_prob:
        router_scores = router_scores / torch.sum(router_scores, dim=-1, keepdim=True)
    router_scores = router_scores.to(router_logits.dtype)
    return router_logits, router_scores, router_indices


def moe_forward(
    x: Any,
    w_router: Any,
    W_gu: Any,
    W_dn: Any,
    w_shg: Any,
    w_shu: Any,
    w_shd: Any,
    w_sg: Any,
    topk: int = TOPK,
    norm_topk_prob: bool = True,
) -> Any:
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(x, w_router, W_gu, W_dn)
    orig = x.shape
    x2_bf16 = x.reshape(-1, orig[-1]).to(torch.bfloat16)
    n_tok, d_hid = x2_bf16.shape
    n_exp = int(W_gu.shape[0])
    inter = int(W_gu.shape[1]) // 2
    if int(W_gu.shape[1]) != 2 * inter or int(W_dn.shape[2]) != inter:
        raise ValueError(
            f"Inconsistent MoE shapes: W_gu={tuple(W_gu.shape)}, W_dn={tuple(W_dn.shape)}"
        )

    _, scores, inds = moe_router_forward(
        x2_bf16, w_router, topk=int(topk), norm_topk_prob=bool(norm_topk_prob)
    )

    flat_e = inds.reshape(-1)
    flat_t = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(n_tok, int(topk)).reshape(-1)
    flat_w = scores.reshape(-1)
    order = torch.argsort(flat_e)
    s_e = flat_e[order]
    s_t = flat_t[order]
    s_w = flat_w[order]

    counts = torch.bincount(s_e, minlength=n_exp)
    offs = torch.zeros(n_exp + 1, device=x.device, dtype=torch.int64)
    offs[1:] = torch.cumsum(counts, dim=0)
    offs_cpu = offs.cpu().tolist()

    y_moe = torch.zeros((n_tok, d_hid), device=x.device, dtype=torch.float32)

    for e in range(n_exp):
        a, b = offs_cpu[e], offs_cpu[e + 1]
        if a == b:
            continue
        ti = s_t[a:b]
        wi = s_w[a:b].float()
        xe = x2_bf16[ti]
        gu = (xe @ W_gu[e].bfloat16().T).float()
        mid = F.silu(gu[:, :inter]) * gu[:, inter:]
        ye = (mid.bfloat16() @ W_dn[e].bfloat16().T).float()
        y_moe.index_add_(0, ti, ye * wi.unsqueeze(-1))

    sh_mid = F.silu((x2_bf16 @ w_shg.bfloat16().T).float()) * (x2_bf16 @ w_shu.bfloat16().T).float()
    sh_g = torch.sigmoid((x2_bf16 @ w_sg.bfloat16().T).float())
    sh = sh_g * (sh_mid.bfloat16() @ w_shd.bfloat16().T).float()
    return (y_moe + sh).reshape(orig)


def layer_forward(
    layer_idx: int,
    h: Any,
    ple_emb: Any | None,
    lw: dict[str, Any],
    cfg: dict[str, Any],
    delta: bool = True,
    use_triton: bool = True,
) -> Any:
    """Single decoder layer forward (BF16 weights, FP32 residual accumulation)."""
    hessian._check_cuda_tf32_off(h, ple_emb)
    hb = h.float()
    if lw.get("has_ple"):
        if ple_emb is None:
            raise ValueError(f"Layer {layer_idx} requires ple_emb")
        hb = hb + ple_forward(hb, ple_emb.float(), lw["ple"], cfg, delta=delta)
    xa, ia = hc_forward(hb, lw["ha_norm"], lw["ha_dn"], lw["ha_up"], lw["ha_inj"], cfg, delta=delta)
    if lw["is_linear"]:
        ba = gdn_forward(xa, lw["mix"], cfg, use_triton=use_triton)
    else:
        ba = qsa_attn_forward(xa, lw["mix"], cfg, delta=delta)
    hm = hc_write(hb, ba, ia)

    xm, im = hc_forward(hm, lw["hm_norm"], lw["hm_dn"], lw["hm_up"], lw["hm_inj"], cfg, delta=delta)
    bm = moe_forward(
        xm,
        lw["w_rtr"],
        lw["W_gu"],
        lw["W_dn"],
        lw["w_shg"],
        lw["w_shu"],
        lw["w_shd"],
        lw["w_sg"],
        topk=int(cfg["num_experts_per_tok"]),
        norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
    )
    return hc_write(hm, bm, im)


def propagate_layer_u16(
    layer_idx: int,
    h_u16: np.ndarray,
    ple_u16: np.ndarray | None,
    lw: dict[str, Any],
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    mb: int = 6,
    delta: bool = True,
    use_triton: bool = True,
    in_place: bool = False,
    ple_provider: Any | None = None,
) -> np.ndarray:
    """Propagate host BF16 hidden states `[N, S, HC*D]` u16 through one loaded layer in micro-batches."""
    hessian._check_cuda_tf32_off(device)
    mb_i = _require_positive_int(mb, "mb")
    if not bf16_u16_all_finite(h_u16):
        raise ValueError(f"propagate_layer_u16 L{layer_idx}: h_u16 contains non-finite BF16 values")
    if ple_u16 is not None and not bf16_u16_all_finite(ple_u16):
        raise ValueError(
            f"propagate_layer_u16 L{layer_idx}: ple_u16 contains non-finite BF16 values"
        )
    h_out = h_u16 if in_place else np.empty_like(h_u16)
    has_ple = bool(lw.get("has_ple"))
    with torch_mod.no_grad():
        for i0 in range(0, h_u16.shape[0], mb_i):
            i1 = min(i0 + mb_i, h_u16.shape[0])
            hb = _u16_to_bf16_tensor(h_u16[i0:i1], torch_mod, device)
            pb = None
            if has_ple:
                if ple_provider is not None:
                    pb_arr = ple_provider(i0, i1)
                    if not bf16_u16_all_finite(pb_arr):
                        raise ValueError(
                            f"propagate_layer_u16 L{layer_idx}: ple_provider returned non-finite BF16"
                        )
                    pb = _u16_to_bf16_tensor(pb_arr, torch_mod, device)
                    del pb_arr
                elif ple_u16 is not None:
                    pb = _u16_to_bf16_tensor(ple_u16[i0:i1], torch_mod, device)
            ho = layer_forward(
                int(layer_idx), hb, pb, lw, cfg, delta=bool(delta), use_triton=bool(use_triton)
            )
            h_out[i0:i1] = _bf16_tensor_to_u16(ho, torch_mod)
            del hb, pb, ho
    return h_out


def propagate_bf16_layer(
    layer_idx: int,
    h_u16: np.ndarray,
    ple_u16: np.ndarray | None,
    lw_dev: dict[str, Any],
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    *,
    mb: int = 6,
    use_triton: bool = True,
    in_place: bool = False,
    delta: bool = True,
    ple_provider: Any | None = None,
) -> np.ndarray:
    mb_i = _require_positive_int(mb, "mb")
    return propagate_layer_u16(
        int(layer_idx),
        h_u16,
        ple_u16,
        lw_dev,
        cfg,
        torch_mod,
        device,
        mb=mb_i,
        delta=bool(delta),
        use_triton=bool(use_triton),
        in_place=bool(in_place),
        ple_provider=ple_provider,
    )


def head_hidden_to_x(
    h_u16: np.ndarray,
    head_dev: dict[str, Any],
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    delta: bool = True,
) -> Any:
    hessian._check_cuda_tf32_off(device)
    if not bf16_u16_all_finite(h_u16):
        raise ValueError("head_hidden_to_x: h_u16 contains non-finite BF16 values")
    hq = _u16_to_bf16_tensor(h_u16, torch_mod, device).float()
    (mx,) = hc_forward(
        hq, head_dev["hc_norm"], head_dev["hc_dn"], head_dev["hc_up"], None, cfg, delta=delta
    )
    return mx.bfloat16()


def group_router_assignments(
    r_inds: np.ndarray,
    r_weights: np.ndarray,
    *,
    n_experts: int = N_EXP,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Group `[N, topk]` router indices/weights into per-expert sorted `(r_idx, r_w, counts)`."""
    inds_arr = np.asarray(r_inds, dtype=np.int64)
    wts_arr = np.asarray(r_weights, dtype=np.float32)
    if inds_arr.ndim != 2 or wts_arr.shape != inds_arr.shape:
        raise ValueError(
            f"r_inds {inds_arr.shape} and r_weights {wts_arr.shape} must be matching 2-D arrays"
        )
    if not bool(np.isfinite(wts_arr).all()):
        raise ValueError("r_weights contains non-finite values")
    n_exp_i = int(n_experts)
    if inds_arr.size > 0 and (int(inds_arr.min()) < 0 or int(inds_arr.max()) >= n_exp_i):
        raise IndexError(f"r_inds out of range [0, {n_exp_i})")
    n_tok, topk = int(inds_arr.shape[0]), int(inds_arr.shape[1])
    flat_e = inds_arr.reshape(-1)
    flat_t = np.repeat(np.arange(n_tok, dtype=np.int64), topk)
    flat_w = wts_arr.reshape(-1)
    order = np.argsort(flat_e, kind="mergesort")
    se, st, sw = flat_e[order], flat_t[order], flat_w[order]
    counts = np.bincount(se, minlength=n_exp_i).astype(np.int64)
    offs = np.zeros(n_exp_i + 1, dtype=np.int64)
    np.cumsum(counts, out=offs[1:])
    return (
        [st[offs[e] : offs[e + 1]].copy() for e in range(n_exp_i)],
        [sw[offs[e] : offs[e + 1]].copy() for e in range(n_exp_i)],
        counts,
    )


def capture_layer_moe_inputs(
    layer_idx: int,
    h_u16: np.ndarray,
    ple_u16: np.ndarray | None,
    lw_dev: dict[str, Any],
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    *,
    mb: int = 4,
    delta: bool = True,
    use_triton: bool = True,
    advance_hidden: bool = True,
    in_place: bool = False,
    capture_router: Any | None = None,
) -> tuple[LayerMoeInputs, np.ndarray | None]:
    """Capture per-layer MoE inputs `x_moe`, router assignments, and optionally next-layer `h_u16`.

    `capture_router` overrides the router weights used to route `x_moe`, allowing sequential-quant
    capture to route quantized hidden states using the separately saved BF16 router `w_rtr_dev`.
    """
    hessian._check_cuda_tf32_off(device, capture_router)
    mb_i = _require_positive_int(mb, "mb")
    if not bf16_u16_all_finite(h_u16):
        raise ValueError(
            f"capture_layer_moe_inputs L{layer_idx}: h_u16 contains non-finite BF16 values"
        )
    if ple_u16 is not None and not bf16_u16_all_finite(ple_u16):
        raise ValueError(
            f"capture_layer_moe_inputs L{layer_idx}: ple_u16 contains non-finite BF16 values"
        )

    rtr_cap = lw_dev["w_rtr"] if capture_router is None else capture_router
    n_seq, seq_len = int(h_u16.shape[0]), int(h_u16.shape[1])
    d_hid = int(cfg["hidden_size"])
    topk = int(cfg["num_experts_per_tok"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    n_exp = int(cfg["num_experts"])

    x_moe_u16 = np.empty((n_seq * seq_len, d_hid), dtype=np.uint16)
    h_out = (h_u16 if in_place else np.empty_like(h_u16)) if advance_hidden else None
    r_inds_list: list[np.ndarray] = []
    r_w_list: list[np.ndarray] = []

    with torch_mod.no_grad():
        for i0 in range(0, n_seq, mb_i):
            i1 = min(i0 + mb_i, n_seq)
            hb = _u16_to_bf16_tensor(h_u16[i0:i1], torch_mod, device).float()
            if lw_dev.get("has_ple"):
                if ple_u16 is None:
                    raise ValueError(f"Layer {layer_idx} requires ple_u16")
                pb = _u16_to_bf16_tensor(ple_u16[i0:i1], torch_mod, device).float()
                hb = hb + ple_forward(hb, pb, lw_dev["ple"], cfg, delta=bool(delta))
                del pb
            xa, ia = hc_forward(
                hb,
                lw_dev["ha_norm"],
                lw_dev["ha_dn"],
                lw_dev["ha_up"],
                lw_dev["ha_inj"],
                cfg,
                delta=bool(delta),
            )
            ba = (
                gdn_forward(xa, lw_dev["mix"], cfg, use_triton=bool(use_triton))
                if lw_dev["is_linear"]
                else qsa_attn_forward(xa, lw_dev["mix"], cfg, delta=bool(delta))
            )
            hm = hc_write(hb, ba, ia)
            xm, im = hc_forward(
                hm,
                lw_dev["hm_norm"],
                lw_dev["hm_dn"],
                lw_dev["hm_up"],
                lw_dev["hm_inj"],
                cfg,
                delta=bool(delta),
            )
            x_moe_u16[i0 * seq_len : i1 * seq_len] = _bf16_tensor_to_u16(
                xm.reshape(-1, d_hid), torch_mod
            )
            _, sc, ind = moe_router_forward(
                xm.reshape(-1, d_hid), rtr_cap, topk=topk, norm_topk_prob=norm_topk
            )
            r_inds_list.append(ind.cpu().numpy().astype(np.int64))
            r_w_list.append(sc.float().cpu().numpy())
            if h_out is not None:
                rtr_adv = lw_dev.get("w_rtr", rtr_cap)
                bm = moe_forward(
                    xm,
                    rtr_adv,
                    lw_dev["W_gu"],
                    lw_dev["W_dn"],
                    lw_dev["w_shg"],
                    lw_dev["w_shu"],
                    lw_dev["w_shd"],
                    lw_dev["w_sg"],
                    topk=topk,
                    norm_topk_prob=norm_topk,
                )
                h_out[i0:i1] = _bf16_tensor_to_u16(hc_write(hm, bm, im), torch_mod)
                del bm
            del hb, xa, ia, ba, hm, xm, im

    r_inds = (
        np.concatenate(r_inds_list, axis=0) if r_inds_list else np.empty((0, topk), dtype=np.int64)
    )
    r_wts = np.concatenate(r_w_list, axis=0) if r_w_list else np.empty((0, topk), dtype=np.float32)
    r_idx, r_w, counts = group_router_assignments(r_inds, r_wts, n_experts=n_exp)
    x_moe_t = torch_mod.from_numpy(x_moe_u16.view(np.int16)).view(torch_mod.bfloat16)
    moe_inputs = LayerMoeInputs(
        layer_idx=int(layer_idx),
        x_moe=x_moe_t,
        r_idx=r_idx,
        r_w=r_w,
        token_counts=counts,
        n_tokens=n_seq * seq_len,
    )
    return moe_inputs, h_out
