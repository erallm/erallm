"""Shared synthetic tiny-model and fast CPU Viterbi fixtures for `erallm-quant` torch tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, trellis
from erallm_quant._deps import require_torch


def tiny_model_cfg(
    *,
    num_layers: int = 2,
    hidden_size: int = 64,
    moe_inter: int = 32,
    shared_inter: int = 32,
    num_experts: int = 4,
    vocab_size: int = 64,
    ple_layer_ids: list[int] | None = None,
) -> dict[str, Any]:
    layer_types = [
        "full_attention" if (i % 4 == 3 or (num_layers == 2 and i == 1)) else "linear_attention"
        for i in range(num_layers)
    ]
    return {
        "model_type": "synthetic_q4_moe",
        "num_hidden_layers": num_layers,
        "layer_types": layer_types,
        "hidden_size": hidden_size,
        "hc_count": 2,
        "hc_lowrank": 16,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "output_gate_type": "sigmoid",
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 2048,
        "rope_parameters": {
            "partial_rotary_factor": 0.5,
            "rope_theta": 10_000_000.0,
            "rope_type": "default",
        },
        "ple_layer_ids": ([] if ple_layer_ids is None else list(ple_layer_ids)),
        "ple_embed_dim": hidden_size,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "vocab_size": vocab_size,
        "eos_token_id": [61, 62],
    }


def bf16_u16(t: Any) -> np.ndarray:
    torch = require_torch()
    return t.bfloat16().detach().cpu().view(torch.int16).numpy().view(np.uint16).copy()


def build_synthetic_layer_host_tensors(
    layer_idx: int, cfg: dict[str, Any], seed: int
) -> dict[str, tuple[np.ndarray, str]]:
    torch = require_torch()
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = int(cfg["hidden_size"])
    hc = int(cfg["hc_count"])
    hc_d = hc * d
    lr = int(cfg["hc_lowrank"])
    n_exp = int(cfg["num_experts"])
    di = int(cfg["moe_intermediate_size"])
    si = int(cfg["shared_expert_intermediate_size"])
    is_lin = cfg["layer_types"][layer_idx] == "linear_attention"
    has_ple = (layer_idx + 1) in set(cfg.get("ple_layer_ids") or [])

    def _w(shape: tuple[int, ...], scale: float = 0.05) -> tuple[np.ndarray, str]:
        return (bf16_u16(torch.randn(shape, generator=g) * scale), "BF16")

    pfx = f"model.language_model.layers.{layer_idx}."
    out: dict[str, tuple[np.ndarray, str]] = {
        f"{pfx}attn_hyper_connection.hc_norm.weight": _w((hc_d,)),
        f"{pfx}attn_hyper_connection.input_mix_weight_down.weight": _w((lr, hc_d)),
        f"{pfx}attn_hyper_connection.input_mix_weight_up.weight": _w((hc_d, lr)),
        f"{pfx}attn_hyper_connection.block_inject_weight.weight": _w((hc, hc_d)),
        f"{pfx}mlp_hyper_connection.hc_norm.weight": _w((hc_d,)),
        f"{pfx}mlp_hyper_connection.input_mix_weight_down.weight": _w((lr, hc_d)),
        f"{pfx}mlp_hyper_connection.input_mix_weight_up.weight": _w((hc_d, lr)),
        f"{pfx}mlp_hyper_connection.block_inject_weight.weight": _w((hc, hc_d)),
        f"{pfx}mlp.gate.weight": _w((n_exp, d)),
        f"{pfx}mlp.experts.gate_up_proj": _w((n_exp, 2 * di, d)),
        f"{pfx}mlp.experts.down_proj": _w((n_exp, d, di)),
        f"{pfx}mlp.shared_expert.gate_proj.weight": _w((si, d)),
        f"{pfx}mlp.shared_expert.up_proj.weight": _w((si, d)),
        f"{pfx}mlp.shared_expert.down_proj.weight": _w((d, si)),
        f"{pfx}mlp.shared_expert_gate.weight": _w((1, d)),
    }
    if is_lin:
        nk = int(cfg["linear_num_key_heads"])
        nv = int(cfg["linear_num_value_heads"])
        dk = int(cfg["linear_key_head_dim"])
        dv = int(cfg["linear_value_head_dim"])
        ck = int(cfg["linear_conv_kernel_dim"])
        qkv = 2 * nk * dk + nv * dv
        out[f"{pfx}linear_attn.in_proj_qkv.weight"] = _w((qkv, d))
        out[f"{pfx}linear_attn.in_proj_z.weight"] = _w((nv * dv, d))
        out[f"{pfx}linear_attn.in_proj_b.weight"] = _w((nv, d))
        out[f"{pfx}linear_attn.in_proj_a.weight"] = _w((nv, d))
        out[f"{pfx}linear_attn.conv1d.weight"] = _w((qkv, 1, ck))
        out[f"{pfx}linear_attn.A_log"] = _w((nv,))
        out[f"{pfx}linear_attn.dt_bias"] = _w((nv,))
        out[f"{pfx}linear_attn.norm.weight"] = _w((dv,), scale=0.5)
        out[f"{pfx}linear_attn.out_proj.weight"] = _w((d, nv * dv))
    else:
        nh = int(cfg["num_attention_heads"])
        nkv = int(cfg["num_key_value_heads"])
        hd = int(cfg["head_dim"])
        idx_nh = int(cfg.get("indexer_n_heads", 2))
        idx_nkv = int(cfg.get("indexer_kv_heads", 1))
        idx_hd = int(cfg.get("indexer_head_dim", 16))
        idx_out = max(128, (idx_nh + idx_nkv) * idx_hd)
        out[f"{pfx}self_attn.q_proj.weight"] = _w((2 * nh * hd, d))
        out[f"{pfx}self_attn.k_proj.weight"] = _w((nkv * hd, d))
        out[f"{pfx}self_attn.v_proj.weight"] = _w((nkv * hd, d))
        out[f"{pfx}self_attn.q_norm.weight"] = _w((hd,))
        out[f"{pfx}self_attn.k_norm.weight"] = _w((hd,))
        out[f"{pfx}self_attn.o_proj.weight"] = _w((d, nh * hd))
        out[f"{pfx}self_attn.indexer.index_qk_proj.weight"] = _w((idx_out, d))
        out[f"{pfx}self_attn.indexer.q_layernorm.weight"] = _w((idx_hd,))
        out[f"{pfx}self_attn.indexer.k_layernorm.weight"] = _w((idx_hd,))
    if has_ple:
        pdim = int(cfg["ple_embed_dim"])
        pck = int(cfg["ple_conv_kernel_size"])
        out[f"{pfx}ple.norm_key.weight"] = _w((hc_d,))
        out[f"{pfx}ple.norm_query.weight"] = _w((hc_d,))
        out[f"{pfx}ple.norm_conv.weight"] = _w((hc_d,))
        out[f"{pfx}ple.key_proj.weight"] = _w((hc_d, pdim))
        out[f"{pfx}ple.value_proj.weight"] = _w((d, pdim))
        out[f"{pfx}ple.conv1d.weight"] = _w((hc_d, 1, pck))
    return out


def write_synthetic_bf16_model(model_dir: Path, cfg: dict[str, Any], seed: int = 100) -> Path:
    torch = require_torch()
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = int(cfg["hidden_size"])
    hc_d = int(cfg["hc_count"]) * d
    lr = int(cfg["hc_lowrank"])
    vocab = int(cfg["vocab_size"])

    tensors: dict[str, tuple[np.ndarray, str]] = {
        "model.language_model.embed_tokens.weight": (
            bf16_u16(torch.randn((vocab, d), generator=g) * 0.2),
            "BF16",
        ),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": (
            bf16_u16(torch.randn((hc_d,), generator=g) * 0.05),
            "BF16",
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (
            bf16_u16(torch.randn((lr, hc_d), generator=g) * 0.02),
            "BF16",
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": (
            bf16_u16(torch.randn((hc_d, lr), generator=g) * 0.02),
            "BF16",
        ),
        "lm_head.weight": (
            bf16_u16(torch.randn((vocab, d), generator=g) * 0.02),
            "BF16",
        ),
    }
    for li in range(int(cfg["num_hidden_layers"])):
        tensors.update(build_synthetic_layer_host_tensors(li, cfg, seed=seed + 17 * (li + 1)))

    # Add MTP layer 0 weights for Stage B tests
    mtp_pfx = "mtp.layers.0."
    si = int(cfg["shared_expert_intermediate_size"])
    di = int(cfg["moe_intermediate_size"])
    n_exp = int(cfg["num_experts"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])

    def _mw(shape: tuple[int, ...]) -> tuple[np.ndarray, str]:
        return (bf16_u16(torch.randn(shape, generator=g) * 0.05), "BF16")

    hc = int(cfg["hc_count"])
    idx_nh = int(cfg.get("indexer_n_heads", 2))
    idx_nkv = int(cfg.get("indexer_kv_heads", 1))
    idx_hd = int(cfg.get("indexer_head_dim", 16))
    idx_out = max(128, (idx_nh + idx_nkv) * idx_hd)
    tensors.update(
        {
            "mtp.pre_fc_norm_embedding.weight": _mw((d,)),
            "mtp.pre_fc_norm_hidden.weight": _mw((hc_d,)),
            "mtp.fc_embedding.weight": _mw((d, d)),
            "mtp.fc_hidden.weight": _mw((d, d)),
            "mtp.hyper_connection_mixer.hc_norm.weight": _mw((hc_d,)),
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight": _mw((lr, hc_d)),
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight": _mw((hc_d, lr)),
            f"{mtp_pfx}attn_hyper_connection.hc_norm.weight": _mw((hc_d,)),
            f"{mtp_pfx}attn_hyper_connection.block_inject_weight.weight": _mw((hc, hc_d)),
            f"{mtp_pfx}attn_hyper_connection.input_mix_weight_down.weight": _mw((lr, hc_d)),
            f"{mtp_pfx}attn_hyper_connection.input_mix_weight_up.weight": _mw((hc_d, lr)),
            f"{mtp_pfx}mlp_hyper_connection.hc_norm.weight": _mw((hc_d,)),
            f"{mtp_pfx}mlp_hyper_connection.block_inject_weight.weight": _mw((hc, hc_d)),
            f"{mtp_pfx}mlp_hyper_connection.input_mix_weight_down.weight": _mw((lr, hc_d)),
            f"{mtp_pfx}mlp_hyper_connection.input_mix_weight_up.weight": _mw((hc_d, lr)),
            f"{mtp_pfx}self_attn.q_proj.weight": _mw((2 * nh * hd, d)),
            f"{mtp_pfx}self_attn.k_proj.weight": _mw((nkv * hd, d)),
            f"{mtp_pfx}self_attn.v_proj.weight": _mw((nkv * hd, d)),
            f"{mtp_pfx}self_attn.q_norm.weight": _mw((hd,)),
            f"{mtp_pfx}self_attn.k_norm.weight": _mw((hd,)),
            f"{mtp_pfx}self_attn.o_proj.weight": _mw((d, nh * hd)),
            f"{mtp_pfx}self_attn.indexer.index_qk_proj.weight": _mw((idx_out, d)),
            f"{mtp_pfx}self_attn.indexer.q_layernorm.weight": _mw((idx_hd,)),
            f"{mtp_pfx}self_attn.indexer.k_layernorm.weight": _mw((idx_hd,)),
            f"{mtp_pfx}mlp.gate.weight": _mw((n_exp, d)),
            f"{mtp_pfx}mlp.experts.gate_up_proj": _mw((n_exp, 2 * di, d)),
            f"{mtp_pfx}mlp.experts.down_proj": _mw((n_exp, d, di)),
            f"{mtp_pfx}mlp.shared_expert.gate_proj.weight": _mw((si, d)),
            f"{mtp_pfx}mlp.shared_expert.up_proj.weight": _mw((si, d)),
            f"{mtp_pfx}mlp.shared_expert.down_proj.weight": _mw((d, si)),
            f"{mtp_pfx}mlp.shared_expert_gate.weight": _mw((1, d)),
        }
    )

    shard = "model-00001-of-00001.safetensors"
    capture.write_safetensors_file(
        model_dir / shard, tensors, allowed_write_roots=(model_dir.parent,)
    )
    wmap = {k: shard for k in sorted(tensors)}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2), encoding="utf-8"
    )
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": capture.MODEL_TYPE, "text_config": cfg}, indent=2),
        encoding="utf-8",
    )
    (model_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": cfg["eos_token_id"]}, indent=2), encoding="utf-8"
    )
    (model_dir / "LICENSE").write_text("Apache-2.0 synthetic test license\n", encoding="utf-8")
    return model_dir


class FastSyntheticTileQuantizer:
    """Fast deterministic L=15 tail-biting tile quantizer matching `TileQuantizer.__call__`."""

    def __init__(self, nw: int, device: Any) -> None:
        torch = require_torch()
        self.n = int(nw)
        self.nw = int(nw)
        self.f = self.nw // 16
        self.L = 15
        self.dev = device
        lut_raw = trellis.trellis_w15_lut_raw(self.nw)
        self.lut_raw = torch.from_numpy(lut_raw).to(device, torch.float64)
        self.c = float(self.lut_raw.square().mean().sqrt())
        self.lut_n = (self.lut_raw / self.c).float()
        self.lut_np = np.ascontiguousarray(
            self.lut_n.detach().cpu().numpy(), dtype=np.float32
        ).reshape(-1)
        self.n_tiles = 0

    def __call__(self, T_raw: Any) -> tuple[Any, Any]:
        torch = require_torch()
        with torch.no_grad():
            yn = (T_raw.double() / self.c).float().reshape(-1, trellis.TW)
            y = np.ascontiguousarray(yn.detach().cpu().numpy(), dtype=np.float32)
            B = int(y.shape[0])
            self.n_tiles += B
            if B == 0:
                empty_st = torch.empty((0, trellis.TW), dtype=torch.int64, device=T_raw.device)
                return self.lut_raw[empty_st], empty_st
            f = self.f
            mask = (1 << self.L) - 1
            br = np.arange(1 << f, dtype=np.int64)[None, :]
            ar = np.arange(B, dtype=np.int64)
            s = np.zeros((B,), dtype=np.int64)
            fresh = np.empty((B, trellis.TW), dtype=np.int64)
            lut = self.lut_np
            for t in range(trellis.TW):
                cand = ((s[:, None] << f) | br) & mask
                diff = y[:, t : t + 1] - lut[cand]
                best = np.argmin(diff * diff, axis=1)
                fresh[:, t] = best
                s = cand[ar, best]
            st = np.empty((B, trellis.TW), dtype=np.int64)
            cur = s
            for t in range(trellis.TW):
                cur = ((cur << f) | fresh[:, t]) & mask
                st[:, t] = cur
            st_t = torch.from_numpy(st).to(T_raw.device)
            return self.lut_raw[st_t], st_t


def make_fast_quants_dict(rates: tuple[int, ...], device: Any) -> dict[int, Any]:
    return {
        trellis.NW_BY_K[k]: FastSyntheticTileQuantizer(trellis.NW_BY_K[k], device) for k in rates
    }


def make_synthetic_fisher_dir(
    fisher_dir: Path, cfg: dict[str, Any], seed: int = 777, n_tok: int = 64
) -> tuple[Path, Path]:
    torch = require_torch()
    rng = np.random.default_rng(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    fisher_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = fisher_dir / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)
    n_l = int(cfg["num_hidden_layers"])
    n_exp = int(cfg["num_experts"])
    topk = int(cfg["num_experts_per_tok"])
    d_hid = int(cfg["hidden_size"])
    g_rms_map: dict[str, float] = {}
    for l_idx in range(n_l):
        mm_u16 = bf16_u16(torch.randn((n_tok, d_hid), generator=g) * 0.25)
        g_u16 = bf16_u16(torch.randn((n_tok, d_hid), generator=g) * 0.1)
        r_inds = np.stack(
            [rng.choice(n_exp, size=topk, replace=False) for _ in range(n_tok)], axis=0
        ).astype(np.int64)
        raw_sc = rng.uniform(0.2, 1.0, size=(n_tok, topk)).astype(np.float32)
        r_scores = raw_sc / raw_sc.sum(axis=1, keepdims=True)
        np.savez(
            exp_dir / f"fisher_experts_L{l_idx:02d}.npz",
            mm_bf16_u16=mm_u16,
            g_bf16_u16=g_u16,
            r_inds=r_inds,
            r_scores=r_scores,
        )
        g_rms_map[f"L{l_idx:02d}"] = float(0.9 + 0.1 * l_idx)
    summary_p = fisher_dir / "fisher_summary.json"
    summary_p.write_text(json.dumps({"layer_g_rms": g_rms_map}, indent=2), encoding="utf-8")
    return fisher_dir, summary_p


class FakeCudaArray:
    """Minimal numpy-backed tensor stub with `is_cuda=True` for torch-free CPU observer tests."""

    is_cuda = True
    device = "cuda:0"

    def __init__(self, arr: np.ndarray, dtype: str = "float32") -> None:
        self._a = np.asarray(arr, dtype=np.float64 if dtype == "float64" else np.float32)
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._a.shape)

    @property
    def T(self) -> FakeCudaArray:
        return FakeCudaArray(self._a.T, self.dtype)

    def dim(self) -> int:
        return int(self._a.ndim)

    def contiguous(self) -> FakeCudaArray:
        return self

    def float(self) -> FakeCudaArray:
        return FakeCudaArray(self._a.astype(np.float32), "float32")

    def bfloat16(self) -> FakeCudaArray:
        return FakeCudaArray(self._a.astype(np.float32), "bfloat16")

    def double(self) -> FakeCudaArray:
        return FakeCudaArray(self._a.astype(np.float64), "float64")

    def reshape(self, *shape: Any) -> FakeCudaArray:
        shp = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return FakeCudaArray(self._a.reshape(shp), self.dtype)

    def transpose(self, d0: int, d1: int) -> FakeCudaArray:
        return FakeCudaArray(np.swapaxes(self._a, d0, d1), self.dtype)

    def __getitem__(self, idx: Any) -> FakeCudaArray:
        return FakeCudaArray(self._a[idx], self.dtype)

    def __matmul__(self, other: Any) -> FakeCudaArray:
        oa = other._a if isinstance(other, FakeCudaArray) else np.asarray(other)
        return FakeCudaArray(self._a @ oa, self.dtype)

    def __mul__(self, other: Any) -> FakeCudaArray:
        oa = other._a if isinstance(other, FakeCudaArray) else other
        return FakeCudaArray(self._a * oa, self.dtype)

    def __rmul__(self, other: Any) -> FakeCudaArray:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> FakeCudaArray:
        oa = other._a if isinstance(other, FakeCudaArray) else other
        return FakeCudaArray(self._a / oa, self.dtype)

    def __add__(self, other: Any) -> FakeCudaArray:
        oa = other._a if isinstance(other, FakeCudaArray) else other
        return FakeCudaArray(self._a + oa, self.dtype)

    def __neg__(self) -> FakeCudaArray:
        return FakeCudaArray(-self._a, self.dtype)


def make_fake_torch_for_observer() -> tuple[Any, Any]:
    """Build minimal `(fake_torch, fake_F)` modules to run observer call chains without PyTorch."""
    import contextlib
    import types

    def _raw(x: Any) -> np.ndarray:
        return x._a if isinstance(x, FakeCudaArray) else np.asarray(x)

    def _empty(shape: tuple[int, ...], device: Any = None, dtype: str = "float32") -> FakeCudaArray:
        _ = device
        return FakeCudaArray(np.zeros(shape, dtype=np.float32), dtype)

    def _pad(x: FakeCudaArray, pad: tuple[int, int]) -> FakeCudaArray:
        return FakeCudaArray(np.pad(x._a, [(0, 0), (0, 0), (pad[0], pad[1])]), x.dtype)

    def _conv1d(x: FakeCudaArray, w: FakeCudaArray, groups: int = 1) -> FakeCudaArray:
        _ = (w, groups)
        _bsz, _ch, seq_len = x._a.shape
        klen = w._a.shape[-1]
        return FakeCudaArray(x._a[:, :, : seq_len - klen + 1], "float32")

    fake_f = types.SimpleNamespace(
        pad=_pad,
        conv1d=_conv1d,
        silu=lambda x: FakeCudaArray(_raw(x) / (1.0 + np.exp(-_raw(x))), "float32"),
        softplus=lambda x: FakeCudaArray(np.log1p(np.exp(np.clip(_raw(x), -30, 30))), "float32"),
    )
    fake_torch = types.SimpleNamespace(
        float32="float32",
        float64="float64",
        from_numpy=lambda a: a,
        no_grad=contextlib.nullcontext,
        isfinite=lambda x: types.SimpleNamespace(
            all=lambda: types.SimpleNamespace(item=lambda: bool(np.isfinite(_raw(x)).all()))
        ),
        empty=_empty,
        sum=lambda x, dim=-1, keepdim=False: FakeCudaArray(
            np.sum(_raw(x), axis=dim, keepdims=keepdim), "float32"
        ),
        mean=lambda x, dim=-1, keepdim=False: FakeCudaArray(
            np.mean(_raw(x), axis=dim, keepdims=keepdim), "float32"
        ),
        rsqrt=lambda x: FakeCudaArray(1.0 / np.sqrt(_raw(x)), "float32"),
        exp=lambda x: FakeCudaArray(np.exp(_raw(x)), "float32"),
        sigmoid=lambda x: FakeCudaArray(1.0 / (1.0 + np.exp(-_raw(x))), "float32"),
        nn=types.SimpleNamespace(functional=fake_f),
    )
    return fake_torch, fake_f


def make_fake_gdn_observer_inputs() -> tuple[
    FakeCudaArray, dict[str, FakeCudaArray], dict[str, Any]
]:
    """Build tiny fake-CUDA `(x, weights, cfg)` inputs that reach `gdn_recurrence_triton`."""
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
        "in_proj_qkv": FakeCudaArray(np.zeros((qkv_dim, h_dim), dtype=np.float32)),
        "conv1d": FakeCudaArray(np.zeros((qkv_dim, 1, 2), dtype=np.float32)),
        "in_proj_z": FakeCudaArray(np.zeros((32, h_dim), dtype=np.float32)),
        "in_proj_b": FakeCudaArray(np.zeros((1, h_dim), dtype=np.float32)),
        "in_proj_a": FakeCudaArray(np.zeros((1, h_dim), dtype=np.float32)),
        "A_log": FakeCudaArray(np.zeros((1,), dtype=np.float32)),
        "dt_bias": FakeCudaArray(np.zeros((1,), dtype=np.float32)),
        "norm": FakeCudaArray(np.ones((32,), dtype=np.float32)),
        "out_proj": FakeCudaArray(np.zeros((h_dim, 32), dtype=np.float32)),
    }
    return FakeCudaArray(np.zeros((1, 2, h_dim), dtype=np.float32)), gdn_w, gdn_cfg
