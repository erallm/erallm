"""STQ u16 and affine dequantizers, exported/Stage-B layer host loaders, and Wave-1 expert code decoder."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, trellis
from erallm_quant.config import check_not_tmp, check_read_path


def words_u32_to_trellis_u16(words_u32: np.ndarray, tk: int, tn: int, rate_n: int) -> np.ndarray:
    """Convert `[..., tk*tn, rate_n//2]` U32 -> packed `trellis` U16 `[..., tk, tn, rate_n]`."""
    w = np.ascontiguousarray(words_u32, dtype="<u4")
    if w.ndim == 2:
        if w.shape != (tk * tn, rate_n // 2):
            raise ValueError(f"words shape {w.shape} != {(tk * tn, rate_n // 2)}")
        return w.view("<u2").reshape(tk, tn, rate_n).copy()
    if w.ndim == 3:
        eg = int(w.shape[0])
        if w.shape[1:] != (tk * tn, rate_n // 2):
            raise ValueError(f"words shape {w.shape} != {(eg, tk * tn, rate_n // 2)}")
        return w.view("<u2").reshape(eg, tk, tn, rate_n).copy()
    raise ValueError(f"unsupported words rank {w.ndim}")


def _had_cols_np(x: np.ndarray) -> np.ndarray:
    s = x.shape
    y = np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
        h *= 2
    return y.reshape(s) * (1.0 / math.sqrt(128.0))


def _had_rows_np(x: np.ndarray) -> np.ndarray:
    return _had_cols_np(np.swapaxes(x, -1, -2)).swapaxes(-1, -2)


def decode_trellis_states_np(
    trellis_u16: np.ndarray, window: int = trellis.TRELLIS_W15_WINDOW
) -> np.ndarray:
    t = np.ascontiguousarray(trellis_u16, dtype="<u2")
    rate_n = int(t.shape[-1])
    words = t.reshape(-1, rate_n).view("<u4").astype(np.uint64)
    wi, wj, sh = trellis.window_tables(rate_n)
    merged = (words[:, wi] << np.uint64(32)) | words[:, wj]
    states = (merged >> sh.astype(np.uint64)) & np.uint64((1 << int(window)) - 1)
    return states.astype(np.int64)


def decode_stq_u16_matrix_f64_cpu(
    trellis_u16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
) -> np.ndarray:
    tk, tn, rate_n = (int(x) for x in trellis_u16.shape)
    k_in, n_out = tk * trellis.TILE, tn * trellis.TILE
    lut = trellis.trellis_w15_lut_raw(rate_n)
    states = decode_trellis_states_np(trellis_u16, window=trellis.TRELLIS_W15_WINDOW)
    v = (
        lut[states][:, trellis.PERM_I]
        .reshape(tk, tn, trellis.TILE, trellis.TILE)
        .transpose(0, 2, 1, 3)
        .reshape(k_in, n_out)
    )
    su = np.asarray(suh_f16, dtype=np.float16).astype(np.float64)
    sv = np.asarray(svh_f16, dtype=np.float16).astype(np.float64)
    return _had_cols_np(_had_rows_np(v) * su[:, None]) * sv[None, :]


def decode_stq_u16_matrix_bf16_u16_cpu(
    trellis_u16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
) -> np.ndarray:
    w_io = decode_stq_u16_matrix_f64_cpu(trellis_u16, suh_f16, svh_f16)
    return capture.f32_to_bf16_u16(np.ascontiguousarray(w_io.T, dtype=np.float32))


class StqTorchDecodeCache:
    """Per-device cache of `trellis-w15` LUT / perm / window tables for exported STQ decode."""

    def __init__(self, torch_mod: Any, device: Any) -> None:
        self.torch = torch_mod
        self.device = device
        self.perm_i = torch_mod.from_numpy(trellis.PERM_I).to(device)
        self._luts: dict[int, Any] = {}
        self._wins: dict[int, tuple[Any, Any, Any]] = {}

    def get(self, rate_n: int) -> tuple[Any, Any, Any, Any]:
        lut = self._luts.get(rate_n)
        if lut is None:
            lut = self.torch.from_numpy(trellis.trellis_w15_lut_raw(rate_n)).to(
                self.device, self.torch.float64
            )
            self._luts[rate_n] = lut
        win = self._wins.get(rate_n)
        if win is None:
            wi, wj, sh = trellis.window_tables(rate_n)
            win = (
                self.torch.from_numpy(wi).to(self.device),
                self.torch.from_numpy(wj).to(self.device),
                self.torch.from_numpy(sh).to(self.device),
            )
            self._wins[rate_n] = win
        return lut, win[0], win[1], win[2]


def decode_stq_u16_batch_bf16_u16_torch(
    trellis_u16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
    torch_mod: Any,
    device: Any,
    batch_chunk: int = 32,
    col_chunk: int = 8192,
    cache: StqTorchDecodeCache | None = None,
) -> np.ndarray:
    """0-ULP PyTorch decode of exported STQ `[tk, tn, rate_n]` or `[B, tk, tn, rate_n]` -> BF16 uint16."""
    hessian._check_cuda_tf32_off(device)
    t = np.ascontiguousarray(trellis_u16, dtype="<u2")
    if t.ndim not in (3, 4):
        raise ValueError(f"unsupported trellis ndim={t.ndim}, expected 3 or 4")
    is_3d = t.ndim == 3
    if is_3d:
        t = t[None, ...]
        su_arr = np.asarray(suh_f16, dtype=np.float16)[None, :]
        sv_arr = np.asarray(svh_f16, dtype=np.float16)[None, :]
    else:
        su_arr = np.asarray(suh_f16, dtype=np.float16)
        sv_arr = np.asarray(svh_f16, dtype=np.float16)

    bsz, tk, tn, rate_n = (int(x) for x in t.shape)
    k_in, n_out = tk * trellis.TILE, tn * trellis.TILE
    if su_arr.shape != (bsz, k_in) or sv_arr.shape != (bsz, n_out):
        raise ValueError(
            f"suh/svh shape mismatch: {su_arr.shape}/{sv_arr.shape} vs ({bsz}, {k_in})/({bsz}, {n_out})"
        )

    dc = cache if cache is not None else StqTorchDecodeCache(torch_mod, device)
    lut, wi, wj, sh = dc.get(rate_n)
    perm_i = dc.perm_i
    mask_w = (1 << trellis.TRELLIS_W15_WINDOW) - 1
    eff_col_chunk = min(n_out, max(128, (int(col_chunk) // 128) * 128))
    tn_chunk = eff_col_chunk // trellis.TILE
    out = np.empty((bsz, n_out, k_in), dtype=np.uint16)

    with torch_mod.no_grad():
        for b0 in range(0, bsz, max(1, int(batch_chunk))):
            b1 = min(b0 + max(1, int(batch_chunk)), bsz)
            nb = b1 - b0
            su = torch_mod.from_numpy(np.ascontiguousarray(su_arr[b0:b1], dtype=np.float64)).to(
                device
            )
            for t0 in range(0, tn, tn_chunk):
                t1 = min(t0 + tn_chunk, tn)
                tn_c = t1 - t0
                c0, c1 = t0 * trellis.TILE, t1 * trellis.TILE
                words_u32 = (
                    np.ascontiguousarray(t[b0:b1, :, t0:t1, :]).reshape(-1, rate_n).view("<u4")
                )
                w = torch_mod.from_numpy(words_u32.astype(np.int64)).to(device)
                merged = (w[:, wi] << 32) | w[:, wj]
                states = (merged >> sh) & mask_w
                v = (
                    lut[states][:, perm_i]
                    .reshape(nb, tk, tn_c, trellis.TILE, trellis.TILE)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(nb, k_in, c1 - c0)
                )
                sv = torch_mod.from_numpy(
                    np.ascontiguousarray(sv_arr[b0:b1, c0:c1], dtype=np.float64)
                ).to(device)
                w_io = hessian.had_cols(hessian.had_rows(v) * su[:, :, None]) * sv[:, None, :]
                w_bf16 = w_io.transpose(-1, -2).float().to(torch_mod.bfloat16).contiguous()
                out[b0:b1, c0:c1, :] = w_bf16.view(torch_mod.int16).cpu().numpy().view(np.uint16)
                del w, merged, states, v, sv, w_io, w_bf16
            del su
    return out[0] if is_3d else out


def _infer_affine_gs_bits(wc: int, ng: int, cfg_gs: int | None) -> tuple[int, int] | None:
    if ng <= 0:
        return None

    def _try(gs: int) -> tuple[int, int] | None:
        k = ng * gs
        total_bits = wc * 32
        if k <= 0 or total_bits % k != 0:
            return None
        bits = total_bits // k
        return (gs, bits) if bits in (4, 8) else None

    if cfg_gs is not None:
        r = _try(cfg_gs)
        if r is not None:
            return r
    for gs in (64, 128, 32):
        if gs == cfg_gs:
            continue
        r = _try(gs)
        if r is not None:
            return r
    return None


def dequant_affine_to_f32(
    weight_u32: np.ndarray,
    scales_bf16_u16: np.ndarray,
    biases_bf16_u16: np.ndarray,
    bits: int,
    group_size: int,
) -> np.ndarray:
    per = 32 // int(bits)
    mask = np.uint32((1 << int(bits)) - 1)
    w = np.ascontiguousarray(weight_u32, dtype=np.uint32)
    n_rows, wc = int(w.shape[0]), int(w.shape[1])
    k_cols = wc * per
    ng = k_cols // int(group_size)
    shifts = (np.arange(per, dtype=np.uint32) * np.uint32(bits))[None, None, :]
    q = ((w[:, :, None] >> shifts) & mask).reshape(n_rows, ng, int(group_size)).astype(np.float32)
    s = capture.bf16_u16_to_f32(scales_bf16_u16).reshape(n_rows, ng, 1)
    b = capture.bf16_u16_to_f32(biases_bf16_u16).reshape(n_rows, ng, 1)
    return (s * q + b).reshape(n_rows, k_cols)


def dequant_affine_to_bf16_u16_chunked(
    weight_u32: np.ndarray,
    scales_bf16_u16: np.ndarray,
    biases_bf16_u16: np.ndarray,
    bits: int,
    group_size: int,
    row_chunk: int = 16384,
) -> np.ndarray:
    n_rows = int(weight_u32.shape[0])
    k_cols = int(weight_u32.shape[1]) * (32 // int(bits))
    if n_rows <= int(row_chunk):
        return capture.f32_to_bf16_u16(
            dequant_affine_to_f32(
                weight_u32, scales_bf16_u16, biases_bf16_u16, bits=bits, group_size=group_size
            )
        )
    out = np.empty((n_rows, k_cols), dtype=np.uint16)
    for r0 in range(0, n_rows, int(row_chunk)):
        r1 = min(r0 + int(row_chunk), n_rows)
        out[r0:r1] = capture.f32_to_bf16_u16(
            dequant_affine_to_f32(
                weight_u32[r0:r1],
                scales_bf16_u16[r0:r1],
                biases_bf16_u16[r0:r1],
                bits=bits,
                group_size=group_size,
            )
        )
    return out


def dequant_exported_dense_or_affine(
    reader: capture.ShardedSafetensorsReader,
    base: str,
    cfg_quant: dict[str, Any],
    torch_mod: Any | None = None,
    device: Any | None = None,
    stq_cache: StqTorchDecodeCache | None = None,
    col_chunk: int = 8192,
) -> np.ndarray:
    """Load an exported STQ or affine matrix and decode to BF16 uint16 `[N, K]`."""
    if f"{base}.trellis" in reader.weight_map:
        tr = reader.read_tensor(f"{base}.trellis", "U16")
        su = reader.read_tensor(f"{base}.suh", "F16")
        sv = reader.read_tensor(f"{base}.svh", "F16")
        if torch_mod is not None and device is not None:
            return decode_stq_u16_batch_bf16_u16_torch(
                tr, su, sv, torch_mod, device, col_chunk=col_chunk, cache=stq_cache
            )
        return decode_stq_u16_matrix_bf16_u16_cpu(tr, su, sv)
    if f"{base}.scales" not in reader.weight_map and f"{base}.biases" not in reader.weight_map:
        return reader.read_tensor(f"{base}.weight", "BF16")
    w = reader.read_tensor(f"{base}.weight", "U32")
    sc = reader.read_tensor(f"{base}.scales", "BF16")
    bi = reader.read_tensor(f"{base}.biases", "BF16")
    ov = cfg_quant.get(base, {})
    gs = int(ov.get("group_size", cfg_quant.get("group_size", 64)))
    inferred = _infer_affine_gs_bits(int(w.shape[-1]), int(sc.shape[-1]), gs)
    if inferred is None:
        raise ValueError(f"cannot infer affine (gs, bits) for {base}")
    return dequant_affine_to_bf16_u16_chunked(w, sc, bi, bits=inferred[1], group_size=inferred[0])


def _validate_expert_group(
    reader: capture.ShardedSafetensorsReader, sw: str, gi: int, d: int, mi: int
) -> int:
    """Check the shapes and rates normally enforced by decoding into the expert buffers."""
    count = None
    for proj, k, n in (("gate", d, mi), ("up", d, mi), ("down", mi, d)):
        base = f"{sw}{proj}_proj.g{gi}"
        eg, tk, tn, rate = reader.validated_shape(f"{base}.trellis", "U16", 4)
        su = reader.validated_shape(f"{base}.suh", "F16", 2)
        sv = reader.validated_shape(f"{base}.svh", "F16", 2)
        if count is None:
            count = eg
        if eg != count or eg <= 0 or (tk * trellis.TILE, tn * trellis.TILE) != (k, n):
            raise ValueError(f"{base}: invalid expert group shape {(eg, tk, tn)}")
        if k % 128 or n % 128 or min(k, n) <= 0 or su != (eg, k) or sv != (eg, n):
            raise ValueError(f"{base}: invalid expert dimensions or suh/svh shape {su}/{sv}")
        trellis.trellis_w15_pair_strict(rate)
        trellis._check_pack_nw(rate)
    assert count is not None
    return count


def load_exported_layer_host(
    reader: capture.ShardedSafetensorsReader,
    layer_idx: int,
    cfg: dict[str, Any],
    cfg_quant: dict[str, Any],
    torch_mod: Any | None = None,
    device: Any | None = None,
    stq_cache: StqTorchDecodeCache | None = None,
    batch_chunk: int = 32,
    col_chunk: int = 8192,
    *,
    load_experts: bool = True,
) -> dict[str, Any]:
    """Decode one exported checkpoint layer into host BF16 uint16 dict (folded norms -> `delta=False`)."""
    lp = f"language_model.model.layers.{int(layer_idx)}."
    is_linear = cfg["layer_types"][int(layer_idx)] == "linear_attention"
    has_ple = (int(layer_idx) + 1) in cfg.get("ple_layer_ids", [])
    ne = int(cfg["num_experts"])
    d = int(cfg["hidden_size"])
    mi = int(cfg["moe_intermediate_size"])

    def _dq(base: str) -> np.ndarray:
        return dequant_exported_dense_or_affine(
            reader,
            base,
            cfg_quant,
            torch_mod=torch_mod,
            device=device,
            stq_cache=stq_cache,
            col_chunk=col_chunk,
        )

    host: dict[str, Any] = {
        "layer": int(layer_idx),
        "is_linear": is_linear,
        "has_ple": has_ple,
        "ha_norm": reader.read_tensor(f"{lp}attn_hyper_connection.hc_norm.weight", "BF16"),
        "ha_dn": _dq(f"{lp}attn_hyper_connection.input_mix_weight_down"),
        "ha_up": _dq(f"{lp}attn_hyper_connection.input_mix_weight_up"),
        "ha_inj": reader.read_tensor(
            f"{lp}attn_hyper_connection.block_inject_weight.weight", "BF16"
        ),
        "hm_norm": reader.read_tensor(f"{lp}mlp_hyper_connection.hc_norm.weight", "BF16"),
        "hm_dn": _dq(f"{lp}mlp_hyper_connection.input_mix_weight_down"),
        "hm_up": _dq(f"{lp}mlp_hyper_connection.input_mix_weight_up"),
        "hm_inj": reader.read_tensor(
            f"{lp}mlp_hyper_connection.block_inject_weight.weight", "BF16"
        ),
        "w_rtr": reader.read_tensor(f"{lp}mlp.gate.weight", "BF16"),
        "w_shg": _dq(f"{lp}mlp.shared_expert.gate_proj"),
        "w_shu": _dq(f"{lp}mlp.shared_expert.up_proj"),
        "w_shd": _dq(f"{lp}mlp.shared_expert.down_proj"),
        "w_sg": reader.read_tensor(f"{lp}mlp.shared_expert_gate.weight", "BF16"),
        "mix": {},
        "ple": None,
    }
    W_gu = np.empty((ne, 2 * mi, d), dtype=np.uint16) if load_experts else None
    W_dn = np.empty((ne, d, mi), dtype=np.uint16) if load_experts else None
    sw = f"{lp}mlp.switch_mlp."
    gi = 0
    e_cur = 0
    while f"{sw}gate_proj.g{gi}.trellis" in reader.weight_map:
        if W_gu is None or W_dn is None:
            e_cur += _validate_expert_group(reader, sw, gi, d, mi)
            gi += 1
            continue
        tr_g = reader.read_tensor(f"{sw}gate_proj.g{gi}.trellis", "U16")
        su_g = reader.read_tensor(f"{sw}gate_proj.g{gi}.suh", "F16")
        sv_g = reader.read_tensor(f"{sw}gate_proj.g{gi}.svh", "F16")
        tr_u = reader.read_tensor(f"{sw}up_proj.g{gi}.trellis", "U16")
        su_u = reader.read_tensor(f"{sw}up_proj.g{gi}.suh", "F16")
        sv_u = reader.read_tensor(f"{sw}up_proj.g{gi}.svh", "F16")
        tr_d = reader.read_tensor(f"{sw}down_proj.g{gi}.trellis", "U16")
        su_d = reader.read_tensor(f"{sw}down_proj.g{gi}.suh", "F16")
        sv_d = reader.read_tensor(f"{sw}down_proj.g{gi}.svh", "F16")
        eg = int(tr_g.shape[0])
        if torch_mod is not None and device is not None:
            W_gu[e_cur : e_cur + eg, :mi] = decode_stq_u16_batch_bf16_u16_torch(
                tr_g,
                su_g,
                sv_g,
                torch_mod,
                device,
                batch_chunk=batch_chunk,
                col_chunk=col_chunk,
                cache=stq_cache,
            )
            W_gu[e_cur : e_cur + eg, mi:] = decode_stq_u16_batch_bf16_u16_torch(
                tr_u,
                su_u,
                sv_u,
                torch_mod,
                device,
                batch_chunk=batch_chunk,
                col_chunk=col_chunk,
                cache=stq_cache,
            )
            W_dn[e_cur : e_cur + eg] = decode_stq_u16_batch_bf16_u16_torch(
                tr_d,
                su_d,
                sv_d,
                torch_mod,
                device,
                batch_chunk=batch_chunk,
                col_chunk=col_chunk,
                cache=stq_cache,
            )
            e_cur += eg
        else:
            for le in range(eg):
                W_gu[e_cur, :mi] = decode_stq_u16_matrix_bf16_u16_cpu(tr_g[le], su_g[le], sv_g[le])
                W_gu[e_cur, mi:] = decode_stq_u16_matrix_bf16_u16_cpu(tr_u[le], su_u[le], sv_u[le])
                W_dn[e_cur] = decode_stq_u16_matrix_bf16_u16_cpu(tr_d[le], su_d[le], sv_d[le])
                e_cur += 1
        gi += 1
    if e_cur != ne:
        raise AssertionError(f"L{layer_idx:02d} decoded {e_cur} != {ne} experts")
    if load_experts:
        host["W_gu"] = W_gu
        host["W_dn"] = W_dn

    if is_linear:
        for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            host["mix"][p] = _dq(f"{lp}linear_attn.{p}")
        cw = reader.read_tensor(f"{lp}linear_attn.conv1d.weight", "BF16")
        host["mix"]["conv1d"] = np.ascontiguousarray(cw.reshape(cw.shape[0], 1, -1))
        host["mix"]["A_log"] = reader.read_tensor(f"{lp}linear_attn.A_log", "BF16")
        host["mix"]["dt_bias"] = reader.read_tensor(f"{lp}linear_attn.dt_bias", "BF16")
        host["mix"]["norm"] = reader.read_tensor(f"{lp}linear_attn.norm.weight", "BF16")
    else:
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            host["mix"][p] = _dq(f"{lp}self_attn.{p}")
        host["mix"]["q_norm"] = reader.read_tensor(f"{lp}self_attn.q_norm.weight", "BF16")
        host["mix"]["k_norm"] = reader.read_tensor(f"{lp}self_attn.k_norm.weight", "BF16")

    if has_ple:
        pcw = reader.read_tensor(f"{lp}ple.conv1d.weight", "BF16")
        host["ple"] = {
            "key_proj": _dq(f"{lp}ple.key_proj"),
            "value_proj": _dq(f"{lp}ple.value_proj"),
            "norm_key": reader.read_tensor(f"{lp}ple.norm_key.weight", "BF16"),
            "norm_query": reader.read_tensor(f"{lp}ple.norm_query.weight", "BF16"),
            "norm_conv": reader.read_tensor(f"{lp}ple.norm_conv.weight", "BF16"),
            "conv1d": np.ascontiguousarray(pcw.reshape(pcw.shape[0], 1, -1)),
        }
    return host


def load_stage_b_override_layer_host(
    dense_st_path: str | Path,
    base_layer_host: dict[str, Any],
    layer_idx: int,
    cfg: dict[str, Any],
    cfg_quant: dict[str, Any],
    torch_mod: Any,
    device: Any,
    stq_cache: StqTorchDecodeCache | None,
    col_chunk: int = 8192,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Overlay Stage B dense tensors (`dense_L{l:02d}.safetensors`) onto `base_layer_host`."""
    lp = f"language_model.model.layers.{int(layer_idx)}."
    is_linear = cfg["layer_types"][int(layer_idx)] == "linear_attention"
    has_ple = (int(layer_idx) + 1) in cfg.get("ple_layer_ids", [])

    out = dict(base_layer_host)
    out["mix"] = dict(base_layer_host["mix"])
    if base_layer_host["ple"] is not None:
        out["ple"] = dict(base_layer_host["ple"])

    with capture.ShardedSafetensorsReader.from_single_file(
        dense_st_path, allowed_read_roots=allowed_read_roots
    ) as tmp_r:

        def _dq(base: str) -> np.ndarray:
            return dequant_exported_dense_or_affine(
                tmp_r,
                base,
                cfg_quant,
                torch_mod=torch_mod,
                device=device,
                stq_cache=stq_cache,
                col_chunk=col_chunk,
            )

        out["ha_norm"] = tmp_r.read_tensor(f"{lp}attn_hyper_connection.hc_norm.weight", "BF16")
        out["ha_dn"] = _dq(f"{lp}attn_hyper_connection.input_mix_weight_down")
        out["ha_up"] = _dq(f"{lp}attn_hyper_connection.input_mix_weight_up")
        out["ha_inj"] = tmp_r.read_tensor(
            f"{lp}attn_hyper_connection.block_inject_weight.weight", "BF16"
        )
        out["hm_norm"] = tmp_r.read_tensor(f"{lp}mlp_hyper_connection.hc_norm.weight", "BF16")
        out["hm_dn"] = _dq(f"{lp}mlp_hyper_connection.input_mix_weight_down")
        out["hm_up"] = _dq(f"{lp}mlp_hyper_connection.input_mix_weight_up")
        out["hm_inj"] = tmp_r.read_tensor(
            f"{lp}mlp_hyper_connection.block_inject_weight.weight", "BF16"
        )
        out["w_shg"] = _dq(f"{lp}mlp.shared_expert.gate_proj")
        out["w_shu"] = _dq(f"{lp}mlp.shared_expert.up_proj")
        out["w_shd"] = _dq(f"{lp}mlp.shared_expert.down_proj")
        out["w_sg"] = tmp_r.read_tensor(f"{lp}mlp.shared_expert_gate.weight", "BF16")
        if is_linear:
            for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                out["mix"][p] = _dq(f"{lp}linear_attn.{p}")
            cw = tmp_r.read_tensor(f"{lp}linear_attn.conv1d.weight", "BF16")
            out["mix"]["conv1d"] = np.ascontiguousarray(cw.reshape(cw.shape[0], 1, -1))
            out["mix"]["A_log"] = tmp_r.read_tensor(f"{lp}linear_attn.A_log", "BF16")
            out["mix"]["dt_bias"] = tmp_r.read_tensor(f"{lp}linear_attn.dt_bias", "BF16")
            out["mix"]["norm"] = tmp_r.read_tensor(f"{lp}linear_attn.norm.weight", "BF16")
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out["mix"][p] = _dq(f"{lp}self_attn.{p}")
            out["mix"]["q_norm"] = tmp_r.read_tensor(f"{lp}self_attn.q_norm.weight", "BF16")
            out["mix"]["k_norm"] = tmp_r.read_tensor(f"{lp}self_attn.k_norm.weight", "BF16")
        if has_ple:
            pcw = tmp_r.read_tensor(f"{lp}ple.conv1d.weight", "BF16")
            out["ple"] = {
                "key_proj": _dq(f"{lp}ple.key_proj"),
                "value_proj": _dq(f"{lp}ple.value_proj"),
                "norm_key": tmp_r.read_tensor(f"{lp}ple.norm_key.weight", "BF16"),
                "norm_query": tmp_r.read_tensor(f"{lp}ple.norm_query.weight", "BF16"),
                "norm_conv": tmp_r.read_tensor(f"{lp}ple.norm_conv.weight", "BF16"),
                "conv1d": np.ascontiguousarray(pcw.reshape(pcw.shape[0], 1, -1)),
            }
    return out


def validate_stage_b_override_complete(
    ov_stage_b: str | Path,
    n_layers: int,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> Path:
    """Require `root.safetensors` + all `n_layers` `dense_L*.safetensors` within allowed read roots."""
    ov_dir = check_read_path(check_not_tmp(ov_stage_b), allowed_read_roots, "override_stage_b_dir")
    eff_roots = tuple(allowed_read_roots) or (ov_dir,)
    missing: list[str] = []
    root_p = check_read_path(
        ov_dir / "root.safetensors", eff_roots, "override_stage_b_dir/root.safetensors"
    )
    if not root_p.is_file():
        missing.append("root.safetensors")
    for l_idx in range(int(n_layers)):
        fn = f"dense_L{l_idx:02d}.safetensors"
        dp = check_read_path(ov_dir / fn, eff_roots, f"override_stage_b_dir/{fn}")
        if not dp.is_file():
            missing.append(fn)
    if missing:
        raise FileNotFoundError(
            f"Incomplete --override-stage-b-dir ({ov_dir}): missing {len(missing)} required file(s): "
            + ", ".join(missing[:8])
            + (" ..." if len(missing) > 8 else "")
        )
    return ov_dir


def load_wave1_groups_sorted(cz: Any, n_exp: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Read Wave-1 `codes_L{l:02d}.npz`, sort groups descending by rate, return `(groups, perm_l)`."""
    n_groups = int(cz["n_groups"])
    if not (1 <= n_groups <= 32):
        raise ValueError(f"invalid Wave-1 n_groups={n_groups}")
    groups: list[dict[str, Any]] = []
    for gi in range(n_groups):
        k_gu = int(cz[f"g{gi}__k_gu"])
        k_d = int(cz[f"g{gi}__k_d"])
        if k_gu not in trellis.NW_BY_K or k_d not in trellis.NW_BY_K:
            raise ValueError(f"unsupported Wave-1 rate pair ({k_gu}, {k_d})")
        grp: dict[str, Any] = {
            "k_gu": k_gu,
            "k_d": k_d,
            "experts": np.asarray(cz[f"g{gi}__experts"], dtype=np.int32).copy(),
        }
        for nm in ("g", "u", "d"):
            grp[f"{nm}_words"] = np.asarray(cz[f"g{gi}__{nm}_words"], dtype=np.uint32).copy()
            grp[f"{nm}_suh"] = np.asarray(cz[f"g{gi}__{nm}_suh"], dtype=np.float16).copy()
            grp[f"{nm}_svh"] = np.asarray(cz[f"g{gi}__{nm}_svh"], dtype=np.float16).copy()
        groups.append(grp)
    groups.sort(key=lambda g: (-(2 * g["k_gu"] + g["k_d"]), -g["k_d"], -g["k_gu"]))
    perm = np.concatenate([g["experts"] for g in groups]).astype(np.int64)
    if (
        perm.size != int(n_exp)
        or np.unique(perm).size != int(n_exp)
        or int(perm.min()) != 0
        or int(perm.max()) != int(n_exp) - 1
    ):
        raise AssertionError(f"Wave-1 expert partition is not a bijection of 0..{int(n_exp) - 1}")
    return groups, perm


def decode_wave1_codes_layer_to_device(
    codes_path: str | Path,
    cfg: dict[str, Any],
    torch_mod: Any,
    device: Any,
    *,
    stq_cache: StqTorchDecodeCache | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[Any, Any]:
    """Decode one `codes_L{l:02d}.npz` back to original expert order `(W_gu, W_dn)` BF16 on device."""
    hessian._check_cuda_tf32_off(device)
    cp = (
        check_read_path(codes_path, allowed_read_roots, "codes_path")
        if tuple(allowed_read_roots)
        else Path(codes_path)
    )
    n_exp = int(cfg["num_experts"])
    d_hid = int(cfg["hidden_size"])
    d_inter = int(cfg["moe_intermediate_size"])
    tk_gu, tn_gu = d_hid // trellis.TILE, d_inter // trellis.TILE
    tk_dn, tn_dn = d_inter // trellis.TILE, d_hid // trellis.TILE

    W_gu_u16 = np.empty((n_exp, 2 * d_inter, d_hid), dtype=np.uint16)
    W_dn_u16 = np.empty((n_exp, d_hid, d_inter), dtype=np.uint16)
    cache = stq_cache if stq_cache is not None else StqTorchDecodeCache(torch_mod, device)

    with np.load(cp, allow_pickle=False) as cz:
        groups, _ = load_wave1_groups_sorted(cz, n_exp=n_exp)
        for grp in groups:
            exs = grp["experts"]
            nw_gu = trellis.NW_BY_K[grp["k_gu"]]
            nw_dn = trellis.NW_BY_K[grp["k_d"]]
            tr_g = words_u32_to_trellis_u16(grp["g_words"], tk_gu, tn_gu, nw_gu)
            tr_u = words_u32_to_trellis_u16(grp["u_words"], tk_gu, tn_gu, nw_gu)
            tr_d = words_u32_to_trellis_u16(grp["d_words"], tk_dn, tn_dn, nw_dn)
            wg = decode_stq_u16_batch_bf16_u16_torch(
                tr_g, grp["g_suh"], grp["g_svh"], torch_mod, device, cache=cache
            )
            wu = decode_stq_u16_batch_bf16_u16_torch(
                tr_u, grp["u_suh"], grp["u_svh"], torch_mod, device, cache=cache
            )
            wd = decode_stq_u16_batch_bf16_u16_torch(
                tr_d, grp["d_suh"], grp["d_svh"], torch_mod, device, cache=cache
            )
            W_gu_u16[exs, :d_inter] = wg
            W_gu_u16[exs, d_inter:] = wu
            W_dn_u16[exs] = wd

    return capture._u16_to_bf16_tensor(W_gu_u16, torch_mod, device), capture._u16_to_bf16_tensor(
        W_dn_u16, torch_mod, device
    )
