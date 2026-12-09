"""Stage A: Wave-1/Wave-3 ragged STQ MoE expert packing and 0-ULP checksum verification."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import export, hessian, seq, trellis
from erallm_quant.config import check_not_tmp, check_read_path, validate_safe_component
from erallm_quant.export import (
    CK_MOD,
    NW_BY_K,
    TILE,
    TRELLIS_W15_DIGEST,
    TRELLIS_W15_WINDOW,
    atomic_write_json,
    file_sha256,
    tensor_entry,
    write_safetensors_atomic,
)

CALIB_SELECTOR_VERSION = "v2_ml6_interleave"


# =============================================================================
# 1. Stage A: Wave-1/Wave-3 Ragged STQ MoE Expert Packing + 0-ULP Checksum Gate
# =============================================================================
def _perm_sha256(perm: np.ndarray) -> str:
    """Deterministic SHA-256 digest of an expert permutation vector (router-row order)."""
    return hashlib.sha256(np.ascontiguousarray(perm, dtype="<i8").tobytes()).hexdigest()


def expert_checksum_one_u16_np(arr_u16: np.ndarray) -> tuple[int, int]:
    """Exact int64 `(sum u, sum u * (i % 65521 + 1))` matching `marks/done_L*.json`."""
    u = np.ascontiguousarray(arr_u16, dtype=np.uint16).reshape(-1).astype(np.int64)
    w = (np.arange(u.size, dtype=np.int64) % CK_MOD) + 1
    return int(u.sum()), int((u * w).sum())


def _verify_layer_expert_checksums_cpu(
    groups: list[dict[str, Any]],
    marker_checksums: dict[str, Any],
    n_exp: int,
    d_hid: int,
    d_inter: int,
) -> None:
    """Verify exact 0-ULP decode checksums against `marks/done_L{l:02d}.json` on CPU."""
    ref_gu = np.asarray(marker_checksums["gu"], dtype=np.int64)
    ref_dn = np.asarray(marker_checksums["dn"], dtype=np.int64)
    if ref_gu.shape != (n_exp, 2) or ref_dn.shape != (n_exp, 2):
        raise ValueError(f"bad marker checksum shapes: gu={ref_gu.shape}, dn={ref_dn.shape}")
    tk_gu, tn_gu = d_hid // TILE, d_inter // TILE
    tk_dn, tn_dn = d_inter // TILE, d_hid // TILE
    for grp in groups:
        exs = grp["experts"]
        nw_gu = NW_BY_K[grp["k_gu"]]
        nw_dn = NW_BY_K[grp["k_d"]]
        tr_g = seq.words_u32_to_trellis_u16(grp["g_words"], tk_gu, tn_gu, nw_gu)
        tr_u = seq.words_u32_to_trellis_u16(grp["u_words"], tk_gu, tn_gu, nw_gu)
        tr_d = seq.words_u32_to_trellis_u16(grp["d_words"], tk_dn, tn_dn, nw_dn)
        for le, orig_e in enumerate(exs.tolist()):
            wg = seq.decode_stq_u16_matrix_bf16_u16_cpu(
                tr_g[le], grp["g_suh"][le], grp["g_svh"][le]
            )
            wu = seq.decode_stq_u16_matrix_bf16_u16_cpu(
                tr_u[le], grp["u_suh"][le], grp["u_svh"][le]
            )
            wgu = np.concatenate([wg, wu], axis=0)
            wdn = seq.decode_stq_u16_matrix_bf16_u16_cpu(
                tr_d[le], grp["d_suh"][le], grp["d_svh"][le]
            )
            got_gu = expert_checksum_one_u16_np(wgu)
            got_dn = expert_checksum_one_u16_np(wdn)
            if got_gu != (int(ref_gu[orig_e, 0]), int(ref_gu[orig_e, 1])):
                raise AssertionError(
                    f"expert {orig_e} gate_up 0-ULP checksum mismatch: got {got_gu} != marker {tuple(ref_gu[orig_e].tolist())}"
                )
            if got_dn != (int(ref_dn[orig_e, 0]), int(ref_dn[orig_e, 1])):
                raise AssertionError(
                    f"expert {orig_e} down 0-ULP checksum mismatch: got {got_dn} != marker {tuple(ref_dn[orig_e].tolist())}"
                )


def _verify_layer_expert_checksums_torch(
    groups: list[dict[str, Any]],
    marker_checksums: dict[str, Any],
    n_exp: int,
    d_hid: int,
    d_inter: int,
    torch_mod: Any,
    device: Any,
) -> None:
    """Fast GPU/PyTorch 0-ULP checksum verification bit-identical to `_verify_layer_expert_checksums_cpu`."""
    ref_gu = np.asarray(marker_checksums["gu"], dtype=np.int64)
    ref_dn = np.asarray(marker_checksums["dn"], dtype=np.int64)
    if ref_gu.shape != (n_exp, 2) or ref_dn.shape != (n_exp, 2):
        raise ValueError(f"bad marker checksum shapes: gu={ref_gu.shape}, dn={ref_dn.shape}")
    dev_t = torch_mod.device(device)
    if dev_t.type != "cuda":
        _verify_layer_expert_checksums_cpu(groups, marker_checksums, n_exp, d_hid, d_inter)
        return

    hessian._check_cuda_tf32_off(dev_t)
    tk_gu, tn_gu = d_hid // TILE, d_inter // TILE
    tk_dn, tn_dn = d_inter // TILE, d_hid // TILE
    perm_i = torch_mod.from_numpy(trellis.PERM_I).to(dev_t)
    luts = {
        k: torch_mod.from_numpy(trellis.trellis_w15_lut_raw(NW_BY_K[k])).to(
            dev_t, torch_mod.float64
        )
        for k in NW_BY_K
    }
    w_gu_ck = (
        torch_mod.arange(2 * d_inter * d_hid, device=dev_t, dtype=torch_mod.int64) % CK_MOD
    ) + 1
    w_dn_ck = (torch_mod.arange(d_hid * d_inter, device=dev_t, dtype=torch_mod.int64) % CK_MOD) + 1

    def _dec_chunk(
        words_u32: np.ndarray,
        suh_f16: np.ndarray,
        svh_f16: np.ndarray,
        tk: int,
        tn: int,
        k_rate: int,
    ) -> Any:
        nw = NW_BY_K[k_rate]
        bsz = int(words_u32.shape[0])
        w = torch_mod.from_numpy(np.ascontiguousarray(words_u32).astype(np.int64)).to(dev_t)
        st = trellis.decode_states_torch(w.reshape(-1, nw // 2), nw, TRELLIS_W15_WINDOW)
        v = (
            luts[k_rate][st][:, perm_i]
            .reshape(bsz, tk, tn, TILE, TILE)
            .permute(0, 1, 3, 2, 4)
            .reshape(bsz, tk * TILE, tn * TILE)
        )
        su = torch_mod.from_numpy(np.ascontiguousarray(suh_f16).astype(np.float64)).to(dev_t)
        sv = torch_mod.from_numpy(np.ascontiguousarray(svh_f16).astype(np.float64)).to(dev_t)
        return (
            trellis.reconstruct(v, su, sv)
            .transpose(1, 2)
            .to(torch_mod.bfloat16)
            .contiguous()
            .view(torch_mod.int16)
        )

    with torch_mod.no_grad():
        for grp in groups:
            exs = grp["experts"]
            eg = int(exs.size)
            for a0 in range(0, eg, 32):
                b0 = min(a0 + 32, eg)
                wg = _dec_chunk(
                    grp["g_words"][a0:b0],
                    grp["g_suh"][a0:b0],
                    grp["g_svh"][a0:b0],
                    tk_gu,
                    tn_gu,
                    grp["k_gu"],
                )
                wu = _dec_chunk(
                    grp["u_words"][a0:b0],
                    grp["u_suh"][a0:b0],
                    grp["u_svh"][a0:b0],
                    tk_gu,
                    tn_gu,
                    grp["k_gu"],
                )
                wgu = torch_mod.cat([wg, wu], dim=1)
                wdn = _dec_chunk(
                    grp["d_words"][a0:b0],
                    grp["d_suh"][a0:b0],
                    grp["d_svh"][a0:b0],
                    tk_dn,
                    tn_dn,
                    grp["k_d"],
                )
                u_gu = wgu.reshape(b0 - a0, -1).to(torch_mod.int64) & 0xFFFF
                u_dn = wdn.reshape(b0 - a0, -1).to(torch_mod.int64) & 0xFFFF
                c_gu0 = u_gu.sum(1).cpu().numpy()
                c_gu1 = (u_gu * w_gu_ck).sum(1).cpu().numpy()
                c_dn0 = u_dn.sum(1).cpu().numpy()
                c_dn1 = (u_dn * w_dn_ck).sum(1).cpu().numpy()
                sel = exs[a0:b0]
                if not (
                    np.array_equal(c_gu0, ref_gu[sel, 0]) and np.array_equal(c_gu1, ref_gu[sel, 1])
                ):
                    raise AssertionError(
                        f"GPU gate_up 0-ULP checksum mismatch on experts {sel.tolist()}"
                    )
                if not (
                    np.array_equal(c_dn0, ref_dn[sel, 0]) and np.array_equal(c_dn1, ref_dn[sel, 1])
                ):
                    raise AssertionError(
                        f"GPU down 0-ULP checksum mismatch on experts {sel.tolist()}"
                    )
                del wg, wu, wgu, wdn, u_gu, u_dn


def pack_layer_experts_stage_a(
    layer_idx: int,
    wave1_dir: Path,
    arm: str,
    stage_a_dir: Path,
    cfg: dict[str, Any],
    torch_mod: Any | None = None,
    device: Any | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Pack one layer's `codes_L{l:02d}.npz` -> resumable ragged STQ safetensors + `perm_L{l:02d}.json`."""
    validate_safe_component(arm, "arm")
    d_hid = int(cfg["hidden_size"])
    d_inter = int(cfg["moe_intermediate_size"])
    n_exp = int(cfg["num_experts"])
    tk_gu, tn_gu = d_hid // TILE, d_inter // TILE
    tk_dn, tn_dn = d_inter // TILE, d_hid // TILE

    eff_read_roots = tuple(allowed_read_roots) or (Path(wave1_dir).resolve(strict=False),)
    codes_p = check_read_path(
        Path(wave1_dir) / "arms" / arm / "codes" / f"codes_L{layer_idx:02d}.npz",
        eff_read_roots,
        f"codes_L{layer_idx:02d}.npz",
    )
    mark_p = check_read_path(
        Path(wave1_dir) / "arms" / arm / "marks" / f"done_L{layer_idx:02d}.json",
        eff_read_roots,
        f"done_L{layer_idx:02d}.json",
    )
    if not codes_p.is_file():
        raise FileNotFoundError(f"missing Wave-1 codes: {codes_p}")
    if not mark_p.is_file():
        raise FileNotFoundError(f"missing Wave-1 marker: {mark_p}")

    marker = json.loads(mark_p.read_text(encoding="utf-8"))
    if not marker.get("decode_roundtrip_0ulp", False):
        raise ValueError(f"Wave-1 marker {mark_p} does not certify decode_roundtrip_0ulp=true")
    if (
        "checksums" not in marker
        or "gu" not in marker["checksums"]
        or "dn" not in marker["checksums"]
    ):
        raise ValueError(f"Wave-1 marker {mark_p} missing gu/dn checksums")

    sa_dir = export._check_write_roots(Path(stage_a_dir), allowed_write_roots)
    out_st = sa_dir / f"experts_L{layer_idx:02d}.safetensors"
    out_perm = sa_dir / f"perm_L{layer_idx:02d}.json"
    bind_p = sa_dir / f".resume_stage_a_L{layer_idx:02d}.json"
    src_mark_sha = file_sha256(mark_p)
    src_codes_sha = file_sha256(codes_p)
    sa_codec_sig = hashlib.sha256(
        json.dumps(
            {
                "arm": arm,
                "layer": int(layer_idx),
                "marker_sha256": src_mark_sha,
                "codes_sha256": src_codes_sha,
                "geometry": [d_hid, d_inter, n_exp, TILE, TRELLIS_W15_DIGEST],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:20]
    if out_st.is_file() and out_perm.is_file() and bind_p.is_file():
        try:
            prev = json.loads(out_perm.read_text(encoding="utf-8"))
            bind = json.loads(bind_p.read_text(encoding="utf-8"))
            if (
                prev.get("arm") == arm
                and prev.get("marker_sha256") == src_mark_sha
                and prev.get("verified_0ulp")
                and bind.get("codec_sig") == sa_codec_sig
                and file_sha256(out_st) == bind.get("out_safetensors_sha256")
                and file_sha256(out_perm) == bind.get("out_perm_sha256")
            ):
                return prev
        except Exception:
            pass
    bind_p.unlink(missing_ok=True)

    with np.load(codes_p, allow_pickle=False) as cz:
        groups, perm = seq.load_wave1_groups_sorted(cz, n_exp=n_exp)

    if torch_mod is not None and device is not None:
        _verify_layer_expert_checksums_torch(
            groups, marker["checksums"], n_exp, d_hid, d_inter, torch_mod, device
        )
    else:
        _verify_layer_expert_checksums_cpu(groups, marker["checksums"], n_exp, d_hid, d_inter)

    pfx = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp."
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    group_summary: list[dict[str, Any]] = []
    for gi, grp in enumerate(groups):
        nw_gu = NW_BY_K[grp["k_gu"]]
        nw_dn = NW_BY_K[grp["k_d"]]
        eg = int(grp["experts"].size)
        for nm, pname, tk, tn, nw in (
            ("g", "gate_proj", tk_gu, tn_gu, nw_gu),
            ("u", "up_proj", tk_gu, tn_gu, nw_gu),
            ("d", "down_proj", tk_dn, tn_dn, nw_dn),
        ):
            tr_u16 = seq.words_u32_to_trellis_u16(grp[f"{nm}_words"], tk, tn, nw)
            suh_f16 = np.ascontiguousarray(grp[f"{nm}_suh"], dtype="<f2")
            svh_f16 = np.ascontiguousarray(grp[f"{nm}_svh"], dtype="<f2")
            if not (
                np.isfinite(suh_f16.astype(np.float32)).all()
                and np.isfinite(svh_f16.astype(np.float32)).all()
            ):
                raise FloatingPointError(f"L{layer_idx:02d} g{gi} {pname} non-finite suh/svh")
            gbase = f"{pfx}{pname}.g{gi}"
            tensors[f"{gbase}.trellis"] = tensor_entry(tr_u16, "U16")
            tensors[f"{gbase}.suh"] = tensor_entry(suh_f16, "F16")
            tensors[f"{gbase}.svh"] = tensor_entry(svh_f16, "F16")
        group_summary.append(
            {
                "g": gi,
                "count": eg,
                "k_gu": grp["k_gu"],
                "k_d": grp["k_d"],
                "rate_gu": nw_gu,
                "rate_d": nw_dn,
            }
        )

    sz = write_safetensors_atomic(out_st, tensors, allowed_write_roots=allowed_write_roots)
    rec = {
        "layer": int(layer_idx),
        "arm": arm,
        "marker_sha256": src_mark_sha,
        "codes_path": str(codes_p),
        "safetensors_file": out_st.name,
        "safetensors_bytes": int(sz),
        "n_groups": len(groups),
        "groups": group_summary,
        "perm": perm.tolist(),
        "perm_sha256": _perm_sha256(perm),
        "verified_0ulp": True,
    }
    atomic_write_json(out_perm, rec, allowed_write_roots=allowed_write_roots)
    atomic_write_json(
        bind_p,
        {
            "codec_sig": sa_codec_sig,
            "codes_sha256": src_codes_sha,
            "marker_sha256": src_mark_sha,
            "out_safetensors_sha256": file_sha256(out_st),
            "out_perm_sha256": file_sha256(out_perm),
        },
        allowed_write_roots=allowed_write_roots,
    )
    return rec


def run_stage_a_experts(
    wave1_dir: Path,
    expert_arm: str,
    stage_a_dir: Path,
    cfg: dict[str, Any],
    loost_layers: tuple[int, ...] = (),
    loost_arm: str | None = None,
    torch_mod: Any | None = None,
    device: Any | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Stage A driver across all `num_hidden_layers` with optional `loost_layers` override."""
    validate_safe_component(expert_arm, "expert_arm")
    if loost_arm is not None:
        validate_safe_component(loost_arm, "loost_arm")
    sa_dir = export._check_write_roots(Path(stage_a_dir), allowed_write_roots)
    w1_dir = check_read_path(check_not_tmp(wave1_dir), allowed_read_roots, "wave1_dir")
    if not w1_dir.is_dir():
        raise FileNotFoundError(f"wave1_dir not found: {w1_dir}")
    sa_dir.mkdir(parents=True, exist_ok=True)
    n_layers = int(cfg["num_hidden_layers"])
    loost_set = {int(x) for x in loost_layers}
    if loost_set and not loost_arm:
        raise ValueError("loost_layers requires loost_arm")
    t0 = time.perf_counter()
    per_layer: dict[str, Any] = {}
    for l_idx in range(n_layers):
        use_arm = loost_arm if (l_idx in loost_set and loost_arm) else expert_arm
        rec = pack_layer_experts_stage_a(
            l_idx,
            Path(wave1_dir),
            use_arm,
            sa_dir,
            cfg,
            torch_mod=torch_mod,
            device=device,
            allowed_read_roots=allowed_read_roots,
            allowed_write_roots=allowed_write_roots,
        )
        per_layer[f"L{l_idx:02d}"] = {
            "arm": rec["arm"],
            "n_groups": rec["n_groups"],
            "safetensors_bytes": rec["safetensors_bytes"],
            "verified_0ulp": rec["verified_0ulp"],
        }
    out = {
        "stage": "A",
        "expert_arm": expert_arm,
        "loost_layers": sorted(loost_set),
        "loost_arm": loost_arm,
        "n_layers": n_layers,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_layer": per_layer,
    }
    atomic_write_json(sa_dir / "stage_a_summary.json", out, allowed_write_roots=allowed_write_roots)
    return out
