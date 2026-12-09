"""Layer packing/checksum helpers, cross-layer staging, and extracted `run_experts` stage helpers."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, experts, kernels, mckp, seq
from erallm_quant.config import (
    AllocationEnvelopeConfig,
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    check_write_path_strict,
)

from .env_lock import _atomic_savez, _atomic_write_json, _sha256_file

POOL_FORMAT = "wave3_env_pool_v1"


def _normalize_layers_arg(layers: Sequence[int] | str | None, n_layers: int) -> list[int] | None:
    n_l = mckp._require_strict_int(n_layers, "n_layers", min_val=1)
    if layers is None:
        return None
    if isinstance(layers, str):
        return mckp.parse_layers(layers, n_l)
    out = sorted({mckp._require_strict_int(x, "layers", min_val=0) for x in layers})
    if not out or any(not (0 <= x < n_l) for x in out):
        raise ValueError(f"layers {layers!r}: empty or out of range [0, {n_l})")
    return out


def _codes_match_mark_checksums(
    codes_p: Path,
    rec: dict[str, Any],
    dev: Any,
    *,
    n_exp: int,
    g_dims: tuple[int, int],
    d_dims: tuple[int, int],
) -> bool:
    ck = rec.get("checksums") or {}
    if "gu" not in ck or "dn" not in ck:
        return False
    try:
        with np.load(codes_p, allow_pickle=False) as cz:
            gu_dec, dn_dec = experts.decode_wave1_codes_to_u16(
                cz, dev, e_chunk=32, n_exp=n_exp, g_dims=g_dims, d_dims=d_dims
            )
        ok = np.array_equal(
            experts.expert_checksums(gu_dec), np.asarray(ck["gu"], dtype=np.int64)
        ) and np.array_equal(experts.expert_checksums(dn_dec), np.asarray(ck["dn"], dtype=np.int64))
        del gu_dec, dn_dec
        return bool(ok)
    except Exception:
        return False


def _pack_verify_save_wave3_layer(
    out_dir: Path,
    arm: str,
    l_idx: int,
    choice_pairs: list[tuple[int, int]],
    target_units: int,
    words_store: dict[tuple[str, int], np.ndarray],
    suh_store: dict[tuple[str, int], np.ndarray],
    svh_store: dict[tuple[str, int], np.ndarray],
    gu_ref_by_k: dict[int, np.ndarray] | None,
    dn_ref_by_k: dict[int, np.ndarray] | None,
    dev: Any,
    extra_meta: dict[str, Any],
    *,
    d_hid: int,
    d_inter: int,
    max_groups: int = mckp.MAX_GROUPS_PER_LAYER,
    ref_checksums: tuple[np.ndarray, np.ndarray] | None = None,
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Pack expert codes into exact production `codes_L{l:02d}.npz` + `marks/done_L{l:02d}.json`
    with 0-ULP decode checksum verification and exclusive-temp atomic publish."""
    tp = time.perf_counter()
    used_units = sum(2 * int(kg) + int(kd) for kg, kd in choice_pairs)
    if used_units != int(target_units):
        raise AssertionError(f"{arm} L{l_idx:02d}: used_units={used_units} != {target_units}")

    n_exp = len(choice_pairs)
    if ref_checksums is not None:
        ck_gu_ref = np.asarray(ref_checksums[0], dtype=np.int64)
        ck_dn_ref = np.asarray(ref_checksums[1], dtype=np.int64)
        if ck_gu_ref.shape != (n_exp, 2) or ck_dn_ref.shape != (n_exp, 2):
            raise AssertionError(
                f"{arm} L{l_idx:02d}: ref_checksums shape {ck_gu_ref.shape}/{ck_dn_ref.shape} != ({n_exp}, 2)"
            )
    else:
        assert gu_ref_by_k is not None and dn_ref_by_k is not None
        win_gu = np.empty((n_exp, 2 * d_inter, d_hid), dtype=np.uint16)
        win_dn = np.empty((n_exp, d_hid, d_inter), dtype=np.uint16)
        for e, (k_gu, k_d) in enumerate(choice_pairs):
            win_gu[e] = gu_ref_by_k[k_gu][e]
            win_dn[e] = dn_ref_by_k[k_d][e]
        ck_gu_ref = experts.expert_checksums(win_gu, device=dev)
        ck_dn_ref = experts.expert_checksums(win_dn, device=dev)
        del win_gu, win_dn

    pack_dict, group_hist = experts.pack_layer_codes_dict_q4(
        choice_pairs, words_store, suh_store, svh_store, n_exp=n_exp
    )
    if len(group_hist) > int(max_groups):
        raise AssertionError(f"{arm} L{l_idx:02d}: n_groups={len(group_hist)} > cap {max_groups}")

    cp = check_write_path_strict(
        out_dir / "arms" / arm / "codes" / f"codes_L{l_idx:02d}.npz",
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name=f"codes_L{l_idx:02d}.npz",
    )
    mp = check_write_path_strict(
        out_dir / "arms" / arm / "marks" / f"done_L{l_idx:02d}.json",
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name=f"done_L{l_idx:02d}.json",
    )
    cp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{cp.name}.", suffix=".part.npz", dir=str(cp.parent))
    tmp_cp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **pack_dict)
            fh.flush()
            os.fsync(fh.fileno())
        del pack_dict

        with np.load(tmp_cp, allow_pickle=False) as cz:
            gu_dec, dn_dec = experts.decode_wave1_codes_to_u16(
                cz, dev, e_chunk=32, n_exp=n_exp, g_dims=(d_hid, d_inter), d_dims=(d_inter, d_hid)
            )
        ck_gu_dec = experts.expert_checksums(gu_dec)
        ck_dn_dec = experts.expert_checksums(dn_dec)
        del gu_dec, dn_dec
        if not (np.array_equal(ck_gu_dec, ck_gu_ref) and np.array_equal(ck_dn_dec, ck_dn_ref)):
            raise AssertionError(
                f"{arm} L{l_idx:02d}: 0-ULP decode checksum mismatch on {tmp_cp} (not published)"
            )
        codes_sha = _sha256_file(tmp_cp)
        bind_p = mp.parent / f".resume_binding_L{l_idx:02d}.json"
        if mp.exists():
            mp.unlink()
        if bind_p.exists():
            bind_p.unlink()
        os.replace(tmp_cp, cp)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_cp.unlink(missing_ok=True)
        raise

    unit_trellis_bytes = (d_hid * d_inter) // 8
    layer_scale_bytes = n_exp * 3 * (d_hid + d_inter) * 2
    rec: dict[str, Any] = {
        "arm": arm,
        "layer": int(l_idx),
        "used_units": int(used_units),
        "trellis_bytes": int(used_units * unit_trellis_bytes),
        "scale_bytes": int(layer_scale_bytes),
        "code_bpw": round(used_units / (3.0 * n_exp), 6),
        "n_groups": len(group_hist),
        "rate_groups_ok": True,
        "group_hist": group_hist,
        "codes_file": cp.name,
        "codes_sha256": codes_sha,
        "decode_roundtrip_0ulp": True,
        "pack_verify_sec": round(time.perf_counter() - tp, 2),
        "checksums": {"gu": ck_gu_dec.tolist(), "dn": ck_dn_dec.tolist()},
        **extra_meta,
    }
    _atomic_write_json(
        mp,
        rec,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
    )
    return rec


def _save_cross_layer_stage(
    stage_path: Path,
    *,
    words_l: dict[tuple[str, int], np.ndarray],
    suh_store: dict[tuple[str, int], np.ndarray],
    svh_store: dict[tuple[str, int], np.ndarray],
    ck_gu_by_k: dict[int, np.ndarray],
    ck_dn_by_k: dict[int, np.ndarray],
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> None:
    arrs: dict[str, np.ndarray] = {}
    for (nm, k), v in words_l.items():
        arrs[f"w__{nm}__{k}"] = v
    for (nm, k), v in suh_store.items():
        arrs[f"su__{nm}__{k}"] = v
    for (nm, k), v in svh_store.items():
        arrs[f"sv__{nm}__{k}"] = v
    for k, v in ck_gu_by_k.items():
        arrs[f"ck_gu__{k}"] = np.asarray(v, dtype=np.int64)
    for k, v in ck_dn_by_k.items():
        arrs[f"ck_dn__{k}"] = np.asarray(v, dtype=np.int64)
    _atomic_savez(
        stage_path,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        **arrs,
    )


def _load_cross_layer_stage(
    stage_path: Path,
    rates_gu: tuple[int, ...],
    rates_dn: tuple[int, ...],
) -> tuple[
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    words_l: dict[tuple[str, int], np.ndarray] = {}
    suh_store: dict[tuple[str, int], np.ndarray] = {}
    svh_store: dict[tuple[str, int], np.ndarray] = {}
    ck_gu_by_k: dict[int, np.ndarray] = {}
    ck_dn_by_k: dict[int, np.ndarray] = {}
    with np.load(stage_path, allow_pickle=False) as sz:
        for nm, rates in (("g", rates_gu), ("u", rates_gu), ("d", rates_dn)):
            for k in rates:
                words_l[(nm, k)] = np.array(sz[f"w__{nm}__{k}"], copy=True)
                suh_store[(nm, k)] = np.array(sz[f"su__{nm}__{k}"], copy=True)
                svh_store[(nm, k)] = np.array(sz[f"sv__{nm}__{k}"], copy=True)
        for k in rates_gu:
            ck_gu_by_k[k] = np.array(sz[f"ck_gu__{k}"], dtype=np.int64, copy=True)
        for k in rates_dn:
            ck_dn_by_k[k] = np.array(sz[f"ck_dn__{k}"], dtype=np.int64, copy=True)
    return words_l, suh_store, svh_store, ck_gu_by_k, ck_dn_by_k


def _build_allocation_specs(
    cfg: RecipeConfig,
) -> tuple[mckp.CostSpec, mckp.EnvelopeSpec | str | None, mckp.CrossLayerSpec | None]:
    c = cfg.allocation.cost
    cost_spec = mckp.CostSpec(
        cost_mode=c.cost_mode,
        gamma=float(c.gamma),
        lam_rob=float(c.lam_rob),
        pen2=float(c.pen2),
        n_floor=float(c.n_floor),
        winsor_q=(float(c.winsor_q) if c.winsor_q is not None else None),
        lam_ood=float(cfg.experts.lam_ood),
    )
    env_cfg = cfg.allocation.envelope
    env_spec: mckp.EnvelopeSpec | str | None
    if isinstance(env_cfg, AllocationEnvelopeConfig):
        env_spec = mckp.EnvelopeSpec(
            pool_u_range=env_cfg.pool_u_range,
            units_run=env_cfg.units_run,
            lam_ood=float(env_cfg.lam_ood),
            max_groups=int(cfg.experts.max_groups),
        )
    elif env_cfg == "none":
        env_spec = "none"
    else:
        env_spec = None

    cl_cfg = cfg.allocation.cross_layer
    cl_spec: mckp.CrossLayerSpec | None = None
    if cl_cfg is not None:
        cl_spec = mckp.CrossLayerSpec(
            kind=cl_cfg.kind,
            fisher_summary_json=Path(cl_cfg.fisher_summary_json),
            u_ref=int(cl_cfg.u_ref),
            total_units=cl_cfg.total_units,
            u_step=int(cl_cfg.u_step),
            headroom_frac=float(cl_cfg.headroom_frac),
            curv_transform=cl_cfg.curv_transform,
            u_min=cl_cfg.u_min,
            u_max=cl_cfg.u_max,
            max_layer_2b_share=cl_cfg.max_layer_2b_share,
        )
    return cost_spec, env_spec, cl_spec


def _resolve_pass1_units(
    cfg: RecipeConfig,
    pairs: tuple[tuple[int, int], ...],
    n_layers: int,
    allowed_r: tuple[str, ...],
) -> list[int]:
    """Resolve pass-1 per-layer units from `cfg.experts` (drives in-run orig allocation & sequential propagation)."""
    if cfg.experts.units_by_layer_json is not None:
        ubl_p = check_read_path(
            check_not_tmp(cfg.experts.units_by_layer_json), allowed_r, "experts.units_by_layer_json"
        )
        ubl_obj = json.loads(ubl_p.read_text(encoding="utf-8"))
        if not isinstance(ubl_obj, dict) or not isinstance(ubl_obj.get("units_by_layer"), list):
            raise ValueError(
                f"units_by_layer_json {ubl_p} must be a JSON object with a 'units_by_layer' list"
            )
        if "pairs" in ubl_obj:
            raw_pairs = ubl_obj["pairs"]
            if not isinstance(raw_pairs, list):
                raise ValueError(f"units_by_layer_json {ubl_p}: 'pairs' must be a list")
            plan_pairs_list: list[tuple[int, int]] = []
            for i, row in enumerate(raw_pairs):
                if not isinstance(row, (list, tuple)) or len(row) != 2:
                    raise ValueError(
                        f"units_by_layer_json {ubl_p}: pairs[{i}] must be a 2-element list, got {row!r}"
                    )
                plan_pairs_list.append(
                    (
                        mckp._require_strict_int(
                            row[0], f"units_by_layer_json.pairs[{i}][0]", min_val=0
                        ),
                        mckp._require_strict_int(
                            row[1], f"units_by_layer_json.pairs[{i}][1]", min_val=0
                        ),
                    )
                )
            plan_pairs = tuple(plan_pairs_list)
            if set(plan_pairs) != set(pairs):
                raise ValueError(
                    f"units_by_layer_json pair grid {list(plan_pairs)} does not match "
                    f"pair_grid={cfg.experts.pair_grid} ({list(pairs)})"
                )
        pass1_units_by_layer = [
            mckp._require_strict_int(x, f"units_by_layer[{i}]", min_val=0)
            for i, x in enumerate(ubl_obj["units_by_layer"])
        ]
    elif cfg.experts.units_by_layer is not None:
        pass1_units_by_layer = [
            mckp._require_strict_int(x, f"experts.units_by_layer[{i}]", min_val=0)
            for i, x in enumerate(cfg.experts.units_by_layer)
        ]
    else:
        assert cfg.experts.units_per_layer is not None
        pass1_units_by_layer = [
            mckp._require_strict_int(
                cfg.experts.units_per_layer, "experts.units_per_layer", min_val=0
            )
        ] * n_layers
    if len(pass1_units_by_layer) < n_layers:
        raise ValueError(f"units_by_layer len {len(pass1_units_by_layer)} < n_layers={n_layers}")
    return pass1_units_by_layer[:n_layers]


def _init_bf16_capture_state(
    bf_r: Any,
    model_cfg: dict[str, Any],
    seqs_ordered: np.ndarray,
    ple_ids: Sequence[Any],
    hc: int,
    d_hid: int,
    *,
    use_state_mmap: bool,
    mmap_dir: Path | None,
    cand_root: str,
    allowed_w: tuple[str, ...],
    forbidden: Iterable[str | Path],
) -> tuple[Any, Any]:
    """Initialize BF16 PLE embeddings (`ple_bf_u16`) and initial hidden state (`h_bf`) in RAM or exclusive memmap."""
    n_cal_seq, n_cal_len = int(seqs_ordered.shape[0]), int(seqs_ordered.shape[1])
    ple_bf_u16: Any = None
    if ple_ids:
        ext = capture.StreamingPleExtractor(bf_r, model_cfg, verify_constants=False)
        req = ext.row_indices(seqs_ordered)
        uidx, urows = ext.gather_unique_rows(np.unique(req.ravel()))
        bf_ple = capture.CompactPleCache(
            uidx,
            urows,
            {
                "layer_multipliers": ext.layer_multipliers,
                "ngram_heads_vocab_sizes": ext.head_vocab_sizes,
                "ngram_heads_offsets": ext.head_offsets,
                "eos_token_id": ext.eos_token_id,
                "ngram_size": ext.ngram_size,
                "heads_per_ngram": ext.heads_per_ngram,
            },
        )
        del ext, req, uidx, urows
        ple_dim_bf = mckp._require_strict_int(
            model_cfg["ple_embed_dim"], "model_cfg.ple_embed_dim", min_val=1
        )
        if use_state_mmap and mmap_dir is not None:
            ple_bf_u16 = seq.create_exclusive_memmap(
                mmap_dir,
                "ple_bf.mmap",
                dtype=np.uint16,
                shape=(n_cal_seq, n_cal_len, ple_dim_bf),
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
            )
            for c0 in range(0, n_cal_seq, 128):
                c1 = min(c0 + 128, n_cal_seq)
                ple_bf_u16[c0:c1] = bf_ple.gather_embeddings_u16(seqs_ordered[c0:c1])
            ple_bf_u16.flush()
        else:
            ple_bf_u16 = bf_ple.gather_embeddings_u16(seqs_ordered)
        del bf_ple

    if use_state_mmap and mmap_dir is not None:
        h_bf: Any = seq.create_exclusive_memmap(
            mmap_dir,
            "h_bf.mmap",
            dtype=np.uint16,
            shape=(n_cal_seq, n_cal_len, hc * d_hid),
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
    else:
        h_bf = np.empty((n_cal_seq, n_cal_len, hc * d_hid), dtype=np.uint16)
    for c0 in range(0, n_cal_seq, 64):
        c1 = min(c0 + 64, n_cal_seq)
        h_bf[c0:c1] = capture.embed_bf16_tokens(bf_r, seqs_ordered[c0:c1], hc_count=hc)
    if use_state_mmap:
        h_bf.flush()
    gc.collect()
    return ple_bf_u16, h_bf


def _try_resume_expert_layer(
    l_idx: int,
    *,
    run_pass2_cross_layer: bool,
    quant_this: bool,
    force: bool,
    mark_p: Path,
    binding_p: Path,
    codes_p: Path,
    costs_p: Path,
    units_by_layer: list[int] | None,
    layer_resume_fp: str,
    strict_resume_fp: str,
    bf16_source_sig: str,
    bf16_content_sig: str,
    ood_per_dom: int,
    max_groups: int,
    pool_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate digest-bound resume mark + binding + codes/costs hashes for one expert layer."""
    resumed_rec: dict[str, Any] | None = None
    resumed_costs_sha: str | None = None
    if (
        (not run_pass2_cross_layer)
        and mark_p.is_file()
        and binding_p.is_file()
        and codes_p.is_file()
        and costs_p.is_file()
        and not (force and quant_this)
    ):
        assert units_by_layer is not None
        try:
            cand_rec = json.loads(mark_p.read_text(encoding="utf-8"))
            bind_rec = json.loads(binding_p.read_text(encoding="utf-8"))
            if (
                cand_rec.get("resume_fingerprint") == layer_resume_fp
                and type(cand_rec.get("used_units")) is int
                and cand_rec.get("used_units") == int(units_by_layer[l_idx])
                and cand_rec.get("decode_roundtrip_0ulp") is True
                and bind_rec.get("resume_fingerprint") == layer_resume_fp
                and bind_rec.get("strict_resume_fingerprint") == strict_resume_fp
                and bind_rec.get("bf16_source_sig") == bf16_source_sig
                and bind_rec.get("bf16_content_sig") == bf16_content_sig
                and type(bind_rec.get("ood_per_dom")) is int
                and bind_rec.get("ood_per_dom") == int(ood_per_dom)
                and type(bind_rec.get("max_groups")) is int
                and bind_rec.get("max_groups") == int(max_groups)
                and type(bind_rec.get("used_units")) is int
                and bind_rec.get("used_units") == int(units_by_layer[l_idx])
                and isinstance(bind_rec.get("costs_sha256"), str)
            ):
                actual_codes_sha = _sha256_file(codes_p)
                actual_costs_sha = _sha256_file(costs_p)
                codes_ok = (
                    cand_rec.get("codes_sha256") is None
                    or actual_codes_sha == cand_rec["codes_sha256"]
                ) and actual_codes_sha == bind_rec.get("codes_sha256")
                if codes_ok and actual_costs_sha == bind_rec["costs_sha256"]:
                    pool_ok = True
                    if pool_dir is not None:
                        p_json = pool_dir / f"pool_L{l_idx:02d}.json"
                        p_npz = pool_dir / f"pool_L{l_idx:02d}.npz"
                        if not (p_json.is_file() and p_npz.is_file()):
                            pool_ok = False
                        else:
                            prec = json.loads(p_json.read_text(encoding="utf-8"))
                            pool_ok = (
                                prec.get("format") == POOL_FORMAT
                                and prec.get("pool_file") == p_npz.name
                                and prec.get("costs_sha256") == actual_costs_sha
                                and prec.get("pool_sha256") == _sha256_file(p_npz)
                            )
                    if pool_ok:
                        resumed_rec = cand_rec
                        resumed_costs_sha = actual_costs_sha
        except Exception:
            resumed_rec = None
            resumed_costs_sha = None
    return resumed_rec, resumed_costs_sha


def _run_cross_layer_pass2(
    *,
    cl_spec: mckp.CrossLayerSpec,
    stage_dir: Path,
    costs_dir: Path,
    arm_dir: Path,
    out_p: Path,
    eff_arm: str,
    n_layers: int,
    alloc_grid: str,
    cost_spec: mckp.CostSpec,
    env_spec: mckp.EnvelopeSpec | str | None,
    rates_gu: tuple[int, ...],
    rates_dn: tuple[int, ...],
    staged_meta: dict[int, dict[str, Any]],
    e_cfg: Any,
    use_seq_q: bool,
    d_hid: int,
    d_inter: int,
    dev: Any,
    bf16_source_sig: str,
    bf16_content_sig: str,
    ood_per_dom: int,
    cand_root: str,
    allowed_r: tuple[str, ...],
    allowed_w: tuple[str, ...],
    forbidden: Iterable[str | Path],
    layer_summaries: dict[str, Any],
) -> tuple[list[int], dict[str, Any]]:
    """Cross-layer QE-02b Pass 2: solve global DP over all mckp_costs and pack verified codes."""
    cl_read_roots = (
        (*allowed_r, str(costs_dir))
        if allowed_r
        else (str(costs_dir), str(cl_spec.fisher_summary_json))
    )
    cl_plan = mckp.allocate_cross_layer_qe02b(
        costs_dir,
        n_layers,
        alloc_grid,
        cl_spec,
        cost=cost_spec,
        envelope=env_spec,
        max_groups=int(e_cfg.max_groups),
        allowed_read_roots=cl_read_roots,
    )
    units_by_layer = list(cl_plan.units_by_layer)
    cross_layer_summary = dict(cl_plan.summary)
    for l_idx in range(n_layers):
        lp, costs_sha = cl_plan.layers[l_idx]
        st_path = stage_dir / f"stage_L{l_idx:02d}.npz"
        words_l, suh_store, svh_store, ck_gu_by_k, ck_dn_by_k = _load_cross_layer_stage(
            st_path, rates_gu, rates_dn
        )
        ck_gu_ref = np.stack([ck_gu_by_k[kg][e] for e, (kg, _) in enumerate(lp.choices)], axis=0)
        ck_dn_ref = np.stack([ck_dn_by_k[kd][e] for e, (_, kd) in enumerate(lp.choices)], axis=0)
        smeta = staged_meta[l_idx]
        rec = _pack_verify_save_wave3_layer(
            out_p,
            eff_arm,
            l_idx,
            lp.choices,
            int(units_by_layer[l_idx]),
            words_l,
            suh_store,
            svh_store,
            None,
            None,
            dev,
            extra_meta={
                "resume_fingerprint": smeta["resume_fingerprint"],
                "opt_mckp_cost": round(float(lp.opt_cost), 6),
                "sequential_quant_path": bool(use_seq_q),
                "wave3_diag": smeta["wave3_diag"],
                "allocation_cost_mode": cost_spec.cost_mode,
                "allocation_masked_entries": int(lp.masked_entries),
                "allocation_cross_layer_kind": cl_spec.kind,
            },
            d_hid=d_hid,
            d_inter=d_inter,
            max_groups=int(e_cfg.max_groups),
            ref_checksums=(ck_gu_ref, ck_dn_ref),
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        _atomic_write_json(
            arm_dir / "marks" / f".resume_binding_L{l_idx:02d}.json",
            {
                "resume_fingerprint": smeta["resume_fingerprint"],
                "strict_resume_fingerprint": smeta["strict_resume_fingerprint"],
                "bf16_source_sig": bf16_source_sig,
                "bf16_content_sig": bf16_content_sig,
                "ood_per_dom": int(ood_per_dom),
                "max_groups": int(e_cfg.max_groups),
                "used_units": int(rec["used_units"]),
                "codes_sha256": str(rec["codes_sha256"]),
                "costs_sha256": str(costs_sha),
            },
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        st_path.unlink(missing_ok=True)
        layer_summaries[f"L{l_idx:02d}"] = {
            "resumed": False,
            "used_units": rec["used_units"],
            "n_groups": int(lp.n_groups),
            "opt_mckp_cost": round(float(lp.opt_cost), 6),
            "codes_sha256": str(rec["codes_sha256"]),
            "resume_fingerprint": smeta["resume_fingerprint"],
            "costs_sha256": costs_sha,
        }
        del words_l, suh_store, svh_store, ck_gu_by_k, ck_dn_by_k
    return units_by_layer, cross_layer_summary


def _write_experts_summary(
    *,
    arm_dir: Path,
    eff_arm: str,
    e_cfg: Any,
    alloc_grid: str,
    cal_audit: dict[str, Any],
    bf16_source_sig: str,
    use_seq_q: bool,
    seq_base_sig: str | None,
    ov_stage_b: Path | None,
    sb_l_shas: list[str],
    impl: str,
    sel_layers: list[int] | None,
    units_by_layer: list[int],
    layer_summaries: dict[str, Any],
    cross_layer_summary: dict[str, Any] | None,
    t0: float,
    be_before: dict[str, int],
    stop_after: str | None,
    cand_root: str,
    allowed_w: Iterable[str | Path],
    forbidden: Iterable[str | Path],
    pool_dir: Path | None = None,
) -> dict[str, Any]:
    seq_stage_b_sig = (
        hashlib.sha256(":".join(sb_l_shas).encode()).hexdigest()[:20]
        if (use_seq_q and ov_stage_b is not None and sb_l_shas)
        else None
    )
    summary_pair_grid = str(e_cfg.pair_grid) if stop_after == "pass1" else str(alloc_grid)
    summary: dict[str, Any] = {
        "mode": "quant-experts",
        "arm_name": eff_arm,
        "pair_grid": summary_pair_grid,
        "calib_seqs_total": int(cal_audit["total_seqs"]),
        "calib_digest": cal_audit.get("domain_ordered_calib_digest"),
        "bf16_source_sig": bf16_source_sig,
        "h_in_mode": e_cfg.h_in_mode,
        "yaqa_fisher": bool(e_cfg.yaqa_fisher),
        "safe_yaqa": bool(e_cfg.safe_yaqa),
        "cs_svh": bool(e_cfg.cs_svh),
        "cs_mode": str(e_cfg.cs_mode),
        "polish_scales": bool(e_cfg.polish_scales),
        "chain_quant_gu_to_dn": bool(e_cfg.chain_quant_gu),
        "sequential_quant_path": bool(use_seq_q),
        "seq_base_sig": seq_base_sig,
        "seq_stage_b_sig": seq_stage_b_sig,
        "comp_alpha_max": float(e_cfg.comp_alpha_max),
        "impl": impl,
        "selected_layers": sel_layers,
        "pool_dir": str(pool_dir) if pool_dir is not None else None,
        "total_units": int(sum(units_by_layer)),
        "layers": layer_summaries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tf32": False,
    }
    if summary_pair_grid != str(e_cfg.pair_grid):
        summary["experts_pair_grid"] = str(e_cfg.pair_grid)
    if cross_layer_summary is not None:
        summary["cross_layer"] = cross_layer_summary

    sname = (
        "quant_experts_summary.json"
        if sel_layers is None
        else ("quant_experts_summary_L" + "_".join(f"{x:02d}" for x in sel_layers)[:120] + ".json")
    )
    _atomic_write_json(
        arm_dir / sname,
        summary,
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
    )
    backends = kernels.backend_usage_delta(be_before)
    out_rep: dict[str, Any] = {**summary, "backends": backends}
    if stop_after is not None:
        out_rep["stop_after"] = stop_after
    return out_rep
