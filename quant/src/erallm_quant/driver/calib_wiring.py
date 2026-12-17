"""Calibration bundle adapters wiring `calib_bundle.validate_calib_bundle` into expert/dense drivers.

Row-order contract:
Calibration bundle token arrays `[n_seqs, window_len]` are partitioned contiguously in
`sorted(domain_mixture.keys())` order (matching `CalibBundleMetadata.domain_mixture`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant.calib_bundle import validate_calib_bundle
from erallm_quant.config import RecipeConfig


def _slice_domain_mixture(
    domain_mixture: tuple[tuple[str, int], ...], n_select: int
) -> dict[str, int]:
    """Compute exact per-domain sequence counts covered by prefix `[0, n_select)` in sorted domain order."""
    rem = int(n_select)
    out: dict[str, int] = {}
    for dom, cnt in domain_mixture:
        if rem <= 0:
            break
        take = min(int(cnt), rem)
        if take > 0:
            out[dom] = take
            rem -= take
    return out


def load_expert_calib_bundle(
    cfg: RecipeConfig,
    pub_npz: Path | None,
    allowed_read_roots: Iterable[str | Path],
) -> tuple[np.ndarray, dict[str, tuple[int, int]], dict[str, Any]] | None:
    """Validate `cfg.calib.expert_calib_bundle` with mandatory 16-gram audit and build driver tuple."""
    bpath = cfg.calib.expert_calib_bundle
    if bpath is None:
        return None
    if pub_npz is None:
        raise ValueError(
            "calib.expert_calib_bundle requires calib.public_kld_npz for 16-gram decontamination audit"
        )
    meta, ids = validate_calib_bundle(
        bpath, eval_exclusion_paths=(pub_npz,), allowed_read_roots=allowed_read_roots
    )
    req_seqs = int(cfg.calib.expert_calib_seqs)
    if req_seqs != -1 and req_seqs != meta.n_seqs:
        raise ValueError(
            f"calib.expert_calib_seqs={req_seqs} != bundle n_seqs={meta.n_seqs} "
            "(set expert_calib_seqs=-1 or exact bundle n_seqs)"
        )
    # mckp_adapters expects token-level [start_tok, end_tok) offsets spanning n_seqs * window_len.
    offs: dict[str, tuple[int, int]] = {}
    cur_tok = 0
    wlen = int(meta.window_len)
    for dom, cnt in meta.domain_mixture:
        span_tok = int(cnt) * wlen
        offs[dom] = (cur_tok, cur_tok + span_tok)
        cur_tok += span_tok
    dig = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
    dom_dig = hashlib.sha256(
        json.dumps(
            {
                "tokens_digest": dig,
                "window_len": wlen,
                "offsets": [[dom, int(s), int(e)] for dom, (s, e) in offs.items()],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    audit: dict[str, Any] = {
        "source": "calib_bundle",
        "bundle_id": meta.bundle_id,
        "row_order": "sorted_domain_contiguous",
        "tokens_sha256": meta.tokens_sha256,
        "calib_digest": dig,
        "domain_ordered_calib_digest": dom_dig,
        "total_seqs": int(meta.n_seqs),
        "total_tokens": cur_tok,
        "window_len": wlen,
        "domain_mixture": dict(meta.domain_mixture),
        "zero_leakage_verified": True,
        "public_kld_zero_overlap_verified": True,
        "decontamination_audited": bool(meta.decontamination_audited),
        "eval_exclusion_sha256": [{"name": n, "sha256": s} for n, s in meta.eval_exclusion_sha256],
    }
    return ids, offs, audit


def load_dense_calib_bundle(
    cfg: RecipeConfig,
    pub_npz: Path | None,
    allowed_read_roots: Iterable[str | Path],
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Validate `cfg.calib.dense_calib_bundle` with mandatory 16-gram audit and slice `dense_calib_seqs`."""
    bpath = cfg.calib.dense_calib_bundle
    if bpath is None:
        return None
    if pub_npz is None:
        raise ValueError(
            "calib.dense_calib_bundle requires calib.public_kld_npz for 16-gram decontamination audit"
        )
    meta, ids = validate_calib_bundle(
        bpath, eval_exclusion_paths=(pub_npz,), allowed_read_roots=allowed_read_roots
    )
    n_want = int(cfg.calib.dense_calib_seqs)
    if n_want > meta.n_seqs:
        raise ValueError(f"calib.dense_calib_seqs={n_want} exceeds bundle n_seqs={meta.n_seqs}")
    sel = np.ascontiguousarray(ids[:n_want], dtype=np.int64)
    dig = hashlib.sha256(sel.tobytes()).hexdigest()[:16]
    selected_mix = _slice_domain_mixture(meta.domain_mixture, n_want)
    audit: dict[str, Any] = {
        "source": "calib_bundle",
        "bundle_id": meta.bundle_id,
        "row_order": "sorted_domain_contiguous",
        "tokens_sha256": meta.tokens_sha256,
        "calib_digest": dig,
        "total_seqs": int(sel.shape[0]),
        "window_len": int(meta.window_len),
        "domain_mixture": selected_mix,
        "source_domain_mixture": dict(meta.domain_mixture),
        "zero_leakage_verified": True,
        "public_kld_zero_overlap_verified": True,
        "decontamination_audited": bool(meta.decontamination_audited),
        "eval_exclusion_sha256": [{"name": n, "sha256": s} for n, s in meta.eval_exclusion_sha256],
    }
    return sel, audit


__all__ = ["load_dense_calib_bundle", "load_expert_calib_bundle"]
