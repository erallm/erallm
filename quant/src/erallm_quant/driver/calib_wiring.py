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

from erallm_quant.calib_bundle import load_dense_calib_bundle_from_path, validate_calib_bundle
from erallm_quant.config import RecipeConfig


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
    return load_dense_calib_bundle_from_path(
        bpath, int(cfg.calib.dense_calib_seqs), pub_npz, allowed_read_roots
    )


__all__ = ["load_dense_calib_bundle", "load_expert_calib_bundle"]
