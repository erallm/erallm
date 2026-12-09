"""Self-contained pure-numpy calibration window selector, 16-gram public-KLD decontamination, and zero-leakage auditor.

Pure in-process implementation with zero external pipeline wrappers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant.config import check_read_path

VOCAB = 248_320
QSA_BUDGET = 2048
DOC_LEN = 512

F3_DOMAINS: tuple[str, ...] = ("calib_ctrl", "wiki", "math", "code", "chat")
NEYMAN_300: dict[str, int] = {"calib_ctrl": 36, "wiki": 45, "math": 85, "code": 73, "chat": 61}
FORBIDDEN_IN_DOCS: tuple[int, ...] = (248044, 248045, 248046)
BASE_VOCAB_SIZE = 248_044
SPECIAL_FLAG_CHANGED_IDS: tuple[int, ...] = (248058, 248059, 248066, 248067, 248068, 248069)

ML_LANGS: tuple[str, ...] = ("zh", "ja", "ko", "es", "fr", "de")
ML_LANG_ORDER: tuple[str, ...] = ML_LANGS
ML_DOMAINS: tuple[str, ...] = tuple(f"ml_{lg}" for lg in ML_LANGS)
ML_DOCS_PER_LANG = 10
ML_N_DOCS = len(ML_LANGS) * ML_DOCS_PER_LANG  # 60

CAL_ML_ORDER: tuple[str, ...] = ("wiki", "code", "chat", "math", "longctx", "prose", "multilingual")
TOTAL_CAL_TOK = 974_848
CALIB_SELECTOR_V3 = "v3_fullwindow_ml6_interleave"


@dataclass(frozen=True)
class CalibBatch:
    seqs: np.ndarray
    audit: dict[str, Any]
    offsets: dict[str, tuple[int, int]] | None = None


def _effective_read_roots(
    allowed_read_roots: Iterable[str | Path] = (),
    default_roots: Iterable[str | Path] = (),
) -> tuple[Path, ...]:
    roots = tuple(Path(r) for r in allowed_read_roots)
    return roots if roots else tuple(Path(r) for r in default_roots)


def _require(
    path: Path,
    what: str,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    base_dir: Path | None = None,
) -> Path:
    eff_roots = _effective_read_roots(allowed_read_roots)
    rp = check_read_path(path, eff_roots, what)
    if base_dir is not None:
        check_read_path(rp, (base_dir,), what)
    if not rp.is_file():
        raise FileNotFoundError(f"Missing required {what}: {rp}")
    return rp


def _rows_of(arr: Any) -> list[np.ndarray]:
    if isinstance(arr, np.ndarray):
        return [arr] if arr.ndim == 1 else [r for r in arr.reshape(-1, arr.shape[-1])]
    return [np.asarray(r) for r in arr]


def tokens_digest(arr: Any) -> str:
    h = hashlib.sha256()
    for r in _rows_of(arr):
        a = np.ascontiguousarray(np.asarray(r, dtype=np.int64).ravel())
        h.update(np.int64(a.size).tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def ngram_set(arr: Any, n: int = 16) -> set[bytes]:
    out: set[bytes] = set()
    for r in _rows_of(arr):
        a = np.ascontiguousarray(np.asarray(r, dtype=np.int64).ravel())
        if a.size < n:
            continue
        w = np.lib.stride_tricks.sliding_window_view(a, n)
        out.update(x.tobytes() for x in w)
    return out


def chunk_sequences_to_qsa_budget(
    seqs: dict[str, np.ndarray] | np.ndarray,
    max_s: int = QSA_BUDGET,
) -> dict[str, np.ndarray] | np.ndarray:
    """Split 2-D token arrays with S > max_s into exact [N*(S//max_s), max_s] chunks for exact QSA."""

    def _one(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.asarray(arr, dtype=np.int64)
        if a.ndim != 2:
            raise ValueError(f"{name}: expected 2-D array, got shape {a.shape}")
        if a.shape[1] > max_s:
            if a.shape[1] % max_s != 0:
                raise ValueError(
                    f"{name}: seq_len {a.shape[1]} not divisible by QSA budget {max_s}"
                )
            return np.ascontiguousarray(a.reshape(-1, max_s))
        return np.ascontiguousarray(a)

    if isinstance(seqs, dict):
        return {k: _one(v, k) for k, v in seqs.items()}
    return _one(seqs, "seqs")


def load_full300(
    infra_dir: Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    eff_roots = _effective_read_roots(allowed_read_roots, (Path(infra_dir),))
    idir = check_read_path(infra_dir, eff_roots, "infra_dir")
    meta = json.loads(
        _require(
            idir / "s5_teacher300_meta.json",
            "s5_teacher300_meta.json",
            allowed_read_roots=eff_roots,
            base_dir=idir,
        ).read_text()
    )
    raw = _require(
        idir / "s5_teacher300_ids.u32",
        "s5_teacher300_ids.u32",
        allowed_read_roots=eff_roots,
        base_dir=idir,
    ).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != meta["sha256_ids_u32"]:
        raise AssertionError(f"full300 sha256 mismatch: {sha} != {meta['sha256_ids_u32']}")
    ids = np.frombuffer(raw, dtype=np.uint32).astype(np.int64).reshape(-1, DOC_LEN)
    if ids.shape != (300, DOC_LEN) or len(meta["docs"]) != 300:
        raise AssertionError(f"full300 unexpected shape {ids.shape}")
    doms = [d["domain"] for d in meta["docs"]]
    counts = {d: doms.count(d) for d in F3_DOMAINS}
    if counts != NEYMAN_300:
        raise AssertionError(f"full300 Neyman allocation mismatch: {counts} != {NEYMAN_300}")
    for f in FORBIDDEN_IN_DOCS + SPECIAL_FLAG_CHANGED_IDS:
        if int((ids == f).sum()) != 0:
            raise AssertionError(f"full300 contains forbidden/special token {f}")
    if int(ids.min()) < 0 or int(ids.max()) >= BASE_VOCAB_SIZE:
        raise AssertionError(
            f"full300 token out of base vocab [0, {BASE_VOCAB_SIZE}): [{ids.min()}, {ids.max()}]"
        )
    dom_ids: dict[str, np.ndarray] = {}
    for d in F3_DOMAINS:
        idx = [i for i, x in enumerate(doms) if x == d]
        dom_ids[d] = np.ascontiguousarray(ids[idx], dtype=np.int64)
    return ids, dom_ids, meta


def load_ml_dev60(
    infra_dir: Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    eff_roots = _effective_read_roots(allowed_read_roots, (Path(infra_dir),))
    idir = check_read_path(infra_dir, eff_roots, "infra_dir")
    meta = json.loads(
        _require(
            idir / "s5_multilingual_dev60_meta.json",
            "s5_multilingual_dev60_meta.json",
            allowed_read_roots=eff_roots,
            base_dir=idir,
        ).read_text()
    )
    raw = _require(
        idir / "s5_multilingual_dev60_ids.u32",
        "s5_multilingual_dev60_ids.u32",
        allowed_read_roots=eff_roots,
        base_dir=idir,
    ).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != meta["sha256"]:
        raise AssertionError(f"multilingual_dev60 sha256 mismatch: {sha} != {meta['sha256']}")
    ids = np.frombuffer(raw, dtype=np.uint32).astype(np.int64).reshape(ML_N_DOCS, DOC_LEN)
    for f in FORBIDDEN_IN_DOCS + SPECIAL_FLAG_CHANGED_IDS:
        if int((ids == f).sum()) != 0:
            raise AssertionError(f"multilingual_dev60 contains forbidden/special token {f}")
    if int(ids.min()) < 0 or int(ids.max()) >= BASE_VOCAB_SIZE:
        raise AssertionError(
            f"multilingual_dev60 token out of base vocab [0, {BASE_VOCAB_SIZE}): [{ids.min()}, {ids.max()}]"
        )
    dom_ids: dict[str, np.ndarray] = {}
    for d in ML_DOMAINS:
        idx = [i for i, doc in enumerate(meta["docs"]) if doc["domain"] == d]
        if len(idx) != ML_DOCS_PER_LANG:
            raise AssertionError(f"{d}: expected {ML_DOCS_PER_LANG} docs, got {len(idx)}")
        dom_ids[d] = np.ascontiguousarray(ids[idx], dtype=np.int64)
    return ids, dom_ids, meta


def load_calib4x_ml(
    infra_dir: Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    eff_roots = _effective_read_roots(allowed_read_roots, (Path(infra_dir),))
    idir = check_read_path(infra_dir, eff_roots, "infra_dir")
    p = _require(
        idir / "calib4x_ml_ids.npz",
        "calib4x_ml_ids.npz",
        allowed_read_roots=eff_roots,
        base_dir=idir,
    )
    with np.load(p, allow_pickle=False) as z:
        cal: dict[str, np.ndarray] = {}
        for d in CAL_ML_ORDER:
            if d not in z.files:
                raise KeyError(f"calib4x_ml_ids.npz missing domain {d!r}")
            arr = np.asarray(z[d], dtype=np.int64)
            if arr.ndim != 2 or arr.size == 0 or int(arr.min()) < 0 or int(arr.max()) >= VOCAB:
                raise ValueError(f"calib4x_ml[{d}] invalid shape/range: {arr.shape}")
            cal[d] = arr
    tot = sum(int(v.size) for v in cal.values())
    if tot != TOTAL_CAL_TOK:
        raise ValueError(f"calib4x_ml total tokens {tot} != {TOTAL_CAL_TOK}")
    ml_frac = float(cal["multilingual"].size) / float(tot)
    if ml_frac < 1.0 / 6.0:
        raise AssertionError(f"multilingual fraction {ml_frac:.4f} < 1/6")
    cal_qsa = chunk_sequences_to_qsa_budget(cal, max_s=QSA_BUDGET)
    assert isinstance(cal_qsa, dict)
    info = {
        "path": str(p),
        "total_tokens": tot,
        "multilingual_fraction": round(ml_frac, 6),
        "qsa_chunked_shapes": {d: list(v.shape) for d, v in cal_qsa.items()},
        "digest": {d: tokens_digest(v) for d, v in cal_qsa.items()},
    }
    return cal_qsa, info


def verify_zero_leakage_all(
    cal_ml: dict[str, np.ndarray],
    full300_ids: np.ndarray,
    ml60_ids: np.ndarray,
) -> dict[str, Any]:
    suite_arrays: dict[str, list[np.ndarray]] = {
        "calib4x_ml": [cal_ml[d] for d in sorted(cal_ml)],
        "full300": [full300_ids],
        "multilingual_dev60": [ml60_ids],
    }
    sets_16: dict[str, set[bytes]] = {}
    sets_13: dict[str, set[bytes]] = {}
    for name, arrs in suite_arrays.items():
        s16: set[bytes] = set()
        s13: set[bytes] = set()
        for arr in arrs:
            s16 |= ngram_set(arr, 16)
            s13 |= ngram_set(arr, 13)
        sets_16[name] = s16
        sets_13[name] = s13

    pair_order = (
        ("calib4x_ml", "full300"),
        ("calib4x_ml", "multilingual_dev60"),
        ("full300", "multilingual_dev60"),
    )
    gate_16g: dict[str, int] = {}
    diagnostic_13g: dict[str, int] = {}
    for a, b in pair_order:
        k = f"{a}_vs_{b}"
        gate_16g[k] = len(sets_16[a] & sets_16[b])
        diagnostic_13g[k] = len(sets_13[a] & sets_13[b])

    if "multilingual" in cal_ml:
        cal_ml_fold13 = ngram_set(cal_ml["multilingual"], 13)
        diagnostic_13g["calib4x_ml_fold_vs_multilingual_dev60"] = len(
            cal_ml_fold13 & sets_13["multilingual_dev60"]
        )

    if any(v != 0 for v in gate_16g.values()):
        raise AssertionError(f"Hard 16-gram zero-leakage gate FAILED: {gate_16g}")

    diag_13g_pair_total = sum(diagnostic_13g[f"{a}_vs_{b}"] for a, b in pair_order)
    return {
        "verdict": f"PASS (16-gram == 0 across all {len(pair_order)} pairs; 13-gram diagnostic total={diag_13g_pair_total})",
        "gate_policy": "hard 16-gram == 0 across all dataset pairs (Qwen3.8 protocol); 13-gram reported as non-gating diagnostic",
        "hard_gate_16g_all_zero": True,
        "gate_16g": gate_16g,
        "diagnostic_13g": diagnostic_13g,
        "diagnostic_13g_total": int(diag_13g_pair_total),
    }


def _load_public_kld_16grams(
    public_kld_npz: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> set[bytes]:
    """Load all 16-grams from `public_kld_blocks512.npz` (fails if outside read roots, missing, or yields zero 16-grams)."""
    p = _require(Path(public_kld_npz), "public_kld_npz", allowed_read_roots=allowed_read_roots)
    g_pub: set[bytes] = set()
    with np.load(p, allow_pickle=False) as pz:
        for k in pz.files:
            g_pub.update(ngram_set(np.asarray(pz[k], dtype=np.int64), n=16))
    if not g_pub:
        raise ValueError(f"public_kld_npz yielded 0 extracted 16-grams: {p}")
    return g_pub


def _window_overlaps_16g(win_2d: np.ndarray, g_pub: set[bytes]) -> bool:
    if not g_pub:
        return False
    return bool(ngram_set(win_2d, n=16) & g_pub)


def _build_filtered_domain_pool(
    domain: str,
    arr_2d: np.ndarray,
    window_len: int,
    g_pub: set[bytes] | None,
) -> tuple[list[np.ndarray], list[str | None], int, dict[str, int]]:
    """Build non-overlapping `window_len` slices for `domain`, skipping any window with 16-gram overlap
    against `g_pub` while preserving exact 6-language round-robin balance for `multilingual`."""
    n_rows, seq_len = int(arr_2d.shape[0]), int(arr_2d.shape[1])
    if seq_len < window_len:
        raise ValueError(f"domain {domain} seq_len={seq_len} < window_len={window_len}")
    n_win = seq_len // window_len
    skipped_dom = 0
    skipped_langs: dict[str, int] = {lg: 0 for lg in ML_LANG_ORDER}

    if domain == "multilingual" and n_rows >= 6 and (n_rows % 6) == 0:
        blk = n_rows // 6
        clean_by_lang: dict[str, list[np.ndarray]] = {lg: [] for lg in ML_LANG_ORDER}
        for w in range(n_win):
            c0, c1 = w * window_len, (w + 1) * window_len
            for j in range(blk):
                for b, lg in enumerate(ML_LANG_ORDER):
                    row_i = b * blk + j
                    sl = arr_2d[row_i : row_i + 1, c0:c1]
                    if g_pub and _window_overlaps_16g(sl, g_pub):
                        skipped_dom += 1
                        skipped_langs[lg] += 1
                    else:
                        clean_by_lang[lg].append(sl)
        windows: list[np.ndarray] = []
        lang_tags: list[str | None] = []
        max_len = max((len(v) for v in clean_by_lang.values()), default=0)
        for idx in range(max_len):
            for lg in ML_LANG_ORDER:
                lst = clean_by_lang[lg]
                if idx < len(lst):
                    windows.append(lst[idx])
                    lang_tags.append(lg)
        return windows, lang_tags, skipped_dom, skipped_langs

    windows = []
    lang_tags = []
    for w in range(n_win):
        c0, c1 = w * window_len, (w + 1) * window_len
        for r in range(n_rows):
            sl = arr_2d[r : r + 1, c0:c1]
            if g_pub and _window_overlaps_16g(sl, g_pub):
                skipped_dom += 1
            else:
                windows.append(sl)
                lang_tags.append(None)
    return windows, lang_tags, skipped_dom, skipped_langs


def _select_calib_windows_core(
    infra_dir: str | Path,
    max_seqs: int,
    window_len: int = 512,
    verify_leakage: bool = True,
    public_kld_npz: str | Path | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[list[np.ndarray], dict[str, list[np.ndarray]], dict[str, Any]]:
    """Core audited window selector shared by interleaved and domain-ordered callers."""
    default_roots = [Path(infra_dir)]
    if public_kld_npz is not None:
        default_roots.append(Path(public_kld_npz).parent)
    eff_roots = _effective_read_roots(allowed_read_roots, default_roots)
    idir = check_read_path(infra_dir, eff_roots, "infra_dir")
    cal_ml, cal_info = load_calib4x_ml(idir, allowed_read_roots=eff_roots)
    leak_info: dict[str, Any] = {"checked": False}
    if verify_leakage:
        f3_ids, _, _ = load_full300(idir, allowed_read_roots=eff_roots)
        ml_ids, _, _ = load_ml_dev60(idir, allowed_read_roots=eff_roots)
        leak = verify_zero_leakage_all(cal_ml, f3_ids, ml_ids)
        if not (
            leak.get("hard_gate_16g_all_zero") is True
            and str(leak.get("verdict", "")).startswith("PASS")
        ):
            raise RuntimeError(f"calib4x_ml zero-leakage gate failed: {leak}")
        leak_info = {"checked": True, "verdict": leak["verdict"], "hard_gate_16g_all_zero": True}

    g_pub: set[bytes] | None = None
    if public_kld_npz is not None:
        g_pub = _load_public_kld_16grams(public_kld_npz, allowed_read_roots=eff_roots)

    select_all = int(max_seqs) < 0
    if int(max_seqs) == 0:
        empty_audit = {
            "selector": CALIB_SELECTOR_V3,
            "window_len": int(window_len),
            "requested_seqs": 0,
            "total_seqs": 0,
            "total_tokens": 0,
            "domain_seqs": {d: 0 for d in CAL_ML_ORDER},
            "domain_tokens": {d: 0 for d in CAL_ML_ORDER},
            "multilingual_lang_seqs": {lg: 0 for lg in ML_LANG_ORDER},
            "multilingual_lang_tokens": {lg: 0 for lg in ML_LANG_ORDER},
            "skipped_public_kld_windows": {
                "total": 0,
                "by_domain": {d: 0 for d in CAL_ML_ORDER},
                "by_lang": {lg: 0 for lg in ML_LANG_ORDER},
            },
            "public_kld_checked": bool(g_pub is not None),
            "public_kld_zero_overlap_verified": bool(g_pub is not None),
            "zero_leakage_verified": bool(leak_info.get("hard_gate_16g_all_zero", False)),
            "leak_info": leak_info,
            "calib_digest": hashlib.sha256(b"").hexdigest()[:16],
            "source_total_tokens": int(cal_info["total_tokens"]),
        }
        return [], {d: [] for d in CAL_ML_ORDER}, empty_audit

    pools: dict[str, tuple[list[np.ndarray], list[str | None]]] = {}
    skipped_by_dom: dict[str, int] = {}
    skipped_by_lang: dict[str, int] = {lg: 0 for lg in ML_LANG_ORDER}
    for d in CAL_ML_ORDER:
        wins, tags, sk_d, sk_lg = _build_filtered_domain_pool(
            d, cal_ml[d], window_len=window_len, g_pub=g_pub
        )
        pools[d] = (wins, tags)
        skipped_by_dom[d] = int(sk_d)
        if d == "multilingual":
            skipped_by_lang = sk_lg

    total_clean_avail = sum(len(pools[d][0]) for d in CAL_ML_ORDER)
    target_seqs = total_clean_avail if select_all else int(max_seqs)

    cursors: dict[str, int] = {d: 0 for d in CAL_ML_ORDER}
    dom_counts: dict[str, int] = {d: 0 for d in CAL_ML_ORDER}
    lang_counts: dict[str, int] = {lg: 0 for lg in ML_LANG_ORDER}
    picked_interleaved: list[np.ndarray] = []
    picked_by_domain: dict[str, list[np.ndarray]] = {d: [] for d in CAL_ML_ORDER}

    while len(picked_interleaved) < target_seqs:
        added = False
        for d in CAL_ML_ORDER:
            wins, tags = pools[d]
            pos = cursors[d]
            if pos < len(wins):
                w_arr = wins[pos]
                picked_interleaved.append(w_arr)
                picked_by_domain[d].append(w_arr)
                dom_counts[d] += 1
                lg = tags[pos]
                if lg is not None:
                    lang_counts[lg] += 1
                cursors[d] = pos + 1
                added = True
                if len(picked_interleaved) >= target_seqs:
                    break
        if not added:
            break

    if (not select_all) and len(picked_interleaved) < target_seqs:
        raise RuntimeError(
            f"Clean calibration pool exhausted after public_kld filtering: got {len(picked_interleaved)} < requested {target_seqs} "
            f"(skipped_by_dom={skipped_by_dom})"
        )

    seqs_check = np.ascontiguousarray(np.concatenate(picked_interleaved, axis=0), dtype=np.int64)

    if target_seqs >= 42:
        zero_doms = [d for d, c in dom_counts.items() if c <= 0]
        zero_langs = [lg for lg, c in lang_counts.items() if c <= 0]
        if zero_doms or zero_langs:
            raise AssertionError(
                f"Calibration starvation at target_seqs={target_seqs}: zero_doms={zero_doms}, zero_langs={zero_langs}"
            )

    public_kld_overlap_16g: int | None = None
    if g_pub is not None:
        g_sel = ngram_set(seqs_check, n=16)
        public_kld_overlap_16g = len(g_sel & g_pub)
        leak_info["public_kld_16gram_overlap"] = public_kld_overlap_16g
        leak_info["skipped_public_kld_windows"] = int(sum(skipped_by_dom.values()))
        if public_kld_overlap_16g > 0:
            raise RuntimeError(
                f"Calibration leakage against public_kld_blocks512.npz after filtering: {public_kld_overlap_16g} overlapping 16-grams"
            )

    audit = {
        "selector": CALIB_SELECTOR_V3,
        "window_len": int(window_len),
        "requested_seqs": int(max_seqs),
        "total_seqs": int(seqs_check.shape[0]),
        "total_tokens": int(seqs_check.size),
        "domain_seqs": dom_counts,
        "domain_tokens": {d: int(c * window_len) for d, c in dom_counts.items()},
        "multilingual_lang_seqs": lang_counts,
        "multilingual_lang_tokens": {lg: int(c * window_len) for lg, c in lang_counts.items()},
        "skipped_public_kld_windows": {
            "total": int(sum(skipped_by_dom.values())),
            "by_domain": skipped_by_dom,
            "by_lang": skipped_by_lang,
        },
        "public_kld_checked": bool(g_pub is not None),
        "public_kld_zero_overlap_verified": bool(public_kld_overlap_16g == 0),
        "zero_leakage_verified": bool(leak_info.get("hard_gate_16g_all_zero", False))
        and (public_kld_overlap_16g in (None, 0)),
        "leak_info": leak_info,
        "calib_digest": hashlib.sha256(seqs_check.tobytes()).hexdigest()[:16],
        "source_total_tokens": int(cal_info["total_tokens"]),
    }
    return picked_interleaved, picked_by_domain, audit


def select_calib_sequences_audited(
    infra_dir: str | Path,
    max_seqs: int,
    window_len: int = 512,
    verify_leakage: bool = True,
    public_kld_npz: str | Path | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select balanced `v3_fullwindow_ml6_interleave` sequences across all 7 domains + 6 languages."""
    picked_interleaved, _, audit = _select_calib_windows_core(
        infra_dir,
        max_seqs,
        window_len=window_len,
        verify_leakage=verify_leakage,
        public_kld_npz=public_kld_npz,
        allowed_read_roots=allowed_read_roots,
    )
    if not picked_interleaved:
        return np.empty((0, window_len), dtype=np.int64), audit
    seqs = np.ascontiguousarray(np.concatenate(picked_interleaved, axis=0), dtype=np.int64)
    return seqs, audit


def select_calib_sequences_domain_ordered(
    infra_dir: str | Path,
    max_seqs: int,
    window_len: int = 512,
    verify_leakage: bool = True,
    public_kld_npz: str | Path | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[np.ndarray, dict[str, tuple[int, int]], dict[str, Any]]:
    """Return `(seqs_domain_ordered, offs, audit)` consuming the exact audited clean windows."""
    _, picked_by_domain, audit = _select_calib_windows_core(
        infra_dir,
        max_seqs,
        window_len=window_len,
        verify_leakage=verify_leakage,
        public_kld_npz=public_kld_npz,
        allowed_read_roots=allowed_read_roots,
    )
    chunks: list[np.ndarray] = []
    offs: dict[str, tuple[int, int]] = {}
    cur_tok = 0
    for d in CAL_ML_ORDER:
        dl = picked_by_domain[d]
        if dl:
            chunks.append(np.concatenate(dl, axis=0))
        nt = len(dl) * int(window_len)
        offs[d] = (cur_tok, cur_tok + nt)
        cur_tok += nt
    seqs_ordered = (
        np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.int64)
        if chunks
        else np.empty((0, window_len), dtype=np.int64)
    )
    audit["domain_ordered_calib_digest"] = hashlib.sha256(seqs_ordered.tobytes()).hexdigest()[:16]
    return seqs_ordered, offs, audit


def select_domain_ordered(
    infra_dir: str | Path,
    max_seqs: int,
    *,
    window_len: int = 512,
    public_kld_npz: str | Path | None = None,
    verify_leakage: bool = True,
    allowed_read_roots: Iterable[str | Path] = (),
) -> CalibBatch:
    seqs, offs, audit = select_calib_sequences_domain_ordered(
        infra_dir,
        int(max_seqs),
        window_len=int(window_len),
        verify_leakage=bool(verify_leakage),
        public_kld_npz=public_kld_npz,
        allowed_read_roots=allowed_read_roots,
    )
    return CalibBatch(seqs=seqs, audit=audit, offsets=offs)


def select_audited(
    infra_dir: str | Path,
    max_seqs: int,
    *,
    window_len: int = 512,
    public_kld_npz: str | Path | None = None,
    verify_leakage: bool = True,
    allowed_read_roots: Iterable[str | Path] = (),
) -> CalibBatch:
    seqs, audit = select_calib_sequences_audited(
        infra_dir,
        int(max_seqs),
        window_len=int(window_len),
        verify_leakage=bool(verify_leakage),
        public_kld_npz=public_kld_npz,
        allowed_read_roots=allowed_read_roots,
    )
    return CalibBatch(seqs=seqs, audit=audit)
