"""Calibration bundle provenance validator and zero-overlap decontamination auditor (0-torch)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calib import DOC_LEN, FORBIDDEN_IN_DOCS, SPECIAL_FLAG_CHANGED_IDS, VOCAB, ngram_set
from .config.guards import (
    _is_finite_num,
    _is_int,
    _req,
    check_not_tmp,
    check_read_path,
    reject_symlink_chain,
)

CALIB_BUNDLE_SCHEMA_VERSION = 1
_HEX64_CHARS = frozenset("0123456789abcdef")
_ALLOWED_GENERATION_KEYS = frozenset({"seed", "temperature", "top_p"})


def _check_sha256_hex(val: Any, field: str) -> str:
    _req(
        isinstance(val, str) and len(val) == 64 and all(c in _HEX64_CHARS for c in val.lower()),
        f"{field} must be a 64-char hex SHA-256 digest, got {val!r}",
    )
    return str(val).lower()


def _validate_integer_tokens(arr: np.ndarray, label: str) -> np.ndarray:
    """Validate strict integer dtype and [0, VOCAB) bounds before converting to contiguous int64."""
    _req(
        arr.dtype.kind in ("i", "u"),
        f"{label} must have an integer dtype, got {arr.dtype}",
    )
    _req(arr.size > 0, f"{label} must be non-empty")
    min_v = int(arr.min())
    max_v = int(arr.max())
    _req(
        min_v >= 0 and max_v < VOCAB,
        f"{label} out of vocab [0, {VOCAB}): [{min_v}, {max_v}]",
    )
    return np.ascontiguousarray(arr, dtype=np.int64)


@dataclass(frozen=True)
class CalibBundleMetadata:
    """Validated provenance metadata for an on-policy or mixed-domain calibration bundle."""

    schema_version: int
    bundle_id: str
    tokens_file: str
    tokens_sha256: str
    n_seqs: int
    window_len: int
    domain_mixture: tuple[tuple[str, int], ...]
    tokenizer_revision: str
    generation_seed: int
    generation_temperature: float
    generation_top_p: float
    source_license: str
    source_provenance: str
    fisher_sha256: str | None = None
    decontamination_audited: bool = False
    eval_exclusion_sha256: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "tokens_file": self.tokens_file,
            "tokens_sha256": self.tokens_sha256,
            "n_seqs": self.n_seqs,
            "window_len": self.window_len,
            "domain_mixture": dict(self.domain_mixture),
            "tokenizer_revision": self.tokenizer_revision,
            "generation_seed": self.generation_seed,
            "generation_temperature": self.generation_temperature,
            "generation_top_p": self.generation_top_p,
            "source_license": self.source_license,
            "source_provenance": self.source_provenance,
            "decontamination_audited": self.decontamination_audited,
            "eval_exclusion_sha256": [
                {"name": name, "sha256": digest} for name, digest in self.eval_exclusion_sha256
            ],
        }
        if self.fisher_sha256 is not None:
            out["fisher_sha256"] = self.fisher_sha256
        return out


def _load_token_array(path: Path, n_seqs: int, window_len: int) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            key = "input_ids" if "input_ids" in data else ("ids" if "ids" in data else None)
            _req(key is not None, f"calibration npz {path.name} missing 'input_ids' or 'ids'")
            assert key is not None
            raw = np.asarray(data[key])
    elif path.suffix == ".npy":
        raw = np.asarray(np.load(path, allow_pickle=False))
    elif path.suffix == ".u32":
        raw_bytes = path.read_bytes()
        _req(
            len(raw_bytes) % 4 == 0,
            f"calibration u32 byte size {len(raw_bytes)} is not divisible by 4",
        )
        raw = np.frombuffer(raw_bytes, dtype="<u4")
        _req(
            raw.size == n_seqs * window_len,
            f"calibration u32 element count {raw.size} != {n_seqs}*{window_len}",
        )
        raw = raw.reshape(n_seqs, window_len)
    else:
        raise ValueError(f"unsupported calibration token format: {path.suffix!r}")
    _req(
        raw.shape == (n_seqs, window_len),
        f"calibration tokens shape {raw.shape} != expected ({n_seqs}, {window_len})",
    )
    return _validate_integer_tokens(raw, "calibration tokens")


def _validate_eval_array(raw: np.ndarray, label: str, ngram_n: int) -> np.ndarray:
    _req(
        raw.ndim in (1, 2),
        f"{label} must be 1D or 2D, got ndim={raw.ndim}",
    )
    seq_len = int(raw.shape[-1]) if raw.ndim >= 1 else 0
    _req(
        seq_len >= ngram_n,
        f"{label} sequence length {seq_len} < ngram_n={ngram_n}",
    )
    return _validate_integer_tokens(raw, label)


def _load_eval_exclusion_arrays(path: Path, ngram_n: int) -> tuple[np.ndarray, ...]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            for key in ("input_ids", "ids", "blocks"):
                if key in data:
                    return (
                        _validate_eval_array(
                            np.asarray(data[key]), f"eval exclusion {path.name}", ngram_n
                        ),
                    )
            _req(bool(data.files), f"eval exclusion npz {path.name} has no token array key")
            return tuple(
                _validate_eval_array(
                    np.asarray(data[key]), f"eval exclusion {path.name}[{key}]", ngram_n
                )
                for key in sorted(data.files)
            )
    if path.suffix == ".npy":
        return (
            _validate_eval_array(
                np.asarray(np.load(path, allow_pickle=False)),
                f"eval exclusion {path.name}",
                ngram_n,
            ),
        )
    raise ValueError(f"unsupported eval exclusion format: {path.suffix!r}")


def _check_safe_read_file(
    raw_path: str | Path,
    allowed_read_roots: tuple[Path, ...],
    field_name: str,
    *,
    contain_root: Path | None = None,
) -> Path:
    p = Path(raw_path).expanduser()
    check_not_tmp(p)
    if contain_root is not None:
        reject_symlink_chain(p, (contain_root,), field_name, check_raw_parent=True)
        resolved = check_read_path(p, (contain_root,), field_name)
    else:
        reject_symlink_chain(p, allowed_read_roots, field_name, check_raw_parent=True)
        resolved = check_read_path(p, allowed_read_roots, field_name)
    if allowed_read_roots:
        check_read_path(resolved, allowed_read_roots, field_name)
    check_not_tmp(resolved)
    return resolved


def validate_calib_bundle(
    manifest_path: str | Path,
    *,
    eval_exclusion_paths: Iterable[str | Path] = (),
    allowed_read_roots: Iterable[str | Path] = (),
    check_forbidden_specials: bool = True,
    ngram_n: int = 16,
    allow_unaudited: bool = False,
) -> tuple[CalibBundleMetadata, np.ndarray]:
    """Load, hash-verify, provenance-check, and n-gram decontaminate a calibration bundle."""
    _req(
        _is_int(ngram_n) and 1 <= ngram_n <= DOC_LEN,
        f"ngram_n must be an integer in [1, {DOC_LEN}], got {ngram_n!r}",
    )
    _req(isinstance(allow_unaudited, bool), "allow_unaudited must be bool")
    roots = tuple(check_not_tmp(r) for r in allowed_read_roots)
    mp = _check_safe_read_file(manifest_path, roots, "calib_bundle_manifest")
    if not mp.is_file():
        raise FileNotFoundError(f"Missing calibration bundle manifest: {mp}")
    raw = json.loads(mp.read_text(encoding="utf-8"))
    _req(isinstance(raw, dict), "calibration bundle manifest must be a JSON object")

    allowed_keys = {
        "schema_version",
        "bundle_id",
        "tokens_file",
        "tokens_sha256",
        "n_seqs",
        "window_len",
        "domain_mixture",
        "tokenizer_revision",
        "generation",
        "source_license",
        "source_provenance",
        "fisher_sha256",
    }
    extra = sorted(set(raw) - allowed_keys)
    _req(not extra, f"calibration bundle manifest has unknown keys: {extra}")
    sv = raw.get("schema_version")
    _req(
        _is_int(sv) and sv == CALIB_BUNDLE_SCHEMA_VERSION,
        f"calib bundle schema_version must be {CALIB_BUNDLE_SCHEMA_VERSION}, got {sv!r}",
    )
    for req_s in (
        "bundle_id",
        "tokens_file",
        "tokenizer_revision",
        "source_license",
        "source_provenance",
    ):
        v = raw.get(req_s)
        _req(isinstance(v, str) and bool(v.strip()), f"calib bundle {req_s} must be non-empty str")

    tokens_file = str(raw["tokens_file"])
    _req(
        not Path(tokens_file).is_absolute() and ".." not in Path(tokens_file).parts,
        f"calib bundle tokens_file must be a safe relative path, got {tokens_file!r}",
    )
    tokens_sha = _check_sha256_hex(raw.get("tokens_sha256"), "tokens_sha256")
    fisher_sha_raw = raw.get("fisher_sha256")
    fisher_sha = (
        None if fisher_sha_raw is None else _check_sha256_hex(fisher_sha_raw, "fisher_sha256")
    )

    n_seqs = raw.get("n_seqs")
    window_len = raw.get("window_len")
    _req(_is_int(n_seqs) and n_seqs >= 1, f"n_seqs must be int >= 1, got {n_seqs!r}")
    _req(
        _is_int(window_len) and window_len == DOC_LEN,
        f"window_len must be {DOC_LEN}, got {window_len!r}",
    )

    dm_raw = raw.get("domain_mixture")
    _req(isinstance(dm_raw, dict) and bool(dm_raw), "domain_mixture must be a non-empty object")
    dm_items: list[tuple[str, int]] = []
    for k, v in sorted(dm_raw.items()):
        _req(isinstance(k, str) and bool(k.strip()), f"invalid domain key {k!r}")
        _req(_is_int(v) and v >= 1, f"domain_mixture[{k!r}] must be int >= 1, got {v!r}")
        dm_items.append((k, int(v)))
    _req(
        sum(v for _, v in dm_items) == int(n_seqs),
        f"domain_mixture sum {sum(v for _, v in dm_items)} != n_seqs {n_seqs}",
    )

    gen = raw.get("generation")
    _req(isinstance(gen, dict), "generation must be a JSON object")
    extra_gen = sorted(set(gen) - _ALLOWED_GENERATION_KEYS)
    _req(not extra_gen, f"generation has unknown keys: {extra_gen}")
    missing_gen = sorted(_ALLOWED_GENERATION_KEYS - set(gen))
    _req(not missing_gen, f"generation missing required keys: {missing_gen}")
    g_seed = gen["seed"]
    g_temp = gen["temperature"]
    g_top_p = gen["top_p"]
    _req(_is_int(g_seed) and g_seed >= 0, f"generation.seed must be int >= 0, got {g_seed!r}")
    _req(
        _is_finite_num(g_temp) and 0.0 <= float(g_temp) <= 2.0,
        f"generation.temperature must be in [0, 2], got {g_temp!r}",
    )
    _req(
        _is_finite_num(g_top_p) and 0.0 < float(g_top_p) <= 1.0,
        f"generation.top_p must be in (0, 1], got {g_top_p!r}",
    )

    tok_path = _check_safe_read_file(
        mp.parent / tokens_file, roots, "bundle_data_file", contain_root=mp.parent
    )
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing calibration token file: {tok_path}")
    actual_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    _req(
        actual_sha == tokens_sha,
        f"calibration tokens SHA-256 mismatch: {actual_sha} != {tokens_sha}",
    )

    ids = _load_token_array(tok_path, int(n_seqs), int(window_len))
    if check_forbidden_specials:
        for tok_id in FORBIDDEN_IN_DOCS + SPECIAL_FLAG_CHANGED_IDS:
            _req(
                int((ids == tok_id).sum()) == 0,
                f"calibration bundle contains forbidden token {tok_id}",
            )

    raw_excls = tuple(eval_exclusion_paths)
    if not raw_excls:
        _req(
            allow_unaudited,
            "eval_exclusion_paths must be non-empty for decontamination audit "
            "(pass allow_unaudited=True to explicitly bypass)",
        )

    excl_digests: list[tuple[str, str]] = []
    if raw_excls:
        excl_list = [_check_safe_read_file(p, roots, "eval_exclusion") for p in raw_excls]
        cal_ng = ngram_set(ids, n=ngram_n)
        _req(len(cal_ng) > 0, f"calibration bundle produced zero {ngram_n}-grams")
        for ep in excl_list:
            if not ep.is_file():
                raise FileNotFoundError(f"Missing eval exclusion corpus: {ep}")
            ev_ng: set[bytes] = set()
            for ev_ids in _load_eval_exclusion_arrays(ep, ngram_n):
                ev_ng.update(ngram_set(ev_ids, n=ngram_n))
            _req(len(ev_ng) > 0, f"eval exclusion corpus {ep.name} produced zero {ngram_n}-grams")
            overlap = cal_ng & ev_ng
            _req(
                len(overlap) == 0,
                f"calibration bundle {raw['bundle_id']!r} has {len(overlap)} overlapping "
                f"{ngram_n}-grams with eval corpus {ep.name}",
            )
            excl_digests.append((ep.name, hashlib.sha256(ep.read_bytes()).hexdigest()))

    meta = CalibBundleMetadata(
        schema_version=int(sv),
        bundle_id=str(raw["bundle_id"]),
        tokens_file=tokens_file,
        tokens_sha256=tokens_sha,
        n_seqs=int(n_seqs),
        window_len=int(window_len),
        domain_mixture=tuple(dm_items),
        tokenizer_revision=str(raw["tokenizer_revision"]),
        generation_seed=int(g_seed),
        generation_temperature=float(g_temp),
        generation_top_p=float(g_top_p),
        source_license=str(raw["source_license"]),
        source_provenance=str(raw["source_provenance"]),
        fisher_sha256=fisher_sha,
        decontamination_audited=bool(excl_digests),
        eval_exclusion_sha256=tuple(excl_digests),
    )
    return meta, ids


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


def load_dense_calib_bundle_from_path(
    bundle_path: str | Path,
    n_want: int,
    pub_npz: str | Path | None,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate a dense calibration bundle against `pub_npz` and return `(seqs, audit)`."""
    if pub_npz is None:
        raise ValueError(
            "calib.dense_calib_bundle requires calib.public_kld_npz for 16-gram decontamination audit"
        )
    meta, ids = validate_calib_bundle(
        bundle_path, eval_exclusion_paths=(pub_npz,), allowed_read_roots=allowed_read_roots
    )
    if n_want < 1:
        raise ValueError(f"calib.dense_calib_seqs must be >= 1, got {n_want}")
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


__all__ = [
    "CALIB_BUNDLE_SCHEMA_VERSION",
    "CalibBundleMetadata",
    "load_dense_calib_bundle_from_path",
    "validate_calib_bundle",
]
