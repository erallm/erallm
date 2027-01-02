"""Paired statistical estimators for EraLLM **Evaluation**."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_BOOTSTRAP_RESAMPLES = 2000
_RESAMPLE_BATCH = 32
DEFAULT_BOOTSTRAP_SEED = 20261207


@dataclass(frozen=True)
class McNemarResult:
    """Exact two-sided paired McNemar test outcome."""

    n: int
    n10: int
    n01: int
    discordant: int
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n10": self.n10,
            "n01": self.n01,
            "discordant": self.discordant,
            "p_value": self.p_value,
        }


@dataclass(frozen=True)
class PairedDelta:
    """Paired bootstrap CI and exact McNemar + Holm-Bonferroni comparison for one metric.

    `significant_95` reflects whether the unadjusted paired bootstrap 95% confidence
    interval (`[ci_lo_pp, ci_hi_pp]`) excludes 0, independently of the Holm-Bonferroni
    adjusted `holm_p`.
    """

    metric: str
    n: int
    candidate_pct: float
    reference_pct: float
    delta_pp: float
    ci_lo_pp: float
    ci_hi_pp: float
    n10: int
    n01: int
    discordant: int
    mcnemar_p: float
    holm_p: float
    significant_95: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "n": self.n,
            "candidate_pct": self.candidate_pct,
            "reference_pct": self.reference_pct,
            "delta_pp": self.delta_pp,
            "ci_lo_pp": self.ci_lo_pp,
            "ci_hi_pp": self.ci_hi_pp,
            "n10": self.n10,
            "n01": self.n01,
            "discordant": self.discordant,
            "mcnemar_p": self.mcnemar_p,
            "holm_p": self.holm_p,
            "significant_95": self.significant_95,
        }


def _validate_n_boot(n_boot: int) -> None:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be an int >= 1, got {n_boot!r}")


def _to_1d_float(
    values: Sequence[float | int | bool] | np.ndarray,
    label: str,
) -> np.ndarray:
    raw = np.asarray(values)
    if np.iscomplexobj(raw) or (
        raw.dtype == object and any(isinstance(x, (complex, np.complexfloating)) for x in raw.flat)
    ):
        raise ValueError(f"{label} must contain real numeric values, not complex")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{label} must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _to_binary_list(
    values: Sequence[int | bool] | np.ndarray,
    label: str,
) -> list[int]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{label} must be a non-empty 1D sequence of binary outcomes")
        seq: Sequence[Any] = values.tolist()
    else:
        seq = values
    if len(seq) == 0:
        raise ValueError(f"{label} must be a non-empty 1D sequence of binary outcomes")
    out: list[int] = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool) or (isinstance(item, (int, np.integer)) and int(item) in (0, 1)):
            out.append(int(item))
        else:
            raise ValueError(f"{label}[{idx}] must be binary (0, 1, or bool), got {item!r}")
    return out


def _to_1d_ratio_float(
    values: Sequence[float | int] | np.ndarray,
    label: str,
) -> np.ndarray:
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{label} must be a non-empty 1D array")
        if values.dtype == np.bool_:
            raise ValueError(f"{label} must contain numeric values, not booleans")
        if values.dtype.kind in ("i", "u", "f"):
            arr = values.astype(np.float64, copy=False)
        elif values.dtype == object:
            elems: list[float] = []
            for item in values.tolist():
                if isinstance(item, bool) or not isinstance(
                    item, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(
                        f"{label} must contain finite numeric values (no bools/strings), got {item!r}"
                    )
                elems.append(float(item))
            arr = np.asarray(elems, dtype=np.float64)
        else:
            raise ValueError(
                f"{label} must have numeric dtype (int/uint/float), got {values.dtype}"
            )
    else:
        if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
            raise ValueError(f"{label} must be a non-empty 1D sequence of finite numbers")
        if len(values) == 0:
            raise ValueError(f"{label} must be a non-empty 1D array")
        elems = []
        for item in values:
            if isinstance(item, bool) or not isinstance(
                item, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"{label} must contain finite numeric values (no bools/strings), got {item!r}"
                )
            elems.append(float(item))
        arr = np.asarray(elems, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{label} must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _resample_means(
    rng: np.random.Generator, n_boot: int, *columns: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Mean of each column over `n_boot` shared resamples, drawn in batches to bound memory.

    Batches consume `rng` in the same order as one `(n_boot, n)` draw, so results are bit-identical.
    """
    n = columns[0].size
    means = tuple(np.empty(n_boot, dtype=np.float64) for _ in columns)
    for start in range(0, n_boot, _RESAMPLE_BATCH):
        stop = min(start + _RESAMPLE_BATCH, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        for out, column in zip(means, columns, strict=True):
            out[start:stop] = column[idx].mean(axis=1)
    return means


def paired_bootstrap_ratio(
    candidate: Sequence[float | int] | np.ndarray,
    reference: Sequence[float | int] | np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return `(delta_pct, ci_lo_pct, ci_hi_pct)` via paired bootstrap ratio."""
    cand = _to_1d_ratio_float(candidate, "candidate")
    ref = _to_1d_ratio_float(reference, "reference")
    if cand.shape != ref.shape:
        raise ValueError("candidate and reference must be non-empty 1D arrays of equal shape")
    _validate_n_boot(n_boot)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ref_mean = float(ref.mean())
        cand_mean = float(cand.mean())
    if not math.isfinite(ref_mean) or ref_mean == 0.0:
        raise ValueError("reference mean must be finite and non-zero")
    if not math.isfinite(cand_mean):
        raise ValueError("candidate mean must be finite")
    rng = np.random.default_rng(seed)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ref_boot, cand_boot = _resample_means(rng, n_boot, ref, cand)
    if np.any(ref_boot == 0.0) or not np.all(np.isfinite(ref_boot)):
        raise ValueError("bootstrap ratio produced a zero or non-finite reference mean")
    if not np.all(np.isfinite(cand_boot)):
        raise ValueError("bootstrap ratio produced a non-finite candidate mean")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratios = cand_boot / ref_boot
        point = (cand_mean / ref_mean - 1.0) * 100.0
    if not np.all(np.isfinite(ratios)):
        raise ValueError("bootstrap ratio produced a non-finite value")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        lo = (float(np.quantile(ratios, 0.025)) - 1.0) * 100.0
        hi = (float(np.quantile(ratios, 0.975)) - 1.0) * 100.0
    if not (math.isfinite(point) and math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("bootstrap ratio produced a non-finite value")
    return (point, lo, hi)


def paired_bootstrap_diff(
    candidate: Sequence[float | int | bool] | np.ndarray,
    reference: Sequence[float | int | bool] | np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    scale: float = 100.0,
) -> tuple[float, float, float]:
    """Return `(delta, ci_lo, ci_hi)` via paired bootstrap mean difference."""
    _validate_n_boot(n_boot)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float, np.integer, np.floating))
        or not math.isfinite(float(scale))
    ):
        raise ValueError(f"scale must be finite, got {scale!r}")
    cand = _to_1d_float(candidate, "candidate")
    ref = _to_1d_float(reference, "reference")
    if cand.shape != ref.shape:
        raise ValueError("candidate and reference must have equal shape")
    scale_f = float(scale)
    with np.errstate(over="ignore", invalid="ignore"):
        diff = cand - ref
        if not np.all(np.isfinite(diff)):
            raise ValueError("bootstrap diff produced a non-finite value")
        rng = np.random.default_rng(seed)
        (boots,) = _resample_means(rng, n_boot, diff)
        boots *= scale_f
        point = float(diff.mean()) * scale_f
    if not np.all(np.isfinite(boots)) or not math.isfinite(point):
        raise ValueError("bootstrap diff produced a non-finite value")
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("bootstrap diff produced a non-finite value")
    return (point, lo, hi)


def _validate_strata(strata: Sequence[str] | np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(strata)
    if arr.ndim != 1 or arr.size != n:
        raise ValueError(f"strata must be a 1D sequence of length {n}, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("strata must be non-empty")
    return np.asarray([str(x) for x in arr.tolist()], dtype=object)


def _stratified_chunk_groups(
    strata: np.ndarray,
    n_chunks: int,
) -> list[list[np.ndarray]]:
    """Partition indices into `n_chunks` contiguous chunks strictly within strata (largest-remainder)."""
    if isinstance(n_chunks, bool) or not isinstance(n_chunks, int) or n_chunks < 1:
        raise ValueError(f"n_chunks must be an int >= 1, got {n_chunks!r}")
    uniq = sorted(set(strata.tolist()))
    if n_chunks < len(uniq):
        raise ValueError(f"n_chunks={n_chunks} must be >= number of unique strata ({len(uniq)})")
    if n_chunks > strata.size:
        raise ValueError(f"n_chunks={n_chunks} cannot exceed sample count ({strata.size})")

    n_total = strata.size
    sizes = {s: int(np.sum(strata == s)) for s in uniq}
    raw = [(s, n_chunks * sizes[s] / n_total) for s in uniq]
    raw_map = dict(raw)
    counts = {s: min(sizes[s], max(1, math.floor(v))) for s, v in raw}
    rem = n_chunks - sum(counts.values())
    if rem > 0:
        while rem > 0:
            progressed = False
            for s, _ in sorted(raw, key=lambda kv: (-(kv[1] - math.floor(kv[1])), kv[0])):
                if rem == 0:
                    break
                if counts[s] < sizes[s]:
                    counts[s] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
    elif rem < 0:
        idx_of = {s: i for i, s in enumerate(uniq)}
        while rem < 0:
            reducible = [s for s in uniq if counts[s] > 1]
            if not reducible:
                break
            s_drop = max(reducible, key=lambda s: (counts[s] - raw_map[s], -idx_of[s]))
            counts[s_drop] -= 1
            rem += 1
    if sum(counts.values()) != n_chunks:
        raise ValueError(f"unable to allocate {n_chunks} stratified chunks across {sizes}")

    groups: list[list[np.ndarray]] = []
    for s in uniq:
        idx = np.flatnonzero(strata == s)
        k = counts[s]
        edges = np.linspace(0, idx.size, k + 1, dtype=int)
        groups.append([idx[edges[i] : edges[i + 1]] for i in range(k)])
    return groups


def stratified_paired_bootstrap_ratio(
    candidate: Sequence[float | int] | np.ndarray,
    reference: Sequence[float | int] | np.ndarray,
    strata: Sequence[str] | np.ndarray,
    *,
    n_chunks: int | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return `(ratio, ci_lo, ci_hi)` via strictly stratified paired bootstrap.

    When `n_chunks` is `None`, resamples individual blocks within each stratum. When `n_chunks`
    is set (e.g. `92` for `ci95_c92`), partitions each stratum into contiguous chunks proportional
    to stratum size so chunk boundaries never cross strata, resamples chunks within each stratum,
    and aggregates stratum means weighted by original stratum sample counts to prevent unequal
    chunk lengths from causing stratum weight drift.
    """
    cand = _to_1d_ratio_float(candidate, "candidate")
    ref = _to_1d_ratio_float(reference, "reference")
    if cand.shape != ref.shape:
        raise ValueError("candidate and reference must be non-empty 1D arrays of equal shape")
    st = _validate_strata(strata, cand.size)
    _validate_n_boot(n_boot)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ref_mean = float(ref.mean())
        cand_mean = float(cand.mean())
    if not math.isfinite(ref_mean) or ref_mean <= 0.0:
        raise ValueError("reference mean must be finite and strictly positive")
    if not math.isfinite(cand_mean):
        raise ValueError("candidate mean must be finite")

    rng = np.random.default_rng(seed)
    num = np.zeros(n_boot, dtype=np.float64)
    den = np.zeros(n_boot, dtype=np.float64)
    if n_chunks is None:
        uniq = sorted(set(st.tolist()))
        for s in uniq:
            idx = np.flatnonzero(st == s)
            pick = rng.integers(0, idx.size, size=(n_boot, idx.size))
            num += cand[idx][pick].sum(axis=1)
            den += ref[idx][pick].sum(axis=1)
    else:
        for chunks in _stratified_chunk_groups(st, n_chunks):
            ca = np.array([cand[c].sum() for c in chunks], dtype=np.float64)
            cb = np.array([ref[c].sum() for c in chunks], dtype=np.float64)
            cl = np.array([float(c.size) for c in chunks], dtype=np.float64)
            n_s = float(cl.sum())
            k = ca.size
            pick = rng.integers(0, k, size=(n_boot, k))
            w_len = cl[pick].sum(axis=1)
            num += n_s * (ca[pick].sum(axis=1) / w_len)
            den += n_s * (cb[pick].sum(axis=1) / w_len)

    if np.any(den <= 0.0) or not np.all(np.isfinite(den)) or not np.all(np.isfinite(num)):
        raise ValueError(
            "stratified bootstrap ratio produced a non-positive or non-finite denominator"
        )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratios = num / den
        point = cand_mean / ref_mean
    if not np.all(np.isfinite(ratios)) or not math.isfinite(point):
        raise ValueError("stratified bootstrap ratio produced a non-finite value")
    lo = float(np.quantile(ratios, 0.025))
    hi = float(np.quantile(ratios, 0.975))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("stratified bootstrap ratio produced a non-finite bound")
    return (point, lo, hi)


def stratified_paired_bootstrap_diff(
    candidate: Sequence[float | int | bool] | np.ndarray,
    reference: Sequence[float | int | bool] | np.ndarray,
    strata: Sequence[str] | np.ndarray,
    *,
    n_chunks: int | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    scale: float = 1.0,
) -> tuple[float, float, float]:
    """Return `(delta, ci_lo, ci_hi)` via strictly stratified paired bootstrap mean difference."""
    _validate_n_boot(n_boot)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float, np.integer, np.floating))
        or not math.isfinite(float(scale))
    ):
        raise ValueError(f"scale must be finite, got {scale!r}")
    cand = _to_1d_float(candidate, "candidate")
    ref = _to_1d_float(reference, "reference")
    if cand.shape != ref.shape:
        raise ValueError("candidate and reference must have equal shape")
    st = _validate_strata(strata, cand.size)
    scale_f = float(scale)
    diff = cand - ref
    if not np.all(np.isfinite(diff)):
        raise ValueError("stratified bootstrap diff produced a non-finite value")

    rng = np.random.default_rng(seed)
    num = np.zeros(n_boot, dtype=np.float64)
    den = float(cand.size)
    if n_chunks is None:
        uniq = sorted(set(st.tolist()))
        for s in uniq:
            idx = np.flatnonzero(st == s)
            pick = rng.integers(0, idx.size, size=(n_boot, idx.size))
            num += diff[idx][pick].sum(axis=1)
    else:
        for chunks in _stratified_chunk_groups(st, n_chunks):
            cd = np.array([diff[c].sum() for c in chunks], dtype=np.float64)
            cl = np.array([float(c.size) for c in chunks], dtype=np.float64)
            n_s = float(cl.sum())
            k = cd.size
            pick = rng.integers(0, k, size=(n_boot, k))
            w_len = cl[pick].sum(axis=1)
            num += n_s * (cd[pick].sum(axis=1) / w_len)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        boots = (num / den) * scale_f
        point = float(diff.mean()) * scale_f
    if not np.all(np.isfinite(boots)) or not math.isfinite(point):
        raise ValueError("stratified bootstrap diff produced a non-finite value")
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("stratified bootstrap diff produced a non-finite bound")
    return (point, lo, hi)


def exact_mcnemar(
    candidate: Sequence[int | bool] | np.ndarray,
    reference: Sequence[int | bool] | np.ndarray,
) -> McNemarResult:
    """Compute exact two-sided McNemar test in log space using `math.lgamma`.

    Using log-space binomial probabilities with log-sum-exp avoids `2**disc`
    integer-to-float overflow when `disc >= 1024`.
    """
    a = _to_binary_list(candidate, "candidate")
    b = _to_binary_list(reference, "reference")
    if len(a) != len(b):
        raise ValueError("candidate and reference must have equal length")

    n10 = sum(1 for x, y in zip(a, b, strict=True) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b, strict=True) if x == 0 and y == 1)
    disc = n10 + n01
    if disc == 0:
        return McNemarResult(n=len(a), n10=0, n01=0, discordant=0, p_value=1.0)

    k = min(n10, n01)
    log_fact_disc = math.lgamma(disc + 1)
    log2_disc = disc * math.log(2.0)
    log_terms = [
        log_fact_disc - math.lgamma(j + 1) - math.lgamma(disc - j + 1) - log2_disc
        for j in range(k + 1)
    ]
    max_term = max(log_terms)
    log_tail = max_term + math.log(sum(math.exp(t - max_term) for t in log_terms))
    log_two_sided = math.log(2.0) + log_tail
    if log_two_sided >= 0.0:
        p_val = 1.0
    elif log_two_sided < -745.0:
        p_val = 0.0
    else:
        p_val = min(1.0, math.exp(log_two_sided))
    return McNemarResult(n=len(a), n10=n10, n01=n01, discordant=disc, p_value=p_val)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni multiplicity-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    validated: list[float] = []
    for idx, raw in enumerate(p_values):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"p_values[{idx}] must be a float in [0, 1], got {raw!r}")
        p = float(raw)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p_values[{idx}] must be finite and in [0, 1], got {raw!r}")
        validated.append(p)

    order = sorted(range(m), key=lambda i: validated[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * validated[orig_idx]
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = running_max
    return adjusted


def compare_binary_metrics(
    candidate_metrics: Mapping[str, Sequence[int | bool]],
    reference_metrics: Mapping[str, Sequence[int | bool]],
    *,
    metric_names: Sequence[str] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[PairedDelta]:
    """Compare one or more paired binary metrics with bootstrap CIs, McNemar, and Holm-Bonferroni.

    Metric names must be unique non-empty strings so duplicate keys cannot inflate the
    Holm-Bonferroni multiplicity factor. Each returned `PairedDelta.significant_95` reports
    whether the unadjusted paired bootstrap 95% CI excludes 0, independently of `holm_p`.
    """
    if metric_names is None:
        selected = [k for k in candidate_metrics if k in reference_metrics]
    else:
        selected = list(metric_names)
    if not selected:
        raise ValueError("no shared binary metrics found to compare")

    seen_names: set[str] = set()
    for name in selected:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"metric name must be a non-empty string, got {name!r}")
        if name in seen_names:
            raise ValueError(f"duplicate metric name not allowed: {name!r}")
        seen_names.add(name)

    raw_rows: list[tuple[str, list[int], list[int], tuple[float, float, float], McNemarResult]] = []
    for name in selected:
        if name not in candidate_metrics:
            raise ValueError(f"metric {name!r} missing from candidate")
        if name not in reference_metrics:
            raise ValueError(f"metric {name!r} missing from reference")
        cand_bin = _to_binary_list(candidate_metrics[name], f"candidate[{name}]")
        ref_bin = _to_binary_list(reference_metrics[name], f"reference[{name}]")
        boot = paired_bootstrap_diff(cand_bin, ref_bin, n_boot=n_boot, seed=seed, scale=100.0)
        mc = exact_mcnemar(cand_bin, ref_bin)
        raw_rows.append((name, cand_bin, ref_bin, boot, mc))

    adj_ps = holm_bonferroni([row[4].p_value for row in raw_rows])
    deltas: list[PairedDelta] = []
    for (name, cand_bin, ref_bin, (delta, lo, hi), mc), holm_p in zip(
        raw_rows, adj_ps, strict=True
    ):
        cand_pct = (sum(cand_bin) / len(cand_bin)) * 100.0
        ref_pct = (sum(ref_bin) / len(ref_bin)) * 100.0
        deltas.append(
            PairedDelta(
                metric=name,
                n=mc.n,
                candidate_pct=round(cand_pct, 4),
                reference_pct=round(ref_pct, 4),
                delta_pp=round(delta, 4),
                ci_lo_pp=round(lo, 4),
                ci_hi_pp=round(hi, 4),
                n10=mc.n10,
                n01=mc.n01,
                discordant=mc.discordant,
                mcnemar_p=mc.p_value,
                holm_p=holm_p,
                significant_95=bool(lo > 0.0 or hi < 0.0),
            )
        )
    return deltas
