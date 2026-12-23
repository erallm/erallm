"""Site and option data model for unified joint-allocation planning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from erallm_quant.config.guards import (
    VALID_AUX_CODECS,
    VALID_EMBED_CODECS,
    VALID_LM_HEAD_CODECS,
    VALID_TRUNK_CODECS,
    _is_finite_num,
    _is_int,
    _req,
)

VALID_SITE_KINDS: tuple[str, ...] = (
    "ple",
    "lm_head",
    "embed",
    "trunk_l",
    "aux_l",
    "experts_l",
)
VALID_GROUPS: tuple[str, ...] = ("ple", "lm_head", "dense", "experts")
DEFAULT_GROUP_BY_KIND: dict[str, str] = {
    "ple": "ple",
    "lm_head": "lm_head",
    "embed": "dense",
    "trunk_l": "dense",
    "aux_l": "dense",
    "experts_l": "experts",
}
LAYERED_SITE_KINDS: frozenset[str] = frozenset({"trunk_l", "aux_l", "experts_l"})
_KIND_ORDER: dict[str, int] = {k: i for i, k in enumerate(VALID_SITE_KINDS)}
TRELLIS_DIVISOR = 128

_EMPTY_META: Mapping[str, Any] = MappingProxyType({})


def _sanitize_meta_value(value: Any, ctx: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if _is_int(value):
        return int(value)
    if _is_finite_num(value):
        return float(value)
    if isinstance(value, (list, tuple)):
        return tuple(_sanitize_meta_value(v, f"{ctx}[]") for v in value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k in sorted(value):
            _req(isinstance(k, str), f"{ctx}: metadata keys must be strings, got {k!r}")
            out[k] = _sanitize_meta_value(value[k], f"{ctx}.{k}")
        return MappingProxyType(out)
    raise ValueError(f"{ctx}: unsupported metadata value {value!r} ({type(value).__name__})")


def _thaw_meta_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_meta_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_meta_value(v) for v in value]
    return value


def _freeze_metadata(raw: Mapping[str, Any] | None, ctx: str) -> Mapping[str, Any]:
    if raw is None or not raw:
        return _EMPTY_META
    _req(isinstance(raw, Mapping), f"{ctx}: metadata must be a mapping")
    frozen: dict[str, Any] = {}
    for k in sorted(raw):
        _req(isinstance(k, str) and bool(k), f"{ctx}: metadata key must be a non-empty string")
        frozen[k] = _sanitize_meta_value(raw[k], f"{ctx}.{k}")
    return MappingProxyType(frozen)


def shapes_trellis_eligible(matrix_shapes: Sequence[tuple[int, int]]) -> bool:
    """Return True iff every `(out_dim, in_dim)` matrix shape is divisible by 128 on both axes."""
    for idx, shp in enumerate(matrix_shapes):
        _req(
            isinstance(shp, (tuple, list)) and len(shp) == 2,
            f"matrix_shapes[{idx}] must be a 2-tuple (out_dim, in_dim), got {shp!r}",
        )
        out_d, in_d = shp
        _req(
            _is_int(out_d) and out_d > 0 and _is_int(in_d) and in_d > 0,
            f"matrix_shapes[{idx}] dims must be positive ints, got {shp!r}",
        )
        if (out_d % TRELLIS_DIVISOR != 0) or (in_d % TRELLIS_DIVISOR != 0):
            return False
    return True


def allowed_dense_codecs(
    matrix_shapes: Sequence[tuple[int, int]],
    *,
    affine_group_size: int = 64,
    allow_trellis: bool = True,
) -> tuple[str, ...]:
    """Return eligible codecs for a set of matrix shapes (never `trellis-w15` if not % 128 == 0)."""
    _req(
        _is_int(affine_group_size) and affine_group_size > 0,
        f"affine_group_size must be positive int, got {affine_group_size!r}",
    )
    trellis_ok = allow_trellis and shapes_trellis_eligible(matrix_shapes)
    affine_ok = all(int(in_d) % affine_group_size == 0 for _, in_d in matrix_shapes)
    codecs: list[str] = []
    if trellis_ok:
        codecs.append("trellis-w15")
    if affine_ok:
        codecs.append("affine")
    codecs.append("raw")
    return tuple(codecs)


@dataclass(frozen=True)
class SiteOption:
    """One discrete quantization option for a single planner site."""

    option_id: str
    group: str
    disk_bytes: int
    resident_bytes: int
    read_bytes_per_tok: int
    distortion: float
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_META)

    def __post_init__(self) -> None:
        _req(
            isinstance(self.option_id, str) and bool(self.option_id.strip()),
            f"option_id must be a non-empty string, got {self.option_id!r}",
        )
        _req(
            self.group in VALID_GROUPS,
            f"option {self.option_id!r}: group={self.group!r} not in {VALID_GROUPS}",
        )
        for nm in ("disk_bytes", "resident_bytes", "read_bytes_per_tok"):
            val = getattr(self, nm)
            _req(
                _is_int(val) and val >= 0,
                f"option {self.option_id!r}: {nm} must be int >= 0, got {val!r}",
            )
        _req(
            _is_finite_num(self.distortion) and float(self.distortion) >= 0.0,
            f"option {self.option_id!r}: distortion must be finite >= 0, got {self.distortion!r}",
        )
        object.__setattr__(self, "distortion", float(self.distortion))
        object.__setattr__(
            self,
            "metadata",
            _freeze_metadata(self.metadata, f"option[{self.option_id!r}].metadata"),
        )

    @property
    def codec(self) -> str | None:
        raw = self.metadata.get("codec")
        return str(raw) if isinstance(raw, str) else None

    @property
    def units(self) -> int | None:
        raw = self.metadata.get("units")
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None

    @property
    def ple_bits(self) -> int | None:
        raw = self.metadata.get("ple_bits")
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None

    @property
    def bits(self) -> int | None:
        raw = self.metadata.get("bits")
        if raw is None:
            raw = self.metadata.get("embed_bits")
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None

    @property
    def group_size(self) -> int | None:
        raw = self.metadata.get("group_size")
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "option_id": self.option_id,
            "group": self.group,
            "disk_bytes": int(self.disk_bytes),
            "resident_bytes": int(self.resident_bytes),
            "read_bytes_per_tok": int(self.read_bytes_per_tok),
            "distortion": float(self.distortion),
            "metadata": _thaw_meta_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SiteOption:
        _req(isinstance(raw, Mapping), "SiteOption must be a JSON object")
        allowed = {
            "option_id",
            "group",
            "disk_bytes",
            "resident_bytes",
            "read_bytes_per_tok",
            "distortion",
            "metadata",
        }
        unknown = sorted(set(raw) - allowed)
        _req(not unknown, f"SiteOption has unknown keys: {unknown}")
        for req in (
            "option_id",
            "group",
            "disk_bytes",
            "resident_bytes",
            "read_bytes_per_tok",
            "distortion",
        ):
            _req(req in raw, f"SiteOption missing required key {req!r}")
        return cls(
            option_id=raw["option_id"],
            group=raw["group"],
            disk_bytes=raw["disk_bytes"],
            resident_bytes=raw["resident_bytes"],
            read_bytes_per_tok=raw["read_bytes_per_tok"],
            distortion=raw["distortion"],
            metadata=raw.get("metadata") or {},
        )


@dataclass(frozen=True)
class Site:
    """One allocatable model component (PLE, lm_head, embed, trunk_l, aux_l, or experts_l)."""

    site_id: str
    kind: str
    group: str
    options: tuple[SiteOption, ...]
    layer_idx: int | None = None
    fisher_weight: float | None = None
    matrix_shapes: tuple[tuple[int, int], ...] = ()
    tied_with: str | None = None

    def __post_init__(self) -> None:
        _req(
            isinstance(self.site_id, str) and bool(self.site_id.strip()),
            f"site_id must be a non-empty string, got {self.site_id!r}",
        )
        _req(
            self.kind in VALID_SITE_KINDS,
            f"site {self.site_id!r}: kind={self.kind!r} not in {VALID_SITE_KINDS}",
        )
        _req(
            self.group in VALID_GROUPS,
            f"site {self.site_id!r}: group={self.group!r} not in {VALID_GROUPS}",
        )
        exp_group = DEFAULT_GROUP_BY_KIND[self.kind]
        _req(
            self.group == exp_group,
            f"site {self.site_id!r}: kind={self.kind!r} requires group={exp_group!r}, got {self.group!r}",
        )
        if self.kind in LAYERED_SITE_KINDS:
            _req(
                isinstance(self.layer_idx, int)
                and not isinstance(self.layer_idx, bool)
                and self.layer_idx >= 0,
                f"site {self.site_id!r}: layered kind={self.kind!r} requires layer_idx >= 0, got {self.layer_idx!r}",
            )
        else:
            _req(
                self.layer_idx is None,
                f"site {self.site_id!r}: non-layered kind={self.kind!r} must have layer_idx=None",
            )
        if self.fisher_weight is not None:
            _req(
                _is_finite_num(self.fisher_weight) and float(self.fisher_weight) > 0.0,
                f"site {self.site_id!r}: fisher_weight must be finite > 0 or None, got {self.fisher_weight!r}",
            )
            object.__setattr__(self, "fisher_weight", float(self.fisher_weight))

        norm_shapes: list[tuple[int, int]] = []
        for idx, shp in enumerate(self.matrix_shapes):
            _req(
                isinstance(shp, (tuple, list)) and len(shp) == 2,
                f"site {self.site_id!r}: matrix_shapes[{idx}] must be (out_dim, in_dim)",
            )
            od, idim = shp
            _req(
                _is_int(od) and od > 0 and _is_int(idim) and idim > 0,
                f"site {self.site_id!r}: matrix_shapes[{idx}] dims must be positive ints",
            )
            norm_shapes.append((int(od), int(idim)))
        object.__setattr__(self, "matrix_shapes", tuple(norm_shapes))

        if self.tied_with is not None:
            _req(
                isinstance(self.tied_with, str) and bool(self.tied_with.strip()),
                f"site {self.site_id!r}: tied_with must be a non-empty string or None",
            )
            _req(
                self.kind in ("embed", "lm_head"),
                f"site {self.site_id!r}: tied_with only valid for embed/lm_head sites",
            )
            _req(
                self.tied_with != self.site_id,
                f"site {self.site_id!r}: tied_with cannot reference itself",
            )

        opts = tuple(self.options)
        _req(len(opts) >= 1, f"site {self.site_id!r}: options must be non-empty")
        seen_ids: set[str] = set()
        trellis_ok = shapes_trellis_eligible(self.matrix_shapes) if self.matrix_shapes else True
        for opt in opts:
            _req(isinstance(opt, SiteOption), f"site {self.site_id!r}: invalid option {opt!r}")
            _req(
                opt.option_id not in seen_ids,
                f"site {self.site_id!r}: duplicate option_id {opt.option_id!r}",
            )
            seen_ids.add(opt.option_id)
            _req(
                opt.group == self.group,
                f"site {self.site_id!r}: option {opt.option_id!r} group={opt.group!r} != site group={self.group!r}",
            )
            codec = opt.codec
            if codec == "trellis-w15":
                _req(
                    trellis_ok,
                    f"site {self.site_id!r}: option {opt.option_id!r} uses trellis-w15 but "
                    f"matrix_shapes={list(self.matrix_shapes)} are not all divisible by {TRELLIS_DIVISOR}",
                )
            if codec == "affine" and self.matrix_shapes and opt.group_size is not None:
                gs = opt.group_size
                _req(gs > 0, f"site {self.site_id!r}: option {opt.option_id!r} invalid group_size")
                bad_in = [idim for _, idim in self.matrix_shapes if idim % gs != 0]
                _req(
                    not bad_in,
                    f"site {self.site_id!r}: option {opt.option_id!r} affine group_size={gs} "
                    f"incompatible with in_dims {bad_in}",
                )
            if self.kind == "aux_l" and codec is not None:
                _req(
                    codec in VALID_AUX_CODECS,
                    f"site {self.site_id!r}: aux_l option {opt.option_id!r} codec={codec!r} not in {VALID_AUX_CODECS}",
                )
            if self.kind == "trunk_l" and codec is not None:
                _req(
                    codec in VALID_TRUNK_CODECS,
                    f"site {self.site_id!r}: trunk_l option {opt.option_id!r} codec={codec!r} not in {VALID_TRUNK_CODECS}",
                )
            if self.kind == "lm_head" and codec is not None:
                _req(
                    codec in VALID_LM_HEAD_CODECS,
                    f"site {self.site_id!r}: lm_head option {opt.option_id!r} codec={codec!r} not in {VALID_LM_HEAD_CODECS}",
                )
            if self.kind == "embed":
                if codec is not None:
                    _req(
                        codec in VALID_EMBED_CODECS,
                        f"site {self.site_id!r}: embed option {opt.option_id!r} codec={codec!r} not in {VALID_EMBED_CODECS}",
                    )
                for bkey in ("bits", "embed_bits"):
                    if bkey in opt.metadata:
                        eb = opt.metadata[bkey]
                        _req(
                            _is_int(eb) and eb >= 1,
                            f"site {self.site_id!r}: embed option {opt.option_id!r} invalid {bkey}={eb!r}",
                        )
                        if codec is not None and codec != "affine":
                            raise ValueError(
                                f"site {self.site_id!r}: embed option {opt.option_id!r} sets {bkey}={eb!r} "
                                f"with non-affine codec={codec!r}"
                            )
            if self.kind == "ple" and "ple_bits" in opt.metadata:
                pb = opt.metadata["ple_bits"]
                _req(
                    _is_int(pb) and pb >= 1,
                    f"site {self.site_id!r}: ple option {opt.option_id!r} invalid ple_bits={pb!r}",
                )
            if self.kind == "experts_l" and "units" in opt.metadata:
                u = opt.metadata["units"]
                _req(
                    _is_int(u) and u >= 1,
                    f"site {self.site_id!r}: experts_l option {opt.option_id!r} invalid units={u!r}",
                )
        object.__setattr__(self, "options", opts)

    @property
    def trellis_eligible(self) -> bool:
        return shapes_trellis_eligible(self.matrix_shapes) if self.matrix_shapes else True

    def option_by_id(self, option_id: str) -> SiteOption:
        for opt in self.options:
            if opt.option_id == option_id:
                return opt
        raise KeyError(f"site {self.site_id!r}: unknown option_id {option_id!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "site_id": self.site_id,
            "kind": self.kind,
            "group": self.group,
            "layer_idx": self.layer_idx,
            "fisher_weight": self.fisher_weight,
            "matrix_shapes": [list(s) for s in self.matrix_shapes],
            "options": [opt.to_dict() for opt in self.options],
        }
        if self.tied_with is not None:
            out["tied_with"] = self.tied_with
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Site:
        _req(isinstance(raw, Mapping), "Site must be a JSON object")
        allowed = {
            "site_id",
            "kind",
            "group",
            "layer_idx",
            "fisher_weight",
            "matrix_shapes",
            "tied_with",
            "options",
        }
        unknown = sorted(set(raw) - allowed)
        _req(not unknown, f"Site has unknown keys: {unknown}")
        for req in ("site_id", "kind", "group", "options"):
            _req(req in raw, f"Site missing required key {req!r}")
        raw_opts = raw["options"]
        _req(isinstance(raw_opts, list), f"site {raw['site_id']!r}: options must be a list")
        raw_shapes = raw.get("matrix_shapes") or []
        _req(isinstance(raw_shapes, list), f"site {raw['site_id']!r}: matrix_shapes must be a list")
        return cls(
            site_id=raw["site_id"],
            kind=raw["kind"],
            group=raw["group"],
            layer_idx=raw.get("layer_idx"),
            fisher_weight=raw.get("fisher_weight"),
            matrix_shapes=tuple((s[0], s[1]) for s in raw_shapes),
            tied_with=raw.get("tied_with"),
            options=tuple(SiteOption.from_dict(o) for o in raw_opts),
        )


def canonical_site_sort_key(site: Site) -> tuple[int, int, str]:
    """Deterministic canonical ordering key for sites in a CurveBank."""
    return (
        _KIND_ORDER[site.kind],
        -1 if site.layer_idx is None else int(site.layer_idx),
        site.site_id,
    )


def collapse_tied_embeddings(
    sites: Sequence[Site],
    *,
    keep_kind: str = "lm_head",
) -> tuple[Site, ...]:
    """Collapse separate `embed` and `lm_head` sites into one tied site so bytes are never double-counted."""
    _req(
        keep_kind in ("lm_head", "embed"),
        f"keep_kind must be 'lm_head' or 'embed', got {keep_kind!r}",
    )
    embed_sites = [s for s in sites if s.kind == "embed"]
    lm_sites = [s for s in sites if s.kind == "lm_head"]
    if len(embed_sites) > 1 or len(lm_sites) > 1:
        raise ValueError(
            f"expected at most one embed and one lm_head site, got {len(embed_sites)} embed / {len(lm_sites)} lm_head"
        )
    if not embed_sites or not lm_sites:
        return tuple(sites)
    keep = lm_sites[0] if keep_kind == "lm_head" else embed_sites[0]
    drop = embed_sites[0] if keep_kind == "lm_head" else lm_sites[0]
    if keep.tied_with is not None and keep.tied_with != drop.site_id:
        raise ValueError(
            f"site {keep.site_id!r} already tied_with={keep.tied_with!r} != {drop.site_id!r}"
        )
    collapsed = Site(
        site_id=keep.site_id,
        kind=keep.kind,
        group=keep.group,
        options=keep.options,
        layer_idx=None,
        fisher_weight=keep.fisher_weight,
        matrix_shapes=keep.matrix_shapes or drop.matrix_shapes,
        tied_with=drop.site_id,
    )
    out: list[Site] = []
    for s in sites:
        if s.site_id == drop.site_id:
            continue
        out.append(collapsed if s.site_id == keep.site_id else s)
    return tuple(out)


def _decimal_power_weights(
    fisher_vals: Sequence[float],
    req_rho: float,
) -> tuple[dict[int, Fraction], Fraction]:
    """Compute normalized `f_i^rho / mean(f_j^rho)` using high-precision Decimal (no FP64 under/overflow)."""
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.Emin = -999_999
        ctx.Emax = 999_999
        decs = [Decimal.from_float(v) for v in fisher_vals]
        max_d = max(decs)
        rho_d = Decimal.from_float(req_rho)
        ln_max = max_d.ln()
        raw: list[Decimal] = []
        dec_underflow = False
        for d in decs:
            exponent = (d.ln() - ln_max) * rho_d
            if exponent < Decimal("-2000000"):
                raw.append(Decimal(0))
                dec_underflow = True
            else:
                rv = exponent.exp()
                if rv <= 0:
                    dec_underflow = True
                raw.append(rv)
        mean_d = sum(raw, Decimal(0)) / Decimal(len(raw))
        _req(mean_d.is_finite() and mean_d > 0, f"degenerate Fisher weights at rho={req_rho}")
        rel_err = Fraction(1) if dec_underflow else Fraction(1, 10**50)
        return {i: Fraction(rv / mean_d) for i, rv in enumerate(raw)}, rel_err


def compute_site_weights_exact(
    sites: Sequence[Site],
    rho: float,
) -> tuple[dict[str, Fraction], bool, bool, Fraction]:
    """Compute per-site exact rational weights `w_i(rho)` immune to float64 underflow/overflow.

    Returns `(weights_by_site_id, fisher_available, rho_forced_zero, max_rel_weight_err)`.
    - For integer `rho` (`0 <= rho <= 16`): exact `Fraction` powers (`max_rel_weight_err == 0`).
    - For non-integer `rho` without float64 underflow/overflow: exact `Fraction` of normalized
      float64 weights (`max_rel_weight_err == 0`, bit-compatible with `compute_site_weights`).
    - For non-integer `rho` (or `rho > 16`) with float64 underflow/overflow: 60-digit `Decimal`
      normalized weights with conservative relative error bound.
    """
    _req(
        _is_finite_num(rho) and float(rho) >= 0.0,
        f"rho must be finite >= 0.0, got {rho!r}",
    )
    req_rho = float(rho)
    layered = [s for s in sites if s.kind in LAYERED_SITE_KINDS]
    fisher_targets = layered if layered else list(sites)
    fisher_available = bool(fisher_targets) and all(
        s.fisher_weight is not None and math.isfinite(s.fisher_weight) and s.fisher_weight > 0.0
        for s in fisher_targets
    )
    if not fisher_available or req_rho == 0.0:
        rho_forced_zero = (req_rho != 0.0) and (not fisher_available)
        return (
            {s.site_id: Fraction(1) for s in sites},
            fisher_available,
            rho_forced_zero,
            Fraction(0),
        )

    by_kind: dict[str, list[Site]] = {}
    for s in sites:
        by_kind.setdefault(s.kind, []).append(s)

    weights: dict[str, Fraction] = {}
    max_rel_err = Fraction(0)
    is_small_int_rho = req_rho.is_integer() and 1 <= int(req_rho) <= 16
    int_rho = int(req_rho) if is_small_int_rho else 0

    for kind, kind_sites in by_kind.items():
        if kind not in LAYERED_SITE_KINDS or len(kind_sites) == 1:
            for s in kind_sites:
                weights[s.site_id] = Fraction(1)
            continue
        f_vals: list[float] = []
        for s in kind_sites:
            assert s.fisher_weight is not None
            f_vals.append(float(s.fisher_weight))

        if is_small_int_rho:
            raw_fracs = [Fraction(v) ** int_rho for v in f_vals]
            sum_frac = sum(raw_fracs, Fraction(0))
            _req(sum_frac > 0, f"degenerate Fisher weights for kind={kind!r} at rho={req_rho}")
            n_k = len(raw_fracs)
            for s, rv in zip(kind_sites, raw_fracs, strict=True):
                weights[s.site_id] = (rv * n_k) / sum_frac
            continue

        max_f = max(f_vals)
        log_max = math.log(max_f)
        raw_f64: list[float] = []
        under_or_over = False
        for v in f_vals:
            ratio = v / max_f
            if ratio > 0.0 and math.isfinite(ratio):
                try:
                    rv_f = ratio**req_rho
                except OverflowError:
                    rv_f = float("inf")
            else:
                log_scaled = req_rho * (math.log(v) - log_max)
                rv_f = math.exp(log_scaled) if log_scaled > -745.0 else 0.0
            if not math.isfinite(rv_f) or rv_f <= 0.0:
                under_or_over = True
                break
            raw_f64.append(rv_f)

        if not under_or_over:
            mean_val = sum(raw_f64) / float(len(raw_f64))
            if math.isfinite(mean_val) and mean_val > 0.0:
                norm_ok = True
                w_f64: list[float] = []
                for rv_f in raw_f64:
                    wi = rv_f / mean_val
                    if not math.isfinite(wi) or wi <= 0.0:
                        norm_ok = False
                        break
                    w_f64.append(wi)
                if norm_ok:
                    for s, wi in zip(kind_sites, w_f64, strict=True):
                        weights[s.site_id] = Fraction(wi)
                    continue

        dec_w, dec_err = _decimal_power_weights(f_vals, req_rho)
        for idx, s in enumerate(kind_sites):
            weights[s.site_id] = dec_w[idx]
        max_rel_err = max(max_rel_err, dec_err)

    return weights, True, False, max_rel_err


def compute_site_weights(
    sites: Sequence[Site],
    rho: float,
) -> tuple[dict[str, float], bool, bool]:
    """Compute per-site layer weights `w_i(rho)` with graceful fallback to `rho=0.0` when Fisher is missing.

    Returns `(weights_by_site_id, fisher_available, rho_forced_zero)`.
    """
    exact_w, fisher_available, rho_forced_zero, _ = compute_site_weights_exact(sites, rho)
    out: dict[str, float] = {}
    for sid, wf in exact_w.items():
        try:
            out[sid] = float(wf)
        except OverflowError:
            out[sid] = float("inf")
    return out, fisher_available, rho_forced_zero
