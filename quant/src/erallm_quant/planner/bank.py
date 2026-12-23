"""Content-addressed `CurveBank` JSON container with monotone Pareto pruning."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from erallm_quant._io import atomic_write_text
from erallm_quant.config.guards import (
    _is_int,
    _req,
    check_read_path,
    check_write_path_strict,
)

from .sites import (
    LAYERED_SITE_KINDS,
    Site,
    SiteOption,
    _freeze_metadata,
    _thaw_meta_value,
    canonical_site_sort_key,
)

CURVE_BANK_SCHEMA_VERSION = 1
_EMPTY_META: Mapping[str, Any] = MappingProxyType({})


def _reject_nonstandard_json(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not allowed in CurveBank: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key {k!r} in CurveBank")
        obj[k] = v
    return obj


def _option_sort_key(opt: SiteOption) -> tuple[int, int, int, float, str]:
    return (
        int(opt.disk_bytes),
        int(opt.resident_bytes),
        int(opt.read_bytes_per_tok),
        float(opt.distortion),
        opt.option_id,
    )


def pareto_prune_options(
    options: Sequence[SiteOption],
    *,
    include_resident: bool = True,
    include_read: bool = True,
) -> tuple[SiteOption, ...]:
    """Remove strictly dominated (and duplicate-profile) options while preserving Pareto frontier.

    An option `b` is pruned when another option `a` is `<=` in every active resource metric
    (`disk_bytes`, optionally `resident_bytes` and `read_bytes_per_tok`) AND `<=` in `distortion`,
    with at least one strict inequality (or exact tie broken by lexicographically smaller
    `option_id`). When only `disk_bytes` is active, the returned options have strictly increasing
    `disk_bytes` and strictly decreasing `distortion`.
    """
    _req(len(options) >= 1, "pareto_prune_options requires at least one option")
    ordered = sorted(options, key=_option_sort_key)

    if not include_resident and not include_read:
        kept_1d: list[SiteOption] = []
        best_d = float("inf")
        for opt in ordered:
            # Ordered by increasing disk_bytes, then increasing distortion, then option_id.
            # Any subsequent option with distortion >= best_d is dominated by an earlier option.
            if opt.distortion < best_d:
                kept_1d.append(opt)
                best_d = opt.distortion
        return tuple(kept_1d)

    kept: list[SiteOption] = []
    for cand in ordered:
        dominated = False
        for prev in kept:
            if prev.disk_bytes <= cand.disk_bytes and prev.distortion <= cand.distortion:
                res_ok = (not include_resident) or (prev.resident_bytes <= cand.resident_bytes)
                read_ok = (not include_read) or (prev.read_bytes_per_tok <= cand.read_bytes_per_tok)
                if res_ok and read_ok:
                    dominated = True
                    break
        if not dominated:
            kept.append(cand)
    return tuple(kept)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True)
class CurveBank:
    """Deterministic, SHA-256 content-addressed curve bank holding per-site distortion/footprint curves."""

    model_id: str
    architecture: str
    n_layers: int
    total_params: int
    sites: tuple[Site, ...]
    fixed_disk_bytes: int = 0
    fixed_resident_bytes: int = 0
    fixed_read_bytes_per_tok: int = 0
    tied_embeddings: bool = False
    schema_version: int = CURVE_BANK_SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_META)
    pruned_option_count: int = field(default=0, init=False, repr=False, compare=False)
    bank_sha256: str = field(default="", init=False)

    def __post_init__(self) -> None:
        _req(
            _is_int(self.schema_version) and self.schema_version == CURVE_BANK_SCHEMA_VERSION,
            f"CurveBank schema_version must be {CURVE_BANK_SCHEMA_VERSION}, got {self.schema_version!r}",
        )
        _req(
            isinstance(self.model_id, str) and bool(self.model_id.strip()),
            f"model_id must be a non-empty string, got {self.model_id!r}",
        )
        _req(
            isinstance(self.architecture, str) and bool(self.architecture.strip()),
            f"architecture must be a non-empty string, got {self.architecture!r}",
        )
        _req(
            _is_int(self.n_layers) and self.n_layers >= 1,
            f"n_layers must be >= 1, got {self.n_layers!r}",
        )
        _req(
            _is_int(self.total_params) and self.total_params >= 1,
            f"total_params must be >= 1, got {self.total_params!r}",
        )
        for nm in ("fixed_disk_bytes", "fixed_resident_bytes", "fixed_read_bytes_per_tok"):
            val = getattr(self, nm)
            _req(_is_int(val) and val >= 0, f"{nm} must be int >= 0, got {val!r}")
        _req(isinstance(self.tied_embeddings, bool), "tied_embeddings must be bool")
        object.__setattr__(
            self,
            "metadata",
            _freeze_metadata(self.metadata, "CurveBank.metadata"),
        )

        raw_sites = tuple(self.sites)
        _req(len(raw_sites) >= 1, "CurveBank must contain at least one site")

        seen_ids: set[str] = set()
        seen_kind_layer: set[tuple[str, int | None]] = set()
        pruned_sites: list[Site] = []
        pruned_total = 0
        for s in raw_sites:
            _req(isinstance(s, Site), f"CurveBank.sites entry must be Site, got {s!r}")
            _req(s.site_id not in seen_ids, f"CurveBank duplicate site_id {s.site_id!r}")
            seen_ids.add(s.site_id)
            if s.kind in LAYERED_SITE_KINDS:
                assert s.layer_idx is not None
                _req(
                    0 <= s.layer_idx < self.n_layers,
                    f"site {s.site_id!r}: layer_idx={s.layer_idx} out of range [0, {self.n_layers})",
                )
            kl = (s.kind, s.layer_idx)
            _req(
                kl not in seen_kind_layer,
                f"CurveBank duplicate site for (kind={s.kind!r}, layer_idx={s.layer_idx!r})",
            )
            seen_kind_layer.add(kl)
            pruned_opts = pareto_prune_options(
                s.options,
                include_resident=True,
                include_read=True,
            )
            pruned_total += len(s.options) - len(pruned_opts)
            pruned_sites.append(
                Site(
                    site_id=s.site_id,
                    kind=s.kind,
                    group=s.group,
                    options=pruned_opts,
                    layer_idx=s.layer_idx,
                    fisher_weight=s.fisher_weight,
                    matrix_shapes=s.matrix_shapes,
                    tied_with=s.tied_with,
                )
            )

        # Prevent double-counting when tied_embeddings is declared or a site declares tied_with.
        has_embed = any(s.kind == "embed" for s in pruned_sites)
        has_lm_head = any(s.kind == "lm_head" for s in pruned_sites)
        if self.tied_embeddings:
            _req(
                not (has_embed and has_lm_head),
                "CurveBank with tied_embeddings=True must collapse embed and lm_head into a single site",
            )
        for s in pruned_sites:
            if s.tied_with is not None:
                _req(
                    s.tied_with not in seen_ids,
                    f"site {s.site_id!r} declares tied_with={s.tied_with!r}, "
                    f"which is also present in CurveBank (would double-count bytes)",
                )

        ordered_sites = tuple(sorted(pruned_sites, key=canonical_site_sort_key))
        object.__setattr__(self, "sites", ordered_sites)
        object.__setattr__(self, "pruned_option_count", pruned_total)
        digest = hashlib.sha256(_canonical_json_bytes(self._canonical_payload())).hexdigest()
        object.__setattr__(self, "bank_sha256", digest)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "model_id": self.model_id,
            "architecture": self.architecture,
            "n_layers": int(self.n_layers),
            "total_params": int(self.total_params),
            "fixed_disk_bytes": int(self.fixed_disk_bytes),
            "fixed_resident_bytes": int(self.fixed_resident_bytes),
            "fixed_read_bytes_per_tok": int(self.fixed_read_bytes_per_tok),
            "tied_embeddings": bool(self.tied_embeddings),
            "metadata": _thaw_meta_value(self.metadata),
            "sites": [s.to_dict() for s in self.sites],
        }

    @property
    def has_ple(self) -> bool:
        return any(s.kind == "ple" for s in self.sites)

    @property
    def has_moe(self) -> bool:
        return any(s.kind == "experts_l" for s in self.sites)

    @property
    def fisher_available(self) -> bool:
        layered = [s for s in self.sites if s.kind in LAYERED_SITE_KINDS]
        targets = layered if layered else list(self.sites)
        return bool(targets) and all(s.fisher_weight is not None for s in targets)

    def site_by_id(self, site_id: str) -> Site:
        for s in self.sites:
            if s.site_id == site_id:
                return s
        raise KeyError(f"CurveBank: unknown site_id {site_id!r}")

    def sites_by_kind(self, kind: str) -> tuple[Site, ...]:
        return tuple(s for s in self.sites if s.kind == kind)

    def to_dict(self) -> dict[str, Any]:
        payload = self._canonical_payload()
        payload["bank_sha256"] = self.bank_sha256
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"

    def save(
        self,
        path: str | Path,
        *,
        allowed_write_roots: Iterable[str | Path] = (),
    ) -> Path:
        return save_curve_bank(self, path, allowed_write_roots=allowed_write_roots)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CurveBank:
        _req(isinstance(raw, Mapping), "CurveBank JSON must be an object")
        allowed = {
            "schema_version",
            "model_id",
            "architecture",
            "n_layers",
            "total_params",
            "fixed_disk_bytes",
            "fixed_resident_bytes",
            "fixed_read_bytes_per_tok",
            "tied_embeddings",
            "metadata",
            "sites",
            "bank_sha256",
        }
        unknown = sorted(set(raw) - allowed)
        _req(not unknown, f"CurveBank has unknown keys: {unknown}")
        for req in ("model_id", "architecture", "n_layers", "total_params", "sites"):
            _req(req in raw, f"CurveBank missing required key {req!r}")
        raw_sites = raw["sites"]
        _req(isinstance(raw_sites, list), "CurveBank.sites must be a JSON array")
        bank = cls(
            schema_version=raw.get("schema_version", CURVE_BANK_SCHEMA_VERSION),
            model_id=raw["model_id"],
            architecture=raw["architecture"],
            n_layers=raw["n_layers"],
            total_params=raw["total_params"],
            fixed_disk_bytes=raw.get("fixed_disk_bytes", 0),
            fixed_resident_bytes=raw.get("fixed_resident_bytes", 0),
            fixed_read_bytes_per_tok=raw.get("fixed_read_bytes_per_tok", 0),
            tied_embeddings=raw.get("tied_embeddings", False),
            metadata=raw.get("metadata") or {},
            sites=tuple(Site.from_dict(s) for s in raw_sites),
        )
        claimed_sha = raw.get("bank_sha256")
        if claimed_sha is not None:
            _req(
                isinstance(claimed_sha, str) and claimed_sha == bank.bank_sha256,
                f"CurveBank bank_sha256 mismatch: claimed={claimed_sha!r} != computed={bank.bank_sha256!r}",
            )
        return bank

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        allowed_read_roots: Iterable[str | Path] = (),
    ) -> CurveBank:
        return load_curve_bank(path, allowed_read_roots=allowed_read_roots)


def save_curve_bank(
    bank: CurveBank,
    path: str | Path,
    *,
    allowed_write_roots: Iterable[str | Path] = (),
) -> Path:
    """Atomically serialize a `CurveBank` to deterministic JSON with SHA-256 checksum."""
    _req(isinstance(bank, CurveBank), "bank must be a CurveBank")
    target = Path(path).expanduser()
    roots = tuple(allowed_write_roots)
    if roots:
        target = check_write_path_strict(
            target, allowed_write_roots=roots, field_name="curve_bank_path"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, bank.to_json())
    return target


def load_curve_bank(
    path: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> CurveBank:
    """Load and fail-closed verify a content-addressed `CurveBank` JSON file."""
    target = Path(path).expanduser()
    roots = tuple(allowed_read_roots)
    if roots:
        target = check_read_path(target, roots, "curve_bank_path")
    if not target.is_file():
        raise FileNotFoundError(f"CurveBank file not found: {target}")
    raw = json.loads(
        target.read_text(encoding="utf-8"),
        parse_constant=_reject_nonstandard_json,
        object_pairs_hook=_reject_duplicate_json_keys,
    )
    return CurveBank.from_dict(raw)
