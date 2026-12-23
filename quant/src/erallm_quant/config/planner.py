"""Typed `schema_version=3` planner configuration, tagged provenance, and fail-closed binding checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .guards import (
    VALID_AUX_CODECS,
    VALID_EMBED_BITS,
    VALID_EMBED_CODECS,
    VALID_LM_HEAD_CODECS,
    VALID_PLANNER_PROVENANCE_KINDS,
    VALID_PLE_BITS,
    VALID_TRUNK_CODECS,
    _check_keys,
    _is_finite_num,
    _is_int,
    _req,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PLANNER_GROUPS: tuple[str, ...] = ("ple", "lm_head", "dense", "experts")
_PLANNER_CAP_KEYS: tuple[str, ...] = (
    "disk_budget_bytes",
    "resident_cap_bytes",
    "read_cap_bytes_per_tok",
)
_PLANNER_RHOS: tuple[float, ...] = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class PlannerConfig:
    """Typed `schema_version=3` joint-allocation planner section with tagged provenance digest."""

    plan_sha256: str
    provenance_kind: str = "curve_bank"
    provenance_sha256: str = ""
    bank_sha256: str | None = None
    units_by_layer: tuple[int, ...] | None = None
    trunk_codecs: tuple[str, ...] | None = None
    aux_codecs: tuple[str, ...] | None = None
    lm_head_codec: str | None = None
    embed_codec: str | None = None
    embed_bits: int | None = None
    embed_group_size: int | None = None
    ple_bits: int | None = None
    kappa: tuple[tuple[str, float], ...] = ()
    rho: float = 0.0
    budget_caps: tuple[tuple[str, int | None], ...] = ()

    def __post_init__(self) -> None:
        _req(
            isinstance(self.plan_sha256, str)
            and _SHA256_HEX_RE.match(self.plan_sha256) is not None,
            f"planner.plan_sha256 must be a 64-char lowercase hex SHA-256, got {self.plan_sha256!r}",
        )
        _req(
            isinstance(self.provenance_kind, str)
            and self.provenance_kind in VALID_PLANNER_PROVENANCE_KINDS,
            f"planner.provenance_kind={self.provenance_kind!r} not in {VALID_PLANNER_PROVENANCE_KINDS}",
        )
        if self.provenance_sha256 == "" and self.bank_sha256 is not None:
            _req(
                self.provenance_kind == "curve_bank",
                f"planner.bank_sha256 cannot be used when provenance_kind={self.provenance_kind!r}",
            )
            object.__setattr__(self, "provenance_sha256", self.bank_sha256)
        _req(
            isinstance(self.provenance_sha256, str)
            and _SHA256_HEX_RE.match(self.provenance_sha256) is not None,
            f"planner.provenance_sha256 must be a 64-char lowercase hex SHA-256, got {self.provenance_sha256!r}",
        )
        if self.provenance_kind == "curve_bank":
            if self.bank_sha256 is None:
                object.__setattr__(self, "bank_sha256", self.provenance_sha256)
            else:
                _req(
                    isinstance(self.bank_sha256, str)
                    and _SHA256_HEX_RE.match(self.bank_sha256) is not None,
                    f"planner.bank_sha256 must be a 64-char lowercase hex SHA-256, got {self.bank_sha256!r}",
                )
                _req(
                    self.bank_sha256 == self.provenance_sha256,
                    "planner.bank_sha256 conflicts with planner.provenance_sha256",
                )
        else:
            _req(
                self.bank_sha256 is None,
                f"planner.bank_sha256 must be null when provenance_kind={self.provenance_kind!r}",
            )

        if self.units_by_layer is not None:
            _req(
                isinstance(self.units_by_layer, tuple)
                and len(self.units_by_layer) >= 1
                and all(_is_int(u) and u > 0 for u in self.units_by_layer),
                "planner.units_by_layer must be a non-empty tuple of positive ints or null",
            )
        if self.trunk_codecs is not None:
            _req(
                isinstance(self.trunk_codecs, tuple)
                and len(self.trunk_codecs) >= 1
                and all(isinstance(c, str) and c in VALID_TRUNK_CODECS for c in self.trunk_codecs),
                f"planner.trunk_codecs entries must be in {VALID_TRUNK_CODECS}",
            )
        if self.aux_codecs is not None:
            _req(
                isinstance(self.aux_codecs, tuple)
                and len(self.aux_codecs) >= 1
                and all(isinstance(c, str) and c in VALID_AUX_CODECS for c in self.aux_codecs),
                f"planner.aux_codecs entries must be in {VALID_AUX_CODECS}",
            )
        if self.lm_head_codec is not None:
            _req(
                isinstance(self.lm_head_codec, str) and self.lm_head_codec in VALID_LM_HEAD_CODECS,
                f"planner.lm_head_codec={self.lm_head_codec!r} not in {VALID_LM_HEAD_CODECS}",
            )
        if self.embed_codec is not None:
            _req(
                isinstance(self.embed_codec, str) and self.embed_codec in VALID_EMBED_CODECS,
                f"planner.embed_codec={self.embed_codec!r} not in {VALID_EMBED_CODECS}",
            )
        if self.embed_bits is not None:
            _req(
                _is_int(self.embed_bits) and self.embed_bits in VALID_EMBED_BITS,
                f"planner.embed_bits must be in {VALID_EMBED_BITS} or null, got {self.embed_bits!r}",
            )
            _req(
                self.embed_codec is None or self.embed_codec == "affine",
                f"planner.embed_bits={self.embed_bits!r} conflicts with planner.embed_codec={self.embed_codec!r}",
            )
        if self.embed_group_size is not None:
            _req(
                _is_int(self.embed_group_size) and self.embed_group_size > 0,
                f"planner.embed_group_size must be positive int or null, got {self.embed_group_size!r}",
            )
            _req(
                self.embed_codec is None or self.embed_codec == "affine",
                f"planner.embed_group_size={self.embed_group_size!r} conflicts with "
                f"planner.embed_codec={self.embed_codec!r}",
            )
        if self.ple_bits is not None:
            _req(
                _is_int(self.ple_bits) and self.ple_bits in VALID_PLE_BITS,
                f"planner.ple_bits must be in {VALID_PLE_BITS} or null, got {self.ple_bits!r}",
            )
        _req(isinstance(self.kappa, tuple), "planner.kappa must be a mapping of group weights")
        seen_k: set[str] = set()
        for item in self.kappa:
            _req(isinstance(item, tuple) and len(item) == 2, f"invalid planner.kappa item {item!r}")
            g, w = item
            _req(
                isinstance(g, str) and g in _PLANNER_GROUPS and g not in seen_k,
                f"planner.kappa invalid or duplicate group {g!r}",
            )
            _req(
                _is_finite_num(w) and float(w) >= 0.0,
                f"planner.kappa[{g!r}] must be finite >= 0, got {w!r}",
            )
            seen_k.add(g)
        _req(
            _is_finite_num(self.rho) and float(self.rho) in _PLANNER_RHOS,
            f"planner.rho must be in {_PLANNER_RHOS}, got {self.rho!r}",
        )
        _req(
            isinstance(self.budget_caps, tuple),
            "planner.budget_caps must be a mapping of byte caps",
        )
        seen_c: set[str] = set()
        for item in self.budget_caps:
            _req(
                isinstance(item, tuple) and len(item) == 2,
                f"invalid planner.budget_caps item {item!r}",
            )
            ck, cv = item
            _req(
                isinstance(ck, str) and ck in _PLANNER_CAP_KEYS and ck not in seen_c,
                f"planner.budget_caps invalid or duplicate key {ck!r}",
            )
            _req(
                cv is None or (_is_int(cv) and cv >= 0),
                f"planner.budget_caps[{ck!r}] must be int >= 0 or null, got {cv!r}",
            )
            seen_c.add(ck)

    @property
    def tagged_provenance_digest(self) -> str:
        """Canonical tagged provenance identifier (`'<kind>:<sha256>'`)."""
        return f"{self.provenance_kind}:{self.provenance_sha256}"

    def kappa_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.kappa}

    def budget_caps_dict(self) -> dict[str, int | None]:
        return {k: (int(v) if v is not None else None) for k, v in self.budget_caps}

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_sha256": self.plan_sha256,
            "provenance_kind": self.provenance_kind,
            "provenance_sha256": self.provenance_sha256,
            "units_by_layer": (
                list(self.units_by_layer) if self.units_by_layer is not None else None
            ),
            "trunk_codecs": (list(self.trunk_codecs) if self.trunk_codecs is not None else None),
            "aux_codecs": (list(self.aux_codecs) if self.aux_codecs is not None else None),
            "lm_head_codec": self.lm_head_codec,
            "embed_codec": self.embed_codec,
            "embed_bits": (int(self.embed_bits) if self.embed_bits is not None else None),
            "embed_group_size": (
                int(self.embed_group_size) if self.embed_group_size is not None else None
            ),
            "ple_bits": (int(self.ple_bits) if self.ple_bits is not None else None),
            "kappa": self.kappa_dict(),
            "rho": float(self.rho),
            "budget_caps": self.budget_caps_dict(),
        }


def parse_planner_section(
    raw_planner: Any,
    exp_raw: dict[str, Any],
    den_raw: dict[str, Any],
) -> PlannerConfig:
    """Strictly parse `schema_version=3` `planner` section and resolve defaults into `experts`/`dense`."""
    pl_raw = dict(_check_keys(raw_planner, PlannerConfig, "planner"))
    _req("plan_sha256" in pl_raw, "planner: missing required key 'plan_sha256'")
    if "provenance_sha256" in pl_raw:
        _req(
            pl_raw["provenance_sha256"] is not None,
            "planner.provenance_sha256 must be a 64-char lowercase hex SHA-256, got None",
        )
    _req(
        pl_raw.get("provenance_sha256") is not None or pl_raw.get("bank_sha256") is not None,
        "planner: missing required key 'provenance_sha256' (or 'bank_sha256' for curve_bank provenance)",
    )
    for seq_k in ("units_by_layer", "trunk_codecs", "aux_codecs"):
        if pl_raw.get(seq_k) is not None:
            _req(isinstance(pl_raw[seq_k], list), f"planner.{seq_k} must be a JSON array")
            pl_raw[seq_k] = tuple(pl_raw[seq_k])
    if "kappa" in pl_raw:
        _req(isinstance(pl_raw["kappa"], dict), "planner.kappa must be a JSON object")
        pl_raw["kappa"] = tuple(sorted((str(k), v) for k, v in pl_raw["kappa"].items()))
    if "budget_caps" in pl_raw:
        _req(isinstance(pl_raw["budget_caps"], dict), "planner.budget_caps must be a JSON object")
        pl_raw["budget_caps"] = tuple(sorted((str(k), v) for k, v in pl_raw["budget_caps"].items()))
    planner_cfg = PlannerConfig(**pl_raw)

    for seq_k in ("trunk_codecs", "aux_codecs"):
        if den_raw.get(seq_k) is not None:
            _req(isinstance(den_raw[seq_k], list), f"dense.{seq_k} must be a JSON array")
            den_raw[seq_k] = tuple(den_raw[seq_k])
        elif getattr(planner_cfg, seq_k) is not None:
            den_raw[seq_k] = getattr(planner_cfg, seq_k)
    if planner_cfg.lm_head_codec is not None and den_raw.get("lm_head_codec") is None:
        den_raw["lm_head_codec"] = planner_cfg.lm_head_codec
    if planner_cfg.ple_bits is not None and den_raw.get("ple_bits") is None:
        den_raw["ple_bits"] = planner_cfg.ple_bits
    if planner_cfg.embed_bits is not None and den_raw.get("embed_bits") is None:
        den_raw["embed_bits"] = planner_cfg.embed_bits
    if planner_cfg.units_by_layer is not None:
        _req(
            exp_raw.get("units_per_layer") is None,
            "experts.units_per_layer conflicts with planner.units_by_layer",
        )
        _req(
            exp_raw.get("units_by_layer_json") is None,
            "experts.units_by_layer_json conflicts with planner.units_by_layer",
        )
        if exp_raw.get("units_by_layer") is None:
            exp_raw["units_by_layer"] = planner_cfg.units_by_layer
        else:
            _req(
                exp_raw["units_by_layer"] == planner_cfg.units_by_layer,
                "experts.units_by_layer conflicts with planner.units_by_layer",
            )
    return planner_cfg


def validate_v3_planner_binding(cfg: Any) -> None:
    """Fail-closed validate that `schema_version=3` `RecipeConfig` fields agree with `cfg.planner`."""
    planner = cfg.planner
    _req(isinstance(planner, PlannerConfig), "schema_version=3 requires 'planner' section")
    assert planner is not None
    _req(
        cfg.dense.norm_convention == "zero_centred",
        "schema_version=3 requires dense.norm_convention='zero_centred'",
    )
    if planner.units_by_layer is not None:
        _req(
            len(planner.units_by_layer) == cfg.n_layers,
            f"planner.units_by_layer len {len(planner.units_by_layer)} != n_layers={cfg.n_layers}",
        )
        _req(
            cfg.experts.units_per_layer is None,
            "experts.units_per_layer conflicts with planner.units_by_layer",
        )
        _req(
            cfg.experts.units_by_layer_json is None,
            "experts.units_by_layer_json conflicts with planner.units_by_layer",
        )
        _req(
            cfg.experts.units_by_layer == planner.units_by_layer,
            "experts.units_by_layer conflicts with planner.units_by_layer",
        )
        _req(
            cfg.allocation.cross_layer is None,
            "allocation.cross_layer conflicts with planner.units_by_layer",
        )
    pref = int(cfg.dense.bf16_prefix_layers)
    if planner.trunk_codecs is not None:
        _req(
            len(planner.trunk_codecs) == cfg.n_layers,
            f"planner.trunk_codecs len {len(planner.trunk_codecs)} != n_layers={cfg.n_layers}",
        )
        if cfg.dense.trunk_codecs is not None:
            _req(
                cfg.dense.trunk_codecs == planner.trunk_codecs,
                "dense.trunk_codecs conflicts with planner.trunk_codecs",
            )
        if pref > 0:
            for idx in range(pref):
                _req(
                    planner.trunk_codecs[idx] == "raw",
                    f"planner.trunk_codecs[{idx}]={planner.trunk_codecs[idx]!r} conflicts with "
                    f"dense.bf16_prefix_layers={pref}",
                )
    if planner.aux_codecs is not None:
        _req(
            len(planner.aux_codecs) == cfg.n_layers,
            f"planner.aux_codecs len {len(planner.aux_codecs)} != n_layers={cfg.n_layers}",
        )
        if cfg.dense.aux_codecs is not None:
            _req(
                cfg.dense.aux_codecs == planner.aux_codecs,
                "dense.aux_codecs conflicts with planner.aux_codecs",
            )
        if pref > 0:
            for idx in range(pref):
                _req(
                    planner.aux_codecs[idx] == "raw",
                    f"planner.aux_codecs[{idx}]={planner.aux_codecs[idx]!r} conflicts with "
                    f"dense.bf16_prefix_layers={pref}",
                )
    if cfg.dense.trunk_codecs is not None:
        _req(
            len(cfg.dense.trunk_codecs) == cfg.n_layers,
            f"dense.trunk_codecs len {len(cfg.dense.trunk_codecs)} != n_layers={cfg.n_layers}",
        )
    if cfg.dense.aux_codecs is not None:
        _req(
            len(cfg.dense.aux_codecs) == cfg.n_layers,
            f"dense.aux_codecs len {len(cfg.dense.aux_codecs)} != n_layers={cfg.n_layers}",
        )
    if planner.lm_head_codec is not None:
        _req(
            cfg.dense.lm_head_codec == planner.lm_head_codec,
            f"dense.lm_head_codec={cfg.dense.lm_head_codec!r} conflicts with planner.lm_head_codec={planner.lm_head_codec!r}",
        )
    if planner.embed_codec is not None:
        _req(
            planner.embed_codec == "affine",
            f"planner.embed_codec={planner.embed_codec!r} is unsupported by export runtime (requires 'affine')",
        )
    if planner.embed_bits is not None:
        _req(
            cfg.dense.embed_bits == planner.embed_bits,
            f"dense.embed_bits={cfg.dense.embed_bits!r} conflicts with planner.embed_bits={planner.embed_bits!r}",
        )
    if planner.embed_group_size is not None:
        _req(
            planner.embed_group_size == 64,
            f"planner.embed_group_size={planner.embed_group_size!r} is unsupported by export "
            "runtime (CUDA/Metal affine embeddings require group_size=64)",
        )
    if planner.ple_bits is not None:
        _req(
            cfg.dense.ple_bits == planner.ple_bits,
            f"dense.ple_bits={cfg.dense.ple_bits!r} conflicts with planner.ple_bits={planner.ple_bits!r}",
        )


__all__ = ["PlannerConfig", "parse_planner_section", "validate_v3_planner_binding"]
