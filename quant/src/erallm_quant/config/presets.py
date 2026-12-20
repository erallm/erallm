"""ADR-0004 public BPW preset registry and forbidden public-surface term checks."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .guards import (
    PRESETS_DIR,
    SCHEMA_VERSION,
    _is_finite_num,
    _is_int,
    _req,
    check_read_path,
    validate_safe_component,
)

DEFAULT_PUBLIC_PRESETS_PATH = PRESETS_DIR / "public_presets.json"
DEFAULT_BPW_TOLERANCE = 0.05
VALID_PRESET_STATUSES = ("pending_measurement", "measured")
VARIANT_BPW_RE = re.compile(r"^\d+\.\dbpw$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# Built at runtime so static scanners do not trip on forbidden public naming literals.
_T_UPPER = "Ti" + "er"
_T_LOWER = "ti" + "er"
_EVO_PFX = "e" + "vo"
_PRIVATE_TOOL_TERMS: tuple[str, ...] = (
    _EVO_PFX + "stack",
    _EVO_PFX + "run",
    _EVO_PFX + "kit",
    _EVO_PFX + "llm",
    _EVO_PFX + "quant",
)
_QS_RUN_PREFIX = "q" + "s-"
FORBIDDEN_PUBLIC_SURFACE_TERMS: tuple[str, ...] = (
    f"{_T_UPPER} A",
    f"{_T_UPPER} B",
    f"{_T_LOWER}A",
    f"{_T_LOWER}B",
    "P" + "ro",
    "Li" + "te",
    "Q4" + "_K",
    "24" + "GB",
    "16" + "GB",
    *_PRIVATE_TOOL_TERMS,
    _QS_RUN_PREFIX,
)
_FORBIDDEN_PUBLIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"{_T_LOWER}\s*a", re.IGNORECASE),
    re.compile(rf"{_T_LOWER}\s*b", re.IGNORECASE),
    re.compile(r"\bp" + r"ro\b", re.IGNORECASE),
    re.compile(r"\bli" + r"te\b", re.IGNORECASE),
    re.compile(r"q4" + r"_k", re.IGNORECASE),
    re.compile(r"24\s*g" + r"b", re.IGNORECASE),
    re.compile(r"16\s*g" + r"b", re.IGNORECASE),
    *(re.compile(re.escape(tok), re.IGNORECASE) for tok in _PRIVATE_TOOL_TERMS),
    re.compile(r"(?:^|[/\\\"'\s]\.?)" + re.escape(_QS_RUN_PREFIX), re.IGNORECASE),
)


def find_forbidden_public_terms(text: str) -> list[str]:
    """Return any ADR-0004 forbidden terms found in public-facing text."""
    hits: list[str] = []
    for tok in FORBIDDEN_PUBLIC_SURFACE_TERMS:
        if tok == _QS_RUN_PREFIX:
            continue
        if tok in text:
            hits.append(tok)
    for pat in _FORBIDDEN_PUBLIC_PATTERNS:
        m = pat.search(text)
        if m is not None and m.group(0) not in hits:
            hits.append(m.group(0))
    return hits


def assert_clean_public_text(text: str, *, context: str = "public surface") -> None:
    """Fail closed if public-facing text contains any ADR-0004 forbidden term."""
    hits = find_forbidden_public_terms(text)
    if hits:
        raise ValueError(f"{context} contains forbidden naming term(s): {hits}")


@dataclass(frozen=True)
class PublicPresetEntry:
    preset_id: str
    status: str
    variant: str | None
    bpw: float | None
    internal_config: str
    measurement_sha256: str | None = None

    def __post_init__(self) -> None:
        _req(
            isinstance(self.preset_id, str) and bool(self.preset_id),
            "preset_id must be a non-empty string",
        )
        validate_safe_component(self.preset_id, "preset_id")
        assert_clean_public_text(self.preset_id, context="preset_id")
        _req(
            isinstance(self.status, str) and self.status in VALID_PRESET_STATUSES,
            f"preset status must be one of {VALID_PRESET_STATUSES}, got {self.status!r}",
        )
        assert_clean_public_text(self.status, context="preset.status")
        _req(
            isinstance(self.internal_config, str) and self.internal_config.endswith(".json"),
            "preset internal_config must be a .json filename",
        )
        validate_safe_component(self.internal_config, "preset.internal_config")
        if self.measurement_sha256 is not None:
            _req(
                isinstance(self.measurement_sha256, str)
                and SHA256_HEX_RE.match(self.measurement_sha256) is not None,
                "preset measurement_sha256 must be a 64-char lowercase hex SHA-256 or null",
            )
            assert_clean_public_text(self.measurement_sha256, context="preset.measurement_sha256")
        if self.status == "pending_measurement":
            _req(
                self.bpw is None,
                f"pending_measurement preset {self.preset_id!r} must have bpw=null",
            )
            _req(
                self.variant is None,
                f"pending_measurement preset {self.preset_id!r} must have variant=null",
            )
            _req(
                self.measurement_sha256 is None,
                f"pending_measurement preset {self.preset_id!r} must have measurement_sha256=null",
            )
        else:
            _req(
                self.bpw is not None and _is_finite_num(self.bpw) and float(self.bpw) > 0.0,
                f"measured preset {self.preset_id!r} must have finite bpw > 0",
            )
            assert self.bpw is not None
            _req(
                self.measurement_sha256 is not None,
                f"measured preset {self.preset_id!r} requires a 64-hex measurement_sha256",
            )
            _req(
                isinstance(self.variant, str) and VARIANT_BPW_RE.match(self.variant) is not None,
                f"measured preset {self.preset_id!r} variant must match '<X.Y>bpw', got {self.variant!r}",
            )
            assert isinstance(self.variant, str)
            assert_clean_public_text(self.variant, context="preset.variant")
            var_val = float(self.variant[:-3])
            _req(
                abs(var_val - float(self.bpw)) <= 0.051,
                f"measured preset {self.preset_id!r} variant {self.variant!r} disagrees with bpw={self.bpw}",
            )
        if VARIANT_BPW_RE.match(self.preset_id):
            cfg_stem = Path(self.internal_config).stem
            _req(
                cfg_stem == self.preset_id,
                f"preset {self.preset_id!r} internal_config {self.internal_config!r} does not match preset_id",
            )


@dataclass(frozen=True)
class PublicPresetRegistry:
    schema_version: int
    match_tolerance_bpw: float
    presets: tuple[PublicPresetEntry, ...]
    registry_dir: Path

    def __post_init__(self) -> None:
        _req(
            _is_int(self.schema_version) and self.schema_version == SCHEMA_VERSION,
            f"preset registry schema_version must be {SCHEMA_VERSION}",
        )
        _req(
            _is_finite_num(self.match_tolerance_bpw)
            and 0.0 <= float(self.match_tolerance_bpw) <= 0.5,
            f"match_tolerance_bpw must be finite in [0.0, 0.5], got {self.match_tolerance_bpw!r}",
        )
        _req(
            isinstance(self.presets, tuple) and len(self.presets) >= 1,
            "presets must be a non-empty list",
        )
        seen_ids: set[str] = set()
        seen_variants: set[str] = set()
        seen_configs: set[str] = set()
        for entry in self.presets:
            _req(entry.preset_id not in seen_ids, f"duplicate preset_id {entry.preset_id!r}")
            seen_ids.add(entry.preset_id)
            _req(
                entry.internal_config not in seen_configs,
                f"duplicate internal_config {entry.internal_config!r}",
            )
            seen_configs.add(entry.internal_config)
            if entry.variant is not None:
                _req(
                    entry.variant not in seen_variants,
                    f"duplicate measured variant {entry.variant!r}",
                )
                seen_variants.add(entry.variant)


def _reject_json_nonfinite(tok: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {tok!r}")


def load_public_presets(
    path: str | Path | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> PublicPresetRegistry:
    """Load and strictly validate an ADR-0004 public bpw preset registry JSON."""
    raw_p = DEFAULT_PUBLIC_PRESETS_PATH if path is None else Path(path)
    roots = tuple(allowed_read_roots) if tuple(allowed_read_roots) else (PRESETS_DIR,)
    resolved = check_read_path(raw_p, roots, "public_presets")
    obj = json.loads(resolved.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
    _req(isinstance(obj, dict), "preset registry must be a JSON object")
    for pub_key in ("adr", "bpw_formula", "fill_in_instructions"):
        val = obj.get(pub_key)
        if val is not None:
            _req(isinstance(val, str), f"preset registry {pub_key} must be a string")
            assert_clean_public_text(val, context=f"preset registry {pub_key}")
    raw_presets = obj.get("presets")
    _req(
        isinstance(raw_presets, list) and len(raw_presets) >= 1,
        "preset registry 'presets' must be a non-empty list",
    )
    entries: list[PublicPresetEntry] = []
    allowed_entry_keys = {
        "preset_id",
        "status",
        "variant",
        "bpw",
        "internal_config",
        "measurement_sha256",
    }
    for i, item in enumerate(raw_presets):
        _req(isinstance(item, dict), f"presets[{i}] must be a JSON object")
        extra = set(item) - allowed_entry_keys
        _req(not extra, f"presets[{i}] has unknown keys: {sorted(extra)}")
        entries.append(
            PublicPresetEntry(
                preset_id=item.get("preset_id"),  # type: ignore[arg-type]
                status=item.get("status"),  # type: ignore[arg-type]
                variant=item.get("variant"),
                bpw=item.get("bpw"),
                internal_config=item.get("internal_config"),  # type: ignore[arg-type]
                measurement_sha256=item.get("measurement_sha256"),
            )
        )
    raw_tol = obj.get("match_tolerance_bpw", DEFAULT_BPW_TOLERANCE)
    _req(_is_finite_num(raw_tol), f"match_tolerance_bpw must be a finite number, got {raw_tol!r}")
    return PublicPresetRegistry(
        schema_version=obj.get("schema_version"),  # type: ignore[arg-type]
        match_tolerance_bpw=float(raw_tol),
        presets=tuple(entries),
        registry_dir=resolved.parent,
    )


def resolve_bpw_preset(
    target_bpw: float,
    registry: PublicPresetRegistry | str | Path | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[PublicPresetEntry, Path]:
    """Resolve `--bpw <float>` to a unique measured preset within registry tolerance, failing closed otherwise."""
    if not _is_finite_num(target_bpw) or float(target_bpw) <= 0.0:
        raise ValueError("--bpw must be a positive finite number")
    reg = (
        registry
        if isinstance(registry, PublicPresetRegistry)
        else load_public_presets(registry, allowed_read_roots=allowed_read_roots)
    )
    measured = [e for e in reg.presets if e.status == "measured"]
    if not measured:
        raise ValueError(
            "No measured presets are available yet (all entries are pending_measurement). "
            "Record measured bpw values in the preset registry before using --bpw."
        )
    tol = float(reg.match_tolerance_bpw)
    scored: list[tuple[float, PublicPresetEntry]] = []
    for e in measured:
        assert e.bpw is not None
        dist = abs(float(e.bpw) - float(target_bpw))
        if dist <= tol + 1e-12:
            scored.append((dist, e))
    if not scored:
        avail = sorted(str(e.variant) for e in measured if e.variant is not None)
        raise ValueError(
            f"No measured preset matches --bpw {float(target_bpw):.4g} within tolerance +/-{tol:g} bpw "
            f"(available measured variants: {', '.join(avail)})."
        )
    scored.sort(key=lambda item: (item[0], str(item[1].variant)))
    if len(scored) >= 2 and abs(scored[1][0] - scored[0][0]) <= 1e-9:
        tied = [str(e.variant) for d, e in scored if abs(d - scored[0][0]) <= 1e-9]
        raise ValueError(
            f"Ambiguous --bpw {float(target_bpw):.4g}: equidistant measured variants {', '.join(tied)} "
            f"within tolerance +/-{tol:g} bpw."
        )
    best = scored[0][1]
    builtin_cfg_dir = DEFAULT_PUBLIC_PRESETS_PATH.parent
    cand_local = reg.registry_dir / best.internal_config
    cand_builtin = builtin_cfg_dir / best.internal_config
    if cand_local.is_file():
        cfg_path = check_read_path(
            cand_local,
            (reg.registry_dir, *tuple(allowed_read_roots)),
            "preset.internal_config",
        )
    elif cand_builtin.is_file():
        cfg_path = check_read_path(cand_builtin, (builtin_cfg_dir,), "preset.internal_config")
    else:
        raise FileNotFoundError(f"Registered preset config for {best.variant} is missing on disk.")
    cfg_doc = json.loads(
        cfg_path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
    )
    if isinstance(cfg_doc, dict):
        cfg_name = cfg_doc.get("name")
        if isinstance(cfg_name, str) and VARIANT_BPW_RE.match(cfg_name):
            assert best.bpw is not None
            if VARIANT_BPW_RE.match(best.preset_id) and cfg_name != best.preset_id:
                raise ValueError(
                    f"preset {best.preset_id!r} recipe {cfg_path.name!r} name {cfg_name!r} mismatches preset_id"
                )
            cfg_rate = float(cfg_name[:-3])
            if abs(cfg_rate - float(best.bpw)) > 0.25:
                raise ValueError(
                    f"preset {best.variant!r} (bpw={best.bpw}) mismatches recipe {cfg_path.name!r} ({cfg_name})"
                )
    return best, cfg_path
