"""SiteProfile parsing, CLI --set overrides, ERALLM_QUANT_SITE resolution, and ${var} substitution."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .guards import (
    _PLACEHOLDER_RE,
    _VAR_NAME_RE,
    SCHEMA_VERSION,
    SITE_ENV,
    _check_keys,
    _is_int,
    _req,
    check_not_tmp,
)


def _validate_abs_roots(
    items: Any, field_name: str, *, reject_tmp: bool = False
) -> tuple[str, ...]:
    _req(isinstance(items, (list, tuple)), f"site.{field_name} must be a JSON array")
    out: list[str] = []
    for x in items:
        _req(isinstance(x, str) and bool(x), f"site.{field_name} entries must be non-empty strings")
        _req(Path(x).is_absolute(), f"site.{field_name} entry must be an absolute path, got {x!r}")
        if reject_tmp:
            r = check_not_tmp(x)
            _req(r != Path("/"), f"site.{field_name} cannot contain filesystem root '/'")
        out.append(x)
    return tuple(out)


@dataclass(frozen=True)
class SiteProfile:
    vars: tuple[tuple[str, str], ...] = ()
    allowed_read_roots: tuple[str, ...] = ()
    allowed_write_roots: tuple[str, ...] = ()
    allowed_cache_roots: tuple[str, ...] = ()
    allowed_lock_paths: tuple[str, ...] = ()
    forbidden_write_roots: tuple[str, ...] = ()
    name: str | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _req(
            _is_int(self.schema_version) and self.schema_version == SCHEMA_VERSION,
            f"site.schema_version must be {SCHEMA_VERSION}",
        )
        if self.name is not None:
            _req(
                isinstance(self.name, str) and bool(self.name),
                "site.name must be a non-empty string or null",
            )
        _req(isinstance(self.vars, tuple), "site.vars must be a mapping")
        for k, v in self.vars:
            _req(
                isinstance(k, str) and _VAR_NAME_RE.match(k) is not None,
                f"invalid site variable name {k!r}",
            )
            _req(isinstance(v, str) and bool(v), f"site.vars[{k!r}] must be a non-empty string")
            _req(
                "${" not in v,
                f"site.vars[{k!r}] cannot contain nested placeholder syntax: {v!r}",
            )
        _validate_abs_roots(self.allowed_read_roots, "allowed_read_roots")
        _validate_abs_roots(self.allowed_write_roots, "allowed_write_roots", reject_tmp=True)
        _validate_abs_roots(self.allowed_cache_roots, "allowed_cache_roots", reject_tmp=True)
        _validate_abs_roots(self.allowed_lock_paths, "allowed_lock_paths", reject_tmp=True)
        _validate_abs_roots(self.forbidden_write_roots, "forbidden_write_roots")

    def vars_dict(self) -> dict[str, str]:
        return dict(self.vars)

    def with_overrides(self, overrides: Mapping[str, str]) -> SiteProfile:
        if not overrides:
            return self
        merged = self.vars_dict()
        merged.update(overrides)
        return SiteProfile(
            vars=tuple(sorted(merged.items())),
            allowed_read_roots=self.allowed_read_roots,
            allowed_write_roots=self.allowed_write_roots,
            allowed_cache_roots=self.allowed_cache_roots,
            allowed_lock_paths=self.allowed_lock_paths,
            forbidden_write_roots=self.forbidden_write_roots,
            name=self.name,
            schema_version=self.schema_version,
        )


def parse_site_profile(raw: dict[str, Any]) -> SiteProfile:
    """Parse and strictly validate a site profile JSON dict."""
    top = _check_keys(raw, SiteProfile, "site")
    vars_raw = top.get("vars", {})
    _req(isinstance(vars_raw, dict), "site.vars must be a JSON object")
    vars_tuple = tuple((str(k), v) for k, v in sorted(vars_raw.items()))
    return SiteProfile(
        vars=vars_tuple,
        allowed_read_roots=_validate_abs_roots(
            top.get("allowed_read_roots", []), "allowed_read_roots"
        ),
        allowed_write_roots=_validate_abs_roots(
            top.get("allowed_write_roots", []), "allowed_write_roots", reject_tmp=True
        ),
        allowed_cache_roots=_validate_abs_roots(
            top.get("allowed_cache_roots", []), "allowed_cache_roots", reject_tmp=True
        ),
        allowed_lock_paths=_validate_abs_roots(
            top.get("allowed_lock_paths", []), "allowed_lock_paths", reject_tmp=True
        ),
        forbidden_write_roots=_validate_abs_roots(
            top.get("forbidden_write_roots", []), "forbidden_write_roots"
        ),
        name=top.get("name"),
        schema_version=top.get("schema_version", SCHEMA_VERSION),
    )


def load_site_profile(path: str | Path) -> SiteProfile:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"site profile not found: {p}")
    return parse_site_profile(json.loads(p.read_text(encoding="utf-8")))


def parse_set_overrides(items: Iterable[str] | Mapping[str, str] | None) -> dict[str, str]:
    """Parse CLI `--set key=value` entries or a key->value mapping."""
    if items is None:
        return {}
    if isinstance(items, Mapping):
        out: dict[str, str] = {}
        for k, v in items.items():
            _req(
                isinstance(k, str) and _VAR_NAME_RE.match(k) is not None,
                f"invalid --set key {k!r}",
            )
            _req(
                isinstance(v, str) and bool(v), f"--set value for {k!r} must be a non-empty string"
            )
            out[k] = v
        return out
    out = {}
    for entry in items:
        _req(isinstance(entry, str) and "=" in entry, f"--set expects KEY=VALUE, got {entry!r}")
        k, v = entry.split("=", 1)
        _req(_VAR_NAME_RE.match(k) is not None, f"invalid --set variable name {k!r}")
        _req(bool(v), f"--set value for {k!r} must be non-empty")
        out[k] = v
    return out


def resolve_site_profile(
    *,
    site: SiteProfile | str | Path | None = None,
    overrides: Iterable[str] | Mapping[str, str] | None = None,
) -> SiteProfile:
    """Resolve site profile with precedence: --set overrides > --site > ERALLM_QUANT_SITE > empty."""
    if isinstance(site, SiteProfile):
        base = site
    elif site is not None:
        base = load_site_profile(site)
    else:
        env_site = os.environ.get(SITE_ENV)
        base = load_site_profile(env_site) if env_site else SiteProfile()
    return base.with_overrides(parse_set_overrides(overrides))


def resolve_template(raw: Any, site_vars: Mapping[str, str]) -> Any:
    """Resolve `${var}` placeholders across a JSON structure; fail closed listing all missing variables."""
    missing: set[str] = set()

    def _scan(node: Any) -> None:
        if isinstance(node, str):
            for m in _PLACEHOLDER_RE.finditer(node):
                if m.group(1) not in site_vars:
                    missing.add(m.group(1))
        elif isinstance(node, list):
            for x in node:
                _scan(x)
        elif isinstance(node, dict):
            for v in node.values():
                _scan(v)

    _scan(raw)
    if missing:
        names = sorted(missing)
        raise ValueError(
            f"unresolved site variable(s): {names} "
            f"(provide --site <json>, --set key=value, or {SITE_ENV})"
        )

    def _sub(node: Any, ctx: str) -> Any:
        if isinstance(node, str):
            resolved = _PLACEHOLDER_RE.sub(lambda m: site_vars[m.group(1)], node)
            if "${" in resolved:
                raise ValueError(f"malformed placeholder in {ctx}: {resolved!r}")
            return resolved
        if isinstance(node, list):
            return [_sub(x, f"{ctx}[{i}]") for i, x in enumerate(node)]
        if isinstance(node, dict):
            return {k: _sub(v, f"{ctx}.{k}") for k, v in node.items()}
        return node

    return _sub(raw, "config")
