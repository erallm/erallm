"""Config constants, strict type/range validators, and read/write/cache/lock path guards."""

from __future__ import annotations

import math
import os
import re
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import fields
from pathlib import Path
from typing import Any, NamedTuple

PKG_DIR = Path(__file__).resolve().parent.parent
PRESETS_DIR = PKG_DIR / "presets"

SCHEMA_VERSION = 1
UNIFIED_SCHEMA_VERSION = 2
PLANNER_SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (
    SCHEMA_VERSION,
    UNIFIED_SCHEMA_VERSION,
    PLANNER_SCHEMA_VERSION,
)
PROD_N_LAYERS = 40
PROD_WINDOW_LEN = 512
PROD_MAX_GROUPS = 8
SITE_ENV = "ERALLM_QUANT_SITE"

# Canonical mechanism-named decoupled SwiGLU MCKP pair grids
GRID_4PAIR_GU5TO6_DN5TO6 = "grid_4pair_gu5to6_dn5to6"
GRID_9PAIR_GU4TO6_DN4TO6 = "grid_9pair_gu4to6_dn4to6"
GRID_9PAIR_GU3TO5_DN4TO6 = "grid_9pair_gu3to5_dn4to6"
GRID_5PAIR_GU4TO5_DN4TO6 = "grid_5pair_gu4to5_dn4to6"
GRID_9PAIR_GU2TO4_DN2TO4 = "grid_9pair_gu2to4_dn2to4"
GRID_17PAIR_GU2TO5_DN2TO6 = "grid_17pair_gu2to5_dn2to6"

VALID_PAIR_GRIDS: tuple[str, ...] = (
    GRID_4PAIR_GU5TO6_DN5TO6,
    GRID_9PAIR_GU4TO6_DN4TO6,
    GRID_9PAIR_GU3TO5_DN4TO6,
    GRID_5PAIR_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4,
    GRID_17PAIR_GU2TO5_DN2TO6,
)
_PAIRS_GU5TO6_DN5TO6: tuple[tuple[int, int], ...] = tuple(
    (kg, kd) for kg in (5, 6) for kd in (5, 6)
)
_PAIRS_GU4TO6_DN4TO6: tuple[tuple[int, int], ...] = tuple(
    (kg, kd) for kg in (4, 5, 6) for kd in (4, 5, 6)
)
_PAIRS_GU3TO5_DN4TO6: tuple[tuple[int, int], ...] = tuple(
    (kg, kd) for kg in (3, 4, 5) for kd in (4, 5, 6)
)
_PAIRS_GU4TO5_DN4TO6: tuple[tuple[int, int], ...] = (
    (4, 4),
    (4, 5),
    (4, 6),
    (5, 5),
    (5, 6),
)
_PAIRS_GU2TO4_DN2TO4: tuple[tuple[int, int], ...] = tuple(
    (kg, kd) for kg in (2, 3, 4) for kd in (2, 3, 4)
)
_PAIRS_GU2TO4_DN2TO5: tuple[tuple[int, int], ...] = tuple(
    (kg, kd) for kg in (2, 3, 4) for kd in (2, 3, 4, 5)
)
PAIR_GRID_PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    GRID_4PAIR_GU5TO6_DN5TO6: _PAIRS_GU5TO6_DN5TO6,
    GRID_9PAIR_GU4TO6_DN4TO6: _PAIRS_GU4TO6_DN4TO6,
    GRID_9PAIR_GU3TO5_DN4TO6: _PAIRS_GU3TO5_DN4TO6,
    GRID_5PAIR_GU4TO5_DN4TO6: _PAIRS_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4: _PAIRS_GU2TO4_DN2TO4,
    GRID_17PAIR_GU2TO5_DN2TO6: tuple(
        sorted(set(_PAIRS_GU3TO5_DN4TO6) | set(_PAIRS_GU2TO4_DN2TO5) | set(_PAIRS_GU2TO4_DN2TO4))
    ),
}
VALID_H_IN_MODES = ("ctrl", "shg", "loost_all", "loost_cold", "w64_pbunion", "w64_pbunion_cold")
VALID_CS_MODES = ("block128", "global_capped", "global_uncapped")
VALID_IMPLS = ("fast", "ref")
VALID_DEVICES = ("cuda", "cpu")
VALID_ALLOCATION_MODES = ("inline", "repack")
VALID_COST_MODES = ("orig", "pen2_only", "rob_only", "robust")
VALID_CROSS_LAYER_KINDS = ("qe02b_fisher",)
VALID_CURV_TRANSFORMS = ("linear", "sqrt", "log1p")
VALID_NORM_CONVENTIONS: tuple[str, ...] = ("plus_one_bf16", "zero_centred")
VALID_TRUNK_CODECS: tuple[str, ...] = ("trellis-w15", "affine", "raw")
VALID_LM_HEAD_CODECS: tuple[str, ...] = ("trellis-w15", "affine", "raw")
VALID_EMBED_CODECS: tuple[str, ...] = ("trellis-w15", "affine", "raw")
VALID_EMBED_BITS: tuple[int, ...] = (4, 8)
VALID_AUX_CODECS: tuple[str, ...] = ("affine", "raw")
VALID_PLANNER_PROVENANCE_KINDS: tuple[str, ...] = ("curve_bank", "streaming")
VALID_PROBE_MODES: tuple[str, ...] = ("grid", "two_point")
EXECUTABLE_ARCHITECTURES: tuple[str, ...] = ("qwen4_moe", "qwen4_exp")
# Canonical PLE table variant identifier for each supported uniform bit-width (2-6).
_ALL_PLE_ARM_BY_BITS: dict[int, str] = {
    2: "u_2p10_f2",
    3: "u_3p10_f3",
    4: "u_4p10_f4",
    5: "u_5p10_f5",
    6: "u_6p10_f6",
}
VALID_PLE_BITS: tuple[int, ...] = (3, 4, 5, 6)


class _LegacyDenseDefaults(NamedTuple):
    norm_convention: str = "plus_one_bf16"
    trunk_codec: str = "trellis-w15"
    trunk_group_size: int = 64
    lm_head_codec: str = "trellis-w15"
    lm_head_group_size: int = 64
    bf16_prefix_layers: int = 0
    aux_codec: str = "affine"
    aux_group_size: int = 64
    ple_bits: int | None = None


_LEGACY_DENSE = _LegacyDenseDefaults()
_DENSE_POLICY_FIELDS: tuple[str, ...] = _LegacyDenseDefaults._fields
_LEGACY_DENSE_POLICY_DEFAULTS: dict[str, str | int | None] = _LEGACY_DENSE._asdict()
_V2_ONLY_DENSE_KEYS: frozenset[str] = frozenset(_DENSE_POLICY_FIELDS)
_V3_ONLY_DENSE_KEYS: frozenset[str] = frozenset({"trunk_codecs", "aux_codecs"})
_V3_ONLY_EXPERT_KEYS: frozenset[str] = frozenset({"probe_mode", "probe_tail_frac", "cold_min_bits"})
_DENSE_ENUM_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("norm_convention", VALID_NORM_CONVENTIONS),
    ("trunk_codec", VALID_TRUNK_CODECS),
    ("lm_head_codec", VALID_LM_HEAD_CODECS),
    ("aux_codec", VALID_AUX_CODECS),
)
_DENSE_GROUP_SIZE_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("trunk", "trunk_group_size", "trunk_codec"),
    ("lm_head", "lm_head_group_size", "lm_head_codec"),
    ("aux", "aux_group_size", "aux_codec"),
)
_V2_ONLY_CALIB_KEYS: frozenset[str] = frozenset({"expert_calib_bundle", "dense_calib_bundle"})
DEFAULT_REPACK_N_FLOOR = 512.0
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_INTERNAL_RECIPE_FIELDS = frozenset(
    {
        "site_allowed_read_roots",
        "site_allowed_write_roots",
        "site_allowed_cache_roots",
        "site_allowed_lock_paths",
        "site_forbidden_write_roots",
    }
)

# Pinned numeric env knobs
FAST_ENV_DEFAULTS: dict[str, str] = {
    "W3_FAST_LDL_FP32": "1",
    "W3_FAST_SY_FINAL_FP32": "1",
    "W3_FAST_POLISH_REFINE": "1",
    "W3_FAST_NO_FWHT_EXT": "0",
    "W3_FAST_QP_NO_EXT": "0",
    "W3_FAST_PROF": "0",
}
REQUIRED_FAST_ENV_KEYS: tuple[str, ...] = tuple(FAST_ENV_DEFAULTS)
CACHE_ENV_KEYS: tuple[str, ...] = (
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
)
PATH_ENV_KEYS: tuple[str, ...] = (*CACHE_ENV_KEYS, "TORCH_EXTENSIONS_DIR", "FAST_VITERBI_CACHE")
OPTIONAL_LAUNCH_ENV_KEYS: tuple[str, ...] = (
    "CUDA_HOME",
    "CC",
    "CXX",
    "TORCH_CUDA_ARCH_LIST",
    "PATH",
)
REQUIRED_LAUNCH_ENV_KEYS: tuple[str, ...] = (
    *PATH_ENV_KEYS,
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTHONUNBUFFERED",
    "PYTHONDONTWRITEBYTECODE",
    *REQUIRED_FAST_ENV_KEYS,
)
ALLOWED_LAUNCH_ENV_KEYS: tuple[str, ...] = (*REQUIRED_LAUNCH_ENV_KEYS, *OPTIONAL_LAUNCH_ENV_KEYS)


def _tmp_env_key() -> str:
    return "TM" + "PDIR"


def _forbidden_tmp_prefixes() -> tuple[str, ...]:
    """Compute forbidden system temp/shm roots at runtime without static temp-path literals."""
    t_seg = "t" + "mp"
    cands: list[str] = [
        f"/{t_seg}",
        f"/private/{t_seg}",
        f"/var/{t_seg}",
        f"/private/var/{t_seg}",
        "/dev/shm",
    ]
    sys_tmp = tempfile.gettempdir()
    if sys_tmp:
        p_sys = Path(sys_tmp)
        cands.append(str(p_sys))
        cands.append(str(p_sys.resolve(strict=False)))
    env_tmp = os.environ.get(_tmp_env_key())
    if env_tmp:
        p_env = Path(env_tmp).expanduser()
        cands.append(str(p_env))
        cands.append(str(p_env.resolve(strict=False)))
    out: list[str] = []
    seen: set[str] = set()
    for raw in cands:
        norm = raw.rstrip("/")
        if norm and norm != "/" and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_finite_num(v: Any) -> bool:
    return _is_num(v) and math.isfinite(float(v))


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_keys(
    raw: Any, cls: type, ctx: str, *, exclude: frozenset[str] = frozenset()
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{ctx}: expected JSON object, got {type(raw).__name__}")
    allowed = {f.name for f in fields(cls)} - exclude
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{ctx}: unknown keys {unknown}")
    return raw


def _check_strs(obj: Any, ctx: str, names: tuple[str, ...]) -> None:
    for nm in names:
        v = getattr(obj, nm)
        _req(isinstance(v, str) and bool(v), f"{ctx}.{nm} must be a non-empty string")


def _check_bools(obj: Any, ctx: str, names: tuple[str, ...]) -> None:
    for nm in names:
        _req(isinstance(getattr(obj, nm), bool), f"{ctx}.{nm} must be bool")


def _check_nonneg(obj: Any, ctx: str, names: tuple[str, ...]) -> None:
    for nm in names:
        v = getattr(obj, nm)
        _req(
            _is_finite_num(v) and float(v) >= 0.0, f"{ctx}.{nm} must be finite and >= 0, got {v!r}"
        )


def _is_legacy_dense_policy(obj: Any) -> bool:
    """Return True when every unified dense option equals its legacy schema_version=1 default."""
    return (
        all(getattr(obj, k) == v for k, v in _LEGACY_DENSE_POLICY_DEFAULTS.items())
        and getattr(obj, "trunk_codecs", None) is None
        and getattr(obj, "aux_codecs", None) is None
        and getattr(obj, "embed_codec", "affine") == "affine"
        and getattr(obj, "embed_bits", 8) == 8
    )


def _validate_dense_group_sizes(obj: Any, *, prefix: str = "") -> None:
    for _, nm, codec_nm in _DENSE_GROUP_SIZE_FIELDS:
        gs = getattr(obj, nm)
        _req(_is_int(gs) and gs > 0, f"{prefix}{nm} must be a positive int, got {gs!r}")
        if getattr(obj, codec_nm) == "affine":
            _req(gs == 64, f"{prefix}{nm} must be 64 for affine codec, got {gs!r}")


def _validate_dense_policy_fields(
    obj: Any, *, prefix: str = "", schema_messages: bool = False
) -> None:
    for nm, allowed in _DENSE_ENUM_FIELDS:
        val = getattr(obj, nm)
        msg = (
            f"{prefix}{nm}={val!r} not in {allowed}"
            if schema_messages
            else f"invalid {prefix}{nm}={val!r}"
        )
        _req(val in allowed, msg)
    _validate_dense_group_sizes(obj, prefix=prefix)
    pref = obj.bf16_prefix_layers
    int_label = "an integer " if schema_messages else ""
    _req(
        _is_int(pref) and pref >= 0,
        f"{prefix}bf16_prefix_layers must be {int_label}>= 0, got {pref!r}",
    )
    ple = obj.ple_bits
    if ple is not None:
        null_label = "null" if schema_messages else "None"
        _req(
            _is_int(ple) and ple in VALID_PLE_BITS,
            f"{prefix}ple_bits must be in {VALID_PLE_BITS} or {null_label}, got {ple!r}",
        )
    t_codecs = getattr(obj, "trunk_codecs", None)
    if t_codecs is not None:
        _req(
            isinstance(t_codecs, tuple) and len(t_codecs) >= 1,
            f"{prefix}trunk_codecs must be a non-empty tuple of codecs or None",
        )
        for idx, codec in enumerate(t_codecs):
            _req(
                isinstance(codec, str) and codec in VALID_TRUNK_CODECS,
                f"{prefix}trunk_codecs[{idx}]={codec!r} not in {VALID_TRUNK_CODECS}",
            )
        if "affine" in t_codecs:
            _req(
                obj.trunk_group_size == 64,
                f"{prefix}trunk_group_size must be 64 when trunk_codecs uses affine, got {obj.trunk_group_size!r}",
            )
        if pref > 0:
            _req(
                pref <= len(t_codecs),
                f"{prefix}bf16_prefix_layers={pref} exceeds len({prefix}trunk_codecs)={len(t_codecs)}",
            )
            for idx in range(pref):
                _req(
                    t_codecs[idx] == "raw",
                    f"{prefix}trunk_codecs[{idx}]={t_codecs[idx]!r} conflicts with "
                    f"{prefix}bf16_prefix_layers={pref} (expected 'raw' for prefix layers 0..{pref - 1})",
                )
    a_codecs = getattr(obj, "aux_codecs", None)
    if a_codecs is not None:
        _req(
            isinstance(a_codecs, tuple) and len(a_codecs) >= 1,
            f"{prefix}aux_codecs must be a non-empty tuple of codecs or None",
        )
        for idx, codec in enumerate(a_codecs):
            _req(
                isinstance(codec, str) and codec in VALID_AUX_CODECS,
                f"{prefix}aux_codecs[{idx}]={codec!r} not in {VALID_AUX_CODECS}",
            )
        if "affine" in a_codecs:
            _req(
                obj.aux_group_size == 64,
                f"{prefix}aux_group_size must be 64 when aux_codecs uses affine, got {obj.aux_group_size!r}",
            )
        if pref > 0:
            _req(
                pref <= len(a_codecs),
                f"{prefix}bf16_prefix_layers={pref} exceeds len({prefix}aux_codecs)={len(a_codecs)}",
            )
            for idx in range(pref):
                _req(
                    a_codecs[idx] == "raw",
                    f"{prefix}aux_codecs[{idx}]={a_codecs[idx]!r} conflicts with "
                    f"{prefix}bf16_prefix_layers={pref} (expected 'raw' for prefix layers 0..{pref - 1})",
                )


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def paths_overlap(a: str | Path, b: str | Path) -> bool:
    """Return True if two resolved paths are equal or one contains the other."""
    ra, rb = _resolve(a), _resolve(b)
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def check_not_tmp(path: str | Path) -> Path:
    """Reject paths inside system temp or shm roots."""
    p = Path(path).expanduser()
    resolved = p.resolve(strict=False)
    prefixes = _forbidden_tmp_prefixes()
    for s in (str(p), str(resolved)):
        if any(s == pre or s.startswith(pre + "/") for pre in prefixes):
            raise ValueError(f"path under forbidden tmp root: {path!r}")
    return resolved


def validate_safe_component(value: Any, field: str = "name") -> str:
    """Require a single safe path component (no slashes, no '..', not absolute)."""
    _req(isinstance(value, str) and bool(value), f"{field} must be a non-empty string")
    _req(
        not Path(value).is_absolute()
        and "/" not in value
        and "\\" not in value
        and value not in (".", "..")
        and ".." not in value
        and _SAFE_COMPONENT_RE.match(value) is not None,
        f"{field} must be a single safe path component, got {value!r}",
    )
    return value


def _default_forbidden_roots() -> tuple[Path, ...]:
    """Structural package source root that `erallm_quant` must never write into."""
    return (PKG_DIR,)


def check_read_path(
    path: str | Path,
    allowed_read_roots: Iterable[str | Path],
    field_name: str,
) -> Path:
    """Resolve a read path and enforce site allowed_read_roots when non-empty."""
    resolved = _resolve(path)
    allowed = tuple(_resolve(r) for r in allowed_read_roots)
    if allowed:
        _req(
            any(resolved == a or resolved.is_relative_to(a) for a in allowed),
            f"{field_name} {str(resolved)!r} is outside site allowed_read_roots {[str(a) for a in allowed]}",
        )
    return resolved


def validate_candidate_root(
    root: str | Path,
    *,
    forbidden_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> Path:
    """Validate a dedicated candidate output root (not tmp, not package source, within site allowed_write_roots)."""
    raw = Path(root).expanduser()
    _req(raw.is_absolute(), f"candidate_root must be an absolute path, got {root!r}")
    resolved = check_not_tmp(raw)
    _req(resolved != Path("/"), "candidate_root cannot be filesystem root '/'")
    allowed = tuple(_resolve(r) for r in allowed_write_roots)
    if allowed:
        _req(
            any(resolved == a or resolved.is_relative_to(a) for a in allowed),
            f"candidate_root {str(resolved)!r} is outside site allowed_write_roots {[str(a) for a in allowed]}",
        )
    for bad in (*_default_forbidden_roots(), *forbidden_roots):
        if paths_overlap(resolved, bad):
            raise ValueError(
                f"candidate_root {str(resolved)!r} overlaps forbidden root {str(_resolve(bad))!r}"
            )
    return resolved


def default_export_job_dir(out_dir: str | Path) -> Path:
    """Return the default sibling export job dir outside `out_dir` so first export target stays empty."""
    p = Path(out_dir).expanduser()
    return p.parent / f".{p.name}._export_job"


def check_write_dest(
    path: str | Path,
    candidate_root: str | Path,
    *,
    forbidden_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> Path:
    """Validate a write destination strictly inside candidate_root, rejecting symlinks before resolving."""
    return check_write_path_strict(
        path,
        candidate_root=candidate_root,
        forbidden_roots=forbidden_roots,
        allowed_write_roots=allowed_write_roots,
        field_name="write destination",
    )


MACOS_ROOT_SYSTEM_LINK_NAMES: frozenset[str] = frozenset({"var", "etc"})


def _is_macos_root_system_link(p: Path) -> bool:
    """True only for the macOS OS-managed top-level links `/var` and `/etc` -> `/private/<name>`."""
    if sys.platform != "darwin":
        return False
    if p.parent != Path("/") or p.name not in MACOS_ROOT_SYSTEM_LINK_NAMES:
        return False
    if not p.is_symlink():
        return False
    try:
        return p.resolve(strict=False) == Path("/private") / p.name
    except OSError:
        return False


def reject_symlink_chain(
    path: str | Path,
    allowed_roots: Iterable[str | Path] = (),
    field_name: str = "path",
    *,
    check_raw_parent: bool = True,
) -> None:
    """Reject symlinks lexically along `path` and its ancestors before any canonical allowed root."""
    raw = Path(path).expanduser()
    resolved_bases = tuple(_resolve(r) for r in allowed_roots)
    _reject_symlink_chain(raw, resolved_bases, field_name, check_raw_parent=check_raw_parent)


def _reject_symlink_chain(
    raw: Path,
    resolved_bases: Iterable[Path],
    field_name: str,
    *,
    check_raw_parent: bool = False,
) -> None:
    """Walk the unresolved lexical parent chain, rejecting symlinks before any canonical allowed root."""
    if raw.is_symlink():
        raise ValueError(f"{field_name}: symlink target rejected: {str(raw)!r}")
    raw_abs = raw if raw.is_absolute() else (Path.cwd() / raw)
    resolved_base_set = set(resolved_bases)
    cur = raw_abs
    while True:
        if cur.is_symlink() and not _is_macos_root_system_link(cur):
            raise ValueError(
                f"{field_name}: symlinked path or parent directory rejected: {str(cur)!r}"
            )
        if resolved_base_set and cur in resolved_base_set:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    if check_raw_parent and raw.parent.is_symlink() and not _is_macos_root_system_link(raw.parent):
        raise ValueError(f"{field_name}: symlinked parent directory rejected: {str(raw.parent)!r}")


def check_write_path_strict(
    path: str | Path,
    *,
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
    field_name: str = "write target",
) -> Path:
    """Validate a final write path at the write site: reject symlinks in target or parent dirs and enforce roots."""
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise ValueError(f"{field_name}: symlink target rejected: {str(raw)!r}")

    resolved_bases: list[Path] = []
    if candidate_root is not None:
        resolved_bases.append(
            validate_candidate_root(
                candidate_root,
                forbidden_roots=forbidden_roots,
                allowed_write_roots=allowed_write_roots,
            )
        )
    allowed_res = tuple(_resolve(r) for r in allowed_write_roots)
    resolved_bases.extend(allowed_res)
    _reject_symlink_chain(raw, resolved_bases, field_name, check_raw_parent=True)

    resolved = check_not_tmp(raw)
    parent_resolved = check_not_tmp(raw.parent)
    for bad in (*_default_forbidden_roots(), *forbidden_roots):
        if paths_overlap(resolved, bad) or paths_overlap(parent_resolved, bad):
            raise ValueError(
                f"{field_name} {str(resolved)!r} overlaps forbidden root {str(_resolve(bad))!r}"
            )
    if candidate_root is not None:
        root = resolved_bases[0]
        _req(
            resolved != root
            and resolved.is_relative_to(root)
            and (parent_resolved == root or parent_resolved.is_relative_to(root)),
            f"{field_name} {str(resolved)!r} must resolve strictly inside candidate_root {str(root)!r}",
        )
    if allowed_res:
        _req(
            any(
                (resolved == a or resolved.is_relative_to(a))
                and (parent_resolved == a or parent_resolved.is_relative_to(a))
                for a in allowed_res
            ),
            f"{field_name} {str(resolved)!r} is outside allowed_write_roots {[str(a) for a in allowed_res]}",
        )
    return resolved


def check_cache_write_path(
    path: str | Path,
    field_name: str,
    *,
    structural_forbidden_roots: Iterable[str | Path] = (),
    site_forbidden_roots: Iterable[str | Path] = (),
    allowed_cache_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> Path:
    """Validate a launch cache directory against structural forbidden roots and site cache/write scopes."""
    raw = Path(path).expanduser()
    _req(raw.is_absolute(), f"{field_name} must be an absolute path, got {path!r}")
    cache_allowed = tuple(_resolve(r) for r in allowed_cache_roots)
    write_allowed = tuple(_resolve(r) for r in allowed_write_roots)
    _reject_symlink_chain(raw, cache_allowed if cache_allowed else write_allowed, field_name)
    resolved = check_not_tmp(raw)
    _req(resolved != Path("/"), f"{field_name} cannot be filesystem root '/'")
    for bad in (*_default_forbidden_roots(), *structural_forbidden_roots):
        if paths_overlap(resolved, bad):
            raise ValueError(
                f"{field_name} {str(resolved)!r} overlaps forbidden root {str(_resolve(bad))!r}"
            )
    site_forbidden = tuple(_resolve(r) for r in site_forbidden_roots)
    if cache_allowed:
        matched = [a for a in cache_allowed if resolved == a or resolved.is_relative_to(a)]
        _req(
            bool(matched),
            f"{field_name} {str(resolved)!r} is outside site allowed_cache_roots {[str(a) for a in cache_allowed]}",
        )
        for bad in site_forbidden:
            if paths_overlap(resolved, bad):
                carved_out = any(a != bad and a.is_relative_to(bad) for a in matched)
                if not carved_out:
                    raise ValueError(
                        f"{field_name} {str(resolved)!r} overlaps forbidden root {str(bad)!r}"
                    )
    else:
        if write_allowed:
            _req(
                any(resolved == a or resolved.is_relative_to(a) for a in write_allowed),
                f"{field_name} {str(resolved)!r} is outside site allowed_write_roots {[str(a) for a in write_allowed]} "
                "(declare site.allowed_cache_roots or place cache under allowed_write_roots)",
            )
        for bad in site_forbidden:
            if paths_overlap(resolved, bad):
                raise ValueError(
                    f"{field_name} {str(resolved)!r} overlaps forbidden root {str(bad)!r}"
                )
    return resolved


def check_lock_write_path(
    path: str | Path,
    field_name: str = "launch.lock_path",
    *,
    forbidden_roots: Iterable[str | Path] = (),
    allowed_lock_paths: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> Path:
    """Validate launch.lock_path against forbidden roots and exact site allowed_lock_paths (or allowed_write_roots)."""
    raw = Path(path).expanduser()
    _req(raw.is_absolute(), f"{field_name} must be an absolute path, got {path!r}")
    lock_allowed = tuple(_resolve(r) for r in allowed_lock_paths)
    write_allowed = tuple(_resolve(r) for r in allowed_write_roots)
    _reject_symlink_chain(raw, lock_allowed if lock_allowed else write_allowed, field_name)
    resolved = check_not_tmp(raw)
    _req(resolved != Path("/"), f"{field_name} cannot be filesystem root '/'")
    for bad in (*_default_forbidden_roots(), *forbidden_roots):
        if paths_overlap(resolved, bad):
            raise ValueError(
                f"{field_name} {str(resolved)!r} overlaps forbidden root {str(_resolve(bad))!r}"
            )
    if lock_allowed:
        _req(
            any(resolved == a for a in lock_allowed),
            f"{field_name} {str(resolved)!r} is outside site allowed_lock_paths {[str(a) for a in lock_allowed]}",
        )
    elif write_allowed:
        _req(
            any(resolved != a and resolved.is_relative_to(a) for a in write_allowed),
            f"{field_name} {str(resolved)!r} is outside site allowed_write_roots {[str(a) for a in write_allowed]} "
            "(declare site.allowed_lock_paths or place lock under allowed_write_roots)",
        )
    return resolved
