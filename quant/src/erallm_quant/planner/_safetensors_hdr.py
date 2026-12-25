"""Header-only safetensors index/shard loader and shape/dtype validator."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from erallm_quant.capture.io import read_safetensors_header
from erallm_quant.config.guards import _is_int, _req, check_read_path

from .payload import DTYPE_ITEMSIZE


def _loads_no_dup_keys(raw_text: str, context: str) -> Any:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r} in {context}")
            out[k] = v
        return out

    return json.loads(raw_text, object_pairs_hook=_hook)


def _list_safetensors_entries(dirs: Iterable[Path]) -> dict[Path, str]:
    """List every `.safetensors` directory entry (including dotfiles and symlinks) without collapsing aliases."""
    found: dict[Path, str] = {}
    for d in sorted({p.resolve() for p in dirs}):
        if not d.is_dir():
            continue
        for c in sorted(d.iterdir()):
            if (c.is_file() or c.is_symlink()) and c.suffix.lower() == ".safetensors":
                found[d / c.name] = c.name
    return found


def _read_all_safetensors_headers(
    model_dir: Path,
    eff_roots: tuple[str | Path, ...],
) -> dict[str, tuple[tuple[int, ...], str]]:
    idx_path = model_dir / "model.safetensors.index.json"
    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    if idx_path.is_file():
        idx_real = check_read_path(idx_path, eff_roots, "model.safetensors.index.json")
        idx_obj = _loads_no_dup_keys(idx_real.read_text(encoding="utf-8"), str(idx_real))
        raw_wm = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
        if not isinstance(raw_wm, dict) or not raw_wm:
            raise ValueError(f"invalid or empty weight_map in {idx_real}")
        weight_map: dict[str, str] = {}
        for k, v in raw_wm.items():
            if not isinstance(k, str) or not k or not isinstance(v, str) or not v:
                raise ValueError(f"invalid weight_map entry ({k!r}: {v!r}) in {idx_real}")
            weight_map[k] = v
        shard_real_by_name: dict[str, Path] = {}
        shards_by_real: dict[Path, tuple[str, dict[str, Any]]] = {}
        indexed_entries: set[Path] = set()
        scan_dirs: list[Path] = [model_dir]
        for shard_name in sorted(set(weight_map.values())):
            sp = Path(shard_name)
            if "\\" in shard_name or sp.is_absolute() or ".." in sp.parts:
                raise ValueError(f"safetensors shard path escapes model_dir: {shard_name!r}")
            cand_path = model_dir / sp
            shard_real = check_read_path(cand_path, eff_roots, f"safetensors shard {shard_name!r}")
            if not shard_real.is_file():
                raise FileNotFoundError(f"missing safetensors shard: {shard_real}")
            if shard_real in shards_by_real:
                raise ValueError(
                    f"duplicate safetensors shard alias {shard_name!r} "
                    f"pointing to same file as {shards_by_real[shard_real][0]!r}"
                )
            shard_real_by_name[shard_name] = shard_real
            indexed_entries.add(cand_path.parent.resolve() / cand_path.name)
            scan_dirs.append(cand_path.parent)
            scan_dirs.append(shard_real.parent)
            hdr, _ = read_safetensors_header(shard_real)
            shards_by_real[shard_real] = (shard_name, hdr)
        allowed_entries = indexed_entries | set(shards_by_real.keys())
        all_dir_st = _list_safetensors_entries(scan_dirs)
        unindexed = sorted(name for p, name in all_dir_st.items() if p not in allowed_entries)
        if unindexed:
            raise ValueError(f"unindexed safetensors shard(s) in {model_dir}: {unindexed[:5]}")
        seen_shard_of: dict[str, str] = {}
        for shard_real, (shard_label, hdr) in sorted(
            shards_by_real.items(), key=lambda kv: kv[1][0]
        ):
            for key in sorted(hdr):
                if key in seen_shard_of:
                    raise ValueError(
                        f"duplicate tensor key {key!r} across safetensors shards "
                        f"{seen_shard_of[key]!r} and {shard_label!r}"
                    )
                seen_shard_of[key] = shard_label
                if key not in weight_map:
                    raise ValueError(
                        f"unindexed tensor {key!r} present in shard {shard_label!r} "
                        "is missing from model.safetensors.index.json weight_map"
                    )
                mapped_shard = weight_map[key]
                if shard_real_by_name[mapped_shard] != shard_real:
                    raise ValueError(
                        f"tensor {key!r} present in shard {shard_label!r} but "
                        f"model.safetensors.index.json maps it to {mapped_shard!r}"
                    )
        for key, shard_name in sorted(weight_map.items()):
            _lbl, hdr = shards_by_real[shard_real_by_name[shard_name]]
            if key not in hdr:
                raise KeyError(f"tensor {key!r} listed in index but missing from {shard_name!r}")
            specs[key] = _extract_meta_shape_dtype(key, hdr[key])
        return specs

    single = model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"neither {idx_path} nor {single} found")
    single_real = check_read_path(single, eff_roots, "model.safetensors")
    single_entry = model_dir.resolve() / "model.safetensors"
    allowed_single = {single_entry, single_real}
    all_single_st = _list_safetensors_entries((model_dir, single_real.parent))
    extra_st = sorted(name for p, name in all_single_st.items() if p not in allowed_single)
    if extra_st:
        raise ValueError(
            f"multiple safetensors files in {model_dir} without model.safetensors.index.json: {extra_st[:5]}"
        )
    hdr, _ = read_safetensors_header(single_real)
    for key, meta in sorted(hdr.items()):
        specs[str(key)] = _extract_meta_shape_dtype(str(key), meta)
    return specs


def _extract_meta_shape_dtype(key: str, meta: Any) -> tuple[tuple[int, ...], str]:
    if not isinstance(meta, dict):
        raise ValueError(f"tensor {key!r}: invalid safetensors metadata {type(meta).__name__}")
    raw_shape = meta.get("shape")
    dtype = meta.get("dtype")
    if not isinstance(raw_shape, (list, tuple)) or not isinstance(dtype, str):
        raise ValueError(f"tensor {key!r}: invalid shape/dtype metadata {meta!r}")
    return _validate_shape_dtype(key, raw_shape, dtype), dtype


def _validate_shape_dtype(name: str, raw_shape: Iterable[Any], dtype: str) -> tuple[int, ...]:
    _req(
        isinstance(dtype, str) and dtype in DTYPE_ITEMSIZE,
        f"tensor {name!r}: unsupported safetensors dtype {dtype!r}",
    )
    dims: list[int] = []
    for dim in raw_shape:
        _req(
            _is_int(dim) and int(dim) >= 0,
            f"tensor {name!r}: invalid shape dimension {dim!r}",
        )
        dims.append(int(dim))
    return tuple(dims)


# Conservative upper bound for `export/tokenizer_cfg.py:synthesize_tokenizer_json_pure_python`
# (`indent=2`, `ensure_ascii=True`: ~5.83x `tiktoken.model` on Qwen4's 248k BPE vocab + JSON skeleton).
_SYNTH_TOKENIZER_JSON_MULTIPLIER = 6
_SYNTH_TOKENIZER_JSON_OVERHEAD_BYTES = 4096


def _sum_asset_file_bytes(resolved_dir: Path, roots: tuple[str | Path, ...]) -> int:
    """Match export/tokenizer_cfg.py source precedence for the disk-size assets.

    Manifest bytes and safetensors headers are reserved separately. When only
    `tiktoken.model` is present (no `tokenizer.json` in `tokenizer-compat/` or
    the model root), reserves space for the synthesized `tokenizer.json` written
    at export time.
    """
    compat = resolved_dir / "tokenizer-compat"
    hf = (compat, resolved_dir)
    total = 0
    tiktoken_bytes = 0
    has_tokenizer_json = False
    for name, dirs in (
        ("LICENSE", (resolved_dir,)),
        ("generation_config.json", (resolved_dir,)),
        ("tiktoken.model", (resolved_dir, compat)),
        ("tokenizer.json", hf),
        ("tokenizer_config.json", hf),
        ("special_tokens_map.json", hf),
        ("chat_template.jinja", hf),
    ):
        for directory in dirs:
            candidate = directory / name
            if candidate.is_file():
                size = check_read_path(candidate, roots, name).stat().st_size
                total += size
                if name == "tiktoken.model":
                    tiktoken_bytes = size
                elif name == "tokenizer.json":
                    has_tokenizer_json = True
                break
    if not has_tokenizer_json and tiktoken_bytes > 0:
        total += (
            _SYNTH_TOKENIZER_JSON_MULTIPLIER * tiktoken_bytes + _SYNTH_TOKENIZER_JSON_OVERHEAD_BYTES
        )
    return total
