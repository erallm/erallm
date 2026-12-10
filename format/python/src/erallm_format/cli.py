"""0-torch CLI entry point for `erallm-format` (`--version`, `verify`, `inspect`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from erallm_format import (
    CHECKPOINT_FORMAT_ID,
    CHECKPOINT_FORMAT_VERSION,
    CODEBOOK_DIGEST_PREFIX,
    CODEC_ID,
    Manifest,
    __version__,
    manifest_to_dict,
    open_checkpoint,
    verify_builtin_trellis_w15,
)

PACKAGE_VERSION = __version__


def _manifest_sha256(checkpoint_dir: Path) -> str:
    return hashlib.sha256((checkpoint_dir / "manifest.json").read_bytes()).hexdigest()


def _collect_shards(checkpoint_dir: Path, manifest: Manifest) -> list[dict[str, Any]]:
    names: set[str] = set()
    for tensor in manifest.tensors.values():
        if tensor.shard is not None:
            names.add(tensor.shard)
        if tensor.groups is not None:
            for grp in tensor.groups:
                names.add(grp.shard)
    return [
        {"file": name, "bytes": (checkpoint_dir / name).stat().st_size} for name in sorted(names)
    ]


def _build_verify_payload(
    checkpoint_dir: Path, manifest: Manifest, digest: str, manifest_sha256: str
) -> dict[str, Any]:
    return {
        "status": "ok",
        "checkpoint": str(checkpoint_dir),
        "format": manifest.format,
        "format_version": manifest.format_version,
        "architecture": manifest.architecture.id,
        "num_layers": manifest.architecture.num_layers,
        "hidden_size": manifest.architecture.hidden_size,
        "tensor_count": len(manifest.tensors),
        "aux_container_count": len(manifest.aux_containers),
        "codecs": sorted(manifest.codecs),
        "trellis_w15_digest": digest,
        "manifest_sha256": manifest_sha256,
        "manifest_prefix": manifest_sha256[:8],
    }


def _build_inspect_payload(
    checkpoint_dir: Path, manifest: Manifest, digest: str, manifest_sha256: str
) -> dict[str, Any]:
    raw_dict = manifest_to_dict(manifest)
    codec_counts = Counter(t.codec for t in manifest.tensors.values())
    shards = _collect_shards(checkpoint_dir, manifest)
    aux_out: dict[str, dict[str, Any]] = {}
    aux_total_bytes = 0
    for name, aux in sorted(manifest.aux_containers.items()):
        sz = (checkpoint_dir / aux.file).stat().st_size
        aux_total_bytes += sz
        aux_out[name] = {**raw_dict["aux_containers"][name], "bytes": sz}

    shard_total_bytes = sum(int(s["bytes"]) for s in shards)
    return {
        "status": "ok",
        "checkpoint": str(checkpoint_dir),
        "format": manifest.format,
        "format_version": manifest.format_version,
        "trellis_w15_digest": digest,
        "manifest_sha256": manifest_sha256,
        "manifest_prefix": manifest_sha256[:8],
        "architecture": raw_dict["architecture"],
        "eos_token_ids": raw_dict["eos_token_ids"],
        "codecs": raw_dict["codecs"],
        "tensor_count": len(manifest.tensors),
        "tensors_by_codec": {k: codec_counts[k] for k in sorted(codec_counts)},
        "shard_count": len(shards),
        "shard_bytes": shard_total_bytes,
        "aux_bytes": aux_total_bytes,
        "shards": shards,
        "aux_containers": aux_out,
        "tensors": raw_dict["tensors"],
    }


def _format_inspect_text(payload: dict[str, Any]) -> str:
    arch = payload["architecture"]
    codec_summary = ", ".join(f"{k}={v}" for k, v in payload["tensors_by_codec"].items()) or "none"
    lines = [
        f"Checkpoint: {payload['checkpoint']}",
        f"Format:     {payload['format']} v{payload['format_version']} (manifest={payload['manifest_prefix']})",
        f"Arch:       {arch['id']} (layers={arch['num_layers']}, hidden_size={arch['hidden_size']})",
        f"Codecs:     {', '.join(sorted(payload['codecs']))}",
        f"EOS IDs:    {payload['eos_token_ids']}",
        f"Tensors:    {payload['tensor_count']} ({codec_summary})",
        f"Shards:     {payload['shard_count']} ({payload['shard_bytes']} bytes)",
    ]
    if payload["aux_containers"]:
        aux_parts = [
            f"{k}:{v['container']} v{v['version']} ({v['file']}, {v['bytes']} bytes, rows={v['total_rows']})"
            for k, v in payload["aux_containers"].items()
        ]
        lines.append(f"Aux:        {'; '.join(aux_parts)}")
    else:
        lines.append("Aux:        none")
    return "\n".join(lines)


def _emit_error(checkpoint_dir: Path, exc: Exception, *, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {"status": "error", "checkpoint": str(checkpoint_dir), "error": str(exc)},
                indent=2,
                allow_nan=False,
            )
        )
    else:
        print(f"error: {checkpoint_dir}: {exc}", file=sys.stderr)
    return 1


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="erallm-format",
        description="Reference erallm-checkpoint v1 verifier and inspector (0-GPU, 0-torch)",
    )
    ap.add_argument("--version", action="store_true", help="print package and format info")
    sub = ap.add_subparsers(dest="cmd", required=False)

    p_ver = sub.add_parser(
        "verify", help="Validate checkpoint manifest, shards, codec digest, and aux containers"
    )
    p_ver.add_argument("checkpoint_dir", help="Path to an erallm-checkpoint v1 directory")
    p_ver.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit validation result as JSON"
    )

    p_ins = sub.add_parser(
        "inspect", help="Validate and inspect checkpoint architecture, tensors, shards, and aux"
    )
    p_ins.add_argument("checkpoint_dir", help="Path to an erallm-checkpoint v1 directory")
    p_ins.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit inspection details as JSON"
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    """Run `erallm-format` CLI subcommands."""
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.version:
        verify_builtin_trellis_w15()
        print(
            f"erallm-format {PACKAGE_VERSION} "
            f"(format={CHECKPOINT_FORMAT_ID} v{CHECKPOINT_FORMAT_VERSION} "
            f"codec={CODEC_ID} digest={CODEBOOK_DIGEST_PREFIX})"
        )
        return 0
    if not args.cmd:
        ap.print_help()
        return 0

    ckpt_dir = Path(args.checkpoint_dir)
    try:
        digest = verify_builtin_trellis_w15()
        manifest = open_checkpoint(ckpt_dir)
        m_sha = _manifest_sha256(ckpt_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _emit_error(ckpt_dir, exc, as_json=args.as_json)

    if args.cmd == "verify":
        payload = _build_verify_payload(ckpt_dir, manifest, digest, m_sha)
        if args.as_json:
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            print(
                f"ok: checkpoint={ckpt_dir} format={manifest.format} v{manifest.format_version} "
                f"arch={manifest.architecture.id} tensors={len(manifest.tensors)} "
                f"aux={len(manifest.aux_containers)} manifest={m_sha[:8]} "
                f"digest={CODEBOOK_DIGEST_PREFIX}"
            )
        return 0

    if args.cmd == "inspect":
        payload = _build_inspect_payload(ckpt_dir, manifest, digest, m_sha)
        if args.as_json:
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            print(_format_inspect_text(payload))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
