"""Mechanical public-surface snapshots for Python packages (`__all__` & `erallm-quant` CLI help)."""

from __future__ import annotations

import re

import erallm_format
import erallm_quant
from erallm_quant import cli

_EXPECTED_QUANT_ALL = [
    "Allocation",
    "Recipe",
    "__version__",
]

_EXPECTED_FORMAT_ALL = [
    "ALLOWED_AFFINE_BITS",
    "ALLOWED_AFFINE_GROUP_SIZES",
    "ALLOWED_RAW_DTYPES",
    "ArchitectureSpec",
    "AuxContainerSpec",
    "CHECKPOINT_FORMAT_ID",
    "CHECKPOINT_FORMAT_VERSION",
    "CODEBOOK_DIGEST_PREFIX",
    "CODEBOOK_DIGEST_SHA256",
    "CODEBOOK_DIGEST_U32",
    "CODEC_AFFINE",
    "CODEC_ID",
    "CODEC_RAW",
    "CODEC_TRELLIS_W15",
    "CONTAINER_Q4PLES1",
    "CodecDeclaration",
    "EncodedTensorSpec",
    "MAX_RAGGED_GROUPS",
    "Manifest",
    "Q4PLES1_FLAG_MEAN_FP8",
    "Q4PLES1_FLAG_UNIFORM_F",
    "Q4PLES1_FLAG_VALIN_UNIT_NORM",
    "Q4PLES1_HEADER_BYTES",
    "Q4PLES1_HEADER_FMT",
    "Q4PLES1_HEAD_DIM",
    "Q4PLES1_MAGIC",
    "Q4PLES1_N_HEADS",
    "Q4PLES1_SCALE_BITS",
    "Q4PLES1_VERSION",
    "Q4Ples1Header",
    "RATE_N_HI",
    "RATE_N_LO",
    "RaggedGroupSpec",
    "TRELLIS_W15_TABLE",
    "WINDOW_BITS",
    "WINDOW_MASK",
    "__version__",
    "compute_trellis_w15_digest",
    "manifest_to_dict",
    "open_checkpoint",
    "pack_q4ples1_bytes",
    "parse_q4ples1_header",
    "trellis_w15_pair",
    "validate_manifest",
    "validate_q4ples1_file",
    "validate_safe_relative_file",
    "verify_builtin_trellis_w15",
    "write_checkpoint_manifest",
]

_FORBIDDEN_PUBLIC_CLI_RE = re.compile(
    r"(?:"
    + r"Q3"
    + r"8_"
    + r"|wa"
    + r"ve[0-9]+"
    + r"|st"
    + r"age-b"
    + r"|st"
    + r"age-a-dir"
    + r"|expert-"
    + r"arm|ple-"
    + r"arm"
    + r"|v2_"
    + r"high|v2_"
    + r"compact"
    + r"|Ti"
    + r"er [AB]"
    + r"|ev"
    + r"orun|ev"
    + r"ostack|sp"
    + r"ec1|q"
    + r"4c"
    + r")",
    re.IGNORECASE,
)


def test_python_top_level_all_snapshots() -> None:
    """Any addition/removal to top-level public exports must deliberately update this snapshot."""
    assert sorted(erallm_quant.__all__) == _EXPECTED_QUANT_ALL
    assert sorted(erallm_format.__all__) == _EXPECTED_FORMAT_ALL


def test_erallm_quant_cli_help_has_no_leaked_internal_codenames() -> None:
    """Public argparse help output for erallm-quant and all subcommands stays clean."""
    parser = cli._build_cli_parser()  # pyright: ignore[reportPrivateUsage]
    texts = [parser.format_help()]
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict):
            for sub in choices.values():
                if hasattr(sub, "format_help"):
                    texts.append(sub.format_help())
    combined = "\n".join(texts)
    hits = _FORBIDDEN_PUBLIC_CLI_RE.findall(combined)
    assert hits == [], f"leaked internal codenames in erallm-quant CLI help: {hits}"
    assert "--experts-dir" in combined
    assert "--packed-experts-dir" in combined
    assert "--expert-variant" in combined
    assert "--ple-variant" in combined
    assert "Stage C" not in combined
