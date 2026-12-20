"""0-GPU, 0-torch unit tests for `erallm-format` CLI (`--version`, `verify`, `inspect`)."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from erallm_format import CHECKPOINT_FORMAT_ID, CODEBOOK_DIGEST_PREFIX, CODEBOOK_DIGEST_SHA256
from erallm_format.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[3]
MINIMAL_CKPT = REPO_ROOT / "format/vectors/minimal_checkpoint"


def test_cli_version_and_help() -> None:
    out_ver = io.StringIO()
    with redirect_stdout(out_ver):
        rc = cli_main(["--version"])
    assert rc == 0
    assert CHECKPOINT_FORMAT_ID in out_ver.getvalue()
    assert CODEBOOK_DIGEST_PREFIX in out_ver.getvalue()

    out_help = io.StringIO()
    with redirect_stdout(out_help):
        rc_help = cli_main([])
    assert rc_help == 0
    assert "verify" in out_help.getvalue()
    assert "inspect" in out_help.getvalue()
    assert "torch" not in sys.modules


def test_cli_verify_minimal_checkpoint_text_and_json() -> None:
    out_txt = io.StringIO()
    with redirect_stdout(out_txt):
        rc_txt = cli_main(["verify", str(MINIMAL_CKPT)])
    assert rc_txt == 0
    txt = out_txt.getvalue()
    assert "ok:" in txt
    assert "synthetic_moe_v1" in txt
    assert CODEBOOK_DIGEST_PREFIX in txt

    out_json = io.StringIO()
    with redirect_stdout(out_json):
        rc_json = cli_main(["verify", str(MINIMAL_CKPT), "--json"])
    assert rc_json == 0
    data = json.loads(out_json.getvalue())
    assert data["status"] == "ok"
    assert data["format"] == CHECKPOINT_FORMAT_ID
    assert data["format_version"] == 1
    assert data["architecture"] == "synthetic_moe_v1"
    assert data["tensor_count"] == 1
    assert data["aux_container_count"] == 1
    assert data["codecs"] == ["affine", "raw", "trellis-w15"]
    assert data["trellis_w15_digest"] == CODEBOOK_DIGEST_SHA256
    assert len(data["manifest_sha256"]) == 64
    assert data["manifest_prefix"] == data["manifest_sha256"][:8]


def test_cli_inspect_minimal_checkpoint_text_and_json() -> None:
    out_txt = io.StringIO()
    with redirect_stdout(out_txt):
        rc_txt = cli_main(["inspect", str(MINIMAL_CKPT)])
    assert rc_txt == 0
    txt = out_txt.getvalue()
    assert "synthetic_moe_v1" in txt
    assert "trellis-w15=1" in txt
    assert "Q4PLES1" in txt

    out_json = io.StringIO()
    with redirect_stdout(out_json):
        rc_json = cli_main(["inspect", str(MINIMAL_CKPT), "--json"])
    assert rc_json == 0
    data = json.loads(out_json.getvalue())
    assert data["status"] == "ok"
    assert data["architecture"]["id"] == "synthetic_moe_v1"
    assert data["architecture"]["num_layers"] == 1
    assert data["architecture"]["hidden_size"] == 128
    assert data["tensor_count"] == 1
    assert data["tensors_by_codec"] == {"trellis-w15": 1}
    assert data["shard_count"] == 1
    assert data["shards"] == [{"file": "weights_00001.bin", "bytes": 9016}]
    assert data["aux_containers"]["ple"]["container"] == "Q4PLES1"
    assert data["aux_containers"]["ple"]["bytes"] == 2960
    assert "layers.0.proj" in data["tensors"]


def test_cli_verify_and_inspect_reject_invalid_checkpoint(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_ckpt"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text('{"format": "wrong", "format_version": 1}\n')

    err_txt = io.StringIO()
    with redirect_stderr(err_txt):
        rc_err = cli_main(["verify", str(bad_dir)])
    assert rc_err == 1
    assert "unsupported format" in err_txt.getvalue()

    out_err_json = io.StringIO()
    with redirect_stdout(out_err_json):
        rc_json = cli_main(["inspect", str(bad_dir), "--json"])
    assert rc_json == 1
    err_data = json.loads(out_err_json.getvalue())
    assert err_data["status"] == "error"
    assert "unsupported format" in err_data["error"]

    missing = tmp_path / "does_not_exist"
    err_missing = io.StringIO()
    with redirect_stderr(err_missing):
        rc_missing = cli_main(["verify", str(missing)])
    assert rc_missing == 1
