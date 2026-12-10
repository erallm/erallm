"""0-torch CPU unit tests for `erallm-quant presets [--presets <json>] [--json]`."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from erallm_quant import cli, config


def test_presets_cli_text_lists_builtin_presets_and_site_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(config.SITE_ENV, raising=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["presets"])
    assert rc == 0
    out = buf.getvalue()
    assert "4.2bpw" in out
    assert "4.2401" in out
    assert "ce52126f" in out
    assert "3.3bpw" in out
    assert "3.3030" in out
    assert "6931dcaa" in out
    assert "--site" in out
    assert config.SITE_ENV in out
    assert "4.2bpw.json" not in out
    assert "3.3bpw.json" not in out
    assert config.find_forbidden_public_terms(out) == []
    assert "torch" not in sys.modules


def test_presets_cli_json_schema_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(config.SITE_ENV, raising=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["presets", "--json"])
    assert rc == 0
    raw = buf.getvalue()
    assert config.find_forbidden_public_terms(raw) == []
    data = json.loads(raw)
    assert data["schema_version"] == 1
    assert data["match_tolerance_bpw"] == pytest.approx(0.05)
    assert data["requires_site"] is True
    assert "--site" in data["note"]
    assert [p["preset_id"] for p in data["presets"]] == ["4.2bpw", "3.3bpw"]

    first, second = data["presets"]
    assert first["status"] == "measured"
    assert first["target_bpw"] == pytest.approx(4.2)
    assert first["measured_bpw"] == pytest.approx(4.2401)
    assert first["manifest_prefix"] == "ce52126f"
    assert first["measurement_sha256"].startswith("ce52126f")
    assert "internal_config" not in first

    assert second["status"] == "measured"
    assert second["target_bpw"] == pytest.approx(3.3)
    assert second["measured_bpw"] == pytest.approx(3.303)
    assert second["manifest_prefix"] == "6931dcaa"
    assert "internal_config" not in second


def test_presets_cli_custom_registry_with_pending_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.SITE_ENV, raising=False)
    custom = {
        "schema_version": 1,
        "match_tolerance_bpw": 0.05,
        "presets": [
            {
                "preset_id": "4.2bpw",
                "status": "measured",
                "variant": "4.2bpw",
                "bpw": 4.21,
                "measurement_sha256": "a" * 64,
                "internal_config": "4.2bpw.json",
            },
            {
                "preset_id": "3.3bpw",
                "status": "pending_measurement",
                "variant": None,
                "bpw": None,
                "measurement_sha256": None,
                "internal_config": "3.3bpw.json",
            },
        ],
    }
    custom_p = tmp_path / "custom_presets.json"
    custom_p.write_text(json.dumps(custom, indent=2), encoding="utf-8")

    buf_json = io.StringIO()
    with redirect_stdout(buf_json):
        rc = cli.main(["presets", "--presets", str(custom_p), "--json"])
    assert rc == 0
    data = json.loads(buf_json.getvalue())
    assert data["presets"][0]["manifest_prefix"] == "aaaaaaaa"
    assert data["presets"][1]["status"] == "pending_measurement"
    assert data["presets"][1]["target_bpw"] == pytest.approx(3.3)
    assert data["presets"][1]["measured_bpw"] is None
    assert data["presets"][1]["manifest_prefix"] is None

    buf_text = io.StringIO()
    with redirect_stdout(buf_text):
        rc_txt = cli.main(["presets", "--presets", str(custom_p)])
    assert rc_txt == 0
    assert "pending_measurement" in buf_text.getvalue()
