"""0-GPU unit tests for `erallm-quant` domain types, format contract reuse, budgets, and `_deps`."""

from __future__ import annotations

import builtins
import hashlib
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

import erallm_format
import erallm_quant
from erallm_quant import Allocation, Recipe, _deps, kernels, trellis
from erallm_quant.cli import main as cli_main
from erallm_quant.config import (
    PRESETS_DIR,
    BudgetConfig,
    load_config,
)


def _site_vars(tmp_path: Path) -> dict[str, str]:
    return {
        "research_root": str(tmp_path / "res"),
        "calib_root": str(tmp_path / "cal"),
        "lock_path": str(tmp_path / "locks" / "quant.lock"),
        "candidate_root": str(tmp_path / "out"),
        "cache_root": str(tmp_path / "cache"),
    }


def test_recipe_validates_against_format_contract() -> None:
    alloc = Allocation(units_by_layer=(3200, 3168, 3136, 3104))
    assert alloc.total_units == 12608
    recipe = Recipe(name="compact-4b", codec="trellis-w15", default_rate_n=64, allocation=alloc)
    recipe.validate()


def test_recipe_rejects_invalid_rate() -> None:
    alloc = Allocation(units_by_layer=(2384,))
    bad = Recipe(name="bad", codec="trellis-w15", default_rate_n=63, allocation=alloc)
    with pytest.raises(ValueError, match="invalid trellis-w15 rate_n"):
        bad.validate()


def test_allocation_rejects_bool_and_nonpositive() -> None:
    with pytest.raises(ValueError):
        Allocation(units_by_layer=())
    with pytest.raises(ValueError):
        Allocation(units_by_layer=(0,))
    with pytest.raises(ValueError):
        Allocation(units_by_layer=(True,))  # type: ignore[arg-type]


def test_cli_version_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["--version"]) == 0
    out = capsys.readouterr().out.strip()
    assert (
        out
        == f"erallm-quant {erallm_quant.__version__} (codec={erallm_format.CODEC_ID} digest={erallm_format.CODEBOOK_DIGEST_PREFIX})"
    )


def test_package_versions_match_pyproject() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[2]
    seen: set[str] = set()
    for mod, pyproject in (
        (erallm_quant, root / "quant/pyproject.toml"),
        (erallm_format, root / "format/python/pyproject.toml"),
    ):
        declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        assert mod.__version__ == declared
        assert "__version__" in mod.__all__
        seen.add(declared)
    assert len(seen) == 1


def test_recipe_config_to_recipe_bridge_on_shipped_presets(tmp_path: Path) -> None:
    sv = _site_vars(tmp_path)
    cfg_hi = load_config(PRESETS_DIR / "4.2bpw.json", overrides=sv)
    rec_hi = cfg_hi.to_recipe()
    assert rec_hi.name == "4.2bpw"
    assert rec_hi.codec == erallm_format.CODEC_ID
    assert rec_hi.default_rate_n == 64
    assert len(rec_hi.allocation.units_by_layer) == 40
    assert rec_hi.allocation.total_units == 40 * 3072
    assert Recipe.from_recipe_config(cfg_hi) == rec_hi

    cfg_lo = load_config(PRESETS_DIR / "3.3bpw.json", overrides=sv)
    rec_lo = cfg_lo.to_recipe()
    assert rec_lo.name == "3.3bpw"
    assert rec_lo.codec == erallm_format.CODEC_ID
    assert rec_lo.default_rate_n == 48
    assert rec_lo.allocation.total_units == 40 * 2384

    custom_units = tuple(3040 + (i % 4) * 32 for i in range(40))
    rec_custom = cfg_hi.to_recipe(units_by_layer=custom_units, name="custom-4.2bpw")
    assert rec_custom.name == "custom-4.2bpw"
    assert rec_custom.allocation.units_by_layer == custom_units

    with pytest.raises(ValueError, match="invalid trellis-w15 rate_n"):
        cfg_hi.to_recipe(default_rate_n=63)
    with pytest.raises(ValueError, match="must be a positive int"):
        cfg_hi.to_recipe(units_by_layer=[True] * 40)


def test_recipe_config_budget_validation_accept_reject_and_strict_ints(tmp_path: Path) -> None:
    sv = _site_vars(tmp_path)
    cfg_hi = load_config(PRESETS_DIR / "4.2bpw.json", overrides=sv)
    cfg_lo = load_config(PRESETS_DIR / "3.3bpw.json", overrides=sv)

    res_hi = cfg_hi.validate_export_budget(total_disk_gib=27.5, active_non_ple_gib=18.2)
    assert res_hi["budget_ok"] is True
    assert res_hi["max_total_gib"] == 28.0
    assert res_hi["max_active_non_ple_gib"] == 18.5

    res_lo = cfg_lo.validate_export_budget(total_disk_gib=21.9, active_non_ple_gib=14.4)
    assert res_lo["budget_ok"] is True
    assert res_lo["max_total_gib"] == 22.0
    assert res_lo["max_active_non_ple_gib"] == 14.5

    with pytest.raises(ValueError, match="total_disk_gib"):
        cfg_hi.validate_export_budget(total_disk_gib=28.1)
    with pytest.raises(ValueError, match="active_non_ple_gib"):
        cfg_lo.validate_export_budget(active_non_ple_gib=14.6)
    with pytest.raises(ValueError, match="embed_bits"):
        cfg_hi.validate_export_budget(embed_bits=4)
    with pytest.raises(ValueError, match="embed_bits"):
        cfg_hi.validate_export_budget(embed_bits=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_groups_per_layer"):
        cfg_hi.validate_export_budget(max_groups_per_layer=9)
    with pytest.raises(ValueError, match="max_groups_per_layer"):
        cfg_hi.validate_export_budget(max_groups_per_layer=8.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_groups_per_layer"):
        cfg_hi.validate_export_budget(max_groups_per_layer=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="calib_seqs"):
        cfg_hi.validate_export_budget(calib_seqs=100)
    with pytest.raises(ValueError, match="calib_seqs"):
        cfg_hi.validate_export_budget(calib_seqs=168.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_groups_per_layer"):
        BudgetConfig(max_total_gib=20.0, max_active_non_ple_gib=12.0, max_groups_per_layer=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot exceed"):
        BudgetConfig(max_total_gib=10.0, max_active_non_ple_gib=12.0)


def test_erallm_format_table_digest_and_adapter_parity() -> None:
    assert len(erallm_format.TRELLIS_W15_TABLE) == 57
    assert trellis.TRELLIS_W15_PAIRS == erallm_format.TRELLIS_W15_TABLE
    assert trellis.TRELLIS_W15_WINDOW == erallm_format.WINDOW_BITS == 15
    assert trellis.TRELLIS_W15_N_LO == erallm_format.RATE_N_LO == 16
    assert trellis.TRELLIS_W15_N_HI == erallm_format.RATE_N_HI == 128
    assert trellis.TRELLIS_W15_DIGEST == erallm_format.CODEBOOK_DIGEST_PREFIX == "37f72431"
    assert trellis.TRELLIS_W15_DIGEST_SHA256 == erallm_format.CODEBOOK_DIGEST_SHA256
    assert trellis.trellis_w15_table_digest_sha256() == erallm_format.verify_builtin_trellis_w15()

    for rate_n in range(16, 129, 2):
        assert trellis.trellis_w15_pair_strict(rate_n) == erallm_format.trellis_w15_pair(rate_n)
    for bad in (14, 15, 17, 63, 129, 130):
        assert erallm_format.trellis_w15_pair(bad) is None
        with pytest.raises(ValueError, match="out of valid even range"):
            trellis.trellis_w15_pair_strict(bad)

    lut64 = trellis.trellis_w15_lut_raw(64)
    assert lut64.shape == (1 << 15,)
    assert lut64.dtype == np.float64
    assert np.isfinite(lut64).all()
    perm = trellis.tensor_core_perm()
    assert perm.shape == (256,)
    assert sorted(perm.tolist()) == list(range(256))

    sums = kernels.verify_kernel_sources_sha256()
    assert len(sums) == 8
    assert kernels.fv_source_md5() == "a65186df32f9cd05f59b9f10e63e81e1"


def test_deps_lazy_imports_and_missing_error_no_silent_fallback() -> None:
    assert hasattr(erallm_quant, "Allocation")
    assert hasattr(erallm_quant, "Recipe")
    assert "triton" not in sys.modules
    assert "pynvml" not in sys.modules

    real_import = builtins.__import__

    def _block_opt(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in ("torch", "triton", "pynvml"):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    with mock.patch("importlib.import_module", side_effect=_block_opt):
        with pytest.raises(ImportError, match="Optional dependency 'torch'"):
            _deps.require_torch()
        with pytest.raises(ImportError, match=r"Optional dependency 'torch\.nn\.functional'"):
            _deps.require_torch_nn_functional()
        with pytest.raises(ImportError, match=r"Optional dependency 'torch\.utils\.cpp_extension'"):
            _deps.require_torch_cpp_extension()
        with pytest.raises(ImportError, match="Optional dependency 'triton'"):
            _deps.require_triton()
        with pytest.raises(ImportError, match=r"Optional dependency 'triton\.language'"):
            _deps.require_triton_language()
        with pytest.raises(ImportError, match="Optional dependency 'pynvml'"):
            _deps.require_pynvml()
        assert _deps.try_import_triton() is None
        assert _deps.try_import_pynvml() is None


def test_table_sha256_matches_pinned_digest() -> None:
    buf = "".join(
        f"{16 + 2 * i},{mult:08x},{mask:08x}\n"
        for i, (mult, mask) in enumerate(erallm_format.TRELLIS_W15_TABLE)
    )
    assert hashlib.sha256(buf.encode("ascii")).hexdigest() == erallm_format.CODEBOOK_DIGEST_SHA256
