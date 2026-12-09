"""One PLE EOS resolver for capture, manifest export and reload; synthesized generation_config EOS == manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from erallm_quant import capture, export, trellis
from erallm_quant.capture.io import StreamingPleExtractor


def test_resolve_ple_eos_token_id_agreement_conflict_and_strictness() -> None:
    r = capture.resolve_ple_eos_token_id
    assert r({"eos_token_id": 248044}, required=True) == 248044
    assert r({"eos_token_id": [248044, 248046]}, required=True) == 248044
    assert r({"ple_eos_token_id": 248044}, required=True) == 248044
    assert (
        r({"ple_eos_token_id": 248044, "eos_token_id": [248044, 248046]}, required=True) == 248044
    )
    assert r({"ple_eos_token_id": 0, "eos_token_id": 0}, required=True) == 0
    assert r({}, required=False) is None
    with pytest.raises(ValueError, match="conflicting PLE EOS ids"):
        r({"ple_eos_token_id": 248046, "eos_token_id": 248044}, required=True)
    with pytest.raises(ValueError, match="missing PLE EOS id"):
        r({}, required=True)
    for bad in (True, [248044], -1, 2**32, "248044", 1.0):
        with pytest.raises(ValueError):
            r({"ple_eos_token_id": bad}, required=True)
    for bad_text in ([], [True], -1, "0"):
        with pytest.raises(ValueError):
            r({"eos_token_id": bad_text}, required=True)


def test_manifest_topology_uses_shared_resolver_and_rejects_conflict() -> None:
    base: dict[str, Any] = {"num_hidden_layers": 2, "hidden_size": 128}
    topo = export.build_architecture_topology({**base, "eos_token_id": [248044, 248046]})
    assert topo["ple_eos_token_id"] == 248044
    topo = export.build_architecture_topology({**base, "ple_eos_token_id": 7, "eos_token_id": 7})
    assert topo["ple_eos_token_id"] == 7
    with pytest.raises(ValueError, match="conflicting PLE EOS ids"):
        export.build_architecture_topology(
            {**base, "eos_token_id": 248044, "ple_eos_token_id": 248046}
        )


def test_capture_extractor_uses_shared_resolver_and_rejects_conflict() -> None:
    class _NoReads:
        def read_tensor(self, *_a: object, **_k: object) -> object:
            raise AssertionError("conflict must be rejected before any tensor read")

    cfg: dict[str, Any] = {
        "ple_layer_ids": [1],
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ple_embed_dim": 64,
        "split_ngram_parts": 1,
        "eos_token_id": 248044,
        "ple_eos_token_id": 248046,
    }
    with pytest.raises(ValueError, match="conflicting PLE EOS ids"):
        StreamingPleExtractor(_NoReads(), cfg)  # type: ignore[arg-type]


def _tok_src(tmp_path: Path) -> Path:
    src = tmp_path / "src_model"
    src.mkdir(parents=True)
    (src / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    return src


def test_synthesized_generation_config_uses_manifest_eos_ids(tmp_path: Path) -> None:
    for eos_ids, name in (((0,), "zero"), ((248046, 248044), "pair"), ((5, 9, 11), "triple")):
        src = _tok_src(tmp_path / name)
        out = tmp_path / name / "out"
        job = tmp_path / name / "job"
        info = export.ensure_tokenizer_and_aux_files(
            src, out, job, eos_token_ids=eos_ids, allowed_write_roots=(tmp_path,)
        )
        assert "generation_config.json(synth)" in info["copied_files"]
        gc = json.loads((out / "generation_config.json").read_text(encoding="utf-8"))
        assert gc["eos_token_id"] == list(eos_ids)


def test_synthesized_generation_config_without_eos_fails_closed(tmp_path: Path) -> None:
    src = _tok_src(tmp_path)
    with pytest.raises(ValueError, match="requires the resolved manifest eos_token_ids"):
        export.ensure_tokenizer_and_aux_files(
            src, tmp_path / "out", tmp_path / "job", allowed_write_roots=(tmp_path,)
        )


# --- B4-R3: remaining direct PLE EOS reads (CompactPleCache, Stage B sequential, Stage C eval set) ---

_SMALL_PLE_CFG: dict[str, Any] = {
    "vocab_size": 64,
    "ngram_size": capture.PLE_NGRAM_SIZE,
    "heads_per_ngram": capture.PLE_HEADS_PER_NGRAM,
    "ngram_vocab_size_base": 40,
    "make_ngram_vocab_size_divisible_by": 8,
    "split_ngram_parts": 2,
    "ple_embed_dim": capture.PLE_EMBED_DIM,
}
_CAL_IDS = np.array([[5, 248044, 7, 9, 248044, 11, 3, 2]], dtype=np.int64)


def _small_ple_c() -> dict[str, Any]:
    c = _SMALL_PLE_CFG
    return capture.derive_ple_constants(
        vocab_size=c["vocab_size"],
        ngram_size=c["ngram_size"],
        heads_per_ngram=c["heads_per_ngram"],
        ngram_vocab_size_base=c["ngram_vocab_size_base"],
        make_divisible_by=c["make_ngram_vocab_size_divisible_by"],
        split_ngram_parts=c["split_ngram_parts"],
    )


def _write_small_ple_table(path: Path, total_rows: int) -> Path:
    rng = np.random.default_rng(20261209)
    n_heads, code_bits = capture.PLE_HEADS, 512
    mult, mask = trellis.trellis_w15_pair_strict((code_bits // 128) * 16)
    hdr = export.pack_ple_bin_header(
        code_bits=code_bits,
        total_rows=total_rows,
        uniform_f=4,
        trellis_pairs_16=np.tile(np.array([mult, mask], dtype="<u4"), (n_heads, 1)),
        mu_fp8_u8=np.zeros((n_heads, 128), dtype=np.uint8),
        mu_scale_f32=np.full((n_heads,), 0.01, dtype=np.float32),
        scale_lo_f32=np.full((n_heads,), -4.0, dtype=np.float32),
        scale_step_f32=np.full((n_heads,), 0.03, dtype=np.float32),
    )
    codes = rng.integers(0, 256, size=(total_rows, code_bits // 8), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(total_rows,), dtype=np.uint8)
    path.write_bytes(hdr + codes.tobytes() + scales.tobytes())
    return path


def _ref_rows(ple_c: dict[str, Any], eos: int) -> np.ndarray:
    return capture.compute_ple_row_indices(
        _CAL_IDS,
        ple_c["layer_multipliers"],
        ple_c["ngram_heads_vocab_sizes"],
        ple_c["ngram_heads_offsets"],
        eos_token_id=eos,
        ngram_size=_SMALL_PLE_CFG["ngram_size"],
        heads_per_ngram=_SMALL_PLE_CFG["heads_per_ngram"],
    )


def test_compact_ple_cache_uses_shared_resolver() -> None:
    ple_c = _small_ple_c()
    rows = _ref_rows(ple_c, 248044)
    assert not np.array_equal(rows, _ref_rows(ple_c, 248046))  # EOS choice moves PLE rows
    uniq = np.unique(rows.ravel())
    urows = (uniq[:, None] + np.arange(4, dtype=np.int64)[None, :]).astype(np.uint16)
    base = {
        "layer_multipliers": ple_c["layer_multipliers"],
        "ngram_heads_vocab_sizes": ple_c["ngram_heads_vocab_sizes"],
        "ngram_heads_offsets": ple_c["ngram_heads_offsets"],
        "ngram_size": _SMALL_PLE_CFG["ngram_size"],
        "heads_per_ngram": _SMALL_PLE_CFG["heads_per_ngram"],
    }
    want = urows[np.searchsorted(uniq, rows.reshape(-1))].reshape(1, _CAL_IDS.shape[1], -1)
    for eos_p in ({"eos_token_id": 248044}, {"eos_token_id": 248044, "ple_eos_token_id": 248044}):
        cache = capture.CompactPleCache(uniq, urows, {**base, **eos_p})
        np.testing.assert_array_equal(cache.gather_embeddings_u16(_CAL_IDS), want)
    for bad in (
        {"eos_token_id": 248044, "ple_eos_token_id": 248046},
        {"eos_token_id": True},
        {"ple_eos_token_id": True},
        {},
    ):
        with pytest.raises(ValueError):
            capture.CompactPleCache(uniq, urows, {**base, **bad})


def test_stage_b_sequential_ple_rows_use_shared_resolver(tmp_path: Path) -> None:
    from erallm_quant.dense.stage_b import _ple_cal_rows_from_table

    ple_c = _small_ple_c()
    pbin = _write_small_ple_table(tmp_path / "ple_table.bin", int(ple_c["raw_total_rows"]))

    def run(eos_cfg: dict[str, Any]) -> np.ndarray:
        return _ple_cal_rows_from_table(
            {**_SMALL_PLE_CFG, **eos_cfg},
            _CAL_IDS,
            pbin,
            torch_mod=None,
            allowed_read_roots=(tmp_path,),
        )

    ref = run({"eos_token_id": 248044})
    assert ref.shape == (1, _CAL_IDS.shape[1], capture.PLE_EMBED_DIM)
    np.testing.assert_array_equal(run({"eos_token_id": [248044, 248046]}), ref)
    np.testing.assert_array_equal(run({"ple_eos_token_id": 248044, "eos_token_id": 248044}), ref)
    assert not np.array_equal(run({"eos_token_id": 248046}), ref)
    for bad in ({"eos_token_id": 248044, "ple_eos_token_id": 248046}, {"eos_token_id": True}):
        with pytest.raises(ValueError):
            run(bad)


def test_stage_c_eval_set_uses_config_ple_eos(tmp_path: Path) -> None:
    from erallm_quant.export import ple_export

    md = tmp_path / "model"
    md.mkdir()

    def load(eos_cfg: dict[str, Any]) -> int | None:
        (md / "config.json").write_text(
            json.dumps({"text_config": {**_SMALL_PLE_CFG, **eos_cfg}}), encoding="utf-8"
        )
        return ple_export._load_ple_text_cfg(md, (tmp_path,), False)[4]

    assert load({"eos_token_id": [7, 248046]}) == 7
    assert load({"ple_eos_token_id": 9, "eos_token_id": 9}) == 9
    assert load({}) is None
    with pytest.raises(ValueError, match="conflicting PLE EOS ids"):
        load({"eos_token_id": 248044, "ple_eos_token_id": 248046})
    ple_c = _small_ple_c()
    with pytest.raises(TypeError):  # no silent EOS default left
        ple_export._unique_ple_indices_incremental(  # type: ignore[call-arg]
            [_CAL_IDS],
            ple_c["layer_multipliers"],
            ple_c["ngram_heads_vocab_sizes"],
            ple_c["ngram_heads_offsets"],
        )


# Only these (file, function) pairs may read a raw `eos_token_id` key; everything else must go
# through capture.resolve_ple_eos_token_id (PLE hash) or export.resolve_eos_token_ids (stop list).
_EOS_READ_ALLOW = {
    ("capture/geometry.py", "resolve_ple_eos_token_id"),
    ("export/manifest_adapter.py", "resolve_eos_token_ids"),
    ("export/verify.py", "verify_exported_checkpoint"),
}


def test_no_bare_eos_token_id_reads_in_quant_src() -> None:
    import ast

    src = Path(capture.__file__).resolve().parents[1]
    hits: list[str] = []
    for py in sorted(src.rglob("*.py")):
        rel = py.relative_to(src).as_posix()
        tree = ast.parse(py.read_text(encoding="utf-8"))
        stack: list[str] = []

        def visit(node: ast.AST, rel: str = rel, stack: list[str] = stack) -> None:
            is_fn = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            if is_fn:
                stack.append(node.name)  # type: ignore[union-attr]
            key = None
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                key = node.slice.value
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "pop", "setdefault")
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                key = node.args[0].value
            if key in ("eos_token_id", "ple_eos_token_id") and not (
                isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load)
            ):
                fn = stack[-1] if stack else "<module>"
                if (rel, fn) not in _EOS_READ_ALLOW:
                    hits.append(f"{rel}:{getattr(node, 'lineno', '?')} in {fn}")
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", getattr(node.func, "id", None))
                in ("compute_ple_row_indices", "_unique_ple_indices_incremental")
                and "eos_token_id" not in {k.arg for k in node.keywords}
            ):
                hits.append(f"{rel}:{node.lineno} relies on the default PLE EOS")
            for ch in ast.iter_child_nodes(node):
                visit(ch, rel, stack)
            if is_fn:
                stack.pop()

        visit(tree)
    assert not hits, f"PLE EOS not from the shared resolvers: {hits}"
