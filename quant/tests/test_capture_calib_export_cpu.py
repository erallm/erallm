"""0-GPU CPU unit tests for `calib`, `capture`, `export`, and `driver` lock/NVML/repack."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import struct
import types
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest

import erallm_format
from erallm_quant import calib, capture, driver, export, hessian, seq
from erallm_quant.config import PRESETS_DIR, load_config
from erallm_quant.driver import env_lock
from erallm_quant.seq import state as seq_state


def _make_synth_calib_infra(infra_dir: Path) -> None:
    infra_dir.mkdir(parents=True, exist_ok=True)
    # 1. full300 (tokens in [0, 50000), disjoint from calib)
    f3_ids = np.arange(300 * 512, dtype=np.uint32).reshape(300, 512) % 40_000
    f3_raw = f3_ids.tobytes()
    (infra_dir / "s5_teacher300_ids.u32").write_bytes(f3_raw)
    docs = []
    for dom, cnt in calib.NEYMAN_300.items():
        docs.extend({"domain": dom} for _ in range(cnt))
    (infra_dir / "s5_teacher300_meta.json").write_text(
        json.dumps({"sha256_ids_u32": hashlib.sha256(f3_raw).hexdigest(), "docs": docs}),
        encoding="utf-8",
    )

    # 2. ml_dev60 (tokens in [50000, 90000))
    ml_ids = (np.arange(60 * 512, dtype=np.uint32).reshape(60, 512) % 30_000) + 50_000
    ml_raw = ml_ids.tobytes()
    (infra_dir / "s5_multilingual_dev60_ids.u32").write_bytes(ml_raw)
    ml_docs = [{"domain": d} for d in calib.ML_DOMAINS for _ in range(calib.ML_DOCS_PER_LANG)]
    (infra_dir / "s5_multilingual_dev60_meta.json").write_text(
        json.dumps({"sha256": hashlib.sha256(ml_raw).hexdigest(), "docs": ml_docs}),
        encoding="utf-8",
    )

    # 3. calib4x_ml_ids.npz (total tokens == TOTAL_CAL_TOK == 974_848; tokens in [100000, 240000))
    # 974_848 / 512 = 1904 windows -> 6 non-ml domains * 256 windows (=1536) + multilingual 368 windows (=1904)
    # Note: multilingual has 6 languages -> 366? Wait: 368 / 6 not exact; use 6 * 250 = 1500 + 404?
    # Use 6 non-ml domains with 256 rows of 512 (=1536*512=786432) + multilingual 368 rows (=188416) -> 1904*512 = 974848
    # Multilingual split evenly into 6 languages inside calib.py (366 + 256*5 + 258 = 1904)
    per_dom = {
        "wiki": 256,
        "code": 256,
        "chat": 256,
        "math": 256,
        "longctx": 256,
        "prose": 258,
        "multilingual": 366,  # 61 per lang, 366/1904 = 0.1922 >= 1/6
    }
    assert sum(per_dom.values()) * 512 == calib.TOTAL_CAL_TOK
    cal_arrays: dict[str, np.ndarray] = {}
    base = 100_000
    for d_i, (d, nrows) in enumerate(per_dom.items()):
        # Unique 16-grams per window and disjoint from eval splits
        arr = np.empty((nrows, 512), dtype=np.int64)
        for r in range(nrows):
            arr[r] = base + d_i * 15_000 + ((r * 37 + np.arange(512)) % 14_000)
        cal_arrays[d] = arr
    np.savez(infra_dir / "calib4x_ml_ids.npz", **cast(Any, cal_arrays))


def test_calib_zero_leakage_and_public_kld_decontamination(tmp_path: Path) -> None:
    infra = tmp_path / "infra"
    _make_synth_calib_infra(infra)

    # Public KLD archive matching window 0 of wiki to prove decontamination drops it
    with np.load(infra / "calib4x_ml_ids.npz") as z:
        wiki_row0 = z["wiki"][0:1].copy()
    pub_kld = tmp_path / "public_kld.npz"
    np.savez(pub_kld, block0=wiki_row0)

    seqs, offs, audit = calib.select_calib_sequences_domain_ordered(
        infra,
        max_seqs=28,
        window_len=512,
        public_kld_npz=pub_kld,
        allowed_read_roots=(infra, tmp_path),
    )
    assert seqs.shape == (28, 512)
    assert audit["zero_leakage_verified"] is True
    assert audit["public_kld_zero_overlap_verified"] is True
    assert audit["skipped_public_kld_windows"]["by_domain"]["wiki"] >= 1
    assert set(offs.keys()) == set(calib.CAL_ML_ORDER)

    # Empty public KLD archive must fail closed
    empty_kld = tmp_path / "empty_kld.npz"
    np.savez(empty_kld, short=np.arange(8, dtype=np.int64))
    with pytest.raises(ValueError, match="0 extracted 16-grams"):
        calib.select_calib_sequences_domain_ordered(
            infra, max_seqs=7, public_kld_npz=empty_kld, allowed_read_roots=(infra, tmp_path)
        )

    # Full decontamination exhausting all windows under select_all=True (max_seqs=-1) fails closed
    with np.load(infra / "calib4x_ml_ids.npz") as z:
        all_kld_arrays = {k: z[k].copy() for k in z.files}
    full_kld = tmp_path / "full_kld.npz"
    np.savez(full_kld, **cast(Any, all_kld_arrays))
    with pytest.raises(RuntimeError, match="Clean calibration pool exhausted"):
        calib.select_calib_sequences_domain_ordered(
            infra, max_seqs=-1, public_kld_npz=full_kld, allowed_read_roots=(infra, tmp_path)
        )


def test_capture_safetensors_ple_hash_and_bf16_roundtrip(tmp_path: Path) -> None:
    vals = np.array([-3.5, -0.125, 0.0, 1.25, 42.0], dtype=np.float32)
    u16 = capture.f32_to_bf16_u16(vals)
    assert u16.dtype == np.uint16
    assert capture.bf16_u16_all_finite(u16)
    back = capture.bf16_u16_to_f32(u16)
    np.testing.assert_allclose(back, vals, rtol=1e-2, atol=1e-2)
    assert not capture.bf16_u16_all_finite(np.array([0x7FC0], dtype=np.uint16))

    ple_c = capture.derive_ple_constants()
    assert ple_c["ngram_heads_vocab_sizes"].shape == (16,)
    tok = np.array([[10, 20, 30, 40]], dtype=np.int64)
    rows = capture.compute_ple_row_indices(
        tok,
        ple_c["layer_multipliers"],
        ple_c["ngram_heads_vocab_sizes"],
        ple_c["ngram_heads_offsets"],
    )
    assert rows.shape == (1, 4, 16)

    # write_safetensors_file delegates cleanly and validates dtypes
    st_dir = tmp_path / "st_model"
    st_dir.mkdir()
    emb = capture.f32_to_bf16_u16(np.ones((32, 16), dtype=np.float32))
    capture.write_safetensors_file(
        st_dir / "model.safetensors",
        {"model.language_model.embed_tokens.weight": (emb, "BF16")},
        allowed_write_roots=(tmp_path,),
    )
    with capture.ShardedSafetensorsReader(st_dir, allowed_read_roots=(st_dir,)) as reader:
        got = capture.embed_bf16_tokens(reader, np.array([[1, 2, 3]], dtype=np.int64), hc_count=2)
    assert got.shape == (1, 3, 32)
    assert got.dtype == np.uint16

    with pytest.raises(ValueError, match="does not match declared"):
        capture.write_safetensors_file(
            st_dir / "bad.safetensors",
            {"x": (np.zeros((4,), dtype=np.float32), "BF16")},
            allowed_write_roots=(st_dir,),
        )


def test_export_packing_ple_header_tokenizer_and_sharded_writer(tmp_path: Path) -> None:
    assert export.assert_trellis_w15_digest() == erallm_format.CODEBOOK_DIGEST_PREFIX
    assert export.is_rmsnorm_plus_one_key("model.layers.0.self_attn.q_norm.weight")
    assert not export.is_rmsnorm_plus_one_key("model.layers.0.linear_attn.norm.weight")

    w_u16 = capture.f32_to_bf16_u16(np.array([0.5, -0.25], dtype=np.float32))
    folded = export.fold_rmsnorm_plus_one_u16(w_u16)
    np.testing.assert_allclose(capture.bf16_u16_to_f32(folded), [1.5, 0.75], rtol=1e-2)

    # Affine-8 packing roundtrip
    mat = capture.f32_to_bf16_u16(
        np.linspace(-2.0, 2.0, 64 * 128, dtype=np.float32).reshape(64, 128)
    )
    packed = export.pack_affine_bf16_u16(mat, bits=8, group_size=64)
    assert packed["weight"].dtype == np.uint32
    assert packed["scales"].dtype == np.uint16
    assert packed["biases"].dtype == np.uint16

    # PLE binary header pack/unpack uses erallm_format constants
    pairs_16 = np.tile(np.array(erallm_format.trellis_w15_pair(64), dtype=np.uint32), (16, 1))
    hdr_and_meta = export.pack_ple_bin_header(
        512,
        100,
        4,
        pairs_16,
        np.zeros((16, 128), dtype=np.uint8),
        np.ones((16,), dtype=np.float32),
        np.full((16,), -6.0, dtype=np.float32),
        np.full((16,), 0.05, dtype=np.float32),
    )
    assert len(hdr_and_meta) == seq.PLE_CODES_BASE_OFFSET
    fields = struct.unpack(seq.PLE_BIN_HEADER_FMT, hdr_and_meta[: seq.PLE_BIN_HEADER_BYTES])
    assert fields[0] == seq.PLE_BIN_MAGIC
    assert fields[4] == erallm_format.WINDOW_BITS
    assert fields[12] == erallm_format.CODEBOOK_DIGEST_U32

    # ShardedSafetensorsWriter emits shards only (no legacy safetensors index)
    out_dir = tmp_path / "shards"
    out_dir.mkdir()
    w = export.ShardedSafetensorsWriter(out_dir, max_shard_gb=1.0, allowed_write_roots=(tmp_path,))
    w.add_group({"a": export.tensor_entry(np.zeros((4, 4), dtype=np.float32), "F32")})
    info = w.finalize()
    assert info["n_shards"] == 1
    assert not (out_dir / "model.safetensors.index.json").exists()
    shard0 = out_dir / "model-00001-of-00001.safetensors"
    assert shard0.is_file()
    v1_bytes = shard0.read_bytes()

    # Overwriting existing shards uses hardlink backup (with copy2 fallback on OSError) and rolls back cleanly.
    w_fail = export.ShardedSafetensorsWriter(
        out_dir, max_shard_gb=1.0, allowed_write_roots=(tmp_path,)
    )
    w_fail.add_group({"a": export.tensor_entry(np.ones((4, 4), dtype=np.float32), "F32")})
    with (
        mock.patch.object(os, "replace", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        w_fail.finalize()
    assert shard0.read_bytes() == v1_bytes

    w_ok = export.ShardedSafetensorsWriter(
        out_dir, max_shard_gb=1.0, allowed_write_roots=(tmp_path,)
    )
    w_ok.add_group({"a": export.tensor_entry(np.ones((4, 4), dtype=np.float32), "F32")})
    with mock.patch.object(os, "link", side_effect=OSError("EXDEV")):
        w_ok.finalize()
    assert shard0.read_bytes() != v1_bytes


def test_driver_site_lock_busy_vram_admission_and_scoped_env(tmp_path: Path) -> None:
    sv = {
        "research_root": str(tmp_path / "res"),
        "calib_root": str(tmp_path / "cal"),
        "lock_path": str(tmp_path / "locks" / "quant.lock"),
        "candidate_root": str(tmp_path / "out"),
        "cache_root": str(tmp_path / "cache"),
    }
    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["device"] = "cpu"
    cfg_p = tmp_path / "cfg_cpu.json"
    cfg_p.write_text(json.dumps(raw), encoding="utf-8")
    cfg = load_config(cfg_p, overrides=sv)

    # Non-blocking flock conflict raises LockBusyError
    lock_p = Path(cfg.launch.lock_path)
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_p), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(driver.LockBusyError), driver.acquire_site_lock(cfg):
            pass
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Succeeds once released
    with driver.acquire_site_lock(cfg) as got_lock:
        assert got_lock == lock_p.resolve()

    # VRAM admission checks (patch real module driver.env_lock, not facade)
    with mock.patch.object(env_lock, "query_gpu_vram_used_mib", return_value=200.0):
        assert env_lock.check_vram_admission("cuda:0") == 200.0
    with (
        mock.patch.object(env_lock, "query_gpu_vram_used_mib", return_value=2500.0),
        pytest.raises(driver.VramBusyError),
    ):
        env_lock.check_vram_admission("cuda:0")

    # pynvml path via _deps.try_import_pynvml
    fake_nvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: f"h{i}",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=512 * 1024 * 1024),
    )
    with (
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(env_lock, "try_import_pynvml", return_value=fake_nvml),
    ):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        assert env_lock.query_nvml_device_count() == 1
        assert env_lock.query_gpu_vram_used_mib("cuda:0") == pytest.approx(512.0)

    # Scoped env binds numeric knobs and restores cleanly
    with mock.patch.dict(os.environ, {"W3_FAST_LDL_FP32": "0"}, clear=False):
        with driver._scoped_inproc_env(cfg, is_cuda=False):
            assert os.environ["W3_FAST_LDL_FP32"] == "1"
            assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / "cache" / "_triton")
        assert os.environ["W3_FAST_LDL_FP32"] == "0"


def test_q4ples1_table_validates_header_before_metadata_read(tmp_path: Path) -> None:
    _, mult, mask = seq.trellis_w15_pair_for_bpp(4.0)
    pairs_16 = np.tile(np.array([[mult, mask]], dtype=np.uint32), (16, 1))
    n_rows = 16
    hdr_and_meta = export.pack_ple_bin_header(
        512,
        n_rows,
        4,
        pairs_16,
        np.zeros((16, 128), dtype=np.uint8),
        np.ones((16,), dtype=np.float32),
        np.full((16,), -6.0, dtype=np.float32),
        np.full((16,), 0.05, dtype=np.float32),
    )
    valid_p = tmp_path / "valid_ple.bin"
    valid_p.write_bytes(hdr_and_meta + bytes(n_rows * 64 + n_rows))
    tbl = seq.Q4Ples1Table(
        valid_p,
        head_sizes=[1] * 16,
        head_offsets=list(range(16)),
        allowed_read_roots=(tmp_path,),
    )
    try:
        assert tbl.hdr["n_heads"] == 16
        assert tbl.total_rows == n_rows
    finally:
        tbl.close()

    base_fields = list(
        struct.unpack(seq.PLE_BIN_HEADER_FMT, hdr_and_meta[: seq.PLE_BIN_HEADER_BYTES])
    )
    # Corruptions on a 64-byte file must fail fast without attempting huge reads.
    mutations: list[tuple[int, int]] = [
        (10, 1 << 40),  # huge codes_offset
        (2, 0),  # n_heads == 0
        (3, 0),  # head_dim == 0
        (6, 63),  # code_bytes != code_bits // 8
        (12, 0xDEADBEEF),  # digest_u32 mismatch
        (14, 1),  # reserved word _res1 != 0
        (15, 1),  # reserved word _res2 != 0
    ]
    for idx, val in mutations:
        mut = list(base_fields)
        mut[idx] = val
        bad_hdr = struct.pack(seq.PLE_BIN_HEADER_FMT, *mut)
        with pytest.raises(ValueError):
            seq.unpack_ple_bin_header(bad_hdr)
        bad_p = tmp_path / f"bad_hdr_{idx}.bin"
        bad_p.write_bytes(bad_hdr)
        with pytest.raises(ValueError):
            seq.Q4Ples1Table(bad_p, allowed_read_roots=(tmp_path,))

    # Valid 64B header on truncated file (missing metadata/payload) fails size check before read.
    trunc_p = tmp_path / "trunc_ple.bin"
    trunc_p.write_bytes(hdr_and_meta[: seq.PLE_BIN_HEADER_BYTES])
    with pytest.raises(ValueError, match="file size mismatch"):
        seq.Q4Ples1Table(trunc_p, allowed_read_roots=(tmp_path,))

    # Mismatched trellis-w15 pair on head 1..15 must fail closed instead of silently decoding with head 0 LUT.
    _, alt_mult, alt_mask = seq.trellis_w15_pair_for_bpp(3.0)
    het_pairs = pairs_16.copy()
    het_pairs[1] = (alt_mult, alt_mask)
    het_hdr = export.pack_ple_bin_header(
        512,
        n_rows,
        4,
        het_pairs,
        np.zeros((16, 128), dtype=np.uint8),
        np.ones((16,), dtype=np.float32),
        np.full((16,), -6.0, dtype=np.float32),
        np.full((16,), 0.05, dtype=np.float32),
    )
    het_p = tmp_path / "het_ple.bin"
    het_p.write_bytes(het_hdr + bytes(n_rows * 64 + n_rows))
    with pytest.raises(AssertionError, match="trellis-w15 pair mismatch"):
        seq.Q4Ples1Table(
            het_p,
            head_sizes=[1] * 16,
            head_offsets=list(range(16)),
            allowed_read_roots=(tmp_path,),
        )


def test_init_seq_state_closes_q_reader_on_mid_init_failure(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "manifest.json").write_text("{}", encoding="utf-8")

    fake_manifest = types.SimpleNamespace(
        architecture=types.SimpleNamespace(
            topology={"hc_count": 1, "ple_layer_ids": []},
            num_layers=1,
            hidden_size=4,
        ),
        aux_containers={},
        tensors={
            "language_model.model.embed_tokens.weight": types.SimpleNamespace(
                shard="model-00001-of-00001.safetensors",
                groups=None,
                codec="bf16",
                bits=None,
                group_size=None,
            )
        },
    )
    fake_torch = types.SimpleNamespace(device=lambda s: s)

    class _FakeReader:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    # Case 1: failure inside dequant_exported_dense_or_affine closes q_reader.
    r1 = _FakeReader()
    with (
        mock.patch.object(seq_state, "open_checkpoint", return_value=fake_manifest),
        mock.patch.object(capture, "validate_required_topology_keys", return_value=None),
        mock.patch.object(hessian, "_check_cuda_tf32_off", return_value=None),
        mock.patch.object(capture.ShardedSafetensorsReader, "from_files", return_value=r1),
        mock.patch.object(
            seq_state, "dequant_exported_dense_or_affine", side_effect=RuntimeError("boom")
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        seq_state.init_seq_state(
            ckpt_dir,
            np.zeros((1, 2), dtype=np.int64),
            torch_mod=fake_torch,
            allowed_read_roots=(tmp_path,),
        )
    assert r1.closed is True

    # Case 2: failure after dequant (out-of-range seq token id) still closes q_reader.
    r2 = _FakeReader()
    with (
        mock.patch.object(seq_state, "open_checkpoint", return_value=fake_manifest),
        mock.patch.object(capture, "validate_required_topology_keys", return_value=None),
        mock.patch.object(hessian, "_check_cuda_tf32_off", return_value=None),
        mock.patch.object(capture.ShardedSafetensorsReader, "from_files", return_value=r2),
        mock.patch.object(
            seq_state,
            "dequant_exported_dense_or_affine",
            return_value=np.zeros((2, 4), dtype=np.uint16),
        ),
        pytest.raises(IndexError),
    ):
        seq_state.init_seq_state(
            ckpt_dir,
            np.array([[99]], dtype=np.int64),
            torch_mod=fake_torch,
            allowed_read_roots=(tmp_path,),
        )
    assert r2.closed is True
