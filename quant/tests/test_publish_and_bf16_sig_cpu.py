"""CPU regression tests for atomic checkpoint publish/rollback, tokenizer staging, and >64 MiB BF16 sigs."""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import os
import stat
import struct
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_quant import dense, driver, export
from erallm_quant.dense import export_runner


def test_sharded_writer_finalize_atomic_preserves_previous_on_failure(tmp_path: Path) -> None:
    """Interrupting ShardedSafetensorsWriter.finalize() mid-publish leaves previous checkpoint intact."""
    cand_root = tmp_path / "cand_root"
    out_dir = cand_root / "ckpt_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    w1 = export.ShardedSafetensorsWriter(
        out_dir, max_shard_gb=0.001, allowed_write_roots=(cand_root,)
    )
    a1 = np.arange(300_000, dtype=np.float32)
    b1 = np.arange(300_000, dtype=np.float32) + 1.0
    w1.add_group({"t_a": export.tensor_entry(a1, "F32")})
    w1.add_group({"t_b": export.tensor_entry(b1, "F32")})
    info1 = w1.finalize()
    assert info1["n_shards"] == 2

    before_files = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir()) if p.is_file()}
    assert "model-00001-of-00002.safetensors" in before_files
    assert "model-00002-of-00002.safetensors" in before_files
    assert "model.safetensors.index.json" not in before_files

    w2 = export.ShardedSafetensorsWriter(
        out_dir, max_shard_gb=0.001, allowed_write_roots=(cand_root,)
    )
    w2.add_group({"t_a": export.tensor_entry(a1 + 10.0, "F32")})
    w2.add_group({"t_b": export.tensor_entry(b1 + 10.0, "F32")})
    orig_replace = os.replace
    replace_count = [0]

    def _boom_on_second_shard(src: Any, dst: Any) -> None:
        if Path(dst).name.startswith("model-") and Path(dst).name.endswith(".safetensors"):
            replace_count[0] += 1
            if replace_count[0] == 2:
                raise OSError("simulated crash mid-finalize")
        orig_replace(src, dst)

    with (
        mock.patch.object(os, "replace", side_effect=_boom_on_second_shard),
        pytest.raises(OSError, match="simulated crash"),
    ):
        w2.finalize()

    after_files = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir()) if p.is_file()}
    assert set(after_files) == set(before_files)
    for name, orig_bytes in before_files.items():
        assert after_files[name] == orig_bytes, f"previous checkpoint file {name} was corrupted"


def test_tokenizer_fallback_random_staging_and_symlink_child_checks(tmp_path: Path) -> None:
    """Tokenizer fallback uses random 0o700 staging dir (cleaned up) and rejects symlink children."""
    cand = tmp_path / "cand_root"
    src_dir = tmp_path / "bf16_src"
    job_dir = cand / "job_tok"
    out_dir = cand / "out_tok"
    for d in (cand, src_dir, job_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    (src_dir / "tokenizer_config.json").write_text(
        '{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8"
    )

    seen_stage_dirs: list[Path] = []
    seen_modes: list[int] = []

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, _path: str, trust_remote_code: bool = False) -> _FakeAutoTokenizer:
            assert trust_remote_code is False
            return cls()

        def save_pretrained(self, dst: str) -> None:
            p = Path(dst)
            seen_stage_dirs.append(p)
            seen_modes.append(stat.S_IMODE(p.stat().st_mode))
            (p / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]

    with mock.patch.dict(sys.modules, {"transformers": fake_tf}):
        info = export.ensure_tokenizer_and_aux_files(
            src_dir,
            out_dir,
            job_dir,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
            eos_token_ids=(248046, 248044),
        )
    assert info["tokenizer_json"]["method"] == "transformers_auto_tokenizer"
    assert len(seen_stage_dirs) == 1
    st_dir = seen_stage_dirs[0]
    assert st_dir.name != "_tok_synth"
    assert st_dir.parent.resolve() == job_dir.resolve()
    assert seen_modes[0] == 0o700
    assert not st_dir.exists()
    assert (out_dir / "tokenizer.json").is_file()

    # Pre-planted symlink child in out_dir must raise ValueError without touching outside target.
    outside = tmp_path / "outside_tok.json"
    outside.write_text('{"secret":true}\n', encoding="utf-8")
    out_sym = cand / "out_tok_sym"
    out_sym.mkdir(parents=True, exist_ok=True)
    (out_sym / "tokenizer.json").symlink_to(outside)
    with (
        mock.patch.dict(sys.modules, {"transformers": fake_tf}),
        pytest.raises(ValueError, match="symlink"),
    ):
        export.ensure_tokenizer_and_aux_files(
            src_dir,
            out_sym,
            job_dir,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
            eos_token_ids=(248046, 248044),
        )
    assert outside.read_text(encoding="utf-8") == '{"secret":true}\n'

    # Symlink child written inside staging dir by save_pretrained must raise ValueError.
    class _SymlinkAutoTokenizer:
        @classmethod
        def from_pretrained(
            cls, _path: str, trust_remote_code: bool = False
        ) -> _SymlinkAutoTokenizer:
            return cls()

        def save_pretrained(self, dst: str) -> None:
            (Path(dst) / "tokenizer.json").symlink_to(outside)

    fake_tf_sym = types.ModuleType("transformers")
    fake_tf_sym.AutoTokenizer = _SymlinkAutoTokenizer  # type: ignore[attr-defined]
    out_sym2 = cand / "out_tok_sym2"
    out_sym2.mkdir(parents=True, exist_ok=True)
    with (
        mock.patch.dict(sys.modules, {"transformers": fake_tf_sym}),
        pytest.raises(ValueError, match="symlink"),
    ):
        export.ensure_tokenizer_and_aux_files(
            src_dir,
            out_sym2,
            job_dir,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
            eos_token_ids=(248046, 248044),
        )


def test_large_bf16_shard_detects_same_size_same_mtime_replacement(tmp_path: Path) -> None:
    """BF16 shards >64 MiB hash full header + 1 MiB head/mid/tail blocks so same-size/mtime edits are detected."""
    model_dir = tmp_path / "bf16_large"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")

    shard_name = "model-00001-of-00001.safetensors"
    shard_p = model_dir / shard_name
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": shard_name}}), encoding="utf-8"
    )

    payload_bytes = 65 * 1024 * 1024
    hdr_dict = {
        "__metadata__": {"tag": "orig_v1"},
        "w": {"dtype": "U8", "shape": [payload_bytes], "data_offsets": [0, payload_bytes]},
    }
    hdr_raw = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_raw)) % 8
    hdr_bytes = hdr_raw + (b" " * pad)
    data_start = 8 + len(hdr_bytes)
    total_size = data_start + payload_bytes

    def _write_shard(
        *, tag: str = "orig_v1", patch_offset: int | None = None, patch_byte: bytes = b"\x5a"
    ) -> None:
        hd = {
            "__metadata__": {"tag": tag},
            "w": {"dtype": "U8", "shape": [payload_bytes], "data_offsets": [0, payload_bytes]},
        }
        hr = json.dumps(hd, separators=(",", ":")).encode("utf-8")
        p = (-len(hr)) % 8
        hb = hr + (b" " * p)
        assert len(hb) == len(hdr_bytes)
        with open(shard_p, "wb") as fh:
            fh.truncate(total_size)
            fh.seek(0)
            fh.write(struct.pack("<Q", len(hb)))
            fh.write(hb)
            if patch_offset is not None:
                fh.seek(patch_offset)
                fh.write(patch_byte)

    _write_shard()
    st0 = shard_p.stat()
    assert st0.st_size > 64 * 1024 * 1024
    fixed_ns = (st0.st_atime_ns, st0.st_mtime_ns)

    sig_eio_0 = export.compute_bf16_resume_sig(model_dir, allowed_read_roots=(tmp_path,))
    sig_drv_0 = driver._compute_bf16_content_sig(model_dir, allowed_read_roots=(tmp_path,))

    mutations: tuple[tuple[str, dict[str, Any]], ...] = (
        ("header", {"tag": "modd_v2", "patch_offset": None}),
        ("head_1m", {"tag": "orig_v1", "patch_offset": data_start + 123}),
        ("mid_1m", {"tag": "orig_v1", "patch_offset": total_size // 2}),
        ("tail_1m", {"tag": "orig_v1", "patch_offset": total_size - 64}),
    )
    for label, kw in mutations:
        _write_shard(**kw)
        os.utime(shard_p, ns=fixed_ns)
        st1 = shard_p.stat()
        assert st1.st_size == st0.st_size, label
        assert st1.st_mtime_ns == st0.st_mtime_ns, label

        sig_eio_1 = export.compute_bf16_resume_sig(model_dir, allowed_read_roots=(tmp_path,))
        sig_drv_1 = driver._compute_bf16_content_sig(model_dir, allowed_read_roots=(tmp_path,))
        assert sig_eio_1 != sig_eio_0, f"export missed same-size/mtime mutation in {label}"
        assert sig_drv_1 != sig_drv_0, f"driver missed same-size/mtime mutation in {label}"


def test_publish_staged_checkpoint_force_gate_mac_swap_and_mocked_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """_publish_staged_checkpoint enforces force=False, swaps via renamex_np/renameat2, and logs fallback warning."""
    cand = tmp_path / "cand_root"
    cand.mkdir(parents=True, exist_ok=True)

    def _mk_pair(tag: str) -> tuple[Path, Path]:
        out_p = cand / f"ckpt_{tag}"
        stage_p = cand / f".ckpt_{tag}.staging"
        out_p.mkdir(parents=True, exist_ok=True)
        stage_p.mkdir(parents=True, exist_ok=True)
        (out_p / "marker.txt").write_text("OLD_V1", encoding="utf-8")
        (stage_p / "marker.txt").write_text("NEW_V2", encoding="utf-8")
        return stage_p, out_p

    # 1. Default force=False refuses existing non-empty export dir.
    st1, out1 = _mk_pair("refuse")
    with pytest.raises(FileExistsError):
        dense._publish_staged_checkpoint(st1, out1)
    assert (out1 / "marker.txt").read_text(encoding="utf-8") == "OLD_V1"
    assert (st1 / "marker.txt").read_text(encoding="utf-8") == "NEW_V2"

    # 2. force=True on macOS uses real ctypes renamex_np(RENAME_SWAP) and removes swapped old dir.
    st2, out2 = _mk_pair("mac_swap")
    mode_used = dense._publish_staged_checkpoint(st2, out2, force=True)
    assert (out2 / "marker.txt").read_text(encoding="utf-8") == "NEW_V2"
    assert not st2.exists()
    if sys.platform == "darwin":
        assert mode_used == "renamex_np"

    # 3. force=True on Linux uses renameat2(..., RENAME_EXCHANGE=2) (mocked).
    st3, out3 = _mk_pair("linux_swap")
    seen_r2: list[tuple[int, bytes, int, bytes, int]] = []

    class _FakeLinuxLibc:
        def renameat2(self, oldfd: int, oldp: bytes, newfd: int, newp: bytes, flags: int) -> int:
            seen_r2.append((oldfd, oldp, newfd, newp, flags))
            tmp = out3.parent / ".sim_exchange_tmp"
            os.rename(oldp, tmp)
            os.rename(newp, oldp)
            os.rename(tmp, newp)
            return 0

    with (
        mock.patch.object(sys, "platform", "linux"),
        mock.patch.object(ctypes, "CDLL", return_value=_FakeLinuxLibc()),
    ):
        mode_lin = dense._publish_staged_checkpoint(st3, out3, force=True)
    assert mode_lin == "renameat2"
    assert len(seen_r2) == 1 and seen_r2[0][4] == 2
    assert (out3 / "marker.txt").read_text(encoding="utf-8") == "NEW_V2"
    assert not st3.exists()

    # 4. Fallback when atomic exchange is unavailable logs warning and swaps cleanly.
    st4, out4 = _mk_pair("fallback")
    with (
        mock.patch.object(
            export_runner,
            "_atomic_exchange_dirs",
            side_effect=OSError(errno.ENOSYS, "not supported"),
        ),
        caplog.at_level(logging.WARNING, logger=export_runner.logger.name),
    ):
        caplog.clear()
        mode_fb = dense._publish_staged_checkpoint(st4, out4, force=True)
    assert mode_fb == "fallback_two_step_rename"
    assert any(
        "non-atomic" in rec.message.lower() or "fallback" in rec.message.lower()
        for rec in caplog.records
    )
    assert (out4 / "marker.txt").read_text(encoding="utf-8") == "NEW_V2"
    assert not st4.exists()

    # 5. Fallback rollback preserves original out_p if second rename fails.
    st5, out5 = _mk_pair("fb_rollback")
    orig_rename = os.rename
    call_n = [0]

    def _fail_second_rename(src: Any, dst: Any) -> None:
        call_n[0] += 1
        if call_n[0] == 2:
            raise OSError(errno.EIO, "simulated second-step failure")
        orig_rename(src, dst)

    with (
        mock.patch.object(
            export_runner,
            "_atomic_exchange_dirs",
            side_effect=OSError(errno.ENOSYS, "not supported"),
        ),
        mock.patch.object(os, "rename", side_effect=_fail_second_rename),
        caplog.at_level(logging.WARNING, logger=export_runner.logger.name),
        pytest.raises(OSError),
    ):
        dense._publish_staged_checkpoint(st5, out5, force=True)
    assert (out5 / "marker.txt").read_text(encoding="utf-8") == "OLD_V1"
    assert (st5 / "marker.txt").read_text(encoding="utf-8") == "NEW_V2"


def test_publish_fallback_preserves_backup_when_rollback_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When fallback publish and rollback both fail, backup_dir is preserved and both errors + path are reported."""
    cand = tmp_path / "cand_root"
    out_p = cand / "ckpt_double_fail"
    stage_p = cand / ".ckpt_double_fail.staging"
    out_p.mkdir(parents=True, exist_ok=True)
    stage_p.mkdir(parents=True, exist_ok=True)
    (out_p / "marker.txt").write_text("OLD_CHECKPOINT_V1", encoding="utf-8")
    (stage_p / "marker.txt").write_text("NEW_CHECKPOINT_V2", encoding="utf-8")

    orig_rename = os.rename
    recorded_backup: list[Path] = []
    call_n = [0]

    def _fail_publish_and_rollback(src: Any, dst: Any) -> None:
        call_n[0] += 1
        if call_n[0] == 1:
            recorded_backup.append(Path(dst))
            orig_rename(src, dst)
            return
        if call_n[0] == 2:
            raise OSError(errno.EIO, "simulated publish rename EIO")
        if call_n[0] == 3:
            raise OSError(errno.EXDEV, "simulated rollback rename EXDEV")
        orig_rename(src, dst)

    with (
        mock.patch.object(
            export_runner,
            "_atomic_exchange_dirs",
            side_effect=OSError(errno.ENOSYS, "not supported"),
        ),
        mock.patch.object(os, "rename", side_effect=_fail_publish_and_rollback),
        caplog.at_level(logging.WARNING, logger=export_runner.logger.name),
        pytest.raises(RuntimeError) as exc_info,
    ):
        dense._publish_staged_checkpoint(stage_p, out_p, force=True)

    assert len(recorded_backup) == 1
    backup_p = recorded_backup[0]
    msg = str(exc_info.value)
    assert "simulated publish rename EIO" in msg
    assert "simulated rollback rename EXDEV" in msg
    assert str(backup_p) in msg
    assert backup_p.is_dir(), f"backup_dir was deleted on rollback failure: {backup_p}"
    assert (backup_p / "marker.txt").read_text(encoding="utf-8") == "OLD_CHECKPOINT_V1"
    assert (stage_p / "marker.txt").read_text(encoding="utf-8") == "NEW_CHECKPOINT_V2"


def test_save_wave3_pool_layer_roundtrip_and_save_pool_guard(tmp_path: Path) -> None:
    """Saved wave3_env_pool_v1 pool files pass repack preflight and load exact words/scales/checksums."""
    from erallm_quant.driver import experts_layer, repack

    cand = tmp_path / "cand_root"
    pool_dir = cand / "arm" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    n_exp = 4
    rates_gu = (3, 4)
    rates_dn = (2, 3)
    words_l: dict[tuple[str, int], np.ndarray] = {}
    suh_store: dict[tuple[str, int], np.ndarray] = {}
    svh_store: dict[tuple[str, int], np.ndarray] = {}
    for k in rates_gu:
        for nm in ("g", "u"):
            words_l[(nm, k)] = np.full(
                (n_exp, 2, 2, k), k + (1 if nm == "g" else 2), dtype=np.uint16
            )
            suh_store[(nm, k)] = np.ones((n_exp, 4), dtype=np.uint16) * k
            svh_store[(nm, k)] = np.ones((n_exp, 4), dtype=np.uint16) * (k + 1)
    for k in rates_dn:
        words_l[("d", k)] = np.full((n_exp, 2, 2, k), k + 10, dtype=np.uint16)
        suh_store[("d", k)] = np.ones((n_exp, 4), dtype=np.uint16) * (k + 2)
        svh_store[("d", k)] = np.ones((n_exp, 4), dtype=np.uint16) * (k + 3)
    ck_gu = {k: np.arange(n_exp * 2, dtype=np.int64).reshape(n_exp, 2) + k for k in rates_gu}
    ck_dn = {k: np.arange(n_exp * 2, dtype=np.int64).reshape(n_exp, 2) + k * 10 for k in rates_dn}

    rec = experts_layer._save_wave3_pool_layer(
        pool_dir,
        0,
        n_exp=n_exp,
        rates_gu=rates_gu,
        rates_dn=rates_dn,
        words_l=words_l,
        suh_store=suh_store,
        svh_store=svh_store,
        ck_gu_by_k=ck_gu,
        ck_dn_by_k=ck_dn,
        costs_sha="deadbeef" * 8,
        resume_fingerprint="fp_synth_l00",
        candidate_root=cand,
        allowed_write_roots=(cand,),
    )
    choices = [(3, 2), (4, 3), (3, 3), (4, 2)]
    assert repack.pool_missing_for_choices(rec, 0, choices) == []
    assert repack.pool_npz_preflight(pool_dir, 0, rec, choices, allowed_read_roots=(cand,)) == []
    w_out, su_out, sv_out, ck_g_out, ck_d_out = repack.load_pool_layer_for_choices(
        pool_dir, 0, choices, allowed_read_roots=(cand,)
    )
    for e, (kg, kd) in enumerate(choices):
        assert np.array_equal(ck_g_out[e], ck_gu[kg][e])
        assert np.array_equal(ck_d_out[e], ck_dn[kd][e])
        assert np.array_equal(w_out[("g", kg)][e], words_l[("g", kg)][e])
        assert np.array_equal(w_out[("u", kg)][e], words_l[("u", kg)][e])
        assert np.array_equal(w_out[("d", kd)][e], words_l[("d", kd)][e])
        assert np.array_equal(su_out[("g", kg)][e], suh_store[("g", kg)][e])
        assert np.array_equal(sv_out[("d", kd)][e], svh_store[("d", kd)][e])

    # Non-bool save_pool fails closed immediately before torch import.
    fake_cfg = types.SimpleNamespace(allocation=types.SimpleNamespace(mode="inline"))
    with pytest.raises(ValueError, match="save_pool"):
        driver.run_experts(fake_cfg, out_dir=cand / "bad", save_pool="yes")  # type: ignore[arg-type]


def test_sharded_writer_cleanup_context_manager_and_stage_b_assemble(tmp_path: Path) -> None:
    """ShardedSafetensorsWriter cleans up unfinalized staged shards on error without touching finalized ones."""
    from erallm_quant.dense import stage_b_assemble

    cand = tmp_path / "cand_root"
    out_dir = cand / "ckpt_cm"
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.arange(300_000, dtype=np.float32)

    # Backwards-compatible non-CM finalize publishes cleanly.
    w_init = export.ShardedSafetensorsWriter(
        out_dir, max_shard_gb=0.001, allowed_write_roots=(cand,)
    )
    w_init.add_group({"keep": export.tensor_entry(arr, "F32")})
    assert w_init.finalize()["n_shards"] == 1
    orig_final = (out_dir / "model-00001-of-00001.safetensors").read_bytes()

    # CM cleans up flushed .staged_shard_* after mid-write failure without touching existing finalized shard.
    with (
        pytest.raises(ValueError, match="duplicate tensor key"),
        export.ShardedSafetensorsWriter(
            out_dir, max_shard_gb=0.001, allowed_write_roots=(cand,)
        ) as w_fail,
    ):
        w_fail.add_group({"a": export.tensor_entry(arr, "F32")})
        w_fail.add_group({"b": export.tensor_entry(arr, "F32")})
        assert list(out_dir.glob(".staged_shard_*.safetensors"))
        w_fail.add_group({"a": export.tensor_entry(arr, "F32")})
    assert list(out_dir.glob(".staged_shard_*.safetensors")) == []
    assert (out_dir / "model-00001-of-00001.safetensors").read_bytes() == orig_final

    # _assemble_stage_b_shards cleans up staged shards if a later stage file is missing.
    sb_dir = cand / "stage_b"
    sa_dir = cand / "stage_a"
    asm_out = cand / "asm_out"
    for d in (sb_dir, sa_dir, asm_out):
        d.mkdir(parents=True, exist_ok=True)
    export.write_safetensors_atomic(
        sb_dir / "root.safetensors",
        {"root_big": export.tensor_entry(arr, "F32")},
        allowed_write_roots=(cand,),
    )
    export.write_safetensors_atomic(
        sb_dir / "dense_L00.safetensors",
        {"dense_big": export.tensor_entry(arr, "F32")},
        allowed_write_roots=(cand,),
    )
    with pytest.raises(FileNotFoundError):
        stage_b_assemble._assemble_stage_b_shards(
            md=cand,
            out_dir=asm_out,
            job_dir=cand / "job",
            sa_dir=sa_dir,
            stage_b_dir=sb_dir,
            n_layers=1,
            cfg={},
            src_cfg={},
            embed_bits=8,
            mtp_layer0_dense="trellis",
            max_shard_gb=0.001,
            tokenizer_src_dir=None,
            emit_manifest=False,
            stage_read_roots=(cand,),
            model_read_roots=(cand,),
            allowed_read_roots=(cand,),
            allowed_write_roots=(cand,),
            writer_cls=export.ShardedSafetensorsWriter,
        )
    assert list(asm_out.glob(".staged_shard_*.safetensors")) == []
