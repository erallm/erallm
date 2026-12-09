"""CPU torch synthetic tests for `capture` forward/propagation/MoE capture and `seq` decoders/memmap."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _synth_helpers import tiny_model_cfg, write_synthetic_bf16_model

from erallm_quant import capture, seq
from erallm_quant._deps import require_torch

pytestmark = pytest.mark.torch


def test_capture_embed_propagate_and_moe_inputs_cpu(tmp_path: Path) -> None:
    torch = require_torch()
    dev = torch.device("cpu")
    cfg = tiny_model_cfg(
        num_layers=2,
        hidden_size=64,
        moe_inter=32,
        shared_inter=32,
        num_experts=4,
        ple_layer_ids=[2],
    )
    mdir = write_synthetic_bf16_model(tmp_path / "bf16_model", cfg, seed=101)
    tok = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]], dtype=np.int64)
    ple_u16 = capture.f32_to_bf16_u16(
        np.ones((2, 8, int(cfg["ple_embed_dim"])), dtype=np.float32) * 0.1
    )

    with capture.ShardedSafetensorsReader(mdir, allowed_read_roots=(mdir,)) as reader:
        h = capture.embed_bf16_tokens(reader, tok, hc_count=int(cfg["hc_count"]))
        assert h.shape == (2, 8, int(cfg["hc_count"]) * int(cfg["hidden_size"]))

        lw: dict[str, Any] = {}
        for l_idx in range(2):
            lh = capture.read_layer_host(reader, l_idx, cfg)
            lw = capture.host_layer_to_device(lh, torch, dev)
            p_in = ple_u16 if (l_idx + 1) in cfg["ple_layer_ids"] else None
            moe_in, h_cap_next = capture.capture_layer_moe_inputs(
                l_idx, h, p_in, lw, cfg, torch, dev, mb=1, use_triton=False, delta=True
            )
            assert moe_in.x_moe.shape == (16, int(cfg["hidden_size"]))
            assert moe_in.x_moe.dtype == torch.bfloat16
            assert moe_in.token_counts.shape == (int(cfg["num_experts"]),)
            assert int(moe_in.token_counts.sum()) == 16 * int(cfg["num_experts_per_tok"])
            h_next = capture.propagate_layer_u16(
                l_idx, h, p_in, lw, cfg, torch, dev, mb=1, use_triton=False, delta=True
            )
            assert h_cap_next is not None and np.array_equal(h_cap_next, h_next)
            assert h_next.shape == h.shape
            assert capture.bf16_u16_all_finite(h_next)
            h = h_next

    with pytest.raises(ValueError, match="mb"):
        capture.propagate_layer_u16(0, h, None, lw, cfg, torch, dev, mb=0, use_triton=False)


def test_seq_exclusive_memmap_and_stq_decode_cache(tmp_path: Path) -> None:
    torch = require_torch()
    dev = torch.device("cpu")

    cand = (tmp_path / "cand").resolve()
    cand.mkdir()
    mmap_dir = cand / "mmap_sub"
    mmap_dir.mkdir(mode=0o700)
    mm = seq.create_exclusive_memmap(
        mmap_dir,
        "state.mmap",
        dtype=np.uint16,
        shape=(2, 8, 64),
        candidate_root=cand,
        allowed_write_roots=(cand,),
    )
    mm[:] = 7
    mm.flush()
    assert (mmap_dir / "state.mmap").is_file()
    assert stat.S_IMODE((mmap_dir / "state.mmap").stat().st_mode) & 0o077 == 0
    # Exclusive open refuses overwriting an existing file
    with pytest.raises(FileExistsError):
        seq.create_exclusive_memmap(
            mmap_dir,
            "state.mmap",
            dtype=np.uint16,
            shape=(2, 8, 64),
            candidate_root=cand,
            allowed_write_roots=(cand,),
        )

    cache = seq.StqTorchDecodeCache(torch, dev)
    lut64, wi, wj, sh = cache.get(64)
    assert lut64.shape == (1 << 15,)
    assert lut64.dtype == torch.float64
    assert wi.shape == (256,) and wj.shape == (256,) and sh.shape == (256,)
    assert cache.get(64)[0] is lut64
