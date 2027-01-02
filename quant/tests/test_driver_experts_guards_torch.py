"""CPU torch regression tests for `driver.run_experts` guards, resume digests, weakrefs, and mmap security."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import stat
import tempfile
import weakref
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
from _synth_experts_world import (
    build_experts_2layer_world,
    build_fast_w15_quants,
    make_experts_recipe,
)

from erallm_quant import capture, driver, kernels, seq, trellis
from erallm_quant._deps import require_torch
from erallm_quant.driver import experts_run as driver_experts_run
from erallm_quant.seq import decoders
from erallm_quant.seq import state as seq_state

pytestmark = pytest.mark.torch


def test_run_experts_rejects_symlinked_subdirs(tmp_path: Path) -> None:
    """driver.run_experts refuses to write through symlinked codes/, marks/, or mckp_costs/."""
    world = build_experts_2layer_world(tmp_path, seed=20261301)
    cfg = make_experts_recipe(
        world, tmp_path, name="sym_arm", pair_grid="grid_9pair_gu2to4_dn2to4", units_per_layer=72
    )
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])
    outside = tmp_path / "outside_escape"
    outside.mkdir(parents=True, exist_ok=True)

    for bad_sub in ("codes", "marks", "mckp_costs"):
        out_dir = tmp_path / "cand_root" / f"sym_{bad_sub}"
        arm_dir = out_dir / "arms" / "sym_arm"
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / bad_sub).symlink_to(outside)
        with (
            mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
            pytest.raises(ValueError),
        ):
            driver.run_experts(
                cfg,
                out_dir=out_dir,
                layers=(0,),
                force=True,
                calib_override=cal_override,
                validate_35b_geometry=False,
                viterbi_backend="oracle",
                run_cuda_gate0=False,
            )
        assert list(outside.iterdir()) == [], f"wrote outside via symlinked {bad_sub}"


def test_driver_run_experts_gate0_excluded_from_report_counters(tmp_path: Path) -> None:
    """driver.run_experts snapshots backend counters AFTER Gate-0 so Gate-0 cannot inflate real counters."""
    torch = require_torch()
    world = build_experts_2layer_world(tmp_path, seed=20261304)
    cfg_cuda = make_experts_recipe(
        world,
        tmp_path,
        name="gate0_cnt",
        pair_grid="grid_9pair_gu2to4_dn2to4",
        units_per_layer=72,
        device="cuda",
    )
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])

    events: list[str] = []
    captured_be: list[dict[str, int]] = []
    orig_get_be = kernels.get_backend_usage
    cpu_dev = torch.device("cpu")

    def _spy_get_be() -> dict[str, int]:
        d = orig_get_be()
        events.append("get_backend_usage")
        captured_be.append(dict(d))
        return d

    def _spy_gate0(*_a: Any, **_kw: Any) -> dict[str, Any]:
        events.append("gate0")
        kernels.record_backend_usage("cuda_viterbi", 5)
        return {"ok": True}

    def _spy_build_q(_dev: Any, **kw: Any) -> dict[int, Any]:
        events.append("build_quants")
        return build_fast_w15_quants(cpu_dev, **kw)

    class _ProxyDev:
        type = "cuda"

    class _StopAfterSetup(RuntimeError):
        pass

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch, "device", return_value=_ProxyDev()),
        mock.patch.object(kernels, "get_backend_usage", side_effect=_spy_get_be),
        mock.patch.object(kernels, "select_viterbi_backend", return_value="cuda"),
        mock.patch.object(kernels, "load_kernel", return_value=object()),
        mock.patch.object(trellis, "verify_fastvit_and_pack_gate", side_effect=_spy_gate0),
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=_spy_build_q),
        mock.patch.object(seq, "StqTorchDecodeCache", side_effect=_StopAfterSetup("stop")),
        pytest.raises(_StopAfterSetup),
    ):
        driver.run_experts(
            cfg_cuda,
            out_dir=tmp_path / "cand_root" / "gate0_probe",
            layers=(0,),
            force=True,
            acquire_lock=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            run_cuda_gate0=True,
        )

    assert "gate0" in events
    assert "get_backend_usage" in events
    g0_idx = events.index("gate0")
    last_be_idx = len(events) - 1 - events[::-1].index("get_backend_usage")
    assert last_be_idx > g0_idx, f"backend counters snapshotted before Gate-0: {events}"
    delta_after_g0 = kernels.backend_usage_delta(captured_be[-1])
    assert delta_after_g0["cuda_viterbi"] == 0


def test_bf16_experts_resume_binds_model_ood_max_groups_and_costs_digest(tmp_path: Path) -> None:
    """BF16 experts resume recomputes on missing/corrupt costs NPZ, ood_per_dom, max_groups, or BF16 edit."""
    world = build_experts_2layer_world(tmp_path, seed=20261306)
    cfg = make_experts_recipe(
        world,
        tmp_path,
        name="bf16_resume",
        pair_grid="grid_9pair_gu2to4_dn2to4",
        units_per_layer=72,
    )
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])
    out_dir = tmp_path / "cand_root" / "bf16_res_out"
    arm_dir = out_dir / "arms" / "bf16_resume"
    costs_p = arm_dir / "mckp_costs" / "mckp_costs_L00.npz"

    with mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants):
        r0 = driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
        assert r0["layers"]["L00"]["resumed"] is False
        assert costs_p.is_file()

        r1 = driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
        assert r1["layers"]["L00"]["resumed"] is True

        # (a) Missing costs NPZ triggers recompute.
        costs_p.unlink()
        r_miss = driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
        assert r_miss["layers"]["L00"]["resumed"] is False
        assert costs_p.is_file()

        # (b) Modified costs NPZ digest triggers recompute.
        with np.load(costs_p, allow_pickle=False) as z:
            mod = {k: np.array(z[k], copy=True) for k in z.files}
        mod["e_in"] = mod["e_in"] + 1.0
        np.savez(costs_p, **cast(Any, mod))
        r_corrupt = driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
        assert r_corrupt["layers"]["L00"]["resumed"] is False

        # (c) Changed ood_per_dom triggers recompute.
        r_ood = driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
            ood_per_dom=2,
        )
        assert r_ood["layers"]["L00"]["resumed"] is False

        driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )

        # (d) Changed max_groups triggers recompute.
        cfg_mg = make_experts_recipe(
            world,
            tmp_path,
            name="bf16_resume",
            pair_grid="grid_9pair_gu2to4_dn2to4",
            units_per_layer=72,
        )
        object.__setattr__(cfg_mg.experts, "max_groups", 4)
        r_mg = driver.run_experts(
            cfg_mg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
        assert r_mg["layers"]["L00"]["resumed"] is False

        driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )

        # (e) Modified BF16 source model weights trigger recompute on BF16 path.
        bf16_st = sorted(world["bf16_dir"].glob("*.safetensors"))[0]
        raw_st = bytearray(bf16_st.read_bytes())
        raw_st[-1] ^= 0x01
        bf16_st.write_bytes(bytes(raw_st))
        r_bf = driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
        assert r_bf["layers"]["L00"]["resumed"] is False


def test_driver_capture_skips_base_experts_and_duplicate_override_hash(tmp_path: Path) -> None:
    world = build_experts_2layer_world(tmp_path)
    cfg = make_experts_recipe(world, tmp_path, name="capture", sequential_quant_path=True)
    decode = decoders.decode_stq_u16_batch_bf16_u16_torch
    capture_layer = seq.capture_and_advance_layer
    expert_decodes: list[int] = []

    def count_decode(words: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        if words.ndim == 4:  # Batched experts, unlike the 3-D dense projections.
            expert_decodes.append(words.shape[0])
        return decode(words, *args, **kwargs)

    def capture_only(*args: Any, **kwargs: Any) -> Any:
        # Propagation still needs to decode the newly quantized experts.
        with mock.patch.object(decoders, "decode_stq_u16_batch_bf16_u16_torch", count_decode):
            return capture_layer(*args, **kwargs)

    with (
        mock.patch.object(seq, "capture_and_advance_layer", side_effect=capture_only) as cap,
        mock.patch.object(seq_state, "_sha256_file", wraps=seq_state._sha256_file) as sha,
        mock.patch.object(
            driver_experts_run, "_sha256_file", wraps=driver_experts_run._sha256_file
        ) as driver_sha,
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
    ):
        driver.run_experts(
            cfg,
            out_dir=tmp_path / "cand_root" / "capture",
            layers=(0, 1),
            force=True,
            calib_override=(world["seqs"], world["offs"], world["cal_audit"]),
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
    assert cap.call_count == 2
    assert expert_decodes == []
    assert not any(call.args[0].name.startswith("dense_L") for call in sha.call_args_list)
    for layer in (0, 1):
        shard = world["ov_dir"] / f"dense_L{layer:02d}.safetensors"
        assert driver_sha.call_args_list.count(mock.call(shard)) == 1

    # Independent advancement still binds the override digest and the saved codes.
    torch = require_torch()
    st = seq.init_seq_state(world["base_ckpt"], world["seqs"], allowed_read_roots=(tmp_path,))
    try:
        codes = tmp_path / "cand_root" / "capture" / "arms" / "capture" / "codes" / "codes_L00.npz"
        router = torch.zeros((8, 128), dtype=torch.bfloat16)
        seq.capture_and_advance_layer(
            st,
            0,
            codes,
            w_rtr_bf16_dev=router,
            model_cfg=world["tc"],
            override_stage_b_dir=world["ov_dir"],
            capture_moe=False,
            advance_hidden=True,
            use_triton=False,
            allowed_read_roots=(tmp_path,),
        )
        digest = seq._sha256_file(world["ov_dir"] / "dense_L00.safetensors")[:16]
        expected = f"root:{digest}:{seq._sha256_file(codes)}"
        assert st.upstream_sig == hashlib.sha256(expected.encode()).hexdigest()[:20]
    finally:
        st.close()


def test_capture_still_validates_base_expert_groups(tmp_path: Path) -> None:
    world = build_experts_2layer_world(tmp_path)
    st = seq.init_seq_state(world["base_ckpt"], world["seqs"], allowed_read_roots=(tmp_path,))
    try:
        reader = st.q_reader
        assert reader is not None
        sw = "language_model.model.layers.0.mlp.switch_mlp."
        del reader.weight_map[f"{sw}up_proj.g0.suh"]
        with pytest.raises(KeyError, match=r"up_proj\.g0\.suh"):
            seq.load_exported_layer_host(reader, 0, st.q_cfg, st.q_quant, load_experts=False)
        del reader.weight_map[f"{sw}gate_proj.g0.trellis"]
        with pytest.raises(AssertionError, match="0 != 8 experts"):
            seq.load_exported_layer_host(reader, 0, st.q_cfg, st.q_quant, load_experts=False)
    finally:
        st.close()


def test_layer_moe_inputs_released_immediately_between_layers(tmp_path: Path) -> None:
    """L00 LayerMoeInputs and x_moe have zero surviving references once L01 starts (BF16 & seq paths)."""
    world = build_experts_2layer_world(tmp_path, seed=20261314)
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])

    cfg_bf = make_experts_recipe(
        world,
        tmp_path,
        name="weakref_bf",
        pair_grid="grid_9pair_gu2to4_dn2to4",
        units_per_layer=72,
        sequential_quant_path=False,
    )
    orig_cap = capture.capture_layer_moe_inputs
    bf_refs: list[tuple[int, weakref.ReferenceType[Any], weakref.ReferenceType[Any]]] = []
    l0_dead_bf: list[bool] = []

    def _spy_cap(l_idx: int, *args: Any, **kwargs: Any) -> Any:
        if l_idx == 1 and bf_refs:
            gc.collect()
            l0_dead_bf.append(bf_refs[0][1]() is None and bf_refs[0][2]() is None)
        moe_in, h_nxt = orig_cap(l_idx, *args, **kwargs)
        bf_refs.append((l_idx, weakref.ref(moe_in), weakref.ref(moe_in.x_moe)))
        return moe_in, h_nxt

    with (
        mock.patch.object(capture, "capture_layer_moe_inputs", side_effect=_spy_cap),
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
    ):
        driver.run_experts(
            cfg_bf,
            out_dir=tmp_path / "cand_root" / "wr_bf",
            layers=(0, 1),
            force=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
    gc.collect()
    assert l0_dead_bf == [True]
    assert all(r1() is None and r2() is None for _, r1, r2 in bf_refs)

    cfg_sq = make_experts_recipe(
        world,
        tmp_path,
        name="weakref_seq",
        pair_grid="grid_9pair_gu2to4_dn2to4",
        units_per_layer=72,
        sequential_quant_path=True,
    )
    orig_seq_cap = seq.capture_and_advance_layer
    seq_refs: list[tuple[int, weakref.ReferenceType[Any], weakref.ReferenceType[Any]]] = []
    l0_dead_seq: list[bool] = []

    def _spy_seq_cap(state: Any, l_idx: int, *args: Any, **kwargs: Any) -> Any:
        if l_idx == 1 and seq_refs:
            gc.collect()
            l0_dead_seq.append(seq_refs[0][1]() is None and seq_refs[0][2]() is None)
        s_moe, q_lw = orig_seq_cap(state, l_idx, *args, **kwargs)
        if s_moe is not None:
            seq_refs.append((l_idx, weakref.ref(s_moe), weakref.ref(s_moe.x_moe)))
        return s_moe, q_lw

    with (
        mock.patch.object(seq, "capture_and_advance_layer", side_effect=_spy_seq_cap),
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
    ):
        driver.run_experts(
            cfg_sq,
            out_dir=tmp_path / "cand_root" / "wr_seq",
            layers=(0, 1),
            force=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
    gc.collect()
    assert l0_dead_seq == [True]
    assert all(r1() is None and r2() is None for _, r1, r2 in seq_refs)


def test_mmap_temp_dir_mkdtemp_0700_and_exclusive_open(tmp_path: Path) -> None:
    """State mmap creates 0700 random mkdtemp dir and O_CREAT|O_EXCL|O_NOFOLLOW files, never reusing."""
    world = build_experts_2layer_world(tmp_path, seed=20261401)
    cfg = make_experts_recipe(
        world,
        tmp_path,
        name="mmap_sec",
        pair_grid="grid_5pair_gu4to5_dn4to6",
        units_per_layer=104,
        sequential_quant_path=True,
    )
    object.__setattr__(cfg.experts, "comp_alpha_max", 0.05)
    out_dir = tmp_path / "cand_root" / "mmap_run"
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])

    created_mkdtemps: list[tuple[Path, int]] = []
    opened_mmaps: list[tuple[str, int]] = []
    orig_mkdtemp = tempfile.mkdtemp
    orig_os_open = os.open

    def _spy_mkdtemp(*args: Any, **kwargs: Any) -> str:
        d = orig_mkdtemp(*args, **kwargs)
        p = Path(d)
        created_mkdtemps.append((p, stat.S_IMODE(p.stat().st_mode)))
        return d

    def _spy_os_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        s = os.fspath(path)
        if isinstance(s, bytes):
            s = s.decode("utf-8", errors="replace")
        if str(s).endswith(".mmap"):
            opened_mmaps.append((str(s), int(flags)))
        return orig_os_open(path, flags, mode, *args, **kwargs)

    with (
        mock.patch.object(driver_experts_run, "_STATE_MMAP_THRESHOLD_BYTES", 1),
        mock.patch.object(tempfile, "mkdtemp", side_effect=_spy_mkdtemp),
        mock.patch.object(os, "open", side_effect=_spy_os_open),
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
    ):
        driver.run_experts(
            cfg,
            out_dir=out_dir,
            layers=(0,),
            force=True,
            acquire_lock=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )

    assert len(created_mkdtemps) >= 1
    mmap_dir, dir_mode = created_mkdtemps[0]
    assert dir_mode == 0o700
    assert mmap_dir.parent.resolve() == out_dir.resolve()
    assert f"_mmap_{cfg.name}_{os.getpid()}" not in mmap_dir.name
    assert not mmap_dir.exists()

    req_flags = os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    seen_names = {Path(p).name for p, _ in opened_mmaps}
    assert {"ple_bf.mmap", "h_bf.mmap", "h_q.mmap", "ple_q.mmap"}.issubset(seen_names), seen_names
    for p_str, fl in opened_mmaps:
        assert (fl & req_flags) == req_flags, f"{p_str} opened without exclusive flags"

    existing_dir = tmp_path / "cand_root" / "existing_mm"
    existing_dir.mkdir(parents=True, exist_ok=True)
    (existing_dir / "dup.mmap").write_bytes(b"preexisting")
    with pytest.raises(FileExistsError):
        seq.create_exclusive_memmap(existing_dir, "dup.mmap", dtype=np.uint16, shape=(2, 2))
    outside = tmp_path / "outside_mm.bin"
    outside.write_bytes(b"secret")
    (existing_dir / "sym.mmap").symlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        seq.create_exclusive_memmap(existing_dir, "sym.mmap", dtype=np.uint16, shape=(2, 2))
    assert outside.read_bytes() == b"secret"


def test_driver_run_experts_rejects_float_bool_units_by_layer_json(tmp_path: Path) -> None:
    """driver.run_experts units_by_layer_json loader rejects float/bool entries instead of truncating."""
    world = build_experts_2layer_world(tmp_path, seed=20261504)
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("float_u", {"units_by_layer": [104.9, 104]}),
        ("bool_u", {"units_by_layer": [True, 104]}),
        ("mixed_float_bool", {"units_by_layer": [12.9, True]}),
        (
            "float_pairs",
            {"units_by_layer": [104, 104], "pairs": [[4.9, 4], [4, 5], [4, 6], [5, 5], [5, 6]]},
        ),
        (
            "bool_pairs",
            {"units_by_layer": [104, 104], "pairs": [[True, 4], [4, 5], [4, 6], [5, 5], [5, 6]]},
        ),
    ]
    ubl_dir = tmp_path / "ubl_inputs"
    ubl_dir.mkdir(parents=True, exist_ok=True)
    for tag, payload in bad_cases:
        ubl_p = ubl_dir / f"ubl_drv_{tag}.json"
        ubl_p.write_text(json.dumps(payload), encoding="utf-8")
        cfg = make_experts_recipe(
            world,
            tmp_path,
            name=f"ubl_{tag}",
            pair_grid="grid_5pair_gu4to5_dn4to6",
            units_per_layer=104,
            sequential_quant_path=False,
        )
        object.__setattr__(cfg.experts, "units_per_layer", None)
        object.__setattr__(cfg.experts, "units_by_layer_json", str(ubl_p))
        with (
            mock.patch.object(
                trellis,
                "build_quants_w15_wave1",
                side_effect=AssertionError("bad units_by_layer_json reached quantization"),
            ),
            pytest.raises(ValueError, match="integer"),
        ):
            driver.run_experts(
                cfg,
                out_dir=tmp_path / "cand_root" / f"out_{tag}",
                layers=(0,),
                force=True,
                acquire_lock=False,
                calib_override=cal_override,
                validate_35b_geometry=False,
                viterbi_backend="oracle",
                run_cuda_gate0=False,
            )
