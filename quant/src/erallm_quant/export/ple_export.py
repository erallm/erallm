"""Stage C streaming PLE shard export and `run_stage_c_ple` driver."""

from __future__ import annotations

import contextlib
import errno
import gc
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import calib, capture, seq
from erallm_quant.config import check_not_tmp, check_read_path

from .io_atomic import (
    PLE_ARM_META,
    Q4PLES1_CODES_OFFSET,
    TRELLIS_W15_DIGEST,
    TRELLIS_W15_WINDOW,
    _check_write_roots,
    atomic_copy_file,
    atomic_write_json,
    compute_bf16_resume_sig,
    file_sha256,
)
from .packing_ple_verify import parse_and_verify_q4ples1_bin
from .ple_codec import (
    PLE_COMPRESS_ARM_SPECS,
    Viterbi128Engine,
    assert_zero_leakage,
    encode_q4ples1_head_rows,
    fit_head_metadata,
    pack_ple_bin_header,
    resolve_ple_arm_name,
    sample_disjoint_fit_indices,
)


def _unique_ple_indices_incremental(
    token_arrays: Iterable[np.ndarray],
    layer_multipliers: np.ndarray,
    head_vocab_sizes: np.ndarray,
    head_offsets: np.ndarray,
    *,
    eos_token_id: int,
    ngram_size: int,
    heads_per_ngram: int,
) -> np.ndarray:
    uniq = np.empty((0,), dtype=np.int64)
    for raw in token_arrays:
        arr = np.asarray(raw, dtype=np.int64)
        arr2d = arr[None, :] if arr.ndim == 1 else arr
        r = capture.compute_ple_row_indices(
            arr2d,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            eos_token_id=eos_token_id,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
        )
        u_part = np.unique(r.ravel())
        del r
        uniq = u_part if uniq.size == 0 else np.union1d(uniq, u_part)
    return uniq


def _load_ple_text_cfg(
    model_dir: str | Path,
    allowed_read_roots: Iterable[str | Path],
    validate_35b_geometry: bool,
) -> tuple[Path, tuple[str | Path, ...], dict[str, Any], dict[str, Any], int | None]:
    """Load `config.json` text config once -> (model_dir, read roots, tc, PLE constants, PLE EOS id).

    The PLE EOS id comes from the shared `capture.resolve_ple_eos_token_id` (conflicts fail closed).
    """
    md = check_read_path(check_not_tmp(model_dir), allowed_read_roots, "model_dir")
    eff_read_roots = tuple(allowed_read_roots) or (md,)
    cfg_p = check_read_path(md / "config.json", eff_read_roots, "model_dir/config.json")
    raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    tc = (
        capture.validate_text_config(raw_cfg)
        if validate_35b_geometry
        else (raw_cfg.get("text_config", raw_cfg))
    )
    ple_c = capture.derive_ple_constants(
        vocab_size=int(tc["vocab_size"]),
        ngram_size=int(tc["ngram_size"]),
        heads_per_ngram=int(tc["heads_per_ngram"]),
        ngram_vocab_size_base=int(tc["ngram_vocab_size_base"]),
        make_divisible_by=int(tc["make_ngram_vocab_size_divisible_by"]),
        split_ngram_parts=int(tc["split_ngram_parts"]),
        seed=int(tc.get("seed", capture.PLE_SEED)),
    )
    ple_eos = capture.resolve_ple_eos_token_id(tc, required=False)
    return md, eff_read_roots, tc, ple_c, ple_eos


def export_streaming_ple_shards(
    model_dir: str | Path,
    out_dir: str | Path,
    arm: str,
    engine: Viterbi128Engine,
    *,
    fit_rows: np.ndarray | None = None,
    fit_idx: np.ndarray | None = None,
    eval_idx: np.ndarray | None = None,
    fit_rows_per_head: int = 4000,
    seed: int = 2026,
    g_scales_override: tuple[float, ...] | None = None,
    chunk_rows: int = 16384,
    max_shards: int | None = None,
    spotcheck_rows: int = 32,
    validate_35b_geometry: bool = True,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Streaming shard-by-shard quantization of BF16 PLE shards -> `ple_table_<arm>.bin` + JSON."""
    t0 = time.perf_counter()
    canon_arm = resolve_ple_arm_name(arm)
    sp = PLE_COMPRESS_ARM_SPECS[canon_arm]
    out_p = _check_write_roots(Path(out_dir), allowed_write_roots)
    out_p.mkdir(parents=True, exist_ok=True)
    md, eff_read_roots, tc, ple_c, _ple_eos = _load_ple_text_cfg(
        model_dir, allowed_read_roots, validate_35b_geometry
    )
    head_sizes = tuple(int(x) for x in ple_c["ngram_heads_vocab_sizes"].tolist())
    head_offsets = tuple(int(x) for x in ple_c["ngram_heads_offsets"].tolist())
    n_shards_total = int(tc["split_ngram_parts"])
    shard_rows = int(ple_c["shard_rows"])
    total_active_rows = int(ple_c["raw_total_rows"])
    n_shards_run = n_shards_total if max_shards is None else min(n_shards_total, int(max_shards))

    ple_lids = [int(x) for x in tc.get("ple_layer_ids", [2])]
    ple_lidx = ple_lids[0] - 1
    shard_key_fmt = f"model.language_model.layers.{ple_lidx}.ple.ple_embedding.ngram_embedding.shard_{{i}}.weight"

    with capture.ShardedSafetensorsReader(md, allowed_read_roots=eff_read_roots) as reader:
        for sid in range(n_shards_run):
            k = shard_key_fmt.format(i=sid)
            if k not in reader.weight_map:
                raise FileNotFoundError(f"missing PLE shard key {k} in {md}")

        def _lookup_global(g_idx: np.ndarray) -> np.ndarray:
            idx_a = np.asarray(g_idx, dtype=np.int64).ravel()
            if idx_a.size == 0:
                return np.zeros((0, seq.PLE_HEAD_DIM), dtype=np.uint16)
            out_a = np.empty((idx_a.size, seq.PLE_HEAD_DIM), dtype=np.uint16)
            s_ids = idx_a // shard_rows
            s_loc = idx_a % shard_rows
            for sid_i in np.unique(s_ids):
                m = s_ids == sid_i
                k_s = shard_key_fmt.format(i=int(sid_i))
                out_a[m] = reader.read_rows_2d(k_s, s_loc[m], expected_dtype="BF16")
            return out_a

        if fit_rows is None or fit_idx is None:
            fit_idx = sample_disjoint_fit_indices(
                eval_unique_idx=eval_idx,
                rows_per_head=fit_rows_per_head,
                seed=seed,
                head_sizes=head_sizes,
                head_offsets=head_offsets,
            )
            fit_rows = np.stack(
                [_lookup_global(fit_idx[j]) for j in range(seq.PLE_N_HEADS)], axis=0
            )
        elif eval_idx is not None:
            assert_zero_leakage(fit_idx, eval_idx, head_sizes=head_sizes, head_offsets=head_offsets)

        head_meta = fit_head_metadata(
            fit_rows,
            fit_idx=fit_idx,
            eval_idx=eval_idx if eval_idx is not None else np.empty(0, dtype=np.int64),
            head_sizes=head_sizes,
            head_offsets=head_offsets,
        )
        cb = int(sp["code_bits"])
        cbytes = cb // 8
        _, nw, mult, mask = seq.build_trellis_w15_lut_f32(cb / float(seq.PLE_HEAD_DIM))
        pairs = np.tile(np.array([mult, mask], dtype="<u4"), (seq.PLE_N_HEADS, 1))

        total_rows = min(total_active_rows, n_shards_run * shard_rows)
        bin_path = out_p / f"ple_table_{canon_arm}.bin"
        json_path = out_p / f"ple_table_{canon_arm}.json"

        prefix = pack_ple_bin_header(
            code_bits=cb,
            total_rows=total_rows,
            uniform_f=sp.get("uniform_f"),
            trellis_pairs_16=pairs,
            mu_fp8_u8=head_meta["mu_fp8_u8"],
            mu_scale_f32=head_meta["mu_scale_f32"],
            scale_lo_f32=head_meta["scale_lo_f32"],
            scale_step_f32=head_meta["scale_step_f32"],
        )
        all_scales = np.empty((total_rows,), dtype=np.uint8)
        head_ends = np.array(
            [head_offsets[j] + head_sizes[j] for j in range(seq.PLE_N_HEADS)], dtype=np.int64
        )
        total_clips = 0
        spot_samples: list[tuple[int, int, np.ndarray]] = []

        fd, tmp_name = tempfile.mkstemp(prefix=f".{bin_path.name}.", suffix=".part", dir=str(out_p))
        part_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(prefix)
                for sid in range(n_shards_run):
                    g0 = sid * shard_rows
                    g1 = min((sid + 1) * shard_rows, total_rows)
                    if g0 >= g1:
                        break
                    shard_u16 = reader.read_tensor(
                        shard_key_fmt.format(i=sid), expected_dtype="BF16"
                    )[: g1 - g0]
                    cur = g0
                    while cur < g1:
                        hj = int(np.searchsorted(head_ends, cur, side="right"))
                        seg_end = min(g1, int(head_ends[hj]))
                        seg_u16 = shard_u16[cur - g0 : seg_end - g0]
                        pk, sc, rc, st = encode_q4ples1_head_rows(
                            seg_u16,
                            head_meta["mu_f64"][hj],
                            head_meta["scale_lo_f32"][hj],
                            head_meta["scale_step_f32"][hj],
                            arm=canon_arm,
                            engine=engine,
                            g_scales_override=g_scales_override,
                            chunk_rows=chunk_rows,
                        )
                        fh.write(pk.tobytes())
                        all_scales[cur:seg_end] = sc
                        total_clips += int(st["clip_count"])
                        if len(spot_samples) < spotcheck_rows and seg_u16.shape[0] > 0:
                            loc = cur - head_offsets[hj]
                            spot_samples.append((hj, int(loc), rc[0].copy()))
                        cur = seg_end
                    del shard_u16
                fh.write(all_scales.tobytes())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(part_path, bin_path)
        except BaseException:
            with contextlib.suppress(OSError):
                part_path.unlink(missing_ok=True)
            raise

    actual_bytes = int(bin_path.stat().st_size)
    manifest: dict[str, Any] = {
        "format": "q4ples1_v1",
        "arm": canon_arm,
        "trellis_w15_digest": TRELLIS_W15_DIGEST,
        "nw": int(nw),
        "mult": f"0x{mult:08x}",
        "mask": f"0x{mask:08x}",
        "n_heads": seq.PLE_N_HEADS,
        "head_dim": seq.PLE_HEAD_DIM,
        "L": TRELLIS_W15_WINDOW,
        "code_bits": cb,
        "code_bytes": cbytes,
        "scale_bits": 8,
        "row_bytes": cbytes + 1,
        "uniform_f": sp.get("uniform_f"),
        "fresh": seq.make_fresh(cb, seq.PLE_HEAD_DIM).tolist(),
        "codes_offset": Q4PLES1_CODES_OFFSET,
        "scales_offset": Q4PLES1_CODES_OFFSET + total_rows * cbytes,
        "head_vocab_sizes": list(head_sizes),
        "head_offsets": list(head_offsets),
        "total_rows": int(total_rows),
        "shards_exported": int(n_shards_run),
        "bin_file": bin_path.name,
        "bin_bytes": actual_bytes,
        "bin_gb_1e9": round(actual_bytes / 1e9, 4),
        "total_clips": int(total_clips),
        "zero_leakage_checked": bool(eval_idx is not None),
        "fit_rows_per_head": int(head_meta["fit_rows_per_head"]),
        "fit_idx_sha256": hashlib.sha256(
            np.ascontiguousarray(fit_idx, dtype=np.int64).tobytes()
        ).hexdigest(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    parse_and_verify_q4ples1_bin(
        bin_path,
        expected_head_dim=seq.PLE_HEAD_DIM,
        expected_code_bits=cb,
        expected_total_rows=int(total_rows),
        spotcheck_rows=0,
        head_vocab_sizes=head_sizes,
        allowed_read_roots=(out_p,),
    )
    atomic_write_json(json_path, manifest, allowed_write_roots=allowed_write_roots)

    tbl = seq.Q4Ples1Table(
        bin_path,
        json_path,
        head_sizes=head_sizes,
        head_offsets=head_offsets,
        allowed_read_roots=(out_p,),
    )
    try:
        for hj, loc, exp_u16 in spot_samples:
            got_u16 = tbl.lookup_head(hj, np.array([loc], dtype=np.int64))[0]
            if not np.array_equal(got_u16, exp_u16):
                raise AssertionError(f"post-export 0-ULP spotcheck failed on head={hj} loc={loc}")
    finally:
        tbl.close()
    manifest["post_export_spotcheck_rows"] = len(spot_samples)
    manifest["post_export_spotcheck_pass"] = True
    atomic_write_json(json_path, manifest, allowed_write_roots=allowed_write_roots)
    gc.collect()
    return manifest


def run_stage_c_ple(
    model_dir: Path,
    out_dir: Path,
    job_dir: Path,
    ple_arm: str,
    device_str: str = "cuda",
    infra_dir: Path | None = None,
    fit_rows_per_head: int = 4000,
    chunk_rows: int = 16384,
    max_shards: int | None = None,
    seed: int = 2026,
    *,
    g_scales_override: tuple[float, ...] | None = None,
    validate_35b_geometry: bool = True,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    allowed_cache_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Stream BF16 PLE shards -> `<out_dir>/ple_table.bin` and `<job_dir>/stage_c/ple_table.json`."""
    if ple_arm not in PLE_ARM_META:
        raise ValueError(f"unknown ple_arm {ple_arm!r}")
    sp = PLE_ARM_META[ple_arm]
    canon_arm = sp["canon"]
    stage_c_dir = _check_write_roots(job_dir / "stage_c", allowed_write_roots)
    stage_c_dir.mkdir(parents=True, exist_ok=True)
    final_bin = _check_write_roots(out_dir / "ple_table.bin", allowed_write_roots)
    final_json = _check_write_roots(stage_c_dir / "ple_table.json", allowed_write_roots)
    final_bin.parent.mkdir(parents=True, exist_ok=True)
    done_mk = stage_c_dir / "done_ple.json"
    resume_bind_p = stage_c_dir / ".resume_stage_c.json"

    bf16_sig = compute_bf16_resume_sig(model_dir, allowed_read_roots=allowed_read_roots)
    eval_exclusion_names = (
        "s5_teacher300_ids.u32",
        "s5_teacher300_meta.json",
        "s5_multilingual_dev60_ids.u32",
        "s5_multilingual_dev60_meta.json",
    )
    eval_exclusion_files: dict[str, dict[str, Any]] = {
        fn: {"exists": False, "sha256": None} for fn in eval_exclusion_names
    }
    if infra_dir is not None:
        id_p_sig = check_read_path(check_not_tmp(infra_dir), allowed_read_roots, "infra_dir")
        id_roots = (*allowed_read_roots, id_p_sig) if allowed_read_roots else (id_p_sig,)
        for fn in eval_exclusion_names:
            fp = id_p_sig / fn
            if fp.is_file():
                fp_real = check_read_path(fp, id_roots, f"infra_dir/{fn}")
                eval_exclusion_files[fn] = {"exists": True, "sha256": file_sha256(fp_real)}
    infra_eval_sig = hashlib.sha256(
        json.dumps(
            {"infra_dir_set": infra_dir is not None, "files": eval_exclusion_files},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:20]
    stage_c_codec_payload: dict[str, Any] = {
        "bf16_sig": bf16_sig,
        "ple_arm": ple_arm,
        "canon_arm": canon_arm,
        "trellis_digest": TRELLIS_W15_DIGEST,
        "fit_rows_per_head": int(fit_rows_per_head),
        "chunk_rows": int(chunk_rows),
        "max_shards": max_shards,
        "seed": int(seed),
        "g_scales_override": (
            [float(x) for x in g_scales_override] if g_scales_override is not None else None
        ),
        "validate_35b_geometry": bool(validate_35b_geometry),
        "infra_dir_set": infra_dir is not None,
        "infra_eval_sig": infra_eval_sig,
        "eval_exclusion_files": eval_exclusion_files,
    }
    stage_c_codec_sig = hashlib.sha256(
        json.dumps(stage_c_codec_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]

    if (
        final_bin.is_file()
        and final_json.is_file()
        and done_mk.is_file()
        and resume_bind_p.is_file()
    ):
        try:
            prev = json.loads(done_mk.read_text(encoding="utf-8"))
            bind = json.loads(resume_bind_p.read_text(encoding="utf-8"))
            if (
                prev.get("ple_arm") == ple_arm
                and prev.get("max_shards") == max_shards
                and bind.get("codec_sig") == stage_c_codec_sig
                and bind.get("bf16_sig") == bf16_sig
                and bind.get("eval_exclusion_files") == eval_exclusion_files
                and file_sha256(final_bin) == bind.get("bin_sha256")
                and file_sha256(final_json) == bind.get("json_sha256")
                and file_sha256(done_mk) == bind.get("done_sha256")
            ):
                jm = json.loads(final_json.read_text(encoding="utf-8"))
                v = parse_and_verify_q4ples1_bin(
                    final_bin,
                    expected_head_dim=capture.PLE_ROW_DIM,
                    expected_code_bits=int(sp["code_bits"]),
                    head_vocab_sizes=jm.get("head_vocab_sizes"),
                    allowed_read_roots=(out_dir,),
                )
                return {"stage": "C", "resumed": True, "ple_arm": ple_arm, "verified": v}
        except Exception:
            pass
    resume_bind_p.unlink(missing_ok=True)

    eval_idx = None
    if infra_dir is not None:
        id_p = check_read_path(check_not_tmp(infra_dir), allowed_read_roots, "infra_dir")
        if (id_p / "s5_teacher300_ids.u32").is_file() and (
            id_p / "s5_multilingual_dev60_ids.u32"
        ).is_file():
            f3_ids, _, _ = calib.load_full300(id_p, allowed_read_roots=allowed_read_roots)
            ml_ids, _, _ = calib.load_ml_dev60(id_p, allowed_read_roots=allowed_read_roots)
            _md, _roots, tc, ple_c, ple_eos = _load_ple_text_cfg(
                model_dir, allowed_read_roots, validate_35b_geometry
            )
            if ple_eos is None:
                raise ValueError("Stage C eval exclusion needs a PLE EOS id in text_config")
            ng, hpn = int(tc["ngram_size"]), int(tc["heads_per_ngram"])
            u_f3 = _unique_ple_indices_incremental(
                [f3_ids],
                ple_c["layer_multipliers"],
                ple_c["ngram_heads_vocab_sizes"],
                ple_c["ngram_heads_offsets"],
                eos_token_id=ple_eos,
                ngram_size=ng,
                heads_per_ngram=hpn,
            )
            u_ml = _unique_ple_indices_incremental(
                [ml_ids],
                ple_c["layer_multipliers"],
                ple_c["ngram_heads_vocab_sizes"],
                ple_c["ngram_heads_offsets"],
                eos_token_id=ple_eos,
                ngram_size=ng,
                heads_per_ngram=hpn,
            )
            eval_idx = np.union1d(u_f3, u_ml)

    t0 = time.perf_counter()
    engine = Viterbi128Engine(
        backend="auto",
        device=device_str,
        cache_dir=None,
        pin_pass=64,
        allowed_cache_roots=allowed_cache_roots,
    )
    manifest = export_streaming_ple_shards(
        model_dir=model_dir,
        out_dir=stage_c_dir,
        arm=canon_arm,
        engine=engine,
        eval_idx=eval_idx,
        fit_rows_per_head=int(fit_rows_per_head),
        seed=int(seed),
        g_scales_override=g_scales_override,
        chunk_rows=int(chunk_rows),
        max_shards=max_shards,
        spotcheck_rows=32,
        validate_35b_geometry=validate_35b_geometry,
        allowed_read_roots=allowed_read_roots,
        allowed_write_roots=allowed_write_roots,
    )
    raw_bin = stage_c_dir / manifest["bin_file"]
    final_bin = _check_write_roots(out_dir / "ple_table.bin", allowed_write_roots)
    try:
        os.replace(raw_bin, final_bin)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        atomic_copy_file(
            raw_bin,
            final_bin,
            allowed_read_roots=(stage_c_dir,),
            allowed_write_roots=allowed_write_roots,
        )
        raw_bin.unlink(missing_ok=True)
    manifest["bin_file"] = final_bin.name
    manifest["ple_arm_cli"] = ple_arm
    atomic_write_json(final_json, manifest, allowed_write_roots=allowed_write_roots)

    v = parse_and_verify_q4ples1_bin(
        final_bin,
        expected_head_dim=capture.PLE_ROW_DIM,
        expected_code_bits=int(sp["code_bits"]),
        expected_total_rows=int(manifest["total_rows"]),
        spotcheck_rows=32,
        head_vocab_sizes=manifest.get("head_vocab_sizes"),
        allowed_read_roots=(out_dir,),
    )
    rec = {
        "stage": "C",
        "resumed": False,
        "ple_arm": ple_arm,
        "ple_canon_arm": canon_arm,
        "max_shards": max_shards,
        "manifest": manifest,
        "verified": v,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(done_mk, rec, allowed_write_roots=allowed_write_roots)
    atomic_write_json(
        resume_bind_p,
        {
            "codec_sig": stage_c_codec_sig,
            "bf16_sig": bf16_sig,
            "infra_dir_set": infra_dir is not None,
            "infra_eval_sig": infra_eval_sig,
            "eval_exclusion_files": eval_exclusion_files,
            "bin_sha256": file_sha256(final_bin),
            "json_sha256": file_sha256(final_json),
            "done_sha256": file_sha256(done_mk),
        },
        allowed_write_roots=allowed_write_roots,
    )
    return rec
