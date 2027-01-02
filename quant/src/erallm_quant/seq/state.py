"""Sequential quantized-path forward state (`SeqQuantState`, `init_seq_state`, `capture_and_advance_layer`)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from erallm_format import (
    CODEC_AFFINE,
    open_checkpoint,
    validate_safe_relative_file,
)
from erallm_quant import capture, hessian
from erallm_quant._deps import require_torch
from erallm_quant.config import (
    check_not_tmp,
    check_read_path,
    check_write_path_strict,
    validate_safe_component,
)

from .decoders import (
    StqTorchDecodeCache,
    decode_wave1_codes_layer_to_device,
    dequant_exported_dense_or_affine,
    load_exported_layer_host,
    load_stage_b_override_layer_host,
)
from .ple_table import Q4Ples1Table


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _file_stat_sig(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def resolve_norm_delta(norm_convention: Any) -> bool:
    """Resolve RMSNorm `+1.0` offset flag from `norm_convention` (absent/plus_one_bf16 -> False, zero_centred -> True)."""
    if norm_convention is None or norm_convention == "plus_one_bf16":
        return False
    if norm_convention == "zero_centred":
        return True
    raise ValueError(
        f"unsupported norm_convention={norm_convention!r} (expected 'plus_one_bf16' or 'zero_centred')"
    )


def resolve_override_norm_delta(
    ov_dir: Path, n_layers: int, *, default_delta: bool = False
) -> bool:
    """Resolve consistent RMSNorm `delta` from Stage B override `done_L*.json` markers (fail closed on mix)."""
    seen: set[bool] = set()
    for l_idx in range(int(n_layers)):
        mk = ov_dir / f"done_L{l_idx:02d}.json"
        if mk.is_file():
            obj = json.loads(mk.read_text(encoding="utf-8"))
            if not isinstance(obj, dict):
                raise ValueError(f"invalid Stage B marker JSON object: {mk}")
            seen.add(resolve_norm_delta(obj.get("norm_convention")))
    if not seen:
        return bool(default_delta)
    if len(seen) > 1:
        raise ValueError(
            f"override_stage_b_dir {ov_dir} mixes plus_one_bf16 and zero_centred layer markers"
        )
    return next(iter(seen))


@dataclass
class SeqQuantState:
    h_q: Any
    ple_q: Any | None
    upstream_sig: str
    base_sig: str
    q_cfg: dict[str, Any]
    q_quant: dict[str, Any]
    q_reader: capture.ShardedSafetensorsReader | None = None
    norm_delta: bool = False

    def close(self) -> None:
        if self.q_reader is not None:
            self.q_reader.close()
            self.q_reader = None


def create_exclusive_memmap(
    mmap_dir: Path,
    filename: str,
    *,
    dtype: Any,
    shape: tuple[int, ...],
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> np.memmap:
    """Create a fresh backing file with O_CREAT|O_EXCL|O_NOFOLLOW (mode 0o600) and map it via numpy.memmap."""
    validate_safe_component(filename, "mmap_filename")
    if Path(mmap_dir).is_symlink():
        raise ValueError(f"mmap_dir must not be a symlink: {str(mmap_dir)!r}")
    target = check_write_path_strict(
        Path(mmap_dir) / filename,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name=f"mmap file {filename}",
    )
    nbytes = int(np.dtype(dtype).itemsize) * math.prod(int(d) for d in shape)
    open_flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(target), open_flags, 0o600)
    try:
        os.ftruncate(fd, nbytes)
        with os.fdopen(fd, "r+b") as fh:
            fd = -1
            return np.memmap(fh, dtype=dtype, mode="r+", shape=shape)
    except BaseException:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            target.unlink(missing_ok=True)
        raise


def init_seq_state(
    base_ckpt: str | Path,
    seqs: np.ndarray,
    *,
    override_stage_b_dir: str | Path | None = None,
    torch_mod: Any = None,
    device: Any = None,
    stq_cache: StqTorchDecodeCache | None = None,
    mmap_dir: Path | None = None,
    use_state_mmap: bool = False,
    allowed_read_roots: Iterable[str | Path] = (),
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> SeqQuantState:
    """Initialize quantized hidden state `h_q`, quantized PLE `ple_q`, and base digest."""
    if torch_mod is None:
        torch_mod = require_torch()
    dev = device if device is not None else torch_mod.device("cpu")
    hessian._check_cuda_tf32_off(dev)
    roots = tuple(allowed_read_roots)
    base_p = check_read_path(check_not_tmp(base_ckpt), roots, "base_ckpt")
    base_roots = roots or (base_p,)
    manifest_p = check_read_path(base_p / "manifest.json", base_roots, "base_ckpt/manifest.json")
    manifest = open_checkpoint(base_p)
    capture.validate_required_topology_keys(
        manifest.architecture.topology,
        require_ple_eos_key="ple_eos_token_id",
        context="manifest.architecture.topology",
    )
    q_cfg: dict[str, Any] = dict(manifest.architecture.topology)
    q_cfg["num_hidden_layers"] = int(manifest.architecture.num_layers)
    q_cfg["hidden_size"] = int(manifest.architecture.hidden_size)
    has_ple = bool(q_cfg.get("ple_layer_ids"))
    ple_eos_id: int | None = None
    if has_ple or "ple_eos_token_id" in manifest.architecture.topology:
        if "ple_eos_token_id" not in manifest.architecture.topology:
            raise ValueError(
                "manifest architecture.topology['ple_eos_token_id'] must be strict u32 int, got None"
            )
        ple_eos_id = capture.resolve_ple_eos_token_id(manifest.architecture.topology, required=True)
        assert ple_eos_id is not None
        q_cfg["ple_eos_token_id"] = ple_eos_id
    ple_aux = manifest.aux_containers.get("ple")
    ple_bin_p: Path | None = None
    if has_ple:
        if ple_aux is None:
            raise ValueError(
                f"manifest missing required 'ple' aux_container for PLE checkpoint: {base_p}"
            )
        if ple_aux.sha256 is None:
            raise ValueError(
                f"manifest aux_containers['ple'] missing required sha256 digest: {base_p}"
            )
        ple_safe = validate_safe_relative_file(base_p, ple_aux.file, "aux_containers['ple'].file")
        ple_bin_p = check_read_path(ple_safe, base_roots, f"base_ckpt/{ple_aux.file}")
    elif ple_aux is not None:
        ple_safe = validate_safe_relative_file(base_p, ple_aux.file, "aux_containers['ple'].file")
        ple_bin_p = check_read_path(ple_safe, base_roots, f"base_ckpt/{ple_aux.file}")
    q_quant: dict[str, Any] = {"group_size": 64, "bits": 8, "mode": "affine"}
    shard_set: set[str] = set()
    for tname, tspec in manifest.tensors.items():
        if tspec.shard is not None:
            shard_set.add(tspec.shard)
        if tspec.groups is not None:
            for grp in tspec.groups:
                shard_set.add(grp.shard)
        if tspec.codec == CODEC_AFFINE and tspec.bits is not None and tspec.group_size is not None:
            q_quant[tname] = {
                "bits": int(tspec.bits),
                "group_size": int(tspec.group_size),
                "mode": "affine",
            }
    shard_names = sorted(shard_set)
    n_cal_seq, n_cal_len = int(seqs.shape[0]), int(seqs.shape[1])
    hc = int(q_cfg["hc_count"])
    d_hid = int(q_cfg["hidden_size"])

    ov_dir: Path | None = None
    base_delta = resolve_norm_delta(manifest.architecture.topology.get("norm_convention"))
    norm_delta = base_delta
    if override_stage_b_dir is not None:
        ov_dir = check_read_path(check_not_tmp(override_stage_b_dir), roots, "override_stage_b_dir")
        norm_delta = resolve_override_norm_delta(
            ov_dir, int(q_cfg["num_hidden_layers"]), default_delta=base_delta
        )

    q_reader = capture.ShardedSafetensorsReader.from_files(
        [base_p / s for s in shard_names], allowed_read_roots=base_roots
    )
    try:
        emb_reader: capture.ShardedSafetensorsReader = q_reader
        emb_close = False
        if ov_dir is not None:
            ov_roots = roots or (ov_dir,)
            emb_reader = capture.ShardedSafetensorsReader.from_single_file(
                ov_dir / "root.safetensors", allowed_read_roots=ov_roots
            )
            emb_close = True
        try:
            emb_q = dequant_exported_dense_or_affine(
                emb_reader,
                "language_model.model.embed_tokens",
                q_quant,
                torch_mod=torch_mod,
                device=dev,
                stq_cache=stq_cache,
                col_chunk=8192,
            )
        finally:
            if emb_close:
                emb_reader.close()

        if use_state_mmap and mmap_dir is not None:
            h_q: Any = create_exclusive_memmap(
                mmap_dir,
                "h_q.mmap",
                dtype=np.uint16,
                shape=(n_cal_seq, n_cal_len, hc * d_hid),
                candidate_root=candidate_root,
                allowed_write_roots=allowed_write_roots,
                forbidden_roots=forbidden_roots,
            )
        else:
            h_q = np.empty((n_cal_seq, n_cal_len, hc * d_hid), dtype=np.uint16)
        for c0 in range(0, n_cal_seq, 64):
            c1 = min(c0 + 64, n_cal_seq)
            h_q[c0:c1] = np.tile(emb_q[seqs[c0:c1]], (1, 1, hc))
        if use_state_mmap:
            h_q.flush()
        del emb_q

        ple_q_u16: Any = None
        if has_ple:
            assert ple_bin_p is not None and ple_eos_id is not None
            ple_c = capture.derive_ple_constants(
                vocab_size=int(q_cfg["vocab_size"]),
                ngram_size=int(q_cfg["ngram_size"]),
                heads_per_ngram=int(q_cfg["heads_per_ngram"]),
                ngram_vocab_size_base=int(q_cfg["ngram_vocab_size_base"]),
                make_divisible_by=int(q_cfg["make_ngram_vocab_size_divisible_by"]),
                split_ngram_parts=int(q_cfg["split_ngram_parts"]),
                seed=int(q_cfg.get("seed", capture.PLE_SEED)),
            )
            ple_tbl_q = Q4Ples1Table(
                ple_bin_p,
                torch_mod=torch_mod,
                head_sizes=ple_c["ngram_heads_vocab_sizes"].tolist(),
                head_offsets=ple_c["ngram_heads_offsets"].tolist(),
                allowed_read_roots=base_roots,
            )
            try:
                ple_n_heads = len(ple_c["ngram_heads_offsets"])
                ple_row_dim = int(q_cfg["ple_embed_dim"]) // ple_n_heads
                if use_state_mmap and mmap_dir is not None:
                    ple_q_u16 = create_exclusive_memmap(
                        mmap_dir,
                        "ple_q.mmap",
                        dtype=np.uint16,
                        shape=(n_cal_seq, n_cal_len, int(q_cfg["ple_embed_dim"])),
                        candidate_root=candidate_root,
                        allowed_write_roots=allowed_write_roots,
                        forbidden_roots=forbidden_roots,
                    )
                else:
                    ple_q_u16 = np.empty(
                        (n_cal_seq, n_cal_len, int(q_cfg["ple_embed_dim"])), dtype=np.uint16
                    )
                for c0 in range(0, n_cal_seq, 128):
                    c1 = min(c0 + 128, n_cal_seq)
                    sub_s = seqs[c0:c1]
                    r_idx_p = capture.compute_ple_row_indices(
                        sub_s,
                        ple_c["layer_multipliers"],
                        ple_c["ngram_heads_vocab_sizes"],
                        ple_c["ngram_heads_offsets"],
                        eos_token_id=ple_eos_id,
                        ngram_size=int(q_cfg["ngram_size"]),
                        heads_per_ngram=int(q_cfg["heads_per_ngram"]),
                    )
                    for hj in range(ple_n_heads):
                        loc = (r_idx_p[:, :, hj] - int(ple_c["ngram_heads_offsets"][hj])).reshape(
                            -1
                        )
                        ple_q_u16[c0:c1, :, hj * ple_row_dim : (hj + 1) * ple_row_dim] = (
                            ple_tbl_q.lookup_head(hj, loc).reshape(
                                sub_s.shape[0], sub_s.shape[1], ple_row_dim
                            )
                        )
                    del r_idx_p
                if use_state_mmap:
                    ple_q_u16.flush()
            finally:
                ple_tbl_q.close()

        ple_sha = (
            ple_aux.sha256
            if (ple_aux is not None and ple_aux.sha256 is not None)
            else (_sha256_file(ple_bin_p) if ple_bin_p is not None else None)
        )
        sb_parts = [
            f"manifest={_sha256_file(manifest_p)[:16]}",
            f"ple={ple_sha[:16]}" if ple_sha is not None else "ple=none",
        ]
        if ov_dir is not None:
            sb_parts.append(f"sb_root={_sha256_file(ov_dir / 'root.safetensors')[:16]}")
        else:
            for sf_name in shard_names:
                sf_b = base_p / sf_name
                if sf_b.is_file():
                    sb_parts.append(f"base_shard={_file_stat_sig(sf_b)}")
        if norm_delta:
            sb_parts.append("norm_delta=1")
        base_sig = hashlib.sha256("|".join(sb_parts).encode("utf-8")).hexdigest()[:20]
    except BaseException:
        q_reader.close()
        raise

    return SeqQuantState(
        h_q=h_q,
        ple_q=ple_q_u16,
        upstream_sig="root",
        base_sig=base_sig,
        q_cfg=q_cfg,
        q_quant=q_quant,
        q_reader=q_reader,
        norm_delta=norm_delta,
    )


def capture_and_advance_layer(
    state: SeqQuantState,
    layer_idx: int,
    codes_path: str | Path | None,
    *,
    w_rtr_bf16_dev: Any,
    model_cfg: dict[str, Any],
    override_stage_b_dir: str | Path | None = None,
    torch_mod: Any = None,
    device: Any = None,
    stq_cache: StqTorchDecodeCache | None = None,
    mb: int = 4,
    use_triton: bool = True,
    capture_moe: bool = True,
    advance_hidden: bool = False,
    replace_experts: bool = False,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[capture.LayerMoeInputs | None, dict[str, Any]]:
    """Load quantized layer `layer_idx` (with optional Stage B dense override), optionally capture `mm_q` using
    the separately saved BF16 router `w_rtr_bf16_dev`, and optionally advance `state.h_q` in-place using `codes_path`.

    Set `replace_experts` only when the caller supplies W_gu and W_dn before propagation.
    """
    if torch_mod is None:
        torch_mod = require_torch()
    dev = device if device is not None else torch_mod.device("cpu")
    hessian._check_cuda_tf32_off(dev, w_rtr_bf16_dev)
    if state.q_reader is None:
        raise RuntimeError("SeqQuantState.q_reader is closed")

    q_hlw = load_exported_layer_host(
        state.q_reader,
        layer_idx,
        state.q_cfg,
        state.q_quant,
        torch_mod=torch_mod,
        device=dev,
        stq_cache=stq_cache,
        col_chunk=8192,
        load_experts=advance_hidden or not replace_experts,
    )
    sb_l_sha: str | None = None
    if override_stage_b_dir is not None:
        ov_p = Path(override_stage_b_dir) / f"dense_L{int(layer_idx):02d}.safetensors"
        ov_real = check_read_path(
            ov_p, allowed_read_roots, f"dense_L{int(layer_idx):02d}.safetensors"
        )
        if advance_hidden:
            sb_l_sha = _sha256_file(ov_real)[:16]
        q_hlw = load_stage_b_override_layer_host(
            ov_real,
            q_hlw,
            layer_idx,
            state.q_cfg,
            state.q_quant,
            torch_mod,
            dev,
            stq_cache,
            col_chunk=8192,
            allowed_read_roots=allowed_read_roots,
        )
    q_lw_dev = capture.host_layer_to_device(q_hlw, torch_mod, dev)
    del q_hlw

    ple_ids = state.q_cfg.get("ple_layer_ids", [])
    ple_l_idx = (int(ple_ids[0]) - 1) if ple_ids else -1
    p_q = state.ple_q if int(layer_idx) == ple_l_idx else None

    moe_in: capture.LayerMoeInputs | None = None
    if capture_moe:
        moe_in, _ = capture.capture_layer_moe_inputs(
            int(layer_idx),
            state.h_q,
            p_q,
            q_lw_dev,
            state.q_cfg,
            torch_mod,
            dev,
            mb=mb,
            delta=state.norm_delta,
            use_triton=use_triton,
            advance_hidden=False,
            capture_router=w_rtr_bf16_dev,
        )

    if advance_hidden:
        if codes_path is None:
            raise ValueError("capture_and_advance_layer(advance_hidden=True) requires codes_path")
        cp = Path(codes_path)
        if not cp.is_file():
            raise FileNotFoundError(
                f"Sequential h_q propagation through L{int(layer_idx):02d} needs codes: {cp}"
            )
        state.upstream_sig = hashlib.sha256(
            f"{state.upstream_sig}:{sb_l_sha}:{_sha256_file(cp)}".encode()
        ).hexdigest()[:20]
        W_gu_q, W_dn_q = decode_wave1_codes_layer_to_device(
            cp, model_cfg, torch_mod, dev, stq_cache=stq_cache
        )
        q_lw_dev["W_gu"] = W_gu_q
        q_lw_dev["W_dn"] = W_dn_q
        q_lw_dev["w_rtr"] = w_rtr_bf16_dev
        state.h_q = capture.propagate_layer_u16(
            int(layer_idx),
            state.h_q,
            p_q,
            q_lw_dev,
            state.q_cfg,
            torch_mod,
            dev,
            mb=mb,
            delta=state.norm_delta,
            use_triton=use_triton,
            in_place=True,
        )
        del W_gu_q, W_dn_q

    return moe_in, q_lw_dev
