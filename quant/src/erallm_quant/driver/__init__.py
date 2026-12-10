"""In-process quantization drivers for experts, repack, Stage B, and full export."""

from __future__ import annotations

from .env_lock import (
    _STATE_MMAP_THRESHOLD_BYTES,
    EXIT_LOCK_BUSY,
    VRAM_ADMISSION_MAX_USED_MIB,
    LockBusyError,
    VramBusyError,
    VramQueryError,
    _atomic_savez,
    _atomic_write_json,
    _compute_bf16_content_sig,
    _compute_bf16_source_sig,
    _file_stat_sig,
    _resolve_nvml_device_spec,
    _scoped_inproc_env,
    _sha256_file,
    acquire_site_lock,
    check_vram_admission,
    query_gpu_vram_used_mib,
    query_nvml_device_count,
)
from .experts_run import run_experts
from .experts_stage import (
    _build_allocation_specs,
    _load_cross_layer_stage,
    _normalize_layers_arg,
    _pack_verify_save_wave3_layer,
    _save_cross_layer_stage,
)
from .repack import (
    _UNSET,
    _npz_member_shape,
    _pool_npz_path,
    load_pool_layer_for_choices,
    pool_missing_for_choices,
    pool_npz_preflight,
    run_repack,
)
from .stage_b_export import run_export, run_stage_b

__all__ = [
    "EXIT_LOCK_BUSY",
    "VRAM_ADMISSION_MAX_USED_MIB",
    "_STATE_MMAP_THRESHOLD_BYTES",
    "_UNSET",
    "LockBusyError",
    "VramBusyError",
    "VramQueryError",
    "_atomic_savez",
    "_atomic_write_json",
    "_build_allocation_specs",
    "_compute_bf16_content_sig",
    "_compute_bf16_source_sig",
    "_file_stat_sig",
    "_load_cross_layer_stage",
    "_normalize_layers_arg",
    "_npz_member_shape",
    "_pack_verify_save_wave3_layer",
    "_pool_npz_path",
    "_resolve_nvml_device_spec",
    "_save_cross_layer_stage",
    "_scoped_inproc_env",
    "_sha256_file",
    "acquire_site_lock",
    "check_vram_admission",
    "load_pool_layer_for_choices",
    "pool_missing_for_choices",
    "pool_npz_preflight",
    "query_gpu_vram_used_mib",
    "query_nvml_device_count",
    "run_experts",
    "run_export",
    "run_repack",
    "run_stage_b",
]
