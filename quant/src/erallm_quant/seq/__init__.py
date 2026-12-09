"""In-process single-pass sequential quantized-path forward (`mm_q`) and exported checkpoint decoders."""

from __future__ import annotations

from .decoders import (
    StqTorchDecodeCache,
    decode_stq_u16_batch_bf16_u16_torch,
    decode_stq_u16_matrix_bf16_u16_cpu,
    decode_stq_u16_matrix_f64_cpu,
    decode_trellis_states_np,
    decode_wave1_codes_layer_to_device,
    dequant_affine_to_bf16_u16_chunked,
    dequant_affine_to_f32,
    dequant_exported_dense_or_affine,
    load_exported_layer_host,
    load_stage_b_override_layer_host,
    load_wave1_groups_sorted,
    validate_stage_b_override_complete,
    words_u32_to_trellis_u16,
)
from .decoders import (
    _had_cols_np as _had_cols_np,
)
from .decoders import (
    _had_rows_np as _had_rows_np,
)
from .decoders import (
    _infer_affine_gs_bits as _infer_affine_gs_bits,
)
from .ple_table import (
    PLE_BIN_HEADER_BYTES,
    PLE_BIN_HEADER_FMT,
    PLE_BIN_MAGIC,
    PLE_BIN_VERSION,
    PLE_CODES_BASE_OFFSET,
    PLE_HEAD_DIM,
    PLE_HEAD_OFFSETS,
    PLE_HEAD_VOCAB_SIZES,
    PLE_N_HEADS,
    PLE_SHARED_META_BYTES,
    Q4Ples1Table,
    build_trellis_w15_lut_f32,
    decode_fp8_mean_vec,
    decode_q4ples1_rows,
    dequant_log_uniform_scale_8b,
    fp8_e4m3fn_u8_to_f32_np,
    make_fresh,
    trellis_w15_pair_for_bpp,
    unpack_bytes_to_states,
    unpack_ple_bin_header,
)
from .state import (
    SeqQuantState,
    capture_and_advance_layer,
    create_exclusive_memmap,
    init_seq_state,
)
from .state import (
    _file_stat_sig as _file_stat_sig,
)
from .state import (
    _sha256_file as _sha256_file,
)

__all__ = [
    "PLE_BIN_HEADER_BYTES",
    "PLE_BIN_HEADER_FMT",
    "PLE_BIN_MAGIC",
    "PLE_BIN_VERSION",
    "PLE_CODES_BASE_OFFSET",
    "PLE_HEAD_DIM",
    "PLE_HEAD_OFFSETS",
    "PLE_HEAD_VOCAB_SIZES",
    "PLE_N_HEADS",
    "PLE_SHARED_META_BYTES",
    "Q4Ples1Table",
    "SeqQuantState",
    "StqTorchDecodeCache",
    "build_trellis_w15_lut_f32",
    "capture_and_advance_layer",
    "create_exclusive_memmap",
    "decode_fp8_mean_vec",
    "decode_q4ples1_rows",
    "decode_stq_u16_batch_bf16_u16_torch",
    "decode_stq_u16_matrix_bf16_u16_cpu",
    "decode_stq_u16_matrix_f64_cpu",
    "decode_trellis_states_np",
    "decode_wave1_codes_layer_to_device",
    "dequant_affine_to_bf16_u16_chunked",
    "dequant_affine_to_f32",
    "dequant_exported_dense_or_affine",
    "dequant_log_uniform_scale_8b",
    "fp8_e4m3fn_u8_to_f32_np",
    "init_seq_state",
    "load_exported_layer_host",
    "load_stage_b_override_layer_host",
    "load_wave1_groups_sorted",
    "make_fresh",
    "trellis_w15_pair_for_bpp",
    "unpack_bytes_to_states",
    "unpack_ple_bin_header",
    "validate_stage_b_override_complete",
    "words_u32_to_trellis_u16",
]
