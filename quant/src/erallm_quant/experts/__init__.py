"""In-process Wave-3 per-layer expert quantizer, codes packer/decoder, Stage A packer, and 0-ULP checksum verifier."""

from __future__ import annotations

from .comp_pack import (
    CK_MOD,
    accumulate_comp_grams_dn,
    accumulate_comp_grams_gu,
    compensation_alpha,
    compute_compensated_target_from_grams,
    decode_wave1_codes_to_u16,
    expert_checksums,
    pack_layer_codes_dict_q4,
    pack_stage_a_experts,
    quantize_layer_experts,
    run_quant_experts,
    run_quant_experts_inprocess,
)
from .wave3 import quantize_layer_experts_wave3
from .wave3_helpers import (
    _build_fisher_priors as _build_fisher_priors,
)
from .wave3_helpers import (
    _compute_emp_and_prior_dn as _compute_emp_and_prior_dn,
)
from .wave3_helpers import (
    _compute_emp_gram_gu as _compute_emp_gram_gu,
)
from .wave3_helpers import (
    _fast_polish_batch as _fast_polish_batch,
)
from .wave3_helpers import (
    _quantize_projection_rates as _quantize_projection_rates,
)
from .wave3_helpers import (
    _select_output_ldl_batch as _select_output_ldl_batch,
)

__all__ = [
    "CK_MOD",
    "accumulate_comp_grams_dn",
    "accumulate_comp_grams_gu",
    "compensation_alpha",
    "compute_compensated_target_from_grams",
    "decode_wave1_codes_to_u16",
    "expert_checksums",
    "pack_layer_codes_dict_q4",
    "pack_stage_a_experts",
    "quantize_layer_experts",
    "quantize_layer_experts_wave3",
    "run_quant_experts",
    "run_quant_experts_inprocess",
]
