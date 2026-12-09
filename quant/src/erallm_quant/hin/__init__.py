"""In-process cold-expert input Hessian L_in slot (`w64_pbunion_cold` ref+fast and `loost_cold`)."""

from __future__ import annotations

from .loost import (
    _L_and_T_from_chol as _L_and_T_from_chol,
)
from .loost import (
    _safe_cholesky_batch as _safe_cholesky_batch,
)
from .loost import (
    build_input_ldl,
    compute_loost_L,
    exact_block_loo_from_rotated,
    prepare_loost_expert_data,
    router_w_tok,
    solve_simplex_qp,
    stratified_subsample_indices,
)
from .w64_fast import (
    _QP_CPP as _QP_CPP,
)
from .w64_fast import (
    _load_qp_ext as _load_qp_ext,
)
from .w64_fast import (
    _prep_qp as _prep_qp,
)
from .w64_fast import (
    _project_simplex_batch_np as _project_simplex_batch_np,
)
from .w64_fast import (
    _simplex_qp_batch_np as _simplex_qp_batch_np,
)
from .w64_fast import (
    _woodbury_from_U as _woodbury_from_U,
)
from .w64_fast import (
    _woodbury_from_U_batched as _woodbury_from_U_batched,
)
from .w64_fast import (
    compute_w64_pbunion_L_fast,
    solve_simplex_qp_batch,
)
from .w64_ref import (
    LOOST_BLOCK_B,
    LOOST_DAMP,
    LOOST_MAX_TOK,
    LOOST_TAUS,
    W64_DEFAULT_TAUS,
    W64_FALLBACK_COUNT,
    W64_FAST_TAUS,
    W64_LEV_MIN,
    W64_TAU_TIE_REL,
    HinFactor,
    compute_w64_pbunion_L_torch,
    subsample_w64_windows,
    woodbury_eig_clamped_solve,
)
from .w64_ref import (
    _group_woodbury_loo_residuals_torch as _group_woodbury_loo_residuals_torch,
)
from .w64_ref import (
    _project_simplex_np as _project_simplex_np,
)
from .w64_ref import (
    _solve_simplex_qp_np as _solve_simplex_qp_np,
)

__all__ = [
    "LOOST_BLOCK_B",
    "LOOST_DAMP",
    "LOOST_MAX_TOK",
    "LOOST_TAUS",
    "W64_DEFAULT_TAUS",
    "W64_FALLBACK_COUNT",
    "W64_FAST_TAUS",
    "W64_LEV_MIN",
    "W64_TAU_TIE_REL",
    "HinFactor",
    "build_input_ldl",
    "compute_loost_L",
    "compute_w64_pbunion_L_fast",
    "compute_w64_pbunion_L_torch",
    "exact_block_loo_from_rotated",
    "prepare_loost_expert_data",
    "router_w_tok",
    "solve_simplex_qp",
    "solve_simplex_qp_batch",
    "stratified_subsample_indices",
    "subsample_w64_windows",
    "woodbury_eig_clamped_solve",
]
