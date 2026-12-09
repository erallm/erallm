"""GPU-gated 2-layer bitwise parity harness (runs only when ERALLM_RUN_GPU_PARITY=1 on a GPU host).

Reference contracts (selected via optional `ERALLM_PARITY_REF_MODE`, default `single`):
  - Default (`ERALLM_PARITY_REF_MODE` unset or `single`): single-pass inline orig config
    (`grid_5pair_gu4to5_dn4to6`, `sequential_quant_path=True`) vs a reference arm
    (`codes_L{00,01}.npz` and `mckp_costs_L{00,01}.npz`). Requires `ERALLM_PARITY_CONFIG`,
    `ERALLM_PARITY_REF_ARM`, `ERALLM_PARITY_OUT_DIR`, `ERALLM_QUANT_SITE`.
  - Pass-1 preset modes (`ERALLM_PARITY_REF_MODE=4.2bpw_pass1`, `3.3bpw_pass1`, or
    `v2_pass1` for both): runs `presets/4.2bpw.json` (`grid_9pair_gu3to5_dn4to6`, 3072u,
    sequential path) and/or `presets/3.3bpw.json` (`grid_9pair_gu2to4_dn2to4`, 2384u,
    BF16 path) with `stop_after="pass1"` on layers 0,1 and compares bitwise against
    site-derived reference arms (`research_root/reference_arms/...`).

Acceptance protocol:
  1. Check GPU availability via NVML device count (zero CUDA initialization before `run_experts`
     acquires the site flock and runs NVML VRAM admission). Fail (never skip) under
     `ERALLM_RUN_GPU_PARITY=1` on any missing prerequisite or invalid mode/config.
  2. Require matching reference config and a fresh empty candidate dir under
     `cfg.launch.candidate_root` with zero overlap with the reference arm, then invoke
     `erallm_quant.driver.run_experts` directly (never `cli.main`).
  3. Assert post-Gate-0 in-process accelerated GPU backend execution (`cuda_viterbi`, `cuda_fwht`,
     `triton_gdn`, `simplex_qp`) via kernel-loader counters, live instrumentation, and run report.
  4. Validate exact production schemas on both candidate and reference for all 4 required outputs
     (`codes_L{00,01}.npz` and `mckp_costs_L{00,01}.npz`), then compare bitwise.
"""

from __future__ import annotations

import contextlib
import gc
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_quant import capture, driver, hessian, hin, kernels, trellis
from erallm_quant._deps import try_import_torch
from erallm_quant.capture import forward as capture_forward
from erallm_quant.config import (
    PRESETS_DIR,
    PROD_MAX_GROUPS,
    RecipeConfig,
    check_read_path,
    check_write_dest,
    load_config,
    load_site_profile,
    paths_overlap,
)
from erallm_quant.hin import w64_fast as hin_w64_fast
from erallm_quant.trellis import viterbi as trellis_viterbi

pytestmark = [pytest.mark.gpu, pytest.mark.torch]

PARITY_LAYERS: tuple[int, int] = (0, 1)
PARITY_LAYERS_STR = "0,1"
PARITY_REF_MODE_ENV = "ERALLM_PARITY_REF_MODE"
DEFAULT_PARITY_REF_MODE = "single"
V2_PASS1_SINGLE_MODES: tuple[str, ...] = ("4.2bpw_pass1", "3.3bpw_pass1")
V2_PASS1_MODES: tuple[str, ...] = (*V2_PASS1_SINGLE_MODES, "v2_pass1")
VALID_PARITY_REF_MODES: tuple[str, ...] = (DEFAULT_PARITY_REF_MODE, *V2_PASS1_MODES)
REQUIRED_PARITY_ENV: tuple[str, ...] = (
    "ERALLM_PARITY_CONFIG",
    "ERALLM_PARITY_REF_ARM",
    "ERALLM_PARITY_OUT_DIR",
    "ERALLM_QUANT_SITE",
)
REQUIRED_V2_PASS1_ENV: tuple[str, ...] = ("ERALLM_PARITY_OUT_DIR", "ERALLM_QUANT_SITE")
V2_PASS1_SPECS: dict[str, dict[str, Any]] = {
    "4.2bpw_pass1": {
        "config_name": "4.2bpw.json",
        "ref_arm_name": "ref_4.2bpw_pass1",
        "ref_rel_parts": ("reference_arms", "4.2bpw_pass1"),
        "expected_scope": "4.2bpw_40layer",
        "experts_pair_grid": "grid_9pair_gu3to5_dn4to6",
        "allocation_pair_grid": "grid_5pair_gu4to5_dn4to6",
        "units_per_layer": 3072,
        "sequential_quant_path": True,
        "sub_out": "4.2bpw",
    },
    "3.3bpw_pass1": {
        "config_name": "3.3bpw.json",
        "ref_arm_name": "ref_3.3bpw_pass1",
        "ref_rel_parts": ("reference_arms", "3.3bpw_pass1"),
        "expected_scope": "3.3bpw_40layer",
        "experts_pair_grid": "grid_9pair_gu2to4_dn2to4",
        "allocation_pair_grid": "grid_9pair_gu2to4_dn2to4",
        "units_per_layer": 2384,
        "sequential_quant_path": False,
        "sub_out": "3.3bpw",
    },
}
REQUIRED_GPU_BACKENDS: tuple[str, ...] = ("cuda_viterbi", "cuda_fwht", "triton_gdn", "simplex_qp")
EXPECTED_REPORT_ENTRIES: tuple[str, ...] = (
    "codes/codes_L00.npz",
    "mckp_costs/mckp_costs_L00.npz",
    "codes/codes_L01.npz",
    "mckp_costs/mckp_costs_L01.npz",
)
PROD_N_EXP = 256
CODES_BASE_KEYS: frozenset[str] = frozenset({"n_exp", "rate_gu", "rate_dn", "n_groups"})
COSTS_EXPECTED_KEYS: frozenset[str] = frozenset(
    {
        "e_in",
        "e_ood",
        "sig_in",
        "sig_ood",
        "pairs",
        "expert_tok_counts",
        "n_calib_tok",
    }
)


def resolve_parity_ref_mode(mode: str | None = None) -> str:
    """Resolve optional `ERALLM_PARITY_REF_MODE` (defaults to `single`)."""
    raw = os.environ.get(PARITY_REF_MODE_ENV, "") if mode is None else mode
    eff = raw.strip() if isinstance(raw, str) else str(raw)
    if not eff:
        return DEFAULT_PARITY_REF_MODE
    if eff not in VALID_PARITY_REF_MODES:
        raise ValueError(
            f"unknown {PARITY_REF_MODE_ENV}={eff!r}; expected one of {VALID_PARITY_REF_MODES}"
        )
    return eff


def resolve_v2_pass1_ref_arm(mode: str, site_path: str | Path) -> Path:
    """Derive v2 pass-1 reference arm directory from `ERALLM_QUANT_SITE` `research_root`."""
    if mode not in V2_PASS1_SPECS:
        raise ValueError(
            f"resolve_v2_pass1_ref_arm requires one of {V2_PASS1_SINGLE_MODES}, got {mode!r}"
        )
    spec = V2_PASS1_SPECS[mode]
    site_prof = load_site_profile(site_path)
    research_root = site_prof.vars_dict().get("research_root")
    if not research_root:
        raise ValueError(
            f"ERALLM_QUANT_SITE {str(site_path)!r} missing required 'research_root' variable for {mode}"
        )
    ref_p = Path(research_root).joinpath(*spec["ref_rel_parts"])
    if site_prof.allowed_read_roots:
        check_read_path(ref_p, site_prof.allowed_read_roots, f"{mode}.ref_arm")
    return ref_p


def check_gpu_parity_ready(*, mode: str | None = None) -> str:
    """Verify GPU parity prerequisites via NVML (no CUDA init); fail (never skip) on error."""
    eff_mode = resolve_parity_ref_mode(mode)
    if try_import_torch() is None:
        raise RuntimeError("ERALLM_RUN_GPU_PARITY=1 requires torch to be installed")
    try:
        gpu_count = driver.query_nvml_device_count()
    except Exception as exc:
        raise RuntimeError(
            f"ERALLM_RUN_GPU_PARITY=1 requires an available CUDA GPU via NVML (no CUDA init): {exc}"
        ) from exc
    if gpu_count < 1:
        raise RuntimeError(
            f"ERALLM_RUN_GPU_PARITY=1 requires at least 1 CUDA GPU device via NVML (found {gpu_count})"
        )
    req_env = REQUIRED_PARITY_ENV if eff_mode == DEFAULT_PARITY_REF_MODE else REQUIRED_V2_PASS1_ENV
    missing = [k for k in req_env if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            f"ERALLM_RUN_GPU_PARITY=1 ({eff_mode}) missing required env vars: {missing}"
        )
    if eff_mode == "v2_pass1":
        bad_ov = [k for k in ("ERALLM_PARITY_CONFIG", "ERALLM_PARITY_REF_ARM") if os.environ.get(k)]
        if bad_ov:
            raise ValueError(
                f"{PARITY_REF_MODE_ENV}='v2_pass1' runs both 4.2bpw and 3.3bpw presets; "
                f"unset {bad_ov} or select '4.2bpw_pass1'/'3.3bpw_pass1'"
            )
    site_p = Path(os.environ["ERALLM_QUANT_SITE"])
    if not site_p.is_file():
        raise RuntimeError(
            f"ERALLM_RUN_GPU_PARITY=1 requires existing ERALLM_QUANT_SITE file; not found: {str(site_p)!r}"
        )
    override = os.environ.get("ERALLM_PARITY_LAYERS")
    if override is not None and override != PARITY_LAYERS_STR:
        raise ValueError(
            f"2-layer parity gate fixes layers to {PARITY_LAYERS_STR!r}; got ERALLM_PARITY_LAYERS={override!r}"
        )
    return eff_mode


def validate_parity_config(cfg: RecipeConfig, *, mode: str = DEFAULT_PARITY_REF_MODE) -> None:
    """Ensure config matches the selected 2-layer GPU parity reference mode."""
    eff_mode = resolve_parity_ref_mode(mode)
    problems: list[str] = []
    if eff_mode == DEFAULT_PARITY_REF_MODE:
        if (
            cfg.allocation.mode != "inline"
            or cfg.allocation.cost.cost_mode != "orig"
            or cfg.allocation.cross_layer is not None
        ):
            problems.append(
                f"allocation(mode={cfg.allocation.mode!r}, cost_mode={cfg.allocation.cost.cost_mode!r}, "
                f"cross_layer={cfg.allocation.cross_layer is not None})"
            )
        if cfg.experts.pair_grid != "grid_5pair_gu4to5_dn4to6":
            problems.append(f"pair_grid={cfg.experts.pair_grid!r} != 'grid_5pair_gu4to5_dn4to6'")
        if not cfg.experts.sequential_quant_path:
            problems.append("sequential_quant_path must be True")
        if problems:
            raise ValueError(
                f"2-layer GPU single-mode parity incompatible config: {'; '.join(problems)}"
            )
        return

    if eff_mode not in V2_PASS1_SPECS:
        raise ValueError(f"validate_parity_config expects a single-arm mode, got {eff_mode!r}")
    spec = V2_PASS1_SPECS[eff_mode]
    if cfg.parity_scope != spec["expected_scope"]:
        problems.append(f"parity_scope={cfg.parity_scope!r} != {spec['expected_scope']!r}")
    if cfg.allocation.mode != "inline" or cfg.allocation.cross_layer is None:
        problems.append(
            f"allocation(mode={cfg.allocation.mode!r}, cross_layer={cfg.allocation.cross_layer is not None})"
        )
    if cfg.experts.pair_grid != spec["experts_pair_grid"]:
        problems.append(
            f"experts.pair_grid={cfg.experts.pair_grid!r} != {spec['experts_pair_grid']!r}"
        )
    if cfg.effective_allocation_pair_grid() != spec["allocation_pair_grid"]:
        problems.append(
            f"allocation.pair_grid={cfg.effective_allocation_pair_grid()!r} != {spec['allocation_pair_grid']!r}"
        )
    if cfg.experts.units_per_layer != spec["units_per_layer"]:
        problems.append(
            f"experts.units_per_layer={cfg.experts.units_per_layer!r} != {spec['units_per_layer']!r}"
        )
    if bool(cfg.experts.sequential_quant_path) is not bool(spec["sequential_quant_path"]):
        problems.append(
            f"sequential_quant_path={cfg.experts.sequential_quant_path!r} != {spec['sequential_quant_path']!r}"
        )
    if problems:
        raise ValueError(
            f"2-layer GPU pass-1 parity reference ({eff_mode}) is {spec['config_name']} vs "
            f"{spec['ref_arm_name']}; incompatible config: {'; '.join(problems)}"
        )


def validate_parity_dirs(
    out_dir: str | Path,
    ref_arm: str | Path,
    cfg: RecipeConfig,
    *,
    mode: str = DEFAULT_PARITY_REF_MODE,
) -> tuple[Path, Path]:
    """Verify reference config and a fresh empty candidate out_dir with zero overlap against ref_arm."""
    validate_parity_config(cfg, mode=mode)
    raw_out = Path(out_dir).expanduser()
    if raw_out.is_symlink():
        raise ValueError(f"candidate out_dir must not be a symlink: {str(raw_out)!r}")
    out_p = check_write_dest(
        raw_out,
        cfg.launch.candidate_root,
        forbidden_roots=cfg.forbidden_write_roots(),
        allowed_write_roots=cfg.site_allowed_write_roots,
    )
    ref_p = Path(ref_arm).expanduser().resolve(strict=False)
    if paths_overlap(out_p, ref_p) or paths_overlap(out_p / "arms" / cfg.name, ref_p):
        raise ValueError(f"candidate out_dir {str(out_p)!r} overlaps ref arm {str(ref_p)!r}")
    if out_p.exists():
        if not out_p.is_dir():
            raise ValueError(f"candidate out_dir exists and is not a directory: {str(out_p)!r}")
        if any(out_p.iterdir()):
            raise ValueError(f"candidate out_dir must be fresh and empty: {str(out_p)!r}")
    missing_ref = [rel for rel in EXPECTED_REPORT_ENTRIES if not (ref_p / rel).is_file()]
    if missing_ref:
        raise FileNotFoundError(
            f"ref arm {str(ref_p)!r} missing expected 2-layer parity files: {missing_ref}"
        )
    return out_p, ref_p


def validate_codes_npz(z: Any, side: str) -> list[str]:
    """Validate `codes_L{l:02d}.npz` archive schema."""
    errs: list[str] = []
    keys = set(z.files)
    missing_base = sorted(CODES_BASE_KEYS - keys)
    if missing_base:
        return [f"{side} codes schema missing base keys: {missing_base}"]
    n_exp_arr, ng_arr = np.asarray(z["n_exp"]), np.asarray(z["n_groups"])
    if n_exp_arr.ndim != 0 or int(n_exp_arr) != PROD_N_EXP:
        errs.append(f"{side} codes invalid n_exp: shape={n_exp_arr.shape} val={n_exp_arr!r}")
    if ng_arr.ndim != 0 or not (1 <= int(ng_arr) <= PROD_MAX_GROUPS):
        errs.append(f"{side} codes invalid n_groups: shape={ng_arr.shape} val={ng_arr!r}")
        return errs
    ng = int(ng_arr)
    for k in ("rate_gu", "rate_dn"):
        if np.asarray(z[k]).shape != (PROD_N_EXP,):
            errs.append(f"{side} codes {k} shape {np.asarray(z[k]).shape} != ({PROD_N_EXP},)")
    expected = set(CODES_BASE_KEYS)
    for gi in range(ng):
        expected.update((f"g{gi}__experts", f"g{gi}__k_gu", f"g{gi}__k_d"))
        for nm in ("g", "u", "d"):
            expected.update((f"g{gi}__{nm}_words", f"g{gi}__{nm}_suh", f"g{gi}__{nm}_svh"))
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing:
        errs.append(f"{side} codes schema missing keys: {missing}")
    if extra:
        errs.append(f"{side} codes schema unexpected keys: {extra}")
    if missing:
        return errs
    seen: list[np.ndarray] = []
    for gi in range(ng):
        exs = np.asarray(z[f"g{gi}__experts"])
        if exs.ndim != 1 or exs.size == 0:
            errs.append(f"{side} codes g{gi}__experts invalid shape {exs.shape}")
            continue
        seen.append(exs.astype(np.int64))
        for k_field in (f"g{gi}__k_gu", f"g{gi}__k_d"):
            if np.asarray(z[k_field]).ndim != 0:
                errs.append(f"{side} codes {k_field} must be scalar")
        for nm in ("g", "u", "d"):
            for suf in ("words", "suh", "svh"):
                arr = np.asarray(z[f"g{gi}__{nm}_{suf}"])
                if arr.ndim < 1 or arr.shape[0] != exs.size:
                    errs.append(f"{side} codes g{gi}__{nm}_{suf} axis0 {arr.shape} != {exs.size}")
    if seen:
        all_exs = np.concatenate(seen)
        if all_exs.size != PROD_N_EXP or not np.array_equal(
            np.sort(all_exs), np.arange(PROD_N_EXP, dtype=np.int64)
        ):
            errs.append(f"{side} codes group experts do not partition 0..{PROD_N_EXP - 1}")
    return errs


def validate_costs_npz(z: Any, side: str) -> list[str]:
    """Validate `mckp_costs_L{l:02d}.npz` archive schema."""
    errs: list[str] = []
    keys = set(z.files)
    missing = sorted(COSTS_EXPECTED_KEYS - keys)
    extra = sorted(keys - COSTS_EXPECTED_KEYS)
    if missing:
        errs.append(f"{side} mckp_costs schema missing keys: {missing}")
    if extra:
        errs.append(f"{side} mckp_costs schema unexpected keys: {extra}")
    if missing:
        return errs
    pairs = np.asarray(z["pairs"])
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] < 1:
        errs.append(f"{side} mckp_costs invalid pairs shape {pairs.shape}")
        return errs
    n_pairs = int(pairs.shape[0])
    for k in ("e_in", "e_ood"):
        if np.asarray(z[k]).shape != (PROD_N_EXP, n_pairs):
            errs.append(
                f"{side} mckp_costs {k} shape {np.asarray(z[k]).shape} != ({PROD_N_EXP}, {n_pairs})"
            )
    if np.asarray(z["expert_tok_counts"]).shape != (PROD_N_EXP,):
        errs.append(f"{side} mckp_costs expert_tok_counts shape mismatch")
    for k in ("sig_in", "sig_ood", "n_calib_tok"):
        if np.asarray(z[k]).ndim != 0:
            errs.append(f"{side} mckp_costs {k} must be scalar")
    if np.asarray(z["n_calib_tok"]).ndim == 0 and int(z["n_calib_tok"]) <= 0:
        errs.append(f"{side} mckp_costs n_calib_tok must be > 0, got {int(z['n_calib_tok'])}")
    return errs


def compare_npz_bitwise(cand_path: Path, ref_path: Path, *, kind: str) -> list[str]:
    """Validate schema on both sides, then compare every array bitwise."""
    if kind not in ("codes", "mckp_costs"):
        raise ValueError(f"unknown npz kind {kind!r}; expected 'codes' or 'mckp_costs'")
    validator = validate_codes_npz if kind == "codes" else validate_costs_npz
    diffs: list[str] = []
    with np.load(cand_path, allow_pickle=False) as ca, np.load(ref_path, allow_pickle=False) as cb:
        diffs.extend(validator(ca, "cand"))
        diffs.extend(validator(cb, "ref"))
        ka, kb = set(ca.files), set(cb.files)
        if ka != kb:
            diffs.append(f"keys differ: only_cand={sorted(ka - kb)} only_ref={sorted(kb - ka)}")
        for k in sorted(ka & kb):
            xa, xb = np.asarray(ca[k]), np.asarray(cb[k])
            if xa.shape != xb.shape or xa.dtype != xb.dtype or xa.tobytes() != xb.tobytes():
                diffs.append(f"{k}: shape/dtype/bytes mismatch")
    return diffs


def compare_2layer_arms(
    cand_arm_dir: Path,
    ref_arm_dir: Path,
    *,
    layers: tuple[int, ...] = PARITY_LAYERS,
) -> dict[str, list[str]]:
    """Compare all 4 required L00/L01 codes and mckp_costs archives bitwise."""
    if tuple(layers) != PARITY_LAYERS:
        raise ValueError(f"2-layer parity gate requires layers={PARITY_LAYERS}, got {layers!r}")
    rep = {
        f"{sub}/{stem}": compare_npz_bitwise(
            cand_arm_dir / sub / stem, ref_arm_dir / sub / stem, kind=sub
        )
        for l_idx in PARITY_LAYERS
        for sub, stem in (
            ("codes", f"codes_L{l_idx:02d}.npz"),
            ("mckp_costs", f"mckp_costs_L{l_idx:02d}.npz"),
        )
    }
    if tuple(rep) != EXPECTED_REPORT_ENTRIES or len(rep) != 4:
        raise AssertionError(f"unexpected parity report entries: {tuple(rep)}")
    return rep


class _ObservedBackendCounts(dict):
    """Real-stage observed backend counter dict with Gate-0 loader delta for post-Gate-0 attribution."""

    def __init__(self, initial: Mapping[str, int]) -> None:
        super().__init__(initial)
        self.gate0_loader_delta: dict[str, int] = {k: 0 for k in REQUIRED_GPU_BACKENDS}


@contextlib.contextmanager
def track_gpu_backends() -> Iterator[_ObservedBackendCounts]:
    """Instrument CUDA Viterbi, CUDA FWHT, Triton GDN, and OpenMP C++ simplex_qp outside Gate-0."""
    counts = _ObservedBackendCounts({k: 0 for k in REQUIRED_GPU_BACKENDS})
    in_gate0 = [0]

    orig_gate0 = trellis.verify_fastvit_and_pack_gate
    orig_fv_call = trellis_viterbi.FastViterbi.__call__
    orig_had_cols = hessian.had_cols_exact
    orig_had_rows = hessian.had_rows_exact
    orig_gdn_triton = capture_forward.gdn_recurrence_triton
    orig_qp_batch = hin_w64_fast.solve_simplex_qp_batch

    def _wrapped_gate0(*args: Any, **kwargs: Any) -> Any:
        g0_before = kernels.get_backend_usage()
        in_gate0[0] += 1
        try:
            return orig_gate0(*args, **kwargs)
        finally:
            in_gate0[0] -= 1
            g0_delta = kernels.backend_usage_delta(g0_before)
            for k in REQUIRED_GPU_BACKENDS:
                counts.gate0_loader_delta[k] += int(g0_delta.get(k, 0))

    def _wrapped_fv_call(self: Any, Y: Any) -> Any:
        out = orig_fv_call(self, Y)
        if (
            in_gate0[0] == 0
            and getattr(self, "backend", None) == "cuda"
            and getattr(self, "ext", None) is not None
            and int(Y.shape[0]) > 0
        ):
            counts["cuda_viterbi"] += 1
        return out

    def _wrapped_had_cols(x: Any) -> Any:
        used_ext = (
            in_gate0[0] == 0
            and len(x.shape) >= 1
            and int(x.shape[-1]) > 0
            and int(x.shape[-1]) % 128 == 0
            and hessian._fwht_ok(x, int(x.shape[-1]))
            and hessian._load_fwht_ext() is not None
        )
        out = orig_had_cols(x)
        if used_ext:
            counts["cuda_fwht"] += 1
        return out

    def _wrapped_had_rows(x: Any) -> Any:
        used_ext = (
            in_gate0[0] == 0
            and len(x.shape) >= 2
            and int(x.shape[-2]) > 0
            and int(x.shape[-2]) % 128 == 0
            and hessian._fwht_ok(x, int(x.shape[-2]))
            and hessian._load_fwht_ext() is not None
        )
        out = orig_had_rows(x)
        if used_ext:
            counts["cuda_fwht"] += 1
        return out

    def _wrapped_gdn_triton(q: Any, k: Any, v: Any, g: Any, beta: Any) -> Any:
        eligible = (
            in_gate0[0] == 0
            and bool(getattr(q, "is_cuda", False))
            and kernels.select_gdn_backend(
                is_cuda=True,
                use_triton=True,
                dk=int(q.shape[3]),
                dv=int(v.shape[3]),
                has_triton_mod=True,
            )
            == "triton"
        )
        out = orig_gdn_triton(q, k, v, g, beta)
        if eligible:
            counts["triton_gdn"] += 1
        return out

    def _wrapped_qp_batch(
        M_blk: Any, max_iter: int = 800, tol: float = 1e-12, force_np: bool = False
    ) -> Any:
        arr = np.asarray(M_blk, dtype=np.float64)
        ext = None if force_np else hin_w64_fast._load_qp_ext()
        used_ext = (
            in_gate0[0] == 0
            and ext is not None
            and getattr(ext, "simplex_qp_batch", None) is not None
            and arr.ndim >= 2
            and int(arr.shape[0]) > 0
            and int(arr.shape[1]) > 1
        )
        out = orig_qp_batch(M_blk, max_iter=max_iter, tol=tol, force_np=force_np)
        if used_ext:
            counts["simplex_qp"] += 1
        return out

    with (
        mock.patch.object(trellis, "verify_fastvit_and_pack_gate", _wrapped_gate0),
        mock.patch.object(trellis_viterbi, "verify_fastvit_and_pack_gate", _wrapped_gate0),
        mock.patch.object(trellis_viterbi.FastViterbi, "__call__", _wrapped_fv_call),
        mock.patch.object(hessian, "had_cols_exact", _wrapped_had_cols),
        mock.patch.object(hessian, "had_rows_exact", _wrapped_had_rows),
        mock.patch.object(capture_forward, "gdn_recurrence_triton", _wrapped_gdn_triton),
        mock.patch.object(capture, "gdn_recurrence_triton", _wrapped_gdn_triton),
        mock.patch.object(hin_w64_fast, "solve_simplex_qp_batch", _wrapped_qp_batch),
        mock.patch.object(hin, "solve_simplex_qp_batch", _wrapped_qp_batch),
    ):
        yield counts


def validate_gpu_backend_usage(
    run_report: Any,
    *,
    observed: Mapping[str, int] | None = None,
    loader_counts: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Assert CUDA Viterbi, CUDA FWHT, Triton GDN, and OpenMP C++ simplex_qp all executed in-process."""
    if not isinstance(run_report, Mapping):
        raise AssertionError(
            f"in-process candidate must return a report mapping with 'backends', got {type(run_report).__name__}"
        )
    reported = run_report.get("backends")
    if not isinstance(reported, Mapping):
        raise AssertionError("in-process candidate report missing 'backends' usage mapping")

    verified: dict[str, int] = {}
    problems: list[str] = []
    for be in REQUIRED_GPU_BACKENDS:
        val = reported.get(be)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            problems.append(f"reported[{be!r}]={val!r}")
        else:
            verified[be] = val
    if observed is not None:
        for be in REQUIRED_GPU_BACKENDS:
            obs = observed.get(be)
            if isinstance(obs, bool) or not isinstance(obs, int) or obs <= 0:
                problems.append(f"observed[{be!r}]={obs!r}")
    if loader_counts is not None:
        for be in REQUIRED_GPU_BACKENDS:
            lc = loader_counts.get(be)
            if isinstance(lc, bool) or not isinstance(lc, int) or lc <= 0:
                problems.append(f"loader[{be!r}]={lc!r}")
    if problems:
        raise AssertionError(
            f"2-layer GPU parity requires all accelerated backends {REQUIRED_GPU_BACKENDS} to execute in-process; "
            f"unused/missing: {', '.join(problems)}"
        )
    return verified


def _run_parity_arm(
    cfg: RecipeConfig,
    out_p: Path,
    ref_p: Path,
    *,
    stop_after: str | None = None,
    acquire_lock: bool = True,
) -> dict[str, list[str]]:
    be_before = kernels.get_backend_usage()
    run_kw: dict[str, Any] = {}
    if stop_after is not None:
        run_kw["stop_after"] = stop_after
    with track_gpu_backends() as observed:
        run_report = driver.run_experts(
            cfg,
            out_dir=out_p,
            layers=PARITY_LAYERS,
            force=True,
            acquire_lock=acquire_lock,
            **run_kw,
        )
    raw_loader_counts = kernels.backend_usage_delta(be_before)
    g0_sub = getattr(observed, "gate0_loader_delta", {})
    loader_counts = {
        k: int(raw_loader_counts.get(k, 0)) - int(g0_sub.get(k, 0)) for k in raw_loader_counts
    }
    validate_gpu_backend_usage(run_report, observed=observed, loader_counts=loader_counts)
    return compare_2layer_arms(out_p / "arms" / cfg.name, ref_p)


def _release_cuda_cache() -> None:
    """Drop Python references and cached CUDA blocks between parity arms run in one process."""
    gc.collect()
    torch = try_import_torch()
    if torch is None:
        return
    cuda = getattr(torch, "cuda", None)
    is_init = getattr(cuda, "is_initialized", None)
    if cuda is not None and callable(is_init) and is_init():
        cuda.empty_cache()


def _run_v2_pass1_arms(
    prepared: list[tuple[str, RecipeConfig, Path, Path]],
) -> dict[str, dict[str, list[str]]]:
    """Run every v2 pass-1 arm under one site lock and one NVML admission."""
    if not prepared:
        raise ValueError("v2_pass1 parity needs at least one prepared arm")
    lock_paths = {str(cfg.launch.lock_path) for _, cfg, _, _ in prepared}
    devices = {str(cfg.device) for _, cfg, _, _ in prepared}
    if len(lock_paths) != 1 or len(devices) != 1:
        raise ValueError(
            f"v2_pass1 arms must share one lock_path and device; got lock_paths={sorted(lock_paths)} "
            f"devices={sorted(devices)}"
        )
    reports: dict[str, dict[str, list[str]]] = {}
    with driver.acquire_site_lock(prepared[0][1]):
        for i, (sub_mode, cfg, out_p, ref_p) in enumerate(prepared):
            if i > 0:
                _release_cuda_cache()
            reports[sub_mode] = _run_parity_arm(
                cfg, out_p, ref_p, stop_after="pass1", acquire_lock=False
            )
    return reports


def test_gpu_2layer_bitwise_parity() -> None:
    if os.environ.get("ERALLM_RUN_GPU_PARITY") != "1":
        pytest.skip("GPU parity disabled (set ERALLM_RUN_GPU_PARITY=1 on GPU host)")
    eff_mode = check_gpu_parity_ready()
    site_p = os.environ["ERALLM_QUANT_SITE"]
    if eff_mode == DEFAULT_PARITY_REF_MODE:
        cfg = load_config(os.environ["ERALLM_PARITY_CONFIG"], site=site_p)
        out_p, ref_p = validate_parity_dirs(
            os.environ["ERALLM_PARITY_OUT_DIR"],
            os.environ["ERALLM_PARITY_REF_ARM"],
            cfg,
            mode=eff_mode,
        )
        rep = _run_parity_arm(cfg, out_p, ref_p)
        assert tuple(rep) == EXPECTED_REPORT_ENTRIES and len(rep) == 4
        assert {k: v for k, v in rep.items() if v} == {}
        return

    if eff_mode in V2_PASS1_SINGLE_MODES:
        spec = V2_PASS1_SPECS[eff_mode]
        cfg_p = (
            Path(os.environ["ERALLM_PARITY_CONFIG"])
            if os.environ.get("ERALLM_PARITY_CONFIG")
            else (PRESETS_DIR / spec["config_name"])
        )
        ref_arm = (
            Path(os.environ["ERALLM_PARITY_REF_ARM"])
            if os.environ.get("ERALLM_PARITY_REF_ARM")
            else resolve_v2_pass1_ref_arm(eff_mode, site_p)
        )
        cfg = load_config(cfg_p, site=site_p)
        out_p, ref_p = validate_parity_dirs(
            os.environ["ERALLM_PARITY_OUT_DIR"], ref_arm, cfg, mode=eff_mode
        )
        rep = _run_parity_arm(cfg, out_p, ref_p, stop_after="pass1")
        assert tuple(rep) == EXPECTED_REPORT_ENTRIES and len(rep) == 4
        assert {k: v for k, v in rep.items() if v} == {}, f"{eff_mode} parity diffs"
        return

    raw_root = Path(os.environ["ERALLM_PARITY_OUT_DIR"]).expanduser()
    if raw_root.is_symlink():
        raise ValueError(f"candidate out_dir must not be a symlink: {str(raw_root)!r}")
    if raw_root.exists():
        if not raw_root.is_dir():
            raise ValueError(f"candidate out_dir exists and is not a directory: {str(raw_root)!r}")
        if any(raw_root.iterdir()):
            raise ValueError(f"candidate out_dir must be fresh and empty: {str(raw_root)!r}")
    prepared: list[tuple[str, RecipeConfig, Path, Path]] = []
    for sub_mode in V2_PASS1_SINGLE_MODES:
        spec = V2_PASS1_SPECS[sub_mode]
        cfg = load_config(PRESETS_DIR / spec["config_name"], site=site_p)
        ref_arm = resolve_v2_pass1_ref_arm(sub_mode, site_p)
        out_p, ref_p = validate_parity_dirs(raw_root / spec["sub_out"], ref_arm, cfg, mode=sub_mode)
        prepared.append((sub_mode, cfg, out_p, ref_p))
    for sub_mode, rep in _run_v2_pass1_arms(prepared).items():
        assert tuple(rep) == EXPECTED_REPORT_ENTRIES and len(rep) == 4
        assert {k: v for k, v in rep.items() if v} == {}, f"{sub_mode} parity diffs"
