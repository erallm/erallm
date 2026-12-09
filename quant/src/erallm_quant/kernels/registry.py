"""Kernel source registry, compile flags, and byte-exact `csrc/` loader for `erallm_quant.kernels`."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from importlib import resources

KERNEL_NAMES: tuple[str, ...] = (
    "fast_viterbi",
    "fast_viterbi_triton",
    "fwht128",
    "simplex_qp",
    "triton_gdn",
    "fv128",
    "viterbi_ng",
)

BACKEND_COUNTER_NAMES: tuple[str, ...] = (
    "cuda_viterbi",
    "cuda_fwht",
    "triton_gdn",
    "triton_viterbi",
    "simplex_qp",
    "cuda_fv128",
    "cuda_viterbi_ng",
)

FV_EXTRA_CFLAGS: tuple[str, ...] = ("-O2",)
FV_EXTRA_CUDA_CFLAGS: tuple[str, ...] = ("-O3", "--fmad=false", "-Xptxas=-warn-spills")
FWHT_EXTRA_CUDA_CFLAGS: tuple[str, ...] = ("-O3",)
QP_EXTRA_CFLAGS: tuple[str, ...] = ("-O3", "-fopenmp")
QP_EXTRA_LDFLAGS: tuple[str, ...] = ("-fopenmp",)
FV128_EXTRA_CFLAGS: tuple[str, ...] = ("-O2",)
FV128_EXTRA_CUDA_CFLAGS: tuple[str, ...] = ("-O3", "--fmad=false")
VITERBI_NG_EXTRA_CUDA_CFLAGS: tuple[str, ...] = ("-O3", "--fmad=false")
FV128_SUPPORTED_F: tuple[int, ...] = (2, 3, 4, 5, 6)

FV_TW = 256
FV_NT = 512
FV_TB_MODES: dict[str, int] = {"w9c": 0, "c22": 1}
FV_SUPPORTED_LF: tuple[tuple[int, int], ...] = (
    (15, 2),
    *((L, f) for L in (15, 16) for f in (3, 4, 5, 6)),
)
FV_LUT_MODES: dict[int, str] = {0: "regs_fp32", 1: "regs_fp16_fma_norm", 2: "global_fp32"}
FV_SMEM_PAD = 4


def fv_valid_lut_modes(L: int) -> tuple[int, ...]:
    return (0, 2) if L == 15 else (1, 2)


def fv_cfg(L: int, f: int) -> dict[str, int]:
    if (L, f) not in FV_SUPPORTED_LF:
        raise ValueError(f"(L, f) = {(L, f)} not supported (L in 15/16, f in 3..6, or (15, 2))")
    nlow, nhi = 1 << (L - f), 1 << f
    ne = nlow // FV_NT
    bb = 4 if f <= 4 else 8
    return {
        "L": L,
        "f": f,
        "SH": L - f,
        "NLOW": nlow,
        "NHI": nhi,
        "WB": L - 2 * f,
        "NE": ne,
        "XPG": min(ne, nhi),
        "SPT": ne * nhi,
        "BB": bb,
        "WORD_BYTES": ne * bb // 8,
        "NLOWP": nlow + FV_SMEM_PAD * (nlow >> (L - 9)),
        "SMEM_BYTES": (2 * (nlow + FV_SMEM_PAD * (nlow >> (L - 9))) + FV_TW + FV_NT + 32) * 4
        + (FV_NT + 32 + 4) * 4,
    }


FV_ALL_CONFIGS: tuple[tuple[int, int, int], ...] = tuple(
    (L, f, lm) for (L, f) in FV_SUPPORTED_LF for lm in fv_valid_lut_modes(L)
)


def fv_config_macro(configs: Iterable[tuple[int, int, int]]) -> str:
    return (
        "#define FV_FOR_EACH_CONFIG(X) "
        + " ".join(f"X({L}, {f}, {lm})" for L, f, lm in configs)
        + "\n"
    )


def fv128_word_bytes(f: int) -> int:
    if int(f) not in FV128_SUPPORTED_F:
        raise ValueError(f"fv128 unsupported f={f}; expected one of {FV128_SUPPORTED_F}")
    ne = (1 << (15 - int(f))) // 512
    bb = 4 if int(f) <= 4 else 8
    return (ne * bb) // 8


KERNEL_SOURCE_FILES: dict[str, str] = {
    "FV_KERNEL_CORE": "fast_viterbi_core.cuh",
    "FV_LAUNCHER_SRC": "fast_viterbi_launcher.cu",
    "FV_CPU_EMU_DRIVER": "fast_viterbi_cpu_emu.cpp",
    "FWHT_CUDA_SRC": "fwht128.cu",
    "QP_CPP_SRC": "simplex_qp.cpp",
    "FV128_KERNEL_CORE": "fv128_core.cuh",
    "FV128_LAUNCHER_SRC": "fv128_launcher.cu",
    "VITERBI_NG_CUDA_SRC": "viterbi_ng.cu",
}


def _csrc_root():
    assert __package__ is not None
    return resources.files(__package__).joinpath("csrc")


def _load_csrc(filename: str) -> str:
    return _csrc_root().joinpath(filename).read_bytes().decode("utf-8")


def load_kernel_sha256sums() -> dict[str, str]:
    raw = _csrc_root().joinpath("SHA256SUMS.json").read_bytes().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("kernels/csrc/SHA256SUMS.json must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def verify_kernel_sources_sha256() -> dict[str, str]:
    """Verify every `kernels/csrc/*` file matches `SHA256SUMS.json` byte-for-byte."""
    expected = load_kernel_sha256sums()
    required = set(KERNEL_SOURCE_FILES.values())
    if set(expected.keys()) != required:
        raise ValueError(
            f"SHA256SUMS.json keys mismatch: expected={sorted(required)}, actual={sorted(expected.keys())}"
        )
    actual: dict[str, str] = {}
    root = _csrc_root()
    for fname in sorted(required):
        digest = hashlib.sha256(root.joinpath(fname).read_bytes()).hexdigest()
        if digest != expected[fname]:
            raise ValueError(
                f"kernel source sha256 mismatch for {fname}: expected {expected[fname]}, got {digest}"
            )
        actual[fname] = digest
    return actual


FV_KERNEL_CORE = _load_csrc("fast_viterbi_core.cuh")
FV_LAUNCHER_SRC = _load_csrc("fast_viterbi_launcher.cu")
FV_CPU_EMU_DRIVER = _load_csrc("fast_viterbi_cpu_emu.cpp")

FV_CPP_DECL = (
    "void fv_launch(torch::Tensor Y, torch::Tensor lutf, torch::Tensor lut16, double rh, double rl, "
    "torch::Tensor bp, torch::Tensor out, int64_t L, int64_t F, int64_t lm, int64_t p, int64_t tb, int64_t grid);"
)


def fv_source_md5() -> str:
    return hashlib.md5((FV_KERNEL_CORE + FV_LAUNCHER_SRC + FV_CPU_EMU_DRIVER).encode()).hexdigest()


FWHT_CUDA_SRC = _load_csrc("fwht128.cu")
FWHT_CPP_DECL = "torch::Tensor fwht128(torch::Tensor x, int64_t mode);"

QP_CPP_SRC = _load_csrc("simplex_qp.cpp")

FV128_CPP_DECL = (
    "void fv128_launch(torch::Tensor Y, torch::Tensor lutf, torch::Tensor bp, "
    "torch::Tensor out, int64_t F, int64_t p, int64_t grid);"
)
FV128_KERNEL_CORE = _load_csrc("fv128_core.cuh")
FV128_LAUNCHER_SRC = _load_csrc("fv128_launcher.cu")
VITERBI_NG_CUDA_SRC = _load_csrc("viterbi_ng.cu")
