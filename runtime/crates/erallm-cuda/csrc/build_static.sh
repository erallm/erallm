#!/usr/bin/env bash
# Pure CUDA C++17 static library builder (`liberallm_cuda.a`) for `erallm-cuda/build.rs`.
# Strictly 0-GPU: compiles and archives only; zero Python/PyTorch/Triton dependencies.
# Checkpoint/Safetensors/RoPE/Embed/PLE host logic lives exclusively in Rust `erallm-assets`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${NVCC:-}" ]]; then
    if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
        NVCC="${CUDA_HOME}/bin/nvcc"
    elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
        NVCC="${CUDA_PATH}/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        NVCC="$(command -v nvcc)"
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        NVCC="/usr/local/cuda/bin/nvcc"
    elif [[ -x /opt/cuda/bin/nvcc ]]; then
        NVCC="/opt/cuda/bin/nvcc"
    else
        echo "ERROR: nvcc not found (set CUDA_HOME, CUDA_PATH, or NVCC, or put nvcc on PATH)" >&2
        exit 1
    fi
fi
CXX="${CXX:-g++}"
CUDAHOSTCXX="${CUDAHOSTCXX:-${CXX}}"
AR="${AR:-ar}"
CUDA_ARCH="${CUDA_ARCH:-sm_89}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
PTXAS_LOG="${PTXAS_LOG:-${OUT_DIR}/ptxas.log}"
NVCC_JOBS="${NVCC_JOBS:-$(nproc 2>/dev/null || echo 4)}"

# Chunk-64 WY GDN prefill needs sm_80+ mma.sync; explicit older archs compile it out cleanly.
# Digitless targets (e.g. native on sm_75) still build cleanly via __CUDA_ARCH__ stub + runtime cc_major >= 8 check.
if [[ -z "${ERALLM_GDN_CHUNK_WY_MMA_ENABLED:-}" ]]; then
    arch_num="${CUDA_ARCH//[!0-9]/}"
    if [[ -n "${arch_num}" ]] && (( 10#${arch_num} < 80 )); then
        ERALLM_GDN_CHUNK_WY_MMA_ENABLED=0
    else
        ERALLM_GDN_CHUNK_WY_MMA_ENABLED=1
    fi
fi
if [[ "${ERALLM_GDN_CHUNK_WY_MMA_ENABLED}" != "0" && "${ERALLM_GDN_CHUNK_WY_MMA_ENABLED}" != "1" ]]; then
    echo "ERALLM_GDN_CHUNK_WY_MMA_ENABLED must be 0 or 1 (got '${ERALLM_GDN_CHUNK_WY_MMA_ENABLED}')" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}/obj"

NVCC_FLAGS=(
    -ccbin "${CUDAHOSTCXX}"
    -arch="${CUDA_ARCH}"
    -std=c++17
    -O3
    --objdir-as-tempdir
    -Xcompiler "-fPIC -Wall -Wextra -fno-fast-math"
    -Xptxas="-v,-warn-spills"
    -DERALLM_HAS_CUDA=1
    -DERALLM_GDN_CHUNK_WY_MMA_ENABLED="${ERALLM_GDN_CHUNK_WY_MMA_ENABLED}"
    "-I${SCRIPT_DIR}/include"
    "-I${SCRIPT_DIR}/src"
)

UNITS=(
    trellis_dense_gemv
    trellis_dense_gemv_w5
    trellis_moe_gemv
    trellis_unpack_kernels
    trellis_mma_prefill
    trellis_mma_prefill_v2
    trellis_smallm_mma
    trellis_smallm_mma_v2
    verify_exact_gemv
    verify_exact_moe
    decode_gdn_ple_kernels
    decode_qsa_kernels
    decode_router_hc_kernels
    decode_ple_affine8
    dense_any_gemv
    decode_multi_row_hc
    wave5_hc_splitk
    decode_multi_row_gdn_ple
    decode_multi_row_qsa
    decode_mtp_kernels
    decode_frt1_draft
    prefill_gdn_kernels
    wave6d_gdn_core
    wave6d_gdn_prep
    wave6d_moe_sum
    prefill_gdn_norm_prep
    trellis_moe_multi_nblock
    prefill_gdn_chunk_wy
    prefill_qsa_kernels
    prefill_qsa_mma
    qsa_v2_kernels
    wave6c_qsa_score
    wave5_hc_prefill
    prefill_misc_kernels
    probit_router_kernels
    cuda_engine_load
    cuda_engine_dense
    cuda_engine_probit
    cuda_engine_prefill
    cuda_engine_decode
    cuda_engine_verify
    cuda_engine_audit
    cuda_engine_prefill_layer
    wave6_profile
    wave6_moe_plan
    cuda_engine_mtp
    cuda_engine_mtp_chain
    cuda_engine_prefix
    cuda_engine_cabi
    cuda_engine_cabi_step
)

total="${#UNITS[@]}"
pids=()
active=0
fail=0
use_wait_n=0
if (( ${BASH_VERSINFO[0]:-0} > 4 || (${BASH_VERSINFO[0]:-0} == 4 && ${BASH_VERSINFO[1]:-0} >= 3) )); then
    use_wait_n=1
fi

for idx in "${!UNITS[@]}"; do
    u="${UNITS[$idx]}"
    echo "[$((idx + 1))/$((total + 1))] Compiling src/${u}.cu..."
    "${NVCC}" "${NVCC_FLAGS[@]}" \
        -c "${SCRIPT_DIR}/src/${u}.cu" \
        -o "${OUT_DIR}/obj/${u}.o" \
        >"${OUT_DIR}/obj/${u}.ptxas.log" 2>&1 &
    pids+=("$!")
    active=$((active + 1))
    if (( active >= NVCC_JOBS )); then
        if (( use_wait_n )); then
            if ! wait -n; then
                fail=1
            fi
        else
            if ! wait "${pids[0]}"; then
                fail=1
            fi
            pids=("${pids[@]:1}")
        fi
        active=$((active - 1))
    fi
done

if (( use_wait_n )); then
    while (( active > 0 )); do
        if ! wait -n; then
            fail=1
        fi
        active=$((active - 1))
    done
else
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            fail=1
        fi
    done
fi

: > "${PTXAS_LOG}"
for u in "${UNITS[@]}"; do
    if [[ -f "${OUT_DIR}/obj/${u}.ptxas.log" ]]; then
        cat "${OUT_DIR}/obj/${u}.ptxas.log" >> "${PTXAS_LOG}"
    fi
done

if (( fail != 0 )); then
    cat "${PTXAS_LOG}" >&2
    exit 1
fi

cat "${PTXAS_LOG}"

echo "[$((total + 1))/$((total + 1))] Archiving ${OUT_DIR}/liberallm_cuda.a..."
rm -f "${OUT_DIR}/liberallm_cuda.a"
objs=()
for u in "${UNITS[@]}"; do
    objs+=("${OUT_DIR}/obj/${u}.o")
done
"${AR}" rcs "${OUT_DIR}/liberallm_cuda.a" "${objs[@]}"

ls -lh "${OUT_DIR}/liberallm_cuda.a"
