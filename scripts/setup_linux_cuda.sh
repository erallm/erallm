#!/usr/bin/env bash
# Provision minimal NVIDIA CUDA 12.8.1 Linux x86_64 Toolkit (official redist archives,
# SHA-256 verified) on 0-GPU CI and release runners (ADR-0005).
set -euo pipefail

INSTALL_DIR="${1:-${ERALLM_LINUX_CUDA_DIR:-${RUNNER_TEMP:-${PWD}/target/ref_audit}/cuda-v12.8}}"
BASE_URL="https://developer.download.nvidia.com/compute/cuda/redist"

# Pinned from NVIDIA official redistrib_12.8.1.json (CUDA 12.8.1, linux-x86_64, sm_75..sm_120).
ARCHIVES=(
  "cuda_cudart|cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz|8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"
  "cuda_nvcc|cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz|9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"
  "libcublas|libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz|21718957c2cf000bacd69d36c95708a2319199e39e056f8b4f0f68e3b9f323bb"
  "cuda_cccl|cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz|0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"
)

required_present() {
  local req
  for req in \
    "${INSTALL_DIR}/bin/nvcc" \
    "${INSTALL_DIR}/lib64/libcudart_static.a" \
    "${INSTALL_DIR}/lib64/libcublas.so.12" \
    "${INSTALL_DIR}/lib64/libcublasLt.so.12" \
    "${INSTALL_DIR}/include/cuda_runtime.h" \
    "${INSTALL_DIR}/include/cublas_v2.h" \
    "${INSTALL_DIR}/include/thrust/version.h" \
    "${INSTALL_DIR}/NVIDIA_CUDA_EULA.txt"; do
    [[ -e "$req" ]] || return 1
  done
  return 0
}

if required_present; then
  echo "[setup_linux_cuda] Reusing cached CUDA 12.8.1 toolkit at ${INSTALL_DIR}"
else
  echo "[setup_linux_cuda] Installing CUDA 12.8.1 Linux x86_64 redist archives into ${INSTALL_DIR}"
  mkdir -p "${INSTALL_DIR}"
  work_root="${RUNNER_TEMP:-${PWD}/target/ref_audit}/cuda-redist-linux-12.8.1"
  rm -rf "${work_root}"
  mkdir -p "${work_root}"
  cleanup() { rm -rf "${work_root}"; }
  trap cleanup EXIT

  for spec in "${ARCHIVES[@]}"; do
    IFS='|' read -r name rel_url sha256 <<<"$spec"
    url="${BASE_URL}/${rel_url}"
    archive="${work_root}/${name}.tar.xz"
    extract_dir="${work_root}/${name}"
    echo "[setup_linux_cuda] Downloading ${name}..."
    curl --fail --silent --show-error --location --retry 5 --retry-delay 3 -o "${archive}" "${url}"
    echo "${sha256}  ${archive}" | sha256sum -c -
    mkdir -p "${extract_dir}"
    tar -xJf "${archive}" -C "${extract_dir}"
    # Unwrap single top-level archive folder if present.
    inner_count="$(find "${extract_dir}" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"
    if [[ "${inner_count}" == "1" ]]; then
      src_dir="$(find "${extract_dir}" -mindepth 1 -maxdepth 1 -type d)"
    else
      src_dir="${extract_dir}"
    fi
    cp -a "${src_dir}/." "${INSTALL_DIR}/"
    if [[ "${name}" == "libcublas" ]]; then
      if [[ ! -f "${src_dir}/LICENSE" ]]; then
        echo "ERROR: Required NVIDIA LICENSE missing from libcublas archive at ${src_dir}/LICENSE" >&2
        exit 1
      fi
      cp -f "${src_dir}/LICENSE" "${INSTALL_DIR}/NVIDIA_CUDA_EULA.txt"
    fi
    rm -rf "${archive}" "${extract_dir}"
  done

  if [[ -d "${INSTALL_DIR}/lib" && ! -e "${INSTALL_DIR}/lib64" ]]; then
    ln -sfn lib "${INSTALL_DIR}/lib64"
  fi
fi

if ! required_present; then
  echo "ERROR: Required CUDA 12.8.1 toolkit files missing under ${INSTALL_DIR}" >&2
  exit 1
fi

export CUDA_HOME="${INSTALL_DIR}"
export CUDA_PATH="${INSTALL_DIR}"
export PATH="${INSTALL_DIR}/bin:${PATH}"

if [[ -n "${GITHUB_ENV:-}" ]]; then
  {
    echo "CUDA_HOME=${INSTALL_DIR}"
    echo "CUDA_PATH=${INSTALL_DIR}"
  } >> "${GITHUB_ENV}"
fi
if [[ -n "${GITHUB_PATH:-}" ]]; then
  echo "${INSTALL_DIR}/bin" >> "${GITHUB_PATH}"
fi

echo "[setup_linux_cuda] Verifying nvcc..."
"${INSTALL_DIR}/bin/nvcc" --version
echo "[setup_linux_cuda] Ready: CUDA_HOME=${INSTALL_DIR}"
