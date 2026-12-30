#!/usr/bin/env bash
# Verified one-line installer for EraLLM (`erallm`) on macOS (Apple Silicon Metal)
# and Linux (x86_64 CUDA 12 / nocuda, aarch64 nocuda).
#
# Usage:
#   curl -LsSf https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.sh | bash
#   curl -LsSf https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.sh | bash -s -- --version v0.3.0 --cuda
#
# Guarantees:
# - Exact filename + SHA-256 verification against SHA256SUMS.txt before unpacking.
# - Stages inside the destination directory (same filesystem) and swaps atomically so
#   failed downloads, checksum mismatches, or corrupt archives preserve any existing install.
# - Explicit notice when installing a 0-GPU `-nocuda` build (check/mock only).
set -euo pipefail

VERSION=""
INSTALL_DIR="${ERALLM_INSTALL_DIR:-${HOME}/.local/bin}"
BASE_URL=""
LOCAL_DIR=""
CUDA_MODE="auto"
MODIFY_PATH=1
OS_OVERRIDE=""
ARCH_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Options:
  --version <vX.Y.Z>      Install a specific release tag (default: latest GitHub Release)
  --install-dir <dir>     Target directory for `erallm` (default: ~/.local/bin)
  --cuda                  Select Linux x86_64 CUDA 12 archive + companion cuBLAS runtime
  --nocuda                Select 0-GPU `-nocuda` archive (check and mock backend only)
  --no-modify-path        Do not append PATH export to shell rc files
  --base-url <url>        Override release download base URL (http(s)://)
  --local-dir <dir>       Install from a local release directory containing archives and SHA256SUMS.txt
  --os <Darwin|Linux>     Override detected OS (testing/diagnostics)
  --arch <arm64|x86_64>   Override detected CPU architecture (testing/diagnostics)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="${2:?--version requires a value}"; shift 2 ;;
    --install-dir) INSTALL_DIR="${2:?--install-dir requires a value}"; shift 2 ;;
    --cuda) CUDA_MODE="cuda"; shift ;;
    --nocuda) CUDA_MODE="nocuda"; shift ;;
    --no-modify-path) MODIFY_PATH=0; shift ;;
    --base-url) BASE_URL="${2:?--base-url requires a value}"; shift 2 ;;
    --local-dir) LOCAL_DIR="${2:?--local-dir requires a value}"; shift 2 ;;
    --os) OS_OVERRIDE="${2:?--os requires a value}"; shift 2 ;;
    --arch) ARCH_OVERRIDE="${2:?--arch requires a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$BASE_URL" && -n "$LOCAL_DIR" ]]; then
  echo "error: --base-url and --local-dir are mutually exclusive" >&2
  exit 2
fi

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "error: required command '$1' not found" >&2; exit 1; }
}

if [[ -z "$LOCAL_DIR" ]]; then
  need_cmd curl
fi
need_cmd tar

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print tolower($1)}'
  else
    echo "error: neither sha256sum nor shasum found" >&2
    exit 1
  fi
}

lookup_expected_sha() {
  local sums_file="$1" filename="$2"
  local count=0 found="" line hash fname
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ -n "$line" ]] || continue
    if [[ "$line" =~ ^([0-9a-fA-F]{64})[[:space:]][[:space:]\*](.+)$ ]]; then
      hash="${BASH_REMATCH[1]}"
      fname="${BASH_REMATCH[2]}"
      if [[ "$fname" == "$filename" ]]; then
        found="$(printf '%s' "$hash" | tr '[:upper:]' '[:lower:]')"
        count=$((count + 1))
      fi
    fi
  done < "$sums_file"
  if [[ "$count" -ne 1 || -z "$found" ]]; then
    echo "error: expected exactly one SHA-256 entry for '${filename}' in SHA256SUMS.txt (found ${count})" >&2
    return 1
  fi
  printf '%s\n' "$found"
}

verify_sha256() {
  local sums_file="$1" file_path="$2" filename="$3"
  local expected actual
  expected="$(lookup_expected_sha "$sums_file" "$filename")"
  actual="$(sha256_file "$file_path")"
  if [[ "$actual" != "$expected" ]]; then
    echo "error: SHA-256 mismatch for ${filename}" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual:   ${actual}" >&2
    return 1
  fi
}

resolve_latest_tag() {
  local api_url="https://api.github.com/repos/erallm/erallm/releases/latest"
  local json tag
  json="$(curl --fail --silent --show-error --location -H "Accept: application/vnd.github+json" "$api_url")"
  tag="$(awk 'match($0, /"tag_name"[[:space:]]*:[[:space:]]*"[^"]+"/) { s = substr($0, RSTART, RLENGTH); sub(/^.*"tag_name"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); print s; exit }' <<< "$json")"
  if [[ -z "$tag" ]]; then
    echo "error: failed to resolve latest release tag from ${api_url}" >&2
    exit 1
  fi
  printf '%s\n' "$tag"
}

fetch_asset() {
  local filename="$1" dest="$2"
  if [[ -n "$LOCAL_DIR" ]]; then
    local src="${LOCAL_DIR%/}/${filename}"
    if [[ ! -f "$src" ]]; then
      echo "error: local release asset not found: ${src}" >&2
      return 1
    fi
    cp -f "$src" "$dest"
  else
    curl --fail --silent --show-error --location --retry 3 -o "$dest" "${BASE_URL}/${filename}"
  fi
}

os="${OS_OVERRIDE:-$(uname -s)}"
arch="${ARCH_OVERRIDE:-$(uname -m)}"

case "$os" in
  Darwin) os_norm="darwin" ;;
  Linux) os_norm="linux" ;;
  *) echo "error: unsupported OS '${os}' (supported: macOS Apple Silicon, Linux x86_64/aarch64; use install.ps1 on Windows)" >&2; exit 1 ;;
esac

case "$arch" in
  arm64|aarch64) arch_norm="aarch64" ;;
  x86_64|amd64) arch_norm="x86_64" ;;
  *) echo "error: unsupported architecture '${arch}'" >&2; exit 1 ;;
esac

target=""
runtime_suffix=""
is_nocuda=0

if [[ "$os_norm" == "darwin" ]]; then
  if [[ "$arch_norm" != "aarch64" ]]; then
    echo "error: prebuilt macOS binaries require Apple Silicon (arm64); got '${arch}'" >&2
    exit 1
  fi
  if [[ "$CUDA_MODE" == "cuda" ]]; then
    echo "error: --cuda is not supported on macOS (Metal is enabled by default)" >&2
    exit 1
  fi
  target="aarch64-apple-darwin"
elif [[ "$os_norm" == "linux" ]]; then
  if [[ "$arch_norm" == "x86_64" ]]; then
    use_cuda=0
    if [[ "$CUDA_MODE" == "cuda" ]]; then
      use_cuda=1
    elif [[ "$CUDA_MODE" == "nocuda" ]]; then
      use_cuda=0
    else
      if [[ -e /dev/nvidiactl ]] || command -v nvidia-smi >/dev/null 2>&1; then
        use_cuda=1
      fi
    fi
    if [[ "$use_cuda" -eq 1 ]]; then
      target="x86_64-unknown-linux-gnu-cuda12"
      runtime_suffix="-runtime"
    else
      target="x86_64-unknown-linux-gnu-nocuda"
      is_nocuda=1
    fi
  else
    if [[ "$CUDA_MODE" == "cuda" ]]; then
      echo "error: prebuilt Linux CUDA 12 binaries are currently x86_64 only; use --nocuda or cargo install --locked erallm --features cuda" >&2
      exit 1
    fi
    target="aarch64-unknown-linux-gnu-nocuda"
    is_nocuda=1
  fi
fi

if [[ -z "$VERSION" ]]; then
  if [[ -n "$BASE_URL" || -n "$LOCAL_DIR" ]]; then
    echo "error: --version is required when --base-url or --local-dir is set" >&2
    exit 1
  fi
  VERSION="$(resolve_latest_tag)"
fi
case "$VERSION" in
  v*) TAG="$VERSION" ;;
  *) TAG="v${VERSION}" ;;
esac
VER="${TAG#v}"
if [[ ! "$VER" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "error: invalid version '${VERSION}' (expected vX.Y.Z)" >&2
  exit 1
fi

if [[ -z "$BASE_URL" ]]; then
  BASE_URL="https://github.com/erallm/erallm/releases/download/${TAG}"
fi
BASE_URL="${BASE_URL%/}"

pkg_name="erallm-v${VER}-${target}"
archive_name="${pkg_name}.tar.gz"
runtime_archive=""
if [[ -n "$runtime_suffix" ]]; then
  runtime_archive="${pkg_name}${runtime_suffix}.tar.gz"
fi

mkdir -p "$INSTALL_DIR"
stage_dir="${INSTALL_DIR}/.erallm-stage-$$"
rm -rf "$stage_dir"
mkdir -p "$stage_dir"
cleanup() { rm -rf "$stage_dir"; }
trap cleanup EXIT

echo "[erallm-install] version=${TAG} target=${target} dest=${INSTALL_DIR}"
fetch_asset "SHA256SUMS.txt" "${stage_dir}/SHA256SUMS.txt"
fetch_asset "${archive_name}" "${stage_dir}/${archive_name}"
verify_sha256 "${stage_dir}/SHA256SUMS.txt" "${stage_dir}/${archive_name}" "${archive_name}"

if [[ -n "$runtime_archive" ]]; then
  fetch_asset "${runtime_archive}" "${stage_dir}/${runtime_archive}"
  verify_sha256 "${stage_dir}/SHA256SUMS.txt" "${stage_dir}/${runtime_archive}" "${runtime_archive}"
fi

mkdir -p "${stage_dir}/unpacked"
tar -xzf "${stage_dir}/${archive_name}" -C "${stage_dir}/unpacked"
bin_src="${stage_dir}/unpacked/${pkg_name}/erallm"
if [[ ! -f "$bin_src" ]]; then
  echo "error: expected binary '${pkg_name}/erallm' missing inside ${archive_name}" >&2
  exit 1
fi
chmod 0755 "$bin_src"

if [[ -n "$runtime_archive" ]]; then
  mkdir -p "${stage_dir}/runtime"
  tar -xzf "${stage_dir}/${runtime_archive}" -C "${stage_dir}/runtime"
  for req_lib in libcublas.so.12 libcublasLt.so.12 NVIDIA_CUDA_EULA.txt; do
    if [[ ! -f "${stage_dir}/runtime/${req_lib}" ]]; then
      echo "error: expected '${req_lib}' missing inside ${runtime_archive}" >&2
      exit 1
    fi
  done
  mkdir -p "${INSTALL_DIR}/lib"
  for rt_file in libcublas.so.12 libcublasLt.so.12 NVIDIA_CUDA_EULA.txt; do
    cp -f "${stage_dir}/runtime/${rt_file}" "${INSTALL_DIR}/lib/.${rt_file}.new.$$"
    mv -f "${INSTALL_DIR}/lib/.${rt_file}.new.$$" "${INSTALL_DIR}/lib/${rt_file}"
  done
fi

# Atomic same-filesystem replacement of `erallm` so prior binary survives any earlier error.
cp -f "$bin_src" "${INSTALL_DIR}/.erallm.new.$$"
chmod 0755 "${INSTALL_DIR}/.erallm.new.$$"
mv -f "${INSTALL_DIR}/.erallm.new.$$" "${INSTALL_DIR}/erallm"

if [[ "$MODIFY_PATH" -eq 1 ]]; then
  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      shell_name="$(basename "${SHELL:-sh}")"
      rc_file=""
      case "$shell_name" in
        zsh) rc_file="${HOME}/.zshrc" ;;
        bash) rc_file="${HOME}/.bashrc" ;;
        *) rc_file="${HOME}/.profile" ;;
      esac
      path_line="export PATH=\"${INSTALL_DIR}:\$PATH\""
      if [[ -n "$rc_file" ]]; then
        touch "$rc_file"
        if ! grep -Fq "$path_line" "$rc_file"; then
          printf '\n# Added by EraLLM installer\n%s\n' "$path_line" >> "$rc_file"
          echo "[erallm-install] Added ${INSTALL_DIR} to ${rc_file}"
        fi
      fi
      ;;
  esac
fi

echo "[erallm-install] Installed ${INSTALL_DIR}/erallm (${TAG}, ${target})"
if [[ "$is_nocuda" -eq 1 ]]; then
  echo "[erallm-install] Note: '-nocuda' builds support 'erallm check' and '--backend mock' only (no GPU inference)."
fi
if [[ -n "$runtime_archive" ]]; then
  echo "[erallm-install] Companion CUDA 12 cuBLAS libraries installed in ${INSTALL_DIR}/lib (resolved via \$ORIGIN/lib)."
fi
