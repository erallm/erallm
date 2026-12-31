#!/usr/bin/env bash
# Verified one-line installer for EraLLM (`erallm`) on macOS (Apple Silicon Metal)
# and Linux (x86_64 CUDA 12 / nocuda, aarch64 nocuda).
#
# Usage:
#   curl -LsSf https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.sh | bash
#   curl -LsSf https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.sh | bash -s -- --version v0.4.0 --cuda
#
# Guarantees:
# - Exact filename + SHA-256 verification against SHA256SUMS.txt before unpacking.
# - Stages all replacement files before touching any live binary/library and rolls back on
#   swap failure so interrupted upgrades never leave mixed binary/library versions.
# - Explicit notice when installing a 0-GPU `-nocuda` build (check/mock only).
set -euo pipefail

VERSION=""
INSTALL_DIR="${ERALLM_INSTALL_DIR:-${HOME}/.local/bin}"
BASE_URL=""
LOCAL_DIR=""
CUDA_MODE="auto"
CUDA_FLAG=0
NOCUDA_FLAG=0
MODIFY_PATH=1
OS_OVERRIDE=""
ARCH_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Options:
  --version <vX.Y.Z>      Install a specific release tag (default: latest GitHub Release)
  --install-dir <dir>     Target directory for `erallm` (default: ~/.local/bin)
  --cuda                  Select Linux x86_64 CUDA 12 archive + companion cuBLAS runtime (> v0.3.0)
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
    --cuda) CUDA_FLAG=1; CUDA_MODE="cuda"; shift ;;
    --nocuda) NOCUDA_FLAG=1; CUDA_MODE="nocuda"; shift ;;
    --no-modify-path) MODIFY_PATH=0; shift ;;
    --base-url) BASE_URL="${2:?--base-url requires a value}"; shift 2 ;;
    --local-dir) LOCAL_DIR="${2:?--local-dir requires a value}"; shift 2 ;;
    --os) OS_OVERRIDE="${2:?--os requires a value}"; shift 2 ;;
    --arch) ARCH_OVERRIDE="${2:?--arch requires a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$CUDA_FLAG" -eq 1 && "$NOCUDA_FLAG" -eq 1 ]]; then
  echo "error: --cuda and --nocuda are mutually exclusive" >&2
  exit 2
fi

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

has_linux_cuda_prebuilt() {
  local ver="$1" major minor patch
  IFS='.' read -r major minor patch <<<"$ver"
  if (( 10#$major > 0 )); then
    return 0
  fi
  if (( 10#$minor > 3 )); then
    return 0
  fi
  if (( 10#$minor == 3 && 10#$patch > 0 )); then
    return 0
  fi
  return 1
}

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
    if [[ "$use_cuda" -eq 1 ]] && ! has_linux_cuda_prebuilt "$VER"; then
      if [[ "$CUDA_MODE" == "cuda" ]]; then
        echo "error: prebuilt Linux x86_64 CUDA 12 binaries are not available for ${TAG} (available for > v0.3.0); install a newer version or build from source with 'cargo install --locked erallm --features cuda'" >&2
        exit 1
      fi
      echo "[erallm-install] Note: prebuilt Linux x86_64 CUDA 12 binaries are not available for ${TAG} (available after v0.3.0); selecting '-nocuda' (check/mock only). For GPU inference on ${TAG}, run 'cargo install --locked erallm --features cuda'." >&2
      use_cuda=0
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
abs_install_dir="$(cd "$INSTALL_DIR" && pwd -P)"
run_ts="$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || printf '0')"
stage_seq=0
stage_dir=""
while :; do
  cand="${abs_install_dir}/.erallm-stage-${run_ts}-$$-${stage_seq}"
  if mkdir "$cand" 2>/dev/null; then
    stage_dir="$cand"
    break
  fi
  stage_seq=$((stage_seq + 1))
  if [[ "$stage_seq" -gt 1000 ]]; then
    echo "error: failed to allocate exclusive staging directory under ${abs_install_dir}" >&2
    exit 1
  fi
done

backup_dir=""
install_news=()
staged_new=()
backup_dests=()
backup_paths=()
item_mutated=()
commit_done=0
cleanup_ran=0

cleanup() {
  local rc="${1:-$?}"
  if [[ "$cleanup_ran" -eq 1 ]]; then
    return
  fi
  cleanup_ran=1
  trap '' INT TERM HUP
  if [[ "$commit_done" -eq 0 && "${#backup_dests[@]}" -gt 0 ]]; then
    local i dest bak mut
    for (( i=${#backup_dests[@]} - 1; i>=0; i-- )); do
      dest="${backup_dests[$i]}"
      bak="${backup_paths[$i]}"
      mut="${item_mutated[$i]}"
      if [[ -n "$bak" && ( -L "$bak" || -e "$bak" ) ]]; then
        if [[ -L "$bak" ]]; then
          if [[ "$mut" -eq 1 ]]; then
            if ! mv -f "$bak" "$dest" 2>/dev/null; then
              echo "error: failed to restore '${dest}'; original backup preserved at '${bak}'" >&2
            fi
          else
            rm -f "$bak" 2>/dev/null || true
          fi
        elif [[ "$bak" -ef "$dest" ]]; then
          rm -f "$bak" 2>/dev/null || true
        elif [[ "$mut" -eq 1 ]]; then
          if ! mv -f "$bak" "$dest" 2>/dev/null; then
            echo "error: failed to restore '${dest}'; original backup preserved at '${bak}'" >&2
          fi
        elif [[ -e "$dest" ]]; then
          rm -f "$bak" 2>/dev/null || true
        fi
      elif [[ -z "$bak" && "$mut" -eq 1 ]]; then
        rm -f "$dest" 2>/dev/null || true
      fi
    done
  fi
  local p
  if [[ "${#staged_new[@]}" -gt 0 ]]; then
    for p in "${staged_new[@]}"; do
      rm -f "$p" 2>/dev/null || true
    done
  fi
  if [[ "$commit_done" -eq 1 ]]; then
    if [[ -n "$backup_dir" && -d "$backup_dir" ]]; then
      rm -rf "$backup_dir" 2>/dev/null || true
    fi
  elif [[ -n "$backup_dir" && -d "$backup_dir" ]]; then
    rmdir "$backup_dir" 2>/dev/null || true
  fi
  rm -rf "$stage_dir" 2>/dev/null || true
  return "$rc"
}

on_signal() {
  local sig_rc="$1"
  cleanup "$sig_rc"
  exit "$sig_rc"
}

trap 'rc=$?; cleanup "$rc"; exit "$rc"' EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP

echo "[erallm-install] version=${TAG} target=${target} dest=${abs_install_dir}"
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

install_srcs=()
install_dests=()
install_modes=()

if [[ -n "$runtime_archive" ]]; then
  mkdir -p "${stage_dir}/runtime"
  tar -xzf "${stage_dir}/${runtime_archive}" -C "${stage_dir}/runtime"
  for req_lib in libcublas.so.12 libcublasLt.so.12 NVIDIA_CUDA_EULA.txt; do
    if [[ ! -f "${stage_dir}/runtime/${req_lib}" ]]; then
      echo "error: expected '${req_lib}' missing inside ${runtime_archive}" >&2
      exit 1
    fi
    install_srcs+=("${stage_dir}/runtime/${req_lib}")
    install_dests+=("${abs_install_dir}/lib/${req_lib}")
    install_modes+=("0644")
  done
  mkdir -p "${abs_install_dir}/lib"
fi

install_srcs+=("$bin_src")
install_dests+=("${abs_install_dir}/erallm")
install_modes+=("0755")

# Phase 0: verify startup in isolated staged layout (matching $ORIGIN/lib) BEFORE touching live files.
verify_dir="${stage_dir}/verify"
mkdir -p "$verify_dir"
cp -f "$bin_src" "${verify_dir}/erallm"
chmod 0755 "${verify_dir}/erallm"
if [[ -n "$runtime_archive" ]]; then
  mkdir -p "${verify_dir}/lib"
  for req_lib in libcublas.so.12 libcublasLt.so.12 NVIDIA_CUDA_EULA.txt; do
    cp -f "${stage_dir}/runtime/${req_lib}" "${verify_dir}/lib/${req_lib}"
  done
fi
if ! "${verify_dir}/erallm" --version >/dev/null 2>"${stage_dir}/verify.err"; then
  echo "error: staged binary failed startup verification ('erallm --version'); prior installation (if any) was left untouched." >&2
  if [[ -s "${stage_dir}/verify.err" ]]; then
    cat "${stage_dir}/verify.err" >&2
  fi
  if [[ "$os_norm" == "linux" ]]; then
    if [[ -n "$runtime_archive" ]]; then
      echo "hint: prebuilt Linux binaries require glibc >= 2.39 (Ubuntu 24.04+). Build from source instead: cargo install --locked erallm --features cuda" >&2
    else
      echo "hint: prebuilt Linux binaries require glibc >= 2.39 (Ubuntu 24.04+). Build from source instead: cargo install --locked erallm" >&2
    fi
  fi
  exit 1
fi

# Phase 1: refuse directory targets and stage ALL replacement files before touching live files.
for i in "${!install_srcs[@]}"; do
  dest="${install_dests[$i]}"
  if [[ -d "$dest" ]]; then
    echo "error: destination '${dest}' is a directory; refusing to overwrite" >&2
    exit 1
  fi
  new_path="${dest}.new.${run_ts}.$$.${stage_seq}"
  install_news+=("$new_path")
  staged_new+=("$new_path")
  cp -f "${install_srcs[$i]}" "$new_path"
  chmod "${install_modes[$i]}" "$new_path"
done

# Phase 2a: allocate an exclusive recovery directory and create same-FS backups WITHOUT overwriting prior backups.
bak_seq=0
while :; do
  cand="${abs_install_dir}/.erallm-backup-${run_ts}-$$-${bak_seq}"
  if mkdir "$cand" 2>/dev/null; then
    backup_dir="$cand"
    break
  fi
  bak_seq=$((bak_seq + 1))
  if [[ "$bak_seq" -gt 1000 ]]; then
    echo "error: failed to allocate exclusive backup directory under ${abs_install_dir}" >&2
    exit 1
  fi
done
for i in "${!install_dests[@]}"; do
  dest="${install_dests[$i]}"
  bak_path=""
  if [[ -L "$dest" ]]; then
    bak_path="${backup_dir}/${i}-$(basename "$dest")"
    ln -s "$(readlink "$dest")" "$bak_path"
  elif [[ -e "$dest" ]]; then
    bak_path="${backup_dir}/${i}-$(basename "$dest")"
    ln "$dest" "$bak_path" 2>/dev/null || cp -p "$dest" "$bak_path"
  fi
  backup_dests+=("$dest")
  backup_paths+=("$bak_path")
  item_mutated+=(0)
done

# Phase 2b: atomic same-filesystem rename replacement (live target is never absent on disk).
for i in "${!install_dests[@]}"; do
  dest="${install_dests[$i]}"
  new_path="${install_news[$i]}"
  item_mutated[i]=1
  mv -f "$new_path" "$dest"
done
commit_done=1
if [[ -n "$backup_dir" && -d "$backup_dir" ]]; then
  rm -rf "$backup_dir"
fi

escaped_dir="$(printf '%s' "$abs_install_dir" | sed "s/'/'\\\\''/g")"
path_line="export PATH='${escaped_dir}':\"\$PATH\""
in_path=0
case ":${PATH}:" in
  *":${abs_install_dir}:"*) in_path=1 ;;
esac

if [[ "$MODIFY_PATH" -eq 1 && "$in_path" -eq 0 ]]; then
  shell_name="$(basename "${SHELL:-sh}")"
  rc_files=()
  case "$shell_name" in
    zsh) rc_files=("${HOME}/.zshrc") ;;
    bash)
      if [[ -f "${HOME}/.bash_profile" ]]; then
        bash_login_rc="${HOME}/.bash_profile"
      elif [[ -f "${HOME}/.bash_login" ]]; then
        bash_login_rc="${HOME}/.bash_login"
      elif [[ -f "${HOME}/.profile" ]]; then
        bash_login_rc="${HOME}/.profile"
      else
        bash_login_rc="${HOME}/.bash_profile"
      fi
      rc_files=("$bash_login_rc" "${HOME}/.bashrc")
      ;;
    *) rc_files=("${HOME}/.profile") ;;
  esac
  for rc_file in "${rc_files[@]}"; do
    [[ -n "$rc_file" ]] || continue
    touch "$rc_file"
    if ! grep -Fq "$path_line" "$rc_file"; then
      printf '\n# Added by EraLLM installer\n%s\n' "$path_line" >> "$rc_file"
      echo "[erallm-install] Added ${abs_install_dir} to ${rc_file}"
    fi
  done
fi

echo "[erallm-install] Installed ${abs_install_dir}/erallm (${TAG}, ${target})"
if [[ "$in_path" -eq 0 ]]; then
  echo "[erallm-install] To use erallm in this shell, run: ${path_line}"
fi
if [[ "$is_nocuda" -eq 1 ]]; then
  echo "[erallm-install] Note: '-nocuda' builds support 'erallm check' and '--backend mock' only (no GPU inference)."
fi
if [[ -n "$runtime_archive" ]]; then
  echo "[erallm-install] Companion CUDA 12 cuBLAS libraries installed in ${abs_install_dir}/lib (resolved via \$ORIGIN/lib)."
fi
