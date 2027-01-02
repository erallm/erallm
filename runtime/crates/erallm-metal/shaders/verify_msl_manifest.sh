#!/usr/bin/env bash
# 0-GPU MSL audit: dump both architecture presets, hash all 48 shader files,
# compare against MSL_MANIFEST.sha256, and compile each file offline.
# Usage: verify_msl_manifest.sh [path/to/erallm] (default: target/release/erallm)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
bin="${1:-$repo/target/release/erallm}"
if [ ! -x "$bin" ]; then
  echo "verify_msl_manifest: executable not found: $bin" >&2
  exit 1
fi
audit_base="$repo/target/ref_audit"
created_audit_base=0
if [ ! -d "$audit_base" ]; then
  mkdir -p "$audit_base"
  created_audit_base=1
fi
root="$audit_base/msl_verify.$$"
cleanup() {
  rm -rf "$root"
  if [ "$created_audit_base" -eq 1 ]; then
    rmdir "$audit_base" 2>/dev/null || true
  fi
}
trap cleanup EXIT
rm -rf "$root"
mkdir -p "$root/shaders" "$root/air"
"$bin" check --dump-msl "$root/qwen4_35b" --arch qwen4-35b >/dev/null
"$bin" check --dump-msl "$root/qwen3_8" --arch qwen3.8 >/dev/null
cp "$here"/*.metal "$root/shaders/"
grep -v '^#' "$here/MSL_MANIFEST.sha256" > "$root/expected.sha256"
awk '{print $2}' "$root/expected.sha256" | LC_ALL=C sort > "$root/manifest_paths.txt"
awk '{print $2}' "$root/expected.sha256" | LC_ALL=C sort -u > "$root/manifest_paths_uniq.txt"
if ! cmp -s "$root/manifest_paths.txt" "$root/manifest_paths_uniq.txt"; then
  echo "manifest FAIL: duplicate paths in MSL_MANIFEST.sha256" >&2
  exit 1
fi
(cd "$root" && find qwen4_35b qwen3_8 shaders -type f -name '*.metal' | LC_ALL=C sort) > "$root/discovered_paths.txt"
if ! diff -u "$root/manifest_paths.txt" "$root/discovered_paths.txt"; then
  echo "manifest FAIL: discovered .metal files do not match MSL_MANIFEST.sha256" >&2
  exit 1
fi
(cd "$root" && shasum -a 256 -c expected.sha256 --quiet)
echo "sha256: $(wc -l < "$root/expected.sha256" | tr -d ' ') files match"
compile_one() {
  local rel="$1" extra=()
  case "$(basename "$rel" .metal)" in gdnw | main) extra=(-Wno-unused-parameter) ;; esac
  if ! xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -Werror -fno-fast-math \
    "${extra[@]+"${extra[@]}"}" -c "$root/$rel" -o "$root/air/${rel//\//_}.air"; then
    echo "compile FAIL: $rel" >&2
    return 1
  fi
}
export -f compile_one
export root
fail=0
awk '{print $2}' "$root/expected.sha256" |
  xargs -P "$(sysctl -n hw.ncpu)" -I{} bash -c 'compile_one "$1"' _ {} || fail=1
[ "$fail" -eq 0 ] && echo "xcrun metal: all files compile with -Werror"
exit "$fail"
