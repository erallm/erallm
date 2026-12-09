#!/usr/bin/env bash
# 0-GPU MSL audit: dump both architecture presets, hash all 44 shader files,
# compare against MSL_MANIFEST.sha256, and compile each file offline.
# Usage: verify_msl_manifest.sh [path/to/erallm] (default: target/release/erallm)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
bin="${1:-$repo/target/release/erallm}"
root="$repo/target/ref_audit/msl_verify"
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
fail=0
while read -r _ rel; do
  extra=()
  case "$(basename "$rel" .metal)" in gdnw | main) extra=(-Wno-unused-parameter) ;; esac
  if ! xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -Werror -fno-fast-math \
    "${extra[@]+"${extra[@]}"}" -c "$root/$rel" -o "$root/air/${rel//\//_}.air"; then
    echo "compile FAIL: $rel" >&2
    fail=1
  fi
done < "$root/expected.sha256"
[ "$fail" -eq 0 ] && echo "xcrun metal: all files compile with -Werror"
exit "$fail"
