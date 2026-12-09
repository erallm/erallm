#!/usr/bin/env bash
# Install website dependencies outside the scanned tree.
# The repo privacy scan (scripts/hygiene_checks.py) walks every directory except target/,
# so the real install root is ../target/website and website/node_modules, website/dist and
# website/.void (Void codegen, which embeds absolute paths) are symlinks into it.
# Never run npm install directly in website/: npm replaces the symlink. npm run is fine.
#   ./bootstrap.sh                 install from package-lock.json
#   ./bootstrap.sh <npm args...>   e.g. ./bootstrap.sh install -D --save-exact vitest@4
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE="$(mkdir -p "$HERE/../target/website/dist" "$HERE/../target/website/gen/.void" && cd "$HERE/../target/website" && pwd)"
for d in node_modules dist .void; do
  if [[ -e "$HERE/$d" && ! -L "$HERE/$d" ]]; then
    echo "error: $HERE/$d is a real directory; move it to $STORE first" >&2
    exit 1
  fi
done
cp "$HERE/package.json" "$STORE/"
[[ -f "$HERE/package-lock.json" ]] && cp "$HERE/package-lock.json" "$STORE/"
cd "$STORE"
if (( $# == 0 )); then npm ci --no-audit --no-fund; else npm --no-audit --no-fund "$@"; fi
cp "$STORE/package.json" "$STORE/package-lock.json" "$HERE/"
ln -sfn "$STORE/node_modules" "$HERE/node_modules"
ln -sfn "$STORE/dist" "$HERE/dist"
ln -sfn "$STORE/gen/.void" "$HERE/.void"
