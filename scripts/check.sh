#!/usr/bin/env bash
# Unified 0-GPU local & CI verification entry point for EraLLM.
# Usage:
#   ./scripts/check.sh fast   # Pre-commit / quick check (format, lint, hygiene, typecheck)
#   ./scripts/check.sh full   # Complete local CI gate (adds DAG, clippy, rustdoc, tests, conformance)
set -euo pipefail

MODE="${1:-fast}"
case "$MODE" in
  fast|full) ;;
  *) echo "Usage: $0 [fast|full]" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p target/ref_audit

py_ok() {
  "$1" -c 'import sys, tomllib; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

find_python() {
  local c resolved
  for c in "${ERALLM_PYTHON:-}" "$ROOT/.venv/bin/python" python3 python3.13 python3.12 python3.11; do
    [[ -n "$c" ]] || continue
    resolved="$(command -v "$c" 2>/dev/null || true)"
    [[ -n "$resolved" ]] && py_ok "$resolved" && { echo "$resolved"; return 0; }
  done
  if command -v uv >/dev/null 2>&1; then
    c="$(uv python find '>=3.11' 2>/dev/null || true)"
    [[ -n "$c" ]] && py_ok "$c" && { echo "$c"; return 0; }
  fi
  return 1
}

PY="$(find_python)" || { echo "ERROR: Python >= 3.11 required" >&2; exit 1; }
echo "[check] mode=$MODE python=$PY"

# Independent checks run at the same time. Each writes its own log, printed in a fixed order, and
# every failure is reported.
LOGS="$ROOT/target/ref_audit/check.$$"
mkdir -p "$LOGS"
names=()
pids=()
cleanup() {
  local p
  for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2>/dev/null || true; done
  rm -rf "$LOGS"
}
trap cleanup EXIT
start() {
  ( set -euo pipefail; "$1" ) >"$LOGS/$1.log" 2>&1 &
  names+=("$1")
  pids+=("$!")
}
finish() {
  local i failed=""
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || failed="$failed ${names[$i]}"
    cat "$LOGS/${names[$i]}.log"
  done
  names=()
  pids=()
  if [[ -n "$failed" ]]; then
    echo "[check] FAILED:$failed" >&2
    exit 1
  fi
}

# 1. Generated format tables, hygiene, lockstep version & surface contract checks
policy() {
  "$PY" scripts/gen_format.py --check
  for sub in config forbid-unsafe no-python py-imports filesize; do
    "$PY" scripts/hygiene_checks.py "$sub" "$ROOT"
  done
  "$PY" scripts/release.py check "$ROOT"
  "$PY" scripts/surface_checks.py commands --check "$ROOT"
  "$PY" scripts/surface_checks.py terms "$ROOT"
  "$PY" scripts/metrics_checks.py check "$ROOT"
  "$PY" scripts/release.py self-test
  "$PY" scripts/surface_checks.py self-test
  "$PY" scripts/gen_sbom.py --self-test --repo "$ROOT"
  "$PY" scripts/gen_manifests.py self-test "$ROOT"
  "$PY" scripts/reconcile_release_assets.py --self-test
  "$PY" scripts/audit_python_deps.py --self-test
  "$PY" scripts/check_links.py --self-test "$ROOT"
  "$PY" scripts/check_links.py "$ROOT"
  if [[ -d "$ROOT/website/dist/client" ]]; then
    "$PY" scripts/surface_checks.py site-commands "$ROOT/website/dist/client" --lock "$ROOT/docs/contract/commands.lock"
    "$PY" scripts/surface_checks.py site-content "$ROOT/website/dist/client" --repo "$ROOT"
  fi
}
privacy() { "$PY" scripts/hygiene_checks.py privacy "$ROOT"; }
metrics_self_test() { "$PY" scripts/metrics_checks.py self-test; }

# 2. Rust formatting
rust_format() { cargo fmt --all -- --check; }

# 3. Python lint, format, and static typing (via uv workspace)
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv not found (required for Python workspace checks)" >&2
  exit 1
fi
python_lint() {
  uv run ruff format --check
  uv run ruff check
}
python_types() { uv run pyright --threads 4; }

# 4. Mandatory clang-format check (pinned PyPI wheel version)
cxx_format() {
  CLANG_FORMAT_VERSION="19.1.7"
  cxx_files=()
  while IFS= read -r f; do
    cxx_files+=("$f")
  done < <(find format runtime quant -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' \) ! -path '*/target/*')
  if (( ${#cxx_files[@]} == 0 )); then
    echo "ERROR: expected at least one C++/CUDA file under format/, runtime/, or quant/" >&2
    exit 1
  fi
  cf_cmd=()
  if command -v clang-format >/dev/null 2>&1; then
    cf_ver="$(clang-format --version 2>/dev/null || true)"
    case "$cf_ver" in
      *"version ${CLANG_FORMAT_VERSION}"*) cf_cmd=(clang-format) ;;
    esac
  fi
  if (( ${#cf_cmd[@]} == 0 )); then
    if command -v uvx >/dev/null 2>&1; then
      cf_cmd=(uvx "clang-format==${CLANG_FORMAT_VERSION}")
    else
      echo "ERROR: clang-format==${CLANG_FORMAT_VERSION} required (install via uvx or uv tool install clang-format==${CLANG_FORMAT_VERSION})" >&2
      exit 1
    fi
  fi
  cf_ver="$("${cf_cmd[@]}" --version)"
  case "$cf_ver" in
    *"version ${CLANG_FORMAT_VERSION}"*) ;;
    *) echo "ERROR: expected clang-format ${CLANG_FORMAT_VERSION}, got: $cf_ver" >&2; exit 1 ;;
  esac
  "${cf_cmd[@]}" --dry-run --Werror "${cxx_files[@]}"
  echo "[clang-format] ok: ${#cxx_files[@]} C++/CUDA file(s) formatted (v${CLANG_FORMAT_VERSION})"
}

for check in policy privacy metrics_self_test rust_format python_lint python_types cxx_format; do
  start "$check"
done
finish

if [[ "$MODE" == "fast" ]]; then
  echo "[check] PASS (fast)"
  exit 0
fi

# 5. Full gate: DAG + self-test + Rust clippy/doc/test + Python lock/pytest + CLI conformance
"$PY" scripts/hygiene_checks.py dag "$ROOT"
"$PY" scripts/hygiene_checks.py self-test "$ROOT"
"$PY" scripts/commit_check.py --self-test

# Python tests that do not call cargo run beside the cargo steps, which share one build lock.
python_tests() {
  uv lock --check
  uv run pytest -m "not gpu and not torch and not rust_cli"
}
start python_tests

cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p erallm-cuda --features cuda --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps
cargo test --locked --workspace

finish
uv run pytest -m "rust_cli and not gpu and not torch"

# 6. Cross-language CLI conformance against checked-in minimal checkpoint
cargo run --locked --quiet --bin erallm -- check --checkpoint format/vectors/minimal_checkpoint --json \
  > target/ref_audit/conformance_cli.json
"$PY" -c '
import json, pathlib
d = json.loads(pathlib.Path("target/ref_audit/conformance_cli.json").read_text())
assert d["status"] == "ok" and d["format"] == "erallm-checkpoint" and d["tensor_count"] == 1, d
print("[conformance-cli] ok:", d["format"], d["architecture"], "tensors=", d["tensor_count"])
'

# 7. Optional cargo-deny and actionlint when installed locally (mandatory in CI)
if cargo deny --version >/dev/null 2>&1; then
  cargo deny check
fi
if command -v actionlint >/dev/null 2>&1; then
  actionlint
fi

echo "[check] PASS (full)"
