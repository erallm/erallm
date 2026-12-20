#!/usr/bin/env python3
"""Generate and verify checked-in trellis-w15 tables from format/codecs/trellis-w15/table.json.

Usage:
    python3 scripts/gen_format.py          # regenerate checked-in files
    python3 scripts/gen_format.py --check  # fail closed if any generated file drifted
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TABLE_JSON = ROOT / "format/codecs/trellis-w15/table.json"
OUT_RUST = ROOT / "format/rust/src/trellis_w15_table.rs"
OUT_PY = ROOT / "format/python/src/erallm_format/_trellis_w15_table.py"
OUT_CUDA = ROOT / "runtime/crates/erallm-cuda/csrc/include/trellis_w15_table.cuh"
CUDA_GEMV_CORE = ROOT / "runtime/crates/erallm-cuda/csrc/src/trellis_gemv_core.cuh"

# Immutable v1 `trellis-w15` identity constants (ADR-0003): any change requires a new codec ID.
PINNED_CODEC_ID = "trellis-w15"
PINNED_WINDOW_BITS = 15
PINNED_N_LO = 16
PINNED_N_HI = 128
PINNED_DIGEST_SHA256 = "37f724318112c5fe1a586c3de2cc7f59fc3a9d7fc00ec0f703baecb7cb9b54cf"
PINNED_DIGEST_PREFIX = "37f72431"

_CUDA_CASE_RE = re.compile(
    r"case\s+(\d+)u\s*:\s*return\s*\{\s*0x([0-9A-Fa-f]+)u\s*,\s*0x([0-9A-Fa-f]+)u\s*\}\s*;"
)


def load_and_verify() -> dict[str, Any]:
    data = json.loads(TABLE_JSON.read_text(encoding="utf-8"))
    if data.get("codec") != PINNED_CODEC_ID:
        raise ValueError(
            f"{TABLE_JSON}: codec {data.get('codec')!r} != pinned {PINNED_CODEC_ID!r} "
            "(ADR-0003: allocate a new codec ID instead of mutating trellis-w15)"
        )
    wb = data.get("window_bits")
    if isinstance(wb, bool) or wb != PINNED_WINDOW_BITS:
        raise ValueError(
            f"{TABLE_JSON}: window_bits={wb!r} != pinned {PINNED_WINDOW_BITS} "
            "(ADR-0003: 16-bit windows are forbidden under trellis-w15; allocate a new codec ID)"
        )
    if data.get("n_lo") != PINNED_N_LO or data.get("n_hi") != PINNED_N_HI:
        raise ValueError(
            f"{TABLE_JSON}: rate range {data.get('n_lo')}..={data.get('n_hi')} "
            f"!= pinned {PINNED_N_LO}..={PINNED_N_HI}"
        )
    rows = data["rows"]
    if len(rows) != 57:
        raise ValueError(f"expected 57 rows in {TABLE_JSON}, got {len(rows)}")
    for idx, r in enumerate(rows):
        expected_n = PINNED_N_LO + 2 * idx
        if int(r["n"]) != expected_n:
            raise ValueError(f"{TABLE_JSON}: row {idx} n={r['n']} != expected {expected_n}")
    canonical = "".join(
        f"{int(r['n'])},{int(r['mult'], 16):08x},{int(r['mask'], 16):08x}\n" for r in rows
    )
    sha = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    if sha != data["digest_sha256"]:
        raise ValueError(f"table.json digest mismatch: got {sha}, recorded {data['digest_sha256']}")
    if sha != PINNED_DIGEST_SHA256 or data["digest_prefix"] != PINNED_DIGEST_PREFIX:
        raise ValueError(
            f"trellis-w15 digest {sha} / prefix {data['digest_prefix']!r} != pinned "
            f"{PINNED_DIGEST_SHA256} / {PINNED_DIGEST_PREFIX!r} (ADR-0003)"
        )
    if not sha.startswith(data["digest_prefix"]):
        raise ValueError(f"digest prefix mismatch: {sha} vs {data['digest_prefix']}")
    return data


def verify_cuda_switch_table(data: dict[str, Any]) -> list[str]:
    """Verify the inline 57-row switch in `trellis_gemv_core.cuh` matches `table.json` without nvcc."""
    errors: list[str] = []
    if not CUDA_GEMV_CORE.is_file():
        return [f"missing CUDA table file: {CUDA_GEMV_CORE.relative_to(ROOT)}"]
    text = CUDA_GEMV_CORE.read_text(encoding="utf-8")
    m_fn = re.search(
        r"constexpr\s+HashRow\s+hash_row_at\s*\(\s*uint32_t\s+n\s*\)\s*\{(.*?)\n\}",
        text,
        re.DOTALL,
    )
    if m_fn is None:
        return [f"{CUDA_GEMV_CORE.relative_to(ROOT)}: missing `hash_row_at` switch"]
    got = [
        (int(n), int(mult, 16), int(mask, 16))
        for n, mult, mask in _CUDA_CASE_RE.findall(m_fn.group(1))
    ]
    expected = [(int(r["n"]), int(r["mult"], 16), int(r["mask"], 16)) for r in data["rows"]]
    if len(got) != len(expected):
        errors.append(
            f"{CUDA_GEMV_CORE.relative_to(ROOT)}: found {len(got)} hash_row_at cases, expected {len(expected)}"
        )
        return errors
    for (gn, gmu, gma), (en, emu, ema) in zip(got, expected, strict=True):
        if (gn, gmu, gma) != (en, emu, ema):
            errors.append(
                f"{CUDA_GEMV_CORE.relative_to(ROOT)}: hash_row_at({en}) drifted: "
                f"got ({gn}, 0x{gmu:08x}, 0x{gma:08x}) != expected ({en}, 0x{emu:08x}, 0x{ema:08x})"
            )
    if "static_assert(hash_rows_match_generated_table()" not in text:
        errors.append(
            f"{CUDA_GEMV_CORE.relative_to(ROOT)}: missing static_assert(hash_rows_match_generated_table())"
        )
    return errors


def fmt_rust_u32(val: int) -> str:
    h = f"{val:08x}"
    return f"0x{h[:4]}_{h[4:]}"


def render_rust(data: dict[str, Any]) -> str:
    rows = data["rows"]
    assert isinstance(rows, list)
    digest_sha = str(data["digest_sha256"])
    digest_prefix = str(data["digest_prefix"])
    digest_u32 = int(digest_prefix, 16)
    lines = [
        "// @generated by scripts/gen_format.py from format/codecs/trellis-w15/table.json.",
        "// Do not edit by hand; run `python3 scripts/gen_format.py` to update.",
        "",
        "/// Sliding window width in bits (`w15`, 16-bit windows are forbidden).",
        f"pub const WINDOW_BITS: u32 = {int(data['window_bits'])};",
        "/// Bitmask for a 15-bit trellis codeword window.",
        "pub const WINDOW_MASK: u32 = (1u32 << WINDOW_BITS) - 1;",
        "/// Lowest even trellis rate `n` in [`TRELLIS_W15_TABLE`].",
        f"pub const RATE_N_LO: usize = {int(data['n_lo'])};",
        "/// Highest even trellis rate `n` in [`TRELLIS_W15_TABLE`].",
        f"pub const RATE_N_HI: usize = {int(data['n_hi'])};",
        "/// Full SHA-256 digest of the canonical `trellis-w15` codebook CSV.",
        "pub const CODEBOOK_DIGEST_SHA256: &str =",
        f'    "{digest_sha}";',
        "/// Pinned 8-hex prefix of [`CODEBOOK_DIGEST_SHA256`].",
        f'pub const CODEBOOK_DIGEST_PREFIX: &str = "{digest_prefix}";',
        "/// Numeric form of [`CODEBOOK_DIGEST_PREFIX`] embedded in `Q4PLES1` headers.",
        f"pub const CODEBOOK_DIGEST_U32: u32 = {fmt_rust_u32(digest_u32)};",
        "",
        "/// Exact 57-row `(mult, mask)` codebook table for `trellis-w15`, even `n = 16..=128`.",
        "pub const TRELLIS_W15_TABLE: [(u32, u32); 57] = [",
    ]
    for r in rows:
        n = int(r["n"])
        mult = int(r["mult"], 16)
        mask = int(r["mask"], 16)
        lines.append(f"    ({fmt_rust_u32(mult)}, {fmt_rust_u32(mask)}), // n={n}")
    lines.append("];")
    lines.append("")
    return "\n".join(lines)


def render_python(data: dict[str, Any]) -> str:
    rows = data["rows"]
    assert isinstance(rows, list)
    lines = [
        "# @generated by scripts/gen_format.py from format/codecs/trellis-w15/table.json.",
        "# Do not edit by hand; run `python3 scripts/gen_format.py` to update.",
        '"""Generated canonical `trellis-w15` codebook constants."""',
        "",
        "from __future__ import annotations",
        "",
        f'CODEC_ID: str = "{data["codec"]}"',
        f"WINDOW_BITS: int = {int(data['window_bits'])}",
        "WINDOW_MASK: int = (1 << WINDOW_BITS) - 1",
        f"RATE_N_LO: int = {int(data['n_lo'])}",
        f"RATE_N_HI: int = {int(data['n_hi'])}",
        f'CODEBOOK_DIGEST_SHA256: str = "{data["digest_sha256"]}"',
        f'CODEBOOK_DIGEST_PREFIX: str = "{data["digest_prefix"]}"',
        f"CODEBOOK_DIGEST_U32: int = 0x{str(data['digest_prefix']).upper()}",
        "",
        "TRELLIS_W15_TABLE: tuple[tuple[int, int], ...] = (",
    ]
    for r in rows:
        n = int(r["n"])
        mult = int(r["mult"], 16)
        mask = int(r["mask"], 16)
        lines.append(f"    (0x{mult:08X}, 0x{mask:08X}),  # n={n}")
    lines.append(")")
    lines.append("")
    return "\n".join(lines)


def render_cuda(data: dict[str, Any]) -> str:
    rows = data["rows"]
    assert isinstance(rows, list)
    lines = [
        "// @generated by scripts/gen_format.py from format/codecs/trellis-w15/table.json.",
        "// Do not edit by hand; run `python3 scripts/gen_format.py` to update.",
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace erallm {",
        "namespace format {",
        "",
        f"inline constexpr uint32_t kTrellisW15WindowBits = {int(data['window_bits'])}u;",
        "inline constexpr uint32_t kTrellisW15WindowMask = (1u << kTrellisW15WindowBits) - 1u;",
        f"inline constexpr size_t kTrellisW15RateLo = {int(data['n_lo'])};",
        f"inline constexpr size_t kTrellisW15RateHi = {int(data['n_hi'])};",
        f"inline constexpr uint32_t kTrellisW15DigestU32 = 0x{data['digest_prefix']}u;",
        "inline constexpr size_t kTrellisW15RowCount = 57;",
        "",
        "struct TrellisW15Row {",
        "  uint32_t mult;",
        "  uint32_t mask;",
        "};",
        "",
        "inline constexpr TrellisW15Row kTrellisW15Table[kTrellisW15RowCount] = {",
    ]
    for r in rows:
        n = int(r["n"])
        mult = int(r["mult"], 16)
        mask = int(r["mask"], 16)
        lines.append(f"    {{0x{mult:08x}u, 0x{mask:08x}u}},  // n={n}")
    lines.extend(["};", "", "}  // namespace format", "}  // namespace erallm", ""])
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify generated files match table.json")
    args = ap.parse_args(argv)

    data = load_and_verify()
    outputs = [
        (OUT_RUST, render_rust(data)),
        (OUT_PY, render_python(data)),
        (OUT_CUDA, render_cuda(data)),
    ]
    drifted: list[Path] = []
    for path, content in outputs:
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                drifted.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    if drifted:
        for p in drifted:
            print(f"[gen-format] FAIL: drifted generated file: {p.relative_to(ROOT)}")
        return 1
    cuda_errors = verify_cuda_switch_table(data)
    if cuda_errors:
        for err in cuda_errors:
            print(f"[gen-format] FAIL: {err}")
        return 1
    mode = "verified" if args.check else "generated"
    print(f"[gen-format] ok: {mode} {len(outputs)} files from {TABLE_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
