#!/usr/bin/env python3
"""Deterministic CycloneDX 1.5 SBOM generator for EraLLM releases (Python 3.11+ stdlib).

Extracts exact locked Rust crates (`Cargo.lock`), Python packages (`uv.lock`), and pinned
native NVIDIA CUDA 12.8.1 redist archives (`scripts/setup_linux_cuda.sh` &
`scripts/setup_windows_cuda.ps1`) with their real per-component versions into a verifiable
CycloneDX 1.5 JSON document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

CUDA_TOOLKIT_VERSION = "12.8.1"
CUDA_LINUX_RE = re.compile(
    r'"(cuda_cudart|cuda_nvcc|libcublas|cuda_cccl)\|([^|]+)\|([0-9a-f]{64})"'
)
CUDA_WIN_BLOCK_RE = re.compile(
    r'Name\s*=\s*"([^"]+)"\s+RelUrl\s*=\s*"([^"]+)"\s+Sha256\s*=\s*"([0-9a-f]{64})"',
    re.DOTALL,
)
CUDA_COMP_VER_RE = re.compile(r"-([0-9]+(?:\.[0-9]+)+)-archive\.")


def _parse_cuda_component_version(name: str, rel_url: str) -> str:
    m = CUDA_COMP_VER_RE.search(rel_url)
    if not m:
        raise ValueError(f"unable to parse NVIDIA component version for `{name}` from `{rel_url}`")
    return m.group(1)


def _extract_cuda_components(root: Path) -> list[dict[str, Any]]:
    comps: list[dict[str, Any]] = []
    linux_sh = root / "scripts/setup_linux_cuda.sh"
    if linux_sh.is_file():
        for name, rel_url, sha in CUDA_LINUX_RE.findall(linux_sh.read_text(encoding="utf-8")):
            comp_ver = _parse_cuda_component_version(name, rel_url)
            comps.append(
                {
                    "type": "library",
                    "name": f"nvidia-{name}-linux-x86_64",
                    "version": comp_ver,
                    "purl": f"pkg:generic/nvidia/{name}@{comp_ver}?arch=x86_64&os=linux",
                    "hashes": [{"alg": "SHA-256", "content": sha}],
                    "properties": [
                        {"name": "erallm:cuda_toolkit_version", "value": CUDA_TOOLKIT_VERSION},
                        {"name": "erallm:cuda_redist_path", "value": rel_url},
                    ],
                }
            )
    win_ps = root / "scripts/setup_windows_cuda.ps1"
    if win_ps.is_file():
        for name, rel_url, sha in CUDA_WIN_BLOCK_RE.findall(win_ps.read_text(encoding="utf-8")):
            comp_ver = _parse_cuda_component_version(name, rel_url)
            comps.append(
                {
                    "type": "library",
                    "name": f"nvidia-{name}-windows-x86_64",
                    "version": comp_ver,
                    "purl": f"pkg:generic/nvidia/{name}@{comp_ver}?arch=x86_64&os=windows",
                    "hashes": [{"alg": "SHA-256", "content": sha}],
                    "properties": [
                        {"name": "erallm:cuda_toolkit_version", "value": CUDA_TOOLKIT_VERSION},
                        {"name": "erallm:cuda_redist_path", "value": rel_url},
                    ],
                }
            )
    comps.sort(key=lambda c: c["name"])
    return comps


def build_sbom(root: Path, version: str | None = None) -> dict[str, Any]:
    cargo_toml = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    ver = version or str(cargo_toml["workspace"]["package"]["version"])

    components: list[dict[str, Any]] = []
    cargo_lock = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))
    for pkg in sorted(
        cargo_lock.get("package", []),
        key=lambda p: (str(p.get("name", "")), str(p.get("version", ""))),
    ):
        name = str(pkg["name"])
        pver = str(pkg["version"])
        entry: dict[str, Any] = {
            "type": "library",
            "name": name,
            "version": pver,
            "purl": f"pkg:cargo/{name}@{pver}",
        }
        if isinstance(csum := pkg.get("checksum"), str) and len(csum) == 64:
            entry["hashes"] = [{"alg": "SHA-256", "content": csum}]
        components.append(entry)

    uv_lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    for pkg in sorted(
        uv_lock.get("package", []),
        key=lambda p: (str(p.get("name", "")), str(p.get("version", ""))),
    ):
        name = str(pkg["name"])
        pver = str(pkg.get("version", "0.0.0"))
        components.append(
            {
                "type": "library",
                "name": name,
                "version": pver,
                "purl": f"pkg:pypi/{name}@{pver}",
            }
        )

    components.extend(_extract_cuda_components(root))

    # Deterministic URN derived from component inventory so builds are byte-reproducible.
    digest = hashlib.sha256(
        json.dumps({"ver": ver, "n": len(components)}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    serial = (
        f"urn:uuid:{digest[:8]}-{digest[8:12]}-4{digest[13:16]}-8{digest[17:20]}-{digest[20:32]}"
    )

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "erallm",
                "version": ver,
                "licenses": [{"license": {"id": "Apache-2.0"}}],
                "purl": f"pkg:cargo/erallm@{ver}",
            }
        },
        "components": components,
    }


def run_self_test(root: Path) -> int:
    bom1 = build_sbom(root)
    bom2 = build_sbom(root)
    assert bom1 == bom2, "SBOM generation must be deterministic"
    assert bom1["bomFormat"] == "CycloneDX" and bom1["specVersion"] == "1.5"
    purls = {c["purl"] for c in bom1["components"]}
    assert any(p.startswith("pkg:cargo/erallm@") for p in purls)
    assert any(p.startswith("pkg:pypi/erallm-format@") for p in purls)

    by_name = {
        c["name"]: c for c in bom1["components"] if c["purl"].startswith("pkg:generic/nvidia/")
    }
    assert len(by_name) == 8, f"expected 8 pinned NVIDIA CUDA components, got {len(by_name)}"

    linux_expected = {
        name: (_parse_cuda_component_version(name, rel_url), sha)
        for name, rel_url, sha in CUDA_LINUX_RE.findall(
            (root / "scripts/setup_linux_cuda.sh").read_text(encoding="utf-8")
        )
    }
    win_expected = {
        name: (_parse_cuda_component_version(name, rel_url), sha)
        for name, rel_url, sha in CUDA_WIN_BLOCK_RE.findall(
            (root / "scripts/setup_windows_cuda.ps1").read_text(encoding="utf-8")
        )
    }
    assert len(linux_expected) == 4 and len(win_expected) == 4

    for os_name, expected in (("linux", linux_expected), ("windows", win_expected)):
        for comp, (exp_ver, exp_sha) in expected.items():
            key = f"nvidia-{comp}-{os_name}-x86_64"
            assert key in by_name, f"missing SBOM component {key}"
            entry = by_name[key]
            assert entry["version"] == exp_ver and entry["version"] != CUDA_TOOLKIT_VERSION, entry
            assert entry["purl"] == f"pkg:generic/nvidia/{comp}@{exp_ver}?arch=x86_64&os={os_name}"
            assert entry["hashes"] == [{"alg": "SHA-256", "content": exp_sha}]
            props = {p["name"]: p["value"] for p in entry.get("properties", [])}
            assert props.get("erallm:cuda_toolkit_version") == CUDA_TOOLKIT_VERSION

    print(
        f"[gen-sbom] ok: deterministic CycloneDX 1.5 SBOM "
        f"({len(bom1['components'])} components, 8/8 NVIDIA component versions & digests verified)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EraLLM CycloneDX 1.5 SBOM generator")
    p.add_argument("--repo", default=".")
    p.add_argument("--version", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    root = Path(args.repo).resolve()
    if args.self_test:
        return run_self_test(root)
    bom = build_sbom(root, version=args.version)
    rendered = json.dumps(bom, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"[gen-sbom] wrote {args.out} ({len(bom['components'])} components)")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
