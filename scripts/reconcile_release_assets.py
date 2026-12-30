#!/usr/bin/env python3
"""Safe GitHub Release asset reconciliation & ADR-0005/0007 promotion guard (stdlib only).

Used by `.github/workflows/release-binaries.yml` when re-running a release tag:
1. Fails closed if an existing promoted (`prerelease == false`) release lacks verified
   device gate receipts (`--gate-ready false`).
2. For each local release asset:
   - If absent remotely, schedules it for upload (without `--clobber`).
   - If present remotely, verifies `state == "uploaded"`, `size > 0`, and exact SHA-256
     match (using the GitHub API `digest` field when present, or downloading the remote
     asset bytes when `digest` is null/absent; fails closed on download failure or mismatch).
   - Skips uploading already-matching assets so immutable release assets are never clobbered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

FetchBytesFn = Callable[[str, dict[str, str], float], tuple[int, bytes]]


def _default_fetch_bytes(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() if exc.fp else b""
    except Exception:
        return 0, b""


def reconcile_existing_release(
    release_payload: dict[str, Any],
    local_assets: list[Path],
    *,
    gate_ready: bool,
    token: str = "",
    timeout: float = 60.0,
    fetch_bytes: FetchBytesFn | None = None,
) -> dict[str, Any]:
    """Compare local assets against an existing GitHub Release without blind overwrites."""
    fetcher = fetch_bytes or _default_fetch_bytes
    existing_prerelease = release_payload.get("prerelease")
    if existing_prerelease is False and not gate_ready:
        raise ValueError(
            "refusing to modify promoted non-prerelease without verified CUDA + Metal device gate receipts"
        )

    by_name = {
        a["name"]: a
        for a in release_payload.get("assets", [])
        if isinstance(a, dict) and isinstance(a.get("name"), str)
    }

    missing_assets: list[str] = []
    verified_existing: list[str] = []
    for path in local_assets:
        if not path.is_file():
            raise ValueError(f"local release asset missing: `{path}`")
        meta = by_name.get(path.name)
        if meta is None:
            missing_assets.append(str(path))
            continue

        state = meta.get("state")
        size = meta.get("size")
        if state != "uploaded" or not isinstance(size, int) or size <= 0:
            raise ValueError(
                f"remote asset `{path.name}` is incomplete (state={state!r}, size={size!r}); "
                "delete the corrupted asset manually before re-running"
            )

        local_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        api_digest = meta.get("digest")
        if isinstance(api_digest, str) and api_digest.startswith("sha256:"):
            remote_sha = api_digest.removeprefix("sha256:").lower()
        else:
            dl_url = str(meta.get("url") or meta.get("browser_download_url") or "").strip()
            if not dl_url:
                raise ValueError(
                    f"remote asset `{path.name}` lacks API digest and download URL; refusing blind overwrite"
                )
            headers = {
                "User-Agent": "erallm-release-reconcile/1.0 (+https://github.com/erallm/erallm)",
                "Accept": "application/octet-stream",
            }
            if token and "api.github.com" in dl_url:
                headers["Authorization"] = f"Bearer {token}"
            st, data = fetcher(dl_url, headers, timeout)
            if st != 200 or not data:
                raise ValueError(
                    f"failed to fetch remote asset `{path.name}` for SHA-256 verification (HTTP {st}); "
                    "refusing blind overwrite"
                )
            remote_sha = hashlib.sha256(data).hexdigest()

        if remote_sha != local_sha:
            raise ValueError(
                f"refusing to overwrite existing asset `{path.name}` with mismatched SHA-256 "
                f"(remote={remote_sha}, local={local_sha})"
            )
        verified_existing.append(path.name)

    return {
        "existing_prerelease": bool(existing_prerelease),
        "should_promote": bool(existing_prerelease) and gate_ready,
        "missing_assets": missing_assets,
        "verified_existing": verified_existing,
    }


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        a_file = d / "a.tar.gz"
        b_file = d / "b.tar.gz"
        a_bytes = b"asset-a-bytes"
        b_bytes = b"asset-b-bytes"
        a_file.write_bytes(a_bytes)
        b_file.write_bytes(b_bytes)
        a_sha = hashlib.sha256(a_bytes).hexdigest()

        # 1. Existing non-prerelease with gate_ready=False MUST fail closed.
        try:
            reconcile_existing_release(
                {"prerelease": False, "assets": []}, [a_file], gate_ready=False
            )
            raise AssertionError("expected failure on promoted release without receipts")
        except ValueError as exc:
            assert "promoted non-prerelease" in str(exc)

        # 2. Matching API digest skips upload; missing asset is queued; prerelease + gate_ready promotes.
        plan = reconcile_existing_release(
            {
                "prerelease": True,
                "assets": [
                    {
                        "name": "a.tar.gz",
                        "state": "uploaded",
                        "size": len(a_bytes),
                        "digest": f"sha256:{a_sha}",
                    }
                ],
            },
            [a_file, b_file],
            gate_ready=True,
        )
        assert plan["missing_assets"] == [str(b_file)]
        assert plan["verified_existing"] == ["a.tar.gz"]
        assert plan["should_promote"] is True

        # 3. Null API digest fetches remote bytes: matching bytes skip upload; mismatched bytes fail closed.
        plan_null_ok = reconcile_existing_release(
            {
                "prerelease": True,
                "assets": [
                    {
                        "name": "a.tar.gz",
                        "state": "uploaded",
                        "size": len(a_bytes),
                        "digest": None,
                        "browser_download_url": "https://example.invalid/a.tar.gz",
                    }
                ],
            },
            [a_file],
            gate_ready=False,
            fetch_bytes=lambda _u, _h, _t: (200, a_bytes),
        )
        assert plan_null_ok["missing_assets"] == [] and plan_null_ok["should_promote"] is False

        try:
            reconcile_existing_release(
                {
                    "prerelease": True,
                    "assets": [
                        {
                            "name": "a.tar.gz",
                            "state": "uploaded",
                            "size": len(a_bytes),
                            "digest": None,
                            "browser_download_url": "https://example.invalid/a.tar.gz",
                        }
                    ],
                },
                [a_file],
                gate_ready=False,
                fetch_bytes=lambda _u, _h, _t: (200, b"tampered-remote"),
            )
            raise AssertionError("expected mismatch failure on null digest fallback")
        except ValueError as exc:
            assert "mismatched SHA-256" in str(exc)

        # 4. Null API digest with HTTP download failure MUST fail closed (never clobber).
        try:
            reconcile_existing_release(
                {
                    "prerelease": True,
                    "assets": [
                        {
                            "name": "a.tar.gz",
                            "state": "uploaded",
                            "size": len(a_bytes),
                            "digest": None,
                            "browser_download_url": "https://example.invalid/a.tar.gz",
                        }
                    ],
                },
                [a_file],
                gate_ready=False,
                fetch_bytes=lambda _u, _h, _t: (502, b""),
            )
            raise AssertionError("expected download failure on null digest")
        except ValueError as exc:
            assert "failed to fetch remote asset" in str(exc)

        # 5. Starter / zero-byte asset MUST fail closed.
        try:
            reconcile_existing_release(
                {
                    "prerelease": True,
                    "assets": [{"name": "a.tar.gz", "state": "starter", "size": 0}],
                },
                [a_file],
                gate_ready=False,
            )
            raise AssertionError("expected starter asset failure")
        except ValueError as exc:
            assert "incomplete" in str(exc)

    print("[reconcile-release-assets] ok: 5/5 synthetic safety cases passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Safe GitHub Release asset reconciliation")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--release-json", type=Path, default=None)
    p.add_argument("--gate-ready", choices=("true", "false"), default="false")
    p.add_argument("--assets", nargs="*", default=[])
    args = p.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.release_json is None:
        print("error: --release-json is required", file=sys.stderr)
        return 2
    payload = json.loads(args.release_json.read_text(encoding="utf-8"))
    try:
        plan = reconcile_existing_release(
            payload,
            [Path(a) for a in args.assets],
            gate_ready=(args.gate_ready == "true"),
            token=os.environ.get("GH_TOKEN", ""),
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
