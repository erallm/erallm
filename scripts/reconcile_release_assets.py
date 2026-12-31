#!/usr/bin/env python3
"""Safe GitHub Release asset reconciliation & ADR-0005/0007 promotion guard (stdlib only).

Delegates all asset SHA-256 verification, managed receipt-notes updates, and promotion-only
verification to `scripts/release_integrity.py`.

Modes:
- `reconcile` (default, tag push): verifies local assets against an existing release without
  clobbering, fails closed if an existing promoted release lacks verified device gate receipts,
  and computes both `should_promote` and independent `should_update_notes`.
- `promote` (promotion-only workflow_dispatch): verifies already-uploaded release assets and
  `SHA256SUMS.txt` against verified post-tag device gate receipts WITHOUT rebuilding archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from release_integrity import (
    FetchBytesFn,
    parse_ver_tuple,
    reconcile_release_notes,
    release_asset_names,
    resolve_remote_asset_sha256,
    validate_gate_doc_binding,
    verify_existing_release_for_promotion,
)


def _target_ver_from_payload(
    release_payload: dict[str, Any], ver: str = "", *, require_tag: bool = False
) -> str:
    raw_tag = str(release_payload.get("tag_name") or "").strip()
    tag_ver = ""
    if raw_tag:
        if not raw_tag.startswith("v"):
            raise ValueError(f"release payload tag_name `{raw_tag}` must start with `v`")
        tag_ver = raw_tag[1:]
        parse_ver_tuple(tag_ver)
    exp_ver = ver.strip().lstrip("v")
    if exp_ver:
        parse_ver_tuple(exp_ver)
    if require_tag and not tag_ver:
        raise ValueError("release payload missing valid `tag_name` for verified promotion")
    if tag_ver and exp_ver and tag_ver != exp_ver:
        raise ValueError(f"release payload tag_name `{raw_tag}` != expected version `v{exp_ver}`")
    return tag_ver or exp_ver


def reconcile_existing_release(
    release_payload: dict[str, Any],
    local_assets: list[Path],
    *,
    gate_ready: bool,
    gate_doc: dict[str, Any] | None = None,
    ver: str = "",
    repo: str = "erallm/erallm",
    commit_sha: str = "",
    receipt_sha: str = "",
    token: str = "",
    timeout: float = 60.0,
    fetch_bytes: FetchBytesFn | None = None,
) -> dict[str, Any]:
    """Compare local assets against an existing GitHub Release without blind overwrites."""
    existing_prerelease = release_payload.get("prerelease")
    target_ver = _target_ver_from_payload(release_payload, ver, require_tag=gate_ready)
    resolved_receipt_sha = ""
    if gate_ready:
        resolved_receipt_sha = validate_gate_doc_binding(
            gate_doc, ver=target_ver, commit_sha=commit_sha, receipt_sha=receipt_sha
        )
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

        local_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        remote_sha, _src = resolve_remote_asset_sha256(
            meta,
            asset_name=path.name,
            token=token,
            timeout=timeout,
            fetch_bytes=fetch_bytes,
        )
        if remote_sha != local_sha:
            raise ValueError(
                f"refusing to overwrite existing asset `{path.name}` with mismatched SHA-256 "
                f"(remote={remote_sha}, local={local_sha}); use the promotion-only workflow "
                "(`workflow_dispatch` with action=promote) to promote original artifacts without rebuilding"
            )
        verified_existing.append(path.name)

    should_update_notes = False
    updated_body = str(release_payload.get("body") or "")
    if gate_doc is not None and gate_ready:
        updated_body, should_update_notes = reconcile_release_notes(
            updated_body,
            gate_doc,
            repo=repo,
            commit_sha=commit_sha or str(gate_doc.get("commit_sha") or ""),
            receipt_sha=resolved_receipt_sha,
            expected_ver=target_ver,
        )

    return {
        "mode": "reconcile",
        "existing_prerelease": bool(existing_prerelease),
        "should_promote": bool(existing_prerelease) and gate_ready,
        "should_update_notes": should_update_notes,
        "missing_assets": missing_assets,
        "verified_existing": verified_existing,
        "updated_body": updated_body,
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
        valid_gate = {
            "version": "0.4.0",
            "tag": "v0.4.0",
            "commit_sha": "a" * 40,
            "receipt_manifest": "eval/published/release_gates/v0.4.0.json",
            "ready": True,
            "errors": [],
            "gates": {
                "cuda": {
                    "device": "NVIDIA GeForce RTX 4090",
                    "receipt_ref": "eval/published/v0.4.0-cuda.json",
                },
                "metal": {
                    "device": "Apple M4 Max",
                    "shader_manifest_sha256": "c" * 64,
                    "receipt_ref": "eval/published/v0.4.0-metal.json",
                },
            },
        }
        receipt_pin = "b" * 40

        # 1. Existing non-prerelease with gate_ready=False MUST fail closed.
        try:
            reconcile_existing_release(
                {"prerelease": False, "assets": []}, [a_file], gate_ready=False
            )
            raise AssertionError("expected failure on promoted release without receipts")
        except ValueError as exc:
            assert "promoted non-prerelease" in str(exc)

        # 2. Matching API digest skips upload; missing asset queued; prerelease + gate promotes.
        plan = reconcile_existing_release(
            {
                "tag_name": "v0.4.0",
                "prerelease": True,
                "body": "Intro notes.\n\n### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n",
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
            gate_doc=valid_gate,
            commit_sha="a" * 40,
            receipt_sha=receipt_pin,
        )
        assert plan["missing_assets"] == [str(b_file)]
        assert plan["verified_existing"] == ["a.tar.gz"]
        assert plan["should_promote"] is True
        assert plan["should_update_notes"] is True
        assert "Intro notes." in plan["updated_body"]
        assert f"/blob/{receipt_pin}/eval/published/v0.4.0-cuda.json" in plan["updated_body"]
        assert "PENDING" not in plan["updated_body"]

        # 3. Existing STABLE release (prerelease=False) with PENDING notes MUST still refresh notes!
        plan_stable = reconcile_existing_release(
            {
                "tag_name": "v0.4.0",
                "prerelease": False,
                "body": "PENDING",
                "assets": [
                    {
                        "name": "a.tar.gz",
                        "state": "uploaded",
                        "size": len(a_bytes),
                        "digest": f"sha256:{a_sha}",
                    }
                ],
            },
            [a_file],
            gate_ready=True,
            gate_doc=valid_gate,
            commit_sha="a" * 40,
            receipt_sha=receipt_pin,
        )
        assert plan_stable["should_promote"] is False
        assert plan_stable["should_update_notes"] is True
        assert (
            f"/blob/{receipt_pin}/eval/published/v0.4.0-metal.json" in plan_stable["updated_body"]
        )
        assert "PENDING" not in plan_stable["updated_body"]

        # 4. Null API digest fetches remote bytes: matching passes; mismatch & HTTP failure fail closed.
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

        for label, ret, needle in (
            ("mismatch", (200, b"tampered-remote"), "mismatched SHA-256"),
            ("http-502", (502, b""), "failed to fetch remote asset"),
        ):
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
                    fetch_bytes=lambda _u, _h, _t, r=ret: r,
                )
                raise AssertionError(f"expected failure for {label}")
            except ValueError as exc:
                assert needle in str(exc), exc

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

        # 6. Promotion-only mode verifies original release assets WITHOUT rebuilding local archives.
        req_assets = sorted(release_asset_names("0.4.0"))
        asset_blobs = {n: f"orig-bytes-{n}".encode() for n in req_assets if n != "SHA256SUMS.txt"}
        sums_bytes = (
            "\n".join(
                f"{hashlib.sha256(asset_blobs[n]).hexdigest()}  {n}" for n in sorted(asset_blobs)
            )
            + "\n"
        ).encode("utf-8")
        sums_sha = hashlib.sha256(sums_bytes).hexdigest()
        release_040 = {
            "tag_name": "v0.4.0",
            "draft": False,
            "prerelease": True,
            "body": "Release notes header.\n\n### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n",
            "assets": [
                {
                    "name": "SHA256SUMS.txt",
                    "state": "uploaded",
                    "size": len(sums_bytes),
                    "digest": f"sha256:{sums_sha}",
                    "browser_download_url": "https://example.invalid/SHA256SUMS.txt",
                },
                *[
                    {
                        "name": n,
                        "state": "uploaded",
                        "size": len(asset_blobs[n]),
                        # Leave one archive digest null to exercise byte-verification fallback!
                        "digest": (
                            None
                            if n.endswith("gnu-cuda12.tar.gz")
                            else f"sha256:{hashlib.sha256(asset_blobs[n]).hexdigest()}"
                        ),
                        "browser_download_url": f"https://example.invalid/{n}",
                    }
                    for n in sorted(asset_blobs)
                ],
            ],
        }

        def _promo_fetch(url: str, _h: dict[str, str], _t: float) -> tuple[int, bytes]:
            fname = url.rsplit("/", 1)[-1]
            if fname == "SHA256SUMS.txt":
                return 200, sums_bytes
            if fname in asset_blobs:
                return 200, asset_blobs[fname]
            return 404, b""

        promo = verify_existing_release_for_promotion(
            release_040,
            "0.4.0",
            valid_gate,
            repo="erallm/erallm",
            commit_sha="a" * 40,
            receipt_sha=receipt_pin,
            fetch_bytes=_promo_fetch,
        )
        assert promo["should_promote"] is True and promo["should_update_notes"] is True
        assert len(promo["verified_assets"]) == len(req_assets)
        assert "Release notes header." in promo["updated_body"]
        assert f"/blob/{receipt_pin}/eval/published/v0.4.0-cuda.json" in promo["updated_body"]

        # Promotion MUST fail closed when attested expected_sums_sha256 conflicts with API/actual digest.
        try:
            verify_existing_release_for_promotion(
                release_040,
                "0.4.0",
                valid_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
                expected_sums_sha256="0" * 64,
                fetch_bytes=_promo_fetch,
            )
            raise AssertionError("expected promotion failure on conflicting expected_sums_sha256")
        except ValueError as exc:
            assert "expected_sums_sha256" in str(exc)

        # Promotion fails closed when null-digest archive download fails (404).
        try:
            verify_existing_release_for_promotion(
                release_040,
                "0.4.0",
                valid_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
                fetch_bytes=lambda u, _h, _t: (
                    (200, sums_bytes) if u.endswith("SHA256SUMS.txt") else (404, b"")
                ),
            )
            raise AssertionError("expected promotion failure on missing null-digest archive bytes")
        except ValueError as exc:
            assert "failed to fetch remote asset" in str(exc)

        # 7. Legacy H1, multiline Setext, inline-code comment, indented example markers, and LF/CRLF byte-stability.
        legacy_h1_body = (
            "### Device gate receipts (ADR-0005 / ADR-0007)\n\n"
            "#### Subnote\nPENDING\n\n# Upgrade\nKEEP\n"
        )
        promo_h1 = verify_existing_release_for_promotion(
            {**release_040, "body": legacy_h1_body},
            "0.4.0",
            valid_gate,
            repo="erallm/erallm",
            commit_sha="a" * 40,
            receipt_sha=receipt_pin,
            fetch_bytes=_promo_fetch,
        )
        assert "# Upgrade\nKEEP\n" in promo_h1["updated_body"]
        assert "PENDING" not in promo_h1["updated_body"]
        for sample_tail in (
            "Release\nMigration\n---------\n\nKEEP\n",
            "Use `<!--`\n\n## Migration\n\nKEEP\n",
            "---\nMigration\n---------\n\nKEEP\n",
            "<!-- upgrade guide -->\nMigration\n---------\n\nKEEP\n",
            "~~~\ncmd\n~~~\nMigration\n---------\n\nKEEP\n",
        ):
            mig_body = "### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n\n" + sample_tail
            mig_plan = verify_existing_release_for_promotion(
                {**release_040, "body": mig_body},
                "0.4.0",
                valid_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
                fetch_bytes=_promo_fetch,
            )
            assert "KEEP" in mig_plan["updated_body"] and "Migration" in mig_plan["updated_body"]
            assert "PENDING" not in mig_plan["updated_body"]
            mig_repeat = verify_existing_release_for_promotion(
                {**release_040, "prerelease": False, "body": mig_plan["updated_body"]},
                "0.4.0",
                valid_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
                fetch_bytes=_promo_fetch,
            )
            assert mig_repeat["should_update_notes"] is False
            assert mig_repeat["updated_body"] == mig_plan["updated_body"]
        indented_example = (
            "Notes\n\n"
            "    <!-- erallm-device-gates:start -->\n"
            "    keep-example\n"
            "    <!-- erallm-device-gates:end -->\n"
        )
        ex_plan = verify_existing_release_for_promotion(
            {**release_040, "body": indented_example},
            "0.4.0",
            valid_gate,
            repo="erallm/erallm",
            commit_sha="a" * 40,
            receipt_sha=receipt_pin,
            fetch_bytes=_promo_fetch,
        )
        assert "keep-example" in ex_plan["updated_body"]
        for sample in (
            promo_h1["updated_body"],
            promo_h1["updated_body"].replace("\n", "\r\n"),
        ):
            again = verify_existing_release_for_promotion(
                {**release_040, "prerelease": False, "body": sample},
                "0.4.0",
                valid_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
                fetch_bytes=_promo_fetch,
            )
            assert again["should_update_notes"] is False and again["updated_body"] == sample

        # 8. Duplicate gate sections & conflicting historical receipt pins fail closed in BOTH
        # promotion and tag-reconciliation paths.
        dup_body = (
            "### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n\n"
            "### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n"
        )
        stale_pin_body = (
            "### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n\n"
            "## Details\n"
            f"https://github.com/erallm/erallm/blob/{'c' * 40}/eval/published/v0.4.0-cuda.json\n"
        )
        for bad_body, needle in (
            (dup_body, "duplicate device-gate sections"),
            (stale_pin_body, "must pin only"),
        ):
            try:
                verify_existing_release_for_promotion(
                    {**release_040, "body": bad_body},
                    "0.4.0",
                    valid_gate,
                    repo="erallm/erallm",
                    commit_sha="a" * 40,
                    receipt_sha=receipt_pin,
                    fetch_bytes=_promo_fetch,
                )
                raise AssertionError(f"expected promotion failure for {needle}")
            except ValueError as exc:
                assert needle in str(exc), exc
            try:
                reconcile_existing_release(
                    {
                        "tag_name": "v0.4.0",
                        "prerelease": True,
                        "body": bad_body,
                        "assets": [
                            {
                                "name": "a.tar.gz",
                                "state": "uploaded",
                                "size": len(a_bytes),
                                "digest": f"sha256:{a_sha}",
                            }
                        ],
                    },
                    [a_file],
                    gate_ready=True,
                    gate_doc=valid_gate,
                    commit_sha="a" * 40,
                    receipt_sha=receipt_pin,
                )
                raise AssertionError(f"expected reconcile failure for {needle}")
            except ValueError as exc:
                assert needle in str(exc), exc

        # 9. Boolean-only promotion without gate_doc and mismatched gate_doc version MUST fail closed.
        try:
            reconcile_existing_release(
                {"tag_name": "v0.4.0", "prerelease": True, "body": "PENDING", "assets": []},
                [],
                gate_ready=True,
                gate_doc=None,
            )
            raise AssertionError("expected failure for gate_ready=True without gate_doc")
        except ValueError as exc:
            assert "without verified" in str(exc), exc

        wrong_ver_gate = json.loads(json.dumps(valid_gate).replace("0.4.0", "0.4.1"))
        try:
            verify_existing_release_for_promotion(
                release_040,
                "0.4.0",
                wrong_ver_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
                fetch_bytes=_promo_fetch,
            )
            raise AssertionError("expected promotion failure for mismatched gate_doc version")
        except ValueError as exc:
            assert "version/tag mismatch" in str(exc), exc
        try:
            reconcile_existing_release(
                {"tag_name": "v0.4.0", "prerelease": True, "body": "PENDING", "assets": []},
                [],
                gate_ready=True,
                gate_doc=wrong_ver_gate,
                commit_sha="a" * 40,
                receipt_sha=receipt_pin,
            )
            raise AssertionError("expected reconcile failure for mismatched gate_doc version")
        except ValueError as exc:
            assert "version/tag mismatch" in str(exc), exc

        # 10. Conflicting receipt_sha override and mismatched payload tag_name MUST fail closed.
        pinned_gate = {**valid_gate, "receipt_commit_sha": receipt_pin}
        conflict_pin = "e" * 40
        try:
            verify_existing_release_for_promotion(
                release_040,
                "0.4.0",
                pinned_gate,
                repo="erallm/erallm",
                commit_sha="a" * 40,
                receipt_sha=conflict_pin,
                fetch_bytes=_promo_fetch,
            )
            raise AssertionError("expected promotion failure for conflicting receipt_sha")
        except ValueError as exc:
            assert "conflicts with verified gate_doc receipt_commit_sha" in str(exc), exc
        try:
            reconcile_existing_release(
                {"tag_name": "v0.4.0", "prerelease": True, "body": "PENDING", "assets": []},
                [],
                gate_ready=True,
                gate_doc=pinned_gate,
                ver="0.4.0",
                commit_sha="a" * 40,
                receipt_sha=conflict_pin,
            )
            raise AssertionError("expected reconcile failure for conflicting receipt_sha")
        except ValueError as exc:
            assert "conflicts with verified gate_doc receipt_commit_sha" in str(exc), exc
        for bad_tag_payload in (
            {"tag_name": "v0.5.0", "prerelease": True, "body": "PENDING", "assets": []},
            {"prerelease": True, "body": "PENDING", "assets": []},
        ):
            try:
                reconcile_existing_release(
                    bad_tag_payload,
                    [],
                    gate_ready=True,
                    gate_doc=pinned_gate,
                    ver="0.4.0",
                    commit_sha="a" * 40,
                    receipt_sha=receipt_pin,
                )
                raise AssertionError(f"expected reconcile failure for payload {bad_tag_payload}")
            except ValueError as exc:
                assert "tag_name" in str(exc), exc

    print("[reconcile-release-assets] ok: 12/12 synthetic reconciliation & promotion cases passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Safe GitHub Release asset reconciliation & promotion")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--mode", choices=("reconcile", "promote"), default="reconcile")
    p.add_argument("--version", default="")
    p.add_argument("--release-json", type=Path, default=None)
    p.add_argument("--gate-json", type=Path, default=None)
    p.add_argument("--repo", default="erallm/erallm")
    p.add_argument("--commit-sha", default="")
    p.add_argument("--receipt-sha", default="")
    p.add_argument("--expected-sums-sha256", default="")
    p.add_argument("--notes-out", type=Path, default=None)
    p.add_argument("--assets", nargs="*", default=[])
    args = p.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.release_json is None:
        print("error: --release-json is required", file=sys.stderr)
        return 2
    payload = json.loads(args.release_json.read_text(encoding="utf-8"))
    gate_doc = json.loads(args.gate_json.read_text(encoding="utf-8")) if args.gate_json else None
    gate_ready = bool(gate_doc.get("ready")) if isinstance(gate_doc, dict) else False
    try:
        if args.mode == "promote":
            if not args.version or gate_doc is None:
                raise ValueError("--version and --gate-json are required for --mode promote")
            plan = verify_existing_release_for_promotion(
                payload,
                args.version,
                gate_doc,
                repo=args.repo,
                commit_sha=args.commit_sha or str(gate_doc.get("commit_sha") or ""),
                receipt_sha=args.receipt_sha,
                token=os.environ.get("GH_TOKEN", ""),
                expected_sums_sha256=args.expected_sums_sha256,
            )
        else:
            plan = reconcile_existing_release(
                payload,
                [Path(a) for a in args.assets],
                gate_ready=gate_ready,
                gate_doc=gate_doc,
                ver=args.version,
                repo=args.repo,
                commit_sha=args.commit_sha,
                receipt_sha=args.receipt_sha,
                token=os.environ.get("GH_TOKEN", ""),
            )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.notes_out is not None and plan.get("should_update_notes"):
        args.notes_out.parent.mkdir(parents=True, exist_ok=True)
        args.notes_out.write_text(str(plan["updated_body"]), encoding="utf-8")
    summary = {k: v for k, v in plan.items() if k != "updated_body"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
