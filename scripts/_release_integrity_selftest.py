"""Synthetic self-tests for ADR-0005/0007 device gates, null-digest live verify, and platform surfaces."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from _release_surfaces import (
    inspect_device_gate_receipts,
    plan_surface_edits,
    verify_device_gate_receipts,
    verify_live_release,
)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_integrity_and_device_gates(rel_mod: Any, base_seed: dict[str, str], ok_040: Any) -> None:
    # Null archive digest MUST trigger download fallback (404 -> FAIL; matching bytes -> PASS).
    def _null_cuda_404(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            for a in payload["assets"]:
                if a["name"].endswith("gnu-cuda12.tar.gz"):
                    a["digest"] = None
            return st, json.dumps(payload)
        if url.endswith("gnu-cuda12.tar.gz"):
            return 404, ""
        return st, body

    null_404_rec = verify_live_release("0.4.0", fetch_fn=_null_cuda_404)
    assert null_404_rec["ok"] is False and any(
        c["surface"] == "github-release" and not c["ok"] for c in null_404_rec["checks"]
    ), null_404_rec["checks"]

    # Null SHA256SUMS.txt digest MUST fail closed unless an independent digest is supplied.
    def _null_sums_digest(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            for a in payload["assets"]:
                if a["name"] == "SHA256SUMS.txt":
                    a["digest"] = None
            return st, json.dumps(payload)
        return st, body

    null_sums_rec = verify_live_release("0.4.0", fetch_fn=_null_sums_digest)
    assert null_sums_rec["ok"] is False and any(
        c["surface"] == "github-release" and "lacks a trusted" in c["detail"]
        for c in null_sums_rec["checks"]
    ), null_sums_rec["checks"]

    # Stable 0.4.0 release with PENDING body or unpinned/failing receipts MUST fail verify-live.
    def _stable_pending(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            payload["body"] = "PENDING"
            return st, json.dumps(payload)
        return st, body

    pend_rec = verify_live_release("0.4.0", fetch_fn=_stable_pending)
    assert pend_rec["ok"] is False and any(
        c["surface"] == "github-release-receipts" and not c["ok"] for c in pend_rec["checks"]
    ), pend_rec["checks"]

    # Prerelease 0.4.0 with PENDING body IS permitted when allow_prerelease=True.
    def _pre_pending(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            payload["prerelease"] = True
            payload["body"] = "PENDING"
            return st, json.dumps(payload)
        return st, body

    assert verify_live_release("0.4.0", fetch_fn=_pre_pending, allow_prerelease=True)["ok"] is True

    # Stable 0.4.0 release with failing archived receipt JSON MUST fail github-release-receipts.
    def _failed_live_cuda_receipt(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if url.endswith("v0.4.0-cuda.json"):
            payload = json.loads(body)
            payload["status"] = "fail"
            return st, json.dumps(payload)
        return st, body

    fail_arch_rec = verify_live_release("0.4.0", fetch_fn=_failed_live_cuda_receipt)
    assert fail_arch_rec["ok"] is False and any(
        c["surface"] == "github-release-receipts" and not c["ok"] for c in fail_arch_rec["checks"]
    ), fail_arch_rec["checks"]

    # Unrelated historical metrics link, compressed archive link, and changelog text mentioning PENDING
    # outside the managed gate section MUST NOT break valid receipts; broken .json.gz / .jsonl /
    # .json%20copy receipt links, in-gate PENDING, and conflicting pins MUST fail.
    def _with_historical_notes(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            payload["body"] = (
                "<!-- erallm-device-gates:start -->\n"
                + payload["body"]
                + "\n<!-- erallm-device-gates:end -->\n\n"
                "## Changes\n"
                "* docs: explain PENDING job status\n"
                "* [Measured baseline](https://github.com/erallm/erallm/blob/"
                + "1"
                * 40
                + "/eval/published/metrics.json)\n"
                "* [Old archive](https://github.com/erallm/erallm/blob/"
                + "1" * 40
                + "/eval/published/results/v0.4.0-cuda.json.gz)\n"
            )
            return st, json.dumps(payload)
        return st, body

    hist_ok = verify_live_release("0.4.0", fetch_fn=_with_historical_notes)
    assert hist_ok["ok"] is True, hist_ok["checks"]

    for suffix in (".gz", "l", ".bak", "%20copy"):

        def _broken_suffix_receipt(url: str, timeout: float, suf: str = suffix) -> tuple[int, str]:
            st, body = ok_040(url, timeout)
            if "/releases/tags/" in url:
                payload = json.loads(body)
                payload["body"] = payload["body"].replace(
                    "v0.4.0-cuda.json", f"v0.4.0-cuda.json{suf}"
                )
                return st, json.dumps(payload)
            return st, body

        suf_fail = verify_live_release("0.4.0", fetch_fn=_broken_suffix_receipt)
        assert suf_fail["ok"] is False and any(
            c["surface"] == "github-release-receipts" and not c["ok"] for c in suf_fail["checks"]
        ), (suffix, suf_fail["checks"])

    def _in_gate_pending(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            payload["body"] = (
                "<!-- erallm-device-gates:start -->\n"
                + payload["body"].replace("VERIFIED", "PENDING")
                + "\n<!-- erallm-device-gates:end -->\n"
            )
            return st, json.dumps(payload)
        return st, body

    pend_fail = verify_live_release("0.4.0", fetch_fn=_in_gate_pending)
    assert pend_fail["ok"] is False and any(
        c["surface"] == "github-release-receipts" and not c["ok"] for c in pend_fail["checks"]
    ), pend_fail["checks"]

    # Non-visible URLs (HTML comments, code spans/fences, link labels, images, unused ref defs)
    # MUST NOT satisfy live verification; bare GFM trailing punctuation MUST normalize for both
    # valid links and conflicting pins.
    cuda_url = (
        f"https://github.com/erallm/erallm/blob/{'b' * 40}/eval/published/results/v0.4.0-cuda.json"
    )
    conflict_cuda_url = (
        f"https://github.com/erallm/erallm/blob/{'c' * 40}/eval/published/results/v0.4.0-cuda.json"
    )
    for label, mutate in (
        (
            "comment-hidden",
            lambda b: b.replace(cuda_url, f"{cuda_url}.gz") + f"\n<!-- {cuda_url} -->",
        ),
        (
            "label-spoof",
            lambda b: b.replace(cuda_url, f"[{cuda_url}](missing.json)"),
        ),
        (
            "inline-code",
            lambda b: b.replace(cuda_url, f"`{cuda_url}`"),
        ),
        (
            "image-only",
            lambda b: b.replace(cuda_url, f"![alt]({cuda_url})"),
        ),
        (
            "unused-ref",
            lambda b: b.replace(cuda_url, "[cuda](missing.json)") + f"\n\n[r1]: {cuda_url}\n",
        ),
        (
            "conflict-comma",
            lambda b: b + f"\nEarlier {conflict_cuda_url}, see above.\n",
        ),
        (
            "conflict-period",
            lambda b: b + f"\nEarlier {conflict_cuda_url}.\n",
        ),
        (
            "conflict-semi",
            lambda b: b + f"\nEarlier {conflict_cuda_url}; details.\n",
        ),
    ):

        def _mut_fn(url: str, timeout: float, fn: Any = mutate) -> tuple[int, str]:
            st, body = ok_040(url, timeout)
            if "/releases/tags/" in url:
                payload = json.loads(body)
                payload["body"] = fn(payload["body"])
                return st, json.dumps(payload)
            return st, body

        res = verify_live_release("0.4.0", fetch_fn=_mut_fn)
        assert res["ok"] is False and any(
            c["surface"] == "github-release-receipts" and not c["ok"] for c in res["checks"]
        ), (label, res["checks"])

    # Bare URL followed by GFM terminal punctuation (comma) MUST pass live verification.
    def _bare_comma(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            payload["body"] = payload["body"].replace(cuda_url, f"{cuda_url},")
            return st, json.dumps(payload)
        return st, body

    assert verify_live_release("0.4.0", fetch_fn=_bare_comma)["ok"] is True

    # Duplicate device-gate sections (including ATX closing hashes & extra spaces) MUST fail live verification.
    for dup_suffix in (
        "### Device gate receipts (ADR-0005 / ADR-0007)\n\nPENDING\n",
        "### Device gate receipts (ADR-0005 / ADR-0007) ###\n\nPENDING\n",
        "###   Device gate receipts (ADR-0005 / ADR-0007)  \n\nPENDING\n",
    ):

        def _dup_gates(url: str, timeout: float, suf: str = dup_suffix) -> tuple[int, str]:
            st, body = ok_040(url, timeout)
            if "/releases/tags/" in url:
                payload = json.loads(body)
                payload["body"] = (
                    "<!-- erallm-device-gates:start -->\n"
                    + payload["body"]
                    + "\n<!-- erallm-device-gates:end -->\n\n"
                    + suf
                )
                return st, json.dumps(payload)
            return st, body

        dup_res = verify_live_release("0.4.0", fetch_fn=_dup_gates)
        assert dup_res["ok"] is False and any(
            c["surface"] == "github-release-receipts" and not c["ok"] for c in dup_res["checks"]
        ), (dup_suffix, dup_res["checks"])

    # Autolinks, HTML <a> anchors, multiline reference definitions, and table cells MUST work
    # both as sole valid receipt links and as conflicting pins at nonzero offsets.
    for fmt_name, valid_seg, conflict_seg in (
        ("autolink", f"Intro <{cuda_url}>.", f"Earlier <{conflict_cuda_url}>."),
        ("html-a", f'Intro <a href="{cuda_url}">ok</a>', f'<a href="{conflict_cuda_url}">old</a>'),
        (
            "multiline-ref",
            f"See [GPU][r]\n\n[r]:\n  <{cuda_url}>",
            f"See [GPU][r]\n\n[r]:\n  <{conflict_cuda_url}>",
        ),
        (
            "table-cell",
            f"A | B\n---|---\nGPU|{cuda_url}|",
            f"A | B\n---|---\nGPU|{conflict_cuda_url}|",
        ),
    ):

        def _sole_valid(url: str, timeout: float, seg: str = valid_seg) -> tuple[int, str]:
            st, body = ok_040(url, timeout)
            if "/releases/tags/" in url:
                payload = json.loads(body)
                payload["body"] = payload["body"].replace(cuda_url, seg)
                return st, json.dumps(payload)
            return st, body

        assert verify_live_release("0.4.0", fetch_fn=_sole_valid)["ok"] is True, fmt_name

        def _extra_conflict(url: str, timeout: float, seg: str = conflict_seg) -> tuple[int, str]:
            st, body = ok_040(url, timeout)
            if "/releases/tags/" in url:
                payload = json.loads(body)
                payload["body"] = payload["body"] + "\n\n" + seg
                return st, json.dumps(payload)
            return st, body

        c_res = verify_live_release("0.4.0", fetch_fn=_extra_conflict)
        assert c_res["ok"] is False and any(
            c["surface"] == "github-release-receipts" and not c["ok"] for c in c_res["checks"]
        ), (fmt_name, c_res["checks"])

    # Indented code blocks, blockquote fences, and <pre> raw blocks MUST NOT satisfy live links.
    for code_name, code_seg in (
        ("indented-code", f"    {cuda_url}"),
        ("quoted-fence", f"> ~~~\n> {cuda_url}\n> ~~~"),
        ("html-pre", f"<pre>\n{cuda_url}\n</pre>"),
    ):

        def _code_only(url: str, timeout: float, seg: str = code_seg) -> tuple[int, str]:
            st, body = ok_040(url, timeout)
            if "/releases/tags/" in url:
                payload = json.loads(body)
                payload["body"] = payload["body"].replace(cuda_url, "\n\n" + seg + "\n\n")
                return st, json.dumps(payload)
            return st, body

        cd_res = verify_live_release("0.4.0", fetch_fn=_code_only)
        assert cd_res["ok"] is False and any(
            c["surface"] == "github-release-receipts" and not c["ok"] for c in cd_res["checks"]
        ), (code_name, cd_res["checks"])

    def _mixed_cuda_pin(url: str, timeout: float) -> tuple[int, str]:
        st, body = ok_040(url, timeout)
        if "/releases/tags/" in url:
            payload = json.loads(body)
            payload["body"] = payload["body"].replace(
                f"{'b' * 40}/eval/published/results/v0.4.0-cuda.json",
                f"{'d' * 40}/eval/published/results/v0.4.0-cuda.json",
            )
            return st, json.dumps(payload)
        return st, body

    mixed_fail = verify_live_release("0.4.0", fetch_fn=_mixed_cuda_pin)
    assert mixed_fail["ok"] is False and any(
        c["surface"] == "github-release-receipts" and not c["ok"] for c in mixed_fail["checks"]
    ), mixed_fail["checks"]

    # ADR-0005 / ADR-0007 device gate receipt verifier & version-derived surface matrix.
    with tempfile.TemporaryDirectory() as td:
        groot = Path(td)
        ok_g, errs_g = verify_device_gate_receipts(groot, "0.4.0")
        assert not ok_g and errs_g
        sha_ok = "a" * 40
        msl_bytes = b"deadbeef  main.metal\n"
        _write_text(
            groot / "runtime/crates/erallm-metal/shaders/MSL_MANIFEST.sha256",
            msl_bytes.decode("utf-8"),
        )
        msl_sha = hashlib.sha256(msl_bytes).hexdigest()
        cuda_ref = "eval/published/results/v0.4.0-cuda.json"
        metal_ref = "eval/published/results/v0.4.0-metal.json"
        cuda_arch = {
            "status": "pass",
            "device": "NVIDIA GeForce RTX 4090",
            "commit_sha": sha_ok,
        }
        metal_arch = {
            "status": "pass",
            "device": "Apple M4 Max",
            "commit_sha": sha_ok,
            "shader_manifest_zero_ulp": True,
            "shader_manifest_sha256": msl_sha,
        }
        _write_text(groot / cuda_ref, json.dumps(cuda_arch))
        _write_text(groot / metal_ref, json.dumps(metal_arch))
        valid_receipt: dict[str, Any] = {
            "version": "0.4.0",
            "tag": "v0.4.0",
            "commit_sha": sha_ok,
            "gates": {
                "cuda": {
                    "status": "pass",
                    "device": "NVIDIA GeForce RTX 4090",
                    "receipt_ref": cuda_ref,
                },
                "metal": {
                    "status": "pass",
                    "device": "Apple M4 Max",
                    "shader_manifest_zero_ulp": True,
                    "shader_manifest_sha256": msl_sha,
                    "receipt_ref": metal_ref,
                },
            },
        }
        receipt_file = groot / "eval/published/release_gates/v0.4.0.json"
        _write_text(receipt_file, json.dumps(valid_receipt))
        assert verify_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok) == (True, [])
        info = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert info["ready"] is True and info["gates"]["metal"]["shader_manifest_sha256"] == msl_sha
        assert not verify_device_gate_receipts(groot, "0.4.0", expected_sha="b" * 40)[0]

        for mutate_name, bad_doc in (
            (
                "cpu-cuda",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {**valid_receipt["gates"]["cuda"], "device": "CPU"},
                    },
                },
            ),
            (
                "h100-cuda",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {**valid_receipt["gates"]["cuda"], "device": "NVIDIA H100"},
                    },
                },
            ),
            (
                "cpu-metal",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "metal": {**valid_receipt["gates"]["metal"], "device": "CPU"},
                    },
                },
            ),
            (
                "missing-ref",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {
                            **valid_receipt["gates"]["cuda"],
                            "receipt_ref": "eval/published/missing.json",
                        },
                    },
                },
            ),
            (
                "escape-ref",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "metal": {**valid_receipt["gates"]["metal"], "receipt_ref": "../README.md"},
                    },
                },
            ),
            (
                "wrong-msl-sha",
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "metal": {
                            **valid_receipt["gates"]["metal"],
                            "shader_manifest_sha256": "1" * 64,
                        },
                    },
                },
            ),
        ):
            _write_text(receipt_file, json.dumps(bad_doc))
            ok_bad, errs_bad = verify_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
            assert not ok_bad and errs_bad, f"expected device gate rejection for {mutate_name}"

        # Archived receipt with status=fail MUST be rejected even when summary says status=pass.
        _write_text(receipt_file, json.dumps(valid_receipt))
        _write_text(groot / cuda_ref, json.dumps({**cuda_arch, "status": "fail"}))
        assert not verify_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)[0]
        _write_text(groot / cuda_ref, json.dumps(cuda_arch))
        _write_text(groot / metal_ref, json.dumps({**metal_arch, "status": "fail"}))
        assert not verify_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)[0]
        _write_text(groot / metal_ref, json.dumps(metal_arch))

        # Local promotion gate MUST reject manifest self-reference and shared CUDA/Metal archives
        # (including `./` path aliases) using the same shared validator as live verification.
        manifest_rel = "eval/published/release_gates/v0.4.0.json"
        self_ref_doc = {
            **valid_receipt,
            "status": "pass",
            "device": "NVIDIA GeForce RTX 4090",
            "gates": {
                **valid_receipt["gates"],
                "cuda": {**valid_receipt["gates"]["cuda"], "receipt_ref": f"./{manifest_rel}"},
            },
        }
        _write_text(receipt_file, json.dumps(self_ref_doc))
        g_self = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_self["ready"] is False and any("manifest" in e for e in g_self["errors"]), g_self

        comb_ref = "eval/published/results/v0.4.0-combined.json"
        comb_dev = "NVIDIA GeForce RTX 4090 + Apple M4 Max"
        _write_text(
            groot / comb_ref,
            json.dumps(
                {
                    "status": "pass",
                    "device": comb_dev,
                    "commit_sha": sha_ok,
                    "shader_manifest_zero_ulp": True,
                    "shader_manifest_sha256": msl_sha,
                }
            ),
        )
        dup_ref_doc = {
            **valid_receipt,
            "gates": {
                "cuda": {
                    **valid_receipt["gates"]["cuda"],
                    "device": comb_dev,
                    "receipt_ref": comb_ref,
                },
                "metal": {
                    **valid_receipt["gates"]["metal"],
                    "device": comb_dev,
                    "receipt_ref": f"./{comb_ref}",
                },
            },
        }
        _write_text(receipt_file, json.dumps(dup_ref_doc))
        g_dup = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_dup["ready"] is False and any("distinct" in e for e in g_dup["errors"]), g_dup

        # Symlink to manifest, symlink to shared archive, hardlink to shared archive, and space in path
        # MUST all be rejected by the local promotion gate.
        sym_manifest = groot / "eval/published/results/sym-manifest.json"
        sym_manifest.symlink_to("../release_gates/v0.4.0.json")
        _write_text(
            receipt_file,
            json.dumps(
                {
                    **self_ref_doc,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {
                            **valid_receipt["gates"]["cuda"],
                            "receipt_ref": "eval/published/results/sym-manifest.json",
                        },
                    },
                }
            ),
        )
        g_sym_m = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_sym_m["ready"] is False and any("symlink" in e for e in g_sym_m["errors"]), g_sym_m

        sym_comb = groot / "eval/published/results/sym-comb.json"
        sym_comb.symlink_to("v0.4.0-combined.json")
        _write_text(
            receipt_file,
            json.dumps(
                {
                    **dup_ref_doc,
                    "gates": {
                        **dup_ref_doc["gates"],
                        "cuda": {
                            **dup_ref_doc["gates"]["cuda"],
                            "receipt_ref": "eval/published/results/sym-comb.json",
                        },
                    },
                }
            ),
        )
        g_sym_c = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_sym_c["ready"] is False and any("symlink" in e for e in g_sym_c["errors"]), g_sym_c

        hl_comb = groot / "eval/published/results/hl-comb.json"
        os.link(groot / comb_ref, hl_comb)
        _write_text(
            receipt_file,
            json.dumps(
                {
                    **dup_ref_doc,
                    "gates": {
                        **dup_ref_doc["gates"],
                        "cuda": {
                            **dup_ref_doc["gates"]["cuda"],
                            "receipt_ref": "eval/published/results/hl-comb.json",
                        },
                    },
                }
            ),
        )
        g_hl = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_hl["ready"] is False and any("distinct" in e for e in g_hl["errors"]), g_hl

        sp_ref = "eval/published/results/cuda 4090.json"
        _write_text(groot / sp_ref, json.dumps(cuda_arch))
        _write_text(
            receipt_file,
            json.dumps(
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {**valid_receipt["gates"]["cuda"], "receipt_ref": sp_ref},
                    },
                }
            ),
        )
        g_sp = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_sp["ready"] is False and any("must match" in e for e in g_sp["errors"]), g_sp

        # Exact-case path component spelling MUST be enforced even on case-insensitive filesystems.
        _write_text(
            receipt_file,
            json.dumps(
                {
                    **valid_receipt,
                    "gates": {
                        **valid_receipt["gates"],
                        "cuda": {
                            **valid_receipt["gates"]["cuda"],
                            "receipt_ref": "eval/published/results/V0.4.0-CUDA.json",
                        },
                    },
                }
            ),
        )
        g_case = inspect_device_gate_receipts(groot, "0.4.0", expected_sha=sha_ok)
        assert g_case["ready"] is False and any("case-mismatched" in e for e in g_case["errors"]), (
            g_case
        )
        _write_text(receipt_file, json.dumps(valid_receipt))

        # Surface rules derive Linux CUDA platform claims across README, llms.txt, AND metrics.ts.
        sroot = groot / "surf"
        for rel, body in base_seed.items():
            _write_text(sroot / rel, body)
        ed_030 = plan_surface_edits(sroot, rel_mod.SemVer(0, 3, 0))
        assert "land in the next release" in ed_030[sroot / "README.md"]
        assert "Linux nocuda" in ed_030[sroot / "website/public/llms.txt"]
        assert (
            'RELEASE_PLATFORMS = "macOS Metal, Linux nocuda, and Windows x64 CUDA/nocuda"'
            in ed_030[sroot / "website/src/data/metrics.ts"]
        )
        ed_040 = plan_surface_edits(sroot, rel_mod.SemVer(0, 4, 0))
        assert "Linux x86_64 CUDA 12/`-nocuda`" in ed_040[sroot / "README.md"]
        assert "land in the next release" not in ed_040[sroot / "README.md"]
        assert "Linux x86_64 CUDA 12/nocuda" in ed_040[sroot / "website/public/llms.txt"]
        assert "CycloneDX SBOM" in ed_040[sroot / "website/public/llms.txt"]
        assert (
            "## v0.3.0 release highlights (measured baseline)"
            in ed_040[sroot / "website/public/llms.txt"]
        )
        assert "What's new in v0.4.0" not in ed_040[sroot / "website/public/llms.txt"]
        assert "Linux x86_64 CUDA 12/nocuda" in ed_040[sroot / "website/src/data/metrics.ts"]
        assert (
            'RTX4090_MEASURED = { version: "v0.3.0", git: "93ac691" }'
            in ed_040[sroot / "website/src/data/metrics.ts"]
        )
