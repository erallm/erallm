#!/usr/bin/env python3
"""Managed release-notes device-gate parser, reconciler, and visible GFM link validator (stdlib only).

Single owning module shared by:
- live GitHub Release receipt verification (`verify_live_release_device_receipts`),
- promotion-only verification (`verify_existing_release_for_promotion`), and
- tag-push release reconciliation (`reconcile_existing_release`).
"""

from __future__ import annotations

import html
import re
from typing import Any

GATE_NOTES_START = "<!-- erallm-device-gates:start -->"
GATE_NOTES_END = "<!-- erallm-device-gates:end -->"
GATE_HEADING = "### Device gate receipts (ADR-0005 / ADR-0007)"

RECEIPT_REL_PATTERN = r"eval/published/[A-Za-z0-9._/-]+\.json"
RECEIPT_REL_RE = re.compile(rf"^{RECEIPT_REL_PATTERN}$")

_SEMVER_PARTS_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ATX_H1_H3_RE = re.compile(r"^ {0,3}#{1,3}(?:[ \t]+|$)")
_SETEXT_UNDERLINE_RE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
_GATE_HEADING_RE = re.compile(rf"^ {{0,3}}{re.escape(GATE_HEADING)}[ \t]*$")
_REF_DEF_RE = re.compile(
    r"^ {0,3}\[([^\[\]\n]+)\]:[ \t]*(?:<([^>\n]+)>|([^\s<>]+))(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^\)]*\)))?[ \t]*$"
)
_AUTOLINK_RE = re.compile(r"^<(https?://[^\s<>]+)>")
_HTML_A_OPEN_RE = re.compile(r"^<[aA](?=[\s>])((?:\"[^\"]*\"|'[^']*'|[^\"'>])*)>")
_HTML_A_CLOSE_RE = re.compile(r"^</[aA]\s*>")
_HTML_TAG_RE = re.compile(r"^</?[A-Za-z][A-Za-z0-9-]*(?:\s+(?:\"[^\"]*\"|'[^']*'|[^\"'>])*)?/?>")
_HREF_ATTR_RE = re.compile(r"""(?i)(?:^|\s)href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""")
_ENTITY_END_RE = re.compile(r"&[A-Za-z0-9]+;$")


def _parse_ver(ver: str) -> tuple[int, int, int]:
    m = _SEMVER_PARTS_RE.fullmatch(ver.strip())
    if not m:
        raise ValueError(f"invalid version `{ver}` (expected X.Y.Z)")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _norm_ref_label(label: str) -> str:
    return " ".join(label.strip().split()).casefold()


def _line_fence_mask(lines: list[str]) -> list[bool]:
    """Return per-line boolean mask: True for lines inside or bounding fenced code blocks."""
    masked = [False] * len(lines)
    fence_char = ""
    fence_len = 0
    for idx, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        if not fence_char:
            m = _FENCE_OPEN_RE.match(line)
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                masked[idx] = True
        else:
            masked[idx] = True
            close_re = re.compile(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")
            if close_re.match(line):
                fence_char = ""
                fence_len = 0
    return masked


def _non_fenced_ranges(
    lines: list[str], starts: list[int], fenced: list[bool]
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx, _raw in enumerate(lines):
        if not fenced[idx]:
            if run_start is None:
                run_start = starts[idx]
        elif run_start is not None:
            ranges.append((run_start, starts[idx]))
            run_start = None
    if run_start is not None:
        end = starts[-1] + len(lines[-1]) if lines else 0
        ranges.append((run_start, end))
    return ranges


def find_gate_section_spans(body: str) -> tuple[list[tuple[int, int, str]], str | None]:
    """Locate every managed (`marked`) and outside legacy (`legacy`) device-gate section in `body`.

    Fails closed (returns non-None error) on unclosed/nested/unmatched markers or duplicate
    device-gate sections. Ignores markers and headings inside fenced code blocks.
    """
    lines = body.splitlines(keepends=True)
    starts: list[int] = []
    pos = 0
    for raw in lines:
        starts.append(pos)
        pos += len(raw)
    fenced = _line_fence_mask(lines)

    # 1. Scan non-fenced text (skipping inline code spans) for managed HTML comment markers.
    marked: list[tuple[int, int, str]] = []
    open_start: int | None = None
    for r_start, r_end in _non_fenced_ranges(lines, starts, fenced):
        pos = r_start
        while pos < r_end:
            if body[pos] == "`":
                k = 1
                while pos + k < r_end and body[pos + k] == "`":
                    k += 1
                j = pos + k
                found = -1
                while j < r_end:
                    if body[j] == "`":
                        m_len = 1
                        while j + m_len < r_end and body[j + m_len] == "`":
                            m_len += 1
                        if m_len == k:
                            found = j + m_len
                            break
                        j += m_len
                    else:
                        j += 1
                pos = found if found != -1 else (pos + k)
                continue
            if body.startswith(GATE_NOTES_START, pos):
                if open_start is not None:
                    return [], "nested or duplicate managed device-gate start marker"
                open_start = pos
                pos += len(GATE_NOTES_START)
                continue
            if body.startswith(GATE_NOTES_END, pos):
                if open_start is None:
                    return [], "unmatched managed device-gate end marker"
                end_pos = pos + len(GATE_NOTES_END)
                marked.append((open_start, end_pos, "marked"))
                open_start = None
                pos = end_pos
                continue
            pos += 1
    if open_start is not None:
        return [], "unclosed managed device-gate start marker"

    # Build character mask for marked blocks and non-marker HTML comments (outside fences).
    def _in_marked(offset: int) -> bool:
        return any(s <= offset < e for s, e, _ in marked)

    # Track generic HTML comments outside fences and outside marked spans so commented headings are ignored.
    comment_spans: list[tuple[int, int]] = []
    for r_start, r_end in _non_fenced_ranges(lines, starts, fenced):
        i = r_start
        while i < r_end:
            c_idx = body.find("<!--", i, r_end)
            if c_idx == -1:
                break
            if _in_marked(c_idx):
                # Skip past the enclosing marked span.
                for s, e, _ in marked:
                    if s <= c_idx < e:
                        i = e
                        break
                continue
            c_end = body.find("-->", c_idx + 4, r_end)
            if c_end == -1:
                comment_spans.append((c_idx, r_end))
                break
            comment_spans.append((c_idx, c_end + 3))
            i = c_end + 3

    def _in_comment(offset: int) -> bool:
        return any(s <= offset < e for s, e in comment_spans)

    # 2. Scan for legacy H3 gate headings outside fences, marked blocks, and HTML comments.
    legacy: list[tuple[int, int, str]] = []
    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        line_start = starts[idx]
        if (
            not fenced[idx]
            and not _in_marked(line_start)
            and not _in_comment(line_start)
            and _GATE_HEADING_RE.match(lines[idx].rstrip("\r\n"))
        ):
            j = idx + 1
            while j < n_lines:
                if _in_marked(starts[j]):
                    break
                if not fenced[j] and not _in_comment(starts[j]):
                    stripped = lines[j].rstrip("\r\n")
                    if _ATX_H1_H3_RE.match(stripped):
                        break
                    if (
                        j > idx + 1
                        and not lines[j - 1].strip()
                        and j + 1 < n_lines
                        and not fenced[j + 1]
                        and stripped.strip()
                        and not stripped.lstrip().startswith("#")
                        and _SETEXT_UNDERLINE_RE.match(lines[j + 1].rstrip("\r\n"))
                    ):
                        break
                j += 1
            last_nb = idx
            for k in range(j - 1, idx - 1, -1):
                if lines[k].strip():
                    last_nb = k
                    break
            end_off = starts[last_nb] + len(lines[last_nb].rstrip("\r\n"))
            legacy.append((line_start, end_off, "legacy"))
            idx = j
            continue
        idx += 1

    spans = sorted(marked + legacy, key=lambda item: item[0])
    if len(spans) > 1:
        return spans, f"ambiguous duplicate device-gate sections ({len(spans)} found)"
    return spans, None


def _strip_gfm_trailing_punct(url: str) -> str:
    while url:
        ch = url[-1]
        if (
            ch in "?!.,:*_~"
            or (ch == ")" and url.count(")") > url.count("("))
            or (ch == "]" and url.count("]") > url.count("["))
            or (ch == ";" and not _ENTITY_END_RE.search(url))
        ):
            url = url[:-1]
        else:
            break
    return url


def _find_closing_bracket(text: str, start: int) -> int:
    """Find matching `]` for `[` at `start`, skipping escapes, code spans, and HTML comments."""
    depth = 1
    i = start + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if text.startswith("<!--", i):
            end = text.find("-->", i + 4)
            i = (end + 3) if end != -1 else n
            continue
        if ch == "`":
            k = 1
            while i + k < n and text[i + k] == "`":
                k += 1
            j = i + k
            found = -1
            while j < n:
                if text[j] == "`":
                    m = 1
                    while j + m < n and text[j + m] == "`":
                        m += 1
                    if m == k:
                        found = j + m
                        break
                    j += m
                else:
                    j += 1
            i = found if found != -1 else (i + k)
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _parse_inline_link_dest(text: str, open_paren: int) -> tuple[str, int] | None:
    """Parse Markdown inline link destination starting at `(` -> `(dest, close_paren_idx)`."""
    n = len(text)
    i = open_paren + 1
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i >= n:
        return None
    if text[i] == "<":
        j = i + 1
        while j < n and text[j] not in ">\r\n":
            if text[j] == "\\" and j + 1 < n:
                j += 2
            else:
                j += 1
        if j >= n or text[j] != ">":
            return None
        dest = text[i + 1 : j]
        i = j + 1
    else:
        j = i
        pdepth = 0
        while j < n and text[j] not in " \t\r\n":
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "(":
                pdepth += 1
            elif text[j] == ")":
                if pdepth == 0:
                    break
                pdepth -= 1
            j += 1
        dest = text[i:j]
        i = j
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i < n and text[i] in "\"'(":
        closer = ")" if text[i] == "(" else text[i]
        i += 1
        while i < n and text[i] != closer:
            if text[i] == "\\" and i + 1 < n:
                i += 2
            else:
                i += 1
        if i >= n:
            return None
        i += 1
        while i < n and text[i] in " \t\r\n":
            i += 1
    if i >= n or text[i] != ")":
        return None
    return dest, i


def extract_visible_receipt_links(body: str, repo: str) -> dict[str, set[str]]:
    """Extract visible GFM receipt links (`path -> {sha40}`) from release notes.

    Recognizes Markdown inline/reference links, angle-bracket autolinks, HTML `<a href>`, and GFM
    bare URLs (with GFM trailing punctuation stripping). Ignores HTML comments, fenced/inline code,
    Markdown link labels, images, unused reference definitions, and non-`<a>` HTML attributes.
    """
    exact_re = re.compile(
        rf"^https://github\.com/{re.escape(repo)}/blob/([0-9a-f]{{40}})/({RECEIPT_REL_PATTERN})$"
    )
    linked: dict[str, set[str]] = {}

    def _record(url: str, *, bare: bool) -> None:
        cleaned = _strip_gfm_trailing_punct(url.strip()) if bare else url.strip()
        m = exact_re.fullmatch(cleaned)
        if m:
            linked.setdefault(m.group(2), set()).add(m.group(1))

    # Strip fenced code blocks and extract Markdown link reference definitions.
    lines = body.splitlines(keepends=True)
    fenced = _line_fence_mask(lines)
    ref_defs: dict[str, str] = {}
    visible_parts: list[str] = []
    in_comment = False
    for idx, raw in enumerate(lines):
        if fenced[idx]:
            visible_parts.append("\n")
            continue
        stripped = raw.rstrip("\r\n")
        if not in_comment:
            m_ref = _REF_DEF_RE.match(stripped)
            if m_ref:
                key = _norm_ref_label(m_ref.group(1))
                dest = m_ref.group(2) if m_ref.group(2) is not None else m_ref.group(3)
                ref_defs.setdefault(key, dest)
                visible_parts.append("\n")
                continue
        c_open = stripped.rfind("<!--")
        c_close = stripped.rfind("-->")
        if not in_comment:
            if c_open != -1 and c_close < c_open + 4:
                in_comment = True
        elif c_close != -1:
            in_comment = c_open > c_close
        visible_parts.append(raw)

    text = "".join(visible_parts)
    n = len(text)
    i = 0
    in_html_a = False

    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if text.startswith("<!--", i):
            end = text.find("-->", i + 4)
            i = (end + 3) if end != -1 else n
            continue
        if ch == "`":
            k = 1
            while i + k < n and text[i + k] == "`":
                k += 1
            j = i + k
            found = -1
            while j < n:
                if text[j] == "`":
                    m_len = 1
                    while j + m_len < n and text[j + m_len] == "`":
                        m_len += 1
                    if m_len == k:
                        found = j + m_len
                        break
                    j += m_len
                else:
                    j += 1
            i = found if found != -1 else (i + k)
            continue
        if ch == "<":
            m_auto = _AUTOLINK_RE.match(text, i)
            if m_auto:
                if not in_html_a:
                    _record(m_auto.group(1), bare=False)
                i = m_auto.end()
                continue
            m_a_open = _HTML_A_OPEN_RE.match(text, i)
            if m_a_open:
                m_href = _HREF_ATTR_RE.search(m_a_open.group(1))
                if m_href:
                    raw_href = m_href.group(1) or m_href.group(2) or m_href.group(3) or ""
                    _record(html.unescape(raw_href), bare=False)
                in_html_a = True
                i = m_a_open.end()
                continue
            m_a_close = _HTML_A_CLOSE_RE.match(text, i)
            if m_a_close:
                in_html_a = False
                i = m_a_close.end()
                continue
            m_tag = _HTML_TAG_RE.match(text, i)
            if m_tag:
                i = m_tag.end()
                continue
            i += 1
            continue
        if ch == "[" or (ch == "!" and i + 1 < n and text[i + 1] == "["):
            is_img = ch == "!"
            lb = i + 1 if is_img else i
            rb = _find_closing_bracket(text, lb)
            if rb != -1:
                if rb + 1 < n and text[rb + 1] == "(":
                    parsed = _parse_inline_link_dest(text, rb + 1)
                    if parsed is not None:
                        dest, end_p = parsed
                        if not is_img and not in_html_a:
                            _record(dest, bare=False)
                        i = end_p + 1
                        continue
                if rb + 1 < n and text[rb + 1] == "[":
                    rb2 = _find_closing_bracket(text, rb + 1)
                    if rb2 != -1:
                        ref_raw = text[rb + 2 : rb2] or text[lb + 1 : rb]
                        key = _norm_ref_label(ref_raw)
                        if key in ref_defs:
                            if not is_img and not in_html_a:
                                _record(ref_defs[key], bare=False)
                            i = rb2 + 1
                            continue
                key = _norm_ref_label(text[lb + 1 : rb])
                if key in ref_defs:
                    if not is_img and not in_html_a:
                        _record(ref_defs[key], bare=False)
                    i = rb + 1
                    continue
            i += 2 if is_img else 1
            continue
        if (
            not in_html_a
            and text.startswith("https://", i)
            and (i == 0 or text[i - 1].isspace() or text[i - 1] in "(*_~[:>")
        ):
            j = i + 8
            while j < n and not text[j].isspace() and text[j] not in "<>":
                j += 1
            _record(text[i:j], bare=True)
            i = j
            continue
        i += 1

    return linked


def validate_release_notes_receipt_links(
    body: str,
    *,
    ver: str,
    repo: str,
    required_paths: list[str] | None = None,
    expected_receipt_sha: str = "",
) -> tuple[str, dict[str, set[str]], str | None]:
    """Shared gate-section & visible-receipt-link validator for live verify, promote, and reconcile."""
    tag = f"v{ver}"
    spans, span_err = find_gate_section_spans(body)
    if span_err:
        return "", {}, f"{tag} {span_err}"

    gate_text = body[spans[0][0] : spans[0][1]] if len(spans) == 1 else body
    if re.search(r"\bPENDING\b", gate_text):
        return "", {}, f"{tag} stable release notes still mark device gates PENDING"
    if _parse_ver(ver) <= (0, 3, 0):
        return "", {}, None

    manifest_rel = f"eval/published/release_gates/{tag}.json"
    linked = extract_visible_receipt_links(body, repo)
    if manifest_rel not in linked:
        return "", linked, f"{tag} stable release notes missing pinned link to `{manifest_rel}`"
    if len(linked[manifest_rel]) != 1:
        pins = ", ".join(sorted(p[:12] for p in linked[manifest_rel]))
        return (
            "",
            linked,
            f"{tag} release manifest `{manifest_rel}` must pin 1 SHA (found {pins})",
        )
    receipt_sha = next(iter(linked[manifest_rel]))
    if expected_receipt_sha and receipt_sha != expected_receipt_sha:
        return (
            "",
            linked,
            f"{tag} release manifest `{manifest_rel}` pins `{receipt_sha[:12]}`, expected `{expected_receipt_sha[:12]}`",
        )
    for path in required_paths or []:
        pins = linked.get(path)
        if not pins:
            return (
                "",
                linked,
                f"release notes missing pinned link to `{path}` at `{receipt_sha[:12]}`",
            )
        if pins != {receipt_sha}:
            seen = ", ".join(sorted(p[:12] for p in pins))
            return (
                "",
                linked,
                f"release receipt `{path}` must pin only `{receipt_sha[:12]}` (found {seen})",
            )
    return receipt_sha, linked, None


def render_device_gate_block(
    gate_doc: dict[str, Any], *, repo: str, commit_sha: str, receipt_sha: str = ""
) -> str:
    """Render the managed ADR-0005 / ADR-0007 release notes section pinned to receipt_sha."""
    ref_pin = receipt_sha.strip() or str(gate_doc.get("receipt_commit_sha") or "").strip() or "main"
    if gate_doc.get("ready"):
        c = gate_doc["gates"]["cuda"]
        m = gate_doc["gates"]["metal"]
        c_url = f"https://github.com/{repo}/blob/{ref_pin}/{c['receipt_ref']}"
        m_url = f"https://github.com/{repo}/blob/{ref_pin}/{m['receipt_ref']}"
        manifest_url = f"https://github.com/{repo}/blob/{ref_pin}/{gate_doc['receipt_manifest']}"
        body = (
            f"VERIFIED for `{commit_sha}` "
            f"(manifest [`{gate_doc['receipt_manifest']}`]({manifest_url}) at `{ref_pin[:12]}`): "
            f"CUDA ({c['device']}): [`{c['receipt_ref']}`]({c_url}); "
            f"Metal ({m['device']}, 0-ULP shader manifest `{m['shader_manifest_sha256'][:12]}`): "
            f"[`{m['receipt_ref']}`]({m_url})."
        )
    else:
        reasons = "; ".join(gate_doc.get("errors", [])[:3]) or "receipt manifest missing"
        ver = gate_doc.get("version", "unknown")
        body = (
            f"PENDING: Published as a GitHub pre-release because verified RTX 4090 (CUDA) + "
            f"Apple Silicon (Metal) device gate receipts (`eval/published/release_gates/v{ver}.json` "
            f"on `main`) are not yet verified for `{commit_sha}` ({reasons}; ADR-0005 / ADR-0007)."
        )
    return f"{GATE_NOTES_START}\n{GATE_HEADING}\n\n{body}\n{GATE_NOTES_END}"


def reconcile_release_notes(
    existing_body: str,
    gate_doc: dict[str, Any],
    *,
    repo: str,
    commit_sha: str,
    receipt_sha: str = "",
) -> tuple[str, bool]:
    """Update only the managed device-gate section while preserving unrelated notes byte-stably."""
    body = existing_body or ""
    spans, span_err = find_gate_section_spans(body)
    if span_err:
        raise ValueError(f"cannot reconcile release notes: {span_err}")

    nl = "\r\n" if "\r\n" in body else "\n"
    managed = render_device_gate_block(
        gate_doc, repo=repo, commit_sha=commit_sha, receipt_sha=receipt_sha
    ).replace("\n", nl)

    if len(spans) == 1:
        s, e, kind = spans[0]
        prefix, suffix = body[:s], body[e:]
        if kind == "legacy":
            if suffix == "":
                suffix = nl
            elif (
                suffix.startswith(nl)
                and not suffix.startswith(nl + nl)
                and suffix[len(nl) :].strip()
            ):
                suffix = nl + suffix
        updated = prefix + managed + suffix
    elif body.strip() in ("", "PENDING"):
        updated = managed + nl
    else:
        updated = body.rstrip("\r\n") + nl + nl + managed + nl

    if gate_doc.get("ready"):
        ver = str(gate_doc.get("version") or "").strip()
        if not ver:
            m_tag = re.search(
                r"v(\d+\.\d+\.\d+)\.json$", str(gate_doc.get("receipt_manifest") or "")
            )
            ver = m_tag.group(1) if m_tag else ""
        if ver:
            gates = gate_doc.get("gates") or {}
            req_paths = [
                str(gate_doc.get("receipt_manifest") or f"eval/published/release_gates/v{ver}.json")
            ]
            for k in ("cuda", "metal"):
                ref = (gates.get(k) or {}).get("receipt_ref")
                if isinstance(ref, str) and ref:
                    req_paths.append(ref)
            ref_pin = receipt_sha.strip() or str(gate_doc.get("receipt_commit_sha") or "").strip()
            _, _, val_err = validate_release_notes_receipt_links(
                updated,
                ver=ver,
                repo=repo,
                required_paths=req_paths,
                expected_receipt_sha=ref_pin if _SHA40_RE.fullmatch(ref_pin) else "",
            )
            if val_err:
                raise ValueError(f"reconciled release notes failed verification: {val_err}")

    return updated, updated != body
