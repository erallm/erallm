"""Stdlib-only source/TOML/YAML-subset parsers and unique-match helpers for `scripts/release.py`."""

from __future__ import annotations

import ast
import re


def replace_once(text: str, pattern: str, repl: str, label: str) -> str:
    rx = re.compile(pattern, flags=re.MULTILINE)
    m = rx.search(text)
    if m is None:
        raise ValueError(f"{label}: expected 1 match for pattern `{pattern}`, found 0")
    pos, n = m.start() + 1, 1
    while pos <= len(text) and (nxt := rx.search(text, pos)) is not None:
        n += 1
        pos = nxt.start() + 1
    if n != 1:
        raise ValueError(f"{label}: expected 1 match for pattern `{pattern}`, found {n}")
    return text[: m.start()] + m.expand(repl) + text[m.end() :]


def toml_table_ranges(text: str) -> list[tuple[str, int, int]]:
    """Return `(table_name, body_start, body_end)` for top-level TOML table headers."""
    ranges: list[tuple[str, int, int]] = []
    delim: str | None = None
    cur_name: str | None = None
    depth = cur_start = pos = 0
    for line in text.splitlines(keepends=True):
        line_start, pos = pos, pos + len(line)
        if delim is None and depth == 0:
            hm = re.match(r"^\s*(\[\[?)(.+?)(\]\]?)\s*(?:#.*)?$", line)
            if hm and len(hm.group(1)) == len(hm.group(3)):
                if cur_name is not None:
                    ranges.append((cur_name, cur_start, line_start))
                cur_name, cur_start = hm.group(2).strip(), pos
                continue
        i, n = 0, len(line)
        while i < n:
            ch = line[i]
            if delim is not None:
                if delim in ('"""', "'''"):
                    if delim == '"""' and ch == "\\":
                        i += 2
                        continue
                    if line.startswith(delim, i):
                        end_q = i + 3
                        while end_q < n and line[end_q] == delim[0] and end_q - i < 5:
                            end_q += 1
                        delim, i = None, end_q
                        continue
                elif delim == '"' and ch == "\\":
                    i += 2
                    continue
                elif ch == delim:
                    delim = None
                i += 1
                continue
            if ch == "#":
                break
            if line.startswith(('"""', "'''"), i):
                delim, i = line[i : i + 3], i + 3
                continue
            if ch in ('"', "'"):
                delim = ch
            elif ch in "[{":
                depth += 1
            elif ch in "]}" and depth > 0:
                depth -= 1
            i += 1
    if cur_name is not None:
        ranges.append((cur_name, cur_start, len(text)))
    return ranges


def replace_toml_section_once(text: str, section: str, pattern: str, repl: str, label: str) -> str:
    sec_ranges = [(s, e) for name, s, e in toml_table_ranges(text) if name == section]
    if len(sec_ranges) != 1:
        raise ValueError(f"{label}: expected 1 `[{section}]` section, found {len(sec_ranges)}")
    start, end = sec_ranges[0]
    return text[:start] + replace_once(text[start:end], pattern, repl, label) + text[end:]


def _scan_yaml_quote(line: str, quote: str | None) -> str | None:
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if quote == "'":
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 2
                    continue
                quote = None
        elif quote == '"':
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                quote = None
        else:
            if ch == "#" and (i == 0 or line[i - 1] in " \t"):
                break
            if ch in ("'", '"'):
                quote = ch
        i += 1
    return quote


_YAML_UNSUPPORTED_START = ("{", "[", "&", "*", "!")


_QUOTED_YAML_KEY_RE = re.compile(r'^(?:"(?:\\.|[^"\\\r\n])*"|\'(?:\'\'|[^\'\r\n])*\')[ \t]*:')


def _yaml_value_after_prefix(ind_s: str, label: str) -> str:
    s = ind_s
    while s.startswith(("- ", "-\t")) or s == "-":
        s = s[1:].lstrip(" \t")
    if s.startswith(("?", ":")):
        raise ValueError(f"{label}: explicit YAML key/value syntax is not supported")
    if _QUOTED_YAML_KEY_RE.match(s):
        raise ValueError(f"{label}: quoted YAML mapping keys are not supported")
    m = re.match(r"^[A-Za-z0-9_-]+[ \t]*:(.*)$", s)
    return m.group(1).lstrip(" \t") if m else s


def _parse_citation_top_level(text: str, label: str) -> dict[str, tuple[int, int, str]]:
    fields: dict[str, tuple[int, int, str]] = {}
    quote: str | None = None
    block_indent: int | None = None
    pos = 0
    for line in text.splitlines(keepends=True):
        line_start, pos = pos, pos + len(line)
        body = line.rstrip("\r\n")
        if quote is not None:
            quote = _scan_yaml_quote(body, quote)
            continue
        if block_indent is not None:
            if not body.strip():
                continue
            indent = len(body) - len(body.lstrip(" \t"))
            if indent > block_indent:
                continue
            block_indent = None
        if not body.strip() or body.lstrip().startswith("#"):
            continue
        if body[0] in " \t":
            indent = len(body) - len(body.lstrip(" \t"))
            ind_s = body[indent:]
            val_s = _yaml_value_after_prefix(ind_s, label)
            if ind_s.startswith(_YAML_UNSUPPORTED_START) or val_s.startswith(
                _YAML_UNSUPPORTED_START
            ):
                raise ValueError(f"{label}: YAML flow collections/anchors are not supported")
            if re.match(r"^[|>][+-]?\d*[+-]?(?:[ \t]*(?:#.*)?)?$", val_s):
                block_indent = indent
            elif val_s.startswith(("'", '"')):
                quote = _scan_yaml_quote(val_s, None)
            continue
        if body.startswith(_YAML_UNSUPPORTED_START):
            raise ValueError(f"{label}: YAML flow collections/anchors are not supported")
        if body.startswith(('"', "'")):
            if re.match(r'^(?:"(?:\\.|[^"\\\r\n])*"|\'(?:\'\'|[^\'\r\n])*\')[ \t]*:', body):
                raise ValueError(f"{label}: quoted top-level key is not supported")
            raise ValueError(f"{label}: unsupported top-level YAML syntax")
        m = re.match(r"^([A-Za-z0-9_-]+)[ \t]*:(.*)$", body)
        if not m:
            raise ValueError(f"{label}: unsupported top-level YAML syntax")
        key, rest = m.group(1), m.group(2)
        if key in fields:
            raise ValueError(f"{label}: duplicate top-level key `{key}`")
        fields[key] = (line_start, pos, rest)
        stripped = rest.lstrip(" \t")
        if stripped.startswith(_YAML_UNSUPPORTED_START):
            raise ValueError(f"{label}: YAML flow collections/anchors are not supported")
        if re.match(r"^[|>][+-]?\d*[+-]?(?:[ \t]*(?:#.*)?)?$", stripped):
            block_indent = 0
        elif stripped.startswith(("'", '"')):
            quote = _scan_yaml_quote(stripped, None)
    if quote is not None:
        raise ValueError(f"{label}: unterminated quoted scalar")
    return fields


def _decode_yaml_scalar(raw_rest: str, key: str, label: str) -> str:
    s = raw_rest.strip()
    if not s or s.startswith(("|", ">")):
        raise ValueError(f"{label}: `{key}:` must be a single-line scalar")
    if s[0] == '"':
        m = re.match(r'^"([^"\\]*)"[ \t]*(?:#.*)?$', s)
        if not m:
            raise ValueError(f"{label}: invalid double-quoted `{key}:` scalar")
        return m.group(1).strip()
    if s[0] == "'":
        m = re.match(r"^'([^']*)'[ \t]*(?:#.*)?$", s)
        if not m:
            raise ValueError(f"{label}: invalid single-quoted `{key}:` scalar")
        return m.group(1).strip()
    m = re.match(r"^([^#]+?)(?:[ \t]+#.*)?$", s)
    if not m:
        raise ValueError(f"{label}: invalid `{key}:` scalar")
    return m.group(1).strip()


def parse_citation_version(text: str, label: str = "CITATION.cff") -> str:
    fields = _parse_citation_top_level(text, label)
    if "version" not in fields:
        raise ValueError(f"{label}: missing `version:` field")
    return _decode_yaml_scalar(fields["version"][2], "version", label)


def parse_citation_date(text: str, label: str = "CITATION.cff") -> str:
    fields = _parse_citation_top_level(text, label)
    if "date-released" not in fields:
        raise ValueError(f"{label}: missing `date-released:` field")
    return _decode_yaml_scalar(fields["date-released"][2], "date-released", label)


def plan_citation_edit(
    text: str, ver_s: str, release_date: str, label: str = "CITATION.cff"
) -> str:
    fields = _parse_citation_top_level(text, label)
    edits: list[tuple[int, int, str]] = []
    for key, val in (("version", ver_s), ("date-released", release_date)):
        if key not in fields:
            raise ValueError(f"{label}: missing `{key}:` field")
        s, e, _ = fields[key]
        line_txt = text[s:e]
        updated = replace_once(
            line_txt,
            rf'^({re.escape(key)}:[ \t]*")[^"]+(")',
            rf"\g<1>{val}\g<2>",
            f"{label} {key}",
        )
        edits.append((s, e, updated))
    out = text
    for s, e, rep in sorted(edits, key=lambda x: x[0], reverse=True):
        out = out[:s] + rep + out[e:]
    if (got_v := parse_citation_version(out, label)) != ver_s:
        raise ValueError(f"{label}: planned version `{got_v}` != `{ver_s}`")
    got_d = _decode_yaml_scalar(
        _parse_citation_top_level(out, label)["date-released"][2], "date-released", label
    )
    if got_d != release_date:
        raise ValueError(f"{label}: planned date-released `{got_d}` != `{release_date}`")
    return out


def _binds_version(n: ast.AST, allowed: set[ast.Name]) -> bool:
    if isinstance(n, ast.Name):
        return (
            n.id == "__version__" and isinstance(n.ctx, (ast.Store, ast.Del)) and n not in allowed
        )
    if isinstance(n, ast.alias):
        return n.name == "*" or (n.asname or n.name.split(".")[0]) == "__version__"
    if isinstance(n, ast.MatchMapping):
        return n.rest == "__version__"
    bind_t = (
        ast.ExceptHandler,
        ast.MatchAs,
        ast.MatchStar,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
    )
    return isinstance(n, bind_t) and n.name == "__version__"


def extract_init_version(text: str, label: str) -> str:
    try:
        tree = ast.parse(text, filename=label)
    except SyntaxError as exc:
        raise ValueError(f"{label}: syntax error: {exc.msg}") from exc
    valid: list[tuple[ast.Name, str]] = []
    for s in tree.body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            tgt = s.targets[0]
        elif isinstance(s, ast.AnnAssign):
            tgt = s.target
        else:
            continue
        if (
            isinstance(tgt, ast.Name)
            and tgt.id == "__version__"
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        ):
            valid.append((tgt, s.value.value))
    allowed = {t for t, _ in valid}
    if any(_binds_version(n, allowed) for n in ast.walk(tree)):
        raise ValueError(f"{label}: non-literal or dynamic __version__ binding")
    if len(valid) != 1:
        raise ValueError(f"{label}: expected 1 top-level literal __version__, found {len(valid)}")
    return valid[0][1]


def pep503_dep_name(spec: str) -> str | None:
    m = re.match(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)", spec)
    return re.sub(r"[-_.]+", "-", m.group(1)).lower() if m else None
