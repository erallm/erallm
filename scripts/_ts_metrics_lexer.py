"""Zero-dependency TypeScript lexer and object-literal reader for `metrics_checks.py`."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

_TS_WS_RE = re.compile(r"\s+")
_TS_LINE_TERM_RE = re.compile(r"[\r\n\u2028\u2029]")
_TS_STR_RE = re.compile(
    r'"(?:\\(?:\r\n|[\s\S])|[^"\\\r\n])*"|\'(?:\\(?:\r\n|[\s\S])|[^\'\\\r\n])*\''
)
_TS_REGEX_RE = re.compile(
    r"/(?:\\[^\r\n\u2028\u2029]|\[(?:\\[^\r\n\u2028\u2029]|[^\]\\\r\n\u2028\u2029])*\]|[^/\\\[\r\n\u2028\u2029])+/[A-Za-z]*"
)
_TS_TPL_RE = re.compile(r"(?:\\[\s\S]|[^\\`$]|\$(?!\{))*(`|\$\{|\Z)")
_TS_NUM_RE = re.compile(
    r"0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|"
    r"(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?"
)
_TS_ID_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_TS_PUNCT_RE = re.compile(r"\.\.\.|=>|\+\+|--|.")
_TS_ESC_RE = re.compile(
    r"\\(?:\r\n|[\n\r\u2028\u2029]|u\{([0-9a-fA-F]+)\}|u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(.))"
)
_TS_RE_KW = re.compile(
    r"^(?:return|case|of|in|typeof|void|delete|throw|new|yield|await|else|do|instanceof|as|satisfies)$"
)
_TS_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v", "0": "\0"}
_TS_DIV_PUNCTS = frozenset({")", "]", "++", "--"})
_TS_NO_RE = frozenset({"number", "string", "template", "template_tail", "regex"})

TsToken = tuple[str, str, int, int]
TsObj = dict[str, list[TsToken]]


def tokenize_ts(text: str, *, include_comments: bool = False) -> list[TsToken]:
    """Single-pass TypeScript lexer for strings, templates, regexes, and comments."""
    tokens: list[TsToken] = []
    tpl_braces: list[int] = []
    prev: TsToken | None = None
    i, n = 0, len(text)
    while i < n:
        if (m := _TS_WS_RE.match(text, i)) is not None:
            i = m.end()
            continue
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] in ("/", "*"):
            if text[i + 1] == "/":
                m_eol = _TS_LINE_TERM_RE.search(text, i + 2)
                kind, end = "line_comment", n if m_eol is None else m_eol.start()
            else:
                j = text.find("*/", i + 2)
                kind, end = "block_comment", n if j == -1 else j + 2
            if include_comments:
                tokens.append((kind, text[i:end], i, end))
            i = end
            continue
        can_re = prev is None or (
            bool(_TS_RE_KW.match(prev[1]))
            if prev[0] == "ident"
            else prev[0] not in _TS_NO_RE and not (prev[0] == "punct" and prev[1] in _TS_DIV_PUNCTS)
        )
        if ch == "/" and can_re and (m := _TS_REGEX_RE.match(text, i)) is not None:
            kind, end = "regex", m.end()
        elif ch in ('"', "'") and (m := _TS_STR_RE.match(text, i)) is not None:
            kind, end = "string", m.end()
        elif ch == "`" or (ch == "}" and tpl_braces and tpl_braces[-1] == 0):
            m_tpl = _TS_TPL_RE.match(text, i + 1)
            assert m_tpl is not None
            end = m_tpl.end()
            is_expr, cont = m_tpl.group(1) == "${", ch == "}"
            if is_expr:
                kind = "template_middle" if cont else "template_head"
                if not cont:
                    tpl_braces.append(0)
            else:
                kind = "template_tail" if cont else "template"
                if cont:
                    tpl_braces.pop()
        elif (m := _TS_NUM_RE.match(text, i)) is not None:
            kind, end = "number", m.end()
        elif (m := _TS_ID_RE.match(text, i)) is not None:
            kind, end = "ident", m.end()
        else:
            if tpl_braces and ch in ("{", "}"):
                tpl_braces[-1] += 1 if ch == "{" else -1
            m_p = _TS_PUNCT_RE.match(text, i)
            assert m_p is not None
            kind, end = "punct", m_p.end()
        prev = (kind, text[i:end], i, end)
        tokens.append(prev)
        i = end
    return tokens


def strip_ts_comments(text: str) -> str:
    """Strip `//` and `/* */` comments while preserving strings, templates, regexes, and newlines."""
    out: list[str] = []
    last = 0
    for kind, val, start, end in tokenize_ts(text, include_comments=True):
        if kind in ("line_comment", "block_comment"):
            out.append(text[last:start])
            if kind == "block_comment":
                out.append("\n" * val.count("\n") or " ")
            last = end
    out.append(text[last:])
    return "".join(out)


def _tok_delta(t: TsToken) -> int:
    if t[0] == "template_head" or (t[0] == "punct" and t[1] in "{[("):
        return 1
    return -1 if t[0] == "template_tail" or (t[0] == "punct" and t[1] in "}])") else 0


def _match_delim(tokens: Sequence[TsToken], start: int) -> int | None:
    depth = 0
    for idx in range(start, len(tokens)):
        depth += _tok_delta(tokens[idx])
        if depth == 0:
            return idx
    return None


def _is_simple_as_tail(tail: Sequence[TsToken]) -> bool:
    return not tail or (len(tail) == 2 and tail[0][:2] == ("ident", "as") and tail[1][0] == "ident")


def _consume_type_ref(tokens: Sequence[TsToken], idx: int) -> int | None:
    n = len(tokens)
    if idx < n and tokens[idx][:2] == ("ident", "readonly"):
        idx += 1
    if idx >= n or tokens[idx][0] != "ident" or tokens[idx][1] == "const":
        return None
    idx += 1
    if idx < n and tokens[idx][:2] == ("punct", "<"):
        idx += 1
        while True:
            if (nxt := _consume_type_ref(tokens, idx)) is None:
                return None
            idx = nxt
            if idx < n and tokens[idx][:2] == ("punct", ","):
                idx += 1
                continue
            if idx < n and tokens[idx][:2] == ("punct", ">"):
                idx += 1
                break
            return None
    while (
        idx + 1 < n and tokens[idx][:2] == ("punct", "[") and tokens[idx + 1][:2] == ("punct", "]")
    ):
        idx += 2
    return idx


def _is_valid_block_suffix(tail: Sequence[TsToken]) -> bool:
    if not tail:
        return True
    if tail[0][:2] == ("ident", "as") and len(tail) == 2 and tail[1][:2] == ("ident", "const"):
        return True
    if tail[0][:2] not in (("ident", "as"), ("ident", "satisfies")):
        return False
    return _consume_type_ref(tail, 1) == len(tail)


def ts_block_items(tokens: Sequence[TsToken] | None, open_ch: str) -> list[list[TsToken]] | None:
    if not tokens:
        return None
    s = list(tokens)
    while len(s) >= 2 and s[0][:2] == ("punct", "(") and _match_delim(s, 0) == len(s) - 1:
        s = s[1:-1]
    if not s or s[0][:2] != ("punct", open_ch) or (end := _match_delim(s, 0)) is None:
        return None
    if not _is_valid_block_suffix(s[end + 1 :]):
        return None
    items: list[list[TsToken]] = []
    cur: list[TsToken] = []
    depth = 0
    for tok in s[1:end]:
        if depth == 0 and tok[:2] == ("punct", ","):
            if not cur:
                return None
            items.append(cur)
            cur = []
            continue
        cur.append(tok)
        depth += _tok_delta(tok)
    if cur:
        items.append(cur)
    return items


def collect_ts_exports(tokens: Sequence[TsToken]) -> dict[str, list[TsToken]]:
    exports: dict[str, list[TsToken]] = {}
    hdr, stop = (("ident", "export"), ("ident", "const")), (("punct", ";"), ("ident", "export"))
    depth, i, n = 0, 0, len(tokens)
    while i < n:
        is_exp = (
            depth == 0
            and i + 2 < n
            and (tokens[i][:2], tokens[i + 1][:2]) == hdr
            and tokens[i + 2][0] == "ident"
        )
        if not is_exp:
            depth += _tok_delta(tokens[i])
            i += 1
            continue
        name, td, ang = tokens[i + 2][1], 0, 0
        for j in range(i + 3, n):
            t = tokens[j]
            if td == 0 and ang == 0 and t[:2] == ("punct", "="):
                k, vd = j + 1, 0
                while k < n and (vd > 0 or tokens[k][:2] not in stop):
                    vd += _tok_delta(tokens[k])
                    k += 1
                exports.setdefault(name, list(tokens[j + 1 : k]))
                i = k - 1
                break
            if td == 0 and ang == 0 and t[:2] == ("punct", ";"):
                i = j
                break
            td += _tok_delta(t)
            if td == 0 and t[0] == "punct":
                ang += 1 if t[1] == "<" else (-1 if t[1] == ">" and ang > 0 else 0)
        i += 1
    return exports


def unquote_ts(raw: str) -> str:
    def _rep(m: re.Match[str]) -> str:
        if (hx := m.group(1) or m.group(2) or m.group(3)) is not None:
            cp = int(hx, 16)
            return chr(cp) if 0 <= cp <= 0x10FFFF else m.group(0)
        if (ch := m.group(4)) is None:
            return ""
        return _TS_ESCAPES.get(ch, ch)

    return _TS_ESC_RE.sub(_rep, raw[1:-1])


def parse_ts_obj(
    tokens: Sequence[TsToken] | None,
    errors: list[str],
    ctx: str,
    rel_path: str,
) -> TsObj | None:
    if (entries := ts_block_items(tokens, "{")) is None:
        return None
    props: TsObj = {}
    for entry in entries:
        if entry[0][:2] == ("punct", "..."):
            errors.append(f"{rel_path}: unsupported spread syntax in {ctx}")
            continue
        key: str | None = None
        val = entry[2:]
        if len(entry) >= 3 and entry[1][:2] == ("punct", ":"):
            kt = entry[0]
            if kt[0] == "string":
                key = unquote_ts(kt[1])
            elif kt[0] in ("ident", "number"):
                key = kt[1]
        elif len(entry) == 1 and entry[0][0] == "ident":
            key, val = entry[0][1], entry
        if key is None:
            errors.append(f"{rel_path}: unsupported property syntax in {ctx}")
            continue
        if key in props:
            errors.append(f"{rel_path}: duplicate property `{key}` in {ctx}")
            continue
        props[key] = val
    return props


def ts_str(tokens: Sequence[TsToken] | None) -> str | None:
    if not tokens or not _is_simple_as_tail(tokens[1:]):
        return None
    kind, raw = tokens[0][0], tokens[0][1]
    if kind == "string" or (kind == "template" and len(raw) >= 2 and raw.endswith("`")):
        return unquote_ts(raw)
    return None


def ts_bool(tokens: Sequence[TsToken] | None) -> bool | None:
    if not tokens or tokens[0][:2] not in (("ident", "true"), ("ident", "false")):
        return None
    return tokens[0][1] == "true" if _is_simple_as_tail(tokens[1:]) else None


def ts_int(tokens: Sequence[TsToken] | None) -> int | None:
    if not tokens:
        return None
    neg = tokens[0][:2] == ("punct", "-")
    idx = 1 if neg else 0
    if idx >= len(tokens) or tokens[idx][0] != "number":
        return None
    if not _is_simple_as_tail(tokens[idx + 1 :]):
        return None
    raw = tokens[idx][1].replace("_", "")
    if not raw.isdigit():
        return None
    val = int(raw)
    return -val if neg else val


def ts_float(tokens: Sequence[TsToken] | None) -> tuple[bool, float | None]:
    if not tokens:
        return False, None
    if tokens[0][:2] == ("ident", "null"):
        return _is_simple_as_tail(tokens[1:]), None
    neg = tokens[0][:2] == ("punct", "-")
    idx = 1 if neg else 0
    if idx >= len(tokens) or tokens[idx][0] != "number":
        return False, None
    if not _is_simple_as_tail(tokens[idx + 1 :]):
        return False, None
    raw = tokens[idx][1].replace("_", "")
    try:
        num = float(int(raw, 0)) if raw[:2].lower() in ("0x", "0b", "0o") else float(raw)
    except (ValueError, OverflowError):
        return False, None
    if not math.isfinite(num):
        return False, None
    return True, (-num if neg else num)
