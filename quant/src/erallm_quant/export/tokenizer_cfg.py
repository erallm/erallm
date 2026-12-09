"""Pure-Python BPE tokenizer synthesis and auxiliary file copy."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from erallm_quant import capture
from erallm_quant.config import check_not_tmp, check_read_path

from .io_atomic import (
    QWEN4_PRETOKENIZE_REGEX,
    _check_write_roots,
    atomic_copy_file,
    atomic_write_json,
)


def _gpt2_bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs, strict=True)}
    u2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return b2u, u2b


def _pure_python_bpe_encode_verify(tok_obj: dict[str, Any], text: str) -> list[int]:
    vocab: dict[str, int] = tok_obj["model"]["vocab"]
    merges_raw = tok_obj["model"]["merges"]
    merges: dict[tuple[str, str], int] = {}
    for rank, m in enumerate(merges_raw):
        if isinstance(m, list) and len(m) == 2:
            merges[(m[0], m[1])] = rank
        elif isinstance(m, str) and " " in m:
            a, b = m.split(" ", 1)
            merges[(a, b)] = rank
    added = sorted(
        [(e["content"], int(e["id"])) for e in tok_obj.get("added_tokens", []) if e.get("content")],
        key=lambda x: (-len(x[0]), x[1]),
    )
    b2u, _ = _gpt2_bytes_to_unicode()
    out: list[int] = []

    def _enc_chunk(chunk: str) -> None:
        if not chunk:
            return
        norm_cfg = tok_obj.get("normalizer")
        norm = (
            unicodedata.normalize("NFC", chunk)
            if (isinstance(norm_cfg, dict) and norm_cfg.get("type") == "NFC")
            else chunk
        )
        for piece in re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[A-Za-z]+|\d|[^\sA-Za-z\d]+|\s+", norm):
            word = [b2u[b] for b in piece.encode("utf-8")]
            while len(word) > 1:
                best_r = 1 << 60
                best_pair = None
                for i in range(len(word) - 1):
                    pr = merges.get((word[i], word[i + 1]))
                    if pr is not None and pr < best_r:
                        best_r = pr
                        best_pair = (word[i], word[i + 1])
                if best_pair is None:
                    break
                nxt: list[str] = []
                i = 0
                while i < len(word):
                    if (
                        i + 1 < len(word)
                        and word[i] == best_pair[0]
                        and word[i + 1] == best_pair[1]
                    ):
                        nxt.append(best_pair[0] + best_pair[1])
                        i += 2
                    else:
                        nxt.append(word[i])
                        i += 1
                word = nxt
            for sym in word:
                out.append(vocab[sym])

    pos = 0
    plain = 0
    while pos < len(text):
        hit = None
        for content, tid in added:
            if text.startswith(content, pos):
                hit = (content, tid)
                break
        if hit is not None:
            if plain < pos:
                _enc_chunk(text[plain:pos])
            out.append(hit[1])
            pos += len(hit[0])
            plain = pos
        else:
            pos += 1
    if plain < len(text):
        _enc_chunk(text[plain:])
    return out


def _pure_python_bpe_decode_verify(tok_obj: dict[str, Any], ids: list[int]) -> str:
    id_to_tok = {int(v): k for k, v in tok_obj["model"]["vocab"].items()}
    added_by_id = {int(e["id"]): e["content"] for e in tok_obj.get("added_tokens", [])}
    _, u2b = _gpt2_bytes_to_unicode()
    out_parts: list[str] = []
    pending = bytearray()
    for tid in ids:
        if tid in added_by_id:
            if pending:
                out_parts.append(pending.decode("utf-8", errors="replace"))
                pending.clear()
            out_parts.append(added_by_id[tid])
        else:
            sym = id_to_tok[tid]
            for ch in sym:
                if ch in u2b:
                    pending.append(u2b[ch])
                else:
                    pending.extend(ch.encode("utf-8"))
    if pending:
        out_parts.append(pending.decode("utf-8", errors="replace"))
    return "".join(out_parts)


def synthesize_tokenizer_json_pure_python(
    tiktoken_path: Path,
    tokenizer_config_path: Path | None,
    out_path: Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Zero-dependency bit-exact `tiktoken.model` -> HF `tokenizer.json` converter."""
    tik_real = check_read_path(check_not_tmp(tiktoken_path), allowed_read_roots, "tiktoken.model")
    bpe_ranks: dict[bytes, int] = {}
    with open(tik_real, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            b64_tok, rank_s = s.split()
            bpe_ranks[base64.b64decode(b64_tok)] = int(rank_s)
    if not bpe_ranks:
        raise ValueError(f"empty tiktoken.model: {tik_real}")

    b2u, _ = _gpt2_bytes_to_unicode()
    ordered = sorted(bpe_ranks.items(), key=lambda kv: kv[1])
    vocab: dict[str, int] = {}
    merges: list[list[str]] = []
    inf = 1 << 60
    for tok_bytes, rank in ordered:
        tok_str = "".join(b2u[b] for b in tok_bytes)
        vocab[tok_str] = rank
        if len(tok_bytes) == 1:
            continue
        parts = [bytes([b]) for b in tok_bytes]
        while len(parts) > 2:
            best_r = inf
            best_i = -1
            for i in range(len(parts) - 1):
                pr = bpe_ranks.get(parts[i] + parts[i + 1])
                if pr is not None and pr < best_r:
                    best_r = pr
                    best_i = i
            if best_i < 0:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        if len(parts) == 2 and parts[0] in bpe_ranks and parts[1] in bpe_ranks:
            merges.append(["".join(b2u[b] for b in parts[0]), "".join(b2u[b] for b in parts[1])])

    added_tokens: list[dict[str, Any]] = []
    regex = QWEN4_PRETOKENIZE_REGEX
    if tokenizer_config_path is not None and tokenizer_config_path.is_file():
        tc_real = check_read_path(
            check_not_tmp(tokenizer_config_path), allowed_read_roots, "tokenizer_config.json"
        )
        tcfg = json.loads(tc_real.read_text(encoding="utf-8"))
        if isinstance(tcfg.get("pretokenize_regex"), str) and tcfg["pretokenize_regex"]:
            regex = tcfg["pretokenize_regex"]
        dec = tcfg.get("added_tokens_decoder", {})
        for k_id in sorted(dec.keys(), key=lambda x: int(x)):
            e = dec[k_id]
            added_tokens.append(
                {
                    "id": int(k_id),
                    "content": str(e["content"]),
                    "single_word": bool(e.get("single_word", False)),
                    "lstrip": bool(e.get("lstrip", False)),
                    "rstrip": bool(e.get("rstrip", False)),
                    "normalized": bool(e.get("normalized", False)),
                    "special": bool(e.get("special", False)),
                }
            )

    tok_json: dict[str, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": regex},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }
    probes = (
        "Hello, Qwen4-35B-A3B 12345",
        "<|im_start|>user\n你好，人力资源测试。<|im_end|>\n",
        "def f(x):\n    return x * 2 + 1\n",
    )
    for s in probes:
        ids = _pure_python_bpe_encode_verify(tok_json, s)
        dec_s = _pure_python_bpe_decode_verify(tok_json, ids)
        if dec_s != s:
            raise AssertionError(f"synthesized tokenizer roundtrip mismatch: {dec_s!r} != {s!r}")

    atomic_write_json(out_path, tok_json, indent=2, allowed_write_roots=allowed_write_roots)
    return {
        "method": "pure_python_tiktoken_converter",
        "vocab_size": len(vocab),
        "merges": len(merges),
        "added_tokens": len(added_tokens),
    }


def ensure_tokenizer_and_aux_files(
    src_dir: Path,
    out_dir: Path,
    job_dir: Path,
    tokenizer_src_dir: Path | None = None,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    eos_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Copy or synthesize `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, etc.

    A synthesized `generation_config.json` uses `eos_token_ids`, the same resolved list written to
    `manifest.eos_token_ids`; synthesis without it fails closed instead of hardcoding stop ids.
    """
    has_explicit_tok = tokenizer_src_dir is not None and tokenizer_src_dir.is_dir()
    t_src = tokenizer_src_dir if has_explicit_tok else src_dir
    out_p = _check_write_roots(Path(out_dir), allowed_write_roots)
    job_p = _check_write_roots(Path(job_dir), allowed_write_roots)
    out_p.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    def _assert_not_symlink_child(child: Path, label: str) -> None:
        if child.is_symlink():
            raise ValueError(f"{label}: symlink target child rejected: {str(child)!r}")

    for child_name in (
        "LICENSE",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "tiktoken.model",
        "generation_config.json",
        "tokenizer.json",
    ):
        _assert_not_symlink_child(out_p / child_name, f"tokenizer target {child_name}")

    def _dedup_dirs(cands: Sequence[Path]) -> list[Path]:
        seen: set[Path] = set()
        out_dirs: list[Path] = []
        for d in cands:
            if d.is_dir():
                rd = d.resolve()
                if rd not in seen:
                    seen.add(rd)
                    out_dirs.append(d)
        return out_dirs

    if has_explicit_tok:
        assert tokenizer_src_dir is not None
        hf_search_dirs = _dedup_dirs(
            (
                tokenizer_src_dir,
                tokenizer_src_dir / "tokenizer-compat",
                src_dir / "tokenizer-compat",
                src_dir,
            )
        )
        raw_search_dirs = _dedup_dirs(
            (
                tokenizer_src_dir,
                src_dir,
                tokenizer_src_dir / "tokenizer-compat",
                src_dir / "tokenizer-compat",
            )
        )
    else:
        hf_search_dirs = _dedup_dirs((src_dir / "tokenizer-compat", src_dir))
        raw_search_dirs = _dedup_dirs((src_dir, src_dir / "tokenizer-compat"))

    def _find_file(fname: str, dirs: Sequence[Path]) -> Path | None:
        for d in dirs:
            cand = d / fname
            if cand.is_file():
                return cand
        return None

    license_search_dirs = _dedup_dirs(
        (src_dir, tokenizer_src_dir)
        if has_explicit_tok and tokenizer_src_dir is not None
        else (src_dir,)
    )

    for fname, dirs in (
        ("LICENSE", license_search_dirs),
        ("tokenizer_config.json", hf_search_dirs),
        ("chat_template.jinja", hf_search_dirs),
        ("special_tokens_map.json", hf_search_dirs),
        ("tiktoken.model", raw_search_dirs),
    ):
        sp = _find_file(fname, dirs)
        if sp is not None:
            dp = out_p / fname
            _assert_not_symlink_child(dp, f"tokenizer aux target {fname}")
            atomic_copy_file(
                sp,
                dp,
                allowed_read_roots=allowed_read_roots,
                allowed_write_roots=allowed_write_roots,
            )
            copied.append(fname)

    g_src = src_dir / "generation_config.json"
    g_dst = out_p / "generation_config.json"
    _assert_not_symlink_child(g_dst, "generation_config.json")
    if g_src.is_file():
        atomic_copy_file(
            g_src,
            g_dst,
            allowed_read_roots=allowed_read_roots,
            allowed_write_roots=allowed_write_roots,
        )
        copied.append("generation_config.json")
    else:
        if not eos_token_ids:
            raise ValueError(
                "synthesizing generation_config.json requires the resolved manifest eos_token_ids"
            )
        atomic_write_json(
            g_dst,
            {
                "bos_token_id": capture.EOS_TEXT_ID,
                "eos_token_id": [int(e) for e in eos_token_ids],
                "pad_token_id": capture.EOS_TEXT_ID,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
            },
            allowed_write_roots=allowed_write_roots,
        )
        copied.append("generation_config.json(synth)")

    tj_dst = out_p / "tokenizer.json"
    _assert_not_symlink_child(tj_dst, "tokenizer.json")
    tj_src = _find_file("tokenizer.json", hf_search_dirs)

    tok_info: dict[str, Any] = {}
    if tj_src is not None:
        atomic_copy_file(
            tj_src,
            tj_dst,
            allowed_read_roots=allowed_read_roots,
            allowed_write_roots=allowed_write_roots,
        )
        tok_info = {"method": "copied", "source": str(tj_src)}
    else:
        used_hf = False
        hf_auto_src = hf_search_dirs[0] if hf_search_dirs else t_src
        auto_tok_cls: Any = None
        try:
            from transformers import AutoTokenizer as _AutoTokenizer  # type: ignore[import-not-found]

            auto_tok_cls = _AutoTokenizer
        except Exception:
            auto_tok_cls = None

        if auto_tok_cls is not None:
            job_p.mkdir(parents=True, exist_ok=True)
            raw_stage = Path(tempfile.mkdtemp(prefix=".tok_synth_", dir=str(job_p)))
            os.chmod(raw_stage, 0o700)
            stage_tok = _check_write_roots(raw_stage, allowed_write_roots)
            try:
                hf_saved = False
                try:
                    tok = auto_tok_cls.from_pretrained(str(hf_auto_src), trust_remote_code=False)
                    tok.save_pretrained(str(stage_tok))
                    hf_saved = True
                except Exception:
                    hf_saved = False
                if hf_saved:
                    for child in stage_tok.rglob("*"):
                        _assert_not_symlink_child(child, f"tokenizer staging child {child.name}")
                    cand = stage_tok / "tokenizer.json"
                    _assert_not_symlink_child(cand, "staged tokenizer.json")
                    _assert_not_symlink_child(tj_dst, "tokenizer.json")
                    if cand.is_file():
                        atomic_copy_file(
                            cand,
                            tj_dst,
                            allowed_read_roots=(stage_tok,),
                            allowed_write_roots=allowed_write_roots,
                        )
                        tok_info = {
                            "method": "transformers_auto_tokenizer",
                            "source": str(hf_auto_src),
                        }
                        used_hf = True
            finally:
                shutil.rmtree(stage_tok, ignore_errors=True)

        if not used_hf:
            tik_p = _find_file("tiktoken.model", raw_search_dirs)
            if tik_p is None:
                raise FileNotFoundError(
                    f"neither tokenizer.json nor tiktoken.model found in {hf_search_dirs} or {raw_search_dirs}"
                )
            tcfg_p = out_p / "tokenizer_config.json"
            _assert_not_symlink_child(tcfg_p, "tokenizer_config.json")
            _assert_not_symlink_child(tj_dst, "tokenizer.json")
            tok_read_roots = (*allowed_read_roots, out_p) if allowed_read_roots else ()
            tok_info = synthesize_tokenizer_json_pure_python(
                tik_p,
                tcfg_p if tcfg_p.is_file() else None,
                tj_dst,
                allowed_read_roots=tok_read_roots,
                allowed_write_roots=allowed_write_roots,
            )

    return {"copied_files": copied, "tokenizer_json": tok_info}
