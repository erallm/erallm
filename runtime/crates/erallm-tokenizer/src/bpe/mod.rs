//! Pure-Rust HuggingFace `tokenizer.json` byte-level BPE tokenizer (`O(L log L)` heap merge)
//! and incremental UTF-8 streaming decoder.

mod merge;
mod pretokenize;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use crate::error::{Result, TokenizerError};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

pub use merge::build_gpt2_byte_maps;
pub use pretokenize::{is_combining_mark, qwen_pretokenize};

use merge::{build_merge_tables, parse_added_tokens, BpeScratch};

#[derive(Clone, Debug)]
pub(super) struct AddedToken {
    pub(super) id: u32,
    pub(super) content: String,
    pub(super) special: bool,
}

/// Pure-Rust byte-level BPE tokenizer compatible with HuggingFace Qwen2/Qwen3/Qwen4 `tokenizer.json`.
#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    /// Compact integer-ID BPE tables: `((left_sym as u64) << 32) | right_sym -> (rank, merged_sym)`.
    pub(super) pair_merges: HashMap<u64, (u32, u32)>,
    pub(super) byte_sym: [u32; 256],
    pub(super) sym_to_token: Vec<Option<u32>>,
    pub(super) sym_fallback: HashMap<u32, Vec<u32>>,
    added_tokens: Vec<AddedToken>,
    added_first_byte: [bool; 256],
    added_by_id: HashMap<u32, (String, bool)>,
    char_to_byte: HashMap<char, u8>,
    use_nfc: bool,
}

fn normalizer_uses_nfc(v: Option<&Value>) -> bool {
    let Some(val) = v else { return false };
    match val.get("type").and_then(Value::as_str) {
        Some("NFC") => true,
        Some("Sequence") => val
            .get("normalizers")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().any(|n| normalizer_uses_nfc(Some(n)))),
        _ => false,
    }
}

impl BpeTokenizer {
    /// Load a HuggingFace `tokenizer.json` from `path`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_json_bytes(&data)
    }

    /// Parse a HuggingFace `tokenizer.json` byte slice.
    pub fn from_json_bytes(data: &[u8]) -> Result<Self> {
        let root: Value = serde_json::from_slice(data)?;
        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::Tokenizer("tokenizer.json missing 'model'".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                TokenizerError::Tokenizer("tokenizer.json missing 'model.vocab'".into())
            })?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len() + 64);
        let mut id_to_token = HashMap::with_capacity(vocab_obj.len() + 64);
        for (tok, id_v) in vocab_obj {
            let raw_id = id_v.as_u64().ok_or_else(|| {
                TokenizerError::Tokenizer(format!("non-integer vocab id for {tok:?}"))
            })?;
            let id = u32::try_from(raw_id).map_err(|_| {
                TokenizerError::Tokenizer(format!("vocab id {raw_id} for {tok:?} exceeds u32::MAX"))
            })?;
            vocab.insert(tok.clone(), id);
            id_to_token.insert(id, tok.clone());
        }

        let (added_tokens, added_by_id, added_first_byte) =
            parse_added_tokens(&root, &mut vocab, &mut id_to_token)?;

        let unk_id = model
            .get("unk_token")
            .and_then(Value::as_str)
            .and_then(|u| vocab.get(u).copied());

        let use_nfc = normalizer_uses_nfc(root.get("normalizer"));
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let compiled = build_merge_tables(model, &vocab, &byte_to_char, unk_id)?;

        Ok(Self {
            vocab,
            id_to_token,
            pair_merges: compiled.pair_merges,
            byte_sym: compiled.byte_sym,
            sym_to_token: compiled.sym_to_token,
            sym_fallback: compiled.sym_fallback,
            added_tokens,
            added_first_byte,
            added_by_id,
            char_to_byte,
            use_nfc,
        })
    }

    /// Look up the token ID for an exact vocabulary or added token string.
    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    /// Return `true` if `id` is a special added token.
    pub fn is_special_id(&self, id: u32) -> bool {
        self.added_by_id.get(&id).is_some_and(|(_, sp)| *sp)
    }

    /// Return the raw byte sequence represented by token `id` (used for OpenAI `logprobs.bytes`
    /// and startup constrained-decoding vocabulary indexing).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some((content, _)) = self.added_by_id.get(&id) {
            return content.as_bytes().to_vec();
        }
        let Some(piece) = self.id_to_token.get(&id) else {
            return Vec::new();
        };
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    /// Collect all defined `(token_id, raw_bytes, is_special)` entries sorted ascending by token ID.
    pub fn iter_vocab_bytes(&self) -> Vec<(u32, Vec<u8>, bool)> {
        let mut out = Vec::with_capacity(self.id_to_token.len());
        for &id in self.id_to_token.keys() {
            out.push((id, self.token_bytes(id), self.is_special_id(id)));
        }
        out.sort_unstable_by_key(|(id, _, _)| *id);
        out
    }

    /// Standard Qwen4 stop IDs (`<|im_end|>` and `<|endoftext|>` when present).
    pub fn default_eos_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = self.token_to_id(tok) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Encode text into token IDs (`allow_special = true` matches special added tokens).
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut ids = Vec::with_capacity(text.len() / 2 + 8);
        let mut scratch = BpeScratch::default();
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < bytes.len() {
            if !self.added_first_byte[usize::from(bytes[pos])] {
                pos += 1;
                continue;
            }
            let rest = &text[pos..];
            let mut matched: Option<&AddedToken> = None;
            for tok in &self.added_tokens {
                if (!allow_special && tok.special) || tok.content.len() > rest.len() {
                    continue;
                }
                if rest.starts_with(&tok.content) {
                    matched = Some(tok);
                    break;
                }
            }
            if let Some(tok) = matched {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], &mut ids, &mut scratch);
                }
                ids.push(tok.id);
                pos += tok.content.len();
                plain_start = pos;
            } else if let Some(ch) = rest.chars().next() {
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut ids, &mut scratch);
        }
        ids
    }

    fn encode_plain(&self, chunk: &str, out: &mut Vec<u32>, scratch: &mut BpeScratch) {
        let norm: Cow<'_, str> = if self.use_nfc && !chunk.is_ascii() {
            Cow::Owned(chunk.nfc().collect())
        } else {
            Cow::Borrowed(chunk)
        };
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        for piece in qwen_pretokenize(norm.as_ref()) {
            if piece.len() <= 64 {
                if let Some(cached) = cache.get(piece) {
                    out.extend_from_slice(cached);
                    continue;
                }
                let start = out.len();
                self.bpe_encode_piece_into(piece, out, scratch);
                cache.insert(piece, out[start..].to_vec());
            } else {
                self.bpe_encode_piece_into(piece, out, scratch);
            }
        }
    }

    /// Decode token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut dec = StreamDecoder::new(self, skip_special);
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push(id));
        }
        out.push_str(&dec.finish());
        out
    }
}

const THINK_CLOSE_TAG_BYTES: &[u8] = b"</think>";

/// Detailed output of feeding one generated token ID into [`StreamDecoder::push_detailed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedTokenPiece {
    /// Complete UTF-8 text emitted on this step.
    pub text: String,
    /// Leading byte count of `text` produced solely by flushing prior incomplete `pending_bytes`
    /// (for example `\u{FFFD}` when the new token cannot continue a pending UTF-8 lead byte, or
    /// pending bytes flushed before an added token). Zero when prior bytes merged with this token.
    pub prior_flushed_bytes: usize,
    /// `true` when incomplete trailing UTF-8 bytes from this token remain buffered in the decoder.
    pub has_pending_tail: bool,
    /// `true` when the token was suppressed (skipped special token or empty/unknown token).
    pub skipped: bool,
}

/// Incremental UTF-8 safe streaming token decoder (holds incomplete multi-byte tails across tokens).
pub struct StreamDecoder<'a> {
    tok: &'a BpeTokenizer,
    skip_special: bool,
    preserve_think_tags: bool,
    saw_any_output: bool,
    think_close_tail: Vec<u8>,
    pending_bytes: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    /// Create a new streaming decoder borrowing `tok`.
    pub fn new(tok: &'a BpeTokenizer, skip_special: bool) -> Self {
        Self {
            tok,
            skip_special,
            preserve_think_tags: false,
            saw_any_output: false,
            think_close_tail: Vec::new(),
            pending_bytes: Vec::new(),
        }
    }

    /// When enabled alongside `skip_special`, preserve an initial `<think>` and the first
    /// `</think>` even if registered as special added tokens so chat thinking splitters see
    /// the delimiter transition. Automatically clears once `</think>` appears (even split across
    /// ordinary tokens).
    pub fn with_preserve_think_tags(mut self, preserve: bool) -> Self {
        self.preserve_think_tags = preserve;
        self
    }

    /// Push one generated token ID and emit all complete UTF-8 scalar values.
    pub fn push(&mut self, id: u32) -> String {
        self.push_detailed(id).text
    }

    /// Push one generated token ID, returning `(emitted_utf8, was_skipped)`.
    pub fn push_with_status(&mut self, id: u32) -> (String, bool) {
        let d = self.push_detailed(id);
        (d.text, d.skipped)
    }

    /// Push one generated token ID with exact prior-flush attribution and skip status.
    pub fn push_detailed(&mut self, id: u32) -> DecodedTokenPiece {
        let mut out = String::new();
        if let Some((content, special)) = self.tok.added_by_id.get(&id) {
            if self.skip_special && *special {
                let keep_think = self.preserve_think_tags
                    && (content == "</think>"
                        || (!self.saw_any_output
                            && self.pending_bytes.is_empty()
                            && content == "<think>"));
                if !keep_think {
                    return DecodedTokenPiece {
                        text: out,
                        prior_flushed_bytes: 0,
                        has_pending_tail: false,
                        skipped: true,
                    };
                }
            }
            let mut prior_flushed_bytes = 0usize;
            if !self.pending_bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
                self.pending_bytes.clear();
                prior_flushed_bytes = out.len();
            }
            out.push_str(content);
            self.note_emitted(&out);
            return DecodedTokenPiece {
                skipped: content.is_empty(),
                prior_flushed_bytes,
                has_pending_tail: false,
                text: out,
            };
        }
        let Some(piece) = self.tok.id_to_token.get(&id) else {
            return DecodedTokenPiece {
                text: out,
                prior_flushed_bytes: 0,
                has_pending_tail: false,
                skipped: true,
            };
        };
        if piece.is_empty() {
            return DecodedTokenPiece {
                text: out,
                prior_flushed_bytes: 0,
                has_pending_tail: false,
                skipped: true,
            };
        }
        let prev_pending = self.pending_bytes.len();
        for ch in piece.chars() {
            if let Some(&b) = self.tok.char_to_byte.get(&ch) {
                self.pending_bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                self.pending_bytes
                    .extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        let prior_flushed_bytes = self.drain_valid_utf8(prev_pending, &mut out);
        self.note_emitted(&out);
        DecodedTokenPiece {
            text: out,
            prior_flushed_bytes,
            has_pending_tail: !self.pending_bytes.is_empty(),
            skipped: false,
        }
    }

    fn note_emitted(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.saw_any_output = true;
        if !self.preserve_think_tags {
            return;
        }
        self.think_close_tail.extend_from_slice(text.as_bytes());
        if self
            .think_close_tail
            .windows(THINK_CLOSE_TAG_BYTES.len())
            .any(|w| w == THINK_CLOSE_TAG_BYTES)
        {
            self.preserve_think_tags = false;
            self.think_close_tail.clear();
            return;
        }
        let max_keep = self
            .think_close_tail
            .len()
            .min(THINK_CLOSE_TAG_BYTES.len() - 1);
        let mut keep = 0usize;
        for k in (1..=max_keep).rev() {
            let start = self.think_close_tail.len() - k;
            if THINK_CLOSE_TAG_BYTES.starts_with(&self.think_close_tail[start..]) {
                keep = k;
                break;
            }
        }
        let drain_len = self.think_close_tail.len() - keep;
        self.think_close_tail.drain(..drain_len);
    }

    fn drain_valid_utf8(&mut self, mut prev_pending: usize, out: &mut String) -> usize {
        let mut prior_flushed_bytes = 0usize;
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending_bytes.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending_bytes[..valid]) {
                            out.push_str(prefix);
                        }
                        self.pending_bytes.drain(..valid);
                        prev_pending = prev_pending.saturating_sub(valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        let before = out.len();
                        out.push('\u{FFFD}');
                        self.pending_bytes.drain(..err_len);
                        if prev_pending > 0
                            && err_len <= prev_pending
                            && before == prior_flushed_bytes
                        {
                            prior_flushed_bytes = out.len();
                        }
                        prev_pending = prev_pending.saturating_sub(err_len);
                    } else {
                        break;
                    }
                }
            }
        }
        prior_flushed_bytes
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        s
    }
}

/// Construct a deterministic 0-GPU byte-level [`BpeTokenizer`] containing the 256 GPT-2 byte
/// tokens plus canonical Qwen4 special/thinking tokens (`<|endoftext|>`, `<|im_start|>`,
/// `<|im_end|>`, `<think>`, `</think>`).
///
/// Shared by `erallm --backend mock`, `erallm check`, and unit tests across crates.
pub fn synthetic_byte_tokenizer() -> Result<BpeTokenizer> {
    let (b2c, _) = build_gpt2_byte_maps();
    let mut vocab = serde_json::Map::new();
    for b in 0u16..256 {
        vocab.insert(b2c[usize::from(b)].to_string(), Value::from(b));
    }
    let root = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 248044, "content": "<|endoftext|>", "special": true},
            {"id": 248045, "content": "<|im_start|>", "special": true},
            {"id": 248046, "content": "<|im_end|>", "special": true},
            {"id": 248068, "content": "<think>", "special": false},
            {"id": 248069, "content": "</think>", "special": false}
        ],
        "model": {
            "type": "BPE",
            "vocab": Value::Object(vocab),
            "merges": []
        }
    });
    BpeTokenizer::from_json_bytes(root.to_string().as_bytes())
}
