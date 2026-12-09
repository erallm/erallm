//! Zero-dependency bounded-depth RFC 8259 JSON object grammar constraint implementing
//! `erallm_runtime::LogitMask` (via the `erallm-server` adapter) with Qwen4 `<think>...</think>` gating and startup vocabulary indexing.

mod buckets;
mod pda;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::BpeTokenizer;
use buckets::{
    mask_complement_bitset, save_valid_after_value, save_valid_bucket, save_valid_first_bytes,
    save_valid_number, save_valid_value_buckets, think_token_valid,
};
pub use pda::MAX_JSON_DEPTH;
use pda::{is_json_ws, JsonState, PdaState, Utf8Next, LITERALS};

const THINK_CLOSE_BYTES: &[u8] = b"</think>";

#[inline]
fn set_bit(bits: &mut [u64], id: usize) {
    bits[id >> 6] |= 1u64 << (id & 63);
}

fn is_pure_string_safe(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && std::str::from_utf8(bytes).is_ok()
        && bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
}

fn has_control_before_quote(bytes: &[u8]) -> bool {
    for &b in bytes {
        if b == b'"' {
            return false;
        }
        if b < 0x20 {
            return true;
        }
    }
    false
}

fn matches_literal_prefix(slice: &[u8], lit: &[u8]) -> bool {
    if slice.is_empty() {
        return false;
    }
    if slice.len() < lit.len() {
        return lit.starts_with(slice);
    }
    if !slice.starts_with(lit) {
        return false;
    }
    if slice.len() == lit.len() {
        return true;
    }
    let next = slice[lit.len()];
    is_json_ws(next) || matches!(next, b',' | b'}' | b']')
}

/// One-time precomputed vocabulary index shared across requests for `< 0.15 ms/step` JSON masking.
#[derive(Debug)]
pub struct JsonVocabIndex {
    vocab_len: usize,
    think_close_id: Option<u32>,
    byte_arena: Vec<u8>,
    spans: Vec<(usize, usize)>,
    pure_string_safe: Vec<u64>,
    thinking_no_close: Vec<u64>,
    think_contains_close: Vec<u32>,
    think_boundary_close: [Vec<u32>; 8],
    check_in_string: Vec<u32>,
    whitespace_only: Vec<u32>,
    by_first_byte: Box<[Vec<u32>; 256]>,
    by_first_sig_byte: Box<[Vec<u32>; 256]>,
    literal_starts: Vec<u32>,
    literal_cont: [[Vec<u32>; 5]; 3],
    has_utf8_cont_bytes: bool,
}

impl JsonVocabIndex {
    /// Build a startup index from a loaded [`BpeTokenizer`].
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        let raw = tok.iter_vocab_bytes();
        let entries: Vec<(u32, &[u8], bool)> = raw
            .iter()
            .map(|(id, bytes, special)| (*id, bytes.as_slice(), *special))
            .collect();
        Self::from_entries(&entries, tok.token_to_id("</think>"))
    }

    /// Build an index directly from `(token_id, raw_bytes, is_special)` entries.
    pub fn from_entries(entries: &[(u32, &[u8], bool)], think_close_id: Option<u32>) -> Self {
        let vocab_len = entries
            .iter()
            .map(|(id, _, _)| (*id as usize).saturating_add(1))
            .max()
            .unwrap_or(0);
        let n_words = vocab_len.div_ceil(64);
        let total_bytes: usize = entries.iter().map(|(_, b, _)| b.len()).sum();

        let mut byte_arena = Vec::with_capacity(total_bytes);
        let mut spans = vec![(0usize, 0usize); vocab_len];
        let mut pure_string_safe = vec![0u64; n_words];
        let mut thinking_no_close = vec![0u64; n_words];
        let mut think_contains_close = Vec::new();
        let mut think_boundary_close: [Vec<u32>; 8] = Default::default();
        let mut check_in_string = Vec::new();
        let mut whitespace_only = Vec::new();
        let mut by_first_byte: Box<[Vec<u32>; 256]> = Box::new(std::array::from_fn(|_| Vec::new()));
        let mut by_first_sig_byte: Box<[Vec<u32>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        let mut literal_starts = Vec::new();
        let mut literal_cont: [[Vec<u32>; 5]; 3] = Default::default();

        for &(id, bytes, is_special) in entries {
            let idx = id as usize;
            if idx >= vocab_len {
                continue;
            }
            let start = byte_arena.len();
            byte_arena.extend_from_slice(bytes);
            spans[idx] = (start, bytes.len());

            if Some(id) == think_close_id {
                set_bit(&mut thinking_no_close, idx);
            } else if !is_special {
                let has_close = bytes
                    .windows(THINK_CLOSE_BYTES.len())
                    .any(|w| w == THINK_CLOSE_BYTES);
                if has_close {
                    think_contains_close.push(id);
                } else {
                    set_bit(&mut thinking_no_close, idx);
                }
                for (k, bucket) in think_boundary_close.iter_mut().enumerate().skip(1) {
                    if bytes.starts_with(&THINK_CLOSE_BYTES[k..]) {
                        bucket.push(id);
                    }
                }
            }
            if is_special || bytes.is_empty() || Some(id) == think_close_id {
                continue;
            }
            by_first_byte[usize::from(bytes[0])].push(id);

            if is_pure_string_safe(bytes) {
                set_bit(&mut pure_string_safe, idx);
            } else if !has_control_before_quote(bytes) {
                check_in_string.push(id);
            }

            if let Some(sig_pos) = bytes.iter().position(|&b| !is_json_ws(b)) {
                let sig = bytes[sig_pos];
                by_first_sig_byte[usize::from(sig)].push(id);
                let tail = &bytes[sig_pos..];
                if LITERALS.iter().any(|lit| matches_literal_prefix(tail, lit)) {
                    literal_starts.push(id);
                }
            } else {
                whitespace_only.push(id);
            }

            for (lit_idx, lit) in LITERALS.iter().enumerate() {
                for pos in 1..lit.len() {
                    if matches_literal_prefix(bytes, &lit[pos..]) {
                        literal_cont[lit_idx][pos].push(id);
                    }
                }
            }
        }

        let has_utf8_cont_bytes = (0x80usize..=0xBF).all(|b| !by_first_byte[b].is_empty());
        Self {
            vocab_len,
            think_close_id,
            byte_arena,
            spans,
            pure_string_safe,
            thinking_no_close,
            think_contains_close,
            think_boundary_close,
            check_in_string,
            whitespace_only,
            by_first_byte,
            by_first_sig_byte,
            literal_starts,
            literal_cont,
            has_utf8_cont_bytes,
        }
    }

    #[inline]
    fn bytes_of(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        if idx >= self.spans.len() {
            return &[];
        }
        let (start, len) = self.spans[idx];
        let end = start.saturating_add(len);
        if end <= self.byte_arena.len() {
            &self.byte_arena[start..end]
        } else {
            &[]
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskPhase {
    WaitingForThinkClose,
    Json,
}

/// Bounded-depth RFC 8259 JSON object grammar constraint (adapted to the runtime `LogitMask` trait by `erallm-server`).
pub struct JsonObjectConstrainedMask {
    index: Arc<JsonVocabIndex>,
    thinking_enabled: bool,
    stop_ids: Vec<u32>,
    phase: MaskPhase,
    think_tail: Vec<u8>,
    pda: PdaState,
    failed: bool,
    saved: Vec<(u32, f32)>,
}

impl JsonObjectConstrainedMask {
    /// Construct a new JSON object mask sharing a precomputed [`JsonVocabIndex`].
    pub fn new(index: Arc<JsonVocabIndex>, thinking_enabled: bool, stop_ids: Vec<u32>) -> Self {
        Self {
            index,
            thinking_enabled,
            stop_ids,
            phase: if thinking_enabled {
                MaskPhase::WaitingForThinkClose
            } else {
                MaskPhase::Json
            },
            think_tail: Vec::new(),
            pda: PdaState::new(),
            failed: false,
            saved: Vec::with_capacity(2048),
        }
    }

    /// Return `true` when the root JSON object is completely closed and balanced.
    pub fn is_complete(&self) -> bool {
        !self.failed && self.phase == MaskPhase::Json && self.pda.state == JsonState::Done
    }

    fn suppress_stops(&self, logits: &mut [f32]) {
        for &stop_id in &self.stop_ids {
            if let Some(slot) = logits.get_mut(stop_id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }

    fn mask_thinking(&mut self, logits: &mut [f32]) {
        self.saved.clear();
        for &id in &self.index.think_contains_close {
            let idx = id as usize;
            if idx < logits.len()
                && logits[idx].is_finite()
                && think_token_valid(&self.index, &self.think_tail, id)
            {
                self.saved.push((id, logits[idx]));
            }
        }
        mask_complement_bitset(logits, &self.index.thinking_no_close, self.index.vocab_len);
        for &(id, val) in &self.saved {
            logits[id as usize] = val;
        }
        let tail_len = self.think_tail.len();
        if tail_len > 0 && tail_len < THINK_CLOSE_BYTES.len() {
            for &id in &self.index.think_boundary_close[tail_len] {
                let idx = id as usize;
                if idx < logits.len()
                    && logits[idx].is_finite()
                    && !think_token_valid(&self.index, &self.think_tail, id)
                {
                    logits[idx] = f32::NEG_INFINITY;
                }
            }
        }
        self.suppress_stops(logits);
    }

    fn mask_structural(&mut self, logits: &mut [f32]) {
        self.saved.clear();
        let index = &self.index;
        let pda = self.pda;
        let saved = &mut self.saved;
        match pda.state {
            JsonState::ExpectRootOpen => {
                save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
                save_valid_bucket(
                    index,
                    pda,
                    &index.by_first_sig_byte[usize::from(b'{')],
                    logits,
                    saved,
                );
            }
            JsonState::ObjKeyOrClose => {
                save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
                save_valid_bucket(
                    index,
                    pda,
                    &index.by_first_sig_byte[usize::from(b'"')],
                    logits,
                    saved,
                );
                save_valid_bucket(
                    index,
                    pda,
                    &index.by_first_sig_byte[usize::from(b'}')],
                    logits,
                    saved,
                );
            }
            JsonState::ObjKey => {
                save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
                save_valid_bucket(
                    index,
                    pda,
                    &index.by_first_sig_byte[usize::from(b'"')],
                    logits,
                    saved,
                );
            }
            JsonState::ObjColon => {
                save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
                save_valid_bucket(
                    index,
                    pda,
                    &index.by_first_sig_byte[usize::from(b':')],
                    logits,
                    saved,
                );
            }
            JsonState::ExpectValue => save_valid_value_buckets(index, pda, logits, false, saved),
            JsonState::ArrValueOrClose => save_valid_value_buckets(index, pda, logits, true, saved),
            JsonState::InString { utf8, .. } if utf8 != Utf8Next::None => {
                for b in 0x80u8..=0xBF {
                    save_valid_bucket(
                        index,
                        pda,
                        &index.by_first_byte[usize::from(b)],
                        logits,
                        saved,
                    );
                }
            }
            JsonState::StrEscape { .. } => {
                save_valid_first_bytes(index, pda, b"\"\\/bfnrtu", logits, saved);
            }
            JsonState::StrUnicodeHex { .. } => {
                save_valid_first_bytes(index, pda, b"0123456789abcdefABCDEF", logits, saved);
            }
            JsonState::StrSurrogateSlash { .. } => {
                save_valid_first_bytes(index, pda, b"\\", logits, saved);
            }
            JsonState::StrSurrogateU { .. } => {
                save_valid_first_bytes(index, pda, b"u", logits, saved);
            }
            JsonState::InNumber(phase) => save_valid_number(index, pda, phase, logits, saved),
            JsonState::InLiteral { lit, pos } => {
                save_valid_bucket(
                    index,
                    pda,
                    &index.literal_cont[usize::from(lit)][usize::from(pos)],
                    logits,
                    saved,
                );
            }
            JsonState::AfterValue => save_valid_after_value(index, pda, logits, saved),
            JsonState::Done => {
                save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
                for &stop_id in &self.stop_ids {
                    let idx = stop_id as usize;
                    if idx < logits.len() && logits[idx].is_finite() {
                        saved.push((stop_id, logits[idx]));
                    }
                }
            }
            JsonState::InString { .. } => unreachable!("handled by pure_string_safe fast path"),
        }
        logits.fill(f32::NEG_INFINITY);
        for &(id, val) in &self.saved {
            logits[id as usize] = val;
        }
        if pda.state != JsonState::Done {
            self.suppress_stops(logits);
        }
    }
}

/// Logit-mask protocol (mirrors `erallm_runtime::LogitMask`; adapted in `erallm-server`).
impl JsonObjectConstrainedMask {
    /// Reset automaton state before starting a **Generation**.
    pub fn reset(&mut self) {
        self.phase = if self.thinking_enabled {
            MaskPhase::WaitingForThinkClose
        } else {
            MaskPhase::Json
        };
        self.think_tail.clear();
        self.pda = PdaState::new();
        self.failed = false;
    }

    /// Strict grammar mask: never fall back to the unmasked argmax.
    pub fn allow_empty_fallback(&self) -> bool {
        false
    }

    /// Constrain `logits` in place (disallowed tokens set to `f32::NEG_INFINITY`).
    pub fn mask_logits(&mut self, logits: &mut [f32]) {
        if self.failed {
            logits.fill(f32::NEG_INFINITY);
            return;
        }
        if self.phase == MaskPhase::WaitingForThinkClose {
            self.mask_thinking(logits);
            return;
        }

        if matches!(
            self.pda.state,
            JsonState::InString {
                utf8: Utf8Next::None,
                ..
            }
        ) {
            self.saved.clear();
            save_valid_bucket(
                &self.index,
                self.pda,
                &self.index.check_in_string,
                logits,
                &mut self.saved,
            );
            mask_complement_bitset(logits, &self.index.pure_string_safe, self.index.vocab_len);
            for &(id, val) in &self.saved {
                logits[id as usize] = val;
            }
            self.suppress_stops(logits);
            return;
        }

        self.mask_structural(logits);
    }

    /// Advance mask state after `token_id` is chosen and committed.
    pub fn accept_token(&mut self, token_id: u32) {
        if self.failed {
            return;
        }
        if self.phase == MaskPhase::WaitingForThinkClose {
            if Some(token_id) == self.index.think_close_id {
                self.phase = MaskPhase::Json;
                self.think_tail.clear();
                return;
            }
            let bytes = self.index.bytes_of(token_id);
            self.think_tail.extend_from_slice(bytes);
            if let Some(pos) = self
                .think_tail
                .windows(THINK_CLOSE_BYTES.len())
                .position(|w| w == THINK_CLOSE_BYTES)
            {
                let rem = self.think_tail[pos + THINK_CLOSE_BYTES.len()..].to_vec();
                self.think_tail.clear();
                self.phase = MaskPhase::Json;
                if !self.pda.step_bytes(&rem) {
                    self.failed = true;
                }
                return;
            }
            let max_keep = self.think_tail.len().min(THINK_CLOSE_BYTES.len() - 1);
            let mut keep = 0usize;
            for k in (1..=max_keep).rev() {
                if THINK_CLOSE_BYTES.starts_with(&self.think_tail[self.think_tail.len() - k..]) {
                    keep = k;
                    break;
                }
            }
            let drain_len = self.think_tail.len() - keep;
            self.think_tail.drain(..drain_len);
            return;
        }

        if self.pda.state == JsonState::Done && self.stop_ids.contains(&token_id) {
            return;
        }
        let bytes = self.index.bytes_of(token_id);
        if !self.pda.step_bytes(bytes) {
            self.failed = true;
        }
    }
}
