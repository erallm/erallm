//! Bucket filtering and bitset masking helpers for [`super::JsonObjectConstrainedMask`].

use super::pda::{
    Container, JsonState, NumPhase, PdaState, Utf8Next, MAX_EXP_DIGITS, MAX_FRAC_DIGITS,
    MAX_INT_DIGITS, MAX_JSON_DEPTH,
};
use super::{JsonVocabIndex, THINK_CLOSE_BYTES};

pub(super) fn think_token_valid(index: &JsonVocabIndex, think_tail: &[u8], id: u32) -> bool {
    if Some(id) == index.think_close_id {
        return true;
    }
    let bytes = index.bytes_of(id);
    let mut combined = Vec::with_capacity(think_tail.len() + bytes.len());
    combined.extend_from_slice(think_tail);
    combined.extend_from_slice(bytes);
    let Some(pos) = combined
        .windows(THINK_CLOSE_BYTES.len())
        .position(|w| w == THINK_CLOSE_BYTES)
    else {
        return true;
    };
    let rem = &combined[pos + THINK_CLOSE_BYTES.len()..];
    if rem.is_empty() {
        return true;
    }
    let mut sim = PdaState::new();
    if !sim.step_bytes(rem) {
        return false;
    }
    if !index.has_utf8_cont_bytes {
        if let JsonState::InString { utf8, .. } = sim.state {
            if utf8 != Utf8Next::None {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(super) fn token_valid(index: &JsonVocabIndex, pda: PdaState, id: u32) -> bool {
    let bytes = index.bytes_of(id);
    if bytes.is_empty() {
        return false;
    }
    let mut sim = pda;
    if !sim.step_bytes(bytes) {
        return false;
    }
    if !index.has_utf8_cont_bytes {
        if let JsonState::InString { utf8, .. } = sim.state {
            if utf8 != Utf8Next::None {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(super) fn save_valid_bucket(
    index: &JsonVocabIndex,
    pda: PdaState,
    bucket: &[u32],
    logits: &[f32],
    saved: &mut Vec<(u32, f32)>,
) {
    for &id in bucket {
        let idx = id as usize;
        if idx < logits.len() && logits[idx].is_finite() && token_valid(index, pda, id) {
            saved.push((id, logits[idx]));
        }
    }
}

pub(super) fn save_valid_first_bytes(
    index: &JsonVocabIndex,
    pda: PdaState,
    first_bytes: &[u8],
    logits: &[f32],
    saved: &mut Vec<(u32, f32)>,
) {
    for &b in first_bytes {
        save_valid_bucket(
            index,
            pda,
            &index.by_first_byte[usize::from(b)],
            logits,
            saved,
        );
    }
}

pub(super) fn save_valid_value_buckets(
    index: &JsonVocabIndex,
    pda: PdaState,
    logits: &[f32],
    include_arr_close: bool,
    saved: &mut Vec<(u32, f32)>,
) {
    save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
    if include_arr_close {
        save_valid_bucket(
            index,
            pda,
            &index.by_first_sig_byte[usize::from(b']')],
            logits,
            saved,
        );
    }
    if usize::from(pda.depth) < MAX_JSON_DEPTH {
        for &b in b"{[" {
            save_valid_bucket(
                index,
                pda,
                &index.by_first_sig_byte[usize::from(b)],
                logits,
                saved,
            );
        }
    }
    for &b in b"\"-0123456789" {
        save_valid_bucket(
            index,
            pda,
            &index.by_first_sig_byte[usize::from(b)],
            logits,
            saved,
        );
    }
    save_valid_bucket(index, pda, &index.literal_starts, logits, saved);
}

pub(super) fn save_valid_after_value(
    index: &JsonVocabIndex,
    pda: PdaState,
    logits: &[f32],
    saved: &mut Vec<(u32, f32)>,
) {
    save_valid_bucket(index, pda, &index.whitespace_only, logits, saved);
    save_valid_bucket(
        index,
        pda,
        &index.by_first_sig_byte[usize::from(b',')],
        logits,
        saved,
    );
    if let Some(c) = pda.top() {
        let closer = match c {
            Container::Object => b'}',
            Container::Array => b']',
        };
        save_valid_bucket(
            index,
            pda,
            &index.by_first_sig_byte[usize::from(closer)],
            logits,
            saved,
        );
    }
}

pub(super) fn save_valid_number(
    index: &JsonVocabIndex,
    pda: PdaState,
    phase: NumPhase,
    logits: &[f32],
    saved: &mut Vec<(u32, f32)>,
) {
    match phase {
        NumPhase::AfterMinus | NumPhase::AfterDot | NumPhase::AfterExpSign => {
            save_valid_first_bytes(index, pda, b"0123456789", logits, saved);
        }
        NumPhase::AfterExp => {
            save_valid_first_bytes(index, pda, b"+-0123456789", logits, saved);
        }
        NumPhase::LeadingZero => {
            save_valid_first_bytes(index, pda, b".eE", logits, saved);
            save_valid_after_value(index, pda, logits, saved);
        }
        NumPhase::IntDigits(n) => {
            if n < MAX_INT_DIGITS {
                save_valid_first_bytes(index, pda, b"0123456789", logits, saved);
            }
            save_valid_first_bytes(index, pda, b".eE", logits, saved);
            save_valid_after_value(index, pda, logits, saved);
        }
        NumPhase::FracDigits(n) => {
            if n < MAX_FRAC_DIGITS {
                save_valid_first_bytes(index, pda, b"0123456789", logits, saved);
            }
            save_valid_first_bytes(index, pda, b"eE", logits, saved);
            save_valid_after_value(index, pda, logits, saved);
        }
        NumPhase::ExpDigits(n) => {
            if n < MAX_EXP_DIGITS {
                save_valid_first_bytes(index, pda, b"0123456789", logits, saved);
            }
            save_valid_after_value(index, pda, logits, saved);
        }
    }
}

pub(super) fn mask_complement_bitset(logits: &mut [f32], allowed: &[u64], vocab_len: usize) {
    let limit = logits.len().min(vocab_len);
    let full_words = limit / 64;
    for (w, &word) in allowed.iter().enumerate().take(full_words) {
        let mut inv = !word;
        let base = w * 64;
        while inv != 0 {
            let bit = inv.trailing_zeros() as usize;
            logits[base + bit] = f32::NEG_INFINITY;
            inv &= inv - 1;
        }
    }
    let rem_start = full_words * 64;
    for (i, slot) in logits.iter_mut().enumerate().take(limit).skip(rem_start) {
        let w = i >> 6;
        if w >= allowed.len() || (allowed[w] & (1u64 << (i & 63))) == 0 {
            *slot = f32::NEG_INFINITY;
        }
    }
    if logits.len() > limit {
        logits[limit..].fill(f32::NEG_INFINITY);
    }
}
