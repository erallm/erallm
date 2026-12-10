//! OpenAI wire formatting helpers for `logprobs`, `tool_calls`, and byte-aligned stream queues.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write;

use erallm_runtime::{FinishReason, TokenLogprob};
use erallm_tokenizer::{BpeTokenizer, ParsedToolCall, ThinkingStreamSplitter};
use serde_json::{json, Map, Value};

use crate::http::write_sse_data;

pub(crate) fn resolve_finish_reason(
    hit_stop_str: bool,
    reason: FinishReason,
    tool_calls_count: usize,
) -> &'static str {
    if reason == FinishReason::Length {
        "length"
    } else if tool_calls_count > 0 {
        "tool_calls"
    } else if hit_stop_str || reason == FinishReason::Stop {
        "stop"
    } else {
        reason.as_openai_str()
    }
}

/// Per-request token accounting and timing stats emitted in `usage` and `timings`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UsageTimings {
    pub(crate) prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) reasoning_tokens: usize,
    pub(crate) prefill_secs: f64,
    pub(crate) decode_secs: f64,
}

pub(crate) fn usage_json(stats: UsageTimings) -> Value {
    json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": stats.cached_tokens
        },
        "completion_tokens_details": {
            "reasoning_tokens": stats.reasoning_tokens
        }
    })
}

fn secs_to_ms(secs: f64) -> f64 {
    if secs.is_finite() && secs >= 0.0 {
        secs * 1000.0
    } else {
        0.0
    }
}

fn tokens_per_second(n: usize, secs: f64) -> f64 {
    if n == 0 || !secs.is_finite() || secs <= 0.0 {
        0.0
    } else {
        let tps = (n as f64) / secs;
        if tps.is_finite() {
            tps
        } else {
            0.0
        }
    }
}

/// Format llama.cpp-compatible top-level `timings` object with finite non-NaN metrics.
pub(crate) fn timings_json(stats: UsageTimings) -> Value {
    let decode_tokens = stats.completion_tokens.saturating_sub(1);
    json!({
        "cache_n": stats.cached_tokens,
        "prompt_n": stats.prompt_tokens,
        "prompt_ms": secs_to_ms(stats.prefill_secs),
        "prompt_per_second": tokens_per_second(stats.prompt_tokens, stats.prefill_secs),
        "predicted_n": stats.completion_tokens,
        "predicted_ms": secs_to_ms(stats.decode_secs),
        "predicted_per_second": tokens_per_second(decode_tokens, stats.decode_secs)
    })
}

/// Counts generated completion tokens belonging to `<think>...</think>` reasoning identically
/// across buffered and streaming execution paths.
pub(crate) struct ReasoningTokenTracker {
    splitter: Option<ThinkingStreamSplitter>,
    seen_open_check: bool,
    open_buf: String,
    open_pending_tokens: usize,
    pending_close_tokens: usize,
    reasoning_tokens: usize,
}

impl ReasoningTokenTracker {
    const OPEN_TAG: &'static str = "<think>";

    pub(crate) fn new(thinking_enabled: bool) -> Self {
        Self {
            splitter: thinking_enabled.then(|| ThinkingStreamSplitter::new(true)),
            seen_open_check: false,
            open_buf: String::new(),
            open_pending_tokens: 0,
            pending_close_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    pub(crate) fn observe_token(&mut self, piece: &str, skipped: bool) {
        if skipped {
            return;
        }
        let Some(sp) = self.splitter.as_mut() else {
            return;
        };
        if !sp.is_in_thinking() {
            return;
        }
        if !self.seen_open_check {
            if piece.is_empty() {
                self.open_pending_tokens += 1;
                return;
            }
            self.open_buf.push_str(piece);
            if self.open_buf.len() < Self::OPEN_TAG.len()
                && Self::OPEN_TAG.starts_with(&self.open_buf)
            {
                let _ = sp.push(piece);
                self.open_pending_tokens += 1;
                return;
            }
            self.seen_open_check = true;
            let stripped_open = self.open_buf.starts_with(Self::OPEN_TAG);
            let open_was_exact = self.open_buf == Self::OPEN_TAG;
            let (rc, _) = sp.push(piece);
            let still_thinking = sp.is_in_thinking();
            if stripped_open {
                self.open_pending_tokens = 0;
                if open_was_exact {
                    return;
                }
                if !rc.is_empty() {
                    self.reasoning_tokens += 1;
                } else if still_thinking {
                    self.pending_close_tokens += 1;
                }
                return;
            }
            self.pending_close_tokens += std::mem::take(&mut self.open_pending_tokens);
            if !rc.is_empty() {
                self.reasoning_tokens += std::mem::take(&mut self.pending_close_tokens) + 1;
            } else if still_thinking {
                self.pending_close_tokens += 1;
            } else {
                self.pending_close_tokens = 0;
            }
            return;
        }

        if piece.is_empty() {
            self.pending_close_tokens += 1;
            return;
        }
        let (rc, _) = sp.push(piece);
        if !rc.is_empty() {
            self.reasoning_tokens += std::mem::take(&mut self.pending_close_tokens) + 1;
        } else if sp.is_in_thinking() {
            self.pending_close_tokens += 1;
        } else {
            self.pending_close_tokens = 0;
        }
    }

    pub(crate) fn finish(&mut self, tail: &str) {
        let Some(sp) = self.splitter.as_mut() else {
            return;
        };
        let mut any_rc = false;
        if !tail.is_empty() {
            let (rc, _) = sp.push(tail);
            any_rc |= !rc.is_empty();
        }
        let (rc_fin, _) = sp.finish();
        any_rc |= !rc_fin.is_empty();
        if any_rc {
            self.reasoning_tokens += std::mem::take(&mut self.open_pending_tokens)
                + std::mem::take(&mut self.pending_close_tokens);
        } else {
            self.open_pending_tokens = 0;
            self.pending_close_tokens = 0;
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.reasoning_tokens
    }
}

fn format_partial_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(6 + bytes.len() * 4);
    out.push_str("bytes:");
    for &b in bytes {
        let _ = write!(&mut out, "\\x{b:02x}");
    }
    out
}

fn token_repr(tok: &BpeTokenizer, token_id: u32) -> (String, Vec<u8>) {
    let bytes = tok.token_bytes(token_id);
    let text = match std::str::from_utf8(&bytes) {
        Ok(s) => s.to_string(),
        Err(_) => format_partial_bytes(&bytes),
    };
    (text, bytes)
}

fn finite_wire_logprob(val: f32) -> f64 {
    if val.is_finite() {
        f64::from(val.min(0.0))
    } else {
        f64::from(-f32::MAX)
    }
}

pub(crate) fn format_chat_logprob_item(tok: &BpeTokenizer, lp: &TokenLogprob) -> Value {
    let (token, bytes) = token_repr(tok, lp.token_id);
    let top: Vec<Value> = lp
        .top_logprobs
        .iter()
        .map(|&(id, val)| {
            let (t_str, t_bytes) = token_repr(tok, id);
            json!({
                "token": t_str,
                "logprob": finite_wire_logprob(val),
                "bytes": t_bytes,
            })
        })
        .collect();
    json!({
        "token": token,
        "logprob": finite_wire_logprob(lp.logprob),
        "bytes": bytes,
        "top_logprobs": top,
    })
}

pub(crate) fn format_chat_logprobs(tok: &BpeTokenizer, entries: &[TokenLogprob]) -> Value {
    let content: Vec<Value> = entries
        .iter()
        .map(|lp| format_chat_logprob_item(tok, lp))
        .collect();
    json!({ "content": content })
}

pub(crate) fn format_completion_logprobs(
    tok: &BpeTokenizer,
    entries: &[StreamLogprobItem],
    base_char_offset: usize,
) -> Value {
    let mut tokens = Vec::with_capacity(entries.len());
    let mut token_logprobs = Vec::with_capacity(entries.len());
    let mut top_logprobs = Vec::with_capacity(entries.len());
    let mut text_offset = Vec::with_capacity(entries.len());

    for item in entries {
        if item.is_tail_continuation {
            continue;
        }
        let lp = &item.logprob;
        let (t_str, _) = token_repr(tok, lp.token_id);
        text_offset.push(base_char_offset + item.char_start);
        tokens.push(Value::String(t_str));
        token_logprobs.push(json!(finite_wire_logprob(lp.logprob)));
        let mut top_map = Map::new();
        for &(id, val) in &lp.top_logprobs {
            let (alt_str, _) = token_repr(tok, id);
            top_map.insert(alt_str, json!(finite_wire_logprob(val)));
        }
        top_logprobs.push(Value::Object(top_map));
    }

    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

pub(crate) fn format_tool_call_obj(tc: &ParsedToolCall) -> Value {
    json!({
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments,
        }
    })
}

/// Shared `id/object/created/model` header of every streamed chunk.
///
/// With `include_usage`, every choice chunk carries `"usage": null` and the stream ends with a
/// separate `"choices": []` chunk holding the full usage (OpenAI `stream_options`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkHeader<'a> {
    pub(crate) req_id: &'a str,
    pub(crate) created: u64,
    pub(crate) model_id: &'a str,
    pub(crate) object: &'static str,
    pub(crate) include_usage: bool,
}

impl ChunkHeader<'_> {
    /// A choice chunk: `"usage": null` when usage was requested, no `usage` key otherwise.
    pub(crate) fn choice_chunk(&self, choice: Value) -> Value {
        let mut chunk = json!({
            "id": self.req_id,
            "object": self.object,
            "created": self.created,
            "model": self.model_id,
            "choices": [choice]
        });
        if self.include_usage {
            chunk["usage"] = Value::Null;
        }
        chunk
    }

    /// The trailing usage chunk with `"choices": []`, `usage`, and top-level `timings`.
    pub(crate) fn usage_chunk(&self, usage: Value, timings: Value) -> Value {
        json!({
            "id": self.req_id,
            "object": self.object,
            "created": self.created,
            "model": self.model_id,
            "choices": [],
            "usage": usage,
            "timings": timings
        })
    }
}

pub(crate) fn text_sse_chunk(
    hdr: &ChunkHeader<'_>,
    text: &str,
    logprobs: Value,
    finish_reason: Option<&str>,
) -> Value {
    hdr.choice_chunk(json!({
        "text": text,
        "index": 0,
        "logprobs": logprobs,
        "finish_reason": finish_reason
    }))
}

pub(crate) fn emit_chat_delta<W: Write>(
    out: &mut W,
    hdr: &ChunkHeader<'_>,
    rc: &str,
    ct: &str,
    logprobs: Option<Value>,
) -> bool {
    if rc.is_empty() && ct.is_empty() && logprobs.is_none() {
        return true;
    }
    let mut delta = Map::new();
    if !rc.is_empty() {
        delta.insert("reasoning_content".into(), Value::String(rc.to_string()));
    }
    if !ct.is_empty() {
        delta.insert("content".into(), Value::String(ct.to_string()));
    }
    let mut choice = Map::new();
    choice.insert("index".into(), json!(0));
    choice.insert("delta".into(), Value::Object(delta));
    if let Some(lp) = logprobs {
        choice.insert("logprobs".into(), lp);
    }
    choice.insert("finish_reason".into(), Value::Null);
    write_sse_data(out, &hdr.choice_chunk(Value::Object(choice))).is_ok()
}

pub(crate) fn emit_tool_call_sse<W: Write>(
    out: &mut W,
    hdr: &ChunkHeader<'_>,
    tc: &ParsedToolCall,
) -> bool {
    let header_chunk = hdr.choice_chunk(json!({
        "index": 0,
        "delta": {
            "tool_calls": [{
                "index": tc.index,
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": ""
                }
            }]
        },
        "finish_reason": null
    }));
    if write_sse_data(out, &header_chunk).is_err() {
        return false;
    }
    if tc.arguments.is_empty() {
        return true;
    }
    let args_chunk = hdr.choice_chunk(json!({
        "index": 0,
        "delta": {
            "tool_calls": [{
                "index": tc.index,
                "function": {
                    "arguments": tc.arguments
                }
            }]
        },
        "finish_reason": null
    }));
    write_sse_data(out, &args_chunk).is_ok()
}

/// Byte- and Unicode-char-aligned logprob entry derived from the incremental `StreamDecoder`.
#[derive(Clone, Debug)]
pub(crate) struct StreamLogprobItem {
    pub(crate) token_seq: usize,
    pub(crate) is_tail_continuation: bool,
    pub(crate) byte_start: usize,
    pub(crate) byte_end: usize,
    pub(crate) char_start: usize,
    pub(crate) logprob: TokenLogprob,
}

/// Byte-offset and char-offset aligned queue pairing generated token [`TokenLogprob`] entries with
/// decoded UTF-8 chunks so `StopFilter`-trimmed, `<think>` reasoning, and `<tool_call>` markup
/// tokens are cleanly aligned and excluded without double-counting split multi-byte UTF-8 chars.
#[derive(Default)]
pub(crate) struct StreamLogprobQueue {
    next_seq: usize,
    total_pushed: usize,
    total_chars: usize,
    released_bytes: usize,
    pending_utf8: Vec<(usize, bool, TokenLogprob)>,
    queue: VecDeque<StreamLogprobItem>,
}

impl StreamLogprobQueue {
    /// Enqueue `lp` for a decoded `piece`, attributing `prior_flushed_bytes` exclusively to pending
    /// prior UTF-8 owners and tracking `has_pending_tail` even when this token also emitted a prefix.
    pub(crate) fn push(
        &mut self,
        piece: &str,
        prior_flushed_bytes: usize,
        has_pending_tail: bool,
        lp: Option<Box<TokenLogprob>>,
    ) {
        let split = prior_flushed_bytes.min(piece.len());
        if split > 0 && piece.is_char_boundary(split) {
            let prior_part = &piece[..split];
            let byte_start = self.total_pushed;
            let byte_end = byte_start + prior_part.len();
            let char_start = self.total_chars;
            self.total_pushed = byte_end;
            self.total_chars += prior_part.chars().count();
            for (seq, had_prefix, z) in self.pending_utf8.drain(..) {
                self.queue.push_back(StreamLogprobItem {
                    token_seq: seq,
                    is_tail_continuation: had_prefix,
                    byte_start,
                    byte_end,
                    char_start,
                    logprob: z,
                });
            }
        }
        let own_part = if split > 0 && piece.is_char_boundary(split) {
            &piece[split..]
        } else {
            piece
        };
        let own_len = own_part.len();
        if let Some(lp_box) = lp {
            let seq = self.next_seq;
            self.next_seq += 1;
            if own_len == 0 {
                self.pending_utf8.push((seq, false, *lp_box));
                return;
            }
            let byte_start = self.total_pushed;
            let byte_end = byte_start + own_len;
            let joint_end = byte_start + own_part.chars().next().map_or(0, char::len_utf8);
            let char_start = self.total_chars;
            self.total_pushed = byte_end;
            self.total_chars += own_part.chars().count();
            for (p_seq, had_prefix, z) in self.pending_utf8.drain(..) {
                self.queue.push_back(StreamLogprobItem {
                    token_seq: p_seq,
                    is_tail_continuation: had_prefix,
                    byte_start,
                    byte_end: joint_end,
                    char_start,
                    logprob: z,
                });
            }
            if has_pending_tail {
                self.pending_utf8.push((seq, true, (*lp_box).clone()));
            }
            self.queue.push_back(StreamLogprobItem {
                token_seq: seq,
                is_tail_continuation: false,
                byte_start,
                byte_end,
                char_start,
                logprob: *lp_box,
            });
        } else {
            self.total_pushed += own_len;
            self.total_chars += own_part.chars().count();
        }
    }

    pub(crate) fn flush_zero(&mut self, piece: &str) {
        let piece_len = piece.len();
        if piece_len == 0 && self.pending_utf8.is_empty() {
            return;
        }
        let byte_start = self.total_pushed;
        let byte_end = byte_start + piece_len;
        let char_start = self.total_chars;
        self.total_pushed = byte_end;
        self.total_chars += piece.chars().count();
        for (seq, had_prefix, z) in self.pending_utf8.drain(..) {
            self.queue.push_back(StreamLogprobItem {
                token_seq: seq,
                is_tail_continuation: had_prefix,
                byte_start,
                byte_end,
                char_start,
                logprob: z,
            });
        }
    }

    /// Release logprobs whose byte spans already contributed to confirmed-safe output
    /// (`byte_start < released_bytes`), so partial-token prefixes before a stop boundary keep
    /// their logprobs attached to the emitted text.
    pub(crate) fn release(&mut self, safe_len: usize, stopped: bool) -> Vec<StreamLogprobItem> {
        self.released_bytes += safe_len;
        let mut out = Vec::new();
        while let Some(front) = self.queue.front() {
            if front.byte_start >= self.released_bytes {
                break;
            }
            if let Some(item) = self.queue.pop_front() {
                out.push(item);
            }
        }
        if stopped {
            self.queue.clear();
            self.pending_utf8.clear();
        }
        out
    }

    /// Current confirmed-safe byte offset.
    pub(crate) fn released_bytes(&self) -> usize {
        self.released_bytes
    }

    /// Flush any remaining queued logprobs at end-of-stream (when no stop string triggered).
    pub(crate) fn finish(&mut self, tail_len: usize) -> Vec<StreamLogprobItem> {
        self.released_bytes += tail_len;
        let mut out: Vec<_> = self.queue.drain(..).collect();
        let pos = self.released_bytes;
        let char_pos = self.total_chars;
        for (seq, had_prefix, z) in self.pending_utf8.drain(..) {
            out.push(StreamLogprobItem {
                token_seq: seq,
                is_tail_continuation: had_prefix,
                byte_start: pos,
                byte_end: pos,
                char_start: char_pos,
                logprob: z,
            });
        }
        out
    }
}
