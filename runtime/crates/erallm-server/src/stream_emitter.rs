//! Streaming SSE emitter for `/v1/completions` and `/v1/chat/completions` with byte-aligned
//! `<think>...</think>`, `<tool_call>...</tool_call>`, stop-boundary, and `logprobs` tracking.

use std::collections::VecDeque;
use std::io::Write;

use erallm_runtime::TokenLogprob;
use erallm_tokenizer::{
    BpeTokenizer, SpannedToolCallEvent, ThinkingStreamSplitter, ToolCallStreamEvent,
    ToolCallStreamParser,
};
use serde_json::{json, Value};

use crate::http::write_sse_data;
use crate::runner::{OutputKind, RunMeta};
use crate::wire::{
    emit_chat_delta, emit_tool_call_sse, format_chat_logprobs, format_completion_logprobs,
    text_sse_chunk, ChunkHeader, StreamLogprobItem, StreamLogprobQueue,
};

pub(crate) struct StreamEmitter<'a> {
    hdr: ChunkHeader<'a>,
    tokenizer: &'a BpeTokenizer,
    want_logprobs: bool,
    base_char_offset: usize,
    splitter: Option<ThinkingStreamSplitter>,
    tool_parser: Option<ToolCallStreamParser>,
    content_start_byte: Option<usize>,
    content_emitted_bytes: usize,
    last_emitted_content_seq: Option<usize>,
    pending_think_lps: Vec<StreamLogprobItem>,
    content_lps: VecDeque<(usize, usize, usize, TokenLogprob)>,
    pub(crate) logprob_q: StreamLogprobQueue,
}

impl<'a> StreamEmitter<'a> {
    pub(crate) fn init<W: Write>(
        out: &mut W,
        meta: &RunMeta<'a>,
        tokenizer: &'a BpeTokenizer,
        want_logprobs: bool,
    ) -> Option<Self> {
        let hdr = meta.chunk_header();
        let mut base_char_offset = 0usize;
        let (splitter, content_start_byte) = match meta.kind {
            OutputKind::TextCompletion { echo_text } => {
                if let Some(txt) = echo_text {
                    if !txt.is_empty() {
                        base_char_offset = txt.chars().count();
                        let chunk = text_sse_chunk(&hdr, txt, Value::Null, None);
                        write_sse_data(out, &chunk).ok()?;
                    }
                }
                (None, Some(0))
            }
            OutputKind::ChatCompletion { thinking_enabled } => {
                let init_chunk = hdr.choice_chunk(json!({
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": null
                }));
                write_sse_data(out, &init_chunk).ok()?;
                let cs = if *thinking_enabled { None } else { Some(0) };
                (Some(ThinkingStreamSplitter::new(*thinking_enabled)), cs)
            }
        };
        let tool_parser = meta
            .tool_parsing
            .clone()
            .map(|hints| ToolCallStreamParser::new(true, hints));

        Some(Self {
            hdr,
            tokenizer,
            want_logprobs,
            base_char_offset,
            splitter,
            tool_parser,
            content_start_byte,
            content_emitted_bytes: 0,
            last_emitted_content_seq: None,
            pending_think_lps: Vec::new(),
            content_lps: VecDeque::new(),
            logprob_q: StreamLogprobQueue::default(),
        })
    }

    pub(crate) fn tool_call_count(&self) -> usize {
        self.tool_parser
            .as_ref()
            .map_or(0, ToolCallStreamParser::tool_call_count)
    }

    #[must_use]
    pub(crate) fn emit_safe<W: Write>(&mut self, out: &mut W, safe: &str, stopped: bool) -> bool {
        let released = self.logprob_q.release(safe.len(), stopped);
        let released_end = self.logprob_q.released_bytes();
        self.emit_slice(out, safe, released, released_end)
    }

    fn emit_slice<W: Write>(
        &mut self,
        out: &mut W,
        safe: &str,
        released: Vec<StreamLogprobItem>,
        released_end: usize,
    ) -> bool {
        if safe.is_empty() && released.is_empty() {
            return true;
        }
        let Some(sp) = self.splitter.as_mut() else {
            let lp_val = if self.want_logprobs && !released.is_empty() {
                format_completion_logprobs(self.tokenizer, &released, self.base_char_offset)
            } else {
                Value::Null
            };
            if safe.is_empty() && lp_val.is_null() {
                return true;
            }
            let chunk = text_sse_chunk(&self.hdr, safe, lp_val, None);
            return write_sse_data(out, &chunk).is_ok();
        };

        let (rc, ct) = if safe.is_empty() {
            (String::new(), String::new())
        } else {
            sp.push(safe)
        };
        if self.content_start_byte.is_none() && !sp.is_in_thinking() {
            self.content_start_byte = Some(released_end.saturating_sub(ct.len()));
        }
        if self.want_logprobs {
            if let Some(cs) = self.content_start_byte {
                for item in self.pending_think_lps.drain(..).chain(released) {
                    if item.byte_end > cs {
                        self.content_lps.push_back((
                            item.token_seq,
                            item.byte_start.saturating_sub(cs),
                            item.byte_end - cs,
                            item.logprob,
                        ));
                    }
                }
            } else {
                for item in released {
                    if item.byte_end > released_end {
                        self.pending_think_lps.push(item);
                    }
                }
            }
        }
        self.emit_chat_parts(out, &rc, &ct)
    }

    fn take_overlapping_content_lps(&mut self, start: usize, end: usize) -> Vec<TokenLogprob> {
        let mut matched = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.content_lps.len());
        while let Some((seq, tok_start, tok_end, lp)) = self.content_lps.pop_front() {
            if tok_end > start && tok_start < end {
                if self.last_emitted_content_seq != Some(seq) {
                    self.last_emitted_content_seq = Some(seq);
                    matched.push(lp);
                }
            } else {
                remaining.push_back((seq, tok_start, tok_end, lp));
            }
        }
        self.content_lps = remaining;
        matched
    }

    fn emit_spanned_tool_events<W: Write>(
        &mut self,
        out: &mut W,
        events: Vec<SpannedToolCallEvent>,
    ) -> bool {
        for ev in events {
            let ok = match ev.event {
                ToolCallStreamEvent::ToolCall(tc) => {
                    self.content_lps.retain(|&(_, tok_start, tok_end, _)| {
                        !(tok_start >= ev.start && tok_end <= ev.end)
                    });
                    emit_tool_call_sse(out, &self.hdr, &tc)
                }
                ToolCallStreamEvent::Content(text) => {
                    let entries = self.take_overlapping_content_lps(ev.start, ev.end);
                    let lp_val = (self.want_logprobs && !entries.is_empty())
                        .then(|| format_chat_logprobs(self.tokenizer, &entries));
                    emit_chat_delta(out, &self.hdr, "", &text, lp_val)
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn emit_chat_parts<W: Write>(&mut self, out: &mut W, rc: &str, ct: &str) -> bool {
        if self.tool_parser.is_none() {
            self.content_emitted_bytes += ct.len();
            let mut entries = Vec::new();
            while let Some(&(_, tok_start, _, _)) = self.content_lps.front() {
                if tok_start < self.content_emitted_bytes {
                    if let Some((seq, _, _, lp)) = self.content_lps.pop_front() {
                        if self.last_emitted_content_seq != Some(seq) {
                            self.last_emitted_content_seq = Some(seq);
                            entries.push(lp);
                        }
                    }
                } else {
                    break;
                }
            }
            let content_lp = (self.want_logprobs && !entries.is_empty())
                .then(|| format_chat_logprobs(self.tokenizer, &entries));
            return emit_chat_delta(out, &self.hdr, rc, ct, content_lp);
        }
        if !rc.is_empty() && !emit_chat_delta(out, &self.hdr, rc, "", None) {
            return false;
        }
        if ct.is_empty() {
            return true;
        }
        let events = self
            .tool_parser
            .as_mut()
            .map_or_else(Vec::new, |tp| tp.push_spanned(ct));
        self.emit_spanned_tool_events(out, events)
    }

    #[must_use]
    pub(crate) fn finish<W: Write>(&mut self, out: &mut W, tail: &str, stopped: bool) -> bool {
        let released = if stopped {
            self.logprob_q.release(tail.len(), true)
        } else {
            self.logprob_q.finish(tail.len())
        };
        let released_end = self.logprob_q.released_bytes();
        if !self.emit_slice(out, tail, released, released_end) {
            return false;
        }
        if let Some(sp) = self.splitter.as_mut() {
            let (rc_fin, ct_fin) = sp.finish();
            if !self.emit_chat_parts(out, &rc_fin, &ct_fin) {
                return false;
            }
        }
        let events = self
            .tool_parser
            .as_mut()
            .map_or_else(Vec::new, ToolCallStreamParser::finish_spanned);
        self.emit_spanned_tool_events(out, events)
    }
}
