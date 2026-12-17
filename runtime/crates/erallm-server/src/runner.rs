//! Single deep OpenAI completion execution module unifying all 4 wire modes:
//! `/v1/completions` (streaming & non-streaming) and `/v1/chat/completions` (streaming & non-streaming).

use std::io::Write;
use std::sync::Arc;

use erallm_runtime::{
    FinishReason, GenerateRequest, RuntimeError, SamplingParams, TokenEvent, TokenLogprob,
};
use erallm_tokenizer::{
    parse_tool_calls_spanned, split_thinking_output, BpeTokenizer, JsonObjectConstrainedMask,
    StreamDecoder, ToolSchemaHints,
};
use serde_json::{json, Map, Value};

use crate::http::{
    write_error_with_cors, write_json_response_with_cors, write_openai_error, write_sse_data,
    write_sse_done, write_sse_headers_with_cors, ErrorSpec,
};
use crate::response_format::ResponseFormat;
use crate::security::CorsHeaders;
use crate::stop::StopFilter;
use crate::stream_emitter::StreamEmitter;
use crate::wire::{
    format_chat_logprobs, format_completion_logprobs, format_tool_call_obj, resolve_finish_reason,
    text_sse_chunk, timings_json, usage_json, ChunkHeader, ReasoningTokenTracker,
    StreamLogprobItem, StreamLogprobQueue, UsageTimings,
};
use crate::ServerState;

/// Endpoint wire format selected by [`CompletionSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputKind {
    /// `/v1/completions` text completion, optionally echoing `echo_text`.
    TextCompletion {
        /// Prompt text echoed before the completion, if requested.
        echo_text: Option<String>,
    },
    /// `/v1/chat/completions` assistant message with optional `<think>...</think>` splitting.
    ChatCompletion {
        /// Whether `<think>...</think>` reasoning is split into a separate field.
        thinking_enabled: bool,
    },
}

/// Complete, validated-ready specification for one OpenAI completion execution.
#[derive(Clone, Debug)]
pub struct CompletionSpec {
    /// Unique OpenAI request ID (`cmpl-...` or `chatcmpl-...`).
    pub req_id: String,
    /// Unix timestamp (seconds) reported in response metadata.
    pub created: u64,
    /// Wire format (`TextCompletion` vs `ChatCompletion`).
    pub kind: OutputKind,
    /// Encoded prompt token IDs.
    pub prompt_ids: Vec<u32>,
    /// Sampling & stop parameters (validated once via [`SamplingParams::validate`]).
    pub sampling: SamplingParams,
    /// Text-level stop sequences enforced by [`StopFilter`].
    pub stops: Vec<String>,
    /// Whether to stream Server-Sent Events (`true`) or emit one JSON response (`false`).
    pub stream: bool,
    /// Include `usage` object in final streaming SSE chunk.
    pub include_usage: bool,
    /// Optional schema hints enabling `<tool_call>` parsing on chat completions.
    pub tool_parsing: Option<ToolSchemaHints>,
    /// OpenAI `response_format` (`text` / `json_object` / `json_schema`).
    pub response_format: ResponseFormat,
}

/// Structured pre-flight context-overflow details for HTTP 400 `context_length_exceeded`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ContextLimitError {
    pub(crate) param: &'static str,
    pub(crate) message: String,
}

/// Validate `prompt_len` and optional explicit `requested_max_tokens` against `max_model_len`.
pub(crate) fn check_context_limit(
    max_model_len: Option<usize>,
    prompt_len: usize,
    requested_max: Option<(usize, &'static str)>,
    prompt_param: &'static str,
) -> Result<(), ContextLimitError> {
    let Some(ctx) = max_model_len else {
        return Ok(());
    };
    if prompt_len >= ctx {
        return Err(ContextLimitError {
            param: prompt_param,
            message: format!(
                "This model's maximum context length is {ctx} tokens. However, your request has {prompt_len} input tokens."
            ),
        });
    }
    if let Some((requested, max_param)) = requested_max {
        if prompt_len.saturating_add(requested) > ctx {
            let total = (prompt_len as u128) + (requested as u128);
            return Err(ContextLimitError {
                param: max_param,
                message: format!(
                    "This model's maximum context length is {ctx} tokens. However, your request has {prompt_len} input tokens and {requested} requested completion tokens ({total} total), which exceeds {ctx}."
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn write_context_exceeded_error<W: Write>(
    out: &mut W,
    param: &str,
    message: &str,
    cors: &CorsHeaders,
) {
    let spec = ErrorSpec {
        status: 400,
        reason: "Bad Request",
        error_type: "invalid_request_error",
        param: Some(param),
        code: Some("context_length_exceeded"),
        message,
    };
    write_openai_error(out, &spec, cors, &[]);
}

/// Deep runner unifying streaming/non-streaming text and chat completions over any `W: Write + Send`.
pub struct CompletionRunner;

impl CompletionRunner {
    /// Execute `spec` against `state` and write the complete HTTP JSON or SSE response into `out`.
    pub fn execute<W: Write + Send>(state: &ServerState, spec: CompletionSpec, out: &mut W) {
        Self::execute_with_cancel(state, spec, out, &|| false);
    }

    /// Execute `spec` against `state`, aborting before headers/prefill or between decode steps
    /// whenever `is_cancelled()` returns `true` (e.g. client socket closed or write timed out).
    pub fn execute_with_cancel<W: Write + Send>(
        state: &ServerState,
        spec: CompletionSpec,
        out: &mut W,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) {
        let cors = state.default_cors_headers();
        Self::execute_with_context(state, spec, out, &cors, is_cancelled);
    }

    pub(crate) fn execute_with_context<W: Write + Send>(
        state: &ServerState,
        spec: CompletionSpec,
        out: &mut W,
        cors: &CorsHeaders,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) {
        let prompt_tokens = spec.prompt_ids.len();
        let prompt_param = match spec.kind {
            OutputKind::ChatCompletion { .. } => "messages",
            OutputKind::TextCompletion { .. } => "prompt",
        };
        let mut gen_req = GenerateRequest::new(spec.prompt_ids, spec.sampling);
        // Validate the complete GenerateRequest (non-empty prompt, every token ID < vocab_size,
        // and sampling bounds) BEFORE writing HTTP 200 SSE headers so both modes return HTTP 400.
        if let Err(e) = gen_req.validate(state.backend.vocab_size()) {
            write_error_with_cors(out, 400, "Bad Request", &e.to_string(), cors);
            return;
        }
        if let Err(err) = check_context_limit(
            state.effective_max_model_len(),
            prompt_tokens,
            Some((gen_req.sampling.max_tokens, "max_tokens")),
            prompt_param,
        ) {
            write_context_exceeded_error(out, err.param, &err.message, cors);
            return;
        }
        if spec.response_format.requires_json_mask() && spec.stops.iter().any(|s| !s.is_empty()) {
            write_error_with_cors(
                out,
                400,
                "Bad Request",
                "stop sequences cannot be combined with response_format json_object/json_schema",
                cors,
            );
            return;
        }
        if is_cancelled() {
            return;
        }

        if spec.response_format.requires_json_mask() {
            let thinking_enabled = matches!(
                spec.kind,
                OutputKind::ChatCompletion {
                    thinking_enabled: true
                }
            );
            let effective_stops = if gen_req.sampling.ignore_eos {
                Vec::new()
            } else if !gen_req.sampling.stop_ids.is_empty() {
                gen_req.sampling.stop_ids.clone()
            } else {
                state.backend.default_stop_ids().to_vec()
            };
            let mask = JsonObjectConstrainedMask::new(
                Arc::clone(&state.json_vocab_index),
                thinking_enabled,
                effective_stops,
            );
            gen_req =
                gen_req.with_logit_mask(Box::new(crate::response_format::JsonGrammarMask(mask)));
        }

        let model_id = state.backend.served_name();
        let meta = RunMeta {
            req_id: &spec.req_id,
            created: spec.created,
            model_id,
            kind: &spec.kind,
            prompt_tokens,
            include_usage: spec.include_usage,
            tool_parsing: spec.tool_parsing,
        };

        if spec.stream {
            Self::execute_stream(state, meta, spec.stops, &gen_req, cors, is_cancelled, out);
        } else {
            Self::execute_buffered(state, meta, spec.stops, &gen_req, cors, is_cancelled, out);
        }
    }

    fn execute_stream<W: Write + Send>(
        state: &ServerState,
        meta: RunMeta<'_>,
        stops: Vec<String>,
        gen_req: &GenerateRequest,
        cors: &CorsHeaders,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        out: &mut W,
    ) {
        if write_sse_headers_with_cors(out, cors).is_err() {
            return;
        }
        let Some(mut emitter) =
            StreamEmitter::init(out, &meta, &state.tokenizer, gen_req.sampling.logprobs)
        else {
            return;
        };

        let preserve_think = matches!(
            meta.kind,
            OutputKind::ChatCompletion {
                thinking_enabled: true
            }
        );
        let mut dec =
            StreamDecoder::new(&state.tokenizer, true).with_preserve_think_tags(preserve_think);
        let mut reasoning_tracker = ReasoningTokenTracker::new(preserve_think);
        let mut sf = StopFilter::new(stops);
        let mut hit_stop_str = false;
        let mut write_err = false;
        let mut completion_tokens = 0usize;

        let res = state.backend.generate_stream_with_cancel(
            gen_req,
            is_cancelled,
            &mut |ev: TokenEvent| {
                if is_cancelled() {
                    write_err = true;
                    return false;
                }
                completion_tokens += 1;
                let decoded = dec.push_detailed(ev.token_id);
                reasoning_tracker.observe_token(&decoded.text, decoded.skipped);
                if !decoded.skipped {
                    emitter.logprob_q.push(
                        &decoded.text,
                        decoded.prior_flushed_bytes,
                        decoded.has_pending_tail,
                        ev.logprob,
                    );
                }
                if decoded.text.is_empty() {
                    return true;
                }
                let (safe, stopped) = sf.push(&decoded.text);
                if !emitter.emit_safe(out, &safe, stopped) {
                    write_err = true;
                    return false;
                }
                if stopped {
                    hit_stop_str = true;
                    return false;
                }
                true
            },
        );

        let outcome = match res {
            Ok(o) => o,
            Err(e) => {
                if !write_err && !is_cancelled() {
                    write_sse_error_frame(out, &e);
                }
                return;
            }
        };
        if write_err
            || is_cancelled()
            || (outcome.finish_reason == FinishReason::Cancelled && !hit_stop_str)
        {
            return;
        }

        let tail = if hit_stop_str {
            String::new()
        } else {
            let rem = dec.finish();
            reasoning_tracker.finish(&rem);
            emitter.logprob_q.flush_zero(&rem);
            let (mut t, stopped_t) = sf.push(&rem);
            if stopped_t {
                hit_stop_str = true;
            } else {
                t.push_str(&sf.finish());
            }
            t
        };
        if !emitter.finish(out, &tail, hit_stop_str) {
            return;
        }

        let finish_reason = resolve_finish_reason(
            hit_stop_str,
            outcome.finish_reason,
            emitter.tool_call_count(),
        );
        let stats = UsageTimings {
            prompt_tokens: meta.prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
            reasoning_tokens: reasoning_tracker.count().min(completion_tokens),
            prefill_secs: outcome.prefill_secs,
            decode_secs: outcome.decode_secs,
        };
        write_stream_terminal(out, &meta, finish_reason, emitter.tool_call_count(), stats);
    }

    fn execute_buffered<W: Write + Send>(
        state: &ServerState,
        meta: RunMeta<'_>,
        stops: Vec<String>,
        gen_req: &GenerateRequest,
        cors: &CorsHeaders,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        out: &mut W,
    ) {
        let preserve_think = matches!(
            meta.kind,
            OutputKind::ChatCompletion {
                thinking_enabled: true
            }
        );
        let mut dec =
            StreamDecoder::new(&state.tokenizer, true).with_preserve_think_tags(preserve_think);
        let mut reasoning_tracker = ReasoningTokenTracker::new(preserve_think);
        let mut sf = StopFilter::new(stops);
        let mut lp_q = StreamLogprobQueue::default();
        let mut kept_lps: Vec<StreamLogprobItem> = Vec::new();
        let mut raw_text = String::new();
        let mut hit_stop_str = false;
        let mut completion_tokens = 0usize;

        let res = state.backend.generate_stream_with_cancel(
            gen_req,
            is_cancelled,
            &mut |ev: TokenEvent| {
                if is_cancelled() {
                    return false;
                }
                completion_tokens += 1;
                let decoded = dec.push_detailed(ev.token_id);
                reasoning_tracker.observe_token(&decoded.text, decoded.skipped);
                if !decoded.skipped {
                    lp_q.push(
                        &decoded.text,
                        decoded.prior_flushed_bytes,
                        decoded.has_pending_tail,
                        ev.logprob,
                    );
                }
                let (safe, stopped) = sf.push(&decoded.text);
                raw_text.push_str(&safe);
                kept_lps.extend(lp_q.release(safe.len(), stopped));
                if stopped {
                    hit_stop_str = true;
                    return false;
                }
                true
            },
        );

        let outcome = match res {
            Ok(o) => o,
            Err(e) => {
                if !is_cancelled() {
                    match &e {
                        RuntimeError::ContextLengthExceeded { .. } => {
                            let param = match meta.kind {
                                OutputKind::ChatCompletion { .. } => "messages",
                                OutputKind::TextCompletion { .. } => "prompt",
                            };
                            write_context_exceeded_error(out, param, &e.to_string(), cors);
                        }
                        RuntimeError::InvalidInput(_) => {
                            write_error_with_cors(out, 400, "Bad Request", &e.to_string(), cors);
                        }
                        _ => {
                            write_error_with_cors(
                                out,
                                500,
                                "Internal Server Error",
                                &e.to_string(),
                                cors,
                            );
                        }
                    }
                }
                return;
            }
        };
        if is_cancelled() || (outcome.finish_reason == FinishReason::Cancelled && !hit_stop_str) {
            return;
        }

        if !hit_stop_str {
            let rem = dec.finish();
            reasoning_tracker.finish(&rem);
            lp_q.flush_zero(&rem);
            let (safe_rem, stopped_t) = sf.push(&rem);
            raw_text.push_str(&safe_rem);
            if stopped_t {
                hit_stop_str = true;
                kept_lps.extend(lp_q.release(safe_rem.len(), true));
            } else {
                let tail = sf.finish();
                raw_text.push_str(&tail);
                kept_lps.extend(lp_q.finish(safe_rem.len() + tail.len()));
            }
        }

        let stats = UsageTimings {
            prompt_tokens: meta.prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
            reasoning_tokens: reasoning_tracker.count().min(completion_tokens),
            prefill_secs: outcome.prefill_secs,
            decode_secs: outcome.decode_secs,
        };
        match build_buffered_response(
            &state.tokenizer,
            &meta,
            &raw_text,
            &kept_lps,
            gen_req.sampling.logprobs,
            hit_stop_str,
            outcome.finish_reason,
            stats,
        ) {
            Ok(resp) => write_json_response_with_cors(out, 200, "OK", &resp, cors),
            Err(e) => {
                write_error_with_cors(out, 500, "Internal Server Error", &e.to_string(), cors)
            }
        }
    }
}

pub(crate) struct RunMeta<'a> {
    pub(crate) req_id: &'a str,
    pub(crate) created: u64,
    pub(crate) model_id: &'a str,
    pub(crate) kind: &'a OutputKind,
    pub(crate) prompt_tokens: usize,
    pub(crate) include_usage: bool,
    pub(crate) tool_parsing: Option<ToolSchemaHints>,
}

impl<'a> RunMeta<'a> {
    pub(crate) fn chunk_header(&self) -> ChunkHeader<'a> {
        ChunkHeader {
            req_id: self.req_id,
            created: self.created,
            model_id: self.model_id,
            object: match self.kind {
                OutputKind::TextCompletion { .. } => "text_completion",
                OutputKind::ChatCompletion { .. } => "chat.completion.chunk",
            },
            include_usage: self.include_usage,
        }
    }
}

fn write_stream_terminal<W: Write>(
    out: &mut W,
    meta: &RunMeta<'_>,
    finish_reason: &str,
    tool_call_count: usize,
    stats: UsageTimings,
) {
    if finish_reason != "length"
        && meta
            .tool_parsing
            .as_ref()
            .is_some_and(ToolSchemaHints::requires_tool_call)
        && tool_call_count == 0
    {
        write_sse_error_frame(
            out,
            &RuntimeError::Runtime("model stopped without emitting a required tool call".into()),
        );
        return;
    }
    let hdr = meta.chunk_header();
    let fin = match meta.kind {
        OutputKind::TextCompletion { .. } => {
            text_sse_chunk(&hdr, "", Value::Null, Some(finish_reason))
        }
        OutputKind::ChatCompletion { .. } => {
            hdr.choice_chunk(json!({"index": 0, "delta": {}, "finish_reason": finish_reason}))
        }
    };
    if write_sse_data(out, &fin).is_err() {
        return;
    }
    if meta.include_usage {
        let usage = hdr.usage_chunk(usage_json(stats), timings_json(stats));
        if write_sse_data(out, &usage).is_err() {
            return;
        }
    }
    let _ = write_sse_done(out);
}

fn write_sse_error_frame<W: Write>(out: &mut W, e: &RuntimeError) {
    let err_type = match e {
        RuntimeError::InvalidInput(_) | RuntimeError::ContextLengthExceeded { .. } => {
            "invalid_request_error"
        }
        _ => "server_error",
    };
    let err_frame = json!({
        "error": {
            "message": e.to_string(),
            "type": err_type,
            "param": null,
            "code": e.code()
        }
    });
    if write_sse_data(out, &err_frame).is_err() {
        return;
    }
    let _ = write_sse_done(out);
}

#[allow(clippy::too_many_arguments)]
fn build_buffered_response(
    tokenizer: &BpeTokenizer,
    meta: &RunMeta<'_>,
    raw_text: &str,
    kept_lps: &[StreamLogprobItem],
    want_logprobs: bool,
    hit_stop_str: bool,
    outcome_reason: FinishReason,
    stats: UsageTimings,
) -> Result<Value, RuntimeError> {
    let usage = usage_json(stats);
    let timings = timings_json(stats);
    match meta.kind {
        OutputKind::TextCompletion { echo_text } => {
            let finish_reason = resolve_finish_reason(hit_stop_str, outcome_reason, 0);
            let base_offset = echo_text
                .as_deref()
                .map_or(0, |prefix| prefix.chars().count());
            let full_text = match echo_text {
                Some(prefix) if !prefix.is_empty() => format!("{prefix}{raw_text}"),
                _ => raw_text.to_string(),
            };
            let logprobs_val = if want_logprobs {
                format_completion_logprobs(tokenizer, kept_lps, base_offset)
            } else {
                Value::Null
            };
            Ok(json!({
                "id": meta.req_id,
                "object": "text_completion",
                "created": meta.created,
                "model": meta.model_id,
                "choices": [{
                    "text": full_text,
                    "index": 0,
                    "logprobs": logprobs_val,
                    "finish_reason": finish_reason
                }],
                "usage": usage,
                "timings": timings
            }))
        }
        OutputKind::ChatCompletion { thinking_enabled } => {
            let (reasoning_opt, raw_content) = split_thinking_output(raw_text, *thinking_enabled);
            let (content, tool_calls, content_spans) = match &meta.tool_parsing {
                Some(hints) => parse_tool_calls_spanned(&raw_content, hints),
                None => {
                    let spans = if raw_content.is_empty() {
                        Vec::new()
                    } else {
                        vec![(0, raw_content.len())]
                    };
                    (raw_content, Vec::new(), spans)
                }
            };
            let finish_reason =
                resolve_finish_reason(hit_stop_str, outcome_reason, tool_calls.len());
            if finish_reason != "length"
                && meta
                    .tool_parsing
                    .as_ref()
                    .is_some_and(ToolSchemaHints::requires_tool_call)
                && tool_calls.is_empty()
            {
                return Err(RuntimeError::Runtime(
                    "model stopped without emitting a required tool call".into(),
                ));
            }

            let mut msg_obj = Map::new();
            msg_obj.insert("role".into(), Value::String("assistant".into()));
            if !tool_calls.is_empty() && content.is_empty() {
                msg_obj.insert("content".into(), Value::Null);
            } else {
                msg_obj.insert("content".into(), Value::String(content));
            }
            if !tool_calls.is_empty() {
                let tc_arr: Vec<Value> = tool_calls.iter().map(format_tool_call_obj).collect();
                msg_obj.insert("tool_calls".into(), Value::Array(tc_arr));
            }
            if let Some(rc) = reasoning_opt {
                msg_obj.insert("reasoning_content".into(), Value::String(rc));
            }

            let mut choice = Map::new();
            choice.insert("index".into(), json!(0));
            choice.insert("message".into(), Value::Object(msg_obj));
            if want_logprobs {
                let content_start = chat_content_start_byte(raw_text, *thinking_enabled);
                let content_lps =
                    collect_buffered_content_lps(kept_lps, content_start, &content_spans);
                choice.insert(
                    "logprobs".into(),
                    format_chat_logprobs(tokenizer, &content_lps),
                );
            }
            choice.insert(
                "finish_reason".into(),
                Value::String(finish_reason.to_string()),
            );

            Ok(json!({
                "id": meta.req_id,
                "object": "chat.completion",
                "created": meta.created,
                "model": meta.model_id,
                "choices": [Value::Object(choice)],
                "usage": usage,
                "timings": timings
            }))
        }
    }
}

fn collect_buffered_content_lps(
    kept_lps: &[StreamLogprobItem],
    content_start: Option<usize>,
    content_spans: &[(usize, usize)],
) -> Vec<TokenLogprob> {
    let Some(cs) = content_start else {
        return Vec::new();
    };
    if content_spans.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut last_seq: Option<usize> = None;
    for item in kept_lps {
        if last_seq == Some(item.token_seq) {
            continue;
        }
        let overlaps = content_spans
            .iter()
            .any(|&(s, e)| item.byte_end > cs + s && item.byte_start < cs + e);
        if overlaps {
            last_seq = Some(item.token_seq);
            out.push(item.logprob.clone());
        }
    }
    out
}

fn chat_content_start_byte(raw_text: &str, thinking_enabled: bool) -> Option<usize> {
    if !thinking_enabled {
        return Some(0);
    }
    let prefix_len = if raw_text.starts_with("<think>") {
        "<think>".len()
    } else {
        0
    };
    raw_text[prefix_len..]
        .find("</think>")
        .map(|idx| prefix_len + idx + "</think>".len())
}
