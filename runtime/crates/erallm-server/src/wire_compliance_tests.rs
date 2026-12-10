//! OpenAI wire-compliance tests: automatic backend `max_model_len`, pre-flight HTTP 400
//! `context_length_exceeded`, runtime `ContextLengthExceeded` mapping (never 500),
//! `/v1/models/{id}` + `max_model_len` in ModelCard, `usage` details, and `timings`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use erallm_runtime::{
    GenerationDriver, MemoryStats, MockCounters, MockStepDevice, ModelConfig, Result, RuntimeError,
    SamplingParams, StepDevice, StepMode, StepOutput,
};
use erallm_tokenizer::synthetic_byte_tokenizer;
use serde_json::{json, Value};

use crate::http::error_json;
use crate::{
    handle_connection_with_timeouts, handlers, CompletionRunner, CompletionSpec, OutputKind,
    ResponseFormat, ServerState,
};

fn split_http(raw: &[u8]) -> (u16, String, String) {
    let text = String::from_utf8(raw.to_vec()).expect("utf8 http");
    let (hdr, body) = text.split_once("\r\n\r\n").expect("http separator");
    let status: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, hdr.to_string(), body.to_string())
}

fn parse_sse_frames(body: &str) -> Vec<Value> {
    let lines: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(lines.last(), Some(&"[DONE]"), "{body}");
    lines[..lines.len() - 1]
        .iter()
        .map(|s| serde_json::from_str(s).expect("valid sse json"))
        .collect()
}

fn send_raw_once(state: &ServerState, raw_req: &str) -> (u16, String, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let st = state.clone();
    let h = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let t = Duration::from_secs(3);
        handle_connection_with_timeouts(stream, &st, t, t);
    });
    let mut c = TcpStream::connect(addr).expect("connect loopback");
    c.write_all(raw_req.as_bytes()).unwrap();
    c.flush().unwrap();
    let mut raw = Vec::new();
    c.read_to_end(&mut raw).unwrap();
    h.join().unwrap();
    split_http(&raw)
}

fn mock_state_with_ctx(
    name: &str,
    scripted_text: &str,
    max_ctx: Option<usize>,
) -> (ServerState, Arc<MockCounters>) {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let eos = tok.default_eos_ids();
    let scripted = tok.encode(scripted_text, true);
    let mut dev = MockStepDevice::new(name, ModelConfig::qwen4_35b(), eos, scripted);
    if let Some(ctx) = max_ctx {
        dev = dev.with_max_context(ctx);
    }
    let counters = dev.counters();
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok);
    (state, counters)
}

#[test]
fn server_state_auto_populates_max_model_len_from_backend_max_context() {
    let (state, _) = mock_state_with_ctx("ctx-model", "ok<|im_end|>", Some(4096));
    assert_eq!(state.max_model_len, Some(4096));
    assert_eq!(state.default_max_tokens(100, 256), 3996);
    assert_eq!(
        state.default_max_tokens(4096, 256),
        0,
        "overflow must not clamp to 1"
    );
    assert_eq!(state.default_max_tokens(5000, 256), 0);

    let overridden = state.with_max_model_len(2048);
    assert_eq!(overridden.max_model_len, Some(2048));
}

#[test]
fn context_length_exceeded_preflight_returns_400_before_sse_headers_and_prefill() {
    let (state, counters) = mock_state_with_ctx("ctx-32", "ok<|im_end|>", Some(32));

    // 1. /v1/completions: prompt_len >= ctx (both buffered & streaming).
    let long_prompt = "a".repeat(32);
    for stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_completions(
            &mut out,
            json!({"prompt": long_prompt, "stream": stream})
                .to_string()
                .as_bytes(),
            &state,
        );
        let (st, hdr, body) = split_http(&out);
        assert_eq!(st, 400, "{body}");
        assert!(!hdr.contains("text/event-stream"));
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "prompt");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(
            v["error"]["message"],
            "This model's maximum context length is 32 tokens. However, your request has 32 input tokens."
        );
    }

    // 2. /v1/completions: prompt_len < ctx, explicit max_tokens overflows ctx -> 400.
    for (field, val) in [("max_tokens", 30), ("max_completion_tokens", 30)] {
        let mut out = Vec::new();
        handlers::handle_completions(
            &mut out,
            json!({"prompt": "hello", field: val, "stream": true})
                .to_string()
                .as_bytes(),
            &state,
        );
        let (st, hdr, body) = split_http(&out);
        assert_eq!(st, 400, "{body}");
        assert!(!hdr.contains("text/event-stream"));
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], field);
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert!(v["error"]["message"].as_str().unwrap().contains("32"));
    }

    // 3. /v1/chat/completions: prompt_len >= ctx -> 400 with param="messages" BEFORE SSE headers.
    for stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({
                "messages": [{"role": "user", "content": "a".repeat(40)}],
                "stream": stream
            })
            .to_string()
            .as_bytes(),
            &state,
        );
        let (st, hdr, body) = split_http(&out);
        assert_eq!(st, 400, "{body}");
        assert!(!hdr.contains("text/event-stream"));
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "messages");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("This model's maximum context length is 32 tokens."));
    }

    // 4. /v1/chat/completions: prompt_len < ctx, prompt + max_completion_tokens > ctx -> 400.
    let (chat_state, chat_counters) = mock_state_with_ctx("ctx-128", "ok<|im_end|>", Some(128));
    let mut out = Vec::new();
    handlers::handle_chat_completions(
        &mut out,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 120,
            "stream": true
        })
        .to_string()
        .as_bytes(),
        &chat_state,
    );
    let (st, hdr, body) = split_http(&out);
    assert_eq!(st, 400, "{body}");
    assert!(!hdr.contains("text/event-stream"));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], "context_length_exceeded");
    assert_eq!(v["error"]["param"], "max_completion_tokens");

    // Pre-flight rejections must NEVER invoke backend prefill.
    assert_eq!(counters.prefill_count(), 0);
    assert_eq!(chat_counters.prefill_count(), 0);
}

struct DynamicContextOverflowDevice {
    cfg: ModelConfig,
    fail_on_decode: bool,
    tok: u32,
}

impl StepDevice for DynamicContextOverflowDevice {
    fn backend_id(&self) -> &str {
        "dyn-ctx"
    }
    fn served_name(&self) -> &str {
        "dyn-ctx-model"
    }
    fn model_config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn default_stop_ids(&self) -> &[u32] {
        &[]
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(MemoryStats::default())
    }
    fn prefill_step(&mut self, prompt_ids: &[u32], _: StepMode) -> Result<StepOutput> {
        if !self.fail_on_decode {
            return Err(RuntimeError::ContextLengthExceeded {
                prompt_tokens: prompt_ids.len(),
                max_context: 16,
            });
        }
        Ok(StepOutput::Tokens(vec![self.tok]))
    }
    fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
        Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: 17,
            max_context: 16,
        })
    }
}

#[test]
fn runtime_context_length_exceeded_maps_to_400_buffered_and_sse_error_frame_never_500() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let tok_a = tok.encode("A", true)[0];

    // 1. Buffered mode maps RuntimeError::ContextLengthExceeded -> HTTP 400 (NEVER 500).
    let buf_state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(
            DynamicContextOverflowDevice {
                cfg: ModelConfig::qwen4_35b(),
                fail_on_decode: false,
                tok: tok_a,
            },
        ))),
        Arc::clone(&tok),
    );
    let mut out_buf = Vec::new();
    CompletionRunner::execute(
        &buf_state,
        CompletionSpec {
            req_id: "chat-ctx-buf".into(),
            created: 1,
            kind: OutputKind::ChatCompletion {
                thinking_enabled: false,
            },
            prompt_ids: vec![tok_a; 20],
            sampling: SamplingParams::default(),
            stops: vec![],
            stream: false,
            include_usage: false,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
        &mut out_buf,
    );
    let (st, _, body) = split_http(&out_buf);
    assert_eq!(
        st, 400,
        "ContextLengthExceeded must be 400, not 500: {body}"
    );
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "context_length_exceeded");
    assert_eq!(v["error"]["param"], "messages");

    // 2. Streaming mode emits SSE error frame with code="context_length_exceeded" + [DONE].
    let sse_state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(
            DynamicContextOverflowDevice {
                cfg: ModelConfig::qwen4_35b(),
                fail_on_decode: true,
                tok: tok_a,
            },
        ))),
        tok,
    );
    let mut out_sse = Vec::new();
    CompletionRunner::execute(
        &sse_state,
        CompletionSpec {
            req_id: "chat-ctx-sse".into(),
            created: 1,
            kind: OutputKind::TextCompletion { echo_text: None },
            prompt_ids: vec![tok_a; 4],
            sampling: {
                let mut s = SamplingParams::default();
                s.max_tokens = 8;
                s
            },
            stops: vec![],
            stream: true,
            include_usage: false,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
        &mut out_sse,
    );
    let (st, _, body) = split_http(&out_sse);
    assert_eq!(st, 200);
    let frames = parse_sse_frames(&body);
    let err = frames
        .iter()
        .find(|f| f.get("error").is_some())
        .expect("SSE error frame");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["code"], "context_length_exceeded");
}

#[test]
fn models_endpoint_reports_max_model_len_and_serves_model_by_id() {
    let (state, _) = mock_state_with_ctx("erallm/qwen4-35b", "ok<|im_end|>", Some(32_768));

    // 1. GET /v1/models includes max_model_len in data[0].
    let (st, _, body) = send_raw_once(&state, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    let list: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(list["object"], "list");
    assert_eq!(list["data"][0]["id"], "erallm/qwen4-35b");
    assert_eq!(list["data"][0]["max_model_len"], 32_768);

    // 2. GET /v1/models/{id} with URL-encoded slash AND raw slash both return single ModelCard.
    for path in [
        "/v1/models/erallm%2Fqwen4-35b",
        "/v1/models/erallm/qwen4-35b",
    ] {
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (st, _, body) = send_raw_once(&state, &req);
        assert_eq!(st, 200, "path={path}: {body}");
        let card: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(card["id"], "erallm/qwen4-35b");
        assert_eq!(card["object"], "model");
        assert_eq!(card["owned_by"], "erallm");
        assert_eq!(card["max_model_len"], 32_768);
    }

    // 3. Unknown model ID -> 404 OpenAI not_found_error.
    let (st, _, body) = send_raw_once(
        &state,
        "GET /v1/models/does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 404);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["type"], "not_found_error");
    assert_eq!(err["error"]["code"], "model_not_found");

    // 4. Empty trailing slash -> 404; non-GET on valid path -> 405.
    let (st, _, _) = send_raw_once(
        &state,
        "GET /v1/models/ HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 404);
    let (st, _, _) = send_raw_once(
        &state,
        "POST /v1/models/erallm%2Fqwen4-35b HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 405);

    // 5. When max_model_len is None, field is omitted cleanly.
    let (no_ctx_state, _) = mock_state_with_ctx("simple-model", "ok<|im_end|>", None);
    let (st, _, body) = send_raw_once(
        &no_ctx_state,
        "GET /v1/models/simple-model HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    let card: Value = serde_json::from_str(&body).unwrap();
    assert!(card.get("max_model_len").is_none());
}

fn assert_valid_timings(timings: &Value, expected_prompt_n: u64, expected_predicted_n: u64) {
    assert_eq!(timings["cache_n"], 0, "{timings}");
    assert_eq!(timings["prompt_n"], expected_prompt_n, "{timings}");
    assert_eq!(timings["predicted_n"], expected_predicted_n, "{timings}");
    for key in [
        "prompt_ms",
        "prompt_per_second",
        "predicted_ms",
        "predicted_per_second",
    ] {
        let v = timings[key]
            .as_f64()
            .unwrap_or_else(|| panic!("missing finite f64 {key} in {timings}"));
        assert!(v.is_finite() && v >= 0.0, "{key}={v} in {timings}");
    }
}

#[test]
fn usage_details_and_timings_in_buffered_and_streaming_chat() {
    // Synthetic byte tokenizer: "plan" = 4 tokens, "</think>" = 8 byte tokens, "Answer!" = 7 tokens.
    let (state, _) = mock_state_with_ctx("stats-mock", "plan</think>Answer!<|im_end|>", Some(512));

    // 1. Buffered chat with thinking enabled.
    let mut out_chat = Vec::new();
    handlers::handle_chat_completions(
        &mut out_chat,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true,
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st, _, body) = split_http(&out_chat);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    let prompt_n = v["usage"]["prompt_tokens"].as_u64().unwrap();
    let comp_n = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(
        v["usage"]["completion_tokens_details"]["reasoning_tokens"],
        4
    );
    assert_valid_timings(&v["timings"], prompt_n, comp_n);

    // 2. Streaming chat with include_usage: true has identical reasoning_tokens + top-level timings.
    let mut out_sse = Vec::new();
    handlers::handle_chat_completions(
        &mut out_sse,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true,
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st, _, body) = split_http(&out_sse);
    assert_eq!(st, 200);
    let frames = parse_sse_frames(&body);
    let last = frames.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(
        last["usage"]["completion_tokens_details"]["reasoning_tokens"],
        4
    );
    assert_valid_timings(&last["timings"], prompt_n, comp_n);

    // 3. Streaming chat without include_usage omits trailing usage & timings chunk.
    let mut out_no_usage = Vec::new();
    handlers::handle_chat_completions(
        &mut out_no_usage,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true,
            "stream": true,
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let frames_no = parse_sse_frames(&split_http(&out_no_usage).2);
    assert!(frames_no.iter().all(|f| f.get("timings").is_none()));
}

#[test]
fn reasoning_token_edge_cases_and_text_completion_timings() {
    let (state, _) = mock_state_with_ctx("stats-mock", "plan</think>Answer!<|im_end|>", Some(512));

    // 1. Thinking disabled -> reasoning_tokens == 0.
    let mut out_off = Vec::new();
    handlers::handle_chat_completions(
        &mut out_off,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "off",
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let v_off: Value = serde_json::from_str(&split_http(&out_off).2).unwrap();
    assert_eq!(
        v_off["usage"]["completion_tokens_details"]["reasoning_tokens"],
        0
    );

    // 2. Empty </think> -> 0; explicit <think>plan</think> -> 4.
    for (scripted, expected_reasoning) in [
        ("</think>Hi<|im_end|>", 0u64),
        ("<think>plan</think>Hi<|im_end|>", 4u64),
    ] {
        let (st_case, _) = mock_state_with_ctx("think-edge", scripted, None);
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": true,
                "max_tokens": 64
            })
            .to_string()
            .as_bytes(),
            &st_case,
        );
        let v: Value = serde_json::from_str(&split_http(&out).2).unwrap();
        assert_eq!(
            v["usage"]["completion_tokens_details"]["reasoning_tokens"], expected_reasoning,
            "scripted={scripted}: {v}"
        );
    }

    // 3. Truncated inside <think> counts all generated reasoning tokens.
    let mut out_trunc = Vec::new();
    handlers::handle_chat_completions(
        &mut out_trunc,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true,
            "max_tokens": 3
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let v_tr: Value = serde_json::from_str(&split_http(&out_trunc).2).unwrap();
    assert_eq!(v_tr["usage"]["completion_tokens"], 3);
    assert_eq!(
        v_tr["usage"]["completion_tokens_details"]["reasoning_tokens"],
        3
    );

    // 4. /v1/completions buffered + streaming include_usage carry timings & reasoning_tokens=0.
    let mut out_cmpl = Vec::new();
    handlers::handle_completions(
        &mut out_cmpl,
        json!({"prompt": "hi", "max_tokens": 8})
            .to_string()
            .as_bytes(),
        &state,
    );
    let v_cmpl: Value = serde_json::from_str(&split_http(&out_cmpl).2).unwrap();
    assert_eq!(v_cmpl["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(
        v_cmpl["usage"]["completion_tokens_details"]["reasoning_tokens"],
        0
    );
    assert_valid_timings(
        &v_cmpl["timings"],
        v_cmpl["usage"]["prompt_tokens"].as_u64().unwrap(),
        v_cmpl["usage"]["completion_tokens"].as_u64().unwrap(),
    );

    let mut out_cmpl_sse = Vec::new();
    handlers::handle_completions(
        &mut out_cmpl_sse,
        json!({
            "prompt": "hi",
            "max_tokens": 8,
            "stream": true,
            "stream_options": {"include_usage": true}
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let frames = parse_sse_frames(&split_http(&out_cmpl_sse).2);
    let last = frames.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_valid_timings(
        &last["timings"],
        last["usage"]["prompt_tokens"].as_u64().unwrap(),
        last["usage"]["completion_tokens"].as_u64().unwrap(),
    );
}

#[test]
fn error_json_supports_optional_string_code_and_numeric_fallback() {
    let with_code = error_json(
        400,
        "invalid_request_error",
        Some("messages"),
        Some("context_length_exceeded"),
        "too long",
    );
    assert_eq!(with_code["error"]["code"], "context_length_exceeded");
    assert_eq!(with_code["error"]["param"], "messages");

    let numeric = error_json(404, "not_found_error", None, None, "missing");
    assert_eq!(numeric["error"]["code"], 404);
    assert!(numeric["error"]["param"].is_null());
}

#[test]
fn timings_predicted_per_second_uses_decode_step_count() {
    use crate::wire::{timings_json, UsageTimings};

    // 1-token reply has 0 decode steps (token #0 is timed in prefill_secs), so TPS must be 0.0.
    let one = timings_json(UsageTimings {
        prompt_tokens: 10,
        completion_tokens: 1,
        cached_tokens: 0,
        reasoning_tokens: 0,
        prefill_secs: 0.01,
        decode_secs: 5e-6,
    });
    assert_eq!(one["predicted_n"], 1);
    assert_eq!(one["predicted_per_second"], 0.0);

    // 5-token reply has 4 timed decode steps -> 4 / 0.5 = 8.0 tok/s.
    let five = timings_json(UsageTimings {
        prompt_tokens: 10,
        completion_tokens: 5,
        cached_tokens: 0,
        reasoning_tokens: 0,
        prefill_secs: 0.01,
        decode_secs: 0.5,
    });
    assert_eq!(five["predicted_n"], 5);
    assert!((five["predicted_per_second"].as_f64().unwrap() - 8.0).abs() < 1e-9);

    let zero = timings_json(UsageTimings {
        prompt_tokens: 10,
        completion_tokens: 0,
        cached_tokens: 0,
        reasoning_tokens: 0,
        prefill_secs: 0.01,
        decode_secs: 0.1,
    });
    assert_eq!(zero["predicted_per_second"], 0.0);
}
