//! Unit tests for SSE final-write failure guards in `CompletionRunner::execute_stream` and
//! `write_sse_error_frame`.

use std::io::{self, Write};
use std::sync::Arc;

use erallm_runtime::{
    GenerationDriver, MemoryStats, MockStepDevice, ModelConfig, Result, RuntimeError, StepDevice,
    StepMode, StepOutput,
};
use erallm_tokenizer::synthetic_byte_tokenizer;
use serde_json::{json, Value};

use crate::{handlers, ServerState};

/// Writer that injects a single `BrokenPipe` error on the first write containing `fail_needle`,
/// then succeeds on all subsequent writes and records every post-failure write/flush.
struct OneShotFailWriter {
    fail_needle: Option<&'static str>,
    failed: bool,
    before_failure: Vec<u8>,
    after_failure_writes: Vec<String>,
    after_failure_flushes: usize,
}

impl OneShotFailWriter {
    fn healthy() -> Self {
        Self {
            fail_needle: None,
            failed: false,
            before_failure: Vec::new(),
            after_failure_writes: Vec::new(),
            after_failure_flushes: 0,
        }
    }

    fn fail_once_on(needle: &'static str) -> Self {
        Self {
            fail_needle: Some(needle),
            failed: false,
            before_failure: Vec::new(),
            after_failure_writes: Vec::new(),
            after_failure_flushes: 0,
        }
    }

    fn body_before_failure(&self) -> String {
        let text = String::from_utf8(self.before_failure.clone()).expect("utf8 http response");
        let (_, body) = text.split_once("\r\n\r\n").expect("http header separator");
        body.to_string()
    }

    fn assert_failed_with_zero_subsequent_writes(&self) {
        assert!(
            self.failed,
            "expected one-shot write failure on {:?} to trigger; output was:\n{}",
            self.fail_needle,
            String::from_utf8_lossy(&self.before_failure)
        );
        assert!(
            self.after_failure_writes.is_empty(),
            "expected zero writes after failure, got: {:?}",
            self.after_failure_writes
        );
        assert_eq!(
            self.after_failure_flushes, 0,
            "expected zero flushes after failure"
        );
    }
}

impl Write for OneShotFailWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.failed {
            self.after_failure_writes
                .push(String::from_utf8_lossy(buf).into_owned());
            return Ok(buf.len());
        }
        if let Some(needle) = self.fail_needle {
            if std::str::from_utf8(buf).is_ok_and(|s| s.contains(needle)) {
                self.failed = true;
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "injected one-shot SSE write failure",
                ));
            }
        }
        self.before_failure.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.failed {
            self.after_failure_flushes += 1;
        }
        Ok(())
    }
}

struct FailingDecodeDevice {
    cfg: ModelConfig,
    tok: u32,
}

impl StepDevice for FailingDecodeDevice {
    fn backend_id(&self) -> &str {
        "failing-sse-mock"
    }
    fn served_name(&self) -> &str {
        "failing-sse-mock"
    }
    fn model_config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn default_stop_ids(&self) -> &[u32] {
        &[]
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill_step(&mut self, _: &[u32], _: StepMode) -> Result<StepOutput> {
        Ok(StepOutput::Tokens(vec![self.tok]))
    }
    fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
        Err(RuntimeError::Ffi("simulated device timeout".into()))
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(MemoryStats::default())
    }
}

fn mock_state(scripted_text: &str) -> ServerState {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let scripted = tok.encode(scripted_text, true);
    let mock = MockStepDevice::new(
        "sse-final-mock",
        ModelConfig::qwen4_35b(),
        tok.default_eos_ids(),
        scripted,
    );
    ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok)
}

fn failing_decode_state() -> ServerState {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let dev = FailingDecodeDevice {
        cfg: ModelConfig::qwen4_35b(),
        tok: u32::from(b'A'),
    };
    ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok)
}

fn weather_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                }
            }
        }
    }])
}

fn parse_sse_json_frames(body: &str) -> (Vec<Value>, bool) {
    let mut frames = Vec::new();
    let mut done_count = 0usize;
    for data in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
        assert_eq!(done_count, 0, "no SSE frame may follow [DONE]: {body}");
        if data == "[DONE]" {
            done_count += 1;
        } else {
            frames.push(serde_json::from_str(data).expect("valid SSE json frame"));
        }
    }
    (frames, done_count == 1)
}

fn assert_no_terminal_frames(body: &str) {
    let (frames, saw_done) = parse_sse_json_frames(body);
    assert!(!saw_done, "must not emit [DONE]: {body}");
    for f in &frames {
        assert!(
            f["choices"][0]["finish_reason"].is_null(),
            "must not emit non-null finish_reason: {f}"
        );
        assert!(
            !f["choices"].as_array().is_some_and(Vec::is_empty),
            "must not emit trailing usage frame: {f}"
        );
    }
}

#[test]
fn held_stop_prefix_flush_failure_emits_zero_subsequent_writes() {
    let state = mock_state("hello ST<|im_end|>");

    // 1. /v1/completions with unfinished held stop prefix "ST" (stop = "STOP").
    let text_req = json!({
        "prompt": "hi",
        "max_tokens": 32,
        "stop": ["STOP"],
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut text_out = OneShotFailWriter::fail_once_on("\"text\":\"ST\"");
    handlers::handle_completions(&mut text_out, text_req.to_string().as_bytes(), &state);
    text_out.assert_failed_with_zero_subsequent_writes();
    let text_body = text_out.body_before_failure();
    assert_no_terminal_frames(&text_body);
    let (text_frames, _) = parse_sse_json_frames(&text_body);
    let streamed: String = text_frames
        .iter()
        .filter_map(|f| f["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(streamed, "hello ");

    // 2. /v1/chat/completions with unfinished held stop prefix "ST" (stop = "STOP").
    let chat_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 32,
        "stop": ["STOP"],
        "reasoning_effort": "off",
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut chat_out = OneShotFailWriter::fail_once_on("\"content\":\"ST\"");
    handlers::handle_chat_completions(&mut chat_out, chat_req.to_string().as_bytes(), &state);
    chat_out.assert_failed_with_zero_subsequent_writes();
    let chat_body = chat_out.body_before_failure();
    assert_no_terminal_frames(&chat_body);
    let (chat_frames, _) = parse_sse_json_frames(&chat_body);
    let chat_streamed: String = chat_frames
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(chat_streamed, "hello ");
}

#[test]
fn final_thinking_split_flush_failure_emits_zero_subsequent_writes() {
    let state = mock_state("<think>plan</thi<|im_end|>");
    let req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 32,
        "reasoning_effort": "high",
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut out = OneShotFailWriter::fail_once_on("\"reasoning_content\":\"</thi\"");
    handlers::handle_chat_completions(&mut out, req.to_string().as_bytes(), &state);
    out.assert_failed_with_zero_subsequent_writes();
    assert_no_terminal_frames(&out.body_before_failure());
}

#[test]
fn final_tool_event_flush_failure_emits_zero_subsequent_writes() {
    // 1. Complete tool call released during emitter.finish() when stop-filter releases "</tool_call>".
    let scripted_tool = concat!(
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=city>\nParis\n</parameter>\n",
        "</function>\n",
        "</tool_call><|im_end|>"
    );
    let state = mock_state(scripted_tool);
    let req = json!({
        "messages": [{"role": "user", "content": "weather"}],
        "tools": weather_tools(),
        "stop": ["</tool_call>STOP"],
        "max_tokens": 128,
        "reasoning_effort": "off",
        "stream": true,
        "stream_options": {"include_usage": true}
    });

    // Fail on the tool-call header write: neither arguments chunk nor finish/usage/[DONE] may follow.
    let mut fail_hdr = OneShotFailWriter::fail_once_on("\"name\":\"get_weather\"");
    handlers::handle_chat_completions(&mut fail_hdr, req.to_string().as_bytes(), &state);
    fail_hdr.assert_failed_with_zero_subsequent_writes();
    assert_no_terminal_frames(&fail_hdr.body_before_failure());

    // Fail on the tool-call arguments write: no finish_reason, usage, or [DONE] may follow.
    let mut fail_args = OneShotFailWriter::fail_once_on("Paris");
    handlers::handle_chat_completions(&mut fail_args, req.to_string().as_bytes(), &state);
    fail_args.assert_failed_with_zero_subsequent_writes();
    assert_no_terminal_frames(&fail_args.body_before_failure());

    // 2. Unclosed <tool_call> flushed by ToolCallStreamParser::finish_spanned() inside finish().
    let unclosed_state = mock_state("hi <tool_call>{\"name\":\"get_weather\"<|im_end|>");
    let unclosed_req = json!({
        "messages": [{"role": "user", "content": "weather"}],
        "tools": weather_tools(),
        "max_tokens": 128,
        "reasoning_effort": "off",
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut fail_unclosed = OneShotFailWriter::fail_once_on("<tool_call>");
    handlers::handle_chat_completions(
        &mut fail_unclosed,
        unclosed_req.to_string().as_bytes(),
        &unclosed_state,
    );
    fail_unclosed.assert_failed_with_zero_subsequent_writes();
    let body = fail_unclosed.body_before_failure();
    assert_no_terminal_frames(&body);
    let (frames, _) = parse_sse_json_frames(&body);
    let content: String = frames
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "hi ");
}

#[test]
fn error_frame_write_failure_emits_zero_subsequent_done_write() {
    // 1. Mid-stream backend failure calling write_sse_error_frame().
    let fail_state = failing_decode_state();
    let text_req = json!({
        "prompt": "hi",
        "max_tokens": 8,
        "stream": true,
        "ignore_eos": true
    });
    let mut err_out = OneShotFailWriter::fail_once_on("\"error\":{");
    handlers::handle_completions(&mut err_out, text_req.to_string().as_bytes(), &fail_state);
    err_out.assert_failed_with_zero_subsequent_writes();
    assert!(
        !err_out.body_before_failure().contains("[DONE]"),
        "must not emit [DONE] after failed error frame"
    );

    // 2. Required tool call missing at terminal step calling write_sse_error_frame().
    let plain_state = mock_state("plain answer<|im_end|>");
    let req = json!({
        "messages": [{"role": "user", "content": "weather"}],
        "tools": weather_tools(),
        "tool_choice": "required",
        "max_tokens": 32,
        "reasoning_effort": "off",
        "stream": true
    });
    let mut req_err_out = OneShotFailWriter::fail_once_on("\"error\":{");
    handlers::handle_chat_completions(&mut req_err_out, req.to_string().as_bytes(), &plain_state);
    req_err_out.assert_failed_with_zero_subsequent_writes();
    assert!(
        !req_err_out.body_before_failure().contains("[DONE]"),
        "must not emit [DONE] after failed required-tool error frame"
    );
}

#[test]
fn healthy_writer_control_emits_held_suffix_tool_event_finish_usage_and_done() {
    // 1. Held stop prefix control.
    let stop_state = mock_state("hello ST<|im_end|>");
    let text_req = json!({
        "prompt": "hi",
        "max_tokens": 32,
        "stop": ["STOP"],
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut text_out = OneShotFailWriter::healthy();
    handlers::handle_completions(&mut text_out, text_req.to_string().as_bytes(), &stop_state);
    let (text_frames, text_done) = parse_sse_json_frames(&text_out.body_before_failure());
    assert!(text_done, "healthy stop-prefix stream must end with [DONE]");
    let text_acc: String = text_frames
        .iter()
        .filter_map(|f| f["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text_acc, "hello ST");
    assert_eq!(
        text_frames[text_frames.len() - 2]["choices"][0]["finish_reason"],
        "stop"
    );
    assert!(
        text_frames
            .last()
            .unwrap()
            .get("usage")
            .and_then(|u| u["completion_tokens"].as_u64())
            .is_some_and(|n| n > 0),
        "healthy stop-prefix stream must emit usage frame"
    );

    // 2. Final tool event control (completed via held stop prefix release).
    let scripted_tool = concat!(
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=city>\nParis\n</parameter>\n",
        "</function>\n",
        "</tool_call><|im_end|>"
    );
    let tool_state = mock_state(scripted_tool);
    let tool_req = json!({
        "messages": [{"role": "user", "content": "weather"}],
        "tools": weather_tools(),
        "stop": ["</tool_call>STOP"],
        "max_tokens": 128,
        "reasoning_effort": "off",
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut tool_out = OneShotFailWriter::healthy();
    handlers::handle_chat_completions(&mut tool_out, tool_req.to_string().as_bytes(), &tool_state);
    let (tool_frames, tool_done) = parse_sse_json_frames(&tool_out.body_before_failure());
    assert!(tool_done, "healthy tool stream must end with [DONE]");
    let mut tc_name = String::new();
    let mut tc_args = String::new();
    for f in &tool_frames {
        if let Some(arr) = f["choices"][0]["delta"]["tool_calls"].as_array() {
            for tc in arr {
                if let Some(name) = tc["function"]["name"].as_str() {
                    tc_name.push_str(name);
                }
                if let Some(args) = tc["function"]["arguments"].as_str() {
                    tc_args.push_str(args);
                }
            }
        }
    }
    assert_eq!(tc_name, "get_weather");
    let parsed_args: Value = serde_json::from_str(&tc_args).expect("valid tool args json");
    assert_eq!(parsed_args["city"], "Paris");
    assert_eq!(
        tool_frames[tool_frames.len() - 2]["choices"][0]["finish_reason"],
        "tool_calls"
    );
    assert!(
        tool_frames
            .last()
            .unwrap()
            .get("usage")
            .and_then(|u| u["completion_tokens"].as_u64())
            .is_some_and(|n| n > 0),
        "healthy tool stream must emit usage frame"
    );

    // 3. Healthy error-frame control emits error frame followed by [DONE].
    let fail_state = failing_decode_state();
    let err_req = json!({
        "prompt": "hi",
        "max_tokens": 8,
        "stream": true,
        "ignore_eos": true
    });
    let mut err_out = OneShotFailWriter::healthy();
    handlers::handle_completions(&mut err_out, err_req.to_string().as_bytes(), &fail_state);
    let (err_frames, err_done) = parse_sse_json_frames(&err_out.body_before_failure());
    assert!(err_done, "healthy error stream must end with [DONE]");
    assert!(
        err_frames.iter().any(|f| f.get("error").is_some()),
        "healthy error stream must emit error frame"
    );
}
