use std::sync::Arc;

use erallm_runtime::{GenerationDriver, MockCounters, MockStepDevice, ModelConfig};
use erallm_tokenizer::synthetic_byte_tokenizer;
use serde_json::{json, Value};

use crate::{handlers, validate_json_schema_subset, ServerState};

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
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("valid sse json"))
        .collect()
}

fn mock_state_for_text(scripted_text: &str) -> (ServerState, Arc<MockCounters>) {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tok"));
    let scripted = tok.encode(scripted_text, true);
    let mock = MockStepDevice::new(
        "parity-mock",
        ModelConfig::qwen4_35b(),
        tok.default_eos_ids(),
        scripted,
    );
    let counters = mock.counters();
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok);
    (state, counters)
}

fn weather_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        }
    ])
}

#[test]
fn http_400_validation_gates_fire_before_sse_headers() {
    let (state, counters) = mock_state_for_text("ok<|im_end|>");

    let invalid_chat_bodies = [
        json!({"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0.0, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {"repetition_penalty": -1.0}, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 2.5, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 2.00000001, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": -2.5}),
        json!({"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": -2.00000001}),
        json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.00000001}),
        json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 21, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": false, "top_logprobs": 1}),
        json!({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 0}),
        json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": "yes"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": "bad"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{"function": {"name": "ok"}}], "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "ok", "description": 42}}], "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "bad<|im_end|>"}}], "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [], "tool_choice": "required"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": weather_tools(), "tool_choice": "bogus"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": weather_tools(), "tool_choice": {"type": "function", "function": {"name": "missing"}}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": weather_tools(), "tool_choice": "required", "response_format": {"type": "json_object"}, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": weather_tools(), "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "response_format": {"type": "json_object"}, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}, "stop": ["}"], "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "xml"}, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": ""}}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": "not-obj"}}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "required": ["x"]}, "strict": true}}, "stream": true}),
    ];

    for req in &invalid_chat_bodies {
        let mut out = Vec::new();
        handlers::handle_chat_completions(&mut out, req.to_string().as_bytes(), &state);
        let (st, hdr, body) = split_http(&out);
        assert_eq!(st, 400, "expected 400 for {req}, got {st}: {body}");
        assert!(
            !hdr.contains("text/event-stream"),
            "SSE headers must not be written before validation for {req}"
        );
    }

    for bad_cmpl in [
        json!({"prompt": "hi", "logprobs": 6, "stream": true}),
        json!({"prompt": "hi", "logprobs": -1}),
        json!({"prompt": "hi", "logprobs": "bad"}),
        json!({"prompt": "hi", "presence_penalty": 3.0}),
        json!({"prompt": "hi", "repetition_penalty": 0.0}),
    ] {
        let mut out = Vec::new();
        handlers::handle_completions(&mut out, bad_cmpl.to_string().as_bytes(), &state);
        let (st, hdr, body) = split_http(&out);
        assert_eq!(st, 400, "expected 400 for {bad_cmpl}, got {st}: {body}");
        assert!(!hdr.contains("text/event-stream"));
    }

    assert_eq!(counters.prefill_count(), 0);
}

#[test]
fn chat_tool_calls_buffered_streaming_tool_choice_none_and_length_precedence() {
    let scripted = concat!(
        "check city</think>",
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=city>\nTokyo\n</parameter>\n",
        "<parameter=days>\n3\n</parameter>\n",
        "</function>\n",
        "</tool_call><|im_end|>"
    );
    let (state, _) = mock_state_for_text(scripted);

    // 1. Buffered chat completion with tools.
    let mut out_buf = Vec::new();
    handlers::handle_chat_completions(
        &mut out_buf,
        json!({
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": weather_tools(),
            "max_tokens": 256
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st, _, body) = split_http(&out_buf);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"],
        "check city"
    );
    assert!(v["choices"][0]["message"]["content"].is_null());
    let tc = &v["choices"][0]["message"]["tool_calls"][0];
    let buffered_tc_id = tc["id"].as_str().unwrap();
    assert!(
        erallm_tokenizer::is_valid_tool_call_id(buffered_tc_id),
        "expected call_<24hex>, got {buffered_tc_id:?}"
    );
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    assert_eq!(tc["function"]["arguments"], r#"{"city":"Tokyo","days":3}"#);

    // 2. Streaming SSE (synthetic byte tokenizer splits 1 byte per token -> tests split tags).
    let mut out_sse = Vec::new();
    handlers::handle_chat_completions(
        &mut out_sse,
        json!({
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": weather_tools(),
            "stream": true,
            "max_tokens": 256
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st_s, _, body_s) = split_http(&out_sse);
    assert_eq!(st_s, 200);
    assert!(body_s.contains("data: [DONE]\n\n"));
    let frames = parse_sse_frames(&body_s);
    let mut rc_acc = String::new();
    let mut ct_acc = String::new();
    let mut tc_id = None::<String>;
    let mut tc_name = String::new();
    let mut tc_args = String::new();
    for f in &frames {
        let d = &f["choices"][0]["delta"];
        if let Some(r) = d.get("reasoning_content").and_then(Value::as_str) {
            rc_acc.push_str(r);
        }
        if let Some(c) = d.get("content").and_then(Value::as_str) {
            ct_acc.push_str(c);
        }
        if let Some(arr) = d.get("tool_calls").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    tc_id = Some(id.to_string());
                }
                if let Some(n) = item["function"].get("name").and_then(Value::as_str) {
                    tc_name.push_str(n);
                }
                if let Some(a) = item["function"].get("arguments").and_then(Value::as_str) {
                    tc_args.push_str(a);
                }
            }
        }
    }
    let streamed_tc_id = tc_id.expect("streamed tool call id");
    assert!(
        erallm_tokenizer::is_valid_tool_call_id(&streamed_tc_id),
        "expected call_<24hex>, got {streamed_tc_id:?}"
    );
    assert_ne!(streamed_tc_id, buffered_tc_id);
    assert_eq!(rc_acc, "check city");
    assert!(
        !ct_acc.contains("<tool_call>"),
        "tag leaked into content: {ct_acc:?}"
    );
    assert_eq!(tc_name, "get_weather");
    assert_eq!(tc_args, r#"{"city":"Tokyo","days":3}"#);
    assert_eq!(
        frames.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}

#[test]
fn chat_tool_choice_none_and_truncation_length_precedence() {
    let scripted = concat!(
        "check city</think>",
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=city>\nTokyo\n</parameter>\n",
        "<parameter=days>\n3\n</parameter>\n",
        "</function>\n",
        "</tool_call><|im_end|>"
    );
    let (state, _) = mock_state_for_text(scripted);

    // 1. tool_choice: "none" suppresses tool parsing completely.
    let mut out_none = Vec::new();
    handlers::handle_chat_completions(
        &mut out_none,
        json!({
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": weather_tools(),
            "tool_choice": "none",
            "max_tokens": 256
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (_, _, body_none) = split_http(&out_none);
    let v_none: Value = serde_json::from_str(&body_none).unwrap();
    assert_eq!(v_none["choices"][0]["finish_reason"], "stop");
    assert!(v_none["choices"][0]["message"].get("tool_calls").is_none());
    assert!(v_none["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("<tool_call>"));

    // 4. Truncation mid-<tool_call> flushes content and keeps finish_reason == "length".
    let mut out_len = Vec::new();
    handlers::handle_chat_completions(
        &mut out_len,
        json!({
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": weather_tools(),
            "stream": true,
            "max_tokens": 30
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (_, _, body_len) = split_http(&out_len);
    let frames_len = parse_sse_frames(&body_len);
    assert_eq!(
        frames_len.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
    let leaked_ct: String = frames_len
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(leaked_ct.contains("<tool_call>"));
}

#[test]
fn logprobs_chat_and_completions_buffered_and_streaming_and_greedy_zero_regression() {
    let (state, counters) = mock_state_for_text("plan</think>Hi!<|im_end|>");

    // 1. Default logprobs=false keeps StepMode::Greedy.
    let mut out_def = Vec::new();
    handlers::handle_chat_completions(
        &mut out_def,
        json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64})
            .to_string()
            .as_bytes(),
        &state,
    );
    let (st_def, _, _) = split_http(&out_def);
    assert_eq!(st_def, 200);
    assert!(counters.greedy_step_count() > 0);
    assert_eq!(counters.logits_step_count(), 0);

    // 2. Chat buffered logprobs: excludes reasoning ("plan</think>") and stop-trimmed ("!").
    let mut out_chat = Vec::new();
    handlers::handle_chat_completions(
        &mut out_chat,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["!"],
            "logprobs": true,
            "top_logprobs": 3,
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st_c, _, body_c) = split_http(&out_chat);
    assert_eq!(st_c, 200);
    let vc: Value = serde_json::from_str(&body_c).unwrap();
    assert_eq!(vc["choices"][0]["message"]["reasoning_content"], "plan");
    assert_eq!(vc["choices"][0]["message"]["content"], "Hi");
    let lp_arr = vc["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp_arr.len(), 2);
    assert_eq!(lp_arr[0]["token"], "H");
    assert_eq!(lp_arr[0]["bytes"], json!([72]));
    assert!(lp_arr[0]["logprob"].as_f64().unwrap() <= 0.0);
    assert_eq!(lp_arr[0]["top_logprobs"].as_array().unwrap().len(), 3);
    assert_eq!(lp_arr[1]["token"], "i");
    assert_eq!(lp_arr[1]["bytes"], json!([105]));

    // 3. Chat streaming logprobs excludes reasoning and stop token too.
    let mut out_csse = Vec::new();
    handlers::handle_chat_completions(
        &mut out_csse,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["!"],
            "logprobs": true,
            "top_logprobs": 2,
            "stream": true,
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (_, _, body_csse) = split_http(&out_csse);
    let mut stream_lp_tokens = Vec::new();
    for f in parse_sse_frames(&body_csse) {
        if let Some(arr) = f["choices"][0]["logprobs"]["content"].as_array() {
            for item in arr {
                stream_lp_tokens.push(item["token"].as_str().unwrap().to_string());
            }
        }
    }
    assert_eq!(stream_lp_tokens, vec!["H", "i"]);

    // 4. Completions buffered + streaming logprobs with echo text_offset.
    let (state_t, _) = mock_state_for_text("OK<|im_end|>");
    let mut out_t = Vec::new();
    handlers::handle_completions(
        &mut out_t,
        json!({"prompt": "PRE:", "echo": true, "logprobs": 2, "max_tokens": 16})
            .to_string()
            .as_bytes(),
        &state_t,
    );
    let (_, _, body_t) = split_http(&out_t);
    let vt: Value = serde_json::from_str(&body_t).unwrap();
    assert_eq!(vt["choices"][0]["text"], "PRE:OK");
    let tlp = &vt["choices"][0]["logprobs"];
    assert_eq!(tlp["tokens"], json!(["O", "K"]));
    assert_eq!(tlp["text_offset"], json!([4, 5]));
    assert_eq!(tlp["top_logprobs"][0].as_object().unwrap().len(), 2);

    let mut out_ts = Vec::new();
    handlers::handle_completions(
        &mut out_ts,
        json!({"prompt": "PRE:", "echo": true, "logprobs": 2, "stream": true, "max_tokens": 16})
            .to_string()
            .as_bytes(),
        &state_t,
    );
    let (_, _, body_ts) = split_http(&out_ts);
    let mut s_toks = Vec::new();
    let mut s_offs = Vec::new();
    for f in parse_sse_frames(&body_ts) {
        if let Some(arr) = f["choices"][0]["logprobs"]["tokens"].as_array() {
            for t in arr {
                s_toks.push(t.as_str().unwrap().to_string());
            }
            for o in f["choices"][0]["logprobs"]["text_offset"]
                .as_array()
                .unwrap()
            {
                s_offs.push(o.as_u64().unwrap());
            }
        }
    }
    assert_eq!(s_toks, vec!["O", "K"]);
    assert_eq!(s_offs, vec![4, 5]);
}

#[test]
fn response_format_json_object_and_schema_enforce_valid_json_and_validate_subset() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tok"));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let think_close_id = tok.token_to_id("</think>").unwrap();

    // Unconstrained logits favor invalid garbage byte 0x01 and 'x', while slightly favoring
    // closing punctuation/EOS among JSON-legal tokens so the constrained sampler finishes cleanly.
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 248_075;
    let mut row = vec![0.0f32; cfg.vocab];
    row[1] = 50.0; // control char 0x01 (must be masked out by JsonObjectConstrainedMask!)
    row[usize::from(b'x')] = 30.0; // invalid at root (must be masked out!)
    row[usize::from(b'{')] = 2.0;
    row[usize::from(b'"')] = 5.0;
    row[usize::from(b'}')] = 6.0;
    row[usize::from(b']')] = 6.0;
    row[eos_id as usize] = 8.0;
    row[think_close_id as usize] = 7.0;

    let mock = MockStepDevice::new("json-mock", cfg.clone(), vec![eos_id], vec![])
        .with_scripted_logits(vec![row.clone()])
        .with_repeating(true);
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok);

    // 1. json_object with thinking disabled.
    let mut out1 = Vec::new();
    handlers::handle_chat_completions(
        &mut out1,
        json!({
            "messages": [{"role": "user", "content": "json please"}],
            "enable_thinking": false,
            "response_format": {"type": "json_object"},
            "temperature": 0.5,
            "seed": 7,
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st1, _, body1) = split_http(&out1);
    assert_eq!(st1, 200);
    let v1: Value = serde_json::from_str(&body1).unwrap();
    let content1 = v1["choices"][0]["message"]["content"].as_str().unwrap();
    let parsed1: Value = serde_json::from_str(content1).expect("valid json object");
    assert!(parsed1.is_object(), "expected object, got {content1}");

    // 2. json_schema with thinking enabled (WaitingForThinkClose -> JsonObjectConstrainedMask).
    // Scripted logits emit thinking text ("x") then </think>, followed by adversarial logits
    // favoring 0x01 and 'x' which MUST be blocked once </think> closes.
    let mut think_row_x = vec![-10.0f32; cfg.vocab];
    think_row_x[usize::from(b'x')] = 20.0;
    let mut think_row_close = vec![-10.0f32; cfg.vocab];
    think_row_close[think_close_id as usize] = 20.0;
    let mut scripted_think = vec![think_row_x, think_row_close];
    for _ in 0..8 {
        scripted_think.push(row.clone());
    }
    let mock_think = MockStepDevice::new("json-think-mock", cfg, vec![eos_id], vec![])
        .with_scripted_logits(scripted_think);
    let state_think = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock_think))),
        Arc::clone(&state.tokenizer),
    );
    let mut out2 = Vec::new();
    handlers::handle_chat_completions(
        &mut out2,
        json!({
            "messages": [{"role": "user", "content": "structured"}],
            "enable_thinking": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "summary",
                    "description": "Short summary object",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    "strict": false
                }
            },
            "temperature": 0.0,
            "max_tokens": 64
        })
        .to_string()
        .as_bytes(),
        &state_think,
    );
    let (st2, _, body2) = split_http(&out2);
    assert_eq!(st2, 200);
    let v2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(v2["choices"][0]["message"]["reasoning_content"], "x");
    let content2 = v2["choices"][0]["message"]["content"].as_str().unwrap();
    let parsed2: Value = serde_json::from_str(content2).expect("valid json after </think>");
    assert!(parsed2.is_object(), "expected object, got {content2}");

    // 3. Subset schema validator unit checks.
    let schema = json!({
        "type": "object",
        "required": ["status", "count"],
        "additionalProperties": false,
        "properties": {
            "status": {"type": "string", "enum": ["ok", "err"]},
            "count": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}}
        }
    });
    let smap = schema.as_object().unwrap();
    assert!(
        validate_json_schema_subset(&json!({"status": "ok", "count": 2, "tags": ["a"]}), smap)
            .is_ok()
    );
    assert!(validate_json_schema_subset(&json!({"status": "ok"}), smap).is_err());
    assert!(validate_json_schema_subset(&json!({"status": "bad", "count": 1}), smap).is_err());
    assert!(
        validate_json_schema_subset(&json!({"status": "ok", "count": 1, "extra": true}), smap)
            .is_err()
    );
}

#[test]
fn http_penalties_via_top_level_and_extra_body_affect_generation() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tok"));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 248_075;
    let mut row = vec![-10.0f32; cfg.vocab];
    row[usize::from(b'A')] = 5.0;
    row[usize::from(b'B')] = 4.0;

    let mock = MockStepDevice::new("pen-mock", cfg, vec![eos_id], vec![])
        .with_scripted_logits(vec![row])
        .with_repeating(true);
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok);

    // 1. Presence penalty on /v1/completions forces A -> B on step 1.
    let mut out1 = Vec::new();
    handlers::handle_completions(
        &mut out1,
        json!({"prompt": "hi", "presence_penalty": 2.0, "max_tokens": 2})
            .to_string()
            .as_bytes(),
        &state,
    );
    let (st1, _, body1) = split_http(&out1);
    assert_eq!(st1, 200);
    let v1: Value = serde_json::from_str(&body1).unwrap();
    assert_eq!(v1["choices"][0]["text"], "AB");

    // 2. extra_body.repetition_penalty on /v1/chat/completions penalizes prompt token 'A' -> picks 'B' immediately.
    let mut out2 = Vec::new();
    handlers::handle_chat_completions(
        &mut out2,
        json!({
            "messages": [{"role": "user", "content": "A"}],
            "enable_thinking": false,
            "extra_body": {"repetition_penalty": 2.0},
            "max_tokens": 1
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st2, _, body2) = split_http(&out2);
    assert_eq!(st2, 200);
    let v2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(v2["choices"][0]["message"]["content"], "B");
}

#[test]
fn chat_tool_logprobs_alignment_and_named_choice_and_embedded_close_tag() {
    // 1. Buffered chat with tool call + logprobs excludes tool-markup tokens when content is null.
    let scripted = r#"<tool_call>{"name": "get_weather", "arguments": {"city": "a</tool_call>b"}}</tool_call><|im_end|>"#;
    let (state, _) = mock_state_for_text(scripted);
    let mut out_buf = Vec::new();
    handlers::handle_chat_completions(
        &mut out_buf,
        json!({
            "messages": [{"role": "user", "content": "w"}],
            "enable_thinking": false,
            "tools": weather_tools(),
            "logprobs": true,
            "top_logprobs": 2,
            "max_tokens": 128
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st, _, body) = split_http(&out_buf);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert!(v["choices"][0]["message"]["content"].is_null());
    assert_eq!(
        v["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    let tc = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "a</tool_call>b");

    // 2. Streaming chat with truncated unclosed <tool_call> preserves logprobs on flushed content.
    let mut out_sse = Vec::new();
    handlers::handle_chat_completions(
        &mut out_sse,
        json!({
            "messages": [{"role": "user", "content": "w"}],
            "enable_thinking": false,
            "tools": weather_tools(),
            "logprobs": true,
            "stream": true,
            "max_tokens": 15
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st_s, _, body_s) = split_http(&out_sse);
    assert_eq!(st_s, 200);
    let frames = parse_sse_frames(&body_s);
    let flushed_ct: String = frames
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
        .collect();
    let lp_count: usize = frames
        .iter()
        .filter_map(|f| f["choices"][0]["logprobs"]["content"].as_array())
        .map(Vec::len)
        .sum();
    assert_eq!(flushed_ct.len(), 15);
    assert_eq!(lp_count, 15);

    // 3. Named tool_choice rejects finalizing a different function and errors on normal stop with zero matching calls.
    let two_tools = json!([
        weather_tools()[0],
        {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
    ]);
    let mut out_named = Vec::new();
    handlers::handle_chat_completions(
        &mut out_named,
        json!({
            "messages": [{"role": "user", "content": "w"}],
            "enable_thinking": false,
            "tools": two_tools,
            "tool_choice": {"type": "function", "function": {"name": "search"}},
            "max_tokens": 128
        })
        .to_string()
        .as_bytes(),
        &state,
    );
    let (st_n, _, body_n) = split_http(&out_named);
    assert_eq!(
        st_n, 500,
        "named tool_choice with no matching call must fail: {body_n}"
    );
}

#[test]
fn completions_split_utf8_offsets_distinct_partial_byte_keys_and_json_fail_closed() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tok"));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 248_075;

    // Step 0: [0xC3] (top alt [0xC4]); Step 1: [0xA9] (completes 'é'); Step 2: 'X'; Step 3: EOS.
    let mut r0 = vec![-10.0f32; cfg.vocab];
    r0[0xC3] = 5.0;
    r0[0xC4] = 4.0;
    let mut r1 = vec![-10.0f32; cfg.vocab];
    r1[0xA9] = 5.0;
    r1[0xA8] = 4.0;
    let mut r2 = vec![-10.0f32; cfg.vocab];
    r2[usize::from(b'X')] = 5.0;
    let mut r3 = vec![-10.0f32; cfg.vocab];
    r3[eos_id as usize] = 5.0;

    let mock = MockStepDevice::new("utf8-mock", cfg.clone(), vec![eos_id], vec![])
        .with_scripted_logits(vec![r0, r1, r2, r3]);
    let state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock))),
        Arc::clone(&tok),
    );

    // Buffered & streaming must both produce text="éX", text_offset=[0, 0, 1], and 2 distinct keys.
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_completions(
            &mut out,
            json!({"prompt": "hi", "logprobs": 2, "stream": do_stream, "max_tokens": 8})
                .to_string()
                .as_bytes(),
            &state,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["text"], "éX");
            let lp = &v["choices"][0]["logprobs"];
            assert_eq!(lp["text_offset"], json!([0, 0, 1]));
            assert_eq!(lp["tokens"], json!(["bytes:\\xc3", "bytes:\\xa9", "X"]));
            let top0 = lp["top_logprobs"][0].as_object().unwrap();
            assert_eq!(top0.len(), 2);
            assert!(top0.contains_key("bytes:\\xc3") && top0.contains_key("bytes:\\xc4"));
        } else {
            let frames = parse_sse_frames(&body);
            let text: String = frames
                .iter()
                .filter_map(|f| f["choices"][0]["text"].as_str())
                .collect();
            let offs: Vec<u64> = frames
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["text_offset"].as_array())
                .flatten()
                .map(|x| x.as_u64().unwrap())
                .collect();
            assert_eq!(text, "éX");
            assert_eq!(offs, vec![0, 0, 1]);
        }
    }

    // JSON mode with ONLY EOS finite before closing fails closed (HTTP 500, never finish_reason=stop).
    let mut only_eos = vec![f32::NEG_INFINITY; cfg.vocab];
    only_eos[eos_id as usize] = 10.0;
    let mock_fail = MockStepDevice::new("fail-mock", cfg, vec![eos_id], vec![])
        .with_scripted_logits(vec![only_eos]);
    let state_fail = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_fail))), tok);
    let mut out_fail = Vec::new();
    handlers::handle_chat_completions(
        &mut out_fail,
        json!({
            "messages": [{"role": "user", "content": "j"}],
            "enable_thinking": false,
            "response_format": {"type": "json_object"},
            "max_tokens": 8
        })
        .to_string()
        .as_bytes(),
        &state_fail,
    );
    let (st_f, _, _) = split_http(&out_fail);
    assert_eq!(st_f, 500);
}
