//! OpenAI HTTP contract tests against a logits-producing mock Backend: seeding, `stream_options`,
//! `generation_config.json` defaults, `n`, batched prompts, `reasoning_effort`, the default
//! `max_tokens`, and the error envelope.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use erallm_runtime::{
    GenerationDefaults, GenerationDriver, MemoryStats, ModelConfig, Result, StepDevice, StepMode,
    StepOutput,
};
use erallm_tokenizer::{parse_chat_options, synthetic_byte_tokenizer};
use serde_json::{json, Value};

use crate::{handle_connection_with_timeouts, handlers, ServerState};

/// Token `a` scores 0.5 and `b..=z` score 0.0, so greedy picks `a` and sampling varies.
struct LogitsDevice {
    cfg: ModelConfig,
}

impl LogitsDevice {
    fn logits(&self) -> Vec<f32> {
        let mut l = vec![-100.0f32; self.cfg.vocab];
        for b in b'a'..=b'z' {
            l[usize::from(b)] = 0.0;
        }
        l[usize::from(b'a')] = 0.5;
        l
    }
    fn step(&self, mode: StepMode) -> Result<StepOutput> {
        match mode {
            StepMode::Greedy => Ok(StepOutput::Tokens(vec![u32::from(b'a')])),
            _ => Ok(StepOutput::Logits(self.logits())),
        }
    }
}

impl StepDevice for LogitsDevice {
    fn backend_id(&self) -> &str {
        "logits-mock"
    }
    fn served_name(&self) -> &str {
        "logits-mock"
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
    fn prefill_step(&mut self, _: &[u32], mode: StepMode) -> Result<StepOutput> {
        self.step(mode)
    }
    fn decode_step(&mut self, _: u32, mode: StepMode) -> Result<StepOutput> {
        self.step(mode)
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(MemoryStats::default())
    }
}

fn state() -> ServerState {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let dev = LogitsDevice {
        cfg: ModelConfig::qwen4_35b(),
    };
    ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok)
}

fn split(raw: &[u8]) -> (u16, String) {
    let text = String::from_utf8(raw.to_vec()).expect("utf8 response");
    let (hdr, body) = text.split_once("\r\n\r\n").expect("http separator");
    let status = hdr.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_string())
}

fn completions(state: &ServerState, body: &Value) -> (u16, String) {
    let mut buf = Vec::new();
    handlers::handle_completions(&mut buf, body.to_string().as_bytes(), state);
    split(&buf)
}

fn chat(state: &ServerState, body: &Value) -> (u16, String) {
    let mut buf = Vec::new();
    handlers::handle_chat_completions(&mut buf, body.to_string().as_bytes(), state);
    split(&buf)
}

fn text_of(body: &str) -> String {
    let v: Value = serde_json::from_str(body).expect("json body");
    v["choices"][0]["text"].as_str().expect("text").to_string()
}

#[test]
fn omitted_seed_draws_a_fresh_seed_per_request() {
    let st = state();
    let req = json!({"prompt": "hi", "temperature": 0.8, "max_tokens": 32, "ignore_eos": true});
    let (s1, b1) = completions(&st, &req);
    let (s2, b2) = completions(&st, &req);
    assert_eq!((s1, s2), (200, 200), "{b1} {b2}");
    assert_ne!(
        text_of(&b1),
        text_of(&b2),
        "unseeded T=0.8 outputs must differ"
    );

    let mut seeded = req;
    seeded["seed"] = json!(1234);
    assert_eq!(
        text_of(&completions(&st, &seeded).1),
        text_of(&completions(&st, &seeded).1),
        "an explicit seed is reproducible"
    );
    seeded["seed"] = json!("x");
    assert_eq!(completions(&st, &seeded).0, 400);
}

/// Split an SSE body into JSON frames, asserting it ends with exactly one `[DONE]`.
fn sse_frames(body: &str) -> Vec<Value> {
    let data: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"), "{body}");
    data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).expect("json frame"))
        .collect()
}

/// `include_usage`: every choice frame (finish frame included) has `"usage": null`, then one
/// `"choices": []` frame with the full usage, then `[DONE]`. Without it: no `usage` key at all.
fn assert_usage_sequence(body: &str, include_usage: bool, object: &str) {
    let frames = sse_frames(body);
    let (choice_frames, trailer) = if include_usage {
        let (last, rest) = frames.split_last().expect("usage frame");
        (rest, Some(last))
    } else {
        (&frames[..], None)
    };
    assert!(choice_frames.len() >= 2, "{body}");
    for f in choice_frames {
        assert_eq!(f["object"], object, "{f}");
        assert_eq!(f["choices"].as_array().map(Vec::len), Some(1), "{f}");
        if include_usage {
            assert!(f.get("usage").is_some_and(Value::is_null), "{f}");
        } else {
            assert!(f.get("usage").is_none(), "{f}");
        }
    }
    let fin = choice_frames.last().unwrap();
    assert!(!fin["choices"][0]["finish_reason"].is_null(), "{fin}");
    for f in &choice_frames[..choice_frames.len() - 1] {
        assert!(f["choices"][0]["finish_reason"].is_null(), "{f}");
    }
    if let Some(t) = trailer {
        for key in ["id", "object", "created", "model"] {
            assert_eq!(t[key], fin[key], "{key}: {t}");
        }
        assert_eq!(t["choices"], json!([]), "{t}");
        let u = &t["usage"];
        assert!(u["prompt_tokens"].as_u64().is_some_and(|n| n > 0), "{t}");
        assert_eq!(u["completion_tokens"], 4, "{t}");
        assert_eq!(
            u["total_tokens"].as_u64(),
            Some(u["prompt_tokens"].as_u64().unwrap() + 4),
            "{t}"
        );
    }
}

#[test]
fn usage_chunk_only_when_requested() {
    let st = state();
    let text_req = json!({"prompt": "hi", "max_tokens": 4, "stream": true, "ignore_eos": true});
    let chat_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4, "stream": true, "ignore_eos": true,
        "reasoning_effort": "off"
    });
    for (base, object, chat_ep) in [
        (text_req, "text_completion", false),
        (chat_req, "chat.completion.chunk", true),
    ] {
        let run = |req: &Value| {
            let (code, body) = if chat_ep {
                chat(&st, req)
            } else {
                completions(&st, req)
            };
            assert_eq!(code, 200, "{body}");
            body
        };
        assert_usage_sequence(&run(&base), false, object);
        let mut with = base.clone();
        with["stream_options"] = json!({"include_usage": true});
        assert_usage_sequence(&run(&with), true, object);
        with["stream_options"] = json!({"include_usage": false});
        assert_usage_sequence(&run(&with), false, object);
        with["stream_options"] = json!({});
        assert_usage_sequence(&run(&with), false, object);
    }
}

#[test]
fn omitted_sampling_fields_use_generation_config() {
    let req = json!({"prompt": "hi", "max_tokens": 32, "ignore_eos": true});
    // Built-in fallback without generation_config.json: greedy.
    let st = state();
    assert_eq!(text_of(&completions(&st, &req).1), "a".repeat(32));

    // generation_config.json temperature applies when the request omits it.
    let st = state().with_generation_defaults(
        GenerationDefaults::from_json(&json!({"temperature": 1.0, "top_p": 1.0})).unwrap(),
    );
    assert_ne!(
        text_of(&completions(&st, &req).1),
        text_of(&completions(&st, &req).1)
    );

    // ... and so does top_k (top_k = 1 is greedy even at T = 1).
    let st = state().with_generation_defaults(
        GenerationDefaults::from_json(&json!({"temperature": 1.0, "top_k": 1})).unwrap(),
    );
    assert_eq!(text_of(&completions(&st, &req).1), "a".repeat(32));

    // Request fields win over the defaults; request top_k / min_p are accepted.
    let mut explicit = req.clone();
    explicit["temperature"] = json!(0.0);
    assert_eq!(text_of(&completions(&st, &explicit).1), "a".repeat(32));
    let mut filt = req;
    filt["temperature"] = json!(1.0);
    filt["top_k"] = json!(-1);
    filt["min_p"] = json!(0.99);
    assert_eq!(text_of(&completions(&st, &filt).1), "a".repeat(32));
    filt["min_p"] = json!(1.5);
    assert_eq!(completions(&st, &filt).0, 400);
    filt["min_p"] = json!(0.0);
    filt["top_k"] = json!("3");
    assert_eq!(completions(&st, &filt).0, 400);
}

#[test]
fn n_above_one_and_batched_prompts_are_rejected() {
    let st = state();
    for n in [2, 8] {
        let (code, body) = completions(&st, &json!({"prompt": "hi", "n": n}));
        assert_eq!(code, 400, "{body}");
        assert!(body.contains("n="), "{body}");
        let (code, _) = chat(
            &st,
            &json!({"messages": [{"role": "user", "content": "hi"}], "n": n}),
        );
        assert_eq!(code, 400);
    }
    assert_eq!(completions(&st, &json!({"prompt": "hi", "n": 0})).0, 400);
    assert_eq!(
        completions(&st, &json!({"prompt": "hi", "n": 1, "max_tokens": 2})).0,
        200
    );
    for prompt in [json!(["a", "b"]), json!([[1, 2], [3]])] {
        let (code, body) = completions(&st, &json!({"prompt": prompt}));
        assert_eq!(code, 400, "{body}");
        assert!(body.contains("batched prompts"), "{body}");
    }
    assert_eq!(
        completions(&st, &json!({"prompt": ["a"], "max_tokens": 2})).0,
        200
    );
}

#[test]
fn reasoning_effort_accepts_openai_names() {
    for (given, mapped) in [
        ("medium", "high"),
        ("minimal", "low"),
        ("high", "high"),
        ("off", "off"),
    ] {
        let opts = parse_chat_options(&json!({"reasoning_effort": given})).unwrap();
        assert_eq!(opts.reasoning_effort.as_deref(), Some(mapped));
    }
    let st = state();
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for effort in ["medium", "minimal"] {
        let (code, body) = chat(
            &st,
            &json!({"messages": msgs, "reasoning_effort": effort, "max_tokens": 2}),
        );
        assert_eq!(code, 200, "{effort}: {body}");
    }
    let (code, _) = chat(
        &st,
        &json!({"messages": msgs, "reasoning_effort": "turbo", "max_tokens": 2}),
    );
    assert_eq!(code, 400);
}

#[test]
fn omitted_max_tokens_fills_the_remaining_context() {
    let prompt_len = state().tokenizer.encode("hello", true).len();
    let st = state().with_max_model_len(prompt_len + 7);
    let (code, body) = completions(&st, &json!({"prompt": "hello", "ignore_eos": true}));
    assert_eq!(code, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["usage"]["completion_tokens"], 7);
}

fn raw_request(state: &ServerState, req: &str) -> (u16, Value) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let srv_state = state.clone();
    let h = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let t = Duration::from_secs(2);
        handle_connection_with_timeouts(stream, &srv_state, t, t);
    });
    let mut c = TcpStream::connect(addr).unwrap();
    c.write_all(req.as_bytes()).unwrap();
    let mut resp = Vec::new();
    c.read_to_end(&mut resp).unwrap();
    h.join().unwrap();
    let (code, body) = split(&resp);
    (code, serde_json::from_str(&body).expect("json error body"))
}

#[test]
fn error_envelope_matches_openai() {
    let st = state();
    let (code, v) = raw_request(&st, "GET /v1/nope HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(code, 404);
    assert_eq!(v["error"]["type"], "not_found_error");
    assert!(v["error"].get("param").is_some_and(Value::is_null), "{v}");

    let (code, v) = raw_request(&st, "GET /v1/completions HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(code, 405);
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"].get("param").is_some_and(Value::is_null), "{v}");

    let (code, body) = completions(&st, &json!({"prompt": "hi", "temperature": 9}));
    assert_eq!(code, 400);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"].get("param").is_some_and(Value::is_null), "{v}");
}
