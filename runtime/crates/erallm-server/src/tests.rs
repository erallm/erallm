use super::*;
use crate::stop::StopFilter;
use erallm_runtime::{
    MemoryStats, MockStepDevice, ModelConfig, RuntimeError, SamplingParams, StepDevice, StepMode,
    StepOutput,
};
use erallm_tokenizer::synthetic_byte_tokenizer;
use serde_json::Value;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn http_roundtrip(addr: std::net::SocketAddr, req: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect loopback");
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (hdr, body) = resp.split_once("\r\n\r\n").expect("HTTP separator");
    let status: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body.to_string())
}

fn split_http_response(raw: &[u8]) -> (u16, String) {
    let text = String::from_utf8(raw.to_vec()).expect("utf8 http response");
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
    (status, body.to_string())
}

#[test]
fn stop_filter_holds_partial_prefixes_and_handles_utf8() {
    let mut sf = StopFilter::new(vec!["STOP".into(), "世界".into(), String::new()]);
    let (e1, s1) = sf.push("hi ST");
    assert_eq!(e1, "hi ");
    assert!(!s1);
    let (e2, s2) = sf.push("O");
    assert_eq!(e2, "");
    assert!(!s2);
    let (e3, s3) = sf.push("X 世");
    assert_eq!(e3, "STOX ");
    assert!(!s3);
    let (e4, s4) = sf.push("界tail");
    assert_eq!(e4, "");
    assert!(s4);
    assert_eq!(sf.finish(), "");

    let mut sf2 = StopFilter::new(vec!["END".into()]);
    assert_eq!(sf2.push("abc EN"), ("abc ".to_string(), false));
    assert_eq!(sf2.finish(), "EN");
}

struct FailingDecodeDevice {
    cfg: ModelConfig,
    tok: u32,
}

impl StepDevice for FailingDecodeDevice {
    fn backend_id(&self) -> &str {
        "failing"
    }
    fn served_name(&self) -> &str {
        "failing-model"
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

struct CountingStepDevice {
    cfg: ModelConfig,
    tok: u32,
    step_delay: Duration,
    prefills: Arc<AtomicUsize>,
    decodes: Arc<AtomicUsize>,
}

impl StepDevice for CountingStepDevice {
    fn backend_id(&self) -> &str {
        "counting"
    }
    fn served_name(&self) -> &str {
        "counting-model"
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
        self.prefills.fetch_add(1, Ordering::Relaxed);
        Ok(StepOutput::Tokens(vec![self.tok]))
    }
    fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
        if !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
        }
        self.decodes.fetch_add(1, Ordering::Relaxed);
        Ok(StepOutput::Tokens(vec![self.tok]))
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(MemoryStats::default())
    }
}

fn make_mock_state(name: &str, scripted_text: &str) -> ServerState {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let eos = tok.default_eos_ids();
    let scripted = tok.encode(scripted_text, true);
    let backend = Arc::new(GenerationDriver::new(Box::new(MockStepDevice::new(
        name,
        ModelConfig::qwen4_35b(),
        eos,
        scripted,
    ))));
    ServerState::new(backend, tok)
}

fn http_post_json(addr: std::net::SocketAddr, path: &str, body: &Value) -> (u16, String) {
    let s = body.to_string();
    http_roundtrip(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{s}",
            s.len()
        ),
    )
}

fn run_spec(state: &ServerState, spec: CompletionSpec) -> (u16, String) {
    let mut buf = Vec::new();
    CompletionRunner::execute(state, spec, &mut buf);
    split_http_response(&buf)
}

#[test]
fn completion_runner_socket_free_modes_and_validation() {
    let state = make_mock_state("runner-mock", "plan</think>Answer!<|im_end|>AFTER");

    // 1. Validation delegated to GenerateRequest::validate() -> HTTP 400 (no SSE headers written).
    let mut buf = Vec::new();
    handlers::handle_completions(
        &mut buf,
        json!({"prompt": "hi", "temperature": -0.5, "stream": true})
            .to_string()
            .as_bytes(),
        &state,
    );
    let (st, body) = split_http_response(&buf);
    assert_eq!(st, 400);
    assert!(body.contains("temperature"));

    // Out-of-vocabulary prompt token IDs in streaming mode must return HTTP 400 BEFORE SSE headers.
    let mut buf = Vec::new();
    handlers::handle_completions(
        &mut buf,
        json!({"prompt": [999_999_999u32], "stream": true})
            .to_string()
            .as_bytes(),
        &state,
    );
    let (st, body) = split_http_response(&buf);
    assert_eq!(st, 400);
    assert!(body.contains("vocab_size"), "{body}");

    let mut buf = Vec::new();
    handlers::handle_chat_completions(
        &mut buf,
        json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0})
            .to_string()
            .as_bytes(),
        &state,
    );
    let (st, body) = split_http_response(&buf);
    assert_eq!(st, 400);
    assert!(body.contains("top_p"));

    // 2. Socket-free text completion buffered + streaming with echo.
    let sampling = {
        let mut v = SamplingParams::default();
        v.max_tokens = 64;
        v
    };
    let (st, body) = run_spec(
        &state,
        CompletionSpec {
            req_id: "cmpl-1".into(),
            created: 1,
            kind: OutputKind::TextCompletion {
                echo_text: Some("PRE:".into()),
            },
            prompt_ids: state.tokenizer.encode("PRE:", true),
            sampling: sampling.clone(),
            stops: vec![],
            stream: false,
            include_usage: true,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
    );
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["text"], "PRE:plan</think>Answer!");

    let (st, body) = run_spec(
        &state,
        CompletionSpec {
            req_id: "cmpl-2".into(),
            created: 1,
            kind: OutputKind::TextCompletion {
                echo_text: Some("E:".into()),
            },
            prompt_ids: state.tokenizer.encode("E:", true),
            sampling: sampling.clone(),
            stops: vec!["!".into()],
            stream: true,
            include_usage: true,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
    );
    assert_eq!(st, 200);
    assert!(body.contains("E:"));
    assert!(body.contains("data: [DONE]\n\n"));

    // 3. Socket-free chat completion buffered.
    let (st, body) = run_spec(
        &state,
        CompletionSpec {
            req_id: "chat-1".into(),
            created: 1,
            kind: OutputKind::ChatCompletion {
                thinking_enabled: true,
            },
            prompt_ids: state.tokenizer.encode("Hi", true),
            sampling,
            stops: vec![],
            stream: false,
            include_usage: true,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
    );
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "plan");
    assert_eq!(v["choices"][0]["message"]["content"], "Answer!");
}

#[test]
fn completion_runner_sse_error_and_concurrent_handlers() {
    let state = make_mock_state("runner-mock", "plan</think>Answer!<|im_end|>AFTER");
    let fail_state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(FailingDecodeDevice {
            cfg: ModelConfig::qwen4_35b(),
            tok: state.tokenizer.encode("A", true)[0],
        }))),
        Arc::clone(&state.tokenizer),
    );
    let (st, body) = run_spec(
        &fail_state,
        CompletionSpec {
            req_id: "chat-err".into(),
            created: 1,
            kind: OutputKind::ChatCompletion {
                thinking_enabled: false,
            },
            prompt_ids: state.tokenizer.encode("Hi", true),
            sampling: {
                let mut v = SamplingParams::default();
                v.max_tokens = 4;
                v
            },
            stops: vec![],
            stream: true,
            include_usage: false,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
    );
    assert_eq!(st, 200);
    assert!(body.contains("simulated device timeout"));
    assert!(body.contains("data: [DONE]\n\n"));

    let threads: Vec<_> = (0..4)
        .map(|_| {
            let st_clone = state.clone();
            std::thread::spawn(move || {
                for _ in 0..4 {
                    let mut out = Vec::new();
                    handlers::handle_completions(
                        &mut out,
                        json!({"prompt": "hi", "max_tokens": 64})
                            .to_string()
                            .as_bytes(),
                        &st_clone,
                    );
                    let (code, b) = split_http_response(&out);
                    assert_eq!(code, 200);
                    let parsed: Value = serde_json::from_str(&b).unwrap();
                    assert_eq!(parsed["choices"][0]["text"], "plan</think>Answer!");
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn explicit_pre_prefill_and_mid_decode_cancellation() {
    use std::sync::atomic::AtomicBool;

    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let tok_a = tok.encode("A", true)[0];
    let prefills = Arc::new(AtomicUsize::new(0));
    let decodes = Arc::new(AtomicUsize::new(0));
    let state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(CountingStepDevice {
            cfg: ModelConfig::qwen4_35b(),
            tok: tok_a,
            step_delay: Duration::from_millis(4),
            prefills: Arc::clone(&prefills),
            decodes: Arc::clone(&decodes),
        }))),
        tok,
    );

    // 1. Pre-prefill cancellation skips prefill completely.
    let mut out = Vec::new();
    CompletionRunner::execute_with_cancel(
        &state,
        CompletionSpec {
            req_id: "cancel-pre".into(),
            created: 1,
            kind: OutputKind::TextCompletion { echo_text: None },
            prompt_ids: vec![tok_a],
            sampling: {
                let mut v = SamplingParams::default();
                v.max_tokens = 16;
                v
            },
            stops: vec![],
            stream: false,
            include_usage: false,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
        &mut out,
        &|| true,
    );
    assert_eq!(prefills.load(Ordering::Relaxed), 0);
    assert!(out.is_empty());

    // 2. Explicit mid-decode cancellation stops buffered generation early.
    let cancel_mid = Arc::new(AtomicBool::new(false));
    let cm_flip = Arc::clone(&cancel_mid);
    let flipper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        cm_flip.store(true, Ordering::Release);
    });
    let mut out_mid = Vec::new();
    CompletionRunner::execute_with_cancel(
        &state,
        CompletionSpec {
            req_id: "cancel-mid".into(),
            created: 1,
            kind: OutputKind::TextCompletion { echo_text: None },
            prompt_ids: vec![tok_a],
            sampling: {
                let mut v = SamplingParams::default();
                v.max_tokens = 500;
                v.ignore_eos = true;
                v
            },
            stops: vec![],
            stream: false,
            include_usage: false,
            tool_parsing: None,
            response_format: ResponseFormat::Text,
        },
        &mut out_mid,
        &|| cancel_mid.load(Ordering::Acquire),
    );
    flipper.join().unwrap();
    assert!(decodes.load(Ordering::Relaxed) < 150);
    assert!(out_mid.is_empty());
}

#[test]
fn half_close_pipelined_and_zero_write_timeout() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let tok_a = tok.encode("A", true)[0];
    let prefills = Arc::new(AtomicUsize::new(0));
    let decodes = Arc::new(AtomicUsize::new(0));
    let state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(CountingStepDevice {
            cfg: ModelConfig::qwen4_35b(),
            tok: tok_a,
            step_delay: Duration::from_millis(4),
            prefills: Arc::clone(&prefills),
            decodes,
        }))),
        tok,
    );

    // 1. Valid HTTP/1.1 client calling `shutdown(Shutdown::Write)` (half-close) + trailing bytes
    //    must still receive HTTP 200 (read EOF must NOT falsely cancel the response).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let srv_state = state.clone();
    let srv_h = std::thread::spawn(move || {
        for _ in 0..2 {
            let (stream, _) = listener.accept().unwrap();
            handle_connection_with_timeouts(
                stream,
                &srv_state,
                Duration::from_secs(2),
                Duration::from_secs(2),
            );
        }
    });
    let body = json!({"prompt": "hi", "max_tokens": 5, "ignore_eos": true}).to_string();
    for suffix in ["", "PIPELINED_TRAILING_BYTES"] {
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}{suffix}",
            body.len()
        );
        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        client.shutdown(Shutdown::Write).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        let (st, resp_body) = split_http_response(resp.as_bytes());
        assert_eq!(st, 200, "half-close must return 200, got: {resp_body}");
        let v: Value = serde_json::from_str(&resp_body).unwrap();
        assert_eq!(v["choices"][0]["text"], "AAAAA");
    }
    srv_h.join().unwrap();

    // 2. Zero write timeout fails fast with HTTP 500 BEFORE reading request or running generation.
    let before_pre = prefills.load(Ordering::Relaxed);
    let listener_z = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_z = listener_z.local_addr().unwrap();
    let srv_z = std::thread::spawn(move || {
        let (stream, _) = listener_z.accept().unwrap();
        handle_connection_with_timeouts(stream, &state, Duration::from_secs(2), Duration::ZERO);
    });
    let mut client_z = TcpStream::connect(addr_z).unwrap();
    let mut resp_z = String::new();
    client_z.read_to_string(&mut resp_z).unwrap();
    srv_z.join().unwrap();
    let (st, _) = split_http_response(resp_z.as_bytes());
    assert_eq!(st, 500);
    assert_eq!(prefills.load(Ordering::Relaxed), before_pre);
}

#[test]
fn stalled_sse_hits_write_timeout_with_bounded_wait_and_frees_lease() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let tok_a = tok.encode("A", true)[0];
    let sse_prefills = Arc::new(AtomicUsize::new(0));
    let sse_decodes = Arc::new(AtomicUsize::new(0));
    let sse_state = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(CountingStepDevice {
            cfg: ModelConfig::qwen4_35b(),
            tok: tok_a,
            step_delay: Duration::ZERO,
            prefills: Arc::clone(&sse_prefills),
            decodes: Arc::clone(&sse_decodes),
        }))),
        tok,
    );
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let st_bg = sse_state.clone();
    let srv_h = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        handle_connection_with_timeouts(
            stream,
            &st_bg,
            Duration::from_secs(2),
            Duration::from_millis(50),
        );
        let _ = done_tx.send(());
    });
    let sse_body =
        json!({"prompt": "hi", "max_tokens": 200_000, "stream": true, "ignore_eos": true})
            .to_string();
    let sse_req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{sse_body}",
        sse_body.len()
    );
    let t0 = Instant::now();
    let mut stalled_client = TcpStream::connect(addr).unwrap();
    stalled_client.write_all(sse_req.as_bytes()).unwrap();
    stalled_client.flush().unwrap();

    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("stalled SSE handler must cancel within write-timeout deadline");
    srv_h.join().unwrap();
    drop(stalled_client);
    assert!(t0.elapsed() < Duration::from_secs(3));
    assert!(
        sse_decodes.load(Ordering::Relaxed) < 200_000,
        "stalled SSE client should have timed out before exhausting 200k tokens"
    );

    // Prove the exclusive device lease is truly released via a bounded follow-up mutating worker
    // (a leaked lease fails on `recv_timeout` instead of hanging the test suite).
    let (next_tx, next_rx) = std::sync::mpsc::channel();
    let st_next = sse_state;
    let next_h = std::thread::spawn(move || {
        let mut next_out = Vec::new();
        handlers::handle_completions(
            &mut next_out,
            json!({"prompt": "hi", "max_tokens": 3, "ignore_eos": true})
                .to_string()
                .as_bytes(),
            &st_next,
        );
        let _ = next_tx.send(split_http_response(&next_out));
    });
    let (st, body) = next_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("follow-up request hung — device lease leaked");
    next_h.join().unwrap();
    assert_eq!(st, 200, "follow-up request failed: {body}");
    assert_eq!(sse_prefills.load(Ordering::Relaxed), 2);
}

fn verify_http_completions(addr: std::net::SocketAddr) {
    let (st, b) = http_roundtrip(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["status"], "ok");

    let (st, b) = http_roundtrip(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&b).unwrap()["data"][0]["id"],
        "qwen4-35b-mock"
    );

    let (st, b) = http_post_json(
        addr,
        "/v1/completions",
        &json!({"model": "qwen4-35b-mock", "prompt": "Say hi", "max_tokens": 128, "stop": "!"}),
    );
    assert_eq!(st, 200);
    let cv: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(
        cv["choices"][0]["text"],
        "internal chain</think>Hello world"
    );
    assert_eq!(cv["choices"][0]["finish_reason"], "stop");

    let (st, b) = http_post_json(
        addr,
        "/v1/completions",
        &json!({"model": "qwen4-35b-mock", "prompt": "Perf", "max_tokens": 128, "ignore_eos": true}),
    );
    assert_eq!(st, 200);
    let iv: Value = serde_json::from_str(&b).unwrap();
    assert!(iv["choices"][0]["text"].as_str().unwrap().ends_with("TAIL"));

    let (st, b) = http_post_json(
        addr,
        "/v1/completions",
        &json!({"model": "qwen4-35b-mock", "prompt": [72, 105], "max_tokens": 128, "stream": true}),
    );
    assert_eq!(st, 200);
    assert!(b.contains("data: [DONE]\n\n"));
    let mut streamed_text = String::new();
    for line in b.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line != "[DONE]" {
            let v: Value = serde_json::from_str(line).unwrap();
            if let Some(t) = v["choices"][0]["text"].as_str() {
                streamed_text.push_str(t);
            }
        }
    }
    assert_eq!(streamed_text, "internal chain</think>Hello world! 你好");
}

fn verify_http_chat_and_errors(addr: std::net::SocketAddr) {
    let (st, b) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-35b-mock",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 128,
            "extra_body": {"chat_template_kwargs": {"reasoning_effort": "high"}}
        }),
    );
    assert_eq!(st, 200);
    let ccv: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(
        ccv["choices"][0]["message"]["reasoning_content"],
        "internal chain"
    );
    assert_eq!(ccv["choices"][0]["message"]["content"], "Hello world! 你好");

    let (st, b) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-35b-mock",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 128,
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(st, 200);
    assert!(b.contains("data: [DONE]\n\n"));
    let (mut s_rc, mut s_ct, mut saw_usage) = (String::new(), String::new(), false);
    for line in b.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line != "[DONE]" {
            let v: Value = serde_json::from_str(line).unwrap();
            if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
                s_rc.push_str(r);
            }
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                s_ct.push_str(c);
            }
            if v["usage"]["total_tokens"].as_u64().is_some() {
                saw_usage = true;
            }
        }
    }
    assert_eq!(s_rc, "internal chain");
    assert_eq!(s_ct, "Hello world! 你好");
    assert!(saw_usage);

    let (st, b) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-35b-mock",
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}
        }),
    );
    assert_eq!(st, 400);
    assert!(b.contains("Conflicting thinking settings"));

    let (st, b) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-35b-mock",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 128,
            "reasoning_effort": "off"
        }),
    );
    assert_eq!(st, 200);
    let offv: Value = serde_json::from_str(&b).unwrap();
    assert!(offv["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
    assert_eq!(
        offv["choices"][0]["message"]["content"],
        "internal chain</think>Hello world! 你好"
    );

    let (st, _) = http_roundtrip(addr, "GET /v1/nope HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 404);
    let (st, _) = http_roundtrip(addr, "POST /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 405);
    let (st, _) = http_roundtrip(
        addr,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 204);
}

#[test]
fn openai_http_sse_0gpu_integration_with_mock_backend() {
    let srv_state = make_mock_state(
        "qwen4-35b-mock",
        "internal chain</think>Hello world! 你好<|im_end|>TAIL",
    );
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let srv_handle = std::thread::spawn(move || {
        for stream in listener.incoming().take(12).flatten() {
            handle_connection(stream, &srv_state);
        }
    });
    verify_http_completions(addr);
    verify_http_chat_and_errors(addr);
    srv_handle.join().unwrap();
}

#[test]
fn parse_ignore_eos_flags() {
    assert!(!parse_ignore_eos(&json!({})));
    assert!(parse_ignore_eos(&json!({"ignore_eos": true})));
    assert!(!parse_ignore_eos(
        &json!({"ignore_eos": false, "extra_body": {"ignore_eos": true}})
    ));
    assert!(parse_ignore_eos(
        &json!({"extra_body": {"ignore_eos": true}})
    ));
}
