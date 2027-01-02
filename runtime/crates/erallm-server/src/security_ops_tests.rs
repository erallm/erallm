//! Live-socket HTTP security & operational tests: API key auth (`Bearer` + `x-api-key`),
//! CORS origin allowlisting, `Host` DNS-rebinding rejection, HTTP header limits (414/431),
//! graceful shutdown draining, and bounded active connection load shedding (503).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use erallm_runtime::{
    GenerationDriver, MemoryStats, MockStepDevice, ModelConfig, Result, StepDevice, StepMode,
    StepOutput,
};
use erallm_tokenizer::synthetic_byte_tokenizer;
use serde_json::{json, Value};

use crate::http::{
    MAX_HEADER_COUNT, MAX_HEADER_LINE_BYTES, MAX_REQUEST_LINE_BYTES, MAX_TOTAL_HEADER_BYTES,
};
use crate::security::{constant_time_eq, extract_host_portion};
use crate::{handle_connection_with_timeouts, serve_listener_with_shutdown, ServerState};

fn make_state(name: &str, scripted_text: &str) -> ServerState {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let eos = tok.default_eos_ids();
    let scripted = tok.encode(scripted_text, true);
    let dev = MockStepDevice::new(name, ModelConfig::qwen4_35b(), eos, scripted);
    ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok)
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
    let resp = raw_roundtrip(addr, raw_req);
    h.join().unwrap();
    resp
}

fn raw_roundtrip(addr: SocketAddr, raw_req: &str) -> (u16, String, String) {
    let mut c = TcpStream::connect(addr).expect("connect loopback");
    let _ = c.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = c.write_all(raw_req.as_bytes());
    let _ = c.flush();
    let mut raw = Vec::new();
    let _ = c.read_to_end(&mut raw);
    let text = String::from_utf8(raw).expect("utf8 http response");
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

fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    for line in headers.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case(name) {
                return Some(v.trim());
            }
        }
    }
    None
}

#[test]
fn api_key_auth_supports_bearer_and_x_api_key_and_exempts_health_and_options() {
    let state = make_state("auth-mock", "ok<|im_end|>")
        .with_api_keys(vec!["sk-primary-123".into(), "sk-backup-456".into()]);

    // Missing key -> 401 with WWW-Authenticate: Bearer and exact OpenAI envelope.
    let (st, hdr, body) =
        send_raw_once(&state, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 401);
    assert_eq!(header_value(&hdr, "www-authenticate"), Some("Bearer"));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["message"], "Invalid or missing API key.");
    assert_eq!(v["error"]["type"], "authentication_error");
    assert!(v["error"]["param"].is_null());
    assert_eq!(v["error"]["code"], "invalid_api_key");

    // Wrong key -> 401.
    let (st, _, _) = send_raw_once(
        &state,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-wrong\r\n\r\n",
    );
    assert_eq!(st, 401);
    let (st, _, _) = send_raw_once(
        &state,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-wrong\r\n\r\n",
    );
    assert_eq!(st, 401);

    // Valid Bearer (including case-insensitive scheme) and x-api-key -> 200.
    let (st, _, _) = send_raw_once(
        &state,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: bearer sk-primary-123\r\n\r\n",
    );
    assert_eq!(st, 200);
    let (st, _, _) = send_raw_once(
        &state,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-API-Key: sk-backup-456\r\n\r\n",
    );
    assert_eq!(st, 200);

    // Exempt routes: GET /health, GET /v1/health, and OPTIONS *.
    for req in [
        "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
    ] {
        let (st, hdr, _) = send_raw_once(&state, req);
        assert!(st == 200 || st == 204, "expected exempt 200/204, got {st}");
        if req.starts_with("OPTIONS") {
            let allow_hdrs = header_value(&hdr, "access-control-allow-headers").unwrap_or("");
            assert!(
                allow_hdrs.contains("x-api-key"),
                "ACAH must include x-api-key: {allow_hdrs}"
            );
        }
    }
}

#[test]
fn cors_origins_allowlist_echoes_matched_origin_omits_disallowed_and_rejects_preflight_403() {
    let state = make_state("cors-mock", "ok<|im_end|>").with_cors_origins(vec![
        "http://localhost:3000/".into(),
        "https://app.example.com".into(),
    ]);

    // 1. Allowed Origin on GET -> echoes Origin + Vary: Origin.
    let (st, hdr, _) = send_raw_once(
        &state,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(
        header_value(&hdr, "access-control-allow-origin"),
        Some("http://localhost:3000")
    );
    assert_eq!(header_value(&hdr, "vary"), Some("Origin"));

    // 2. Allowed Origin on OPTIONS preflight -> 204 + echoed Origin + Vary + x-api-key.
    let (st, hdr, _) = send_raw_once(
        &state,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.example.com\r\n\r\n",
    );
    assert_eq!(st, 204);
    assert_eq!(
        header_value(&hdr, "access-control-allow-origin"),
        Some("https://app.example.com")
    );
    assert_eq!(header_value(&hdr, "vary"), Some("Origin"));
    assert!(header_value(&hdr, "access-control-allow-headers")
        .unwrap()
        .contains("x-api-key"));

    // 3. Disallowed Origin on GET -> omits ACAO, keeps Vary: Origin.
    let (st, hdr, _) = send_raw_once(
        &state,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert!(header_value(&hdr, "access-control-allow-origin").is_none());
    assert_eq!(header_value(&hdr, "vary"), Some("Origin"));

    // 4. Disallowed Origin on OPTIONS preflight -> 403 Forbidden, omits ACAO.
    let (st, hdr, body) = send_raw_once(
        &state,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n\r\n",
    );
    assert_eq!(st, 403);
    assert!(header_value(&hdr, "access-control-allow-origin").is_none());
    assert_eq!(header_value(&hdr, "vary"), Some("Origin"));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], "cors_origin_denied");

    // 5. Default (empty cors_origins) keeps wildcard `*` and includes x-api-key.
    let default_state = make_state("cors-default", "ok<|im_end|>");
    let (st, hdr, _) = send_raw_once(
        &default_state,
        "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://any.example\r\n\r\n",
    );
    assert_eq!(st, 204);
    assert_eq!(header_value(&hdr, "access-control-allow-origin"), Some("*"));
    assert!(header_value(&hdr, "access-control-allow-headers")
        .unwrap()
        .contains("x-api-key"));
}

#[test]
fn allowed_hosts_blocks_dns_rebinding_and_accepts_ports_and_ipv6() {
    let state = make_state("host-mock", "ok<|im_end|>").with_allowed_hosts(vec![
        "127.0.0.1".into(),
        "localhost".into(),
        "::1".into(),
    ]);

    for allowed in [
        "127.0.0.1:8080",
        "127.0.0.1",
        "LOCALHOST:9000",
        "[::1]:8080",
        "[::1]",
    ] {
        let req = format!("GET /health HTTP/1.1\r\nHost: {allowed}\r\n\r\n");
        let (st, _, _) = send_raw_once(&state, &req);
        assert_eq!(st, 200, "expected 200 for allowed Host: {allowed}");
    }

    for rejected in [
        "evil.com:8080",
        "localhost.evil.com:8080",
        "127.0.0.1.nip.io",
        "user@localhost:8080",
        "localhost:99999",
    ] {
        let req = format!("GET /health HTTP/1.1\r\nHost: {rejected}\r\n\r\n");
        let (st, _, body) = send_raw_once(&state, &req);
        assert_eq!(st, 403, "expected 403 for Host: {rejected}, got {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "forbidden_host");
    }

    // Missing Host header is also rejected with 403 when allowlist is active.
    let (st, _, _) = send_raw_once(&state, "GET /health HTTP/1.1\r\n\r\n");
    assert_eq!(st, 403);
}

#[test]
fn http_header_bounds_reject_oversized_request_line_header_line_count_and_total() {
    let state = make_state("limits-mock", "ok<|im_end|>");

    // 1. Oversized request line (> MAX_REQUEST_LINE_BYTES) -> 414 URI Too Long.
    let long_path = "a".repeat(MAX_REQUEST_LINE_BYTES);
    let req_414 = format!("GET /{long_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let (st, _, _) = send_raw_once(&state, &req_414);
    assert_eq!(st, 414);

    // 2. Oversized single header line (> MAX_HEADER_LINE_BYTES) -> 431.
    let big_val = "x".repeat(MAX_HEADER_LINE_BYTES);
    let req_line_431 =
        format!("GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: {big_val}\r\n\r\n");
    let (st, _, _) = send_raw_once(&state, &req_line_431);
    assert_eq!(st, 431);

    // 3. Too many headers (> MAX_HEADER_COUNT) -> 431.
    let mut req_cnt_431 = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    for i in 0..MAX_HEADER_COUNT {
        req_cnt_431.push_str(&format!("X-H-{i}: v\r\n"));
    }
    req_cnt_431.push_str("\r\n");
    let (st, _, _) = send_raw_once(&state, &req_cnt_431);
    assert_eq!(st, 431);

    // 4. Total header bytes (> MAX_TOTAL_HEADER_BYTES) using valid individual lines -> 431.
    let chunk_val = "z".repeat(12_000);
    let mut req_tot_431 = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    let needed = (MAX_TOTAL_HEADER_BYTES / chunk_val.len()) + 1;
    for i in 0..needed {
        req_tot_431.push_str(&format!("X-Chunk-{i}: {chunk_val}\r\n"));
    }
    req_tot_431.push_str("\r\n");
    let (st, _, _) = send_raw_once(&state, &req_tot_431);
    assert_eq!(st, 431);
}

struct BarrierStepDevice {
    cfg: ModelConfig,
    tok: u32,
    entered: Arc<Barrier>,
    release: Arc<Barrier>,
}

impl StepDevice for BarrierStepDevice {
    fn backend_id(&self) -> &str {
        "barrier"
    }
    fn served_name(&self) -> &str {
        "barrier-model"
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
    fn prefill_step(&mut self, _: &[u32], _: StepMode) -> Result<StepOutput> {
        self.entered.wait();
        self.release.wait();
        Ok(StepOutput::Tokens(vec![self.tok]))
    }
    fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
        Ok(StepOutput::Tokens(vec![]))
    }
}

#[test]
fn graceful_shutdown_drains_inflight_connection_and_stops_accepting_new_ones() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let tok_ok = tok.encode("K", true)[0];
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let dev = BarrierStepDevice {
        cfg: ModelConfig::qwen4_35b(),
        tok: tok_ok,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    };
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok);

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv_shutdown = Arc::clone(&shutdown);
    let srv_done = Arc::new(AtomicBool::new(false));
    let srv_done_flag = Arc::clone(&srv_done);

    let srv_handle = std::thread::spawn(move || {
        serve_listener_with_shutdown(listener, state, srv_shutdown, Duration::from_secs(5))
            .expect("serve_listener_with_shutdown");
        srv_done_flag.store(true, Ordering::Release);
    });

    // Launch an in-flight completion that blocks inside `prefill_step`.
    let body = json!({"prompt": "hi", "max_tokens": 1}).to_string();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let client_handle = std::thread::spawn(move || raw_roundtrip(addr, &req));

    // Wait until the handler is actively inside generation, then trigger graceful shutdown.
    entered.wait();
    shutdown.store(true, Ordering::Release);
    std::thread::sleep(Duration::from_millis(80));
    assert!(
        !srv_done.load(Ordering::Acquire),
        "server must stay alive while draining an in-flight connection"
    );

    // Release the in-flight request and confirm BOTH the client response AND clean drain exit.
    release.wait();
    let (st, _, resp_body) = client_handle.join().unwrap();
    assert_eq!(
        st, 200,
        "in-flight request must finish cleanly: {resp_body}"
    );
    let v: Value = serde_json::from_str(&resp_body).unwrap();
    assert_eq!(v["choices"][0]["text"], "K");

    let t0 = Instant::now();
    srv_handle.join().unwrap();
    assert!(srv_done.load(Ordering::Acquire));
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn concurrent_connection_cap_returns_503_when_saturated() {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let tok_ok = tok.encode("K", true)[0];
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let dev = BarrierStepDevice {
        cfg: ModelConfig::qwen4_35b(),
        tok: tok_ok,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    };
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok)
        .with_max_concurrent_conns(1);

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv_shutdown = Arc::clone(&shutdown);
    let srv_handle = std::thread::spawn(move || {
        serve_listener_with_shutdown(listener, state, srv_shutdown, Duration::from_secs(5))
            .expect("serve_listener_with_shutdown");
    });

    let body = json!({"prompt": "hi", "max_tokens": 1}).to_string();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let first = std::thread::spawn(move || raw_roundtrip(addr, &req));
    entered.wait();

    // Second concurrent connection exceeds max_concurrent_conns=1 -> HTTP 503 immediately.
    let (st2, hdr2, body2) = raw_roundtrip(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st2, 503, "expected 503 when saturated, got {body2}");
    assert_eq!(header_value(&hdr2, "retry-after"), Some("1"));
    let v2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(v2["error"]["code"], "server_overloaded");

    release.wait();
    assert_eq!(first.join().unwrap().0, 200);
    shutdown.store(true, Ordering::Release);
    srv_handle.join().unwrap();
}

#[test]
fn constant_time_eq_and_host_parser_edge_cases() {
    assert!(constant_time_eq(b"secret", b"secret"));
    assert!(!constant_time_eq(b"secret", b"secreT"));
    assert!(!constant_time_eq(b"sec", b"secret"));
    assert!(!constant_time_eq(b"secret-extra", b"secret"));

    assert_eq!(
        extract_host_portion("LocalHost:8080").as_deref(),
        Some("localhost")
    );
    assert_eq!(extract_host_portion("[::1]:8080").as_deref(), Some("::1"));
    assert_eq!(extract_host_portion("[::1]").as_deref(), Some("::1"));
    assert!(extract_host_portion("").is_none());
    assert!(extract_host_portion("host:abc").is_none());
    assert!(extract_host_portion("a:b:c").is_none());
}

#[test]
fn auth_and_host_reject_before_100_continue_and_absolute_read_deadline_fires() {
    let state = make_state("auth-test", "ok")
        .with_api_keys(vec!["top-secret".into()])
        .with_allowed_hosts(vec!["127.0.0.1".into(), "localhost".into()]);

    // 1. Unauthenticated request with Expect: 100-continue and huge Content-Length gets 401
    // immediately without receiving 100 Continue or uploading the body.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = state.clone();
    let h1 = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        handle_connection_with_timeouts(
            stream,
            &st,
            Duration::from_millis(500),
            Duration::from_secs(2),
        );
    });
    let mut c1 = TcpStream::connect(addr).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    c1.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nContent-Length: 1048576\r\n\r\n",
    )
    .unwrap();
    let mut resp1 = String::new();
    c1.read_to_string(&mut resp1).unwrap();
    assert!(
        resp1.starts_with("HTTP/1.1 401 "),
        "expected immediate 401 without 100 Continue, got: {resp1}"
    );
    assert!(!resp1.contains("100 Continue"), "{resp1}");
    h1.join().unwrap();

    // 2. Disallowed Host with Expect: 100-continue gets 403 immediately without 100 Continue.
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let st2 = state.clone();
    let h2 = std::thread::spawn(move || {
        let (stream, _) = listener2.accept().unwrap();
        handle_connection_with_timeouts(
            stream,
            &st2,
            Duration::from_millis(500),
            Duration::from_secs(2),
        );
    });
    let mut c2 = TcpStream::connect(addr2).unwrap();
    c2.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    c2.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nAuthorization: Bearer top-secret\r\nExpect: 100-continue\r\nContent-Length: 1048576\r\n\r\n",
    )
    .unwrap();
    let mut resp2 = String::new();
    c2.read_to_string(&mut resp2).unwrap();
    assert!(
        resp2.starts_with("HTTP/1.1 403 "),
        "expected immediate 403 without 100 Continue, got: {resp2}"
    );
    assert!(!resp2.contains("100 Continue"), "{resp2}");
    h2.join().unwrap();

    // 3. Slow trickle body upload exceeds absolute read deadline (even though individual
    // writes arrive faster than read_timeout) and terminates with HTTP 408.
    let listener3 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr3 = listener3.local_addr().unwrap();
    let h3 = std::thread::spawn(move || {
        let (stream, _) = listener3.accept().unwrap();
        handle_connection_with_timeouts(
            stream,
            &state,
            Duration::from_millis(250),
            Duration::from_secs(2),
        );
    });
    let mut c3 = TcpStream::connect(addr3).unwrap();
    let mut r3 = c3.try_clone().unwrap();
    r3.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let reader3 = std::thread::spawn(move || {
        let mut resp = String::new();
        let _ = r3.read_to_string(&mut resp);
        resp
    });
    c3.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer top-secret\r\nContent-Length: 100\r\n\r\n",
    )
    .unwrap();
    for _ in 0..8 {
        if c3.write_all(b"a").is_err() {
            break;
        }
        std::thread::sleep(Duration::from_millis(55));
    }
    let resp3 = reader3.join().unwrap();
    assert!(
        resp3.starts_with("HTTP/1.1 408 "),
        "expected 408 Request Timeout on slow trickle upload, got: {resp3}"
    );
    h3.join().unwrap();
}

#[test]
fn incremental_body_read_bounds_preallocation_and_rejects_truncated_bodies() {
    // 1. Direct incremental reader check: declaring 64 MiB on a 3-byte EOF stream fails with 400
    // without reserving more than the 64 KiB initial cap.
    let mut cur = std::io::Cursor::new(b"abc".as_slice());
    let mut out = Vec::new();
    let err = crate::http::read_exact_incremental(&mut cur, &mut out, 64 * 1024 * 1024, "test")
        .expect_err("truncated 64 MiB body must fail");
    assert_eq!(err.status, 400);
    assert!(
        out.capacity() <= 64 * 1024,
        "must not pre-allocate full declared length, cap={}",
        out.capacity()
    );

    // 2. Live socket with huge Content-Length or chunk size + immediate FIN -> HTTP 400 quickly.
    let state = make_state("dos-mock", "ok<|im_end|>");
    for raw in [
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 67108864\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n3ffffff\r\n",
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        let h = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let t = Duration::from_secs(2);
            handle_connection_with_timeouts(stream, &st, t, t);
        });
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        c.write_all(raw.as_bytes()).unwrap();
        c.shutdown(std::net::Shutdown::Write).unwrap();
        let mut resp = String::new();
        let _ = c.read_to_string(&mut resp);
        assert!(
            resp.starts_with("HTTP/1.1 400 "),
            "expected 400 on truncated 64 MiB claim, got: {resp}"
        );
        h.join().unwrap();
    }
}

#[test]
fn http_framing_rejects_malformed_headers_te_cl_and_chunk_delimiters() {
    let state = make_state("framing-mock", "ok<|im_end|>");
    let send_with_fin = |raw: &str| -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        let h = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let t = Duration::from_secs(2);
            handle_connection_with_timeouts(stream, &st, t, t);
        });
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        c.write_all(raw.as_bytes()).unwrap();
        c.shutdown(std::net::Shutdown::Write).unwrap();
        let mut resp = String::new();
        let _ = c.read_to_string(&mut resp);
        h.join().unwrap();
        resp.lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("invalid HTTP response: {resp:?}"))
    };

    for bad in [
        // Premature EOF before terminating blank line.
        "GET /health HTTP/1.1\r\nHost: localhost\r\n",
        // Simultaneous Transfer-Encoding + Content-Length.
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        // Non-chunked / substring / duplicate Transfer-Encoding.
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: not-chunked\r\n\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        // Signed Content-Length.
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +2\r\n\r\n{}",
        // Signed or leading-whitespace chunk size (RFC 9112 requires 1*HEXDIG).
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n+2\r\n{}\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n 2\r\n{}\r\n0\r\n\r\n",
        // Bare-LF chunk size line (expected CRLF).
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\n{}\r\n0\r\n\r\n",
        // Bad chunk delimiter (not CRLF).
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n",
        // Unterminated chunked trailer (missing final CRLF).
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n",
    ] {
        assert_eq!(send_with_fin(bad), 400, "expected 400 for {bad:?}");
    }

    // Valid chunked request with CRLF delimiters succeeds.
    let body = json!({"prompt": "hi", "max_tokens": 1}).to_string();
    let valid_chunked = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: Chunked\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
        body.len()
    );
    assert_eq!(send_with_fin(&valid_chunked), 200);
}

#[test]
fn bind_tcp_listener_accepts_ipv4_and_bracketed_or_bare_ipv6() {
    let v4 = crate::bind_tcp_listener("127.0.0.1", 0).expect("bind ipv4 loopback");
    assert!(v4.local_addr().unwrap().ip().is_loopback());

    if TcpListener::bind(("::1", 0)).is_ok() {
        for host in ["::1", "[::1]", " [::1] "] {
            let l = crate::bind_tcp_listener(host, 0)
                .unwrap_or_else(|e| panic!("bind {host:?} failed: {e}"));
            let ip = l.local_addr().unwrap().ip();
            assert!(ip.is_ipv6() && ip.is_loopback(), "unexpected ip {ip}");
        }
    }
}

#[test]
fn x_request_id_echoes_valid_generates_on_missing_or_unsafe_and_covers_sse_and_errors() {
    let state = make_state("reqid-mock", "ok<|im_end|>");

    // 1. Missing X-Request-Id -> generated `req_<24_lowercase_hex>` + CORS expose header.
    let (st, hdr, _) = send_raw_once(&state, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    let gen_id = header_value(&hdr, "x-request-id").expect("generated x-request-id");
    let hex = gen_id.strip_prefix("req_").expect("req_ prefix");
    assert_eq!(hex.len(), 24, "unexpected generated id: {gen_id}");
    assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(
        header_value(&hdr, "access-control-expose-headers"),
        Some("X-Request-Id")
    );

    // 2. Valid client X-Request-Id echoed verbatim on JSON, SSE, preflight, and 404.
    let (st, hdr, _) = send_raw_once(
        &state,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: trace-abc_123.9\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(header_value(&hdr, "x-request-id"), Some("trace-abc_123.9"));

    let (st, hdr, _) = send_raw_once(
        &state,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: pre-1\r\n\r\n",
    );
    assert_eq!(st, 204);
    assert_eq!(header_value(&hdr, "x-request-id"), Some("pre-1"));
    assert!(header_value(&hdr, "access-control-allow-headers")
        .unwrap_or("")
        .contains("X-Request-Id"));

    let sse_body = json!({"prompt": "hi", "max_tokens": 1, "stream": true}).to_string();
    let sse_req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: sse-42\r\nContent-Length: {}\r\n\r\n{sse_body}",
        sse_body.len()
    );
    let (st, hdr, _) = send_raw_once(&state, &sse_req);
    assert_eq!(st, 200);
    assert_eq!(header_value(&hdr, "x-request-id"), Some("sse-42"));

    // 3. Unsafe / overlong client X-Request-Id replaced with a fresh generated ID.
    let overlong = "a".repeat(crate::security::MAX_REQUEST_ID_BYTES + 1);
    for bad in ["bad id with spaces", overlong.as_str()] {
        let req = format!("GET /nope HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: {bad}\r\n\r\n");
        let (st, hdr, _) = send_raw_once(&state, &req);
        assert_eq!(st, 404);
        let id = header_value(&hdr, "x-request-id").expect("fallback x-request-id");
        assert!(id.starts_with("req_"), "expected regenerated id, got {id}");
    }
}

#[test]
fn configurable_max_body_bytes_rejects_content_length_and_chunked_with_413() {
    let state = make_state("bodycap-mock", "ok<|im_end|>").with_max_body_bytes(64);
    assert_eq!(state.max_body_bytes(), 64);

    // Content-Length > 64 -> 413 Payload Too Large with X-Request-Id.
    let big = "x".repeat(65);
    let req_cl = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{big}",
        big.len()
    );
    let (st, hdr, body) = send_raw_once(&state, &req_cl);
    assert_eq!(st, 413);
    assert!(header_value(&hdr, "x-request-id")
        .unwrap_or("")
        .starts_with("req_"));
    assert!(body.contains("64 byte limit"), "{body}");

    // Chunked body > 64 -> 413 Payload Too Large.
    let req_ch = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{big}\r\n0\r\n\r\n",
        big.len()
    );
    let (st, _, body) = send_raw_once(&state, &req_ch);
    assert_eq!(st, 413);
    assert!(body.contains("64 byte limit"), "{body}");

    // Content-Length <= 64 succeeds.
    let small = json!({"prompt": "hi", "max_tokens": 1}).to_string();
    assert!(small.len() <= 64);
    let req_ok = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{small}",
        small.len()
    );
    let (st, _, _) = send_raw_once(&state, &req_ok);
    assert_eq!(st, 200);
}

#[test]
fn blocking_accept_handles_sequential_requests_without_poll_delay_and_shuts_down_cleanly() {
    let state = make_state("accept-perf-mock", "ok");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv_shutdown = Arc::clone(&shutdown);
    let srv_handle = std::thread::spawn(move || {
        serve_listener_with_shutdown(listener, state, srv_shutdown, Duration::from_secs(2))
            .expect("serve_listener_with_shutdown");
    });

    // 20 sequential requests over fresh sockets; non-blocking 25ms polling takes >=500ms.
    let t0 = Instant::now();
    for _ in 0..20 {
        let (st, _, _) = raw_roundtrip(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(250),
        "20 sequential health checks took {elapsed:?}, expected blocking accept (<250ms)"
    );

    let t_sd = Instant::now();
    shutdown.store(true, Ordering::Release);
    srv_handle.join().unwrap();
    assert!(t_sd.elapsed() < Duration::from_secs(1));
    assert!(
        TcpStream::connect(addr).is_err(),
        "listener must be closed after shutdown"
    );
}
