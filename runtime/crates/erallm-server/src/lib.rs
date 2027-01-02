//! L2 OpenAI-compatible HTTP/SSE serving layer built on `Arc<GenerationDriver>` and
//! `erallm-tokenizer`. Never depends on `erallm-metal` or `erallm-cuda`.
#![forbid(unsafe_code)]

#[cfg(test)]
mod accept_tests;
#[cfg(test)]
mod api_parity_edge_tests;
#[cfg(test)]
mod api_parity_tests;
#[cfg(test)]
mod contract_tests;
pub mod handlers;
pub mod http;
pub mod response_format;
pub mod runner;
mod security;
#[cfg(test)]
mod security_ops_tests;
#[cfg(test)]
mod sse_final_write_tests;
pub mod stop;
mod stream_emitter;
#[cfg(test)]
mod tests;
mod wire;
#[cfg(test)]
mod wire_compliance_tests;

use std::io::{self, Read};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use erallm_runtime::{GenerationDefaults, GenerationDriver, Result};
use erallm_tokenizer::{BpeTokenizer, JsonVocabIndex};
use security::{CorsHeaders, SecurityConfig};
use serde_json::json;

pub use handlers::parse_ignore_eos;
pub use http::DEFAULT_MAX_BODY_BYTES;
pub use response_format::{
    parse_response_format, validate_json_schema_subset, JsonSchemaSpec, ResponseFormat,
};
pub use runner::{CompletionRunner, CompletionSpec, OutputKind};

/// Default bind host for local serving.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default TCP port for local serving.
pub const DEFAULT_PORT: u16 = 8080;

/// Return the **Checkpoint** format contract accepted by the server.
pub fn supported_format() -> &'static str {
    erallm_format::CHECKPOINT_FORMAT_ID
}

/// Default socket read timeout while reading an HTTP/1.1 request header and body.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Default socket write deadline so stalled SSE or JSON clients cannot hold the device lease forever.
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// Default maximum concurrent active HTTP connections before shedding load with HTTP 503.
pub const MAX_CONCURRENT_CONNS: usize = 64;
/// Default graceful drain timeout while waiting for in-flight connections on shutdown.
pub const DEFAULT_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);
/// Poll interval for the background peer-disconnect `peek` watcher (`SO_RCVTIMEO` only).
const PEER_POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Poll interval for non-blocking accept fallback and cooperative shutdown wake checks.
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Per-attempt connect timeout for the cooperative loopback shutdown wake socket.
const WAKE_CONNECT_TIMEOUT: Duration = Duration::from_millis(50);

/// Shared immutable server state passed to every HTTP connection handler.
#[derive(Clone)]
pub struct ServerState {
    /// Deep generation driver wrapping any [`erallm_runtime::StepDevice`] adapter.
    pub backend: Arc<GenerationDriver>,
    /// Loaded HuggingFace Qwen4 BPE tokenizer.
    pub tokenizer: Arc<BpeTokenizer>,
    /// One-time precomputed JSON vocabulary index for `response_format` grammar masking.
    pub json_vocab_index: Arc<JsonVocabIndex>,
    /// Sampling defaults from the **Checkpoint** `generation_config.json`, applied to every
    /// request field the client omits.
    pub generation_defaults: GenerationDefaults,
    /// Context capacity in tokens; initialized automatically from `backend.max_context()` and
    /// overridable via [`Self::with_max_model_len`].
    pub max_model_len: Option<usize>,
    security: Arc<SecurityConfig>,
    max_concurrent_conns: usize,
    max_body_bytes: usize,
}

impl ServerState {
    /// Construct a new [`ServerState`], precomputing its startup [`JsonVocabIndex`] and
    /// initializing [`Self::max_model_len`] from `backend.max_context()`.
    pub fn new(backend: Arc<GenerationDriver>, tokenizer: Arc<BpeTokenizer>) -> Self {
        let json_vocab_index = Arc::new(JsonVocabIndex::from_tokenizer(&tokenizer));
        let max_model_len = backend.max_context();
        Self {
            backend,
            tokenizer,
            json_vocab_index,
            generation_defaults: GenerationDefaults::default(),
            max_model_len,
            security: Arc::new(SecurityConfig::default()),
            max_concurrent_conns: MAX_CONCURRENT_CONNS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }

    /// Use the **Checkpoint** sampling defaults for omitted request fields.
    #[must_use]
    pub fn with_generation_defaults(mut self, defaults: GenerationDefaults) -> Self {
        self.generation_defaults = defaults;
        self
    }

    /// Override the context capacity used for pre-flight overflow checks and default `max_tokens`.
    #[must_use]
    pub fn with_max_model_len(mut self, max_model_len: usize) -> Self {
        self.max_model_len = Some(max_model_len);
        self
    }

    /// Require API key authentication via `Authorization: Bearer <key>` or `x-api-key: <key>`.
    ///
    /// An empty `keys` list disables authentication. `OPTIONS`, `GET /health`, and `GET /v1/health`
    /// remain exempt when enabled.
    #[must_use]
    pub fn with_api_keys(mut self, keys: Vec<String>) -> Self {
        self.security = Arc::new(self.security.with_api_keys(keys));
        self
    }

    /// Restrict CORS responses to an explicit allowlist of `Origin` values.
    ///
    /// An empty `origins` list preserves `Access-Control-Allow-Origin: *` for `v0.1.3` compatibility.
    #[must_use]
    pub fn with_cors_origins(mut self, origins: Vec<String>) -> Self {
        self.security = Arc::new(self.security.with_cors_origins(origins));
        self
    }

    /// Restrict accepted HTTP `Host` header host portions (e.g. `["127.0.0.1", "localhost", "::1"]`)
    /// to prevent DNS rebinding against local servers.
    #[must_use]
    pub fn with_allowed_hosts(mut self, hosts: Vec<String>) -> Self {
        self.security = Arc::new(self.security.with_allowed_hosts(hosts));
        self
    }

    /// Configure the maximum number of concurrent active connections accepted by
    /// [`serve_listener_with_shutdown`] (clamped to at least `1`; defaults to [`MAX_CONCURRENT_CONNS`]).
    #[must_use]
    pub fn with_max_concurrent_conns(mut self, max_conns: usize) -> Self {
        self.max_concurrent_conns = max_conns.max(1);
        self
    }

    /// Configure the maximum HTTP request body size in bytes before returning HTTP 413
    /// (clamped to at least `1`; defaults to [`DEFAULT_MAX_BODY_BYTES`]).
    #[must_use]
    pub fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes.max(1);
        self
    }

    /// Configured API keys (empty when authentication is disabled).
    pub fn api_keys(&self) -> &[String] {
        &self.security.api_keys
    }

    /// Configured CORS origin allowlist (empty when wildcard `*` is active).
    pub fn cors_origins(&self) -> &[String] {
        &self.security.cors_origins
    }

    /// Configured normalized `Host` header allowlist (empty when host filtering is disabled).
    pub fn allowed_hosts(&self) -> &[String] {
        &self.security.allowed_hosts
    }

    /// Maximum concurrent active HTTP connections allowed before returning HTTP 503.
    pub fn max_concurrent_conns(&self) -> usize {
        self.max_concurrent_conns
    }

    /// Maximum HTTP request body size in bytes before returning HTTP 413.
    pub fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    pub(crate) fn effective_max_model_len(&self) -> Option<usize> {
        self.max_model_len.or_else(|| self.backend.max_context())
    }

    pub(crate) fn default_cors_headers(&self) -> CorsHeaders {
        self.security.default_cors_headers()
    }

    /// Default `max_tokens` for a prompt of `prompt_len` tokens when the client omits it:
    /// `max_model_len - prompt_len` (0 when overflowing; pre-flight checks reject `prompt_len >= ctx`),
    /// or `fallback` when the context capacity is unknown.
    pub fn default_max_tokens(&self, prompt_len: usize, fallback: usize) -> usize {
        self.effective_max_model_len()
            .map_or(fallback, |m| m.saturating_sub(prompt_len))
    }
}

struct PeerDisconnectMonitor {
    cancelled: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    wake_stream: Option<TcpStream>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PeerDisconnectMonitor {
    fn start(stream: &TcpStream) -> Self {
        let cancelled = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let Ok(mut probe) = stream.try_clone() else {
            return Self {
                cancelled,
                done,
                wake_stream: None,
                thread: None,
            };
        };
        let wake_stream = stream.try_clone().ok();
        let _ = probe.set_read_timeout(Some(PEER_POLL_INTERVAL));
        let c_bg = Arc::clone(&cancelled);
        let d_bg = Arc::clone(&done);
        let thread = match std::thread::Builder::new()
            .name("erallm-peer-watch".into())
            .spawn(move || {
                let mut buf = [0u8; 512];
                while !d_bg.load(Ordering::Acquire) {
                    match probe.read(&mut buf) {
                        // Read EOF (FIN) is indistinguishable from a valid HTTP/1.1 write-half-close
                        // (`shutdown(Shutdown::Write)` while awaiting the response). Stop reading
                        // without cancelling; failed writes or transport resets establish abandonment.
                        Ok(0) => break,
                        // Drain any surplus pipelined bytes on this `Connection: close` socket so
                        // unread data can never hide a subsequent transport reset.
                        Ok(n) if n == buf.len() => std::thread::sleep(Duration::from_millis(1)),
                        Ok(_) => {}
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock
                                    | io::ErrorKind::TimedOut
                                    | io::ErrorKind::Interrupted
                            ) => {}
                        Err(_) => {
                            c_bg.store(true, Ordering::Release);
                            break;
                        }
                    }
                }
            }) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("erallm-server: failed to spawn peer monitor thread: {e}");
                None
            }
        };
        let wake_stream = if thread.is_some() { wake_stream } else { None };
        Self {
            cancelled,
            done,
            wake_stream,
            thread,
        }
    }

    fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

impl Drop for PeerDisconnectMonitor {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(s) = self.wake_stream.take() {
            let _ = s.shutdown(Shutdown::Read);
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

/// Handle a single accepted HTTP/1.1 connection using [`DEFAULT_READ_TIMEOUT`] and
/// [`DEFAULT_WRITE_TIMEOUT`].
pub fn handle_connection(stream: TcpStream, state: &ServerState) {
    handle_connection_with_timeouts(stream, state, DEFAULT_READ_TIMEOUT, DEFAULT_WRITE_TIMEOUT);
}

/// Handle a single accepted HTTP/1.1 connection with explicit socket read/write deadlines and
/// background peer-disconnect cancellation for both streaming SSE and buffered JSON completions.
pub fn handle_connection_with_timeouts(
    mut stream: TcpStream,
    state: &ServerState,
    read_timeout: Duration,
    write_timeout: Duration,
) {
    let fallback_cors = state
        .default_cors_headers()
        .with_request_id(security::generate_request_id());
    if read_timeout.is_zero() || write_timeout.is_zero() {
        http::write_error_with_cors(
            &mut stream,
            500,
            "Internal Server Error",
            "socket read/write timeouts must be non-zero",
            &fallback_cors,
        );
        return;
    }
    if let Err(e) = stream
        .set_read_timeout(Some(read_timeout))
        .and_then(|()| stream.set_write_timeout(Some(write_timeout)))
    {
        http::write_error_with_cors(
            &mut stream,
            500,
            "Internal Server Error",
            &format!("failed to install socket deadlines: {e}"),
            &fallback_cors,
        );
        return;
    }

    let max_body_bytes = state.max_body_bytes();
    let read_deadline = Instant::now() + read_timeout;
    let (mut req, pending_body) =
        match http::read_http_head_checked(&mut stream, read_deadline, max_body_bytes) {
            Ok(Some(pair)) => pair,
            Ok(None) => return,
            Err(err) => {
                http::write_error_with_cors(
                    &mut stream,
                    err.status,
                    err.reason,
                    &err.message,
                    &fallback_cors,
                );
                finish_early_reject(&mut stream);
                return;
            }
        };
    let req_id = security::resolve_request_id(req.header("x-request-id"));
    let (cors, preflight_forbidden) = state.security.resolve_cors(req.header("origin"));
    let cors = cors.with_request_id(req_id);
    if !state.security.is_host_allowed(&req) {
        let spec = http::ErrorSpec {
            status: 403,
            reason: "Forbidden",
            error_type: "invalid_request_error",
            param: None,
            code: Some("forbidden_host"),
            message: "Host header is not allowed.",
        };
        http::write_openai_error(&mut stream, &spec, &cors, &[]);
        finish_early_reject(&mut stream);
        return;
    }
    if req.method == "OPTIONS" {
        if preflight_forbidden {
            let spec = http::ErrorSpec {
                status: 403,
                reason: "Forbidden",
                error_type: "invalid_request_error",
                param: None,
                code: Some("cors_origin_denied"),
                message: "Origin is not allowed by CORS policy.",
            };
            http::write_openai_error(&mut stream, &spec, &cors, &[]);
            finish_early_reject(&mut stream);
        } else {
            http::write_cors_preflight_with_cors(&mut stream, &cors);
        }
        return;
    }
    if !state.security.is_authorized(&req) {
        let spec = http::ErrorSpec {
            status: 401,
            reason: "Unauthorized",
            error_type: "authentication_error",
            param: None,
            code: Some("invalid_api_key"),
            message: "Invalid or missing API key.",
        };
        http::write_openai_error(&mut stream, &spec, &cors, &[("WWW-Authenticate", "Bearer")]);
        finish_early_reject(&mut stream);
        return;
    }
    req.body = match http::read_http_body_checked(&mut stream, pending_body, max_body_bytes) {
        Ok(b) => b,
        Err(err) => {
            http::write_error_with_cors(&mut stream, err.status, err.reason, &err.message, &cors);
            finish_early_reject(&mut stream);
            return;
        }
    };
    dispatch_request(&mut stream, &req, state, &cors);
}

fn dispatch_request(
    stream: &mut TcpStream,
    req: &http::HttpRequest,
    state: &ServerState,
    cors: &CorsHeaders,
) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            http::write_json_response_with_cors(stream, 200, "OK", &json!({"status": "ok"}), cors);
        }
        ("GET", "/v1/models") => {
            handlers::handle_models_with_cors(stream, state, cors);
        }
        ("GET", path) if path.starts_with("/v1/models/") => {
            let id = &path["/v1/models/".len()..];
            handlers::handle_model_by_id_with_cors(stream, id, state, cors);
        }
        ("POST", "/v1/completions") => {
            let monitor = PeerDisconnectMonitor::start(stream);
            let cancel = monitor.flag();
            handlers::handle_completions_with_context(stream, &req.body, state, cors, &|| {
                cancel.load(Ordering::Acquire)
            });
            drop(monitor);
        }
        ("POST", "/v1/chat/completions") => {
            let monitor = PeerDisconnectMonitor::start(stream);
            let cancel = monitor.flag();
            handlers::handle_chat_completions_with_context(stream, &req.body, state, cors, &|| {
                cancel.load(Ordering::Acquire)
            });
            drop(monitor);
        }
        (
            _,
            "/health" | "/v1/health" | "/v1/models" | "/v1/completions" | "/v1/chat/completions",
        ) => {
            http::write_error_with_cors(
                stream,
                405,
                "Method Not Allowed",
                &format!("method {} not allowed for {}", req.method, req.path),
                cors,
            );
        }
        (_, path)
            if path
                .strip_prefix("/v1/models/")
                .is_some_and(|id| !id.is_empty()) =>
        {
            http::write_error_with_cors(
                stream,
                405,
                "Method Not Allowed",
                &format!("method {} not allowed for {}", req.method, req.path),
                cors,
            );
        }
        _ => {
            http::write_error_with_cors(
                stream,
                404,
                "Not Found",
                &format!("unknown endpoint {}", req.path),
                cors,
            );
        }
    }
}

struct ActiveConnGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Send FIN and non-blockingly drain already-queued receive bytes so closing a socket after an
/// early HTTP reject (414/431/503) does not emit a TCP RST that truncates the client's response.
fn finish_early_reject(stream: &mut TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let _ = stream.set_nonblocking(true);
    let mut drain = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 65_536 {
        match stream.read(&mut drain) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

fn try_acquire_conn(active: &AtomicUsize, limit: usize) -> bool {
    active
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            (cur < limit).then_some(cur + 1)
        })
        .is_ok()
}

fn shutdown_wake_addrs_for_addr(local: std::net::SocketAddr) -> Vec<std::net::SocketAddr> {
    let ip = local.ip();
    let port = local.port();
    if ip.is_loopback() {
        return vec![local];
    }
    if ip.is_unspecified() {
        return match ip {
            IpAddr::V4(_) => vec![std::net::SocketAddr::new(
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                port,
            )],
            // Try IPv6 loopback first (works for both IPV6_V6ONLY=1 and dual-stack); fall back
            // to IPv4 loopback only if ::1 is absent/unreachable on a dual-stack host.
            IpAddr::V6(_) => vec![
                std::net::SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port),
                std::net::SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            ],
        };
    }
    Vec::new()
}

fn shutdown_wake_addrs(listener: &TcpListener) -> Vec<std::net::SocketAddr> {
    listener
        .local_addr()
        .map(shutdown_wake_addrs_for_addr)
        .unwrap_or_default()
}

fn is_transient_accept_err(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::Interrupted
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
    )
}

struct ShutdownWatcher {
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ShutdownWatcher {
    fn spawn(
        wake_addrs: Vec<std::net::SocketAddr>,
        listener: TcpListener,
        shutdown: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let handle = std::thread::Builder::new()
            .name("erallm-shutdown-watch".into())
            .spawn(move || {
                let (lock, cv) = &*done_bg;
                let mut listener_opt = Some(listener);
                loop {
                    if *lock.lock().unwrap_or_else(|e| e.into_inner()) {
                        break;
                    }
                    if shutdown.load(Ordering::Acquire) {
                        if let Some(l) = listener_opt.take() {
                            let _ = l.set_nonblocking(true);
                            drop(l);
                        }
                        for addr in &wake_addrs {
                            if *lock.lock().unwrap_or_else(|e| e.into_inner()) {
                                return;
                            }
                            match TcpStream::connect_timeout(addr, WAKE_CONNECT_TIMEOUT) {
                                Ok(_) => break,
                                Err(err)
                                    if matches!(
                                        err.kind(),
                                        io::ErrorKind::AddrNotAvailable
                                            | io::ErrorKind::NetworkUnreachable
                                    ) =>
                                {
                                    continue;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    let (guard, _) = cv
                        .wait_timeout(guard, ACCEPT_POLL_INTERVAL)
                        .unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                }
            })?;
        Ok(Self {
            done,
            handle: Some(handle),
        })
    }

    fn signal_stop(&self) {
        let (lock, cv) = &*self.done;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        *guard = true;
        cv.notify_all();
    }

    fn join(mut self) {
        self.signal_stop();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Serve HTTP/SSE requests on an already-bound [`TcpListener`] with cooperative graceful
/// shutdown and bounded active connections.
///
/// Blocks on `listener.accept()` while `shutdown` is `false` (using a loopback wake connection
/// when `shutdown` flips to `true`, falling back to non-blocking polling for non-loopback,
/// non-unspecified bind addresses), rejecting connections beyond
/// [`ServerState::max_concurrent_conns`] with HTTP 503. Once `shutdown` flips to `true`, stops
/// accepting new connections and waits up to `drain_timeout` for in-flight handlers to finish.
pub fn serve_listener_with_shutdown(
    listener: TcpListener,
    state: ServerState,
    shutdown: Arc<AtomicBool>,
    drain_timeout: Duration,
) -> io::Result<()> {
    if shutdown.load(Ordering::Acquire) {
        drop(listener);
        return Ok(());
    }

    let wake_addrs = shutdown_wake_addrs(&listener);
    let watcher = if !wake_addrs.is_empty() {
        match listener
            .try_clone()
            .and_then(|cloned| ShutdownWatcher::spawn(wake_addrs, cloned, Arc::clone(&shutdown)))
        {
            Ok(w) => {
                if let Err(e) = listener.set_nonblocking(false) {
                    w.join();
                    return Err(e);
                }
                Some(w)
            }
            Err(_) => {
                listener.set_nonblocking(true)?;
                None
            }
        }
    } else {
        listener.set_nonblocking(true)?;
        None
    };

    let active = Arc::new(AtomicUsize::new(0));
    let max_conns = state.max_concurrent_conns().max(1);

    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                if shutdown.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                // On BSD/macOS, accepted sockets inherit O_NONBLOCK from the listener; restore
                // blocking I/O before handing the socket to the timeout-based HTTP handler.
                let _ = stream.set_nonblocking(false);
                if !try_acquire_conn(&active, max_conns) {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    let cors = state
                        .default_cors_headers()
                        .with_request_id(security::generate_request_id());
                    let spec = http::ErrorSpec {
                        status: 503,
                        reason: "Service Unavailable",
                        error_type: "server_error",
                        param: None,
                        code: Some("server_overloaded"),
                        message: "Server is busy: maximum concurrent connections reached.",
                    };
                    http::write_openai_error(&mut stream, &spec, &cors, &[("Retry-After", "1")]);
                    finish_early_reject(&mut stream);
                    continue;
                }
                let guard = ActiveConnGuard {
                    active: Arc::clone(&active),
                };
                let st = state.clone();
                if let Err(e) = std::thread::Builder::new()
                    .name("erallm-http-conn".into())
                    .spawn(move || {
                        let _guard = guard;
                        handle_connection(stream, &st);
                    })
                {
                    eprintln!("erallm-server: failed to spawn connection thread: {e}");
                }
            }
            Err(ref e) if is_transient_accept_err(e) => continue,
            Err(_) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(ACCEPT_POLL_INTERVAL);
            }
        }
    }

    // Prevent new wake connects before releasing the listening port, then close the listener
    // (RSTing any in-flight wake connect under full backlog) before joining the watcher thread.
    if let Some(w) = &watcher {
        w.signal_stop();
    }
    drop(listener);
    if let Some(w) = watcher {
        w.join();
    }

    let deadline = Instant::now().checked_add(drain_timeout);
    while active.load(Ordering::Acquire) > 0 {
        let sleep_for = match deadline {
            Some(end) => {
                let now = Instant::now();
                if now >= end {
                    break;
                }
                (end - now).min(Duration::from_millis(20))
            }
            None => Duration::from_millis(20),
        };
        std::thread::sleep(sleep_for);
    }
    Ok(())
}

/// Serve HTTP/SSE requests forever on an already-bound [`TcpListener`].
pub fn serve_listener(listener: TcpListener, state: ServerState) {
    let shutdown = Arc::new(AtomicBool::new(false));
    let _ = serve_listener_with_shutdown(listener, state, shutdown, DEFAULT_DRAIN_TIMEOUT);
}

pub(crate) fn bind_tcp_listener(host: &str, port: u16) -> io::Result<TcpListener> {
    let trimmed = host.trim();
    let bind_host = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    TcpListener::bind((bind_host, port))
}

/// Bind `host:port` and serve OpenAI-compatible HTTP/SSE traffic.
pub fn bind_and_serve(host: &str, port: u16, state: ServerState) -> Result<()> {
    let listener = bind_tcp_listener(host, port)?;
    let bound_addr = listener
        .local_addr()
        .map_or_else(|_| format!("{host}:{port}"), |a| a.to_string());
    eprintln!(
        "erallm serve listening on http://{bound_addr} | backend={} | model={}",
        state.backend.backend_id(),
        state.backend.served_name(),
    );
    serve_listener(listener, state);
    Ok(())
}
