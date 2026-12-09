//! L2 OpenAI-compatible HTTP/SSE serving layer built on `Arc<GenerationDriver>` and
//! `erallm-tokenizer`. Never depends on `erallm-metal` or `erallm-cuda`.
#![forbid(unsafe_code)]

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
pub mod stop;
mod stream_emitter;
#[cfg(test)]
mod tests;
mod wire;

use std::io::{self, Read};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use erallm_runtime::{GenerationDefaults, GenerationDriver, Result};
use erallm_tokenizer::{BpeTokenizer, JsonVocabIndex};
use serde_json::json;

pub use handlers::parse_ignore_eos;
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
/// Poll interval for the background peer-disconnect `peek` watcher (`SO_RCVTIMEO` only).
const PEER_POLL_INTERVAL: Duration = Duration::from_millis(25);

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
    /// Context capacity in tokens; when known, an omitted `max_tokens` defaults to
    /// `max_model_len - prompt_len`.
    pub max_model_len: Option<usize>,
}

impl ServerState {
    /// Construct a new [`ServerState`] and precompute its startup [`JsonVocabIndex`].
    pub fn new(backend: Arc<GenerationDriver>, tokenizer: Arc<BpeTokenizer>) -> Self {
        let json_vocab_index = Arc::new(JsonVocabIndex::from_tokenizer(&tokenizer));
        Self {
            backend,
            tokenizer,
            json_vocab_index,
            generation_defaults: GenerationDefaults::default(),
            max_model_len: None,
        }
    }

    /// Use the **Checkpoint** sampling defaults for omitted request fields.
    #[must_use]
    pub fn with_generation_defaults(mut self, defaults: GenerationDefaults) -> Self {
        self.generation_defaults = defaults;
        self
    }

    /// Set the context capacity used for the default `max_tokens`.
    #[must_use]
    pub fn with_max_model_len(mut self, max_model_len: usize) -> Self {
        self.max_model_len = Some(max_model_len);
        self
    }

    /// Default `max_tokens` for a prompt of `prompt_len` tokens when the client omits it:
    /// the remaining context (at least 1, so an over-long prompt reports the capacity error),
    /// or `fallback` when the context capacity is unknown.
    pub fn default_max_tokens(&self, prompt_len: usize, fallback: usize) -> usize {
        self.max_model_len
            .map_or(fallback, |m| m.saturating_sub(prompt_len).max(1))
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
        let thread = std::thread::spawn(move || {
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
        });
        Self {
            cancelled,
            done,
            wake_stream,
            thread: Some(thread),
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
    if read_timeout.is_zero() || write_timeout.is_zero() {
        http::write_error(
            &mut stream,
            500,
            "Internal Server Error",
            "socket read/write timeouts must be non-zero",
        );
        return;
    }
    if let Err(e) = stream
        .set_read_timeout(Some(read_timeout))
        .and_then(|()| stream.set_write_timeout(Some(write_timeout)))
    {
        http::write_error(
            &mut stream,
            500,
            "Internal Server Error",
            &format!("failed to install socket deadlines: {e}"),
        );
        return;
    }

    let req = match http::read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            http::write_error(&mut stream, 400, "Bad Request", &e);
            return;
        }
    };
    if req.method == "OPTIONS" {
        http::write_cors_preflight(&mut stream);
        return;
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            http::write_json_response(&mut stream, 200, "OK", &json!({"status": "ok"}));
        }
        ("GET", "/v1/models") => {
            handlers::handle_models(&mut stream, state);
        }
        ("POST", "/v1/completions") => {
            let monitor = PeerDisconnectMonitor::start(&stream);
            let cancel = monitor.flag();
            handlers::handle_completions_with_cancel(&mut stream, &req.body, state, &|| {
                cancel.load(Ordering::Acquire)
            });
            drop(monitor);
        }
        ("POST", "/v1/chat/completions") => {
            let monitor = PeerDisconnectMonitor::start(&stream);
            let cancel = monitor.flag();
            handlers::handle_chat_completions_with_cancel(&mut stream, &req.body, state, &|| {
                cancel.load(Ordering::Acquire)
            });
            drop(monitor);
        }
        (
            _,
            "/health" | "/v1/health" | "/v1/models" | "/v1/completions" | "/v1/chat/completions",
        ) => {
            http::write_error(
                &mut stream,
                405,
                "Method Not Allowed",
                &format!("method {} not allowed for {}", req.method, req.path),
            );
        }
        _ => {
            http::write_error(
                &mut stream,
                404,
                "Not Found",
                &format!("unknown endpoint {}", req.path),
            );
        }
    }
}

/// Serve HTTP/SSE requests forever on an already-bound [`TcpListener`].
pub fn serve_listener(listener: TcpListener, state: ServerState) {
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let st = state.clone();
        std::thread::spawn(move || handle_connection(stream, &st));
    }
}

/// Bind `host:port` and serve OpenAI-compatible HTTP/SSE traffic.
pub fn bind_and_serve(host: &str, port: u16, state: ServerState) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    eprintln!(
        "erallm serve listening on http://{addr} | backend={} | model={}",
        state.backend.backend_id(),
        state.backend.served_name(),
    );
    serve_listener(listener, state);
    Ok(())
}
