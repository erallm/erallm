//! Zero-dependency HTTP/1.1 request parser with bounded header limits and JSON/SSE response writers.

use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::security::CorsHeaders;

/// Maximum allowed HTTP request-line length in bytes (returns 414 URI Too Long on overflow).
pub const MAX_REQUEST_LINE_BYTES: usize = 8192;
/// Maximum allowed single HTTP header line length in bytes (returns 431 on overflow).
pub const MAX_HEADER_LINE_BYTES: usize = 16384;
/// Maximum allowed number of HTTP headers per request (returns 431 on overflow).
pub const MAX_HEADER_COUNT: usize = 128;
/// Maximum allowed total HTTP header bytes per request (returns 431 on overflow).
pub const MAX_TOTAL_HEADER_BYTES: usize = 65536;

/// Default maximum allowed HTTP request body size in bytes (64 MiB; returns 413 on overflow).
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const INITIAL_BODY_CAP_BYTES: usize = 64 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 1024;
const CORS_ALLOW_HEADERS: &str = "Content-Type, Authorization, x-api-key, X-Request-Id";

/// Parsed HTTP/1.1 request.
pub struct HttpRequest {
    /// Uppercase HTTP verb (`GET`, `POST`, `OPTIONS`, ...).
    pub method: String,
    /// Request target path without query string.
    pub path: String,
    /// Parsed HTTP headers with lowercased header names and trimmed values.
    pub headers: Vec<(String, String)>,
    /// Full request payload bytes.
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// Return the first header value matching `name` (case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Iterate over all header values matching `name` (case-insensitive).
    pub fn headers_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.headers
            .iter()
            .filter(move |(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Structured HTTP request-parse error carrying the exact HTTP status code to return.
#[derive(Debug)]
pub(crate) struct HttpParseError {
    pub(crate) status: u16,
    pub(crate) reason: &'static str,
    pub(crate) message: String,
}

impl HttpParseError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            reason: "Bad Request",
            message: message.into(),
        }
    }

    fn uri_too_long(message: impl Into<String>) -> Self {
        Self {
            status: 414,
            reason: "URI Too Long",
            message: message.into(),
        }
    }

    fn headers_too_large(message: impl Into<String>) -> Self {
        Self {
            status: 431,
            reason: "Request Header Fields Too Large",
            message: message.into(),
        }
    }

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self {
            status: 413,
            reason: "Payload Too Large",
            message: message.into(),
        }
    }

    fn request_timeout(message: impl Into<String>) -> Self {
        Self {
            status: 408,
            reason: "Request Timeout",
            message: message.into(),
        }
    }
}

pub(crate) struct DeadlineStream {
    stream: TcpStream,
    deadline: Instant,
}

impl DeadlineStream {
    fn new(stream: TcpStream, deadline: Instant) -> Self {
        Self { stream, deadline }
    }
}

impl Read for DeadlineStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(rem) = self.deadline.checked_duration_since(Instant::now()) else {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request read deadline exceeded",
            ));
        };
        if rem.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request read deadline exceeded",
            ));
        }
        self.stream.set_read_timeout(Some(rem))?;
        self.stream.read(buf)
    }
}

fn map_read_io_err(context: &str, e: io::Error) -> HttpParseError {
    if matches!(
        e.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    ) {
        HttpParseError::request_timeout(format!("{context}: request read deadline exceeded"))
    } else {
        HttpParseError::bad_request(format!("{context}: {e}"))
    }
}

/// Structured OpenAI-format JSON error specification for response writers.
pub(crate) struct ErrorSpec<'a> {
    pub(crate) status: u16,
    pub(crate) reason: &'a str,
    pub(crate) error_type: &'a str,
    pub(crate) param: Option<&'a str>,
    pub(crate) code: Option<&'a str>,
    pub(crate) message: &'a str,
}

enum LineRead {
    Eof,
    Line(String),
    TooLong,
}

fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> Result<LineRead, HttpParseError> {
    let mut out = Vec::new();
    loop {
        let buf = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(map_read_io_err("read HTTP line", e)),
        };
        if buf.is_empty() {
            if out.is_empty() {
                return Ok(LineRead::Eof);
            }
            let s = String::from_utf8(out)
                .map_err(|_| HttpParseError::bad_request("non-UTF-8 bytes in HTTP header"))?;
            return Ok(LineRead::Line(s));
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if out.len().saturating_add(take) > limit {
                return Ok(LineRead::TooLong);
            }
            out.extend_from_slice(&buf[..take]);
            reader.consume(take);
            let s = String::from_utf8(out)
                .map_err(|_| HttpParseError::bad_request("non-UTF-8 bytes in HTTP header"))?;
            return Ok(LineRead::Line(s));
        }
        if out.len().saturating_add(buf.len()) > limit {
            return Ok(LineRead::TooLong);
        }
        let n = buf.len();
        out.extend_from_slice(buf);
        reader.consume(n);
    }
}

struct ParsedHeaders {
    headers: Vec<(String, String)>,
    content_length: Option<usize>,
    chunked: bool,
    expect_continue: bool,
}

fn read_headers<R: BufRead>(reader: &mut R) -> Result<ParsedHeaders, HttpParseError> {
    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut expect_continue = false;
    let mut header_count = 0usize;
    let mut total_header_bytes = 0usize;
    let mut host_count = 0usize;

    loop {
        let line = match read_bounded_line(reader, MAX_HEADER_LINE_BYTES)? {
            LineRead::Eof => {
                return Err(HttpParseError::bad_request(
                    "unexpected EOF before end of HTTP headers",
                ));
            }
            LineRead::TooLong => {
                return Err(HttpParseError::headers_too_large(format!(
                    "HTTP header line exceeds {MAX_HEADER_LINE_BYTES} byte limit"
                )));
            }
            LineRead::Line(l) => l,
        };
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return Err(HttpParseError::headers_too_large(format!(
                "HTTP header count exceeds {MAX_HEADER_COUNT} limit"
            )));
        }
        total_header_bytes = total_header_bytes.saturating_add(line.len());
        if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
            return Err(HttpParseError::headers_too_large(format!(
                "total HTTP header bytes exceed {MAX_TOTAL_HEADER_BYTES} byte limit"
            )));
        }
        let trimmed_line = line.trim_end_matches(['\r', '\n']);
        let Some((raw_k, raw_v)) = trimmed_line.split_once(':') else {
            return Err(HttpParseError::bad_request("malformed HTTP header line"));
        };
        if raw_k.is_empty() || raw_k.bytes().any(|b| b.is_ascii_whitespace()) {
            return Err(HttpParseError::bad_request("invalid HTTP header name"));
        }
        let kl = raw_k.to_ascii_lowercase();
        let vt = raw_v.trim();
        if kl == "content-length" {
            if vt.is_empty() || !vt.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpParseError::bad_request(format!(
                    "invalid Content-Length {vt:?}"
                )));
            }
            let parsed = vt.parse::<usize>().map_err(|_| {
                HttpParseError::bad_request(format!("invalid Content-Length {vt:?}"))
            })?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(HttpParseError::bad_request(
                        "conflicting duplicate Content-Length headers",
                    ));
                }
            }
            content_length = Some(parsed);
        } else if kl == "transfer-encoding" {
            if !vt.eq_ignore_ascii_case("chunked") {
                return Err(HttpParseError::bad_request(format!(
                    "unsupported Transfer-Encoding {vt:?}"
                )));
            }
            if chunked {
                return Err(HttpParseError::bad_request(
                    "duplicate Transfer-Encoding header",
                ));
            }
            chunked = true;
        } else if kl == "expect" && vt.to_ascii_lowercase().contains("100-continue") {
            expect_continue = true;
        } else if kl == "host" {
            host_count += 1;
            if host_count > 1 {
                return Err(HttpParseError::bad_request("duplicate Host headers"));
            }
        }
        headers.push((kl, vt.to_string()));
    }

    if chunked && content_length.is_some() {
        return Err(HttpParseError::bad_request(
            "request must not include both Transfer-Encoding and Content-Length",
        ));
    }

    Ok(ParsedHeaders {
        headers,
        content_length,
        chunked,
        expect_continue,
    })
}

pub(crate) fn read_exact_incremental<R: Read>(
    reader: &mut R,
    out: &mut Vec<u8>,
    mut remaining: usize,
    context: &str,
) -> Result<(), HttpParseError> {
    out.reserve(remaining.min(INITIAL_BODY_CAP_BYTES));
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let to_read = remaining.min(scratch.len());
        match reader.read(&mut scratch[..to_read]) {
            Ok(0) => {
                return Err(HttpParseError::bad_request(format!(
                    "{context}: unexpected EOF"
                )));
            }
            Ok(n) => {
                out.extend_from_slice(&scratch[..n]);
                remaining -= n;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(map_read_io_err(context, e)),
        }
    }
    Ok(())
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<Vec<u8>, HttpParseError> {
    let mut body = Vec::new();
    loop {
        let sz_line = match read_bounded_line(reader, MAX_CHUNK_LINE_BYTES)? {
            LineRead::Line(l) => l,
            LineRead::Eof => {
                return Err(HttpParseError::bad_request(
                    "unexpected EOF in chunked body",
                ));
            }
            LineRead::TooLong => {
                return Err(HttpParseError::bad_request("chunk size line too long"));
            }
        };
        if !sz_line.ends_with("\r\n") {
            return Err(HttpParseError::bad_request(
                "malformed chunk size line (expected CRLF)",
            ));
        }
        let hex = sz_line[..sz_line.len() - 2]
            .split(';')
            .next()
            .unwrap_or("")
            .trim_end_matches([' ', '\t']);
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HttpParseError::bad_request(format!(
                "invalid chunk size {hex:?}"
            )));
        }
        let sz = usize::from_str_radix(hex, 16)
            .map_err(|_| HttpParseError::bad_request(format!("invalid chunk size {hex:?}")))?;
        if sz == 0 {
            for trailer_idx in 0..=MAX_HEADER_COUNT {
                match read_bounded_line(reader, MAX_HEADER_LINE_BYTES)? {
                    LineRead::Eof => {
                        return Err(HttpParseError::bad_request(
                            "unexpected EOF in chunked trailers",
                        ));
                    }
                    LineRead::TooLong => {
                        return Err(HttpParseError::headers_too_large(
                            "chunked trailer line too large",
                        ));
                    }
                    LineRead::Line(t) if t == "\r\n" || t == "\n" => break,
                    LineRead::Line(_) if trailer_idx == MAX_HEADER_COUNT => {
                        return Err(HttpParseError::headers_too_large(
                            "too many chunked trailer headers",
                        ));
                    }
                    LineRead::Line(_) => {}
                }
            }
            break;
        }
        if body.len().saturating_add(sz) > max_body_bytes {
            return Err(HttpParseError::payload_too_large(format!(
                "chunked request body exceeds {max_body_bytes} byte limit"
            )));
        }
        read_exact_incremental(reader, &mut body, sz, "read chunk body")?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| map_read_io_err("read chunk delimiter", e))?;
        if crlf != *b"\r\n" {
            return Err(HttpParseError::bad_request(
                "malformed chunk delimiter (expected CRLF)",
            ));
        }
    }
    Ok(body)
}

/// Deferred HTTP request body state parsed only after `Host`, CORS, and API-key checks succeed.
pub(crate) struct PendingBody {
    reader: BufReader<DeadlineStream>,
    content_length: Option<usize>,
    chunked: bool,
    expect_continue: bool,
}

/// Read only the HTTP/1.1 request line and bounded headers under an absolute `deadline`, without
/// sending `100 Continue` or allocating/reading the request body.
pub(crate) fn read_http_head_checked(
    stream: &mut TcpStream,
    deadline: Instant,
    max_body_bytes: usize,
) -> Result<Option<(HttpRequest, PendingBody)>, HttpParseError> {
    let cloned = stream
        .try_clone()
        .map_err(|e| HttpParseError::bad_request(format!("clone stream: {e}")))?;
    let mut reader = BufReader::new(DeadlineStream::new(cloned, deadline));
    let req_line = match read_bounded_line(&mut reader, MAX_REQUEST_LINE_BYTES)? {
        LineRead::Eof => return Ok(None),
        LineRead::TooLong => {
            return Err(HttpParseError::uri_too_long(format!(
                "HTTP request line exceeds {MAX_REQUEST_LINE_BYTES} byte limit"
            )));
        }
        LineRead::Line(l) => l,
    };
    let parts: Vec<&str> = req_line
        .trim_end_matches(['\r', '\n'])
        .split_whitespace()
        .collect();
    if parts.len() < 2 {
        return Err(HttpParseError::bad_request(format!(
            "malformed HTTP request line: {req_line:?}"
        )));
    }
    let method = parts[0].to_uppercase();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let parsed = read_headers(&mut reader)?;
    if !parsed.chunked {
        if let Some(len) = parsed.content_length {
            if len > max_body_bytes {
                return Err(HttpParseError::payload_too_large(format!(
                    "request body exceeds {max_body_bytes} byte limit"
                )));
            }
        }
    }
    Ok(Some((
        HttpRequest {
            method,
            path,
            headers: parsed.headers,
            body: Vec::new(),
        },
        PendingBody {
            reader,
            content_length: parsed.content_length,
            chunked: parsed.chunked,
            expect_continue: parsed.expect_continue,
        },
    )))
}

/// Send `100 Continue` (if requested) and read the HTTP body under the shared absolute deadline.
pub(crate) fn read_http_body_checked(
    stream: &mut TcpStream,
    mut pending: PendingBody,
    max_body_bytes: usize,
) -> Result<Vec<u8>, HttpParseError> {
    if pending.expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    if pending.chunked {
        read_chunked_body(&mut pending.reader, max_body_bytes)
    } else if let Some(len) = pending.content_length {
        if len > 0 {
            let mut buf = Vec::new();
            read_exact_incremental(&mut pending.reader, &mut buf, len, "read body")?;
            Ok(buf)
        } else {
            Ok(Vec::new())
        }
    } else {
        Ok(Vec::new())
    }
}

/// Read one HTTP/1.1 request from `stream` (supports `Content-Length`, chunked transfer encoding,
/// `Expect: 100-continue`, and bounded request-line/header limits).
pub fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let Some((mut req, pending)) =
        read_http_head_checked(stream, deadline, DEFAULT_MAX_BODY_BYTES).map_err(|e| e.message)?
    else {
        return Ok(None);
    };
    req.body =
        read_http_body_checked(stream, pending, DEFAULT_MAX_BODY_BYTES).map_err(|e| e.message)?;
    Ok(Some(req))
}

/// Build an OpenAI-formatted JSON error envelope with optional `param` and string `code`.
///
/// When `code` is `None`, falls back to the numeric HTTP `status` for backwards compatibility.
pub fn error_json(
    status: u16,
    error_type: &str,
    param: Option<&str>,
    code: Option<&str>,
    msg: &str,
) -> Value {
    let code_val = match code {
        Some(c) => Value::String(c.to_string()),
        None => json!(status),
    };
    json!({
        "error": {
            "message": msg,
            "type": error_type,
            "param": param,
            "code": code_val
        }
    })
}

/// Write a CORS preflight `204 No Content` response (wildcard origin).
pub fn write_cors_preflight<W: Write>(stream: &mut W) {
    write_cors_preflight_with_cors(stream, &CorsHeaders::wildcard());
}

pub(crate) fn write_cors_preflight_with_cors<W: Write>(stream: &mut W, cors: &CorsHeaders) {
    let mut header = String::from("HTTP/1.1 204 No Content\r\n");
    cors.write_headers(&mut header);
    let _ = write!(
        &mut header,
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: {CORS_ALLOW_HEADERS}\r\n\
         Connection: close\r\n\r\n"
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.flush();
}

/// Write a complete JSON HTTP response (wildcard CORS header).
pub fn write_json_response<W: Write>(stream: &mut W, status: u16, reason: &str, payload: &Value) {
    write_json_response_with_headers(
        stream,
        status,
        reason,
        payload,
        &CorsHeaders::wildcard(),
        &[],
    );
}

pub(crate) fn write_json_response_with_cors<W: Write>(
    stream: &mut W,
    status: u16,
    reason: &str,
    payload: &Value,
    cors: &CorsHeaders,
) {
    write_json_response_with_headers(stream, status, reason, payload, cors, &[]);
}

pub(crate) fn write_json_response_with_headers<W: Write>(
    stream: &mut W,
    status: u16,
    reason: &str,
    payload: &Value,
    cors: &CorsHeaders,
    extra_headers: &[(&str, &str)],
) {
    let body = payload.to_string();
    let mut response = String::with_capacity(192 + body.len());
    let _ = write!(
        &mut response,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    cors.write_headers(&mut response);
    for &(name, value) in extra_headers {
        let _ = write!(&mut response, "{name}: {value}\r\n");
    }
    response.push_str("Connection: close\r\n\r\n");
    response.push_str(&body);
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn default_error_type(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        404 => "not_found_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    }
}

/// Write an OpenAI-formatted JSON error response (wildcard CORS header).
pub fn write_error<W: Write>(stream: &mut W, status: u16, reason: &str, msg: &str) {
    write_error_with_cors(stream, status, reason, msg, &CorsHeaders::wildcard());
}

pub(crate) fn write_error_with_cors<W: Write>(
    stream: &mut W,
    status: u16,
    reason: &str,
    msg: &str,
    cors: &CorsHeaders,
) {
    let spec = ErrorSpec {
        status,
        reason,
        error_type: default_error_type(status),
        param: None,
        code: None,
        message: msg,
    };
    write_openai_error(stream, &spec, cors, &[]);
}

pub(crate) fn write_openai_error<W: Write>(
    stream: &mut W,
    spec: &ErrorSpec<'_>,
    cors: &CorsHeaders,
    extra_headers: &[(&str, &str)],
) {
    let payload = error_json(
        spec.status,
        spec.error_type,
        spec.param,
        spec.code,
        spec.message,
    );
    write_json_response_with_headers(
        stream,
        spec.status,
        spec.reason,
        &payload,
        cors,
        extra_headers,
    );
}

/// Write SSE HTTP headers (`text/event-stream`, wildcard CORS header).
pub fn write_sse_headers<W: Write>(stream: &mut W) -> io::Result<()> {
    write_sse_headers_with_cors(stream, &CorsHeaders::wildcard())
}

pub(crate) fn write_sse_headers_with_cors<W: Write>(
    stream: &mut W,
    cors: &CorsHeaders,
) -> io::Result<()> {
    let mut header = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n",
    );
    cors.write_headers(&mut header);
    header.push_str("Connection: close\r\n\r\n");
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

/// Write one SSE `data: <json>\n\n` frame.
pub fn write_sse_data<W: Write>(stream: &mut W, payload: &Value) -> io::Result<()> {
    let line = format!("data: {payload}\n\n");
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

/// Write the terminal OpenAI SSE `data: [DONE]\n\n` frame.
pub fn write_sse_done<W: Write>(stream: &mut W) -> io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}
