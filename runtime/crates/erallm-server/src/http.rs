//! Zero-dependency HTTP/1.1 request parser and generic JSON/SSE response writers.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use serde_json::{json, Value};

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Parsed HTTP/1.1 request.
pub struct HttpRequest {
    /// Uppercase HTTP verb (`GET`, `POST`, `OPTIONS`, ...).
    pub method: String,
    /// Request target path without query string.
    pub path: String,
    /// Full request payload bytes.
    pub body: Vec<u8>,
}

/// Read one HTTP/1.1 request from `stream` (supports `Content-Length`, chunked transfer encoding,
/// and `Expect: 100-continue`).
pub fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|e| format!("clone stream: {e}"))?,
    );
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line
        .trim_end_matches(&['\r', '\n'][..])
        .split_whitespace()
        .collect();
    if parts.len() < 2 {
        return Err(format!("malformed HTTP request line: {req_line:?}"));
    }
    let method = parts[0].to_uppercase();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length: usize = 0;
    let mut chunked = false;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        let h = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if h == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "content-length" {
                content_length = vt
                    .parse::<usize>()
                    .map_err(|_| format!("invalid Content-Length {vt:?}"))?;
            } else if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if kl == "expect" && vt.to_ascii_lowercase().contains("100-continue") {
                expect_continue = true;
            }
        }
    }
    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let mut sz_line = String::new();
            reader
                .read_line(&mut sz_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid chunk size {hex:?}"))?;
            if sz == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if body.len().saturating_add(sz) > MAX_BODY_BYTES {
                return Err("chunked request body exceeds 64 MiB limit".into());
            }
            let start = body.len();
            body.resize(start + sz, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("read chunk body: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_length > 0 {
        if content_length > MAX_BODY_BYTES {
            return Err("request body exceeds 64 MiB limit".into());
        }
        body.resize(content_length, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body: {e}"))?;
    }
    Ok(Some(HttpRequest { method, path, body }))
}

/// Write a CORS preflight `204 No Content` response.
pub fn write_cors_preflight<W: Write>(stream: &mut W) {
    let _ = stream.write_all(
        b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
    );
    let _ = stream.flush();
}

/// Write a complete JSON HTTP response.
pub fn write_json_response<W: Write>(stream: &mut W, status: u16, reason: &str, payload: &Value) {
    let body = payload.to_string();
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

/// Write an OpenAI-formatted JSON error response.
pub fn write_error<W: Write>(stream: &mut W, status: u16, reason: &str, msg: &str) {
    let kind = match status {
        404 => "not_found_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    };
    let payload = json!({
        "error": {
            "message": msg,
            "type": kind,
            "param": null,
            "code": status
        }
    });
    write_json_response(stream, status, reason, &payload);
}

/// Write SSE HTTP headers (`text/event-stream`).
pub fn write_sse_headers<W: Write>(stream: &mut W) -> io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
    )?;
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
