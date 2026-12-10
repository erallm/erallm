//! HTTP security policies: constant-time API key authentication, CORS origin allowlisting,
//! `Host` DNS-rebinding protection, and URL percent-decoding for model IDs.

use crate::http::HttpRequest;

/// Maximum accepted byte length for a client-supplied `X-Request-Id` header.
pub(crate) const MAX_REQUEST_ID_BYTES: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
enum CorsPolicy {
    /// Default backwards-compatible wildcard (`Access-Control-Allow-Origin: *`).
    Wildcard,
    /// Matched allowlisted origin (`Access-Control-Allow-Origin: <origin>` + `Vary: Origin`).
    AllowOrigin(String),
    /// Allowlist active, but request `Origin` was absent or disallowed (`Vary: Origin`, no ACAO).
    VaryOnly,
}

/// Resolved CORS and correlation response headers for a single HTTP request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CorsHeaders {
    policy: CorsPolicy,
    request_id: Option<String>,
}

impl CorsHeaders {
    pub(crate) fn wildcard() -> Self {
        Self {
            policy: CorsPolicy::Wildcard,
            request_id: None,
        }
    }

    pub(crate) fn allow_origin(origin: String) -> Self {
        Self {
            policy: CorsPolicy::AllowOrigin(origin),
            request_id: None,
        }
    }

    pub(crate) fn vary_only() -> Self {
        Self {
            policy: CorsPolicy::VaryOnly,
            request_id: None,
        }
    }

    pub(crate) fn with_request_id(mut self, request_id: String) -> Self {
        self.request_id = Some(request_id);
        self
    }

    /// Format the CORS and `X-Request-Id` header lines (including trailing `\r\n`).
    pub(crate) fn write_headers(&self, out: &mut String) {
        match &self.policy {
            CorsPolicy::Wildcard => {
                out.push_str("Access-Control-Allow-Origin: *\r\n");
            }
            CorsPolicy::AllowOrigin(origin) => {
                out.push_str("Access-Control-Allow-Origin: ");
                out.push_str(origin);
                out.push_str("\r\nVary: Origin\r\n");
            }
            CorsPolicy::VaryOnly => {
                out.push_str("Vary: Origin\r\n");
            }
        }
        if let Some(id) = &self.request_id {
            out.push_str("X-Request-Id: ");
            out.push_str(id);
            out.push_str("\r\n");
            if !matches!(self.policy, CorsPolicy::VaryOnly) {
                out.push_str("Access-Control-Expose-Headers: X-Request-Id\r\n");
            }
        }
    }
}

/// Generate a globally unique request correlation ID (`req_<24_lowercase_hex>`).
pub(crate) fn generate_request_id() -> String {
    let raw = erallm_tokenizer::generate_tool_call_id();
    match raw.strip_prefix("call_") {
        Some(hex) => format!("req_{hex}"),
        None => format!("req_{raw}"),
    }
}

/// Echo a valid client-supplied `X-Request-Id` (1..=128 printable non-whitespace ASCII bytes)
/// or generate a fresh correlation ID when absent or unsafe.
pub(crate) fn resolve_request_id(raw: Option<&str>) -> String {
    if let Some(candidate) = raw.map(str::trim) {
        if !candidate.is_empty()
            && candidate.len() <= MAX_REQUEST_ID_BYTES
            && candidate.bytes().all(|b| (0x21..=0x7E).contains(&b))
        {
            return candidate.to_string();
        }
    }
    generate_request_id()
}

/// Immutable security policy shared across connections via [`std::sync::Arc`].
#[derive(Clone, Debug, Default)]
pub(crate) struct SecurityConfig {
    /// Accepted API keys (empty = authentication disabled).
    pub(crate) api_keys: Vec<String>,
    /// Allowed CORS origins (empty = wildcard `*` for `v0.1.3` backwards compatibility).
    pub(crate) cors_origins: Vec<String>,
    /// Allowed `Host` header host portions (empty = host check disabled).
    pub(crate) allowed_hosts: Vec<String>,
}

impl SecurityConfig {
    pub(crate) fn with_api_keys(&self, keys: Vec<String>) -> Self {
        let mut next = self.clone();
        next.api_keys = keys;
        next
    }

    pub(crate) fn with_cors_origins(&self, origins: Vec<String>) -> Self {
        let mut next = self.clone();
        next.cors_origins = origins
            .into_iter()
            .map(|o| {
                let trimmed = o.trim();
                if trimmed == "*" {
                    "*".to_string()
                } else {
                    trimmed.trim_end_matches('/').to_string()
                }
            })
            .collect();
        next
    }

    pub(crate) fn with_allowed_hosts(&self, hosts: Vec<String>) -> Self {
        let mut next = self.clone();
        next.allowed_hosts = hosts
            .into_iter()
            .map(|h| normalize_allowed_host(&h).unwrap_or_else(|| h.trim().to_ascii_lowercase()))
            .collect();
        next
    }

    /// Fallback CORS headers used when request headers could not be parsed (e.g. 414/431/503).
    pub(crate) fn default_cors_headers(&self) -> CorsHeaders {
        if self.cors_origins.is_empty() || self.cors_origins.iter().any(|o| o == "*") {
            CorsHeaders::wildcard()
        } else {
            CorsHeaders::vary_only()
        }
    }

    /// Resolve CORS response headers and whether a cross-origin preflight should be rejected (403).
    ///
    /// Returns `(headers, preflight_forbidden)`.
    pub(crate) fn resolve_cors(&self, origin: Option<&str>) -> (CorsHeaders, bool) {
        if self.cors_origins.is_empty() || self.cors_origins.iter().any(|o| o == "*") {
            return (CorsHeaders::wildcard(), false);
        }
        let Some(raw_origin) = origin.map(str::trim).filter(|o| !o.is_empty()) else {
            return (CorsHeaders::vary_only(), false);
        };
        if raw_origin.contains(['\r', '\n']) {
            return (CorsHeaders::vary_only(), true);
        }
        let allowed = self
            .cors_origins
            .iter()
            .any(|allowed| !allowed.is_empty() && raw_origin.eq_ignore_ascii_case(allowed));
        if allowed {
            (CorsHeaders::allow_origin(raw_origin.to_string()), false)
        } else {
            (CorsHeaders::vary_only(), true)
        }
    }

    /// Verify the HTTP `Host` header against `allowed_hosts` (if configured) to prevent DNS rebinding.
    pub(crate) fn is_host_allowed(&self, req: &HttpRequest) -> bool {
        if self.allowed_hosts.is_empty() {
            return true;
        }
        let Some(raw_host) = req.header("host") else {
            return false;
        };
        let Some(host_part) = extract_host_portion(raw_host) else {
            return false;
        };
        self.allowed_hosts.iter().any(|h| h == &host_part)
    }

    /// Return `true` if `req` satisfies the configured API key policy (or is exempt / auth disabled).
    pub(crate) fn is_authorized(&self, req: &HttpRequest) -> bool {
        if self.api_keys.is_empty() {
            return true;
        }
        if is_auth_exempt(req) {
            return true;
        }
        let mut authorized = false;
        for auth_val in req.headers_named("authorization") {
            if let Some(token) = extract_bearer_token(auth_val) {
                authorized |= self.matches_any_key(token);
            }
        }
        for key_val in req.headers_named("x-api-key") {
            let token = key_val.trim();
            if !token.is_empty() {
                authorized |= self.matches_any_key(token);
            }
        }
        authorized
    }

    fn matches_any_key(&self, candidate: &str) -> bool {
        let cand_bytes = candidate.as_bytes();
        let mut matched = false;
        for expected in &self.api_keys {
            if !expected.is_empty() {
                matched |= constant_time_eq(cand_bytes, expected.as_bytes());
            }
        }
        matched
    }
}

/// Exempt `OPTIONS *`, `GET /health`, and `GET /v1/health` from API key authentication.
pub(crate) fn is_auth_exempt(req: &HttpRequest) -> bool {
    req.method == "OPTIONS"
        || (req.method == "GET" && matches!(req.path.as_str(), "/health" | "/v1/health"))
}

/// Extract `<token>` from an `Authorization: Bearer <token>` header (case-insensitive scheme).
pub(crate) fn extract_bearer_token(value: &str) -> Option<&str> {
    let (scheme, rest) = value.trim().split_once(|c: char| c.is_ascii_whitespace())?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim();
    (!token.is_empty()).then_some(token)
}

/// Constant-time byte slice equality scanning all bytes of `expected` without short-circuiting.
pub(crate) fn constant_time_eq(candidate: &[u8], expected: &[u8]) -> bool {
    let mut diff = candidate.len() ^ expected.len();
    for (i, &eb) in expected.iter().enumerate() {
        let cb = candidate.get(i).copied().unwrap_or(0);
        diff |= usize::from(cb ^ eb);
    }
    std::hint::black_box(diff) == 0
}

/// Extract the lowercased host portion (without optional `:port` or IPv6 brackets) from an HTTP
/// `Host` header value. Returns `None` on malformed values.
pub(crate) fn extract_host_portion(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty()
        || s.contains(char::is_whitespace)
        || s.contains('@')
        || s.contains('/')
        || s.contains('\\')
    {
        return None;
    }
    if let Some(rest) = s.strip_prefix('[') {
        let (ip, after) = rest.split_once(']')?;
        if ip.is_empty() {
            return None;
        }
        if !after.is_empty() {
            let port = after.strip_prefix(':')?;
            if port.parse::<u16>().is_err() {
                return None;
            }
        }
        Some(ip.to_ascii_lowercase())
    } else if let Some((host, port)) = s.rsplit_once(':') {
        if host.is_empty() || host.contains(':') {
            return None;
        }
        if port.parse::<u16>().is_err() {
            return None;
        }
        Some(host.to_ascii_lowercase())
    } else {
        Some(s.to_ascii_lowercase())
    }
}

/// Normalize an operator-configured allowlist entry (accepts bare IPv6 like `::1`, bracketed
/// `[::1]`, or `host[:port]`).
fn normalize_allowed_host(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.parse::<std::net::IpAddr>().is_ok() {
        return Some(s.to_ascii_lowercase());
    }
    extract_host_portion(s)
}

/// Decode percent-encoded `%XX` UTF-8 sequences in a URL path segment (e.g. `org%2Fmodel`).
pub(crate) fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
