//! OpenAI `tools`/`tool_choice` validation and Qwen4 `<tool_call>` parsing (XML + JSON fallback,
//! schema-aware parameter coercion, buffered and incremental streaming).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Result, TokenizerError};
use serde_json::{Map, Value};

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";

/// OpenAI `tool_choice` directive controlling Qwen4 tool prompt rendering and output parsing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    /// Suppress `<tools>` prompt injection and disable output `<tool_call>` parsing.
    None,
    /// Model chooses whether to call any provided function (default).
    #[default]
    Auto,
    /// Prompt-guided requirement to invoke at least one provided function.
    Required,
    /// Prompt-guided requirement to invoke the named function (filters `<tools>` schema list).
    Function(String),
}

/// Return `true` when `name` matches OpenAI's function name syntax (`^[a-zA-Z0-9_-]{1,64}$`).
pub fn is_valid_function_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Extract the function name from an OpenAI tool definition object.
pub fn tool_function_name(tool: &Value) -> Option<&str> {
    let obj = tool.as_object()?;
    if let Some(func) = obj.get("function").and_then(Value::as_object) {
        return func.get("name").and_then(Value::as_str);
    }
    obj.get("name").and_then(Value::as_str)
}

/// Validate an optional OpenAI `tools` JSON field (`null`/absent or array of function tool objects).
pub fn validate_tools(tools_val: Option<&Value>) -> Result<Option<Vec<Value>>> {
    let Some(val) = tools_val else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| TokenizerError::InvalidInput("tools must be an array".into()))?;
    for (idx, item) in arr.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            TokenizerError::InvalidInput(format!("tools[{idx}] must be a JSON object"))
        })?;
        match obj.get("type").and_then(Value::as_str) {
            Some("function") => {}
            Some(other) => {
                return Err(TokenizerError::InvalidInput(format!(
                    "tools[{idx}].type must be \"function\", got {other:?}"
                )));
            }
            None => {
                return Err(TokenizerError::InvalidInput(format!(
                    "tools[{idx}].type is required and must be \"function\""
                )));
            }
        }
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                TokenizerError::InvalidInput(format!("tools[{idx}].function must be a JSON object"))
            })?;
        let name = func.get("name").and_then(Value::as_str).unwrap_or("");
        if !is_valid_function_name(name) {
            return Err(TokenizerError::InvalidInput(format!(
                "tools[{idx}].function.name must match ^[a-zA-Z0-9_-]{{1,64}}$, got {name:?}"
            )));
        }
        if let Some(desc) = func.get("description") {
            if !desc.is_string() {
                return Err(TokenizerError::InvalidInput(format!(
                    "tools[{idx}].function.description must be a string"
                )));
            }
        }
        if let Some(params) = func.get("parameters") {
            if !params.is_object() {
                return Err(TokenizerError::InvalidInput(format!(
                    "tools[{idx}].function.parameters must be a JSON object"
                )));
            }
        }
        if let Some(strict) = func.get("strict") {
            if !strict.is_boolean() && !strict.is_null() {
                return Err(TokenizerError::InvalidInput(format!(
                    "tools[{idx}].function.strict must be a boolean or null"
                )));
            }
        }
    }
    Ok(Some(arr.clone()))
}

/// Parse and validate OpenAI `tool_choice` against the request's `tools` list.
pub fn parse_tool_choice(val: Option<&Value>, tools: Option<&[Value]>) -> Result<ToolChoice> {
    let Some(v) = val else {
        return Ok(ToolChoice::Auto);
    };
    if v.is_null() {
        return Ok(ToolChoice::Auto);
    }
    let tools_slice = tools.unwrap_or(&[]);
    if let Some(s) = v.as_str() {
        return match s {
            "none" => Ok(ToolChoice::None),
            "auto" => Ok(ToolChoice::Auto),
            "required" => {
                if tools_slice.is_empty() {
                    return Err(TokenizerError::InvalidInput(
                        "tool_choice \"required\" requires a non-empty tools array".into(),
                    ));
                }
                Ok(ToolChoice::Required)
            }
            other => Err(TokenizerError::InvalidInput(format!(
                "unsupported tool_choice {other:?}; expected \"none\", \"auto\", \"required\", or a function object"
            ))),
        };
    }
    let obj = v.as_object().ok_or_else(|| {
        TokenizerError::InvalidInput(
            "tool_choice must be \"none\", \"auto\", \"required\", or a function object".into(),
        )
    })?;
    if obj.get("type").and_then(Value::as_str) != Some("function") {
        return Err(TokenizerError::InvalidInput(
            "tool_choice object must have type \"function\"".into(),
        ));
    }
    let name = obj
        .get("function")
        .and_then(Value::as_object)
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if !is_valid_function_name(name) {
        return Err(TokenizerError::InvalidInput(format!(
            "tool_choice.function.name must match ^[a-zA-Z0-9_-]{{1,64}}$, got {name:?}"
        )));
    }
    let found = tools_slice
        .iter()
        .any(|t| tool_function_name(t) == Some(name));
    if !found {
        return Err(TokenizerError::InvalidInput(format!(
            "tool_choice function {name:?} is not present in tools"
        )));
    }
    Ok(ToolChoice::Function(name.to_string()))
}

/// Per-function parameter JSON Schema types and allowed function filter used for tool-call parsing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolSchemaHints {
    param_types: HashMap<String, HashMap<String, String>>,
    allowed_functions: Option<Vec<String>>,
    require_tool_call: bool,
}

impl ToolSchemaHints {
    /// Extract parameter schema types and declared function names from OpenAI `tools`.
    pub fn from_tools(tools: Option<&[Value]>) -> Self {
        Self::from_tools_with_choice(tools, &ToolChoice::Auto)
    }

    /// Extract parameter schema types and enforce `tool_choice` function constraints.
    pub fn from_tools_with_choice(tools: Option<&[Value]>, choice: &ToolChoice) -> Self {
        let Some(list) = tools else {
            return Self::default();
        };
        let mut param_types: HashMap<String, HashMap<String, String>> =
            HashMap::with_capacity(list.len());
        let mut declared: Vec<String> = Vec::with_capacity(list.len());
        for tool in list {
            let func = tool.get("function").unwrap_or(tool);
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            if !declared.iter().any(|n| n == name) {
                declared.push(name.to_string());
            }
            let Some(props) = func
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
            else {
                continue;
            };
            let entry = param_types.entry(name.to_string()).or_default();
            for (k, prop) in props {
                if let Some(ty) = prop.get("type").and_then(Value::as_str) {
                    entry.insert(k.clone(), ty.to_string());
                }
            }
        }
        let allowed_functions = match choice {
            ToolChoice::Function(name) => Some(vec![name.clone()]),
            ToolChoice::None => Some(Vec::new()),
            ToolChoice::Auto | ToolChoice::Required => (!declared.is_empty()).then_some(declared),
        };
        let require_tool_call = matches!(choice, ToolChoice::Required | ToolChoice::Function(_));
        Self {
            param_types,
            allowed_functions,
            require_tool_call,
        }
    }

    /// Return `true` when `tool_choice` requires at least one qualifying tool call on normal stop.
    pub fn requires_tool_call(&self) -> bool {
        self.require_tool_call
    }

    /// Return `true` if `fn_name` is permitted to be finalized as a tool call.
    pub fn allows_function(&self, fn_name: &str) -> bool {
        match &self.allowed_functions {
            None => true,
            Some(allowed) => allowed.iter().any(|n| n == fn_name),
        }
    }

    fn is_string_param(&self, fn_name: &str, param_name: &str) -> bool {
        self.param_types
            .get(fn_name)
            .and_then(|m| m.get(param_name))
            .is_some_and(|ty| ty == "string")
    }
}

/// Format 12 random bytes as an OpenAI-compatible tool call ID (`call_<24_lowercase_hex>`).
pub fn format_tool_call_id(bytes: [u8; 12]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(29);
    out.push_str("call_");
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Return `true` when `id` matches `call_<24_lowercase_hex>` (exact length 29).
pub fn is_valid_tool_call_id(id: &str) -> bool {
    id.len() == 29
        && id
            .strip_prefix("call_")
            .is_some_and(|hex| hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

#[cfg(unix)]
fn read_urandom_12() -> std::io::Result<[u8; 12]> {
    use std::io::Read as _;
    let mut buf = [0u8; 12];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut buf)?;
    Ok(buf)
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub(crate) fn fallback_random_12() -> [u8; 12] {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let pid = u64::from(std::process::id());
    let mut state = (nanos as u64)
        ^ ((nanos >> 64) as u64).rotate_left(17)
        ^ pid.rotate_left(32)
        ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let a = splitmix64_next(&mut state);
    let b = splitmix64_next(&mut state);
    let mut out = [0u8; 12];
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..12].copy_from_slice(&b.to_le_bytes()[..4]);
    out
}

/// Generate a globally unique random tool call ID (`call_<24_lowercase_hex>`).
///
/// Reads 12 bytes from `/dev/urandom` on Unix and falls back to a `SystemTime` + PID +
/// `AtomicU64` SplitMix64 generator on non-Unix targets or I/O errors.
pub fn generate_tool_call_id() -> String {
    #[cfg(unix)]
    if let Ok(bytes) = read_urandom_12() {
        return format_tool_call_id(bytes);
    }
    format_tool_call_id(fallback_random_12())
}

/// One parsed OpenAI function tool call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Globally unique random call ID (`call_<24_lowercase_hex>`).
    pub id: String,
    /// Zero-based tool call index within this assistant turn.
    pub index: usize,
    /// Invoked function name.
    pub name: String,
    /// Compact JSON-encoded arguments object string.
    pub arguments: String,
}

/// Incremental event emitted by [`ToolCallStreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolCallStreamEvent {
    /// Ordinary assistant `content` text outside valid `<tool_call>...</tool_call>` blocks.
    Content(String),
    /// Completed parsed function tool call.
    ToolCall(ParsedToolCall),
}

/// Span-tagged incremental event emitted by [`ToolCallStreamParser::push_spanned`] and
/// [`ToolCallStreamParser::finish_spanned`], carrying half-open `[start, end)` byte offsets in
/// the post-thinking content stream fed into the parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpannedToolCallEvent {
    /// Start byte offset (inclusive) in the post-thinking content stream.
    pub start: usize,
    /// End byte offset (exclusive) in the post-thinking content stream.
    pub end: usize,
    /// Emitted content chunk or finalized tool call.
    pub event: ToolCallStreamEvent,
}

fn strip_single_edge_newlines(raw: &str) -> &str {
    let s = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn coerce_xml_param(raw: &str, force_string: bool) -> Value {
    let val = strip_single_edge_newlines(raw);
    if force_string {
        return Value::String(val.to_string());
    }
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Value::String(val.to_string());
    }
    serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(val.to_string()))
}

fn parse_qwen4_xml_call(
    inner: &str,
    index: usize,
    hints: &ToolSchemaHints,
) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    let after_fn_prefix = trimmed.strip_prefix("<function=")?;
    let fn_gt = after_fn_prefix.find('>')?;
    let name = after_fn_prefix[..fn_gt].trim();
    if name.is_empty() {
        return None;
    }
    let after_fn_open = &after_fn_prefix[fn_gt + 1..];
    let fn_close = after_fn_open.rfind("</function>")?;
    if !after_fn_open[fn_close + "</function>".len()..]
        .trim()
        .is_empty()
    {
        return None;
    }

    let mut rest = &after_fn_open[..fn_close];
    let mut args = Map::new();
    while !rest.trim().is_empty() {
        let trimmed_rest = rest.trim_start();
        let after_param_prefix = trimmed_rest.strip_prefix("<parameter=")?;
        let param_gt = after_param_prefix.find('>')?;
        let param_name = after_param_prefix[..param_gt].trim();
        if param_name.is_empty() {
            return None;
        }
        let after_param_open = &after_param_prefix[param_gt + 1..];
        let param_close = after_param_open.find("</parameter>")?;
        let raw_val = &after_param_open[..param_close];
        let coerced = coerce_xml_param(raw_val, hints.is_string_param(name, param_name));
        args.insert(param_name.to_string(), coerced);
        rest = &after_param_open[param_close + "</parameter>".len()..];
    }

    let arguments = serde_json::to_string(&Value::Object(args)).ok()?;
    Some(ParsedToolCall {
        id: generate_tool_call_id(),
        index,
        name: name.to_string(),
        arguments,
    })
}

fn parse_qwen3_json_call(inner: &str, index: usize) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name").and_then(Value::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match obj.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::Object(_)) => serde_json::to_string(obj.get("arguments")?).ok()?,
        Some(Value::String(s)) => {
            let st = s.trim();
            if st.is_empty() {
                "{}".to_string()
            } else {
                let parsed: Value = serde_json::from_str(st).ok()?;
                if !parsed.is_object() {
                    return None;
                }
                serde_json::to_string(&parsed).ok()?
            }
        }
        Some(_) => return None,
    };
    Some(ParsedToolCall {
        id: generate_tool_call_id(),
        index,
        name: name.to_string(),
        arguments,
    })
}

fn parse_tool_call_inner(
    inner: &str,
    index: usize,
    hints: &ToolSchemaHints,
) -> Option<ParsedToolCall> {
    let tc = parse_qwen4_xml_call(inner, index, hints)
        .or_else(|| parse_qwen3_json_call(inner, index))?;
    hints.allows_function(&tc.name).then_some(tc)
}

/// Locate the closing `</tool_call>` delimiter in `buf` (content after `<tool_call>`).
///
/// For JSON payloads (`{...}`), literal `</tool_call>` substrings inside quoted JSON strings are
/// ignored until the root JSON object closes (or an illegal `<` closes a malformed non-string gap).
fn find_tool_call_close_tag(buf: &str) -> Option<usize> {
    let trimmed = buf.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    let trimmed_off = buf.len() - trimmed.len();
    if !trimmed.starts_with('{') {
        return buf.find(CLOSE_TAG);
    }
    let bytes = trimmed.as_bytes();
    let close_bytes = CLOSE_TAG.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let after = trimmed_off + i + 1;
                    return buf[after..].find(CLOSE_TAG).map(|rel| after + rel);
                }
            }
            b'<' if bytes[i..].starts_with(close_bytes) => {
                return Some(trimmed_off + i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Incremental streaming parser extracting `<tool_call>...</tool_call>` blocks from assistant
/// `content` (applied strictly AFTER `ThinkingStreamSplitter` so `<think>` content is untouched).
pub struct ToolCallStreamParser {
    enabled: bool,
    in_tool_call: bool,
    buf: String,
    buf_start: usize,
    open_start: usize,
    next_index: usize,
    has_non_ws_content: bool,
    deferred_ws: Vec<SpannedToolCallEvent>,
    hints: ToolSchemaHints,
}

impl ToolCallStreamParser {
    /// Construct a new streaming parser (`enabled = false` passes all text through untouched).
    pub fn new(enabled: bool, hints: ToolSchemaHints) -> Self {
        Self {
            enabled,
            in_tool_call: false,
            buf: String::new(),
            buf_start: 0,
            open_start: 0,
            next_index: 0,
            has_non_ws_content: false,
            deferred_ws: Vec::new(),
            hints,
        }
    }

    /// Number of finalized tool calls emitted so far.
    pub fn tool_call_count(&self) -> usize {
        self.next_index
    }

    fn push_content_event(
        &mut self,
        start: usize,
        end: usize,
        text: String,
        events: &mut Vec<SpannedToolCallEvent>,
    ) {
        if self.has_non_ws_content {
            events.push(SpannedToolCallEvent {
                start,
                end,
                event: ToolCallStreamEvent::Content(text),
            });
            return;
        }
        if text.trim().is_empty() {
            self.deferred_ws.push(SpannedToolCallEvent {
                start,
                end,
                event: ToolCallStreamEvent::Content(text),
            });
            return;
        }
        self.has_non_ws_content = true;
        events.append(&mut self.deferred_ws);
        events.push(SpannedToolCallEvent {
            start,
            end,
            event: ToolCallStreamEvent::Content(text),
        });
    }

    /// Feed a newly emitted assistant `content` chunk and return span-tagged events.
    pub fn push_spanned(&mut self, piece: &str) -> Vec<SpannedToolCallEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        if !self.enabled {
            let start = self.buf_start;
            let end = start + piece.len();
            self.buf_start = end;
            return vec![SpannedToolCallEvent {
                start,
                end,
                event: ToolCallStreamEvent::Content(piece.to_string()),
            }];
        }
        self.buf.push_str(piece);
        let mut events = Vec::new();

        loop {
            if !self.in_tool_call {
                if let Some(pos) = self.buf.find(OPEN_TAG) {
                    if pos > 0 {
                        let start = self.buf_start;
                        let end = start + pos;
                        let text = self.buf[..pos].to_string();
                        self.push_content_event(start, end, text, &mut events);
                    }
                    self.open_start = self.buf_start + pos;
                    let drain = pos + OPEN_TAG.len();
                    self.buf.drain(..drain);
                    self.buf_start += drain;
                    self.in_tool_call = true;
                    continue;
                }
                let hold = trailing_tag_prefix_len(&self.buf, OPEN_TAG);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    let start = self.buf_start;
                    let end = start + emit_len;
                    let text = self.buf[..emit_len].to_string();
                    self.buf.drain(..emit_len);
                    self.buf_start = end;
                    self.push_content_event(start, end, text, &mut events);
                }
                break;
            }

            if let Some(pos) = find_tool_call_close_tag(&self.buf) {
                let inner = self.buf[..pos].to_string();
                let drain = pos + CLOSE_TAG.len();
                let close_end = self.buf_start + drain;
                self.buf.drain(..drain);
                self.buf_start = close_end;
                self.in_tool_call = false;
                if let Some(tc) = parse_tool_call_inner(&inner, self.next_index, &self.hints) {
                    self.next_index += 1;
                    events.push(SpannedToolCallEvent {
                        start: self.open_start,
                        end: close_end,
                        event: ToolCallStreamEvent::ToolCall(tc),
                    });
                } else {
                    let raw = format!("{OPEN_TAG}{inner}{CLOSE_TAG}");
                    self.push_content_event(self.open_start, close_end, raw, &mut events);
                }
                continue;
            }
            break;
        }
        events
    }

    /// Feed a newly emitted assistant `content` chunk and return parsed content/tool-call events.
    pub fn push(&mut self, piece: &str) -> Vec<ToolCallStreamEvent> {
        self.push_spanned(piece)
            .into_iter()
            .map(|ev| ev.event)
            .collect()
    }

    /// Flush any remaining buffered bytes at end-of-stream with exact content byte spans.
    pub fn finish_spanned(&mut self) -> Vec<SpannedToolCallEvent> {
        let mut events = Vec::new();
        if self.in_tool_call {
            self.in_tool_call = false;
            let tail = std::mem::take(&mut self.buf);
            let end = self.buf_start + tail.len();
            self.buf_start = end;
            self.push_content_event(
                self.open_start,
                end,
                format!("{OPEN_TAG}{tail}"),
                &mut events,
            );
        } else if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            let start = self.buf_start;
            let end = start + tail.len();
            self.buf_start = end;
            self.push_content_event(start, end, tail, &mut events);
        }
        if self.next_index == 0 {
            events.append(&mut self.deferred_ws);
        } else {
            self.deferred_ws.clear();
        }
        events
    }

    /// Flush any remaining buffered bytes at end-of-stream (unclosed `<tool_call>` falls back to
    /// ordinary text so `max_tokens` truncation never drops content).
    pub fn finish(&mut self) -> Vec<ToolCallStreamEvent> {
        self.finish_spanned()
            .into_iter()
            .map(|ev| ev.event)
            .collect()
    }
}

fn trailing_tag_prefix_len(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let start = buf.len() - k;
        if buf.is_char_boundary(start) && tag.starts_with(&buf[start..]) {
            return k;
        }
    }
    0
}

/// Non-streaming parser returning `(remaining_content, parsed_tool_calls, kept_content_spans)`.
///
/// Each `(start, end)` in `kept_content_spans` is a half-open byte range in `content` retained in
/// `remaining_content`. When `remaining_content` is normalized to `""` (pure whitespace alongside
/// parsed tool calls), `kept_content_spans` is cleared so tool/whitespace logprobs are excluded.
pub fn parse_tool_calls_spanned(
    content: &str,
    hints: &ToolSchemaHints,
) -> (String, Vec<ParsedToolCall>, Vec<(usize, usize)>) {
    let mut parser = ToolCallStreamParser::new(true, hints.clone());
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut spans = Vec::new();
    for ev in parser
        .push_spanned(content)
        .into_iter()
        .chain(parser.finish_spanned())
    {
        match ev.event {
            ToolCallStreamEvent::Content(s) => {
                text.push_str(&s);
                spans.push((ev.start, ev.end));
            }
            ToolCallStreamEvent::ToolCall(tc) => calls.push(tc),
        }
    }
    if !calls.is_empty() && text.trim().is_empty() {
        text.clear();
        spans.clear();
    }
    (text, calls, spans)
}

/// Non-streaming convenience wrapper returning `(remaining_content, parsed_tool_calls)`.
///
/// When at least one tool call is parsed and the remaining text is pure whitespace (e.g. newlines
/// separating parallel `<tool_call>` blocks), `remaining_content` is normalized to `""`.
pub fn parse_tool_calls(content: &str, hints: &ToolSchemaHints) -> (String, Vec<ParsedToolCall>) {
    let (text, calls, _) = parse_tool_calls_spanned(content, hints);
    (text, calls)
}
