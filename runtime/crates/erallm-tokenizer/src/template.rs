//! Qwen4 official chat template renderer (`enable_thinking`, `reasoning_effort`,
//! `preserve_thinking`, XML tool calls) and incremental `<think>...</think>` SSE splitter.

use crate::error::{Result, TokenizerError};
use serde_json::{json, Map, Value};

use crate::tool_calls::{tool_function_name, ToolChoice};

/// Thinking & formatting options for [`render_qwen4_chat_template`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ChatOptions {
    /// Explicit thinking switch (`Some(true)` / `Some(false)` / `None` default).
    pub enable_thinking: Option<bool>,
    /// Reasoning effort level (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, `"off"`).
    pub reasoning_effort: Option<String>,
    /// Whether assistant `reasoning_content` from earlier turns is preserved.
    pub preserve_thinking: bool,
    /// Append `<|im_start|>assistant\n<think>` (or `<think></think>` when off).
    pub add_generation_prompt: bool,
    /// Tool selection directive (`auto` default).
    pub tool_choice: ToolChoice,
    /// Optional additional system instruction appended to the leading system block
    /// (e.g. `response_format` JSON schema prompt contract).
    pub extra_system_instruction: Option<String>,
}

impl Default for Qwen4ChatOptions {
    fn default() -> Self {
        Self {
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            add_generation_prompt: true,
            tool_choice: ToolChoice::Auto,
            extra_system_instruction: None,
        }
    }
}

/// Output of [`render_qwen4_chat_template`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedChatPrompt {
    /// Rendered prompt text ready for `BpeTokenizer::encode(..., true)`.
    pub prompt: String,
    /// Resolved reasoning effort string (`"xhigh"`, `"high"`, `"low"`, or `"off"`).
    pub effort: String,
    /// `true` iff `effort != "off"`.
    pub thinking_enabled: bool,
}

/// Extract Qwen4 thinking options from an OpenAI `/v1/chat/completions` JSON request,
/// checking top-level fields, `extra_body`, `chat_template_kwargs`, and `extra_body.chat_template_kwargs`.
pub fn parse_chat_options(req: &Value) -> Result<Qwen4ChatOptions> {
    let mut enable_thinking: Option<bool> = None;
    let mut reasoning_effort: Option<String> = None;
    let mut preserve_thinking: Option<bool> = None;

    let sources: [Option<&Map<String, Value>>; 4] = [
        req.as_object(),
        req.get("extra_body").and_then(Value::as_object),
        req.get("chat_template_kwargs").and_then(Value::as_object),
        req.get("extra_body")
            .and_then(|v| v.get("chat_template_kwargs"))
            .and_then(Value::as_object),
    ];

    for src in sources.into_iter().flatten() {
        if let Some(v) = src.get("enable_thinking") {
            if v.is_null() {
                enable_thinking = None;
            } else if let Some(b) = v.as_bool() {
                enable_thinking = Some(b);
            } else {
                return Err(TokenizerError::Tokenizer(format!(
                    "Unexpected enable_thinking {v}. Expected true, false or none."
                )));
            }
        }
        if let Some(v) = src.get("reasoning_effort") {
            if v.is_null() {
                reasoning_effort = None;
            } else if let Some(s) = v.as_str() {
                reasoning_effort = Some(normalize_reasoning_effort(s).to_string());
            } else {
                return Err(TokenizerError::Tokenizer(format!(
                    "Unexpected reasoning effort {v}. Supported efforts are none, minimal, low, medium, high, xhigh, max and off."
                )));
            }
        }
        if let Some(v) = src.get("preserve_thinking") {
            if v.is_null() {
                preserve_thinking = None;
            } else if let Some(b) = v.as_bool() {
                preserve_thinking = Some(b);
            } else {
                return Err(TokenizerError::Tokenizer(format!(
                    "Unexpected preserve_thinking {v}. Expected true, false or none."
                )));
            }
        }
    }

    Ok(Qwen4ChatOptions {
        enable_thinking,
        reasoning_effort,
        preserve_thinking: preserve_thinking.unwrap_or(true),
        add_generation_prompt: true,
        tool_choice: ToolChoice::Auto,
        extra_system_instruction: None,
    })
}

/// Map OpenAI 7-level effort names (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`)
/// plus `off` onto the Qwen4 template levels (`off`, `low`, `high`, `xhigh`), trimming ASCII
/// whitespace and matching ASCII case-insensitively. Unknown values pass through trimmed for
/// template validation.
pub fn normalize_reasoning_effort(effort: &str) -> &str {
    let trimmed = effort.trim();
    if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
        "off"
    } else if trimmed.eq_ignore_ascii_case("minimal") || trimmed.eq_ignore_ascii_case("low") {
        "low"
    } else if trimmed.eq_ignore_ascii_case("medium") || trimmed.eq_ignore_ascii_case("high") {
        "high"
    } else if trimmed.eq_ignore_ascii_case("xhigh") || trimmed.eq_ignore_ascii_case("max") {
        "xhigh"
    } else {
        trimmed
    }
}

/// Resolve `reasoning_effort` + `enable_thinking` matching the Qwen4 Jinja template verbatim,
/// accepting all 7 OpenAI `reasoning_effort` levels (`none`, `minimal`, `low`, `medium`, `high`,
/// `xhigh`, `max`) plus `off`.
pub fn resolve_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<String> {
    let normalized = reasoning_effort.map(normalize_reasoning_effort);
    if let Some(re) = normalized {
        if !matches!(re, "xhigh" | "high" | "low" | "off") {
            return Err(TokenizerError::Tokenizer(format!(
                "Unexpected reasoning effort {re}. Supported efforts are none, minimal, low, medium, high, xhigh, max and off."
            )));
        }
    }
    match enable_thinking {
        None => Ok(normalized.unwrap_or("high").to_string()),
        Some(true) => {
            if normalized == Some("off") {
                return Err(TokenizerError::Tokenizer(
                    "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
                        .into(),
                ));
            }
            Ok(normalized.unwrap_or("high").to_string())
        }
        Some(false) => {
            if let Some(re) = normalized {
                if re != "off" {
                    return Err(TokenizerError::Tokenizer(format!(
                        "Conflicting thinking settings: enable_thinking=false with reasoning_effort={re}."
                    )));
                }
            }
            Ok("off".to_string())
        }
    }
}

fn render_content_value(content: Option<&Value>) -> Result<String> {
    let Some(v) = content else {
        return Ok(String::new());
    };
    if v.is_null() {
        return Ok(String::new());
    }
    if let Some(s) = v.as_str() {
        return Ok(s.to_string());
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push_str(s);
            } else if let Some(obj) = item.as_object() {
                match obj.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    Some(other) => {
                        return Err(TokenizerError::InvalidInput(format!(
                            "unsupported content part type {other:?}: only text content parts are supported; multimodal inputs (image/audio/video) are not supported by this text-only runtime"
                        )));
                    }
                    None => {
                        return Err(TokenizerError::InvalidInput(
                            "content part object is missing string \"type\"; only text content parts are supported; multimodal inputs (image/audio/video) are not supported by this text-only runtime"
                                .into(),
                        ));
                    }
                }
            } else {
                return Err(TokenizerError::InvalidInput(format!(
                    "Unexpected content part {item}. Only text content parts are supported."
                )));
            }
        }
        return Ok(out);
    }
    Ok(v.to_string())
}

fn render_reasoning_value(reasoning: Option<&Value>) -> String {
    let Some(v) = reasoning else {
        return String::new();
    };
    if v.is_null() {
        return String::new();
    }
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push_str(s);
            } else if let Some(obj) = item.as_object() {
                match obj.get("type").and_then(Value::as_str) {
                    None | Some("text") => {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    _ => out.push_str(&item.to_string()),
                }
            } else {
                out.push_str(&item.to_string());
            }
        }
        return out;
    }
    v.to_string()
}

fn to_python_json(v: &Value) -> String {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            serde_json::to_string(v).unwrap_or_else(|_| v.to_string())
        }
        Value::Array(arr) => {
            let mut s = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&to_python_json(item));
            }
            s.push(']');
            s
        }
        Value::Object(map) => {
            let mut s = String::from("{");
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&serde_json::to_string(k).unwrap_or_else(|_| format!("{k:?}")));
                s.push_str(": ");
                s.push_str(&to_python_json(val));
            }
            s.push('}');
            s
        }
    }
}

fn escape_json_delimiters(json: &str) -> String {
    if !json.contains(['<', '>']) {
        return json.to_string();
    }
    let mut out = String::with_capacity(json.len() + 16);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_tools_xml(tools: &[Value]) -> Result<String> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let obj = tool.as_object().ok_or_else(|| {
            TokenizerError::Tokenizer(format!(
                "Unexpected tool spec {tool}. Expected a function schema dict."
            ))
        })?;
        let rendered = if obj.get("type").and_then(Value::as_str) == Some("function")
            && obj.contains_key("function")
        {
            to_python_json(tool)
        } else if let Some(func) = obj.get("function") {
            to_python_json(&json!({"type": "function", "function": func}))
        } else {
            to_python_json(&json!({"type": "function", "function": tool}))
        };
        out.push_str(&escape_json_delimiters(&rendered));
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    Ok(out)
}

fn render_tool_calls_xml(tool_calls: &[Value]) -> Result<String> {
    let mut out = String::new();
    for tc in tool_calls {
        let (name, args_v) = if let Some(func) = tc.get("function").and_then(Value::as_object) {
            (
                func.get("name").and_then(Value::as_str).unwrap_or(""),
                func.get("arguments"),
            )
        } else {
            (
                tc.get("name").and_then(Value::as_str).unwrap_or(""),
                tc.get("arguments"),
            )
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        if let Some(av) = args_v {
            if let Some(map) = av.as_object() {
                for (k, v) in map {
                    out.push_str("<parameter=");
                    out.push_str(k);
                    out.push_str(">\n");
                    if let Some(s) = v.as_str() {
                        out.push_str(s);
                    } else {
                        out.push_str(&v.to_string());
                    }
                    out.push_str("\n</parameter>\n");
                }
            } else if !av.is_null() {
                if let Some(s) = av.as_str() {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        let parsed: Value = serde_json::from_str(trimmed).map_err(|_| {
                            TokenizerError::Tokenizer(
                                "Unexpected argument types. Expected dict.".into(),
                            )
                        })?;
                        let map = parsed.as_object().ok_or_else(|| {
                            TokenizerError::Tokenizer(
                                "Unexpected argument types. Expected dict.".into(),
                            )
                        })?;
                        for (k, v) in map {
                            out.push_str("<parameter=");
                            out.push_str(k);
                            out.push_str(">\n");
                            if let Some(sv) = v.as_str() {
                                out.push_str(sv);
                            } else {
                                out.push_str(&v.to_string());
                            }
                            out.push_str("\n</parameter>\n");
                        }
                    }
                } else {
                    return Err(TokenizerError::Tokenizer(
                        "Unexpected argument types. Expected dict.".into(),
                    ));
                }
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

fn value_to_call_id(v: &Value) -> Option<String> {
    if v.is_null() {
        None
    } else if let Some(s) = v.as_str() {
        Some(s.to_string())
    } else {
        Some(v.to_string())
    }
}

fn flush_pending_tools<'a>(
    ordered: &mut Vec<&'a Value>,
    pending: &mut Vec<(Option<usize>, &'a Value)>,
    unresolved: &mut bool,
) {
    if !pending.is_empty() {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, m) in pending.drain(..) {
            ordered.push(m);
        }
        *unresolved = false;
    }
}

fn order_chat_messages(messages: &[Value]) -> Vec<&Value> {
    let mut ordered: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &Value)> = Vec::new();
    let mut unresolved = false;

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "tool" {
            flush_pending_tools(&mut ordered, &mut pending, &mut unresolved);
            if role == "assistant" {
                call_ids.clear();
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(cid) = tc.get("id").and_then(value_to_call_id) {
                            call_ids.push(cid);
                        }
                    }
                }
            }
            ordered.push(msg);
        } else {
            if let Some(cv) = msg.get("content") {
                if let Some(arr) = cv.as_array() {
                    for part in arr {
                        let ok = part.is_string()
                            || part.as_object().is_some_and(|o| {
                                o.get("type").and_then(Value::as_str) == Some("text")
                            });
                        if !ok {
                            unresolved = true;
                        }
                    }
                } else if !cv.is_null() && !cv.is_string() {
                    unresolved = true;
                }
            }
            let cid = msg.get("tool_call_id").and_then(value_to_call_id);
            let pos = cid
                .as_deref()
                .and_then(|id| call_ids.iter().position(|c| c == id));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg));
        }
    }
    flush_pending_tools(&mut ordered, &mut pending, &mut unresolved);
    ordered
}

fn render_single_message(msg: &Value, drop_thinking: bool, out: &mut String) -> Result<()> {
    let raw_role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    let role = if raw_role == "developer" {
        "system"
    } else {
        raw_role
    };
    match role {
        "system" | "user" => {
            let c = render_content_value(msg.get("content"))?;
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(&c);
            out.push_str("<|im_end|>\n");
        }
        "assistant" => {
            let reasoning = if drop_thinking {
                String::new()
            } else if let Some(rc) = msg.get("reasoning_content") {
                render_reasoning_value(Some(rc)).trim().to_string()
            } else if let Some(r) = msg.get("reasoning") {
                render_reasoning_value(Some(r)).trim().to_string()
            } else {
                String::new()
            };
            let content = render_content_value(msg.get("content"))?.trim().to_string();
            out.push_str("<|im_start|>assistant\n<think>");
            out.push_str(&reasoning);
            out.push_str("</think>");
            out.push_str(&content);
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                if !tcs.is_empty() {
                    out.push_str(&render_tool_calls_xml(tcs)?);
                }
            }
            out.push_str("<|im_end|>\n");
        }
        "tool" => {
            let c = render_content_value(msg.get("content"))?;
            out.push_str("<|im_start|>tool\n");
            out.push_str(&c);
            out.push_str("\n<|im_end|>\n");
        }
        _ => {
            return Err(TokenizerError::Tokenizer(format!(
                "Unexpected message role {raw_role}. Supported roles are system, developer, user, assistant and tool."
            )));
        }
    }
    Ok(())
}

/// Render OpenAI `messages` + optional `tools` using the Qwen4-35B-A3B Jinja chat template.
pub fn render_qwen4_chat_template(
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &Qwen4ChatOptions,
) -> Result<RenderedChatPrompt> {
    let effort = resolve_reasoning_effort(opts.enable_thinking, opts.reasoning_effort.as_deref())?;
    let mut out = String::new();

    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(&effort);
    out.push('.');
    match &opts.tool_choice {
        ToolChoice::None => {}
        ToolChoice::Auto => {
            if let Some(ts) = tools {
                if !ts.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(&render_tools_xml(ts)?);
                }
            }
        }
        ToolChoice::Required => {
            let ts = tools.unwrap_or(&[]);
            if ts.is_empty() {
                return Err(TokenizerError::InvalidInput(
                    "tool_choice \"required\" requires a non-empty tools array".into(),
                ));
            }
            out.push_str("\n\n");
            out.push_str(&render_tools_xml(ts)?);
            out.push_str("\n\nYou must call at least one provided function.");
        }
        ToolChoice::Function(name) => {
            let filtered: Vec<Value> = tools
                .unwrap_or(&[])
                .iter()
                .filter(|t| tool_function_name(t) == Some(name.as_str()))
                .cloned()
                .collect();
            if filtered.is_empty() {
                return Err(TokenizerError::InvalidInput(format!(
                    "tool_choice function {name:?} is not present in tools"
                )));
            }
            out.push_str("\n\n");
            out.push_str(&render_tools_xml(&filtered)?);
            out.push_str("\n\nYou must call the function `");
            out.push_str(name);
            out.push_str("`.");
        }
    }
    if let Some(instr) = opts.extra_system_instruction.as_deref() {
        if !instr.is_empty() {
            out.push_str("\n\n");
            out.push_str(instr);
        }
    }
    out.push_str("<|im_end|>\n");

    let ordered = order_chat_messages(messages);

    let mut last_user: isize = -1;
    if !opts.preserve_thinking {
        for (idx, msg) in ordered.iter().enumerate() {
            if msg.get("role").and_then(Value::as_str) == Some("user") {
                last_user = idx as isize;
            }
        }
    }

    for (idx, msg) in ordered.iter().enumerate() {
        let drop_thinking = !opts.preserve_thinking && (idx as isize) < last_user;
        render_single_message(msg, drop_thinking, &mut out)?;
    }

    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }

    let thinking_enabled = effort != "off";
    Ok(RenderedChatPrompt {
        prompt: out,
        effort,
        thinking_enabled,
    })
}

/// Split a completed assistant output into `(reasoning_content, content)`.
pub fn split_thinking_output(raw: &str, thinking_enabled: bool) -> (Option<String>, String) {
    if !thinking_enabled {
        return (None, raw.to_string());
    }
    let body = raw.strip_prefix("<think>").unwrap_or(raw);
    if let Some(idx) = body.find("</think>") {
        let rc = body[..idx].to_string();
        let content = body[idx + "</think>".len()..].to_string();
        (Some(rc), content)
    } else {
        (Some(body.to_string()), String::new())
    }
}

/// Incremental SSE splitter separating `<think>...</think>` into `(reasoning_delta, content_delta)`.
pub struct ThinkingStreamSplitter {
    in_thinking: bool,
    saw_any: bool,
    buf: String,
}

impl ThinkingStreamSplitter {
    const CLOSE_TAG: &'static str = "</think>";
    const OPEN_TAG: &'static str = "<think>";

    /// Create a new splitter (`thinking_enabled = true` expects reasoning until `</think>`).
    pub fn new(thinking_enabled: bool) -> Self {
        Self {
            in_thinking: thinking_enabled,
            saw_any: false,
            buf: String::new(),
        }
    }

    /// Return `true` while the splitter has not yet seen the closing `</think>` delimiter.
    pub fn is_in_thinking(&self) -> bool {
        self.in_thinking
    }

    /// Feed a newly decoded string piece and return `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, piece: &str) -> (String, String) {
        if !self.in_thinking {
            return (String::new(), piece.to_string());
        }
        self.buf.push_str(piece);
        if !self.saw_any {
            if self.buf.len() < Self::OPEN_TAG.len() && Self::OPEN_TAG.starts_with(&self.buf) {
                return (String::new(), String::new());
            }
            if let Some(rest) = self.buf.strip_prefix(Self::OPEN_TAG) {
                self.buf = rest.to_string();
            }
            self.saw_any = true;
        }
        if let Some(idx) = self.buf.find(Self::CLOSE_TAG) {
            let reasoning = self.buf[..idx].to_string();
            let content = self.buf[idx + Self::CLOSE_TAG.len()..].to_string();
            self.buf.clear();
            self.in_thinking = false;
            return (reasoning, content);
        }
        let mut hold = 0usize;
        let max_k = self.buf.len().min(Self::CLOSE_TAG.len() - 1);
        for k in (1..=max_k).rev() {
            if self.buf.is_char_boundary(self.buf.len() - k)
                && Self::CLOSE_TAG.starts_with(&self.buf[self.buf.len() - k..])
            {
                hold = k;
                break;
            }
        }
        let emit_len = self.buf.len() - hold;
        let reasoning = self.buf[..emit_len].to_string();
        self.buf.drain(..emit_len);
        (reasoning, String::new())
    }

    /// Flush buffered tail at end-of-stream.
    pub fn finish(&mut self) -> (String, String) {
        if self.buf.is_empty() {
            return (String::new(), String::new());
        }
        let tail = std::mem::take(&mut self.buf);
        if self.in_thinking {
            (tail, String::new())
        } else {
            (String::new(), tail)
        }
    }
}
