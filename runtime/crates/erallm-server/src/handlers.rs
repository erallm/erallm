//! Thin OpenAI-compatible HTTP endpoint handlers delegating execution to [`crate::runner::CompletionRunner`].

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use erallm_runtime::{GenerationDefaults, SamplingParams, MAX_TOP_LOGPROBS};
use erallm_tokenizer::{
    parse_chat_options, parse_tool_choice, render_qwen4_chat_template, validate_tools, ToolChoice,
    ToolSchemaHints,
};
use serde_json::{json, Map, Value};

use crate::http::{
    write_error_with_cors, write_json_response_with_cors, write_openai_error, ErrorSpec,
};
use crate::response_format::{parse_response_format, ResponseFormat};
use crate::runner::{
    check_context_limit, write_context_exceeded_error, CompletionRunner, CompletionSpec,
    ContextLimitError, OutputKind,
};
use crate::security::{percent_decode, CorsHeaders};
use crate::ServerState;

const MAX_COMPLETION_LOGPROBS: usize = 5;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn next_id(prefix: &str) -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq}", now_unix_secs())
}

pub(crate) fn parse_stop_strings(v: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(val) = v else { return Ok(Vec::new()) };
    if val.is_null() {
        return Ok(Vec::new());
    }
    if let Some(s) = val.as_str() {
        return Ok(vec![s.to_string()]);
    }
    if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item.as_str().ok_or("stop array elements must be strings")?;
            out.push(s.to_string());
        }
        return Ok(out);
    }
    Err("stop must be a string, array of strings, or null".into())
}

fn parse_explicit_max_tokens(req: &Value) -> Result<Option<(usize, &'static str)>, String> {
    let pair = match req.get("max_completion_tokens") {
        Some(x) if !x.is_null() => Some((x, "max_completion_tokens")),
        _ => match req.get("max_tokens") {
            Some(x) if !x.is_null() => Some((x, "max_tokens")),
            _ => None,
        },
    };
    let Some((x, param)) = pair else {
        return Ok(None);
    };
    x.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| Some((n, param)))
        .ok_or_else(|| format!("{param} must be a non-negative integer, got {x}"))
}

fn parse_optional_f64(req: &Value, key: &str, default_val: f64) -> Result<f64, String> {
    match req.get(key) {
        None => Ok(default_val),
        Some(x) if x.is_null() => Ok(default_val),
        Some(x) => {
            let v = x
                .as_f64()
                .ok_or_else(|| format!("{key} must be a number, got {x}"))?;
            if !v.is_finite() {
                return Err(format!("{key} must be finite, got {x}"));
            }
            Ok(v)
        }
    }
}

fn narrow_checked_f32(key: &str, v: f64) -> Result<f32, String> {
    let f = v as f32;
    if !f.is_finite() {
        return Err(format!("{key} must be finite in f32 range, got {v}"));
    }
    Ok(f)
}

fn parse_repetition_penalty(req: &Value) -> Result<f32, String> {
    let raw = req
        .get("repetition_penalty")
        .filter(|v| !v.is_null())
        .or_else(|| {
            req.get("extra_body")
                .and_then(|e| e.get("repetition_penalty"))
                .filter(|v| !v.is_null())
        });
    let Some(v) = raw else {
        return Ok(1.0);
    };
    let n = v
        .as_f64()
        .ok_or_else(|| format!("repetition_penalty must be a number, got {v}"))?;
    if !n.is_finite() || n <= 0.0 {
        return Err(format!(
            "repetition_penalty must be finite and > 0.0, got {v}"
        ));
    }
    let f = narrow_checked_f32("repetition_penalty", n)?;
    if f <= 0.0 {
        return Err(format!(
            "repetition_penalty must be finite and > 0.0, got {v}"
        ));
    }
    Ok(f)
}

fn parse_chat_logprobs(req: &Value) -> Result<(bool, usize), String> {
    let logprobs = match req.get("logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => return Err(format!("logprobs must be a boolean, got {other}")),
    };
    let top_opt = match req.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(x) => {
            let n = x.as_u64().ok_or_else(|| {
                format!("top_logprobs must be an integer in 0..={MAX_TOP_LOGPROBS}, got {x}")
            })?;
            if n > MAX_TOP_LOGPROBS as u64 {
                return Err(format!(
                    "top_logprobs must be in 0..={MAX_TOP_LOGPROBS}, got {n}"
                ));
            }
            Some(n as usize)
        }
    };
    if top_opt.is_some() && !logprobs {
        return Err("top_logprobs requires logprobs=true".into());
    }
    Ok((logprobs, top_opt.unwrap_or(0)))
}

fn parse_completion_logprobs(req: &Value) -> Result<(bool, usize), String> {
    match req.get("logprobs") {
        None | Some(Value::Null) => Ok((false, 0)),
        Some(x) => {
            let n = x.as_u64().ok_or_else(|| {
                format!("logprobs for /v1/completions must be an integer in 0..={MAX_COMPLETION_LOGPROBS}, got {x}")
            })?;
            if n > MAX_COMPLETION_LOGPROBS as u64 {
                return Err(format!(
                    "logprobs for /v1/completions must be in 0..={MAX_COMPLETION_LOGPROBS}, got {n}"
                ));
            }
            Ok((true, n as usize))
        }
    }
}

/// Fresh per-request seed from the OS-keyed std hasher (never 0, which selects the fixed default).
fn os_random_seed() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut h = RandomState::new().build_hasher();
    h.write_u64(REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
    h.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    h.finish().max(1)
}

/// Explicit `seed` is reproducible; an omitted seed draws a fresh OS-random one per request.
fn parse_seed(req: &Value) -> Result<u64, String> {
    match req.get("seed") {
        None | Some(Value::Null) => Ok(os_random_seed()),
        Some(x) => x
            .as_u64()
            .or_else(|| x.as_i64().map(|i| i as u64))
            .ok_or_else(|| format!("seed must be an integer, got {x}")),
    }
}

/// `stream_options.include_usage`, `false` when absent (OpenAI default).
fn parse_include_usage(req: &Value) -> bool {
    req.get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Only `n == 1` is served; `n > 1` is rejected instead of silently returning one choice.
fn check_n(req: &Value) -> Result<(), String> {
    match req.get("n") {
        None | Some(Value::Null) => Ok(()),
        Some(x) => match x.as_u64() {
            Some(1) => Ok(()),
            Some(n) if n > 1 => Err(format!("n={n} is not supported (only n=1)")),
            _ => Err(format!("n must be a positive integer, got {x}")),
        },
    }
}

fn request_or_extra<'a>(req: &'a Value, key: &str) -> Option<&'a Value> {
    req.get(key).filter(|v| !v.is_null()).or_else(|| {
        req.get("extra_body")
            .and_then(|e| e.get(key))
            .filter(|v| !v.is_null())
    })
}

fn parse_top_k(req: &Value, default_val: usize) -> Result<usize, String> {
    let Some(x) = request_or_extra(req, "top_k") else {
        return Ok(default_val);
    };
    match (x.as_u64(), x.as_i64()) {
        (Some(k), _) => usize::try_from(k).map_err(|_| format!("top_k too large, got {x}")),
        // vLLM spelling for "disabled".
        (None, Some(-1)) => Ok(0),
        _ => Err(format!(
            "top_k must be -1 or a non-negative integer, got {x}"
        )),
    }
}

fn parse_min_p(req: &Value, default_val: f32) -> Result<f32, String> {
    let Some(x) = request_or_extra(req, "min_p") else {
        return Ok(default_val);
    };
    let v = x
        .as_f64()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| format!("min_p must be a number in [0.0, 1.0], got {x}"))?;
    narrow_checked_f32("min_p", v)
}

/// Extract `ignore_eos` from top-level request or `extra_body.ignore_eos` (used by `evalscope perf`).
pub fn parse_ignore_eos(req: &Value) -> bool {
    req.get("ignore_eos")
        .and_then(Value::as_bool)
        .or_else(|| {
            req.get("extra_body")
                .and_then(|e| e.get("ignore_eos"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false)
}

fn parse_sampling(
    req: &Value,
    defaults: &GenerationDefaults,
    max_tokens: usize,
    logprobs: bool,
    top_logprobs: usize,
) -> Result<SamplingParams, String> {
    check_n(req)?;
    // Omitted fields take the Checkpoint `generation_config.json` values, then the built-ins.
    let mut base = SamplingParams::default();
    base.temperature = 0.0;
    defaults.apply_to(&mut base);
    let temperature_f64 = parse_optional_f64(req, "temperature", f64::from(base.temperature))?;
    if !(0.0..=2.0).contains(&temperature_f64) {
        return Err(format!(
            "temperature must be finite in [0.0, 2.0], got {temperature_f64}"
        ));
    }
    let temperature = narrow_checked_f32("temperature", temperature_f64)?;
    let top_p_f64 = parse_optional_f64(req, "top_p", f64::from(base.top_p))?;
    if top_p_f64 <= 0.0 || top_p_f64 > 1.0 {
        return Err(format!(
            "top_p must be finite in (0.0, 1.0], got {top_p_f64}"
        ));
    }
    let top_p = narrow_checked_f32("top_p", top_p_f64)?;
    let repetition_penalty = parse_repetition_penalty(req)?;
    let presence_f64 = parse_optional_f64(req, "presence_penalty", 0.0)?;
    if !(-2.0..=2.0).contains(&presence_f64) {
        return Err(format!(
            "presence_penalty must be finite in [-2.0, 2.0], got {presence_f64}"
        ));
    }
    let presence_penalty = narrow_checked_f32("presence_penalty", presence_f64)?;
    let frequency_f64 = parse_optional_f64(req, "frequency_penalty", 0.0)?;
    if !(-2.0..=2.0).contains(&frequency_f64) {
        return Err(format!(
            "frequency_penalty must be finite in [-2.0, 2.0], got {frequency_f64}"
        ));
    }
    let frequency_penalty = narrow_checked_f32("frequency_penalty", frequency_f64)?;
    let ignore_eos = parse_ignore_eos(req);
    // Leave `stop_ids` empty so `GenerationDriver` / `CheckpointBundle::eos_token_ids()`
    // remains the single authoritative EOS source when `!ignore_eos`.
    let mut sampling = base;
    sampling.temperature = temperature;
    sampling.top_p = top_p;
    sampling.top_k = parse_top_k(req, sampling.top_k)?;
    sampling.min_p = parse_min_p(req, sampling.min_p)?;
    sampling.rng_seed = parse_seed(req)?;
    sampling.max_tokens = max_tokens;
    sampling.stop_ids = Vec::new();
    sampling.ignore_eos = ignore_eos;
    sampling.repetition_penalty = repetition_penalty;
    sampling.presence_penalty = presence_penalty;
    sampling.frequency_penalty = frequency_penalty;
    sampling.logprobs = logprobs;
    sampling.top_logprobs = top_logprobs;
    sampling.validate().map_err(|e| e.to_string())?;
    Ok(sampling)
}

fn model_card_json(state: &ServerState) -> Value {
    let mut card = Map::new();
    card.insert(
        "id".into(),
        Value::String(state.backend.served_name().to_string()),
    );
    card.insert("object".into(), Value::String("model".into()));
    card.insert("created".into(), json!(now_unix_secs()));
    card.insert("owned_by".into(), Value::String("erallm".into()));
    if let Some(ctx) = state.effective_max_model_len() {
        card.insert("max_model_len".into(), json!(ctx));
    }
    Value::Object(card)
}

pub(crate) fn handle_models_with_cors<W: Write>(
    stream: &mut W,
    state: &ServerState,
    cors: &CorsHeaders,
) {
    let payload = json!({
        "object": "list",
        "data": [model_card_json(state)]
    });
    write_json_response_with_cors(stream, 200, "OK", &payload, cors);
}

pub(crate) fn handle_model_by_id_with_cors<W: Write>(
    stream: &mut W,
    raw_id: &str,
    state: &ServerState,
    cors: &CorsHeaders,
) {
    let served = state.backend.served_name();
    let decoded = percent_decode(raw_id);
    let matched = !raw_id.is_empty() && (raw_id == served || decoded.as_deref() == Some(served));
    if matched {
        write_json_response_with_cors(stream, 200, "OK", &model_card_json(state), cors);
        return;
    }
    let display = decoded.as_deref().unwrap_or(raw_id);
    let msg = format!("The model '{display}' does not exist.");
    let spec = ErrorSpec {
        status: 404,
        reason: "Not Found",
        error_type: "not_found_error",
        param: None,
        code: Some("model_not_found"),
        message: &msg,
    };
    write_openai_error(stream, &spec, cors, &[]);
}

enum HandlerError {
    BadRequest(String),
    ContextExceeded(ContextLimitError),
}

impl From<String> for HandlerError {
    fn from(s: String) -> Self {
        Self::BadRequest(s)
    }
}

impl From<ContextLimitError> for HandlerError {
    fn from(e: ContextLimitError) -> Self {
        Self::ContextExceeded(e)
    }
}

fn write_handler_error<W: Write>(stream: &mut W, err: HandlerError, cors: &CorsHeaders) {
    match err {
        HandlerError::BadRequest(msg) => {
            write_error_with_cors(stream, 400, "Bad Request", &msg, cors);
        }
        HandlerError::ContextExceeded(ctx) => {
            write_context_exceeded_error(stream, ctx.param, &ctx.message, cors);
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn handle_completions<W: Write + Send>(
    stream: &mut W,
    body: &[u8],
    state: &ServerState,
) {
    let cors = state.default_cors_headers();
    handle_completions_with_context(stream, body, state, &cors, &|| false);
}

pub(crate) fn handle_completions_with_context<W: Write + Send>(
    stream: &mut W,
    body: &[u8],
    state: &ServerState,
    cors: &CorsHeaders,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_error_with_cors(
                stream,
                400,
                "Bad Request",
                &format!("invalid JSON body: {e}"),
                cors,
            );
            return;
        }
    };
    let spec = match build_completion_spec(&req, state) {
        Ok(s) => s,
        Err(e) => {
            write_handler_error(stream, e, cors);
            return;
        }
    };
    CompletionRunner::execute_with_context(state, spec, stream, cors, is_cancelled);
}

fn build_completion_spec(req: &Value, state: &ServerState) -> Result<CompletionSpec, HandlerError> {
    let (logprobs, top_logprobs) = parse_completion_logprobs(req)?;
    let stops = parse_stop_strings(req.get("stop"))?;
    let do_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = parse_include_usage(req);
    let echo = req.get("echo").and_then(Value::as_bool).unwrap_or(false);

    let tok = &state.tokenizer;
    let (prompt_ids, echo_text): (Vec<u32>, String) = match req.get("prompt") {
        Some(Value::String(s)) => (tok.encode(s, true), s.clone()),
        Some(Value::Array(arr)) if arr.is_empty() => {
            return Err("prompt array must not be empty".to_string().into());
        }
        Some(Value::Array(arr)) if arr[0].is_u64() => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_u64() {
                    Some(id) if id <= u64::from(u32::MAX) => ids.push(id as u32),
                    _ => {
                        return Err("prompt token array must contain u32 IDs".to_string().into());
                    }
                }
            }
            let txt = if echo {
                tok.decode(&ids, false)
            } else {
                String::new()
            };
            (ids, txt)
        }
        Some(Value::Array(arr)) if arr.len() == 1 && arr[0].is_string() => {
            let s = arr[0].as_str().unwrap_or("");
            (tok.encode(s, true), s.to_string())
        }
        Some(Value::Array(arr)) if arr.len() > 1 && (arr[0].is_string() || arr[0].is_array()) => {
            return Err(
                "batched prompts are not supported (send one prompt per request)"
                    .to_string()
                    .into(),
            );
        }
        _ => {
            return Err("prompt must be a string or token ID array"
                .to_string()
                .into());
        }
    };

    let explicit_max = parse_explicit_max_tokens(req)?;
    check_context_limit(
        state.effective_max_model_len(),
        prompt_ids.len(),
        explicit_max,
        "prompt",
    )?;
    let max_tokens = explicit_max
        .map(|(n, _)| n)
        .unwrap_or_else(|| state.default_max_tokens(prompt_ids.len(), 256));
    let sampling = parse_sampling(
        req,
        &state.generation_defaults,
        max_tokens,
        logprobs,
        top_logprobs,
    )?;
    Ok(CompletionSpec {
        req_id: next_id("cmpl"),
        created: now_unix_secs(),
        kind: OutputKind::TextCompletion {
            echo_text: echo.then_some(echo_text),
        },
        prompt_ids,
        sampling,
        stops,
        stream: do_stream,
        include_usage,
        tool_parsing: None,
        response_format: ResponseFormat::Text,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn handle_chat_completions<W: Write + Send>(
    stream: &mut W,
    body: &[u8],
    state: &ServerState,
) {
    let cors = state.default_cors_headers();
    handle_chat_completions_with_context(stream, body, state, &cors, &|| false);
}

pub(crate) fn handle_chat_completions_with_context<W: Write + Send>(
    stream: &mut W,
    body: &[u8],
    state: &ServerState,
    cors: &CorsHeaders,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_error_with_cors(
                stream,
                400,
                "Bad Request",
                &format!("invalid JSON body: {e}"),
                cors,
            );
            return;
        }
    };
    let spec = match build_chat_spec(&req, state) {
        Ok(s) => s,
        Err(e) => {
            write_handler_error(stream, e, cors);
            return;
        }
    };
    CompletionRunner::execute_with_context(state, spec, stream, cors, is_cancelled);
}

fn build_chat_spec(req: &Value, state: &ServerState) -> Result<CompletionSpec, HandlerError> {
    let messages = req
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| "messages must be a non-empty array".to_string())?;
    let tools_vec = validate_tools(req.get("tools")).map_err(|e| e.to_string())?;
    let tools_slice = tools_vec.as_deref();
    let tool_choice =
        parse_tool_choice(req.get("tool_choice"), tools_slice).map_err(|e| e.to_string())?;
    let response_format = parse_response_format(req.get("response_format"))?;
    let stops = parse_stop_strings(req.get("stop"))?;
    if response_format.requires_json_mask() {
        if matches!(tool_choice, ToolChoice::Required | ToolChoice::Function(_)) {
            return Err(
                "tool_choice \"required\" or named function cannot be combined with response_format json_object/json_schema"
                    .to_string()
                    .into(),
            );
        }
        if stops.iter().any(|s| !s.is_empty()) {
            return Err(
                "stop sequences cannot be combined with response_format json_object/json_schema"
                    .to_string()
                    .into(),
            );
        }
    }

    let mut chat_opts = parse_chat_options(req).map_err(|e| e.to_string())?;
    chat_opts.tool_choice = if response_format.requires_json_mask() {
        ToolChoice::None
    } else {
        tool_choice.clone()
    };
    chat_opts.extra_system_instruction = response_format.system_instruction();

    let rendered =
        render_qwen4_chat_template(messages, tools_slice, &chat_opts).map_err(|e| e.to_string())?;
    let (logprobs, top_logprobs) = parse_chat_logprobs(req)?;
    let prompt_ids = state.tokenizer.encode(&rendered.prompt, true);
    let explicit_max = parse_explicit_max_tokens(req)?;
    check_context_limit(
        state.effective_max_model_len(),
        prompt_ids.len(),
        explicit_max,
        "messages",
    )?;
    let max_tokens = explicit_max
        .map(|(n, _)| n)
        .unwrap_or_else(|| state.default_max_tokens(prompt_ids.len(), 1024));
    let sampling = parse_sampling(
        req,
        &state.generation_defaults,
        max_tokens,
        logprobs,
        top_logprobs,
    )?;
    let do_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = parse_include_usage(req);

    let tool_parsing = match (tools_slice, &tool_choice) {
        (Some(ts), tc)
            if !ts.is_empty()
                && *tc != ToolChoice::None
                && !response_format.requires_json_mask() =>
        {
            Some(ToolSchemaHints::from_tools_with_choice(Some(ts), tc))
        }
        _ => None,
    };

    Ok(CompletionSpec {
        req_id: next_id("chatcmpl"),
        created: now_unix_secs(),
        kind: OutputKind::ChatCompletion {
            thinking_enabled: rendered.thinking_enabled,
        },
        prompt_ids,
        sampling,
        stops,
        stream: do_stream,
        include_usage,
        tool_parsing,
        response_format,
    })
}
