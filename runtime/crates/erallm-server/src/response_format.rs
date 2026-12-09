//! OpenAI `response_format` (`text` / `json_object` / `json_schema`) parsing, HTTP 400 validation,
//! system-prompt contract generation, and caller-side JSON Schema subset validation.
//!
//! Capability boundary:
//! - Both `json_object` and `json_schema` (`strict: false`) enforce hard syntactic RFC 8259 JSON
//!   object grammar via `erallm_tokenizer::JsonObjectConstrainedMask`.
//! - `json_schema` with `strict: true` is rejected with HTTP 400 before SSE headers because full
//!   schema-compiled CFG/FSM decoding (`required`, `properties`, `enum`, `$ref`, `pattern`) is not
//!   grammar-enforced during streaming.

use erallm_runtime::LogitMask;
use erallm_tokenizer::JsonObjectConstrainedMask;
use serde_json::{Map, Value};

/// [`LogitMask`] adapter over the tokenizer-owned JSON object grammar (keeps `erallm-tokenizer`
/// free of `erallm-runtime` so both stay independent L1 crates).
pub struct JsonGrammarMask(pub JsonObjectConstrainedMask);

impl LogitMask for JsonGrammarMask {
    fn reset(&mut self) {
        self.0.reset();
    }

    fn allow_empty_fallback(&self) -> bool {
        self.0.allow_empty_fallback()
    }

    fn is_complete(&self) -> bool {
        self.0.is_complete()
    }

    fn mask_logits(&mut self, logits: &mut [f32]) {
        self.0.mask_logits(logits);
    }

    fn accept_token(&mut self, token_id: u32) {
        self.0.accept_token(token_id);
    }
}

const MAX_SCHEMA_DEPTH: usize = 32;

fn escape_prompt_delimiters(s: &str) -> String {
    if !s.contains(['<', '>']) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            _ => out.push(ch),
        }
    }
    out
}

/// Validated OpenAI `response_format.json_schema` descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonSchemaSpec {
    /// Required non-empty schema name.
    pub name: String,
    /// Optional human-readable schema description.
    pub description: Option<String>,
    /// Optional JSON Schema object.
    pub schema: Option<Map<String, Value>>,
    /// Always `false` for accepted requests (`strict: true` is rejected with HTTP 400).
    pub strict: bool,
}

/// Validated OpenAI `response_format` parameter.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ResponseFormat {
    /// Unconstrained text output (default).
    #[default]
    Text,
    /// Hard grammar-constrained RFC 8259 JSON object output.
    JsonObject,
    /// Hard grammar-constrained JSON object + schema prompt guidance + subset validation helper.
    JsonSchema(JsonSchemaSpec),
}

impl ResponseFormat {
    /// Return `true` when syntactic JSON object logit masking must be enabled.
    pub fn requires_json_mask(&self) -> bool {
        matches!(self, Self::JsonObject | Self::JsonSchema(_))
    }

    /// Build the system-prompt instruction injected for `json_object` / `json_schema` modes.
    pub fn system_instruction(&self) -> Option<String> {
        match self {
            Self::Text => None,
            Self::JsonObject => Some(
                "Respond with a valid JSON object only (no markdown fences or surrounding text)."
                    .into(),
            ),
            Self::JsonSchema(spec) => {
                let mut s = format!(
                    "Respond with a valid JSON object conforming to schema `{}`.",
                    escape_prompt_delimiters(&spec.name)
                );
                if let Some(desc) = spec.description.as_deref() {
                    if !desc.trim().is_empty() {
                        s.push(' ');
                        s.push_str(&escape_prompt_delimiters(desc.trim()));
                    }
                }
                if let Some(schema) = &spec.schema {
                    if let Ok(compact) = serde_json::to_string(&Value::Object(schema.clone())) {
                        s.push_str("\nJSON Schema: ");
                        s.push_str(&escape_prompt_delimiters(&compact));
                    }
                }
                Some(s)
            }
        }
    }
}

/// Parse and validate an optional OpenAI `response_format` JSON value (HTTP 400 on invalid input).
pub fn parse_response_format(val: Option<&Value>) -> Result<ResponseFormat, String> {
    let Some(v) = val else {
        return Ok(ResponseFormat::Text);
    };
    if v.is_null() {
        return Ok(ResponseFormat::Text);
    }
    let obj = v
        .as_object()
        .ok_or_else(|| "response_format must be a JSON object".to_string())?;
    let ty = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "response_format.type must be a string".to_string())?;

    match ty {
        "text" => Ok(ResponseFormat::Text),
        "json_object" => Ok(ResponseFormat::JsonObject),
        "json_schema" => {
            let js = obj
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    "response_format.json_schema must be a JSON object when type is \"json_schema\""
                        .to_string()
                })?;
            let name = js
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "response_format.json_schema.name must be a non-empty string".to_string()
                })?
                .to_string();
            let description = match js.get("description") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(other) => {
                    return Err(format!(
                        "response_format.json_schema.description must be a string, got {other}"
                    ));
                }
            };
            let schema = match js.get("schema") {
                None | Some(Value::Null) => None,
                Some(Value::Object(m)) => Some(m.clone()),
                Some(other) => {
                    return Err(format!(
                        "response_format.json_schema.schema must be a JSON object, got {other}"
                    ));
                }
            };
            let strict = match js.get("strict") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => false,
                Some(Value::Bool(true)) => {
                    return Err(
                        "response_format.json_schema.strict=true is not supported; use strict=false for prompt-guided json_schema with syntactic JSON object masking, or type=\"json_object\""
                            .to_string(),
                    );
                }
                Some(other) => {
                    return Err(format!(
                        "response_format.json_schema.strict must be a boolean, got {other}"
                    ));
                }
            };
            Ok(ResponseFormat::JsonSchema(JsonSchemaSpec {
                name,
                description,
                schema,
                strict,
            }))
        }
        other => Err(format!(
            "unsupported response_format.type {other:?}; expected \"text\", \"json_object\", or \"json_schema\""
        )),
    }
}

/// Validate a parsed JSON `value` against the supported JSON Schema subset (`type`, `required`,
/// `properties`, `enum`, `additionalProperties`, `items`).
pub fn validate_json_schema_subset(
    value: &Value,
    schema: &Map<String, Value>,
) -> Result<(), String> {
    validate_at_depth(value, schema, "$", 0)
}

fn value_matches_type(value: &Value, expected: &str) -> bool {
    match expected {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        _ => true,
    }
}

fn validate_at_depth(
    value: &Value,
    schema: &Map<String, Value>,
    path: &str,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!("{path}: schema validation depth exceeded"));
    }
    if let Some(ty) = schema.get("type") {
        let ok = if let Some(single) = ty.as_str() {
            value_matches_type(value, single)
        } else if let Some(list) = ty.as_array() {
            list.iter()
                .filter_map(Value::as_str)
                .any(|t| value_matches_type(value, t))
        } else {
            true
        };
        if !ok {
            return Err(format!("{path}: value does not match schema type {ty}"));
        }
    }
    if let Some(variants) = schema.get("enum").and_then(Value::as_array) {
        if !variants.contains(value) {
            return Err(format!("{path}: value not in schema enum"));
        }
    }
    if let Value::Object(map) = value {
        if let Some(req) = schema.get("required").and_then(Value::as_array) {
            for item in req {
                if let Some(key) = item.as_str() {
                    if !map.contains_key(key) {
                        return Err(format!("{path}: missing required property {key:?}"));
                    }
                }
            }
        }
        let props = schema.get("properties").and_then(Value::as_object);
        if let Some(props_map) = props {
            for (k, sub) in props_map {
                if let (Some(val), Some(sub_obj)) = (map.get(k), sub.as_object()) {
                    validate_at_depth(val, sub_obj, &format!("{path}.{k}"), depth + 1)?;
                }
            }
        }
        if let Some(addl) = schema.get("additionalProperties") {
            for (k, val) in map {
                if props.is_some_and(|p| p.contains_key(k)) {
                    continue;
                }
                if addl == &Value::Bool(false) {
                    return Err(format!("{path}: additional property {k:?} is not allowed"));
                }
                if let Some(addl_obj) = addl.as_object() {
                    validate_at_depth(val, addl_obj, &format!("{path}.{k}"), depth + 1)?;
                }
            }
        }
    } else if let Value::Array(items_val) = value {
        if let Some(item_schema) = schema.get("items").and_then(Value::as_object) {
            for (idx, elem) in items_val.iter().enumerate() {
                validate_at_depth(elem, item_schema, &format!("{path}[{idx}]"), depth + 1)?;
            }
        }
    }
    Ok(())
}
