//! Randomized chunk-split equivalence and linear-scan regression tests for
//! [`ToolCallStreamParser`].

use serde_json::{json, Value};

use crate::{
    is_valid_tool_call_id, SpannedToolCallEvent, ToolCallStreamEvent, ToolCallStreamParser,
    ToolSchemaHints,
};

const REF_OPEN_TAG: &str = "<tool_call>";
const REF_CLOSE_TAG: &str = "</tool_call>";

fn sample_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}}
                }
            }
        }),
    ]
}

/// Exact pre-optimization rescanning close-tag finder, kept as a test-only oracle.
fn reference_find_tool_call_close_tag(buf: &str) -> Option<usize> {
    let trimmed = buf.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    let trimmed_off = buf.len() - trimmed.len();
    if !trimmed.starts_with('{') {
        return buf.find(REF_CLOSE_TAG);
    }
    let bytes = trimmed.as_bytes();
    let close_bytes = REF_CLOSE_TAG.as_bytes();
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
                    return buf[after..].find(REF_CLOSE_TAG).map(|rel| after + rel);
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

fn reference_trailing_prefix_len(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let start = buf.len() - k;
        if buf.is_char_boundary(start) && tag.starts_with(&buf[start..]) {
            return k;
        }
    }
    0
}

struct ReferenceToolCallStreamParser {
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

impl ReferenceToolCallStreamParser {
    fn new(enabled: bool, hints: ToolSchemaHints) -> Self {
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

    fn push_spanned(&mut self, piece: &str) -> Vec<SpannedToolCallEvent> {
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
                if let Some(pos) = self.buf.find(REF_OPEN_TAG) {
                    if pos > 0 {
                        let start = self.buf_start;
                        let end = start + pos;
                        let text = self.buf[..pos].to_string();
                        self.push_content_event(start, end, text, &mut events);
                    }
                    self.open_start = self.buf_start + pos;
                    let drain = pos + REF_OPEN_TAG.len();
                    self.buf.drain(..drain);
                    self.buf_start += drain;
                    self.in_tool_call = true;
                    continue;
                }
                let hold = reference_trailing_prefix_len(&self.buf, REF_OPEN_TAG);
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
            if let Some(pos) = reference_find_tool_call_close_tag(&self.buf) {
                let inner = self.buf[..pos].to_string();
                let drain = pos + REF_CLOSE_TAG.len();
                let close_end = self.buf_start + drain;
                self.buf.drain(..drain);
                self.buf_start = close_end;
                self.in_tool_call = false;
                if let Some(tc) =
                    crate::tool_calls::parse_tool_call_inner(&inner, self.next_index, &self.hints)
                {
                    self.next_index += 1;
                    events.push(SpannedToolCallEvent {
                        start: self.open_start,
                        end: close_end,
                        event: ToolCallStreamEvent::ToolCall(tc),
                    });
                } else {
                    let raw = format!("{REF_OPEN_TAG}{inner}{REF_CLOSE_TAG}");
                    self.push_content_event(self.open_start, close_end, raw, &mut events);
                }
                continue;
            }
            break;
        }
        events
    }

    fn finish_spanned(&mut self) -> Vec<SpannedToolCallEvent> {
        let mut events = Vec::new();
        if self.in_tool_call {
            self.in_tool_call = false;
            let tail = std::mem::take(&mut self.buf);
            let end = self.buf_start + tail.len();
            self.buf_start = end;
            self.push_content_event(
                self.open_start,
                end,
                format!("{REF_OPEN_TAG}{tail}"),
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
}

#[derive(Debug, PartialEq, Eq)]
enum NormEvent {
    Content {
        start: usize,
        end: usize,
        text: String,
    },
    ToolCall {
        start: usize,
        end: usize,
        index: usize,
        name: String,
        arguments: String,
    },
}

fn normalize_events(events: Vec<SpannedToolCallEvent>) -> Vec<NormEvent> {
    events
        .into_iter()
        .map(|ev| match ev.event {
            ToolCallStreamEvent::Content(text) => NormEvent::Content {
                start: ev.start,
                end: ev.end,
                text,
            },
            ToolCallStreamEvent::ToolCall(tc) => {
                assert!(is_valid_tool_call_id(&tc.id), "invalid id {}", tc.id);
                NormEvent::ToolCall {
                    start: ev.start,
                    end: ev.end,
                    index: tc.index,
                    name: tc.name,
                    arguments: tc.arguments,
                }
            }
        })
        .collect()
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn assert_chunk_stream_equivalence(
    input: &str,
    chunks: &[&str],
    enabled: bool,
    hints: &ToolSchemaHints,
) {
    let mut fast = ToolCallStreamParser::new(enabled, hints.clone());
    let mut oracle = ReferenceToolCallStreamParser::new(enabled, hints.clone());
    for (idx, chunk) in chunks.iter().enumerate() {
        let got = normalize_events(fast.push_spanned(chunk));
        let exp = normalize_events(oracle.push_spanned(chunk));
        assert_eq!(
            got, exp,
            "mismatch at chunk {idx} ({chunk:?}) for input {input:?}"
        );
    }
    assert_eq!(
        normalize_events(fast.finish_spanned()),
        normalize_events(oracle.finish_spanned()),
        "finish_spanned mismatch for input {input:?}"
    );
    assert_eq!(fast.tool_call_count(), oracle.next_index);
}

#[test]
fn incremental_stream_parser_matches_reference_across_randomized_chunk_splits() {
    let hints = ToolSchemaHints::from_tools(Some(&sample_tools()));
    let corpus = [
        concat!(
            "  \n<tool_call>\u{00A0}\u{2003}{\"name\": \"search\", \"arguments\": {\"q\": ",
            "\"escaped \\\" </tool_call> \\\\\\\" } </tool_call> end\"}}  \n</tool_call>\n"
        ),
        concat!(
            "Prose <tool_ prefix <tool_call>{ \"name\": \"search\", \"arguments\": ",
            "{\"q\": \"nested {a:1} </tool_call>\"}} trailing </tool_call> middle ",
            "<tool_call><function=get_weather><parameter=city>北京🌤️</parameter>",
            "<parameter=days>3</parameter></function></tool_call>"
        ),
        concat!(
            "<tool_call>{\"name\": \"search\", \"arguments\": </tool_call>",
            "<tool_call>{\"name\": \"search\", \"arguments\": </tool_foo \"x\" </tool_call>",
            "<tool_call>{\"name\": \"search\", \"arguments\": {\"q\": \"ok\"}}</tool_call>"
        ),
        concat!(
            "<tool_call>   \t\n</tool_call>",
            "<tool_call><function=get_weather><parameter=city>東京🚀</parameter></function></tool_call>",
            "<tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"unclosed"
        ),
        "<tool_call>   \u{2003}\n  ",
        "plain text without any tool call <tool_cal",
    ];

    let mut rng = 0x5eed_cafe_1234_5678u64;
    for enabled in [true, false] {
        for input in corpus {
            let boundaries: Vec<usize> = input
                .char_indices()
                .map(|(i, _)| i)
                .chain(std::iter::once(input.len()))
                .collect();

            // 1. Single chunk
            assert_chunk_stream_equivalence(input, &[input], enabled, &hints);

            // 2. 1-char splits
            let one_char: Vec<&str> = boundaries.windows(2).map(|w| &input[w[0]..w[1]]).collect();
            assert_chunk_stream_equivalence(input, &one_char, enabled, &hints);

            // 3. 2-char splits
            let mut two_char = Vec::new();
            let mut pos = 0;
            while pos + 1 < boundaries.len() {
                let next = (pos + 2).min(boundaries.len() - 1);
                two_char.push(&input[boundaries[pos]..boundaries[next]]);
                pos = next;
            }
            assert_chunk_stream_equivalence(input, &two_char, enabled, &hints);

            // 4. 32 randomized char-aligned splits (including occasional empty chunks)
            for _ in 0..32 {
                let mut chunks = Vec::new();
                let mut p = 0;
                while p + 1 < boundaries.len() {
                    if splitmix64(&mut rng).is_multiple_of(11) {
                        chunks.push("");
                    }
                    let step = ((splitmix64(&mut rng) % 17) as usize) + 1;
                    let next = (p + step).min(boundaries.len() - 1);
                    chunks.push(&input[boundaries[p]..boundaries[next]]);
                    p = next;
                }
                assert_chunk_stream_equivalence(input, &chunks, enabled, &hints);
            }
        }
    }
}

#[test]
fn tool_call_stream_parser_scans_linear_bytes_on_large_payloads() {
    let hints = ToolSchemaHints::from_tools(Some(&sample_tools()));

    // 32 KiB JSON argument with embedded `</tool_call>` strings streamed in 4-byte chunks.
    let repeat_unit = "abcd </tool_call> \\\"efgh\\\" {} ";
    let mut big_arg = String::with_capacity(32 * 1024 + 64);
    while big_arg.len() < 32 * 1024 {
        big_arg.push_str(repeat_unit);
    }
    let json_payload = format!(
        "<tool_call>{{\"name\":\"search\",\"arguments\":{{\"q\":\"{big_arg}\"}}}}</tool_call>"
    );
    let mut json_parser = ToolCallStreamParser::new(true, hints.clone());
    let mut json_calls = Vec::new();
    for chunk in json_payload.as_bytes().chunks(4) {
        let piece = std::str::from_utf8(chunk).expect("ascii json chunk");
        for ev in json_parser.push_spanned(piece) {
            if let ToolCallStreamEvent::ToolCall(tc) = ev.event {
                json_calls.push(tc);
            }
        }
    }
    assert!(json_parser.finish_spanned().is_empty());
    assert_eq!(json_calls.len(), 1);
    assert_eq!(json_calls[0].name, "search");
    assert!(
        json_parser.close_scan_bytes() <= json_payload.len() * 2,
        "expected O(N) scan bytes for JSON payload, got {} for {} bytes",
        json_parser.close_scan_bytes(),
        json_payload.len()
    );

    // 32 KiB XML payload with multi-byte UTF-8 streamed in 4-char chunks.
    let mut big_city = String::with_capacity(32 * 1024 + 64);
    while big_city.len() < 32 * 1024 {
        big_city.push_str("北京Tokyo🌤️");
    }
    let xml_payload = format!(
        "<tool_call><function=get_weather><parameter=city>{big_city}</parameter></function></tool_call>"
    );
    let mut xml_parser = ToolCallStreamParser::new(true, hints);
    let mut xml_calls = Vec::new();
    let bounds: Vec<usize> = xml_payload
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(xml_payload.len()))
        .collect();
    let mut idx = 0;
    while idx + 1 < bounds.len() {
        let next = (idx + 4).min(bounds.len() - 1);
        for ev in xml_parser.push_spanned(&xml_payload[bounds[idx]..bounds[next]]) {
            if let ToolCallStreamEvent::ToolCall(tc) = ev.event {
                xml_calls.push(tc);
            }
        }
        idx = next;
    }
    assert!(xml_parser.finish_spanned().is_empty());
    assert_eq!(xml_calls.len(), 1);
    assert_eq!(xml_calls[0].name, "get_weather");
    assert!(
        xml_parser.close_scan_bytes() <= xml_payload.len() * 4,
        "expected O(N) scan bytes for XML payload, got {} for {} bytes",
        xml_parser.close_scan_bytes(),
        xml_payload.len()
    );
}
