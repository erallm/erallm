//! L1 tokenizer crate: pure-Rust `O(L log L)` Qwen4 byte-level BPE tokenizer, streaming UTF-8
//! decoder, and Qwen4 official chat template renderer.
#![forbid(unsafe_code)]

pub mod bpe;
pub mod error;
pub mod json_mask;
pub mod template;
mod tool_call_scan;
#[cfg(test)]
mod tool_call_scan_tests;
pub mod tool_calls;
#[cfg(test)]
mod tool_calls_tests;

pub use bpe::{
    build_gpt2_byte_maps, is_combining_mark, qwen_pretokenize, synthetic_byte_tokenizer,
    BpeTokenizer, DecodedTokenPiece, StreamDecoder,
};
pub use error::{Result, TokenizerError};
pub use json_mask::{JsonObjectConstrainedMask, JsonVocabIndex, MAX_JSON_DEPTH};
pub use template::{
    normalize_reasoning_effort, parse_chat_options, render_qwen4_chat_template,
    resolve_reasoning_effort, split_thinking_output, Qwen4ChatOptions, RenderedChatPrompt,
    ThinkingStreamSplitter,
};
pub use tool_calls::{
    format_tool_call_id, generate_tool_call_id, is_valid_function_name, is_valid_tool_call_id,
    parse_tool_calls, parse_tool_calls_spanned, parse_tool_choice, tool_function_name,
    validate_tools, ParsedToolCall, SpannedToolCallEvent, ToolCallStreamEvent,
    ToolCallStreamParser, ToolChoice, ToolSchemaHints,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn qwen4_chat_template_reasoning_efforts_conflicts_and_preserve_thinking() {
        let msgs = vec![
            json!({"role": "system", "content": "Be concise."}),
            json!({"role": "user", "content": "1+1?"}),
            json!({"role": "assistant", "reasoning_content": "trivial sum", "content": "2"}),
            json!({"role": "user", "content": "2+2?"}),
        ];

        let r_def = render_qwen4_chat_template(&msgs, None, &Qwen4ChatOptions::default()).unwrap();
        assert_eq!(r_def.effort, "high");
        assert!(r_def.thinking_enabled);
        assert!(r_def.prompt.starts_with(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe concise.<|im_end|>\n"
        ));
        assert!(r_def
            .prompt
            .contains("<|im_start|>assistant\n<think>trivial sum</think>2<|im_end|>\n"));
        assert!(r_def.prompt.ends_with("<|im_start|>assistant\n<think>"));

        for eff in ["xhigh", "high", "low", "off"] {
            let opts = Qwen4ChatOptions {
                reasoning_effort: Some(eff.into()),
                ..Default::default()
            };
            let r = render_qwen4_chat_template(&msgs, None, &opts).unwrap();
            assert_eq!(r.effort, eff);
            assert!(r.prompt.starts_with(&format!(
                "<|im_start|>system\nReasoning effort is set to {eff}.<|im_end|>\n"
            )));
            if eff == "off" {
                assert!(!r.thinking_enabled);
                assert!(r.prompt.ends_with("<|im_start|>assistant\n<think></think>"));
            } else {
                assert!(r.thinking_enabled);
                assert!(r.prompt.ends_with("<|im_start|>assistant\n<think>"));
            }
        }

        assert_eq!(resolve_reasoning_effort(Some(false), None).unwrap(), "off");
        assert_eq!(
            resolve_reasoning_effort(Some(false), Some("off")).unwrap(),
            "off"
        );
        assert!(resolve_reasoning_effort(Some(true), Some("off")).is_err());
        assert!(resolve_reasoning_effort(Some(false), Some("high")).is_err());
        assert!(resolve_reasoning_effort(Some(false), Some("low")).is_err());
        assert!(resolve_reasoning_effort(None, Some("turbo")).is_err());

        let opts_strip = Qwen4ChatOptions {
            preserve_thinking: false,
            ..Default::default()
        };
        let r_strip = render_qwen4_chat_template(&msgs, None, &opts_strip).unwrap();
        assert!(r_strip
            .prompt
            .contains("<|im_start|>assistant\n<think></think>2<|im_end|>\n"));
        assert!(!r_strip.prompt.contains("trivial sum"));

        let req_eb = json!({ "extra_body": { "enable_thinking": false } });
        assert_eq!(
            parse_chat_options(&req_eb).unwrap().enable_thinking,
            Some(false)
        );
        let req = json!({
            "reasoning_effort": "low",
            "extra_body": { "reasoning_effort": "high", "chat_template_kwargs": { "reasoning_effort": "xhigh", "preserve_thinking": false } }
        });
        let parsed_opts = parse_chat_options(&req).unwrap();
        assert_eq!(parsed_opts.reasoning_effort.as_deref(), Some("xhigh"));
        assert!(!parsed_opts.preserve_thinking);

        let tools = vec![
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {}}}),
        ];
        let tool_msgs = vec![
            json!({"role": "developer", "content": "Dev instruction"}),
            json!({"role": "user", "content": "Weather in NYC and LA?"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "NYC"}}},
                {"id": "c2", "function": {"name": "get_weather", "arguments": {"city": "LA"}}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "72F"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "55F"}),
        ];
        let r_tools =
            render_qwen4_chat_template(&tool_msgs, Some(&tools), &Qwen4ChatOptions::default())
                .unwrap();
        assert!(r_tools.prompt.contains(
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {}}}\n</tools>"
        ));
        assert!(r_tools
            .prompt
            .contains("<|im_start|>system\nDev instruction<|im_end|>\n"));
        let p_nyc = r_tools
            .prompt
            .find("<|im_start|>tool\n55F\n<|im_end|>\n")
            .unwrap();
        let p_la = r_tools
            .prompt
            .find("<|im_start|>tool\n72F\n<|im_end|>\n")
            .unwrap();
        assert!(p_nyc < p_la);

        assert!(is_combining_mark('\u{093E}'));
        assert!(is_combining_mark('\u{094D}'));
        assert_eq!(
            qwen_pretokenize("\u{0915}\u{094D}\u{0937}"),
            vec!["\u{0915}\u{094D}\u{0937}"]
        );
    }

    #[test]
    fn thinking_stream_splitter_handles_split_close_tag_and_off_mode() {
        let mut sp = ThinkingStreamSplitter::new(true);
        let mut rc = String::new();
        let mut ct = String::new();
        for chunk in ["step 1", " step 2</th", "in", "k>Final ", "answer!"] {
            let (r, c) = sp.push(chunk);
            rc.push_str(&r);
            ct.push_str(&c);
        }
        let (r, c) = sp.finish();
        rc.push_str(&r);
        ct.push_str(&c);
        assert_eq!(rc, "step 1 step 2");
        assert_eq!(ct, "Final answer!");

        assert_eq!(
            split_thinking_output("plain answer", false),
            (None, "plain answer".into())
        );
        assert_eq!(
            split_thinking_output("my thoughts</think>42", true),
            (Some("my thoughts".into()), "42".into())
        );
    }

    #[test]
    fn multimodal_content_parts_rejected_while_text_parts_preserved() {
        let text_msgs = vec![
            json!({"role": "system", "content": [{"type": "text", "text": "Sys."}]}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"}
            ]}),
        ];
        let rendered =
            render_qwen4_chat_template(&text_msgs, None, &Qwen4ChatOptions::default()).unwrap();
        assert!(rendered
            .prompt
            .contains("<|im_start|>system\nSys.<|im_end|>\n"));
        assert!(rendered
            .prompt
            .contains("<|im_start|>user\nHello world<|im_end|>\n"));
        assert!(!rendered.prompt.contains("<|vision_start|>"));
        assert!(!rendered.prompt.contains("<|audio_start|>"));

        let multimodal_cases = [
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
            json!({"type": "image", "image": "base64data"}),
            json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}),
            json!({"type": "audio", "audio": "base64data"}),
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
            json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}),
            json!({"type": "video", "video": "base64data"}),
            json!({"type": "file", "file": {"file_id": "f1"}}),
            json!({"text": "missing type field"}),
        ];

        for part in multimodal_cases {
            let msgs = vec![json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    part.clone()
                ]
            })];
            let err = render_qwen4_chat_template(&msgs, None, &Qwen4ChatOptions::default())
                .expect_err(&format!("expected multimodal rejection for {part}"));
            assert!(
                matches!(err, TokenizerError::InvalidInput(_)),
                "expected InvalidInput for {part}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("only text content parts are supported"),
                "unexpected error message for {part}: {msg}"
            );
        }
    }

    #[test]
    fn reasoning_effort_accepts_full_7_level_openai_enum_and_conflicts() {
        for (raw, expected) in [
            ("none", "off"),
            ("off", "off"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
            ("NONE", "off"),
            (" Max ", "xhigh"),
            ("Minimal", "low"),
            ("MEDIUM", "high"),
        ] {
            assert_eq!(normalize_reasoning_effort(raw), expected);
            let parsed = parse_chat_options(&json!({"reasoning_effort": raw})).unwrap();
            assert_eq!(parsed.reasoning_effort.as_deref(), Some(expected));
            assert_eq!(resolve_reasoning_effort(None, Some(raw)).unwrap(), expected);
        }

        let msgs = vec![json!({"role": "user", "content": "hi"})];
        let r_none = render_qwen4_chat_template(
            &msgs,
            None,
            &Qwen4ChatOptions {
                reasoning_effort: Some("none".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r_none.effort, "off");
        assert!(!r_none.thinking_enabled);
        assert!(r_none
            .prompt
            .ends_with("<|im_start|>assistant\n<think></think>"));

        let r_max = render_qwen4_chat_template(
            &msgs,
            None,
            &Qwen4ChatOptions {
                reasoning_effort: Some("max".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r_max.effort, "xhigh");
        assert!(r_max.thinking_enabled);
        assert!(r_max
            .prompt
            .starts_with("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"));

        // Conflict checks for new "none" and "max" values.
        assert_eq!(
            resolve_reasoning_effort(Some(false), Some("none")).unwrap(),
            "off"
        );
        assert!(resolve_reasoning_effort(Some(true), Some("none")).is_err());
        assert_eq!(
            resolve_reasoning_effort(Some(true), Some("max")).unwrap(),
            "xhigh"
        );
        assert!(resolve_reasoning_effort(Some(false), Some("max")).is_err());
        assert!(resolve_reasoning_effort(None, Some("turbo")).is_err());
        assert!(resolve_reasoning_effort(None, Some("   ")).is_err());
        assert!(parse_chat_options(&json!({"reasoning_effort": 42})).is_err());
    }
}
