use std::sync::Arc;

use erallm_runtime::{GenerationDriver, MockStepDevice, ModelConfig};
use erallm_tokenizer::{build_gpt2_byte_maps, BpeTokenizer};
use serde_json::{json, Value};

use crate::{handlers, ServerState};

fn split_http(raw: &[u8]) -> (u16, String, String) {
    let text = String::from_utf8(raw.to_vec()).expect("utf8 http");
    let (hdr, body) = text.split_once("\r\n\r\n").expect("http separator");
    let status: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, hdr.to_string(), body.to_string())
}

fn parse_sse_frames(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("valid sse json"))
        .collect()
}

fn edge_bpe_tokenizer(think_close_special: bool) -> BpeTokenizer {
    let (b2c, _) = build_gpt2_byte_maps();
    let mut vocab = serde_json::Map::new();
    for b in 0u16..256 {
        vocab.insert(b2c[usize::from(b)].to_string(), Value::from(b));
    }
    // Multi-char tokens for edge-case tests:
    // 256="ab", 257="</th", 258="ink>", 259="</think>X", 260=[0x41,0xC3], 261=b"</think>\xC3",
    // 262=b"R\xC3", 263=b"\xA9</think>X".
    let extra: [&[u8]; 8] = [
        b"ab",
        b"</th",
        b"ink>",
        b"</think>X",
        &[0x41, 0xC3],
        b"</think>\xC3",
        b"R\xC3",
        b"\xA9</think>X",
    ];
    for (idx, raw) in extra.iter().enumerate() {
        let encoded: String = raw.iter().map(|&b| b2c[usize::from(b)]).collect();
        vocab.insert(encoded, Value::from(256u64 + idx as u64));
    }
    let root = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 300, "content": "<|im_end|>", "special": true},
            {"id": 301, "content": "<|im_start|>", "special": true},
            {"id": 302, "content": "<think>", "special": think_close_special},
            {"id": 303, "content": "</think>", "special": think_close_special}
        ],
        "model": {
            "type": "BPE",
            "vocab": Value::Object(vocab),
            "merges": []
        }
    });
    BpeTokenizer::from_json_bytes(root.to_string().as_bytes()).expect("edge bpe")
}

#[test]
fn special_think_close_propagates_to_splitter_in_buffered_and_streaming_json_mode() {
    let tok = Arc::new(edge_bpe_tokenizer(true));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let think_close_id = tok.token_to_id("</think>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let vocab = cfg.vocab;

    let make_row = |id: u32| {
        let mut r = vec![-10.0f32; vocab];
        r[id as usize] = 10.0;
        r
    };
    let rows = vec![
        make_row(u32::from(b'p')),
        make_row(think_close_id),
        make_row(u32::from(b'{')),
        make_row(u32::from(b'}')),
        make_row(eos_id),
    ];
    let mock =
        MockStepDevice::new("spec-think", cfg, vec![eos_id], vec![]).with_scripted_logits(rows);
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok);

    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({
                "messages": [{"role": "user", "content": "json"}],
                "enable_thinking": true,
                "response_format": {"type": "json_object"},
                "stream": do_stream,
                "max_tokens": 16
            })
            .to_string()
            .as_bytes(),
            &state,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["message"]["reasoning_content"], "p");
            assert_eq!(v["choices"][0]["message"]["content"], "{}");
        } else {
            let frames = parse_sse_frames(&body);
            let rc: String = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["reasoning_content"].as_str())
                .collect();
            let ct: String = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
                .collect();
            assert_eq!(rc, "p");
            assert_eq!(ct, "{}");
        }
    }
}

#[test]
fn streaming_stop_boundary_preserves_prefix_logprob_and_excludes_skipped_special_tokens() {
    let tok = Arc::new(edge_bpe_tokenizer(false));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let hidden_special_id = tok.token_to_id("<|im_start|>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let vocab = cfg.vocab;

    let make_row = |id: u32| {
        let mut r = vec![-10.0f32; vocab];
        r[id as usize] = 10.0;
        r
    };

    // 1. Tokens ["ab" (256), "c"] with stop ["bc"]: SSE emits "a" and keeps "ab" logprob!
    let mock_stop =
        MockStepDevice::new("stop-lp", cfg.clone(), vec![eos_id], vec![]).with_scripted_logits(
            vec![make_row(256), make_row(u32::from(b'c')), make_row(eos_id)],
        );
    let st_stop = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock_stop))),
        Arc::clone(&tok),
    );
    let mut out_sse = Vec::new();
    handlers::handle_completions(
        &mut out_sse,
        json!({"prompt": "hi", "stop": ["bc"], "logprobs": 1, "stream": true, "max_tokens": 8})
            .to_string()
            .as_bytes(),
        &st_stop,
    );
    let (st1, _, body1) = split_http(&out_sse);
    assert_eq!(st1, 200);
    let frames = parse_sse_frames(&body1);
    let text: String = frames
        .iter()
        .filter_map(|f| f["choices"][0]["text"].as_str())
        .collect();
    let lp_toks: Vec<String> = frames
        .iter()
        .filter_map(|f| f["choices"][0]["logprobs"]["tokens"].as_array())
        .flatten()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(text, "a");
    assert_eq!(lp_toks, vec!["ab"]);

    // 2. Skipped special token before "X" must NOT attach its logprob to "X".
    let mock_skip =
        MockStepDevice::new("skip-lp", cfg, vec![eos_id], vec![]).with_scripted_logits(vec![
            make_row(hidden_special_id),
            make_row(u32::from(b'X')),
            make_row(eos_id),
        ]);
    let st_skip = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_skip))), tok);
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_completions(
            &mut out,
            json!({"prompt": "hi", "logprobs": 1, "stream": do_stream, "max_tokens": 8})
                .to_string()
                .as_bytes(),
            &st_skip,
        );
        let (st2, _, body2) = split_http(&out);
        assert_eq!(st2, 200);
        let lp_toks: Vec<String> = if !do_stream {
            let v: Value = serde_json::from_str(&body2).unwrap();
            assert_eq!(v["choices"][0]["text"], "X");
            v["choices"][0]["logprobs"]["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap().to_string())
                .collect()
        } else {
            parse_sse_frames(&body2)
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["tokens"].as_array())
                .flatten()
                .map(|x| x.as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(lp_toks, vec!["X"]);
    }
}

#[test]
fn http_400_rejects_wire_temperature_above_2_and_strict_or_null_tool_fields() {
    let tok = Arc::new(edge_bpe_tokenizer(false));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let mock = MockStepDevice::new("val", ModelConfig::qwen4_35b(), vec![eos_id], vec![]);
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok);

    let bad_reqs = [
        json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 2.00000001, "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f", "strict": "yes"}}], "stream": true}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f", "description": null, "parameters": null}}], "stream": true}),
    ];
    for req in &bad_reqs {
        let mut out = Vec::new();
        handlers::handle_chat_completions(&mut out, req.to_string().as_bytes(), &state);
        let (st, hdr, body) = split_http(&out);
        assert_eq!(st, 400, "expected 400 for {req}, got {st}: {body}");
        assert!(!hdr.contains("text/event-stream"));
    }

    // Premature backend EOF (`Tokens([])`) after `{` in JSON mode must fail closed (HTTP 500).
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let mut r_open = vec![-10.0f32; cfg.vocab];
    r_open[usize::from(b'{')] = 10.0;
    let mock_eof = MockStepDevice::new("eof-json", cfg, vec![eos_id], vec![])
        .with_scripted_logits(vec![r_open]);
    let st_eof = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock_eof))),
        Arc::clone(&state.tokenizer),
    );
    let mut out_eof = Vec::new();
    handlers::handle_chat_completions(
        &mut out_eof,
        json!({
            "messages": [{"role": "user", "content": "j"}],
            "enable_thinking": false,
            "response_format": {"type": "json_object"},
            "max_tokens": 8
        })
        .to_string()
        .as_bytes(),
        &st_eof,
    );
    let (st_e, _, _) = split_http(&out_eof);
    assert_eq!(st_e, 500);
}

#[test]
fn split_think_close_clears_special_preserve_and_cross_think_stop_preserves_logprob() {
    let tok = Arc::new(edge_bpe_tokenizer(true));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let special_close = tok.token_to_id("</think>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let vocab = cfg.vocab;
    let make_row = |id: u32| {
        let mut r = vec![-10.0f32; vocab];
        r[id as usize] = 10.0;
        r
    };

    // 1. Ordinary tokens "</th" (257) + "ink>" (258) close reasoning; subsequent special "</think>"
    //    (303) must be skipped and NEVER leak into assistant content in either mode.
    let mock_split = MockStepDevice::new(
        "split-think",
        cfg.clone(),
        vec![eos_id],
        vec![
            u32::from(b'r'),
            257,
            258,
            special_close,
            u32::from(b'A'),
            eos_id,
        ],
    );
    let st_split = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock_split))),
        Arc::clone(&tok),
    );
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": true, "stream": do_stream, "max_tokens": 16})
                .to_string()
                .as_bytes(),
            &st_split,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["message"]["reasoning_content"], "r");
            assert_eq!(v["choices"][0]["message"]["content"], "A");
        } else {
            let ct: String = parse_sse_frames(&body)
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
                .collect();
            assert_eq!(ct, "A");
        }
    }

    // 2. Token "</think>X" (259) then "Z" with stop ["XY"] + logprobs: both modes attribute "</think>X" and "Z".
    let mock_cross = MockStepDevice::new("cross-think", cfg, vec![eos_id], vec![])
        .with_scripted_logits(vec![
            make_row(259),
            make_row(u32::from(b'Z')),
            make_row(eos_id),
        ]);
    let st_cross = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_cross))), tok);
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": true,
                "stop": ["XY"],
                "logprobs": true,
                "stream": do_stream,
                "max_tokens": 16
            })
            .to_string()
            .as_bytes(),
            &st_cross,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        let lp_toks: Vec<String> = if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["message"]["content"], "XZ");
            v["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["token"].as_str().unwrap().to_string())
                .collect()
        } else {
            let frames = parse_sse_frames(&body);
            let ct: String = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
                .collect();
            assert_eq!(ct, "XZ");
            frames
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["content"].as_array())
                .flatten()
                .map(|x| x["token"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(lp_toks, vec!["</think>X", "Z"]);
    }
}

#[test]
fn replacement_char_stop_excludes_triggering_token_logprob() {
    let tok = Arc::new(edge_bpe_tokenizer(false));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let vocab = cfg.vocab;
    let make_row = |id: u32| {
        let mut r = vec![-10.0f32; vocab];
        r[id as usize] = 10.0;
        r
    };

    // Byte 0xC3 followed by 'A' with stop ["A"]: emits '\u{FFFD}' with ONLY 0xC3's logprob (NOT 'A').
    let mock_rep =
        MockStepDevice::new("rep-stop", cfg, vec![eos_id], vec![]).with_scripted_logits(vec![
            make_row(0xC3),
            make_row(u32::from(b'A')),
            make_row(eos_id),
        ]);
    let st_rep = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_rep))), tok);
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_completions(
            &mut out,
            json!({"prompt": "hi", "stop": ["A"], "logprobs": 1, "stream": do_stream, "max_tokens": 8})
                .to_string()
                .as_bytes(),
            &st_rep,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        let (text, lp_toks): (String, Vec<String>) = if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            let t = v["choices"][0]["text"].as_str().unwrap().to_string();
            let lps = v["choices"][0]["logprobs"]["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap().to_string())
                .collect();
            (t, lps)
        } else {
            let frames = parse_sse_frames(&body);
            let t = frames
                .iter()
                .filter_map(|f| f["choices"][0]["text"].as_str())
                .collect();
            let lps = frames
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["tokens"].as_array())
                .flatten()
                .map(|x| x.as_str().unwrap().to_string())
                .collect();
            (t, lps)
        };
        assert_eq!(text, "\u{FFFD}");
        assert_eq!(lp_toks, vec!["bytes:\\xc3"]);
    }
}

#[test]
fn required_tool_choice_errors_without_call_and_parallel_call_whitespace_matches() {
    let tok = Arc::new(edge_bpe_tokenizer(false));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();

    // 1. tool_choice: "required" with plain text "hello" + EOS must fail in both buffered and SSE modes.
    let tools =
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let scripted_hello = tok.encode("hello<|im_end|>", true);
    let mock_req = MockStepDevice::new(
        "req-miss",
        ModelConfig::qwen4_35b(),
        vec![eos_id],
        scripted_hello,
    );
    let st_req = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock_req))),
        Arc::clone(&tok),
    );
    let mut out_rb = Vec::new();
    handlers::handle_chat_completions(
        &mut out_rb,
        json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": false, "tools": tools, "tool_choice": "required", "max_tokens": 32})
            .to_string()
            .as_bytes(),
        &st_req,
    );
    assert_eq!(split_http(&out_rb).0, 500);

    let mut out_rs = Vec::new();
    handlers::handle_chat_completions(
        &mut out_rs,
        json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": false, "tools": tools, "tool_choice": "required", "stream": true, "max_tokens": 32})
            .to_string()
            .as_bytes(),
        &st_req,
    );
    let frames_rs = parse_sse_frames(&split_http(&out_rs).2);
    assert!(frames_rs.iter().any(|f| f.get("error").is_some()));
    assert!(!frames_rs
        .iter()
        .any(|f| f["choices"][0]["finish_reason"] == "stop"));

    // 2. Two valid tool calls separated by "\n" omit inter-call newline and its logprob in BOTH modes.
    let two_calls = "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call><|im_end|>";
    let mock_ws = MockStepDevice::new(
        "ws-calls",
        ModelConfig::qwen4_35b(),
        vec![eos_id],
        tok.encode(two_calls, true),
    );
    let st_ws = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_ws))), tok);
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": false, "tools": tools, "logprobs": true, "stream": do_stream, "max_tokens": 256})
                .to_string()
                .as_bytes(),
            &st_ws,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            assert!(v["choices"][0]["message"]["content"].is_null());
            assert_eq!(
                v["choices"][0]["logprobs"]["content"]
                    .as_array()
                    .unwrap()
                    .len(),
                0
            );
            assert_eq!(
                v["choices"][0]["message"]["tool_calls"]
                    .as_array()
                    .unwrap()
                    .len(),
                2
            );
        } else {
            let frames = parse_sse_frames(&body);
            let non_init_ct: String = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
                .collect();
            let lp_cnt: usize = frames
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["content"].as_array())
                .map(Vec::len)
                .sum();
            assert!(
                non_init_ct.is_empty(),
                "SSE leaked newline: {non_init_ct:?}"
            );
            assert_eq!(lp_cnt, 0, "SSE leaked inter-call whitespace logprob");
        }
    }
}

#[test]
fn pending_utf8_stop_skips_flush_and_pending_opener_is_suppressed() {
    let tok = Arc::new(edge_bpe_tokenizer(true));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let special_open = tok.token_to_id("<think>").unwrap();
    let special_close = tok.token_to_id("</think>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;

    // 1. Token [0x41, 0xC3] ("A\xC3") with stop ["A"] must emit empty "" (no post-stop \u{FFFD}).
    let mock_s = MockStepDevice::new("stop-c3", cfg.clone(), vec![eos_id], vec![260, eos_id]);
    let st_s = ServerState::new(
        Arc::new(GenerationDriver::new(Box::new(mock_s))),
        Arc::clone(&tok),
    );
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_completions(
            &mut out,
            json!({"prompt": "hi", "stop": ["A"], "stream": do_stream, "max_tokens": 8})
                .to_string()
                .as_bytes(),
            &st_s,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        let text: String = if !do_stream {
            serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["text"]
                .as_str()
                .unwrap()
                .to_string()
        } else {
            parse_sse_frames(&body)
                .iter()
                .filter_map(|f| f["choices"][0]["text"].as_str())
                .collect()
        };
        assert_eq!(text, "", "stop must suppress flushing pending 0xC3");
    }

    // 2. Initial 0xC3 followed by special <think> must NOT leak "<think>" into reasoning_content.
    let mock_o = MockStepDevice::new(
        "c3-open",
        cfg,
        vec![eos_id],
        vec![0xC3, special_open, special_close, u32::from(b'X'), eos_id],
    );
    let st_o = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_o))), tok);
    let mut out_o = Vec::new();
    handlers::handle_chat_completions(
        &mut out_o,
        json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": true, "max_tokens": 8})
            .to_string()
            .as_bytes(),
        &st_o,
    );
    let vo: Value = serde_json::from_str(&split_http(&out_o).2).unwrap();
    assert_eq!(vo["choices"][0]["message"]["reasoning_content"], "\u{FFFD}");
    assert_eq!(vo["choices"][0]["message"]["content"], "X");
}

#[test]
fn cross_think_pending_utf8_tail_retains_content_logprob() {
    let tok = Arc::new(edge_bpe_tokenizer(true));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let vocab = cfg.vocab;
    let make_row = |id: u32| {
        let mut r = vec![-10.0f32; vocab];
        r[id as usize] = 10.0;
        r
    };

    // Token b"</think>\xC3" (261) then "A" with stop ["A"]: emits "\u{FFFD}" WITH token 261's logprob.
    let mock_t =
        MockStepDevice::new("think-c3", cfg, vec![eos_id], vec![]).with_scripted_logits(vec![
            make_row(261),
            make_row(u32::from(b'A')),
            make_row(eos_id),
        ]);
    let st_t = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock_t))), tok);
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": true, "stop": ["A"], "logprobs": true, "stream": do_stream, "max_tokens": 8})
                .to_string()
                .as_bytes(),
            &st_t,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        let (ct, lp_toks): (String, Vec<String>) = if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            (
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                v["choices"][0]["logprobs"]["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x["token"].as_str().unwrap().to_string())
                    .collect(),
            )
        } else {
            let frames = parse_sse_frames(&body);
            let ct = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
                .collect();
            let toks = frames
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["content"].as_array())
                .flatten()
                .map(|x| x["token"].as_str().unwrap().to_string())
                .collect();
            (ct, toks)
        };
        assert_eq!(ct, "\u{FFFD}");
        assert_eq!(
            lp_toks,
            vec!["bytes:\\x3c\\x2f\\x74\\x68\\x69\\x6e\\x6b\\x3e\\xc3"]
        );
    }
}

#[test]
fn joint_utf8_continuation_does_not_leak_reasoning_token_into_content_logprobs() {
    let tok = Arc::new(edge_bpe_tokenizer(true));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 310;
    let vocab = cfg.vocab;
    let make_row = |id: u32| {
        let mut r = vec![-10.0f32; vocab];
        r[id as usize] = 10.0;
        r
    };

    // Tokens b"R\xC3" (262) then b"\xA9</think>X" (263): reasoning="Ré", content="X",
    // ONLY token 263 must appear in logprobs.content (never token 262) in both modes.
    let mock = MockStepDevice::new("joint-think", cfg, vec![eos_id], vec![])
        .with_scripted_logits(vec![make_row(262), make_row(263), make_row(eos_id)]);
    let state = ServerState::new(Arc::new(GenerationDriver::new(Box::new(mock))), tok);
    let expected_263 = "bytes:\\xa9\\x3c\\x2f\\x74\\x68\\x69\\x6e\\x6b\\x3e\\x58";
    for do_stream in [false, true] {
        let mut out = Vec::new();
        handlers::handle_chat_completions(
            &mut out,
            json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": true, "logprobs": true, "stream": do_stream, "max_tokens": 8})
                .to_string()
                .as_bytes(),
            &state,
        );
        let (st, _, body) = split_http(&out);
        assert_eq!(st, 200);
        let (rc, ct, lp_toks): (String, String, Vec<String>) = if !do_stream {
            let v: Value = serde_json::from_str(&body).unwrap();
            (
                v["choices"][0]["message"]["reasoning_content"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                v["choices"][0]["logprobs"]["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x["token"].as_str().unwrap().to_string())
                    .collect(),
            )
        } else {
            let frames = parse_sse_frames(&body);
            let rc = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["reasoning_content"].as_str())
                .collect();
            let ct = frames
                .iter()
                .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
                .collect();
            let toks = frames
                .iter()
                .filter_map(|f| f["choices"][0]["logprobs"]["content"].as_array())
                .flatten()
                .map(|x| x["token"].as_str().unwrap().to_string())
                .collect();
            (rc, ct, toks)
        };
        assert_eq!(rc, "Ré");
        assert_eq!(ct, "X");
        assert_eq!(lp_toks, vec![expected_263]);
    }
}
