use std::sync::Arc;
use std::time::Instant;

/// Minimal local SplitMix64 fixture (keeps this L1 crate free of same-layer dev-dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    fn from_seed(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f64_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Temperature-1 softmax sampling over the finite (unmasked) logits.
fn sample_logits(logits: &[f32], rng: &mut SplitMix64) -> u32 {
    let max = logits
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f32::MIN, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&x| {
            if x.is_finite() {
                f64::from(x - max).exp()
            } else {
                0.0
            }
        })
        .collect();
    let mut target = rng.next_f64_unit() * weights.iter().sum::<f64>();
    let mut last = 0u32;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last = i as u32;
            if target < w {
                return last;
            }
            target -= w;
        }
    }
    last
}
use serde_json::Value;

use crate::{
    build_gpt2_byte_maps, split_thinking_output, synthetic_byte_tokenizer, BpeTokenizer,
    JsonObjectConstrainedMask, JsonVocabIndex, MAX_JSON_DEPTH,
};

fn rich_json_bpe_tokenizer() -> BpeTokenizer {
    let (b2c, _) = build_gpt2_byte_maps();
    let mut vocab = serde_json::Map::new();
    for b in 0u16..256 {
        vocab.insert(b2c[usize::from(b)].to_string(), Value::from(b));
    }
    let multi = [
        "{\"", "\": ", "\", \"", "\":\"", "\",", "\"}", "]}", "true", "false", "null", "true,",
        "false,", "null,", " }", " ]", "\n  \"", "hello", "world", "42", "-0.5e-2", "1e999", "\\n",
        "\\\"", "\\u0041", "\\uD800", "中文", "😀", "a\x00b",
    ];
    for (idx, piece) in multi.iter().enumerate() {
        let encoded: String = piece
            .as_bytes()
            .iter()
            .map(|&b| b2c[usize::from(b)])
            .collect();
        vocab.insert(encoded, Value::from(256u64 + idx as u64));
    }
    let root = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 300, "content": "<|im_end|>", "special": true},
            {"id": 301, "content": "<think>", "special": false},
            {"id": 302, "content": "</think>", "special": false}
        ],
        "model": {
            "type": "BPE",
            "vocab": Value::Object(vocab),
            "merges": []
        }
    });
    BpeTokenizer::from_json_bytes(root.to_string().as_bytes()).expect("rich bpe")
}

fn sample_constrained_json(
    tok: &BpeTokenizer,
    index: &Arc<JsonVocabIndex>,
    thinking_enabled: bool,
    eos_id: u32,
    think_close_id: u32,
    seed: u64,
) -> String {
    let vocab_size = 305usize;
    let mut mask =
        JsonObjectConstrainedMask::new(Arc::clone(index), thinking_enabled, vec![eos_id]);
    let mut rng = SplitMix64::from_seed(seed);
    let mut ids = Vec::new();

    for step in 0..256 {
        let mut logits = vec![0.0f32; vocab_size];
        for slot in &mut logits {
            *slot = (rng.next_f64_unit() as f32) * 2.0 - 1.0;
        }
        logits[usize::from(b'"')] += 4.5;
        logits[usize::from(b'}')] += 4.5;
        logits[usize::from(b']')] += 4.5;
        logits[256 + 5] += 3.0; // `"}`
        logits[eos_id as usize] += 6.0;
        if thinking_enabled && step >= 2 {
            logits[think_close_id as usize] += 6.0;
        }
        if step > 120 {
            logits[usize::from(b'"')] += 6.0;
            logits[usize::from(b'}')] += 6.0;
            logits[usize::from(b']')] += 6.0;
            logits[256 + 5] += 6.0;
        }

        mask.mask_logits(&mut logits);
        assert!(
            logits.iter().any(|x| x.is_finite()),
            "seed={seed} step={step}: mask left zero finite logits"
        );
        let next = sample_logits(&logits, &mut rng);
        if next == eos_id {
            break;
        }
        mask.accept_token(next);
        ids.push(next);
    }

    assert!(
        mask.is_complete(),
        "seed={seed}: failed to complete JSON object"
    );
    tok.decode(&ids, true)
}

#[test]
fn random_sampling_100_seeds_produces_valid_json_objects_with_and_without_thinking() {
    let tok = rich_json_bpe_tokenizer();
    let index = Arc::new(JsonVocabIndex::from_tokenizer(&tok));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let think_close_id = tok.token_to_id("</think>").unwrap();

    for thinking_enabled in [false, true] {
        for seed in 1u64..=100 {
            let raw = sample_constrained_json(
                &tok,
                &index,
                thinking_enabled,
                eos_id,
                think_close_id,
                seed + if thinking_enabled { 10_000 } else { 0 },
            );
            let (rc, content) = split_thinking_output(&raw, thinking_enabled);
            if thinking_enabled {
                assert!(rc.is_some(), "seed={seed}: expected reasoning split");
            }
            let parsed: Value = serde_json::from_str(&content).unwrap_or_else(|e| {
                panic!("seed={seed} thinking={thinking_enabled} invalid JSON `{content}`: {e}")
            });
            assert!(
                parsed.is_object(),
                "seed={seed} thinking={thinking_enabled} expected object, got {parsed}"
            );
        }
    }
}

#[test]
fn json_mask_blocks_surrogates_control_bytes_overflow_numbers_and_excess_depth() {
    let tok = synthetic_byte_tokenizer().expect("synthetic");
    let index = Arc::new(JsonVocabIndex::from_tokenizer(&tok));
    let eos_id = tok.token_to_id("<|im_end|>").unwrap();
    let vocab_size = 248_075usize;

    let mut mask = JsonObjectConstrainedMask::new(Arc::clone(&index), false, vec![eos_id]);
    let feed = |m: &mut JsonObjectConstrainedMask, s: &str| {
        for &b in s.as_bytes() {
            m.accept_token(u32::from(b));
        }
    };

    feed(&mut mask, "{\"k\":\"");
    let mut logits = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits);
    for ctrl in 0u8..0x20 {
        assert!(!logits[usize::from(ctrl)].is_finite(), "ctrl 0x{ctrl:02x}");
    }
    assert!(logits[usize::from(b'a')].is_finite());
    assert!(logits[usize::from(b'"')].is_finite());
    assert!(!logits[eos_id as usize].is_finite());

    feed(&mut mask, "\\uD");
    let mut logits_u = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_u);
    assert!(logits_u[usize::from(b'7')].is_finite());
    assert!(logits_u[usize::from(b'8')].is_finite()); // high surrogate start U+D800..U+DBFF
    assert!(logits_u[usize::from(b'B')].is_finite());
    assert!(!logits_u[usize::from(b'C')].is_finite()); // lone low surrogate U+DC00..U+DFFF forbidden
    assert!(!logits_u[usize::from(b'F')].is_finite());

    // Valid escaped supplementary pair \uD83D\uDE00 across token boundaries, while lone high surrogate is blocked.
    feed(&mut mask, "83D");
    let mut logits_surr = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_surr);
    assert!(logits_surr[usize::from(b'\\')].is_finite());
    assert!(!logits_surr[usize::from(b'"')].is_finite());
    assert!(!logits_surr[usize::from(b'a')].is_finite());
    feed(&mut mask, "\\");
    let mut logits_surr_u = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_surr_u);
    assert!(logits_surr_u[usize::from(b'u')].is_finite());
    assert!(!logits_surr_u[usize::from(b'n')].is_finite());
    feed(&mut mask, "uD");
    let mut logits_low = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_low);
    assert!(logits_low[usize::from(b'C')].is_finite());
    assert!(logits_low[usize::from(b'E')].is_finite());
    assert!(!logits_low[usize::from(b'7')].is_finite());
    assert!(!logits_low[usize::from(b'8')].is_finite());
    feed(&mut mask, "E00\"}");
    assert!(mask.is_complete());
    let parsed_surr: Value = serde_json::from_str("{\"k\":\"\\uD83D\\uDE00\"}").unwrap();
    assert_eq!(parsed_surr["k"], "😀");

    mask.reset();
    feed(&mut mask, "{\"n\":1e99");
    let mut logits_e = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_e);
    assert!(!logits_e[usize::from(b'9')].is_finite());
    assert!(logits_e[usize::from(b'}')].is_finite());

    mask.reset();
    feed(&mut mask, "{\"a\":");
    for _ in 1..MAX_JSON_DEPTH {
        feed(&mut mask, "[");
    }
    let mut logits_d = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_d);
    assert!(!logits_d[usize::from(b'{')].is_finite());
    assert!(!logits_d[usize::from(b'[')].is_finite());
    assert!(logits_d[usize::from(b'1')].is_finite());
    assert!(logits_d[usize::from(b']')].is_finite());

    mask.reset();
    feed(&mut mask, "{}");
    assert!(mask.is_complete());
    let mut logits_done = vec![1.0f32; vocab_size];
    mask.mask_logits(&mut logits_done);
    assert!(logits_done[eos_id as usize].is_finite());
    assert!(logits_done[usize::from(b' ')].is_finite());
    assert!(!logits_done[usize::from(b'{')].is_finite());
    assert!(!logits_done[usize::from(b'a')].is_finite());
}

#[test]
fn json_mask_validates_think_close_suffixes_and_suppresses_ordinary_stop_ids_until_done() {
    // 1. Ordinary-token stop ID ('a' and '}') must stay suppressed until JsonState::Done.
    let tok = synthetic_byte_tokenizer().expect("synthetic");
    let index = Arc::new(JsonVocabIndex::from_tokenizer(&tok));
    let mut mask = JsonObjectConstrainedMask::new(
        Arc::clone(&index),
        false,
        vec![u32::from(b'a'), u32::from(b'}')],
    );
    assert!(!mask.allow_empty_fallback());
    mask.accept_token(u32::from(b'{'));
    mask.accept_token(u32::from(b'"'));
    let mut logits = vec![1.0f32; 248_075];
    mask.mask_logits(&mut logits);
    assert!(!logits[usize::from(b'a')].is_finite());
    assert!(logits[usize::from(b'b')].is_finite());
    mask.accept_token(u32::from(b'b'));
    mask.accept_token(u32::from(b'"'));
    mask.accept_token(u32::from(b':'));
    mask.accept_token(u32::from(b'1'));
    logits.fill(1.0);
    mask.mask_logits(&mut logits);
    // '}' is an effective stop ID so it cannot fire before Done (driver stops before emitting it).
    assert!(!logits[usize::from(b'}')].is_finite());

    // 2. Single-token and split-token </think> suffixes must be validated before admission.
    let entries: Vec<(u32, &[u8], bool)> = vec![
        (0, b"</think>x", false),
        (1, b"</think>{", false),
        (2, b"</th", false),
        (3, b"ink>x", false),
        (4, b"ink>{", false),
        (5, b"}", false),
        (6, b"<|im_end|>", true),
    ];
    let think_idx = Arc::new(JsonVocabIndex::from_entries(&entries, None));
    let mut tmask = JsonObjectConstrainedMask::new(Arc::clone(&think_idx), true, vec![6]);

    let mut l0 = vec![1.0f32; 7];
    tmask.mask_logits(&mut l0);
    assert!(!l0[0].is_finite(), "</think>x must be masked out");
    assert!(l0[1].is_finite(), "</think>{{ must be allowed");
    assert!(l0[2].is_finite(), "partial </th must be allowed");
    assert!(!l0[6].is_finite(), "EOS must be masked out during thinking");

    // Advance across split boundary "</th" -> now "ink>x" must be blocked while "ink>{" passes.
    tmask.accept_token(2);
    let mut l1 = vec![1.0f32; 7];
    tmask.mask_logits(&mut l1);
    assert!(!l1[3].is_finite(), "split ink>x must be masked out");
    assert!(l1[4].is_finite(), "split ink>{{ must be allowed");
    tmask.accept_token(4);
    tmask.accept_token(5);
    assert!(tmask.is_complete());

    // 3. Oversized (> 65,535 bytes) token `"{}" + 65_533 spaces + "x"` must NOT truncate validation.
    let mut oversized = Vec::with_capacity(65_536);
    oversized.extend_from_slice(b"{}");
    oversized.resize(65_535, b' ');
    oversized.push(b'x');
    let big_entries: Vec<(u32, &[u8], bool)> = vec![
        (0, oversized.as_slice(), false),
        (1, b"{}", false),
        (2, b"<|im_end|>", true),
    ];
    let big_idx = Arc::new(JsonVocabIndex::from_entries(&big_entries, None));
    let mut big_mask = JsonObjectConstrainedMask::new(big_idx, false, vec![2]);
    let mut l_big = vec![1.0f32; 3];
    big_mask.mask_logits(&mut l_big);
    assert!(
        !l_big[0].is_finite(),
        "oversized token with trailing x must be masked"
    );
    assert!(l_big[1].is_finite(), "valid {{}} token must pass");
}

#[test]
fn synthetic_248k_vocab_single_step_mask_latency_is_sub_millisecond() {
    // Realistic 248,320-token BPE distribution (~92% regular words/identifiers, ~8% punctuation/digits/JSON).
    const V: usize = 248_320;
    let mut owned: Vec<Vec<u8>> = Vec::with_capacity(V);
    for i in 0..256u16 {
        owned.push(vec![i as u8]);
    }
    let punct: [&[u8]; 8] = [
        b"\": \"", b"\", \"", b"\"}", b" 123", b" true", b" false", b" null", b"\n  \"",
    ];
    let words: [&[u8]; 8] = [
        b"hello", b"world", b"json", b"value", b"token", b"alpha", b"beta", b"gamma",
    ];
    for i in 256..(V - 2) {
        let mut s = if i % 16 == 0 {
            punct[(i / 16) % punct.len()].to_vec()
        } else {
            words[i % words.len()].to_vec()
        };
        if i % 16 != 0 {
            s.push(b'a' + ((i / 8) % 26) as u8);
        }
        owned.push(s);
    }
    owned.push(b"</think>".to_vec());
    owned.push(b"<|im_end|>".to_vec());

    let entries: Vec<(u32, &[u8], bool)> = owned
        .iter()
        .enumerate()
        .map(|(i, b)| (i as u32, b.as_slice(), i == V - 1))
        .collect();
    let index = Arc::new(JsonVocabIndex::from_entries(&entries, Some((V - 2) as u32)));
    let mut mask = JsonObjectConstrainedMask::new(index, false, vec![(V - 1) as u32]);

    let mut logits = vec![1.0f32; V];
    let steps = [
        u32::from(b'{'),
        u32::from(b'"'),
        u32::from(b'k'),
        u32::from(b'"'),
        u32::from(b':'),
        u32::from(b'1'),
        u32::from(b'}'),
    ];
    let mut samples_us = Vec::new();
    for _ in 0..5 {
        mask.reset();
        for &tok in &steps {
            logits.fill(1.0);
            let t0 = Instant::now();
            mask.mask_logits(&mut logits);
            samples_us.push(t0.elapsed().as_micros());
            assert!(logits[tok as usize].is_finite());
            mask.accept_token(tok);
        }
    }
    samples_us.sort_unstable();
    let median_us = samples_us[samples_us.len() / 2];
    #[cfg(not(debug_assertions))]
    assert!(
        median_us < 250,
        "median V=248,320 mask step {median_us} us >= 250 us gate"
    );
    #[cfg(debug_assertions)]
    assert!(
        median_us < 25_000,
        "debug median V=248,320 mask step {median_us} us unexpectedly slow"
    );
}
