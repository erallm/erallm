use std::path::Path;

use serde_json::{json, Map, Value};

use super::*;

fn make_synthetic_qwen4_tokenizer() -> BpeTokenizer {
    let (b2c, _) = build_gpt2_byte_maps();
    let mut vocab = Map::new();
    for b in 0u16..256 {
        vocab.insert(b2c[usize::from(b)].to_string(), Value::from(b));
    }
    let mut next_id = 256u32;
    let mut merges = Vec::<Value>::new();
    let mut add_merge = |a: &str, b: &str, vocab: &mut Map<String, Value>| {
        let merged = format!("{a}{b}");
        merges.push(Value::String(format!("{a} {b}")));
        vocab.insert(merged, Value::from(next_id));
        next_id += 1;
    };
    let enc_bytes = |s: &str| -> Vec<String> {
        s.as_bytes()
            .iter()
            .map(|&b| b2c[usize::from(b)].to_string())
            .collect()
    };
    add_merge("H", "e", &mut vocab);
    add_merge("He", "l", &mut vocab);
    add_merge("Hel", "l", &mut vocab);
    add_merge("Hell", "o", &mut vocab);
    let sp = b2c[usize::from(b' ')].to_string();
    add_merge(&sp, "w", &mut vocab);
    let spw = format!("{sp}w");
    add_merge(&spw, "o", &mut vocab);
    let spwo = format!("{spw}o");
    add_merge(&spwo, "r", &mut vocab);
    let spwor = format!("{spwo}r");
    add_merge(&spwor, "l", &mut vocab);
    let spworl = format!("{spwor}l");
    add_merge(&spworl, "d", &mut vocab);
    let ni = enc_bytes("你");
    add_merge(&ni[0], &ni[1], &mut vocab);

    let root = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 248044, "content": "<|endoftext|>", "special": true},
            {"id": 248045, "content": "<|im_start|>", "special": true},
            {"id": 248046, "content": "<|im_end|>", "special": true},
            {"id": 248058, "content": "<tool_call>", "special": false},
            {"id": 248059, "content": "</tool_call>", "special": false},
            {"id": 248068, "content": "<think>", "special": false},
            {"id": 248069, "content": "</think>", "special": false}
        ],
        "model": {
            "type": "BPE",
            "vocab": Value::Object(vocab),
            "merges": Value::Array(merges)
        }
    });
    BpeTokenizer::from_json_bytes(root.to_string().as_bytes()).expect("synthetic tokenizer")
}

#[test]
fn bpe_tokenizer_roundtrip_special_ascii_utf8_cjk_and_streaming() {
    let tok = make_synthetic_qwen4_tokenizer();
    assert_eq!(tok.default_eos_ids(), vec![248_046, 248_044]);

    let sample = "<|im_start|>user\nHello world! It's 2026: 你好世界 🚀<|im_end|>\n<|im_start|>assistant\n<think>思考中</think>42<|im_end|>";
    let ids = tok.encode(sample, true);
    assert_eq!(ids[0], 248_045, "leading <|im_start|>");
    assert!(ids.contains(&248_046), "must encode <|im_end|>");
    assert!(ids.contains(&248_068), "must encode <think>");
    assert!(ids.contains(&248_069), "must encode </think>");
    assert_eq!(tok.decode(&ids, false), sample);

    let cjk_ids = tok.encode("你好世界 🚀", true);
    let mut sdec = StreamDecoder::new(&tok, true);
    let mut streamed = String::new();
    for &id in &cjk_ids {
        let chunk = sdec.push(id);
        assert!(
            !chunk.contains('\u{FFFD}'),
            "stream chunk emitted replacement char: {chunk:?}"
        );
        streamed.push_str(&chunk);
    }
    streamed.push_str(&sdec.finish());
    assert_eq!(streamed, "你好世界 🚀");

    // Optional local read-only Qwen4 tokenizer parity check when ERALLM_TEST_TOKENIZER_125B is set.
    if let Some(path) = std::env::var_os("ERALLM_TEST_TOKENIZER_125B") {
        let real_tok = Path::new(&path);
        let rtok = BpeTokenizer::from_file(real_tok).unwrap_or_else(|e| {
            panic!(
                "ERALLM_TEST_TOKENIZER_125B={} must be a readable tokenizer.json: {e}",
                real_tok.display()
            )
        });
        let r_ids = rtok.encode(sample, true);
        assert_eq!(r_ids[0], 248_045);
        assert!(r_ids.contains(&248_068));
        assert!(r_ids.contains(&248_069));
        assert_eq!(rtok.decode(&r_ids, false), sample);
    }
}

#[test]
fn bpe_fast_heap_bit_exact_vs_sweep_and_fast_on_32kb_cjk() {
    let tok = make_synthetic_qwen4_tokenizer();
    let mut scratch = BpeScratch::default();
    for piece in [
        "",
        "a",
        "aa",
        "aaa",
        "aaaa",
        "aaaaa",
        "aaaaaa",
        "Hello",
        "你好世界",
        "🚀",
    ] {
        let mut got = Vec::new();
        tok.bpe_encode_piece_into(piece, &mut got, &mut scratch);
        assert_eq!(
            got,
            tok.encode_piece_sweep_ref(piece),
            "heap vs sweep mismatch on {piece:?}"
        );
    }

    let (b2c, _) = build_gpt2_byte_maps();
    let mut vocab = Map::new();
    for (b, ch) in b2c.iter().enumerate() {
        vocab.insert(ch.to_string(), json!(b));
    }
    vocab.insert("aa".into(), json!(256));
    vocab.insert("aaa".into(), json!(257));
    let non_mono_json = serde_json::to_vec(&json!({
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["aa a", "a a"]
        },
        "added_tokens": []
    }))
    .unwrap();
    let nm = BpeTokenizer::from_json_bytes(&non_mono_json).unwrap();
    for piece in ["a", "aa", "aaa", "aaaa", "aaaaa", "aaaaaa", "aaaaaaa"] {
        let mut got = Vec::new();
        nm.bpe_encode_piece_into(piece, &mut got, &mut scratch);
        assert_eq!(
            got,
            nm.encode_piece_sweep_ref(piece),
            "non-monotone mismatch on {piece:?}"
        );
    }
    assert_eq!(nm.encode("aaaa", true), vec![256, 256]);
    assert_eq!(nm.encode("aaa", true), vec![257]);

    if let Some(path) = std::env::var_os("ERALLM_TEST_TOKENIZER_35B") {
        let real_tok = Path::new(&path);
        let rtok = BpeTokenizer::from_file(real_tok).unwrap_or_else(|e| {
            panic!(
                "ERALLM_TEST_TOKENIZER_35B={} must be a readable tokenizer.json: {e}",
                real_tok.display()
            )
        });
        let seed_cjk = "不妙于事医德回执宣導小将幼年心田打针推敲松柏正弦海鸥灵兽磨炼粗壮锯齿主人翁可满足女孩的最后在有人会职业的都不好加入书架科学合理的主要问题行之有效的二千历险安靜房网明示高音龙族在原她要往生所持隔天大人的有效果费用由其他地方市场发展本来就是有关负责人施策热卖线段装修风格拌匀拿著末尾车尾的一块主要通过全面贯彻名列前茅";
        let mid_cjk = seed_cjk.repeat(3);
        let mut got_heap = Vec::new();
        rtok.bpe_encode_piece_into(&mid_cjk, &mut got_heap, &mut scratch);
        let got_sweep = rtok.encode_piece_sweep_ref(&mid_cjk);
        assert_eq!(
            got_heap, got_sweep,
            "O(L log L) heap BPE must match batch sweep bit-for-bit"
        );
        assert_eq!(rtok.decode(&got_heap, false), mid_cjk);

        let big_cjk = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think></think>",
            seed_cjk.repeat(76)
        );
        let t0 = std::time::Instant::now();
        let big_ids = rtok.encode(&big_cjk, true);
        let _dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(rtok.decode(&big_ids, false), big_cjk);
        #[cfg(not(debug_assertions))]
        assert!(
            _dt_ms < 50.0,
            "33 KB contiguous CJK encode took {_dt_ms:.2} ms (expected < 50 ms)"
        );
    }
}

#[test]
fn combining_marks_and_pretokenize_rules() {
    assert!(is_combining_mark('\u{093E}'));
    assert!(is_combining_mark('\u{094D}'));
    assert_eq!(
        qwen_pretokenize("\u{0915}\u{094D}\u{0937}"),
        vec!["\u{0915}\u{094D}\u{0937}"]
    );
    assert_eq!(
        qwen_pretokenize("It's 42\n  world"),
        vec!["It", "'s", " ", "4", "2", "\n", " ", " world"]
    );
    assert_eq!(
        qwen_pretokenize("WE'RE I'Ve you'LL don'T I'M he'D it'S"),
        vec![
            "WE", "'RE", " I", "'Ve", " you", "'LL", " don", "'T", " I", "'M", " he", "'D", " it",
            "'S"
        ]
    );
}

#[test]
fn bpe_loader_rejects_u32_overflow_ids_and_preserves_first_merge_rank() {
    let over_u32 = u64::from(u32::MAX) + 1;

    // 1. Vocab ID > u32::MAX must fail closed instead of silently wrapping to 0.
    let bad_vocab = json!({
        "model": {
            "type": "BPE",
            "vocab": { "a": 0, "b": over_u32 },
            "merges": []
        }
    });
    let err = BpeTokenizer::from_json_bytes(bad_vocab.to_string().as_bytes())
        .expect_err("vocab id > u32::MAX must fail");
    assert!(err.to_string().contains("exceeds u32::MAX"), "{err}");

    // 2. added_tokens ID > u32::MAX must fail closed instead of silently wrapping.
    let bad_added = json!({
        "added_tokens": [
            { "id": over_u32, "content": "<|extra|>", "special": true }
        ],
        "model": {
            "type": "BPE",
            "vocab": { "a": 0 },
            "merges": []
        }
    });
    let err = BpeTokenizer::from_json_bytes(bad_added.to_string().as_bytes())
        .expect_err("added_token id > u32::MAX must fail");
    assert!(err.to_string().contains("exceeds u32::MAX"), "{err}");

    // 3. Duplicate merge pair must keep its earliest (highest-priority) rank.
    let (b2c, _) = build_gpt2_byte_maps();
    let mut vocab = Map::new();
    for b in 0u16..256 {
        vocab.insert(b2c[usize::from(b)].to_string(), Value::from(b));
    }
    vocab.insert("ab".into(), Value::from(256u16));
    vocab.insert("bc".into(), Value::from(257u16));
    let dup_merges = json!({
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["a b", "b c", "a b"]
        }
    });
    let tok = BpeTokenizer::from_json_bytes(dup_merges.to_string().as_bytes())
        .expect("duplicate merge tokenizer");
    // "a b" (rank 0) beats "b c" (rank 1); overwriting it with rank 2 would encode as ["a", "bc"].
    assert_eq!(tok.encode("abc", false), vec![256, u32::from(b'c')]);
}
