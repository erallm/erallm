//! Unit tests for the `erallm` binary entrypoint.

use super::*;
use crate::cli::{
    parse_args, HelpTopic, LoadArgs, DEPRECATION_DEFAULT_HELLO_PROMPT, MAX_BENCH_PROMPT_LEN,
};
use erallm_runtime::SpeculativeMode;

fn vec_s(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn default_run_cmd(load: LoadArgs, prompt: Option<String>) -> RunCmd {
    RunCmd {
        load,
        prompt,
        system: None,
        max_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: None,
        stop: Vec::new(),
        ignore_eos: false,
        chat_template: true,
        enable_thinking: None,
        reasoning_effort: None,
    }
}

#[test]
fn cli_subcommand_parsing_backend_opts_and_dynamic_usage() {
    assert_eq!(parse_args(&[]).unwrap(), Command::Help(HelpTopic::Global));
    assert_eq!(
        parse_args(&vec_s(&["--help"])).unwrap(),
        Command::Help(HelpTopic::Global)
    );

    match parse_args(&vec_s(&[
        "serve",
        "--checkpoint",
        "/models/q4",
        "--host",
        "0.0.0.0",
        "--port",
        "9090",
        "--backend",
        "MOCK",
        "--backend-opt",
        "repeating=true",
        "--backend-opt=custom_key=val=1",
        "--speculative",
        "mtp+pld",
        "--prefill-m",
        "128",
    ]))
    .unwrap()
    {
        Command::Serve(s) => {
            assert_eq!(s.host, "0.0.0.0");
            assert_eq!(s.port, 9090);
            assert_eq!(s.load.backend, "mock");
            assert_eq!(s.load.speculative, SpeculativeMode::MtpPld);
            assert_eq!(s.load.model.as_deref(), Some("/models/q4"));
            assert_eq!(s.load.prefill_m, 128);
            let spec = s.load.to_load_spec().unwrap();
            assert_eq!(spec.speculative, SpeculativeMode::MtpPld);
            assert_eq!(
                spec.extra.get("repeating").map(String::as_str),
                Some("true")
            );
            assert_eq!(
                spec.extra.get("custom_key").map(String::as_str),
                Some("val=1")
            );
        }
        other => panic!("unexpected: {other:?}"),
    }

    // Malformed --backend-opt must fail cleanly.
    assert!(parse_args(&vec_s(&["run", "--backend-opt", "no_equals"])).is_err());
    assert!(parse_args(&vec_s(&["run", "--backend-opt", "=empty_key"])).is_err());
    assert!(parse_args(&vec_s(&["serve", "--prefill-m", "257"])).is_err());

    // Help names every backend id and is independent of the host.
    let usage = help::help_text(HelpTopic::Serve);
    assert!(usage.contains("metal"));
    assert!(usage.contains("cuda"));
    assert!(usage.contains("mock"));
    assert!(usage.contains("--backend-opt"));

    match parse_args(&vec_s(&[
        "check",
        "--dump-msl",
        "target/ref_audit/msl",
        "--arch",
        "qwen3.8",
    ]))
    .unwrap()
    {
        Command::Check(c) => {
            assert_eq!(c.arch, "qwen3.8");
            assert_eq!(
                c.dump_msl.as_deref(),
                Some(Path::new("target/ref_audit/msl"))
            );
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn check_self_test_and_mock_run_execute_0gpu() {
    run_check(&CheckCmd {
        dump_msl: None,
        dump_stq_msl: None,
        arch: "qwen4-35b".into(),
        model: None,
        offline: false,
        json: false,
    })
    .expect("0-gpu self check");

    let load = LoadArgs {
        backend: "mock".into(),
        max_seq: 1024,
        ..Default::default()
    };
    run_bench(&BenchCmd {
        load: load.clone(),
        prompt_len: 8,
        prompt_file: None,
        gen_len: 4,
        reps: 2,
        prefix_cache: false,
        json: false,
    })
    .expect("0-gpu mock bench");
    run_bench(&BenchCmd {
        load: load.clone(),
        prompt_len: 8,
        prompt_file: None,
        gen_len: 4,
        reps: 2,
        prefix_cache: true,
        json: true,
    })
    .expect("0-gpu mock bench json");

    assert_eq!(
        build_bench_prompt_ids(5, None, Some(&[10, 20, 30])).unwrap(),
        vec![10, 20, 30, 10, 20]
    );
    assert_eq!(
        build_bench_prompt_ids(2, None, Some(&[10, 20, 30])).unwrap(),
        vec![10, 20]
    );
    assert!(build_bench_prompt_ids(4, None, Some(&[])).is_err());
    assert!(build_bench_prompt_ids(0, None, None).is_err());

    match parse_args(&vec_s(&[
        "bench",
        "model_dir",
        "--prompt-len",
        "4096",
        "--prompt-file",
        "README.md",
        "--gen-len",
        "128",
    ]))
    .unwrap()
    {
        Command::Bench(b) => {
            assert_eq!(b.prompt_len, 4096);
            assert_eq!(b.prompt_file.as_deref(), Some(Path::new("README.md")));
            assert_eq!(b.gen_len, 128);
        }
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_args(&vec_s(&["bench", "m", "--prompt-len", "0"])).is_err());
    assert!(parse_args(&vec_s(&["bench", "--gen-len", "0"])).is_err());
    assert!(parse_args(&vec_s(&["bench", "--reps", "0"])).is_err());
    assert!(parse_args(&vec_s(&["bench", "--prompt-file", ""])).is_err());
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let raw = vec![
            OsString::from("bench"),
            OsString::from("--prompt-file"),
            OsString::from_vec(vec![0xff, b'x']),
        ];
        assert!(parse_args_os(&raw).is_err());
    }

    let mut run_cmd = default_run_cmd(load, Some("hi".into()));
    run_cmd.system = Some("Be concise.".into());
    run_cmd.stop = vec!["mock".into()];
    run_cmd.seed = Some(7);
    run_generate(&run_cmd).expect("0-gpu mock generate with system/stop/seed");

    let v = version_text().unwrap();
    assert!(
        v.starts_with(&format!("erallm {}\n", env!("CARGO_PKG_VERSION"))),
        "{v}"
    );
    assert!(v.contains("format: erallm-checkpoint v1"), "{v}");
    assert!(v.contains("codebook: trellis-w15 "), "{v}");
}

#[test]
fn run_prompt_input_handles_explicit_piped_stdin_and_tty_deprecation() {
    let (p, w) = resolve_run_prompt_input(Some("explicit"), false, || {
        panic!("explicit prompt must not read stdin")
    })
    .unwrap();
    assert_eq!(p, "explicit");
    assert_eq!(w, None);

    let (p, w) = resolve_run_prompt_input(None, false, || Ok("piped line\r\n".into())).unwrap();
    assert_eq!(p, "piped line");
    assert_eq!(w, None);

    assert!(resolve_run_prompt_input(None, false, || Ok("\n\r\n".into())).is_err());

    // Immediate EOF (e.g. stdin redirected from /dev/null) preserves 0.1.x fallback + warning.
    let (p, w) = resolve_run_prompt_input(None, false, || Ok(String::new())).unwrap();
    assert_eq!(p, "Hello");
    assert_eq!(w, Some(DEPRECATION_DEFAULT_HELLO_PROMPT));

    let (p, w) = resolve_run_prompt_input(None, true, || {
        panic!("TTY fallback must not block reading stdin")
    })
    .unwrap();
    assert_eq!(p, "Hello");
    assert_eq!(w, Some(DEPRECATION_DEFAULT_HELLO_PROMPT));

    // Loopback host allowlist must include non-127.0.0.1 loopback binds like 127.0.0.2,
    // and `--allowed-host` extends or disables (`*`) the allowlist cleanly.
    let allowed = serve_opts::default_allowed_hosts("127.0.0.2");
    assert!(allowed.contains(&"127.0.0.2".to_string()), "{allowed:?}");
    assert!(allowed.contains(&"127.0.0.1".to_string()), "{allowed:?}");

    let extended = resolve_allowed_hosts("127.0.0.1", &["host.docker.internal".into()]);
    assert!(extended.contains(&"host.docker.internal".to_string()));
    assert!(extended.contains(&"127.0.0.1".to_string()));
    assert!(resolve_allowed_hosts("127.0.0.1", &["*".into()]).is_empty());

    match parse_args(&vec_s(&[
        "serve",
        "m",
        "--allowed-host",
        "host.docker.internal",
        "--allowed-host",
        "tunnel.example.com",
    ]))
    .unwrap()
    {
        Command::Serve(s) => {
            assert_eq!(
                s.allowed_hosts,
                vec!["host.docker.internal", "tunnel.example.com"]
            );
        }
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_args(&vec_s(&["serve", "m", "--allowed-host", ""])).is_err());
}

#[test]
fn render_run_prompt_includes_system_message() {
    let mut cmd = default_run_cmd(LoadArgs::default(), Some("user question".into()));
    cmd.system = Some("Answer in one sentence.".into());
    let (rendered, thinking) = render_run_prompt(&cmd, "user question").unwrap();
    assert!(thinking);
    assert!(rendered.contains("Answer in one sentence."), "{rendered}");
    assert!(rendered.contains("user question"), "{rendered}");
}

#[test]
fn bench_json_schema_has_all_required_fields() {
    let row = format_bench_rep_json(&BenchRepRow {
        rep: 0,
        backend: "mock",
        prompt_tokens: 16,
        completion_tokens: 4,
        prefill_secs: 0.25,
        decode_secs: 0.5,
        prefill_tps: 64.0,
        decode_tps: 6.0,
        hash: 0x0123_4567_89ab_cdef,
    });
    assert_eq!(row["rep"], 0);
    assert_eq!(row["backend"], "mock");
    assert_eq!(row["prompt_tokens"], 16);
    assert_eq!(row["completion_tokens"], 4);
    assert_eq!(row["prefill_secs"], 0.25);
    assert_eq!(row["decode_secs"], 0.5);
    assert_eq!(row["prefill_tps"], 64.0);
    assert_eq!(row["decode_tps"], 6.0);
    assert_eq!(row["hash"], "0123456789abcdef");
}

#[cfg(unix)]
#[test]
fn checkpoint_tokenizer_symlink_is_rejected() {
    use erallm_runtime::fixtures;
    let dir = fixtures::qwen4_checkpoint("cli_tok_symlink");
    std::fs::write(dir.join("tok_real.json"), b"{}").unwrap();
    std::os::unix::fs::symlink(dir.join("tok_real.json"), dir.join("tokenizer.json")).unwrap();
    let digest = erallm_format::verify_builtin_trellis_w15().unwrap();
    let err = check_checkpoint(&dir, true, &digest, &[]).unwrap_err();
    assert!(format!("{err:#}").contains("regular file"), "{err:#}");
    let err = load_tokenizer_or_mock(&dir, "mock").unwrap_err();
    fixtures::cleanup(&dir);
    assert!(format!("{err:#}").contains("regular file"), "{err:#}");
}

#[test]
fn check_native_checkpoint_contract_0gpu() {
    use erallm_runtime::fixtures;
    let backends = vec!["mock".to_string()];
    let digest = erallm_format::verify_builtin_trellis_w15().unwrap();
    check_checkpoint(
        &fixtures::minimal_checkpoint_dir(),
        true,
        &digest,
        &backends,
    )
    .expect("minimal_checkpoint json");
    check_checkpoint(
        &fixtures::minimal_checkpoint_dir(),
        false,
        &digest,
        &backends,
    )
    .expect("minimal_checkpoint text");

    let qwen4 = fixtures::qwen4_checkpoint("cli_check_qwen4");
    check_checkpoint(&qwen4, false, &digest, &backends).expect("qwen4 fixture");
    std::fs::write(qwen4.join("config.json"), "{}").unwrap();
    let err = check_checkpoint(&qwen4, true, &digest, &backends).unwrap_err();
    assert!(format!("{err:#}").contains("config.json"), "{err:#}");
    fixtures::cleanup(&qwen4);

    assert!(parse_args(&vec_s(&["check", "--model", "x"])).is_err());
    match parse_args(&vec_s(&["check", "--checkpoint", "x", "--json"])).unwrap() {
        Command::Check(c) => {
            assert!(c.json);
            assert_eq!(c.model.as_deref(), Some("x"));
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn bench_prompt_bounds_reject_before_allocation_and_preserve_pattern() {
    // Normal synthetic pattern matches prior `((i % 200) + 32) as u32` across wraparound.
    let synthetic = build_bench_prompt_ids(205, Some(205), None).unwrap();
    let expected: Vec<u32> = (0..205).map(|i| ((i % 200) + 32) as u32).collect();
    assert_eq!(synthetic, expected);

    // Cyclic file token pattern at exact max_context boundary succeeds cleanly.
    assert_eq!(
        build_bench_prompt_ids(6, Some(6), Some(&[7, 8, 9, 10])).unwrap(),
        vec![7, 8, 9, 10, 7, 8]
    );

    // Zero prompt length and empty file tokens preserve exact CLI error strings (no extra prefix).
    assert_eq!(
        build_bench_prompt_ids(0, Some(64), None)
            .unwrap_err()
            .to_string(),
        "--prompt-len must be >= 1"
    );
    assert_eq!(
        build_bench_prompt_ids(4, Some(64), Some(&[]))
            .unwrap_err()
            .to_string(),
        "--prompt-file tokenized to 0 tokens"
    );

    // Lengths exceeding driver max_context fail with ContextLengthExceeded before allocation.
    for huge in [65usize, 1 << 30, usize::MAX] {
        let err = build_bench_prompt_ids(huge, Some(64), None).unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<RuntimeError>(),
                Some(RuntimeError::ContextLengthExceeded {
                    prompt_tokens,
                    max_context: 64
                }) if *prompt_tokens == huge
            ),
            "{huge}: {err:#}"
        );
    }

    // Lengths exceeding MAX_BENCH_PROMPT_LEN fail with InvalidInput even when max_context is None
    // or absurdly large.
    for huge in [MAX_BENCH_PROMPT_LEN + 1, 1 << 30, usize::MAX] {
        for ctx in [None, Some(usize::MAX)] {
            let err = build_bench_prompt_ids(huge, ctx, None).unwrap_err();
            assert!(
                matches!(
                    err.downcast_ref::<RuntimeError>(),
                    Some(RuntimeError::InvalidInput(_))
                ),
                "{huge}/{ctx:?}: {err:#}"
            );
        }
    }

    // Direct fallible reservation proves try_reserve_exact maps capacity overflow cleanly.
    let res_err = try_reserve_prompt_tokens(usize::MAX).unwrap_err();
    assert!(
        matches!(res_err, RuntimeError::InvalidInput(_)),
        "{res_err}"
    );

    // End-to-end run_bench rejects over-context and over-ceiling prompts BEFORE reading
    // --prompt-file or allocating the prompt buffer.
    let bounded_load = LoadArgs {
        backend: "mock".into(),
        max_seq: 16,
        max_seq_explicit: true,
        ..Default::default()
    };
    for huge in [17usize, 1 << 30, usize::MAX] {
        let err = run_bench(&BenchCmd {
            load: bounded_load.clone(),
            prompt_len: huge,
            prompt_file: Some(std::path::PathBuf::from("/nonexistent/never_read.txt")),
            gen_len: 1,
            reps: 1,
            prefix_cache: false,
            json: false,
        })
        .unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<RuntimeError>(),
                Some(RuntimeError::ContextLengthExceeded {
                    prompt_tokens,
                    max_context: 16
                }) if *prompt_tokens == huge
            ),
            "{huge}: {err:#}"
        );
    }

    let unbounded_load = LoadArgs {
        backend: "mock".into(),
        ..Default::default()
    };
    for huge in [MAX_BENCH_PROMPT_LEN + 1, 1 << 30, usize::MAX] {
        let err = run_bench(&BenchCmd {
            load: unbounded_load.clone(),
            prompt_len: huge,
            prompt_file: Some(std::path::PathBuf::from("/nonexistent/never_read.txt")),
            gen_len: 1,
            reps: 1,
            prefix_cache: false,
            json: false,
        })
        .unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<RuntimeError>(),
                Some(RuntimeError::InvalidInput(_))
            ),
            "{huge}: {err:#}"
        );
    }

    // Exact max_context boundary succeeds end-to-end on mock backend.
    run_bench(&BenchCmd {
        load: bounded_load,
        prompt_len: 16,
        prompt_file: None,
        gen_len: 1,
        reps: 1,
        prefix_cache: false,
        json: false,
    })
    .expect("exact max_context bench succeeds");
}
