//! Unit tests for the `erallm` binary entrypoint.

use super::*;
use crate::cli::{parse_args, HelpTopic};
use erallm_runtime::SpeculativeMode;

fn vec_s(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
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
        checkpoint_dir: None,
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
    })
    .expect("0-gpu mock bench");

    assert_eq!(
        build_bench_prompt_ids(5, Some(&[10, 20, 30])).unwrap(),
        vec![10, 20, 30, 10, 20]
    );
    assert_eq!(
        build_bench_prompt_ids(2, Some(&[10, 20, 30])).unwrap(),
        vec![10, 20]
    );
    assert!(build_bench_prompt_ids(4, Some(&[])).is_err());
    assert!(build_bench_prompt_ids(0, None).is_err());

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

    run_generate(&RunCmd {
        load,
        prompt: "hi".into(),
        max_tokens: 16,
        temperature: 0.0,
        ignore_eos: false,
        chat_template: true,
        enable_thinking: None,
        reasoning_effort: None,
    })
    .expect("0-gpu mock generate");
    let v = version_text().unwrap();
    assert!(
        v.starts_with(&format!("erallm {}\n", env!("CARGO_PKG_VERSION"))),
        "{v}"
    );
    assert!(v.contains("format: erallm-checkpoint v1"), "{v}");
    assert!(v.contains("codebook: trellis-w15 "), "{v}");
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
            assert_eq!(c.checkpoint_dir.as_deref(), Some(Path::new("x")));
        }
        other => panic!("unexpected: {other:?}"),
    }
}
