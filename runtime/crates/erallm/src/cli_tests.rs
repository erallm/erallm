//! Unit tests for CLI parsing, validation, aliases, deprecations, and `serve` security helpers.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use erallm_runtime::{fixtures, SpeculativeMode};

use crate::cli::{
    non_loopback_no_key_warning, parse_args, Command, HelpTopic, RunCmd, ServeCmd,
    DEPRECATION_CHECKPOINT, DEPRECATION_MAX_SEQ, DEPRECATION_SERVED_NAME, MAX_BENCH_PROMPT_LEN,
};
use crate::hf_resolve::resolve_model_ref_offline_only;
use crate::serve_opts::{
    default_allowed_hosts, is_loopback_host, load_api_key_file, normalize_bind_host,
};

fn v(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn run(items: &[&str]) -> Result<RunCmd> {
    match parse_args(&v(items))? {
        Command::Run(r) => Ok(r),
        other => panic!("unexpected: {other:?}"),
    }
}

fn serve(items: &[&str]) -> Result<ServeCmd> {
    match parse_args(&v(items))? {
        Command::Serve(s) => Ok(s),
        other => panic!("unexpected: {other:?}"),
    }
}

fn env_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    let map: HashMap<&str, String> = pairs.iter().map(|(k, v)| (*k, (*v).to_string())).collect();
    move |k| map.get(k).cloned()
}

#[test]
fn bool_flags_parse_strictly() {
    assert!(run(&["run", "m", "--ignore-eos"]).unwrap().ignore_eos);
    assert!(!run(&["run", "m", "--ignore-eos=false"]).unwrap().ignore_eos);
    assert!(run(&["run", "m", "--ignore-eos=1"]).unwrap().ignore_eos);
    assert!(!run(&["run", "m", "--ignore-eos=0"]).unwrap().ignore_eos);
    let err = run(&["run", "m", "--ignore-eos=yes"]).unwrap_err();
    assert!(err.to_string().contains("true, false, 1, or 0"), "{err}");
    assert!(run(&["run", "m", "--raw=maybe"]).is_err());
    assert!(run(&["run", "m", "--offline"]).unwrap().load.offline);
    assert!(!run(&["run", "m", "--offline=0"]).unwrap().load.offline);
    match parse_args(&v(&["check", "--json=false", "--offline"])).unwrap() {
        Command::Check(c) => {
            assert!(!c.json);
            assert!(c.offline);
        }
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_args(&v(&["check", "--json=on"])).is_err());
    let r = run(&["run", "m", "--no-speculative=false"]).unwrap();
    assert_eq!(r.load.speculative, SpeculativeMode::Auto);
    let r = run(&["run", "m", "--no-speculative"]).unwrap();
    assert_eq!(r.load.speculative, SpeculativeMode::Off);
}

#[test]
fn speculative_flags() {
    for (s, m) in [
        ("auto", SpeculativeMode::Auto),
        ("off", SpeculativeMode::Off),
        ("mtp", SpeculativeMode::Mtp),
        ("pld", SpeculativeMode::Pld),
        ("mtp+pld", SpeculativeMode::MtpPld),
    ] {
        assert_eq!(
            run(&["run", "m", "--speculative", s])
                .unwrap()
                .load
                .speculative,
            m
        );
        let eq = format!("--speculative={s}");
        assert_eq!(run(&["run", "m", &eq]).unwrap().load.speculative, m);
    }
    assert!(run(&["run", "m", "--speculative=false"]).is_err());
    assert!(run(&["run", "m", "--speculative"]).is_err());
    let r = run(&["run", "m", "--num-speculative-tokens", "3"]).unwrap();
    assert_eq!(r.load.num_speculative_tokens, Some(3));
    assert_eq!(
        r.load.to_load_spec().unwrap().num_speculative_tokens,
        Some(3)
    );
    assert!(run(&["run", "m", "--num-speculative-tokens", "6"]).is_err());
    assert!(run(&["run", "m", "--num-speculative-tokens", "0"]).is_err());
    let r = run(&["run", "m", "--num-speculative-tokens=auto"]).unwrap();
    assert_eq!(r.load.num_speculative_tokens, None);
}

#[test]
fn positional_model_checkpoint_alias_and_deprecations() {
    let r = run(&["run", "dir_a"]).unwrap();
    assert_eq!(r.load.model.as_deref(), Some("dir_a"));
    assert_eq!(r.prompt, None);
    assert!(r.load.deprecations.is_empty());

    let r = run(&["run", "--checkpoint", "dir_b"]).unwrap();
    assert_eq!(r.load.model.as_deref(), Some("dir_b"));
    assert_eq!(r.load.deprecations, vec![DEPRECATION_CHECKPOINT]);

    assert!(run(&["run", "dir_a", "--checkpoint", "dir_b"]).is_err());
    assert!(serve(&["serve", "dir_a", "dir_b"]).is_err());
    assert!(run(&["run"]).is_err());
    assert!(run(&["run", "--backend", "mock"]).is_ok());

    let s = serve(&["serve", "m", "--served-model-name", "x"]).unwrap();
    assert_eq!(s.load.served_name.as_deref(), Some("x"));
    assert!(s.load.deprecations.is_empty());

    let s = serve(&["serve", "m", "--served-name=y"]).unwrap();
    assert_eq!(s.load.served_name.as_deref(), Some("y"));
    assert_eq!(s.load.deprecations, vec![DEPRECATION_SERVED_NAME]);
}

#[test]
fn run_positional_prompt_short_p_and_full_sampling_flags() {
    let r = run(&["run", "dir_a", "Explain Rust lifetimes"]).unwrap();
    assert_eq!(r.load.model.as_deref(), Some("dir_a"));
    assert_eq!(r.prompt.as_deref(), Some("Explain Rust lifetimes"));

    let r = run(&["run", "dir_a", "-p", "Short flag prompt"]).unwrap();
    assert_eq!(r.prompt.as_deref(), Some("Short flag prompt"));

    let r = run(&["run", "dir_a", "-p=Inline short"]).unwrap();
    assert_eq!(r.prompt.as_deref(), Some("Inline short"));

    // Positional prompt + -p/--prompt conflict, and extra 3rd positional rejected.
    assert!(run(&["run", "dir_a", "pos prompt", "-p", "flag prompt"]).is_err());
    assert!(run(&["run", "dir_a", "--prompt", "flag", "pos"]).is_err());
    assert!(run(&["run", "dir_a", "p1", "p2"]).is_err());

    let r = run(&[
        "run",
        "dir_a",
        "Write a haiku",
        "--system",
        "You are terse.",
        "--temperature",
        "0.7",
        "--top-p",
        "0.9",
        "--top-k",
        "40",
        "--min-p",
        "0.05",
        "--repetition-penalty",
        "1.15",
        "--presence-penalty",
        "0.4",
        "--frequency-penalty",
        "-0.2",
        "--seed",
        "42",
        "--stop",
        "END",
        "--stop=STOP",
        "--max-tokens",
        "64",
    ])
    .unwrap();
    assert_eq!(r.system.as_deref(), Some("You are terse."));
    assert_eq!(r.seed, Some(42));
    assert_eq!(r.stop, vec!["END", "STOP"]);

    let sp = r.build_sampling_params(42);
    assert!((sp.temperature - 0.7).abs() < 1e-6);
    assert!((sp.top_p - 0.9).abs() < 1e-6);
    assert_eq!(sp.top_k, 40);
    assert!((sp.min_p - 0.05).abs() < 1e-6);
    assert!((sp.repetition_penalty - 1.15).abs() < 1e-6);
    assert!((sp.presence_penalty - 0.4).abs() < 1e-6);
    assert!((sp.frequency_penalty + 0.2).abs() < 1e-6);
    assert_eq!(sp.rng_seed, 42);
    assert_eq!(sp.max_tokens, 64);

    // Invalid sampling bounds and --system + --raw fail fast at parse time.
    assert!(run(&["run", "m", "--temperature", "-0.1"]).is_err());
    assert!(run(&["run", "m", "--top-p", "0"]).is_err());
    assert!(run(&["run", "m", "--top-p", "1.5"]).is_err());
    assert!(run(&["run", "m", "--min-p", "1.1"]).is_err());
    assert!(run(&["run", "m", "--repetition-penalty", "0"]).is_err());
    assert!(run(&["run", "m", "--presence-penalty", "2.5"]).is_err());
    assert!(run(&["run", "m", "--frequency-penalty", "-2.5"]).is_err());
    assert!(run(&["run", "m", "--stop", ""]).is_err());
    assert!(run(&["run", "m", "--raw", "--system", "sys"]).is_err());
}

#[test]
fn hf_reference_offline_check_gives_download_command() {
    let none = |_: &Path| false;
    let err =
        resolve_model_ref_offline_only("erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw", none).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains(
            "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
        ),
        "{msg}"
    );
    assert!(!msg.contains("--revision"), "{msg}");
    let err = resolve_model_ref_offline_only("erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw:v1.0", none)
        .unwrap_err();
    assert!(
        err.to_string().contains(
            "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --revision v1.0 --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
        ),
        "{err}"
    );
    let all = |_: &Path| true;
    assert_eq!(
        resolve_model_ref_offline_only("erallm-dev/x", all).unwrap(),
        PathBuf::from("erallm-dev/x")
    );
    for local in ["/abs/dir", "./rel/dir", "../up/dir", "a/b/c", "plain"] {
        assert_eq!(
            resolve_model_ref_offline_only(local, none).unwrap(),
            PathBuf::from(local)
        );
    }
}

#[test]
fn run_chat_template_and_reasoning_effort_levels() {
    let r = run(&["run", "m"]).unwrap();
    assert!(r.chat_template);
    assert_eq!((r.enable_thinking, r.reasoning_effort), (None, None));
    assert!(!run(&["run", "m", "--raw"]).unwrap().chat_template);
    assert!(
        !run(&["run", "m", "--no-chat-template"])
            .unwrap()
            .chat_template
    );
    assert_eq!(
        run(&["run", "m", "--no-think"]).unwrap().enable_thinking,
        Some(false)
    );
    assert_eq!(
        run(&["run", "m", "--reasoning-effort", "medium"])
            .unwrap()
            .reasoning_effort
            .as_deref(),
        Some("high")
    );
    assert_eq!(
        run(&["run", "m", "--reasoning-effort=minimal"])
            .unwrap()
            .reasoning_effort
            .as_deref(),
        Some("low")
    );
    assert_eq!(
        run(&["run", "m", "--reasoning-effort", "none"])
            .unwrap()
            .reasoning_effort
            .as_deref(),
        Some("off")
    );
    assert_eq!(
        run(&["run", "m", "--reasoning-effort=max"])
            .unwrap()
            .reasoning_effort
            .as_deref(),
        Some("xhigh")
    );
    assert!(run(&["run", "m", "--no-think", "--reasoning-effort", "none"]).is_ok());
    assert!(run(&["run", "m", "--no-think", "--reasoning-effort", "max"]).is_err());
    assert!(run(&["run", "m", "--reasoning-effort", "turbo"]).is_err());
    assert!(run(&["run", "m", "--no-think", "--reasoning-effort", "high"]).is_err());
    assert!(run(&["run", "m", "--raw", "--no-think"]).is_err());
}

#[test]
fn max_model_len_alias_and_max_seq_deprecation() {
    let default_run = run(&["run", "m"]).unwrap();
    assert_eq!(default_run.load.max_seq, 8192);
    assert!(!default_run.load.max_seq_explicit);
    assert!(!default_run.load.to_load_spec().unwrap().max_seq_explicit);

    let canonical = run(&["run", "m", "--max-model-len", "16384"]).unwrap();
    assert_eq!(canonical.load.max_seq, 16384);
    assert!(canonical.load.max_seq_explicit);
    assert!(canonical.load.deprecations.is_empty());
    let spec = canonical.load.to_load_spec().unwrap();
    assert_eq!(spec.max_seq, 16384);
    assert!(spec.max_seq_explicit);

    let legacy = serve(&["serve", "m", "--max-seq=4096"]).unwrap();
    assert_eq!(legacy.load.max_seq, 4096);
    assert!(legacy.load.max_seq_explicit);
    assert_eq!(legacy.load.deprecations, vec![DEPRECATION_MAX_SEQ]);

    // `--prefill-m` explicit provenance distinguishes explicit `--prefill-m 256` from default.
    assert!(!default_run.load.prefill_m_explicit);
    assert!(!default_run.load.to_load_spec().unwrap().prefill_m_explicit);
    let explicit_256 = run(&["run", "m", "--prefill-m", "256"]).unwrap();
    assert_eq!(explicit_256.load.prefill_m, 256);
    assert!(explicit_256.load.prefill_m_explicit);
    let spec_256 = explicit_256.load.to_load_spec().unwrap();
    assert_eq!(spec_256.prefill_m, 256);
    assert!(spec_256.prefill_m_explicit);
}

#[test]
fn check_positional_model_and_bench_json_flag() {
    let cmd = parse_args(&v(&["check", "my_ckpt", "--json", "--offline"])).unwrap();
    assert!(cmd.deprecation_warnings().is_empty());
    match cmd {
        Command::Check(c) => {
            assert_eq!(c.model.as_deref(), Some("my_ckpt"));
            assert!(c.json);
            assert!(c.offline);
        }
        other => panic!("unexpected: {other:?}"),
    }
    let cmd_legacy = parse_args(&v(&["check", "--checkpoint", "legacy_ckpt"])).unwrap();
    // `erallm check --checkpoint` stays supported per RELEASES.md (no deprecation).
    assert!(cmd_legacy.deprecation_warnings().is_empty());
    match cmd_legacy {
        Command::Check(c) => {
            assert_eq!(c.model.as_deref(), Some("legacy_ckpt"));
        }
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_args(&v(&["check", "a", "--checkpoint", "b"])).is_err());
    assert!(parse_args(&v(&["check", "a", "b"])).is_err());
    assert!(parse_args(&v(&["check", "--checkpoint", ""])).is_err());

    match parse_args(&v(&["bench", "m", "--json"])).unwrap() {
        Command::Bench(b) => assert!(b.json),
        other => panic!("unexpected: {other:?}"),
    }
    match parse_args(&v(&["bench", "m", "--json=false"])).unwrap() {
        Command::Bench(b) => assert!(!b.json),
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn serve_api_keys_cors_and_loopback_warnings() {
    let dir = fixtures::scratch_dir("cli_serve_keys");
    let key_file = dir.join("keys.txt");
    fs::write(&key_file, "# comment\n\n  sk-file-1  \nsk-file-2\n# end\n").unwrap();
    let empty_file = dir.join("empty.txt");
    fs::write(&empty_file, "# only comments\n   \n").unwrap();

    let loaded = load_api_key_file(&key_file).unwrap();
    assert_eq!(loaded, vec!["sk-file-1", "sk-file-2"]);
    assert!(load_api_key_file(&empty_file).is_err());

    let s = serve(&[
        "serve",
        "m",
        "--api-key",
        "sk-cli",
        "--api-key",
        "sk-file-1",
        "--api-key-file",
        &key_file.to_string_lossy(),
        "--cors-origin",
        "https://app.example",
        "--cors-origin=http://localhost:3000",
    ])
    .unwrap();
    assert_eq!(
        s.cors_origins,
        vec!["https://app.example", "http://localhost:3000"]
    );
    // Explicit CLI keys/files take precedence over ERALLM_API_KEY env fallback.
    let keys = s
        .resolve_api_keys_with(env_from(&[("ERALLM_API_KEY", "sk-env")]))
        .unwrap();
    assert_eq!(keys, vec!["sk-cli", "sk-file-1", "sk-file-2"]);

    // Env fallback applies when neither --api-key nor --api-key-file was passed.
    let s_env = serve(&["serve", "m"]).unwrap();
    assert_eq!(
        s_env
            .resolve_api_keys_with(env_from(&[("ERALLM_API_KEY", "  sk-from-env \n")]))
            .unwrap(),
        vec!["sk-from-env"]
    );
    assert!(s_env
        .resolve_api_keys_with(env_from(&[]))
        .unwrap()
        .is_empty());

    // Empty flag values rejected.
    assert!(serve(&["serve", "m", "--api-key", ""]).is_err());
    assert!(serve(&["serve", "m", "--api-key-file", ""]).is_err());
    assert!(serve(&["serve", "m", "--cors-origin", ""]).is_err());

    // Loopback host checks and non-loopback no-key warning.
    for local in ["127.0.0.1", "::1", "[::1]", "localhost", "LOCALHOST"] {
        assert!(is_loopback_host(local), "expected loopback for {local}");
        assert!(non_loopback_no_key_warning(local, &[]).is_none());
        assert!(!default_allowed_hosts(local).is_empty());
    }
    for remote in ["0.0.0.0", "::", "example.com"] {
        assert!(
            !is_loopback_host(remote),
            "expected non-loopback for {remote}"
        );
        assert!(non_loopback_no_key_warning(remote, &[]).is_some());
        assert!(non_loopback_no_key_warning(remote, &["sk-ok".into()]).is_none());
        assert!(default_allowed_hosts(remote).is_empty());
    }

    fixtures::cleanup(&dir);
}

#[test]
fn help_and_version_topics() {
    assert_eq!(parse_args(&[]).unwrap(), Command::Help(HelpTopic::Global));
    assert_eq!(
        parse_args(&v(&["help", "run"])).unwrap(),
        Command::Help(HelpTopic::Run)
    );
    assert_eq!(
        parse_args(&v(&["serve", "--help"])).unwrap(),
        Command::Help(HelpTopic::Serve)
    );
    for s in ["-V", "--version", "version"] {
        assert_eq!(parse_args(&v(&[s])).unwrap(), Command::Version);
    }
}

#[test]
fn bench_prefix_cache_defaults_off_and_accepts_opt_in() {
    assert!(erallm_runtime::BackendLoadSpec::new("m").prefix_cache);
    let Command::Bench(def) = parse_args(&v(&["bench", "m"])).unwrap() else {
        panic!("expected Bench");
    };
    assert!(!def.prefix_cache);
    let Command::Bench(on) = parse_args(&v(&["bench", "m", "--prefix-cache"])).unwrap() else {
        panic!("expected Bench");
    };
    assert!(on.prefix_cache);
}

#[test]
fn load_args_reject_non_positive_max_model_len_and_negative_device_id() {
    for sub in ["serve", "run", "bench"] {
        for bad in [
            vec![sub, "--backend", "mock", "--max-model-len", "0"],
            vec![sub, "--backend", "mock", "--max-model-len", "-1"],
            vec![sub, "--backend", "mock", "--max-seq", "0"],
            vec![sub, "--backend", "mock", "--max-seq", "-4"],
            vec![sub, "--backend", "mock", "--device-id", "-1"],
        ] {
            assert!(
                parse_args(&v(&bad)).is_err(),
                "expected parse error for {bad:?}"
            );
        }
        assert!(parse_args(&v(&[
            sub,
            "--backend",
            "mock",
            "--max-model-len",
            "1",
            "--device-id",
            "0"
        ]))
        .is_ok());
    }
}

#[test]
fn normalize_bind_host_strips_ipv6_brackets_and_whitespace() {
    assert_eq!(normalize_bind_host("127.0.0.1"), "127.0.0.1");
    assert_eq!(normalize_bind_host("::1"), "::1");
    assert_eq!(normalize_bind_host("[::1]"), "::1");
    assert_eq!(normalize_bind_host(" [::1] "), "::1");
}

#[test]
fn serve_max_body_bytes_defaults_parses_and_rejects_zero() {
    let Command::Serve(def) = parse_args(&v(&["serve", "m"])).unwrap() else {
        panic!("expected Serve");
    };
    assert_eq!(def.max_body_bytes, erallm_server::DEFAULT_MAX_BODY_BYTES);

    let Command::Serve(custom) =
        parse_args(&v(&["serve", "m", "--max-body-bytes", "1048576"])).unwrap()
    else {
        panic!("expected Serve");
    };
    assert_eq!(custom.max_body_bytes, 1_048_576);

    assert!(parse_args(&v(&["serve", "m", "--max-body-bytes", "0"])).is_err());
    assert!(parse_args(&v(&["serve", "m", "--max-body-bytes", "-1"])).is_err());
}

#[test]
fn bench_prompt_len_bounds_reject_huge_and_accept_boundaries() {
    for valid in [1usize, 512, MAX_BENCH_PROMPT_LEN] {
        let val = valid.to_string();
        let Command::Bench(b) = parse_args(&v(&["bench", "m", "--prompt-len", &val])).unwrap()
        else {
            panic!("expected Bench");
        };
        assert_eq!(b.prompt_len, valid);
    }
    let zero_err = parse_args(&v(&["bench", "m", "--prompt-len", "0"])).unwrap_err();
    assert_eq!(zero_err.to_string(), "--prompt-len must be >= 1");

    for invalid in [MAX_BENCH_PROMPT_LEN + 1, 1 << 30, usize::MAX] {
        let val = invalid.to_string();
        let err = parse_args(&v(&["bench", "m", "--prompt-len", &val])).unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<erallm_runtime::RuntimeError>(),
                Some(erallm_runtime::RuntimeError::InvalidInput(_))
            ),
            "{invalid}: {err:#}"
        );
    }
}
