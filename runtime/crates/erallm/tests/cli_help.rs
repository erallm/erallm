//! Golden snapshots of the public `--help` surface (global and every subcommand) and
//! end-to-end binary CLI integration tests.
//!
//! On an intended CLI change, regenerate with `erallm <COMMAND> --help > tests/snapshots/...`
//! and review the diff like any other public-interface change.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn help(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(args)
        .output()
        .expect("spawn erallm");
    assert!(out.status.success(), "erallm {args:?} failed: {out:?}");
    String::from_utf8(out.stdout).expect("utf-8 help")
}

fn assert_snapshot(args: &[&str], golden: &str) {
    let actual = help(args).replace("\r\n", "\n");
    let expected = golden.replace("\r\n", "\n");
    assert!(
        actual == expected,
        "`erallm {}` drifted from its golden snapshot.\n--- actual ---\n{actual}",
        args.join(" ")
    );
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

#[test]
fn global_help_matches_snapshot() {
    let golden = include_str!("snapshots/help_global.txt");
    assert_snapshot(&["--help"], golden);
    assert_snapshot(&["-h"], golden);
    assert_snapshot(&[], golden);
}

#[test]
fn subcommand_help_matches_snapshots() {
    for (cmd, golden) in [
        ("serve", include_str!("snapshots/help_serve.txt")),
        ("run", include_str!("snapshots/help_run.txt")),
        ("bench", include_str!("snapshots/help_bench.txt")),
        ("check", include_str!("snapshots/help_check.txt")),
        (
            "completions",
            include_str!("snapshots/help_completions.txt"),
        ),
    ] {
        assert_snapshot(&[cmd, "--help"], golden);
        assert_snapshot(&["help", cmd], golden);
    }
}

#[test]
fn completions_emits_all_supported_shells_and_rejects_unknown() {
    for (shell, marker) in [
        ("bash", "_erallm_completions"),
        ("zsh", "#compdef erallm"),
        ("fish", "complete -c erallm"),
        ("powershell", "Register-ArgumentCompleter"),
    ] {
        let out = help(&["completions", shell]);
        assert!(
            out.contains(marker),
            "erallm completions {shell} missing `{marker}`:\n{out}"
        );
    }
    let bad = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["completions", "tcsh"])
        .output()
        .expect("spawn erallm completions tcsh");
    assert!(!bad.status.success());
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(err.contains("unsupported shell"), "{err}");
}

#[test]
fn hf_reference_exits_nonzero_with_download_command() {
    let empty_cache = repo_root().join("target/ref_audit/empty_hf_cache_cli_test");
    let out = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["run", "erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw", "--offline"])
        .env("HF_HUB_CACHE", &empty_cache)
        .output()
        .expect("spawn erallm");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(
            "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
        ),
        "{err}"
    );
}

#[test]
fn version_names_format_and_codebook() {
    let v = help(&["--version"]);
    assert!(v.starts_with("erallm "), "{v}");
    for key in [
        "git: ",
        "format: erallm-checkpoint v1",
        "codebook: trellis-w15 ",
        "backends: ",
    ] {
        assert!(v.contains(key), "missing {key}: {v}");
    }
}

#[test]
fn bench_json_emits_compact_ndjson_per_rep() {
    let out = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args([
            "bench",
            "--backend",
            "mock",
            "--prompt-len",
            "8",
            "--gen-len",
            "4",
            "--reps",
            "2",
            "--json",
        ])
        .output()
        .expect("spawn erallm bench --json");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).expect("utf-8 bench stdout");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "expected 2 NDJSON lines, got:\n{stdout}");
    for (idx, line) in lines.iter().enumerate() {
        let v: serde_json::Value =
            serde_json::from_str(line).unwrap_or_else(|e| panic!("invalid JSON `{line}`: {e}"));
        assert_eq!(v["rep"], idx);
        assert_eq!(v["backend"], "mock");
        assert_eq!(v["prompt_tokens"], 8);
        assert_eq!(v["completion_tokens"], 4);
        assert!(v["prefill_secs"].is_f64());
        assert!(v["decode_secs"].is_f64());
        assert!(v["prefill_tps"].is_f64());
        assert!(v["decode_tps"].is_f64());
        assert_eq!(v["hash"].as_str().map(str::len), Some(16));
    }
}

#[test]
fn check_positional_and_deprecated_checkpoint_keep_json_stdout_clean() {
    let ckpt = repo_root().join("format/vectors/minimal_checkpoint");
    let ckpt_s = ckpt.to_string_lossy().into_owned();

    let pos = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["check", &ckpt_s, "--json"])
        .output()
        .expect("spawn erallm check <MODEL> --json");
    assert!(pos.status.success(), "{pos:?}");
    let pos_json: serde_json::Value =
        serde_json::from_slice(&pos.stdout).expect("clean json stdout");
    assert_eq!(pos_json["status"], "ok");
    let pos_err = String::from_utf8_lossy(&pos.stderr);
    assert!(
        !pos_err.contains("deprecated"),
        "unexpected warning: {pos_err}"
    );

    let leg = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["check", "--checkpoint", &ckpt_s, "--json"])
        .output()
        .expect("spawn erallm check --checkpoint <dir> --json");
    assert!(leg.status.success(), "{leg:?}");
    let leg_json: serde_json::Value =
        serde_json::from_slice(&leg.stdout).expect("clean json stdout");
    assert_eq!(leg_json["status"], "ok");
    let leg_err = String::from_utf8_lossy(&leg.stderr);
    assert!(
        !leg_err.contains("deprecated"),
        "erallm check --checkpoint stays supported per RELEASES.md, got: {leg_err}"
    );
}

#[test]
fn run_reads_piped_stdin_and_applies_stop_sequences() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["run", "--backend", "mock", "--no-think", "--stop", "mock"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn erallm run");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"Hello from pipe\n")
        .unwrap();
    let out = child.wait_with_output().expect("wait erallm run");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).expect("utf-8 stdout");
    assert!(stdout.contains("Hello from EraLLM"), "{stdout}");
    assert!(!stdout.contains("mock"), "stop sequence leaked: {stdout}");

    // Empty piped stdin must exit non-zero.
    let mut empty = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["run", "--backend", "mock"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn erallm run empty stdin");
    empty.stdin.take().unwrap().write_all(b"\n").unwrap();
    let out = empty.wait_with_output().expect("wait empty stdin");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("stdin is empty"), "{err}");
}
