//! Golden snapshots of the public `--help` surface (global and every subcommand).
//!
//! On an intended CLI change, regenerate with `erallm <COMMAND> --help > tests/snapshots/...`
//! and review the diff like any other public-interface change.

use std::process::Command;

fn help(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(args)
        .output()
        .expect("spawn erallm");
    assert!(out.status.success(), "erallm {args:?} failed: {out:?}");
    String::from_utf8(out.stdout).expect("utf-8 help")
}

fn assert_snapshot(args: &[&str], golden: &str) {
    let actual = help(args);
    assert!(
        actual == golden,
        "`erallm {}` drifted from its golden snapshot.\n--- actual ---\n{actual}",
        args.join(" ")
    );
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
    ] {
        assert_snapshot(&[cmd, "--help"], golden);
        assert_snapshot(&["help", cmd], golden);
    }
}

#[test]
fn hf_reference_exits_nonzero_with_download_command() {
    let out = Command::new(env!("CARGO_BIN_EXE_erallm"))
        .args(["run", "erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw"])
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
