//! Cross-language CLI contract tests verifying `docs/contract/commands.lock` and `help.rs` parity
//! directly against the real `cli.rs` parser and `resolve_model_ref`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

use crate::cli::{parse_args, Command};
use crate::help::{help_text, HelpTopic};
use crate::hf_resolve::resolve_model_ref_offline_only;

const LOCK_TEXT: &str = include_str!("../../../../docs/contract/commands.lock");
const CLI_SRC: &str = include_str!("cli.rs");

/// Legacy compatibility flags intentionally parsed by `cli.rs` without appearing in `--help`.
const HIDDEN_COMPAT_FLAGS: &[&str] = &[];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("erallm crate sits at runtime/crates/erallm")
        .to_path_buf()
}

fn validate_doc_command(argv: &[String], root: &Path) -> Result<()> {
    let exists = |p: &Path| root.join(p).exists();
    match parse_args(argv)? {
        Command::Serve(cmd) => {
            if let Some(raw) = &cmd.load.model {
                resolve_model_ref_offline_only(raw, exists)?;
            }
        }
        Command::Run(cmd) => {
            if let Some(raw) = &cmd.load.model {
                resolve_model_ref_offline_only(raw, exists)?;
            }
        }
        Command::Bench(cmd) => {
            if let Some(raw) = &cmd.load.model {
                resolve_model_ref_offline_only(raw, exists)?;
            }
        }
        Command::Check(cmd) => {
            if let Some(raw) = &cmd.model {
                resolve_model_ref_offline_only(raw, exists)?;
            }
        }
        Command::Completions(_) | Command::Version | Command::Help(_) => {}
    }
    Ok(())
}

#[test]
fn locked_doc_commands_match_real_cli_parser() {
    let root = repo_root();
    let mut ok_count = 0usize;
    let mut planned_count = 0usize;

    for raw_line in LOCK_TEXT.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(3, '\t');
        let status = parts.next().expect("status column");
        let binary = parts.next().expect("binary column");
        let argv_json = parts.next().expect("argv JSON column");
        assert_eq!(
            binary, "erallm",
            "unexpected binary `{binary}` in commands.lock: {line}"
        );
        let argv: Vec<String> = serde_json::from_str(argv_json)
            .unwrap_or_else(|e| panic!("invalid argv JSON `{argv_json}`: {e}"));
        let res = validate_doc_command(&argv, &root);
        match status {
            "ok" => {
                ok_count += 1;
                if let Err(err) = res {
                    panic!(
                        "documented `ok` command failed real CLI validation: `erallm {argv_json}` -> {err:#}"
                    );
                }
            }
            "planned" => {
                planned_count += 1;
                if res.is_ok() {
                    panic!(
                        "documented `planned` command now succeeds (`erallm {argv_json}`); remove `planned` marker and regenerate commands.lock"
                    );
                }
            }
            other => panic!("unsupported status `{other}` in commands.lock"),
        }
    }

    assert!(
        ok_count >= 5,
        "expected >= 5 `ok` commands in commands.lock, found {ok_count}"
    );
    assert!(
        planned_count >= 1,
        "expected >= 1 `planned` command in commands.lock, found {planned_count}"
    );
}

fn extract_long_flags(text: &str) -> BTreeSet<String> {
    let mut flags = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'-' && bytes[i + 1] == b'-' && bytes[i + 2].is_ascii_lowercase() {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if prev_ok {
                let mut j = i + 2;
                while j < bytes.len()
                    && (bytes[j].is_ascii_lowercase()
                        || bytes[j].is_ascii_digit()
                        || bytes[j] == b'-')
                {
                    j += 1;
                }
                flags.insert(text[i..j].to_string());
                i = j;
                continue;
            }
        }
        i += 1;
    }
    flags
}

fn extract_quoted_long_flags(src: &str) -> BTreeSet<String> {
    let prod = src.split("#[cfg(test)]").next().unwrap_or(src);
    let mut flags = BTreeSet::new();
    let mut rest = prod;
    while let Some(idx) = rest.find("\"--") {
        let after = &rest[idx + 1..];
        if let Some(end) = after.find('"') {
            let cand = &after[..end];
            if cand.len() > 2
                && cand
                    .bytes()
                    .skip(2)
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            {
                flags.insert(cand.to_string());
            }
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    flags
}

fn probe_flag_known(subcmd: &str, flag: &str) -> Result<()> {
    let argv = vec![subcmd.to_string(), flag.to_string()];
    if let Err(err) = parse_args(&argv) {
        let msg = format!("{err:#}").to_ascii_lowercase();
        if msg.contains("unknown") && msg.contains(flag) {
            bail!("flag `{flag}` from `{subcmd} --help` rejected as unknown: {err:#}");
        }
    }
    Ok(())
}

#[test]
fn help_flags_and_cli_parser_stay_in_parity() {
    let topics = [
        ("serve", HelpTopic::Serve),
        ("run", HelpTopic::Run),
        ("bench", HelpTopic::Bench),
        ("check", HelpTopic::Check),
        ("completions", HelpTopic::Completions),
    ];
    let mut all_help_flags = extract_long_flags(&help_text(HelpTopic::Global));
    for (subcmd, topic) in topics {
        let flags = extract_long_flags(&help_text(topic));
        assert!(
            !flags.is_empty(),
            "expected flags in help text for `{subcmd}`"
        );
        for flag in &flags {
            if flag == "--help" || flag == "--version" {
                continue;
            }
            probe_flag_known(subcmd, flag).unwrap();
        }
        all_help_flags.extend(flags);
    }

    let hidden: BTreeSet<&str> = HIDDEN_COMPAT_FLAGS.iter().copied().collect();
    let parser_flags = extract_quoted_long_flags(CLI_SRC);
    assert!(
        parser_flags.len() >= 15,
        "expected >= 15 parsed flags in cli.rs, found {}",
        parser_flags.len()
    );
    for flag in parser_flags {
        if !all_help_flags.contains(&flag) && !hidden.contains(flag.as_str()) {
            panic!(
                "flag `{flag}` is parsed in cli.rs but missing from help.rs (add to help.rs or HIDDEN_COMPAT_FLAGS)"
            );
        }
    }
}
