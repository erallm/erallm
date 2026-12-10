//! CLI argument definitions and deduplicated parser for the `erallm` binary.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use erallm_runtime::{
    parse_num_speculative_tokens, BackendLoadSpec, SpeculativeMode, DEFAULT_PREFILL_M,
};
use erallm_tokenizer::{normalize_reasoning_effort, resolve_reasoning_effort};

pub use crate::help::HelpTopic;

/// Top-level `erallm` CLI command.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// Start the OpenAI-compatible HTTP/SSE server.
    Serve(ServeCmd),
    /// Run single-shot text generation.
    Run(RunCmd),
    /// Run a local prefill/decode benchmark loop.
    Bench(BenchCmd),
    /// Run 0-GPU self-tests, checkpoint validation, or offline backend audit exports.
    Check(CheckCmd),
    /// Print version information.
    Version,
    /// Print CLI usage help.
    Help(HelpTopic),
}

/// Shared checkpoint & backend arguments deduplicated across `serve`, `run`, and `bench`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadArgs {
    /// Raw `<MODEL>` (positional or `--checkpoint`) before resolution.
    pub model: Option<String>,
    pub served_name: Option<String>,
    pub backend: String,
    pub speculative: SpeculativeMode,
    pub num_speculative_tokens: Option<usize>,
    pub prefill_m: usize,
    pub max_seq: i32,
    pub max_seq_explicit: bool,
    pub device_id: i32,
    pub backend_opts: BTreeMap<String, String>,
}

impl Default for LoadArgs {
    fn default() -> Self {
        Self {
            model: None,
            served_name: None,
            backend: String::from("auto"),
            speculative: SpeculativeMode::Auto,
            num_speculative_tokens: None,
            prefill_m: DEFAULT_PREFILL_M,
            max_seq: 8192,
            max_seq_explicit: false,
            device_id: 0,
            backend_opts: BTreeMap::new(),
        }
    }
}

/// A `<MODEL>` value that names a Hugging Face repository (`org/repo[:rev]`).
#[derive(Debug, PartialEq, Eq)]
struct HfRef<'a> {
    repo: &'a str,
    rev: Option<&'a str>,
}

fn hf_segment_ok(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn parse_hf_ref(raw: &str) -> Option<HfRef<'_>> {
    let (repo, rev) = match raw.split_once(':') {
        Some((r, v)) => (r, Some(v)),
        None => (raw, None),
    };
    let (org, name) = repo.split_once('/')?;
    if !hf_segment_ok(org) || !hf_segment_ok(name) {
        return None;
    }
    if let Some(v) = rev {
        let ok = !v.is_empty()
            && v.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'));
        if !ok {
            return None;
        }
    }
    Some(HfRef { repo, rev })
}

/// Resolve `<MODEL>`: an existing local path loads directly; an `org/repo[:rev]` reference
/// fails with the exact `hf download` command (EraLLM never downloads by itself).
pub fn resolve_model_ref(raw: &str, exists: impl Fn(&Path) -> bool) -> Result<PathBuf> {
    let path = PathBuf::from(raw);
    if exists(&path) {
        return Ok(path);
    }
    if let Some(hf) = parse_hf_ref(raw) {
        let local = hf.repo.rsplit('/').next().unwrap_or(hf.repo);
        let rev = hf.rev.map_or(String::new(), |r| format!(" --revision {r}"));
        bail!(
            "'{raw}' is not a local directory. If it is a Hugging Face repository, download it first:\n  \
             hf download {}{rev} --local-dir {local}\nthen run with the local directory: erallm <COMMAND> {local}",
            hf.repo
        );
    }
    Ok(path)
}

/// Parse a boolean switch: bare `--flag` = `true`, `--flag=<true|false|1|0>`, anything else errors.
fn bool_flag(arg: &str) -> Result<bool> {
    match arg.split_once('=') {
        None => Ok(true),
        Some((k, v)) => match v.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => bail!("{k} expects true, false, 1, or 0, got '{v}'"),
        },
    }
}

fn is_positional(arg: &str) -> bool {
    !arg.starts_with('-') || arg == "-"
}

impl LoadArgs {
    fn set_model(&mut self, raw: &str, how: &str) -> Result<()> {
        if let Some(prev) = &self.model {
            bail!("<MODEL> given twice ('{prev}' and {how} '{raw}')");
        }
        if raw.is_empty() {
            bail!("<MODEL> must not be empty");
        }
        self.model = Some(raw.to_string());
        Ok(())
    }

    /// Attempt to consume one shared flag or the positional `<MODEL>` at `args[*i]`.
    /// Returns `Ok(true)` if handled.
    fn try_parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool> {
        let arg = args[*i].as_str();
        if is_positional(arg) {
            self.set_model(arg, "positional")?;
            return Ok(true);
        }
        match flag_name(arg) {
            "--checkpoint" => {
                let v = next_val(args, i, "--checkpoint")?;
                self.set_model(v, "--checkpoint")?;
            }
            "--served-model-name" | "--served-name" => {
                self.served_name = Some(next_val(args, i, "--served-model-name")?.to_string())
            }
            "--backend" => {
                self.backend = next_val(args, i, "--backend")?.trim().to_ascii_lowercase();
            }
            "--speculative" => {
                self.speculative = next_val(args, i, "--speculative")?.parse()?;
            }
            "--no-speculative" => {
                if bool_flag(arg)? {
                    self.speculative = SpeculativeMode::Off;
                }
            }
            "--num-speculative-tokens" => {
                self.num_speculative_tokens =
                    parse_num_speculative_tokens(next_val(args, i, "--num-speculative-tokens")?)?;
            }
            "--prefill-m" => {
                self.prefill_m = next_val(args, i, "--prefill-m")?
                    .parse()
                    .context("invalid --prefill-m")?;
            }
            "--max-seq" => {
                self.max_seq = next_val(args, i, "--max-seq")?
                    .parse()
                    .context("invalid --max-seq")?;
                self.max_seq_explicit = true;
            }
            "--device-id" => {
                self.device_id = next_val(args, i, "--device-id")?
                    .parse()
                    .context("invalid --device-id")?;
            }
            "--backend-opt" => {
                let raw = next_val(args, i, "--backend-opt")?;
                let (k, v) = raw
                    .split_once('=')
                    .with_context(|| format!("--backend-opt expects KEY=VALUE, got '{raw}'"))?;
                let key = k.trim();
                if key.is_empty() {
                    bail!("--backend-opt key must not be empty");
                }
                self.backend_opts.insert(key.to_string(), v.to_string());
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn validate(&self) -> Result<()> {
        if !(1..=DEFAULT_PREFILL_M).contains(&self.prefill_m) {
            bail!(
                "--prefill-m={} out of range 1..={DEFAULT_PREFILL_M}",
                self.prefill_m
            );
        }
        if self.model.is_none() && self.backend != "mock" {
            bail!("missing <MODEL> (a local Checkpoint directory; see `erallm <COMMAND> --help`)");
        }
        Ok(())
    }

    /// Resolved **Checkpoint** directory (`.` for the mock backend without `<MODEL>`).
    pub fn checkpoint_dir(&self) -> Result<PathBuf> {
        match &self.model {
            Some(raw) => resolve_model_ref(raw, Path::exists),
            None => Ok(PathBuf::from(".")),
        }
    }

    /// Convert shared CLI flags into a platform-agnostic [`BackendLoadSpec`].
    pub fn to_load_spec(&self) -> Result<BackendLoadSpec> {
        let mut spec = BackendLoadSpec::new(self.checkpoint_dir()?);
        spec.served_name = self.served_name.clone();
        spec.max_seq = self.max_seq;
        spec.max_seq_explicit = self.max_seq_explicit;
        spec.device_id = self.device_id;
        spec.speculative = self.speculative;
        spec.num_speculative_tokens = self.num_speculative_tokens;
        spec.prefill_m = self.prefill_m;
        spec.extra = self.backend_opts.clone();
        Ok(spec)
    }
}

/// Options for `erallm serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeCmd {
    pub load: LoadArgs,
    pub host: String,
    pub port: u16,
}

/// Options for `erallm run`.
#[derive(Clone, Debug, PartialEq)]
pub struct RunCmd {
    pub load: LoadArgs,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub ignore_eos: bool,
    /// Wrap `prompt` in the Qwen4 chat template (`false` = `--raw`).
    pub chat_template: bool,
    /// Explicit thinking switch (`Some(false)` = `--no-think`).
    pub enable_thinking: Option<bool>,
    /// Normalized reasoning effort (`xhigh`, `high`, `low`, `off`).
    pub reasoning_effort: Option<String>,
}

/// Options for `erallm bench`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchCmd {
    pub load: LoadArgs,
    pub prompt_len: usize,
    pub prompt_file: Option<PathBuf>,
    pub gen_len: usize,
    pub reps: usize,
}

/// Options for `erallm check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckCmd {
    pub dump_msl: Option<PathBuf>,
    pub dump_stq_msl: Option<PathBuf>,
    pub arch: String,
    pub checkpoint_dir: Option<PathBuf>,
    pub json: bool,
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
    if let Some((_, val)) = args[*i].split_once('=') {
        return Ok(val);
    }
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .with_context(|| format!("{flag} requires a value"))
}

fn flag_name(arg: &str) -> &str {
    arg.split_once('=').map_or(arg, |(k, _)| k)
}

/// Parse OS CLI arguments (excluding `argv[0]`) without panicking on non-UTF-8 arguments.
pub fn parse_args_os(args: &[OsString]) -> Result<Command> {
    let mut utf8 = Vec::with_capacity(args.len());
    for arg in args {
        match arg.to_str() {
            Some(s) => utf8.push(s.to_string()),
            None => bail!("CLI argument {:?} is not valid UTF-8", arg),
        }
    }
    parse_args(&utf8)
}

/// Parse CLI arguments (excluding `argv[0]`).
pub fn parse_args(args: &[String]) -> Result<Command> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Ok(Command::Help(HelpTopic::Global));
    };
    let rest = &args[1..];
    match sub {
        "-h" | "--help" | "help" => Ok(Command::Help(match rest.first().map(String::as_str) {
            Some("serve") => HelpTopic::Serve,
            Some("run") => HelpTopic::Run,
            Some("bench") => HelpTopic::Bench,
            Some("check") => HelpTopic::Check,
            _ => HelpTopic::Global,
        })),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "serve" => parse_serve(rest),
        "run" => parse_run(rest),
        "bench" => parse_bench(rest),
        "check" => parse_check(rest),
        other => bail!("unknown command '{other}' (run `erallm --help` for usage)"),
    }
}

fn parse_serve(args: &[String]) -> Result<Command> {
    let mut load = LoadArgs::default();
    let mut host = String::from(erallm_server::DEFAULT_HOST);
    let mut port: u16 = erallm_server::DEFAULT_PORT;

    let mut i = 0;
    while i < args.len() {
        let name = flag_name(&args[i]);
        if matches!(name, "-h" | "--help") {
            return Ok(Command::Help(HelpTopic::Serve));
        }
        if !load.try_parse_flag(args, &mut i)? {
            match name {
                "--host" => host = next_val(args, &mut i, "--host")?.to_string(),
                "--port" => {
                    port = next_val(args, &mut i, "--port")?
                        .parse()
                        .context("invalid --port")?
                }
                other => bail!("serve: unknown argument '{other}'"),
            }
        }
        i += 1;
    }
    load.validate()?;
    Ok(Command::Serve(ServeCmd { load, host, port }))
}

fn parse_run(args: &[String]) -> Result<Command> {
    let mut load = LoadArgs::default();
    let mut cmd_prompt = String::from("Hello");
    let mut max_tokens: usize = 128;
    let mut temperature: f32 = 0.0;
    let mut ignore_eos = false;
    let mut chat_template = true;
    let mut no_think = false;
    let mut effort: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let name = flag_name(arg);
        if matches!(name, "-h" | "--help") {
            return Ok(Command::Help(HelpTopic::Run));
        }
        if !load.try_parse_flag(args, &mut i)? {
            match name {
                "--prompt" => cmd_prompt = next_val(args, &mut i, "--prompt")?.to_string(),
                "--max-tokens" => {
                    max_tokens = next_val(args, &mut i, "--max-tokens")?
                        .parse()
                        .context("invalid --max-tokens")?;
                }
                "--temperature" => {
                    temperature = next_val(args, &mut i, "--temperature")?
                        .parse()
                        .context("invalid --temperature")?;
                }
                "--ignore-eos" => ignore_eos = bool_flag(arg)?,
                "--raw" | "--no-chat-template" => chat_template = !bool_flag(arg)?,
                "--no-think" => no_think = bool_flag(arg)?,
                "--reasoning-effort" => {
                    let raw = next_val(args, &mut i, "--reasoning-effort")?.trim();
                    effort = Some(normalize_reasoning_effort(raw).to_string());
                }
                other => bail!("run: unknown argument '{other}'"),
            }
        }
        i += 1;
    }
    load.validate()?;
    let enable_thinking = no_think.then_some(false);
    if chat_template {
        resolve_reasoning_effort(enable_thinking, effort.as_deref())?;
    } else if no_think || effort.is_some() {
        bail!("--no-think and --reasoning-effort require the chat template (drop --raw)");
    }
    Ok(Command::Run(RunCmd {
        load,
        prompt: cmd_prompt,
        max_tokens,
        temperature,
        ignore_eos,
        chat_template,
        enable_thinking,
        reasoning_effort: effort,
    }))
}

fn parse_bench(args: &[String]) -> Result<Command> {
    let mut load = LoadArgs::default();
    let mut prompt_len: usize = 512;
    let mut prompt_file: Option<PathBuf> = None;
    let mut gen_len: usize = 128;
    let mut reps: usize = 3;

    let mut i = 0;
    while i < args.len() {
        let name = flag_name(&args[i]);
        if matches!(name, "-h" | "--help") {
            return Ok(Command::Help(HelpTopic::Bench));
        }
        if !load.try_parse_flag(args, &mut i)? {
            match name {
                "--prompt-len" => {
                    prompt_len = next_val(args, &mut i, "--prompt-len")?
                        .parse()
                        .context("invalid --prompt-len")?;
                }
                "--prompt-file" => {
                    let raw = next_val(args, &mut i, "--prompt-file")?;
                    if raw.is_empty() {
                        bail!("--prompt-file must not be empty");
                    }
                    prompt_file = Some(PathBuf::from(raw));
                }
                "--gen-len" => {
                    gen_len = next_val(args, &mut i, "--gen-len")?
                        .parse()
                        .context("invalid --gen-len")?;
                }
                "--reps" => {
                    reps = next_val(args, &mut i, "--reps")?
                        .parse()
                        .context("invalid --reps")?
                }
                other => bail!("bench: unknown argument '{other}'"),
            }
        }
        i += 1;
    }
    if prompt_len == 0 {
        bail!("--prompt-len must be >= 1");
    }
    if gen_len == 0 {
        bail!("--gen-len must be >= 1");
    }
    if reps == 0 {
        bail!("--reps must be >= 1");
    }
    load.validate()?;
    Ok(Command::Bench(BenchCmd {
        load,
        prompt_len,
        prompt_file,
        gen_len,
        reps,
    }))
}

fn parse_check(args: &[String]) -> Result<Command> {
    let mut dump_msl: Option<PathBuf> = None;
    let mut dump_stq_msl: Option<PathBuf> = None;
    let mut arch = String::from("qwen4-35b");
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match flag_name(arg) {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Check)),
            "--dump-msl" => dump_msl = Some(PathBuf::from(next_val(args, &mut i, "--dump-msl")?)),
            "--dump-stq-msl" => {
                dump_stq_msl = Some(PathBuf::from(next_val(args, &mut i, "--dump-stq-msl")?));
            }
            "--arch" => arch = next_val(args, &mut i, "--arch")?.to_string(),
            "--checkpoint" => {
                checkpoint_dir = Some(PathBuf::from(next_val(args, &mut i, "--checkpoint")?));
            }
            "--json" => json = bool_flag(arg)?,
            other => bail!("check: unknown argument '{other}'"),
        }
        i += 1;
    }
    Ok(Command::Check(CheckCmd {
        dump_msl,
        dump_stq_msl,
        arch,
        checkpoint_dir,
        json,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn run(items: &[&str]) -> Result<RunCmd> {
        match parse_args(&v(items))? {
            Command::Run(r) => Ok(r),
            other => panic!("unexpected: {other:?}"),
        }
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
        match parse_args(&v(&["check", "--json=false"])).unwrap() {
            Command::Check(c) => assert!(!c.json),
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
    fn positional_model_and_checkpoint_alias() {
        assert_eq!(
            run(&["run", "dir_a"]).unwrap().load.model.as_deref(),
            Some("dir_a")
        );
        let r = run(&["run", "--checkpoint", "dir_b"]).unwrap();
        assert_eq!(r.load.model.as_deref(), Some("dir_b"));
        assert!(run(&["run", "dir_a", "--checkpoint", "dir_b"]).is_err());
        assert!(run(&["run", "dir_a", "dir_b"]).is_err());
        assert!(run(&["run"]).is_err());
        assert!(run(&["run", "--backend", "mock"]).is_ok());
        let s = match parse_args(&v(&["serve", "m", "--served-model-name", "x"])).unwrap() {
            Command::Serve(s) => s,
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(s.load.served_name.as_deref(), Some("x"));
        let s = match parse_args(&v(&["serve", "m", "--served-name=y"])).unwrap() {
            Command::Serve(s) => s,
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(s.load.served_name.as_deref(), Some("y"));
    }

    #[test]
    fn hf_reference_gives_download_command() {
        let none = |_: &Path| false;
        let err = resolve_model_ref("erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw", none).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(
                "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
            ),
            "{msg}"
        );
        assert!(!msg.contains("--revision"), "{msg}");
        let err =
            resolve_model_ref("erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw:v1.0", none).unwrap_err();
        assert!(
            err.to_string().contains(
                "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --revision v1.0 --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
            ),
            "{err}"
        );
        // Existing local paths always win; absolute, dotted, and nested paths are never repos.
        let all = |_: &Path| true;
        assert_eq!(
            resolve_model_ref("erallm-dev/x", all).unwrap(),
            PathBuf::from("erallm-dev/x")
        );
        for local in ["/abs/dir", "./rel/dir", "../up/dir", "a/b/c", "plain"] {
            assert_eq!(
                resolve_model_ref(local, none).unwrap(),
                PathBuf::from(local)
            );
        }
    }

    #[test]
    fn run_chat_template_flags() {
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
        let r = run(&["run", "m", "--reasoning-effort", "medium"]).unwrap();
        assert_eq!(r.reasoning_effort.as_deref(), Some("high"));
        let r = run(&["run", "m", "--reasoning-effort=minimal"]).unwrap();
        assert_eq!(r.reasoning_effort.as_deref(), Some("low"));
        assert!(run(&["run", "m", "--reasoning-effort", "turbo"]).is_err());
        assert!(run(&["run", "m", "--no-think", "--reasoning-effort", "high"]).is_err());
        assert!(run(&["run", "m", "--raw", "--no-think"]).is_err());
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
    fn max_seq_explicit_tracks_flag_presence() {
        let default_run = run(&["run", "m"]).unwrap();
        assert_eq!(default_run.load.max_seq, 8192);
        assert!(!default_run.load.max_seq_explicit);
        let default_spec = default_run.load.to_load_spec().unwrap();
        assert_eq!(default_spec.max_seq, 8192);
        assert!(!default_spec.max_seq_explicit);

        let explicit_default_val = run(&["run", "m", "--max-seq", "8192"]).unwrap();
        assert_eq!(explicit_default_val.load.max_seq, 8192);
        assert!(explicit_default_val.load.max_seq_explicit);
        assert!(
            explicit_default_val
                .load
                .to_load_spec()
                .unwrap()
                .max_seq_explicit
        );

        let explicit_custom = match parse_args(&v(&["serve", "m", "--max-seq=4096"])).unwrap() {
            Command::Serve(s) => s,
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(explicit_custom.load.max_seq, 4096);
        assert!(explicit_custom.load.max_seq_explicit);
        let spec = explicit_custom.load.to_load_spec().unwrap();
        assert_eq!(spec.max_seq, 4096);
        assert!(spec.max_seq_explicit);
    }
}
