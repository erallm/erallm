//! CLI argument definitions and deduplicated parser for the `erallm` binary.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{bail, Context, Result};
use erallm_runtime::{
    parse_num_speculative_tokens, BackendLoadSpec, RuntimeError, SamplingParams, SpeculativeMode,
    DEFAULT_PREFILL_M,
};
use erallm_tokenizer::{normalize_reasoning_effort, resolve_reasoning_effort};

pub use crate::completions::ShellKind as Shell;
pub use crate::help::HelpTopic;
pub use crate::hf_resolve::resolve_model_ref;
pub use crate::serve_opts::{
    non_loopback_no_key_warning, normalize_bind_host, resolve_allowed_hosts,
};

/// Deprecation warning emitted on stderr when `--max-seq` is passed.
pub const DEPRECATION_MAX_SEQ: &str =
    "warning: --max-seq is deprecated (scheduled for removal after the 0.x deprecation window; see RELEASES.md); use --max-model-len instead";
/// Deprecation warning emitted on stderr when `--checkpoint` is passed on `run`/`serve`/`bench`.
pub const DEPRECATION_CHECKPOINT: &str =
    "warning: --checkpoint is deprecated on this subcommand (scheduled for removal after the 0.x deprecation window; see RELEASES.md); pass <MODEL> as a positional argument instead";
/// Deprecation warning emitted on stderr when `--served-name` is passed.
pub const DEPRECATION_SERVED_NAME: &str =
    "warning: --served-name is deprecated (scheduled for removal after the 0.x deprecation window; see RELEASES.md); use --served-model-name instead";
/// Deprecation warning emitted on stderr when `erallm run` defaults to `"Hello"`.
pub const DEPRECATION_DEFAULT_HELLO_PROMPT: &str =
    "warning: defaulting prompt to \"Hello\" is deprecated (scheduled for removal after the 0.x deprecation window; see RELEASES.md); pass an explicit prompt or pipe stdin";
/// Maximum `--prompt-len` accepted by `erallm bench` (1M tokens, matching Qwen4 max context).
pub const MAX_BENCH_PROMPT_LEN: usize = 1_048_576;

/// Validate `erallm bench --prompt-len` against positivity, optional active context capacity,
/// and the CLI prompt-buffer ceiling before allocating prompt tokens.
pub fn validate_bench_prompt_len(prompt_len: usize, max_context: Option<usize>) -> Result<()> {
    if prompt_len == 0 {
        bail!("--prompt-len must be >= 1");
    }
    if let Some(max_context) = max_context {
        if prompt_len > max_context {
            return Err(RuntimeError::ContextLengthExceeded {
                prompt_tokens: prompt_len,
                max_context,
            }
            .into());
        }
    }
    if prompt_len > MAX_BENCH_PROMPT_LEN {
        return Err(RuntimeError::InvalidInput(format!(
            "--prompt-len={prompt_len} exceeds maximum supported benchmark prompt length ({MAX_BENCH_PROMPT_LEN})"
        ))
        .into());
    }
    Ok(())
}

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
    /// Print static shell completion script.
    Completions(Shell),
    /// Print version information.
    Version,
    /// Print CLI usage help.
    Help(HelpTopic),
}

impl Command {
    /// Return deprecation warnings collected while parsing legacy CLI flag aliases.
    pub fn deprecation_warnings(&self) -> &[&'static str] {
        match self {
            Self::Serve(c) => &c.load.deprecations,
            Self::Run(c) => &c.load.deprecations,
            Self::Bench(c) => &c.load.deprecations,
            Self::Check(_) | Self::Completions(_) | Self::Version | Self::Help(_) => &[],
        }
    }
}

fn push_deprecation(list: &mut Vec<&'static str>, msg: &'static str) {
    if !list.contains(&msg) {
        list.push(msg);
    }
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
    pub prefill_m_explicit: bool,
    pub max_seq: i32,
    pub max_seq_explicit: bool,
    pub device_id: i32,
    pub offline: bool,
    pub backend_opts: BTreeMap<String, String>,
    pub deprecations: Vec<&'static str>,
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
            prefill_m_explicit: false,
            max_seq: 8192,
            max_seq_explicit: false,
            device_id: 0,
            offline: false,
            backend_opts: BTreeMap::new(),
            deprecations: Vec::new(),
        }
    }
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

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
    if let Some((_, val)) = args[*i].split_once('=') {
        return Ok(val);
    }
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .with_context(|| format!("{flag} requires a value"))
}

fn parse_next<T>(args: &[String], i: &mut usize, flag: &str) -> Result<T>
where
    T: FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    next_val(args, i, flag)?
        .parse()
        .with_context(|| format!("invalid {flag}"))
}

fn flag_name(arg: &str) -> &str {
    arg.split_once('=').map_or(arg, |(k, _)| k)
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
    fn try_parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool> {
        let arg = args[*i].as_str();
        if is_positional(arg) {
            self.set_model(arg, "positional")?;
            return Ok(true);
        }
        match flag_name(arg) {
            "--checkpoint" => {
                let v = next_val(args, i, "--checkpoint")?;
                push_deprecation(&mut self.deprecations, DEPRECATION_CHECKPOINT);
                self.set_model(v, "--checkpoint")?;
            }
            "--served-model-name" => {
                self.served_name = Some(next_val(args, i, "--served-model-name")?.to_string())
            }
            "--served-name" => {
                push_deprecation(&mut self.deprecations, DEPRECATION_SERVED_NAME);
                self.served_name = Some(next_val(args, i, "--served-name")?.to_string());
            }
            "--offline" => self.offline = bool_flag(arg)?,
            "--backend" => {
                self.backend = next_val(args, i, "--backend")?.trim().to_ascii_lowercase();
            }
            "--speculative" => self.speculative = next_val(args, i, "--speculative")?.parse()?,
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
                self.prefill_m = parse_next(args, i, "--prefill-m")?;
                self.prefill_m_explicit = true;
            }
            "--max-model-len" => {
                self.max_seq = parse_next(args, i, "--max-model-len")?;
                self.max_seq_explicit = true;
            }
            "--max-seq" => {
                push_deprecation(&mut self.deprecations, DEPRECATION_MAX_SEQ);
                self.max_seq = parse_next(args, i, "--max-seq")?;
                self.max_seq_explicit = true;
            }
            "--device-id" => self.device_id = parse_next(args, i, "--device-id")?,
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
        if self.max_seq_explicit && self.max_seq <= 0 {
            bail!("--max-model-len must be >= 1, got {}", self.max_seq);
        }
        if self.device_id < 0 {
            bail!("--device-id must be >= 0, got {}", self.device_id);
        }
        if self.model.is_none() && self.backend != "mock" {
            bail!("missing <MODEL> (a local Checkpoint directory; see `erallm <COMMAND> --help`)");
        }
        Ok(())
    }

    /// Explicitly requested positive context limit (`--max-model-len` / `--max-seq`), if set.
    pub fn explicit_max_context(&self) -> Option<usize> {
        self.max_seq_explicit
            .then(|| usize::try_from(self.max_seq).ok())
            .flatten()
            .filter(|&n| n > 0)
    }

    /// Resolved **Checkpoint** directory (`.` for the mock backend without `<MODEL>`).
    pub fn checkpoint_dir(&self) -> Result<PathBuf> {
        match &self.model {
            Some(raw) => resolve_model_ref(raw, self.offline),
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
        spec.prefill_m_explicit = self.prefill_m_explicit;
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
    pub api_keys: Vec<String>,
    pub api_key_files: Vec<PathBuf>,
    pub cors_origins: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub max_body_bytes: usize,
}

impl ServeCmd {
    /// Resolve configured API keys from `--api-key`, `--api-key-file`, or env fallback `ERALLM_API_KEY`.
    pub fn resolve_api_keys_with(
        &self,
        env_var: impl Fn(&str) -> Option<String>,
    ) -> Result<Vec<String>> {
        crate::serve_opts::resolve_api_keys_with(&self.api_keys, &self.api_key_files, env_var)
    }

    /// Resolve configured API keys using the process environment.
    pub fn resolve_api_keys(&self) -> Result<Vec<String>> {
        self.resolve_api_keys_with(|key| std::env::var(key).ok())
    }
}

/// Options for `erallm run`.
#[derive(Clone, Debug, PartialEq)]
pub struct RunCmd {
    pub load: LoadArgs,
    /// Explicit prompt from `[PROMPT]` or `-p`/`--prompt` (`None` -> read piped stdin or fallback).
    pub prompt: Option<String>,
    /// Optional system message prepended in chat template mode.
    pub system: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    /// Wrap `prompt` in the Qwen4 chat template (`false` = `--raw`).
    pub chat_template: bool,
    /// Explicit thinking switch (`Some(false)` = `--no-think`).
    pub enable_thinking: Option<bool>,
    /// Normalized reasoning effort (`xhigh`, `high`, `low`, `off`).
    pub reasoning_effort: Option<String>,
}

impl RunCmd {
    /// Construct [`SamplingParams`] from this command's sampling options and resolved RNG seed.
    pub fn build_sampling_params(&self, rng_seed: u64) -> SamplingParams {
        let mut sampling = SamplingParams::default();
        sampling.temperature = self.temperature;
        sampling.top_p = self.top_p;
        sampling.top_k = self.top_k;
        sampling.min_p = self.min_p;
        sampling.repetition_penalty = self.repetition_penalty;
        sampling.presence_penalty = self.presence_penalty;
        sampling.frequency_penalty = self.frequency_penalty;
        sampling.rng_seed = rng_seed;
        sampling.max_tokens = self.max_tokens;
        sampling.ignore_eos = self.ignore_eos;
        sampling
    }
}

/// Options for `erallm bench`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchCmd {
    pub load: LoadArgs,
    pub prompt_len: usize,
    pub prompt_file: Option<PathBuf>,
    pub gen_len: usize,
    pub reps: usize,
    pub prefix_cache: bool,
    pub json: bool,
}

/// Options for `erallm check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckCmd {
    pub dump_msl: Option<PathBuf>,
    pub dump_stq_msl: Option<PathBuf>,
    pub arch: String,
    /// Optional `<MODEL>` (positional or `--checkpoint`) before resolution.
    pub model: Option<String>,
    pub offline: bool,
    pub json: bool,
}

impl CheckCmd {
    /// Resolved checkpoint directory when `<MODEL>` or `--checkpoint` was provided.
    pub fn checkpoint_dir(&self) -> Result<Option<PathBuf>> {
        self.model
            .as_deref()
            .map(|raw| resolve_model_ref(raw, self.offline))
            .transpose()
    }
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
            Some("completions") => HelpTopic::Completions,
            _ => HelpTopic::Global,
        })),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "serve" => parse_serve(rest),
        "run" => parse_run(rest),
        "bench" => parse_bench(rest),
        "check" => parse_check(rest),
        "completions" => Ok(match crate::completions::parse_completions_args(rest)? {
            Some(shell) => Command::Completions(shell),
            None => Command::Help(HelpTopic::Completions),
        }),
        other => bail!("unknown command '{other}' (run `erallm --help` for usage)"),
    }
}

fn parse_serve(args: &[String]) -> Result<Command> {
    let mut load = LoadArgs::default();
    let mut host = String::from(erallm_server::DEFAULT_HOST);
    let mut port: u16 = erallm_server::DEFAULT_PORT;
    let mut api_keys: Vec<String> = Vec::new();
    let mut api_key_files: Vec<PathBuf> = Vec::new();
    let mut cors_origins: Vec<String> = Vec::new();
    let mut allowed_hosts: Vec<String> = Vec::new();
    let mut max_body_bytes: usize = erallm_server::DEFAULT_MAX_BODY_BYTES;

    let mut i = 0;
    while i < args.len() {
        let name = flag_name(&args[i]);
        if matches!(name, "-h" | "--help") {
            return Ok(Command::Help(HelpTopic::Serve));
        }
        if !load.try_parse_flag(args, &mut i)? {
            match name {
                "--host" => host = next_val(args, &mut i, "--host")?.to_string(),
                "--port" => port = parse_next(args, &mut i, "--port")?,
                "--api-key" => {
                    let key = next_val(args, &mut i, "--api-key")?.trim();
                    if key.is_empty() {
                        bail!("--api-key must not be empty");
                    }
                    api_keys.push(key.to_string());
                }
                "--api-key-file" => {
                    let raw = next_val(args, &mut i, "--api-key-file")?;
                    if raw.is_empty() {
                        bail!("--api-key-file must not be empty");
                    }
                    api_key_files.push(PathBuf::from(raw));
                }
                "--cors-origin" => {
                    let origin = next_val(args, &mut i, "--cors-origin")?.trim();
                    if origin.is_empty() {
                        bail!("--cors-origin must not be empty");
                    }
                    cors_origins.push(origin.to_string());
                }
                "--allowed-host" => {
                    let h = next_val(args, &mut i, "--allowed-host")?.trim();
                    if h.is_empty() {
                        bail!("--allowed-host must not be empty");
                    }
                    allowed_hosts.push(h.to_string());
                }
                "--max-body-bytes" => {
                    max_body_bytes = parse_next(args, &mut i, "--max-body-bytes")?;
                }
                other => bail!("serve: unknown argument '{other}'"),
            }
        }
        i += 1;
    }
    if max_body_bytes == 0 {
        bail!("--max-body-bytes must be >= 1");
    }
    load.validate()?;
    Ok(Command::Serve(ServeCmd {
        load,
        host,
        port,
        api_keys,
        api_key_files,
        cors_origins,
        allowed_hosts,
        max_body_bytes,
    }))
}

struct RunBuilder {
    load: LoadArgs,
    prompt_from_flag: Option<String>,
    prompt_from_pos: Option<String>,
    system: Option<String>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    seed: Option<u64>,
    stop: Vec<String>,
    ignore_eos: bool,
    chat_template: bool,
    no_think: bool,
    effort: Option<String>,
}

impl Default for RunBuilder {
    fn default() -> Self {
        Self {
            load: LoadArgs::default(),
            prompt_from_flag: None,
            prompt_from_pos: None,
            system: None,
            max_tokens: 128,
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
            no_think: false,
            effort: None,
        }
    }
}

impl RunBuilder {
    fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<()> {
        let arg = args[*i].as_str();
        match flag_name(arg) {
            "-p" | "--prompt" => {
                self.prompt_from_flag = Some(next_val(args, i, "--prompt")?.to_string());
            }
            "--system" => self.system = Some(next_val(args, i, "--system")?.to_string()),
            "--max-tokens" => self.max_tokens = parse_next(args, i, "--max-tokens")?,
            "--temperature" => self.temperature = parse_next(args, i, "--temperature")?,
            "--top-p" => self.top_p = parse_next(args, i, "--top-p")?,
            "--top-k" => self.top_k = parse_next(args, i, "--top-k")?,
            "--min-p" => self.min_p = parse_next(args, i, "--min-p")?,
            "--repetition-penalty" => {
                self.repetition_penalty = parse_next(args, i, "--repetition-penalty")?;
            }
            "--presence-penalty" => {
                self.presence_penalty = parse_next(args, i, "--presence-penalty")?;
            }
            "--frequency-penalty" => {
                self.frequency_penalty = parse_next(args, i, "--frequency-penalty")?;
            }
            "--seed" => self.seed = Some(parse_next(args, i, "--seed")?),
            "--stop" => {
                let s = next_val(args, i, "--stop")?;
                if s.is_empty() {
                    bail!("--stop must not be empty");
                }
                self.stop.push(s.to_string());
            }
            "--ignore-eos" => self.ignore_eos = bool_flag(arg)?,
            "--raw" | "--no-chat-template" => self.chat_template = !bool_flag(arg)?,
            "--no-think" => self.no_think = bool_flag(arg)?,
            "--reasoning-effort" => {
                let raw = next_val(args, i, "--reasoning-effort")?.trim();
                self.effort = Some(normalize_reasoning_effort(raw).to_string());
            }
            other => bail!("run: unknown argument '{other}'"),
        }
        Ok(())
    }

    fn finish(self) -> Result<RunCmd> {
        self.load.validate()?;
        if self.prompt_from_pos.is_some() && self.prompt_from_flag.is_some() {
            bail!("run: prompt specified both as positional [PROMPT] and via -p/--prompt");
        }
        let enable_thinking = self.no_think.then_some(false);
        if self.chat_template {
            resolve_reasoning_effort(enable_thinking, self.effort.as_deref())?;
        } else {
            if self.no_think || self.effort.is_some() {
                bail!("--no-think and --reasoning-effort require the chat template (drop --raw)");
            }
            if self.system.is_some() {
                bail!("--system requires the chat template (drop --raw)");
            }
        }
        let cmd = RunCmd {
            load: self.load,
            prompt: self.prompt_from_pos.or(self.prompt_from_flag),
            system: self.system,
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            seed: self.seed,
            stop: self.stop,
            ignore_eos: self.ignore_eos,
            chat_template: self.chat_template,
            enable_thinking,
            reasoning_effort: self.effort,
        };
        cmd.build_sampling_params(cmd.seed.unwrap_or(0))
            .validate()?;
        Ok(cmd)
    }
}

fn parse_run(args: &[String]) -> Result<Command> {
    let mut b = RunBuilder::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if matches!(flag_name(arg), "-h" | "--help") {
            return Ok(Command::Help(HelpTopic::Run));
        }
        if is_positional(arg) {
            if b.load.model.is_none() {
                b.load.set_model(arg, "positional")?;
            } else if b.prompt_from_pos.is_none() {
                b.prompt_from_pos = Some(arg.to_string());
            } else {
                bail!("run: unexpected positional argument '{arg}'");
            }
        } else if !b.load.try_parse_flag(args, &mut i)? {
            b.parse_flag(args, &mut i)?;
        }
        i += 1;
    }
    Ok(Command::Run(b.finish()?))
}

fn parse_bench(args: &[String]) -> Result<Command> {
    let mut load = LoadArgs::default();
    let mut prompt_len: usize = 512;
    let mut prompt_file: Option<PathBuf> = None;
    let mut gen_len: usize = 128;
    let mut reps: usize = 3;
    let mut prefix_cache = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let name = flag_name(arg);
        if matches!(name, "-h" | "--help") {
            return Ok(Command::Help(HelpTopic::Bench));
        }
        if !load.try_parse_flag(args, &mut i)? {
            match name {
                "--prompt-len" => prompt_len = parse_next(args, &mut i, "--prompt-len")?,
                "--prompt-file" => {
                    let raw = next_val(args, &mut i, "--prompt-file")?;
                    if raw.is_empty() {
                        bail!("--prompt-file must not be empty");
                    }
                    prompt_file = Some(PathBuf::from(raw));
                }
                "--gen-len" => gen_len = parse_next(args, &mut i, "--gen-len")?,
                "--reps" => reps = parse_next(args, &mut i, "--reps")?,
                "--prefix-cache" => prefix_cache = bool_flag(arg)?,
                "--json" => json = bool_flag(arg)?,
                other => bail!("bench: unknown argument '{other}'"),
            }
        }
        i += 1;
    }
    validate_bench_prompt_len(prompt_len, None)?;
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
        prefix_cache,
        json,
    }))
}

fn parse_check(args: &[String]) -> Result<Command> {
    let mut dump_msl: Option<PathBuf> = None;
    let mut dump_stq_msl: Option<PathBuf> = None;
    let mut arch = String::from("qwen4-35b");
    let mut model: Option<String> = None;
    let mut offline = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if is_positional(arg) {
            if let Some(prev) = &model {
                bail!("check: <MODEL> given twice ('{prev}' and positional '{arg}')");
            }
            if arg.is_empty() {
                bail!("check: <MODEL> must not be empty");
            }
            model = Some(arg.to_string());
            i += 1;
            continue;
        }
        match flag_name(arg) {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Check)),
            "--dump-msl" => dump_msl = Some(PathBuf::from(next_val(args, &mut i, "--dump-msl")?)),
            "--dump-stq-msl" => {
                dump_stq_msl = Some(PathBuf::from(next_val(args, &mut i, "--dump-stq-msl")?));
            }
            "--arch" => arch = next_val(args, &mut i, "--arch")?.to_string(),
            "--checkpoint" => {
                let v = next_val(args, &mut i, "--checkpoint")?;
                if let Some(prev) = &model {
                    bail!("check: <MODEL> given twice ('{prev}' and --checkpoint '{v}')");
                }
                if v.is_empty() {
                    bail!("--checkpoint must not be empty");
                }
                // `erallm check --checkpoint <dir>` stays supported per RELEASES.md (no deprecation).
                model = Some(v.to_string());
            }
            "--offline" => offline = bool_flag(arg)?,
            "--json" => json = bool_flag(arg)?,
            other => bail!("check: unknown argument '{other}'"),
        }
        i += 1;
    }
    Ok(Command::Check(CheckCmd {
        dump_msl,
        dump_stq_msl,
        arch,
        model,
        offline,
        json,
    }))
}
