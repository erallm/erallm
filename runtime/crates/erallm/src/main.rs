//! L3 unified `erallm` CLI entrypoint (`serve`, `run`, `bench`, `check`).
#![forbid(unsafe_code)]

mod cli;
mod completions;
mod env_knobs;
mod help;
mod hf_resolve;
mod serve_opts;
mod signal;

use std::io::{IsTerminal, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use erallm_runtime::{
    BackendCatalog, BackendLoadSpec, CheckpointConfig, FinishReason, GenerateOutcome,
    GenerateRequest, GenerationDefaults, GenerationDriver, ModelConfig, RuntimeError,
    SamplingParams,
};
use erallm_server::stop::StopFilter;
use erallm_server::{serve_listener_with_shutdown, ServerState, DEFAULT_DRAIN_TIMEOUT};
use erallm_tokenizer::{
    render_qwen4_chat_template, synthetic_byte_tokenizer, BpeTokenizer, Qwen4ChatOptions,
    StreamDecoder, ThinkingStreamSplitter,
};
use serde_json::{json, Value};

use cli::{
    non_loopback_no_key_warning, normalize_bind_host, parse_args_os, resolve_allowed_hosts,
    validate_bench_prompt_len, BenchCmd, CheckCmd, Command, RunCmd, ServeCmd,
    DEPRECATION_DEFAULT_HELLO_PROMPT,
};

fn main() -> Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let cmd = parse_args_os(&args)?;
    if !matches!(
        cmd,
        Command::Help(_) | Command::Version | Command::Completions(_)
    ) {
        env_knobs::warn_unstable_env();
        for warning in cmd.deprecation_warnings() {
            eprintln!("{warning}");
        }
    }
    match cmd {
        Command::Help(topic) => {
            print!("{}", help::help_text(topic));
            Ok(())
        }
        Command::Version => {
            print!("{}", version_text()?);
            Ok(())
        }
        Command::Completions(shell) => {
            print!("{}", shell.render());
            Ok(())
        }
        Command::Check(cmd) => run_check(&cmd),
        Command::Serve(cmd) => run_serve(&cmd),
        Command::Run(cmd) => run_generate(&cmd),
        Command::Bench(cmd) => run_bench(&cmd),
    }
}

/// Assemble the default pluggable backend catalog (zero OS-specific branching).
fn default_catalog() -> BackendCatalog {
    let mut catalog = BackendCatalog::new();
    catalog
        .register(erallm_metal::factory())
        .register(erallm_cuda::factory())
        .register(erallm_runtime::mock::factory());
    catalog
}

/// `erallm --version`: crate version, git revision, format contract, codebook digest, and the
/// compiled backends.
fn version_text() -> Result<String> {
    let digest = erallm_format::verify_builtin_trellis_w15()?;
    let backends: Vec<String> = default_catalog()
        .list()
        .into_iter()
        .filter(|d| d.available && d.id != "mock")
        .map(|d| d.id.to_string())
        .collect();
    Ok(format!(
        "erallm {}
git: {}
format: {} v{}
codebook: trellis-w15 {digest}
backends: {}
",
        env!("CARGO_PKG_VERSION"),
        env!("BUILD_GIT_SHA"),
        erallm_format::CHECKPOINT_FORMAT_ID,
        erallm_format::CHECKPOINT_FORMAT_VERSION,
        if backends.is_empty() {
            "none".to_string()
        } else {
            backends.join(", ")
        },
    ))
}

/// Load the root `tokenizer.json` as a regular file (symlinks are rejected), if present.
fn read_checkpoint_tokenizer(checkpoint_dir: &Path) -> Result<Option<BpeTokenizer>> {
    let bytes = erallm_runtime::checkpoint::read_root_file(checkpoint_dir, "tokenizer.json")?;
    bytes
        .map(|b| {
            BpeTokenizer::from_json_bytes(&b).with_context(|| {
                format!("load tokenizer {}/tokenizer.json", checkpoint_dir.display())
            })
        })
        .transpose()
}

fn load_tokenizer_or_mock(checkpoint_dir: &Path, backend_id: &str) -> Result<Arc<BpeTokenizer>> {
    if let Some(tok) = read_checkpoint_tokenizer(checkpoint_dir)? {
        return Ok(Arc::new(tok));
    }
    if backend_id == "mock" {
        return Ok(Arc::new(synthetic_byte_tokenizer()?));
    }
    bail!("tokenizer.json not found in {}", checkpoint_dir.display());
}

fn join_u32_csv(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn open_driver_and_tokenizer_with_spec(
    backend: &str,
    mut spec: BackendLoadSpec,
    repeating_mock: bool,
) -> Result<(Arc<GenerationDriver>, Arc<BpeTokenizer>)> {
    let catalog = default_catalog();
    let resolved_id = catalog.resolve(backend)?.id();
    let tokenizer = load_tokenizer_or_mock(&spec.checkpoint_dir, resolved_id)?;

    if resolved_id == "mock" {
        let scripted = tokenizer.encode("Hello from EraLLM mock backend.<|im_end|>", true);
        spec.extra
            .entry("default_stop_ids".into())
            .or_insert_with(|| join_u32_csv(&tokenizer.default_eos_ids()));
        spec.extra
            .entry("scripted_tokens".into())
            .or_insert_with(|| join_u32_csv(&scripted));
        if repeating_mock {
            spec.extra
                .entry("repeating".into())
                .or_insert_with(|| "true".into());
        }
    }

    let driver = Arc::new(catalog.open(resolved_id, &spec)?);
    Ok((driver, tokenizer))
}

fn run_serve(cmd: &ServeCmd) -> Result<()> {
    let api_keys = cmd.resolve_api_keys()?;
    let cors_origins = cmd.cors_origins.clone();
    let allowed_hosts = resolve_allowed_hosts(&cmd.host, &cmd.allowed_hosts);
    if let Some(warning) = non_loopback_no_key_warning(&cmd.host, &api_keys) {
        eprintln!("{warning}");
    }

    let spec = cmd.load.to_load_spec()?;
    let defaults = GenerationDefaults::read(&spec.checkpoint_dir)?;
    let (driver, tokenizer) = open_driver_and_tokenizer_with_spec(&cmd.load.backend, spec, false)?;
    let mut state = ServerState::new(driver, tokenizer)
        .with_generation_defaults(defaults)
        .with_api_keys(api_keys)
        .with_cors_origins(cors_origins)
        .with_max_body_bytes(cmd.max_body_bytes);
    if state.max_model_len.is_none() && cmd.load.max_seq_explicit {
        let explicit_len = usize::try_from(cmd.load.max_seq)
            .ok()
            .filter(|&n| n >= 1)
            .context("--max-model-len must be >= 1")?;
        state = state.with_max_model_len(explicit_len);
    }
    if !allowed_hosts.is_empty() {
        state = state.with_allowed_hosts(allowed_hosts);
    }
    let bind_host = normalize_bind_host(&cmd.host);
    let listener = std::net::TcpListener::bind((bind_host, cmd.port))
        .with_context(|| format!("bind {bind_host}:{}", cmd.port))?;
    let bound_addr = listener
        .local_addr()
        .map_or_else(|_| format!("{}:{}", cmd.host, cmd.port), |a| a.to_string());
    // Install SIGINT/SIGTERM shutdown handler after backend open and bind (before printing the
    // listening banner) so backend initialization cannot override graceful HTTP/SSE draining.
    let shutdown =
        signal::install_shutdown_flag().context("install SIGINT/SIGTERM shutdown handler")?;
    eprintln!(
        "erallm serve listening on http://{bound_addr} | backend={} | model={}",
        state.backend.backend_id(),
        state.backend.served_name(),
    );
    serve_listener_with_shutdown(listener, state, shutdown, DEFAULT_DRAIN_TIMEOUT)
        .context("serve HTTP/SSE listener")?;
    Ok(())
}

/// Resolve the user prompt for `erallm run` from explicit CLI arg, piped stdin, or legacy fallback.
fn resolve_run_prompt_input<F>(
    explicit: Option<&str>,
    stdin_is_terminal: bool,
    read_stdin: F,
) -> Result<(String, Option<&'static str>)>
where
    F: FnOnce() -> std::io::Result<String>,
{
    if let Some(prompt) = explicit {
        return Ok((prompt.to_string(), None));
    }
    if !stdin_is_terminal {
        let raw = read_stdin().context("read prompt from stdin")?;
        if raw.is_empty() {
            // Immediate EOF (e.g., `/dev/null` in non-interactive scripts) preserves 0.1.x fallback.
            return Ok((
                String::from("Hello"),
                Some(DEPRECATION_DEFAULT_HELLO_PROMPT),
            ));
        }
        let trimmed = raw.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            bail!("run: prompt read from stdin is empty");
        }
        return Ok((trimmed.to_string(), None));
    }
    Ok((
        String::from("Hello"),
        Some(DEPRECATION_DEFAULT_HELLO_PROMPT),
    ))
}

fn read_stdin_to_string() -> std::io::Result<String> {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf)?;
    Ok(buf)
}

fn run_generate(cmd: &RunCmd) -> Result<()> {
    let spec = cmd.load.to_load_spec()?;
    let (prompt_input, tty_warning) = resolve_run_prompt_input(
        cmd.prompt.as_deref(),
        std::io::stdin().is_terminal(),
        read_stdin_to_string,
    )?;
    if let Some(warning) = tty_warning {
        eprintln!("{warning}");
    }
    let (prompt_text, thinking) = render_run_prompt(cmd, &prompt_input)?;
    let (driver, tokenizer) = open_driver_and_tokenizer_with_spec(&cmd.load.backend, spec, false)?;
    let prompt_ids = tokenizer.encode(&prompt_text, true);
    // Leave `stop_ids` empty so `GenerationDriver` uses the authoritative checkpoint EOS list
    // whenever `ignore_eos == false`. Preserve 0.1.x fixed default seed when `--seed` is omitted.
    let rng_seed = cmd
        .seed
        .unwrap_or_else(|| SamplingParams::default().rng_seed);
    let sampling = cmd.build_sampling_params(rng_seed);
    let req = GenerateRequest::new(prompt_ids, sampling);
    let mut dec = StreamDecoder::new(&tokenizer, true).with_preserve_think_tags(thinking);
    let mut stop_filter = StopFilter::new(cmd.stop.clone());
    let mut splitter = ThinkingStreamSplitter::new(thinking);
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    let mut hit_stop_str = false;
    // Reasoning goes to stderr and the answer to stdout, so `> file` captures only the answer.
    let mut emit = |(reasoning, content): (String, String)| {
        if !reasoning.is_empty() {
            let _ = stderr.write_all(reasoning.as_bytes());
            let _ = stderr.flush();
        }
        if !content.is_empty() {
            let _ = stdout.write_all(content.as_bytes());
            let _ = stdout.flush();
        }
    };
    let outcome = driver.generate_stream(&req, &mut |ev| {
        let piece = dec.push(ev.token_id);
        if !piece.is_empty() {
            let (safe, stopped) = stop_filter.push(&piece);
            if !safe.is_empty() {
                emit(splitter.push(&safe));
            }
            if stopped {
                hit_stop_str = true;
                return false;
            }
        }
        true
    })?;
    if !hit_stop_str {
        let tail = dec.finish();
        let (safe, stopped) = stop_filter.push(&tail);
        if !safe.is_empty() {
            emit(splitter.push(&safe));
        }
        if stopped {
            hit_stop_str = true;
        } else {
            let rem = stop_filter.finish();
            if !rem.is_empty() {
                emit(splitter.push(&rem));
            }
        }
    }
    emit(splitter.finish());
    if thinking {
        eprintln!();
    }
    writeln!(std::io::stdout())?;
    let finish = if hit_stop_str {
        FinishReason::Stop
    } else {
        outcome.finish_reason
    };
    let (pp_tps, dec_toks, tg_tps) = throughput_stats(&outcome);
    eprintln!(
        "erallm run: backend={} prompt={} completion={} prefill={:.4}s ({pp_tps:.1} tok/s) decode={:.4}s ({tg_tps:.1} tok/s, {dec_toks} tok) finish={finish:?}",
        driver.backend_id(),
        outcome.prompt_tokens,
        outcome.completion_tokens,
        outcome.prefill_secs,
        outcome.decode_secs,
    );
    Ok(())
}

/// Prompt text for `erallm run` and whether its output starts inside `<think>`.
fn render_run_prompt(cmd: &RunCmd, prompt: &str) -> Result<(String, bool)> {
    if !cmd.chat_template {
        return Ok((prompt.to_string(), false));
    }
    let opts = Qwen4ChatOptions {
        enable_thinking: cmd.enable_thinking,
        reasoning_effort: cmd.reasoning_effort.clone(),
        ..Qwen4ChatOptions::default()
    };
    let mut messages = Vec::with_capacity(if cmd.system.is_some() { 2 } else { 1 });
    if let Some(sys) = &cmd.system {
        messages.push(json!({"role": "system", "content": sys}));
    }
    messages.push(json!({"role": "user", "content": prompt}));
    let rendered = render_qwen4_chat_template(&messages, None, &opts)?;
    Ok((rendered.prompt, rendered.thinking_enabled))
}

fn throughput_stats(outcome: &GenerateOutcome) -> (f64, usize, f64) {
    let pp_tps = if outcome.prefill_secs > 0.0 {
        outcome.prompt_tokens as f64 / outcome.prefill_secs
    } else {
        0.0
    };
    let dec_toks = outcome.completion_tokens.saturating_sub(1);
    let tg_tps = if outcome.decode_secs > 0.0 {
        dec_toks as f64 / outcome.decode_secs
    } else {
        0.0
    };
    (pp_tps, dec_toks, tg_tps)
}

struct BenchRepRow<'a> {
    rep: usize,
    backend: &'a str,
    prompt_tokens: usize,
    completion_tokens: usize,
    prefill_secs: f64,
    decode_secs: f64,
    prefill_tps: f64,
    decode_tps: f64,
    hash: u64,
}

fn format_bench_rep_json(row: &BenchRepRow<'_>) -> Value {
    json!({
        "rep": row.rep,
        "backend": row.backend,
        "prompt_tokens": row.prompt_tokens,
        "completion_tokens": row.completion_tokens,
        "prefill_secs": row.prefill_secs,
        "decode_secs": row.decode_secs,
        "prefill_tps": row.prefill_tps,
        "decode_tps": row.decode_tps,
        "hash": format!("{:016x}", row.hash),
    })
}

fn try_reserve_prompt_tokens(prompt_len: usize) -> std::result::Result<Vec<u32>, RuntimeError> {
    let mut out = Vec::new();
    out.try_reserve_exact(prompt_len).map_err(|e| {
        RuntimeError::InvalidInput(format!(
            "failed to allocate benchmark prompt of {prompt_len} tokens: {e}"
        ))
    })?;
    Ok(out)
}

fn build_bench_prompt_ids(
    prompt_len: usize,
    max_context: Option<usize>,
    file_tokens: Option<&[u32]>,
) -> Result<Vec<u32>> {
    validate_bench_prompt_len(prompt_len, max_context)?;
    if let Some(toks) = file_tokens {
        if toks.is_empty() {
            bail!("--prompt-file tokenized to 0 tokens");
        }
    }
    let mut out = try_reserve_prompt_tokens(prompt_len)?;
    match file_tokens {
        Some(toks) => {
            for i in 0..prompt_len {
                out.push(toks[i % toks.len()]);
            }
        }
        None => {
            for i in 0..prompt_len {
                out.push(((i % 200) + 32) as u32);
            }
        }
    }
    Ok(out)
}

fn run_bench(cmd: &BenchCmd) -> Result<()> {
    validate_bench_prompt_len(cmd.prompt_len, cmd.load.explicit_max_context())?;
    if cmd.gen_len == 0 {
        bail!("--gen-len must be >= 1");
    }
    if cmd.reps == 0 {
        bail!("--reps must be >= 1");
    }
    let mut spec = cmd.load.to_load_spec()?;
    spec.prefix_cache = cmd.prefix_cache;
    let (driver, tokenizer) = open_driver_and_tokenizer_with_spec(&cmd.load.backend, spec, true)?;
    driver.check_prompt_capacity(cmd.prompt_len)?;
    let file_tokens = match &cmd.prompt_file {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read --prompt-file {}", path.display()))?;
            let toks = tokenizer.encode(&text, true);
            if toks.is_empty() {
                bail!("--prompt-file '{}' tokenized to 0 tokens", path.display());
            }
            Some(toks)
        }
        None => None,
    };
    let prompt_ids =
        build_bench_prompt_ids(cmd.prompt_len, driver.max_context(), file_tokens.as_deref())?;
    let mut sampling = SamplingParams::default();
    sampling.temperature = 0.0;
    sampling.max_tokens = cmd.gen_len;
    sampling.ignore_eos = true;
    let req = GenerateRequest::new(prompt_ids, sampling);
    for rep in 0..cmd.reps {
        // `GenerationDriver::generate_stream` resets device state inside its exclusive session lock.
        let t0 = Instant::now();
        let outcome = driver.generate_stream(&req, &mut |_| true)?;
        let elapsed = t0.elapsed().as_secs_f64();
        let (pp_tps, dec_toks, tg_tps) = throughput_stats(&outcome);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &id in &outcome.generated_ids {
            h ^= u64::from(id);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if cmd.json {
            let row = format_bench_rep_json(&BenchRepRow {
                rep,
                backend: driver.backend_id(),
                prompt_tokens: outcome.prompt_tokens,
                completion_tokens: outcome.completion_tokens,
                prefill_secs: outcome.prefill_secs,
                decode_secs: outcome.decode_secs,
                prefill_tps: pp_tps,
                decode_tps: tg_tps,
                hash: h,
            });
            println!("{row}");
        } else {
            println!(
                "bench rep {rep}: backend={} prompt={} gen={} prefill={:.4}s ({pp_tps:.1} tok/s) decode={:.4}s ({tg_tps:.1} tok/s, {dec_toks} tok) total={elapsed:.4}s hash={h:016x}",
                driver.backend_id(),
                outcome.prompt_tokens,
                outcome.completion_tokens,
                outcome.prefill_secs,
                outcome.decode_secs,
            );
        }
    }
    Ok(())
}

fn run_check(cmd: &CheckCmd) -> Result<()> {
    let catalog = default_catalog();

    // 1. Offline 0-GPU backend audit artifact export routed strictly through BackendFactory seam.
    if let Some(out_dir) = &cmd.dump_msl {
        let factory = catalog
            .find("metal")
            .context("metal backend factory not registered")?;
        let paths = factory.audit_artifacts(&cmd.arch, out_dir)?;
        for path in &paths {
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            println!("dump-msl ({}): {} ({bytes} B)", cmd.arch, path.display());
        }
        return Ok(());
    }
    if let Some(out_file) = &cmd.dump_stq_msl {
        let factory = catalog
            .find("metal")
            .context("metal backend factory not registered")?;
        let src = factory.audit_named_artifact("stq", &cmd.arch)?;
        if let Some(parent) = out_file.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_file, &src)?;
        println!(
            "dump-stq-msl ({}): {} ({} B)",
            cmd.arch,
            out_file.display(),
            src.len()
        );
        return Ok(());
    }

    // 2. Optional 0-GPU native v1 checkpoint audit (exact `--json` contract).
    let digest = erallm_format::verify_builtin_trellis_w15()?;
    let backends: Vec<String> = catalog
        .list()
        .into_iter()
        .filter(|d| d.available)
        .map(|d| d.id.to_string())
        .collect();
    if let Some(dir) = cmd.checkpoint_dir()? {
        return check_checkpoint(&dir, cmd.json, &digest, &backends);
    }
    if cmd.json {
        let payload = json!({
            "status": "ok",
            "format": erallm_server::supported_format(),
            "trellis_w15_digest": digest,
            "trellis_w15_prefix": erallm_format::CODEBOOK_DIGEST_PREFIX,
            "backends": backends,
            "server_default_port": erallm_server::DEFAULT_PORT,
        });
        println!("{payload}");
        return Ok(());
    }

    // 3. Default 0-GPU self-test across L0-L2 crates via BackendCatalog::diagnose_all().
    let q4 = ModelConfig::qwen4_35b();
    q4.validate()?;
    let q38 = ModelConfig::qwen38_125b();
    q38.validate()?;
    let tok = synthetic_byte_tokenizer()?;
    let mut spec = BackendLoadSpec::new(".");
    spec.served_name = Some("selftest".into());
    spec.extra.insert(
        "default_stop_ids".into(),
        join_u32_csv(&tok.default_eos_ids()),
    );
    spec.extra.insert(
        "scripted_tokens".into(),
        join_u32_csv(&tok.encode("ok<|im_end|>", true)),
    );
    let mock = catalog.open("mock", &spec)?;
    let out = mock.generate_stream(
        &GenerateRequest::new(tok.encode("ping", true), SamplingParams::default()),
        &mut |_| true,
    )?;

    let mut diag_parts = Vec::new();
    for (desc, diag) in catalog.diagnose_all() {
        let state = if desc.available { "ready" } else { "stub" };
        if diag.details.is_empty() {
            diag_parts.push(format!("{}:{state}", desc.id));
        } else {
            let kv: Vec<String> = diag
                .details
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            diag_parts.push(format!("{}:{state}({})", desc.id, kv.join(",")));
        }
    }
    println!(
        "erallm check PASS (0-GPU): trellis_digest={digest} backends=[{}] mock_gen_tokens={}",
        diag_parts.join(","),
        out.completion_tokens,
    );
    Ok(())
}

/// Validate a native v1 **Checkpoint** (`open_checkpoint` plus runtime config for supported
/// **Architectures**) and report it as text or the stable `--json` object.
fn check_checkpoint(dir: &Path, as_json: bool, digest: &str, backends: &[String]) -> Result<()> {
    // One integrity pass: the runtime configuration reuses the manifest it validated.
    let manifest = erallm_runtime::checkpoint::open_manifest(dir)?;
    let runtime = if erallm_runtime::checkpoint::is_runtime_architecture(&manifest.architecture.id)
    {
        Some(CheckpointConfig::from_manifest(dir, Arc::clone(&manifest))?)
    } else {
        erallm_runtime::checkpoint::check_generation_config_eos(dir, &manifest)?;
        None
    };
    let arch = manifest.architecture.id.as_str();
    read_checkpoint_tokenizer(dir)?;
    if as_json {
        let payload = json!({
            "status": "ok",
            "format": manifest.format,
            "format_version": manifest.format_version,
            "architecture": arch,
            "tensor_count": manifest.tensors.len(),
            "trellis_w15_digest": digest,
            "backends": backends,
        });
        println!("{payload}");
        return Ok(());
    }
    let ple = match manifest
        .aux_containers
        .get(erallm_runtime::checkpoint::PLE_AUX_KEY)
    {
        Some(aux) => format!(
            "{} v{} rows={} head_dim={}",
            aux.container, aux.version, aux.total_rows, aux.head_dim
        ),
        None => "none".to_string(),
    };
    match &runtime {
        Some(ckpt) => {
            let cfg = ckpt.config();
            println!(
                "ok: checkpoint={} arch={arch} layers={} d={} experts={} topk={} shards={} tensors={} eos={:?} yarn={} ple={ple} digest={}",
                dir.display(),
                cfg.num_layers,
                cfg.hidden_size,
                cfg.num_experts,
                cfg.top_k,
                ckpt.shard_files().len(),
                manifest.tensors.len(),
                ckpt.eos_token_ids(),
                cfg.rope.is_yarn(),
                erallm_format::CODEBOOK_DIGEST_PREFIX,
            );
        }
        None => println!(
            "ok: checkpoint={} arch={arch} tensors={} ple={ple} digest={}",
            dir.display(),
            manifest.tensors.len(),
            erallm_format::CODEBOOK_DIGEST_PREFIX,
        ),
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests;
#[cfg(test)]
mod doc_commands_tests;
#[cfg(test)]
mod main_tests;
