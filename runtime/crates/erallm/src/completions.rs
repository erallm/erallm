//! Static shell completion scripts for `erallm completions <bash|zsh|fish|powershell>`.

use anyhow::{bail, Result};

/// Supported shells for `erallm completions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellKind {
    Bash,
    Zsh,
    Fish,
    PowerShell,
}

impl ShellKind {
    /// Parse a case-insensitive shell name.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bash" => Ok(Self::Bash),
            "zsh" => Ok(Self::Zsh),
            "fish" => Ok(Self::Fish),
            "powershell" | "pwsh" => Ok(Self::PowerShell),
            other => bail!(
                "completions: unsupported shell '{other}' (expected bash, zsh, fish, or powershell)"
            ),
        }
    }

    /// Render the static completion script for this shell.
    pub fn render(self) -> &'static str {
        match self {
            Self::Bash => BASH_COMPLETION,
            Self::Zsh => ZSH_COMPLETION,
            Self::Fish => FISH_COMPLETION,
            Self::PowerShell => POWERSHELL_COMPLETION,
        }
    }
}

/// Parse arguments after `erallm completions`.
pub fn parse_completions_args(args: &[String]) -> Result<Option<ShellKind>> {
    let mut shell: Option<ShellKind> = None;
    for arg in args {
        let s = arg.as_str();
        if matches!(s, "-h" | "--help") {
            return Ok(None);
        }
        if s.starts_with('-') {
            bail!("completions: unknown argument '{s}' (run `erallm completions --help`)");
        }
        if shell.is_some() {
            bail!("completions: unexpected extra argument '{s}'");
        }
        shell = Some(ShellKind::parse(s)?);
    }
    match shell {
        Some(sh) => Ok(Some(sh)),
        None => bail!(
            "completions: missing <SHELL> (expected bash, zsh, fish, or powershell; run `erallm completions --help`)"
        ),
    }
}

const BASH_COMPLETION: &str = r#"_erallm_completions() {
  local cur prev cmd
  COMPREPLY=()
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev="${COMP_WORDS[COMP_CWORD-1]}"
  cmd="${COMP_WORDS[1]:-}"

  if [[ ${COMP_CWORD} -eq 1 ]]; then
    COMPREPLY=( $(compgen -W "serve run bench check completions version help --help --version" -- "${cur}") )
    return 0
  fi

  case "${prev}" in
    --backend)
      COMPREPLY=( $(compgen -W "auto metal cuda mock" -- "${cur}") )
      return 0
      ;;
    --speculative)
      COMPREPLY=( $(compgen -W "auto off mtp pld mtp+pld" -- "${cur}") )
      return 0
      ;;
    --reasoning-effort)
      COMPREPLY=( $(compgen -W "max xhigh high medium low minimal none off" -- "${cur}") )
      return 0
      ;;
    --arch)
      COMPREPLY=( $(compgen -W "qwen4-35b" -- "${cur}") )
      return 0
      ;;
  esac

  local load_opts="--checkpoint --offline --backend --backend-opt --speculative --no-speculative --num-speculative-tokens --prefill-m --max-model-len --device-id --help"
  case "${cmd}" in
    serve)
      COMPREPLY=( $(compgen -W "--host --port --served-model-name --api-key --api-key-file --cors-origin --allowed-host --max-body-bytes ${load_opts}" -- "${cur}") )
      ;;
    run)
      COMPREPLY=( $(compgen -W "-p --prompt --system --max-tokens --temperature --top-p --top-k --min-p --repetition-penalty --presence-penalty --frequency-penalty --seed --stop --ignore-eos --raw --no-chat-template --no-think --reasoning-effort ${load_opts}" -- "${cur}") )
      ;;
    bench)
      COMPREPLY=( $(compgen -W "--prompt-len --prompt-file --gen-len --reps --prefix-cache --json ${load_opts}" -- "${cur}") )
      ;;
    check)
      COMPREPLY=( $(compgen -W "--checkpoint --offline --json --dump-msl --dump-stq-msl --arch --help" -- "${cur}") )
      ;;
    completions)
      COMPREPLY=( $(compgen -W "bash zsh fish powershell --help" -- "${cur}") )
      ;;
    help)
      COMPREPLY=( $(compgen -W "serve run bench check completions" -- "${cur}") )
      ;;
  esac
}
complete -o default -F _erallm_completions erallm
"#;

const ZSH_COMPLETION: &str = r#"#compdef erallm

_erallm() {
  local curcontext="$curcontext" state line
  typeset -A opt_args

  local -a commands
  commands=(
    'serve:Start the OpenAI-compatible HTTP/SSE server'
    'run:Generate text from a single prompt'
    'bench:Benchmark prefill/decode throughput'
    'check:Run 0-GPU self-checks or validate a Checkpoint directory'
    'completions:Print shell completion script'
    'version:Print version, format, codebook digest, and compiled backends'
    'help:Print help for a command'
  )

  _arguments -C \
    '(-h --help)'{-h,--help}'[Print help]' \
    '(-V --version)'{-V,--version}'[Print version]' \
    '1:command:->cmd' \
    '*::arg:->args'

  case "$state" in
    cmd)
      _describe -t commands 'erallm command' commands
      ;;
    args)
      local -a load_opts
      load_opts=(
        '--offline[Use local Hugging Face cache only]'
        '--backend[Select backend]:backend:(auto metal cuda mock)'
        '*--backend-opt[Backend-specific KEY=VALUE option]:kv:'
        '--speculative[Speculative decoding mode]:mode:(auto off mtp pld mtp+pld)'
        '--no-speculative[Disable speculative decoding]'
        '--num-speculative-tokens[Draft tokens per step]:count:(auto 1 2 3 4 5)'
        '--prefill-m[Prefill chunk size]:n:'
        '--max-model-len[Maximum context length]:n:'
        '--device-id[Accelerator device ordinal]:id:'
        '(-h --help)'{-h,--help}'[Print help]'
      )

      case "$line[1]" in
        serve)
          _arguments \
            '--host[Bind address]:host:' \
            '--port[Listen port]:port:' \
            '--served-model-name[Name advertised on /v1/models]:name:' \
            '*--api-key[API key for auth]:key:' \
            '*--api-key-file[File of newline-separated API keys]:file:_files' \
            '*--cors-origin[Allowed CORS Origin]:origin:' \
            '*--allowed-host[Extra allowed Host header]:host:' \
            '--max-body-bytes[Maximum HTTP request body size]:bytes:' \
            $load_opts \
            '*:model:_files -/'
          ;;
        run)
          _arguments \
            '(-p --prompt)'{-p,--prompt}'[User message]:prompt:' \
            '--system[System prompt]:system:' \
            '--max-tokens[Tokens to generate]:n:' \
            '--temperature[Sampling temperature]:t:' \
            '--top-p[Nucleus sampling p]:p:' \
            '--top-k[Top-k filter]:k:' \
            '--min-p[Min-p threshold]:p:' \
            '--repetition-penalty[Repetition penalty]:r:' \
            '--presence-penalty[Presence penalty]:p:' \
            '--frequency-penalty[Frequency penalty]:f:' \
            '--seed[Deterministic RNG seed]:seed:' \
            '*--stop[Stop sequence]:stop:' \
            '--ignore-eos[Keep generating past EOS]' \
            '--raw[Feed prompt verbatim without chat template]' \
            '--no-chat-template[Same as --raw]' \
            '--no-think[Disable thinking]' \
            '--reasoning-effort[Reasoning effort]:effort:(max xhigh high medium low minimal none off)' \
            $load_opts \
            '*:model:_files -/'
          ;;
        bench)
          _arguments \
            '--prompt-len[Prompt token count]:n:' \
            '--prompt-file[Prompt text file]:file:_files' \
            '--gen-len[Generated tokens per rep]:n:' \
            '--reps[Repetitions]:n:' \
            '--prefix-cache[Enable prompt prefix cache]' \
            '--json[Emit NDJSON per repetition]' \
            $load_opts \
            '*:model:_files -/'
          ;;
        check)
          _arguments \
            '--checkpoint[Checkpoint directory]:dir:_files -/' \
            '--offline[Use local Hugging Face cache only]' \
            '--json[Emit machine-readable JSON]' \
            '--dump-msl[Export Metal audit shaders]:dir:_files -/' \
            '--dump-stq-msl[Export stq audit shader]:file:_files' \
            '--arch[Architecture preset]:arch:(qwen4-35b)' \
            '(-h --help)'{-h,--help}'[Print help]' \
            '*:model:_files -/'
          ;;
        completions)
          _arguments \
            '1:shell:(bash zsh fish powershell)' \
            '(-h --help)'{-h,--help}'[Print help]'
          ;;
        help)
          _arguments \
            '1:command:(serve run bench check completions)'
          ;;
      esac
      ;;
  esac
}

_erallm "$@"
"#;

const FISH_COMPLETION: &str = r#"complete -c erallm -f -n "__fish_use_subcommand" -a serve -d "Start the OpenAI-compatible HTTP/SSE server"
complete -c erallm -f -n "__fish_use_subcommand" -a run -d "Generate text from a single prompt"
complete -c erallm -f -n "__fish_use_subcommand" -a bench -d "Benchmark prefill/decode throughput"
complete -c erallm -f -n "__fish_use_subcommand" -a check -d "Run 0-GPU self-checks or validate a Checkpoint"
complete -c erallm -f -n "__fish_use_subcommand" -a completions -d "Print shell completion script"
complete -c erallm -f -n "__fish_use_subcommand" -a version -d "Print version and compiled backends"
complete -c erallm -f -n "__fish_use_subcommand" -a help -d "Print help"

for sub in serve run bench
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l offline -d "Use local HF cache only"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l backend -x -a "auto metal cuda mock" -d "Backend"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l backend-opt -x -d "Backend option KEY=VALUE"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l speculative -x -a "auto off mtp pld mtp+pld" -d "Speculative mode"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l no-speculative -d "Disable speculative decoding"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l num-speculative-tokens -x -a "auto 1 2 3 4 5" -d "Draft tokens"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l prefill-m -x -d "Prefill chunk size"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l max-model-len -x -d "Maximum context length"
    complete -c erallm -n "__fish_seen_subcommand_from $sub" -l device-id -x -d "Accelerator device ordinal"
end

complete -c erallm -n "__fish_seen_subcommand_from serve" -l host -x -d "Bind address"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l port -x -d "Listen port"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l served-model-name -x -d "Served model name"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l api-key -x -d "API key"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l api-key-file -r -d "API key file"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l cors-origin -x -d "Allowed CORS origin"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l allowed-host -x -d "Allowed Host header"
complete -c erallm -n "__fish_seen_subcommand_from serve" -l max-body-bytes -x -d "Max HTTP body bytes"

complete -c erallm -n "__fish_seen_subcommand_from run" -s p -l prompt -x -d "User message"
complete -c erallm -n "__fish_seen_subcommand_from run" -l system -x -d "System prompt"
complete -c erallm -n "__fish_seen_subcommand_from run" -l max-tokens -x -d "Tokens to generate"
complete -c erallm -n "__fish_seen_subcommand_from run" -l temperature -x -d "Sampling temperature"
complete -c erallm -n "__fish_seen_subcommand_from run" -l top-p -x -d "Nucleus p"
complete -c erallm -n "__fish_seen_subcommand_from run" -l top-k -x -d "Top-k filter"
complete -c erallm -n "__fish_seen_subcommand_from run" -l min-p -x -d "Min-p threshold"
complete -c erallm -n "__fish_seen_subcommand_from run" -l seed -x -d "RNG seed"
complete -c erallm -n "__fish_seen_subcommand_from run" -l stop -x -d "Stop sequence"
complete -c erallm -n "__fish_seen_subcommand_from run" -l ignore-eos -d "Ignore EOS"
complete -c erallm -n "__fish_seen_subcommand_from run" -l raw -d "Disable chat template"
complete -c erallm -n "__fish_seen_subcommand_from run" -l no-think -d "Disable thinking"
complete -c erallm -n "__fish_seen_subcommand_from run" -l reasoning-effort -x -a "max xhigh high medium low minimal none off" -d "Reasoning effort"

complete -c erallm -n "__fish_seen_subcommand_from bench" -l prompt-len -x -d "Prompt token count"
complete -c erallm -n "__fish_seen_subcommand_from bench" -l prompt-file -r -d "Prompt file"
complete -c erallm -n "__fish_seen_subcommand_from bench" -l gen-len -x -d "Generated tokens"
complete -c erallm -n "__fish_seen_subcommand_from bench" -l reps -x -d "Repetitions"
complete -c erallm -n "__fish_seen_subcommand_from bench" -l prefix-cache -d "Enable prefix cache"
complete -c erallm -n "__fish_seen_subcommand_from bench" -l json -d "NDJSON output"

complete -c erallm -n "__fish_seen_subcommand_from check" -l checkpoint -r -d "Checkpoint directory"
complete -c erallm -n "__fish_seen_subcommand_from check" -l offline -d "Offline cache only"
complete -c erallm -n "__fish_seen_subcommand_from check" -l json -d "JSON output"
complete -c erallm -n "__fish_seen_subcommand_from check" -l dump-msl -r -d "Export Metal shaders"
complete -c erallm -n "__fish_seen_subcommand_from check" -l dump-stq-msl -r -d "Export stq shader"
complete -c erallm -n "__fish_seen_subcommand_from check" -l arch -x -a "qwen4-35b" -d "Architecture preset"

complete -c erallm -f -n "__fish_seen_subcommand_from completions" -a "bash zsh fish powershell" -d "Target shell"
"#;

const POWERSHELL_COMPLETION: &str = r#"Register-ArgumentCompleter -Native -CommandName erallm -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)
    $elements = @($commandAst.CommandElements | ForEach-Object { $_.ToString() })
    $sub = if ($elements.Count -ge 2) { $elements[1] } else { "" }
    $load = @("--offline", "--backend", "--backend-opt", "--speculative", "--no-speculative", "--num-speculative-tokens", "--prefill-m", "--max-model-len", "--device-id", "--help")
    $candidates = switch ($sub) {
        "" { @("serve", "run", "bench", "check", "completions", "version", "help", "--help", "--version") }
        "serve" { @("--host", "--port", "--served-model-name", "--api-key", "--api-key-file", "--cors-origin", "--allowed-host", "--max-body-bytes") + $load }
        "run" { @("-p", "--prompt", "--system", "--max-tokens", "--temperature", "--top-p", "--top-k", "--min-p", "--repetition-penalty", "--presence-penalty", "--frequency-penalty", "--seed", "--stop", "--ignore-eos", "--raw", "--no-chat-template", "--no-think", "--reasoning-effort") + $load }
        "bench" { @("--prompt-len", "--prompt-file", "--gen-len", "--reps", "--prefix-cache", "--json") + $load }
        "check" { @("--checkpoint", "--offline", "--json", "--dump-msl", "--dump-stq-msl", "--arch", "--help") }
        "completions" { @("bash", "zsh", "fish", "powershell", "--help") }
        "help" { @("serve", "run", "bench", "check", "completions") }
        default { @("serve", "run", "bench", "check", "completions", "version", "help") }
    }
    $candidates | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {
        [System.Management.Automation.CompletionResult]::new($_, $_, "ParameterValue", $_)
    }
}
"#;
