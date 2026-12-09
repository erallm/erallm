//! Static `--help` text for `erallm` and each subcommand.
//!
//! The text is identical on every platform and build (no live backend state), so the golden
//! snapshots in `tests/cli_help.rs` pin the public CLI surface. Backend readiness is reported
//! by `erallm --version` and `erallm check` instead.

/// Which help page to print.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpTopic {
    Global,
    Serve,
    Run,
    Bench,
    Check,
}

const GLOBAL: &str = "\
erallm - local inference runtime for native erallm-checkpoint v1 Checkpoints

USAGE:
  erallm <COMMAND> [OPTIONS]
  erallm <COMMAND> --help

COMMANDS:
  serve    Start the OpenAI-compatible HTTP/SSE server
  run      Generate text from a single prompt
  bench    Benchmark prefill/decode throughput
  check    Run 0-GPU self-checks or validate a Checkpoint directory
  version  Print version, git revision, format, codebook digest, and compiled backends

GLOBAL OPTIONS:
  -h, --help                Print help
  -V, --version             Print version information

EXAMPLE:
  hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
  erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --prompt \"Hello\"
";

const MODEL_ARG: &str = "\
ARGUMENTS:
  <MODEL>                   Local Checkpoint directory. A Hugging Face reference such as
                            erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw[:rev] prints the
                            `hf download` command to fetch it first.
";

const LOAD_OPTIONS: &str = "\
LOAD OPTIONS:
  --checkpoint <dir>        Alias for <MODEL>
  --backend <id>            auto (default) | metal | cuda | mock
  --backend-opt <K=V>       Repeatable backend-specific option
  --speculative <mode>      auto (default) | off | mtp | pld | mtp+pld
                            auto = mtp+pld when the Checkpoint has an MTP head, else pld.
                            On Metal, greedy output under off can differ from the batched
                            verify modes at rare FP16 near-ties.
  --no-speculative          Same as --speculative off
  --num-speculative-tokens <n>
                            auto (default) or 1..=5 draft tokens per step
  --prefill-m <1..=256>     Prefill chunk size (default: 256)
  --max-seq <n>             Maximum context length in tokens (default: 8192)
  --device-id <n>           Accelerator device ordinal (default: 0)
";

const SERVE: &str = "\
erallm serve - start the OpenAI-compatible HTTP/SSE server

USAGE:
  erallm serve <MODEL> [OPTIONS]

ENDPOINTS:
  /v1/chat/completions, /v1/completions, /v1/models, /health

SAMPLING:
  Omitted temperature / top_p / top_k / min_p come from the Checkpoint generation_config.json.
  A request seed reproduces a stream only under the same configuration (including
  --speculative); an omitted seed is drawn at random per request.
";

const SERVE_OPTIONS: &str = "\
SERVE OPTIONS:
  --host <ip>               Bind address (default: 127.0.0.1)
  --port <u16>              Listen port (default: 8080)
  --served-model-name <id>  Name advertised on /v1/models (alias: --served-name)
";

const RUN: &str = "\
erallm run - generate text from a single prompt

USAGE:
  erallm run <MODEL> [OPTIONS]
";

const RUN_OPTIONS: &str = "\
RUN OPTIONS:
  --prompt <text>           User message (default: \"Hello\")
  --max-tokens <n>          Tokens to generate (default: 128)
  --temperature <t>         Sampling temperature (default: 0, greedy)
  --ignore-eos              Keep generating past end-of-sequence tokens
  --raw                     Feed --prompt verbatim, without the chat template
  --no-chat-template        Same as --raw
  --no-think                Disable thinking (reasoning effort off)
  --reasoning-effort <e>    xhigh | high (default) | medium | low | minimal | off
                            Reasoning goes to stderr and the answer to stdout.
";

const BENCH: &str = "\
erallm bench - benchmark prefill/decode throughput (greedy, raw token prompt)

USAGE:
  erallm bench <MODEL> [OPTIONS]
";

const BENCH_OPTIONS: &str = "\
BENCH OPTIONS:
  --prompt-len <n>          Prompt token count (default: 512)
  --prompt-file <path>      UTF-8 text file tokenized and cycled to --prompt-len
  --gen-len <n>             Tokens to generate per repetition (default: 128)
  --reps <n>                Repetitions (default: 3)
";

const CHECK: &str = "\
erallm check - run 0-GPU self-checks or validate a Checkpoint

USAGE:
  erallm check [OPTIONS]

CHECK OPTIONS:
  --checkpoint <dir>        Validate a native erallm-checkpoint v1 directory (0 GPU)
  --json                    Emit a single machine-readable JSON object
  --dump-msl <dir>          Export parameterized Metal audit shaders (0 GPU)
  --dump-stq-msl <file>     Export the stq audit shader source (0 GPU)
  --arch <arch>             Architecture preset for the audit exports: qwen4-35b (default)
";

/// Render the help page for `topic`.
pub fn help_text(topic: HelpTopic) -> String {
    match topic {
        HelpTopic::Global => GLOBAL.to_string(),
        HelpTopic::Serve => format!("{SERVE}\n{MODEL_ARG}\n{SERVE_OPTIONS}\n{LOAD_OPTIONS}"),
        HelpTopic::Run => format!("{RUN}\n{MODEL_ARG}\n{RUN_OPTIONS}\n{LOAD_OPTIONS}"),
        HelpTopic::Bench => format!("{BENCH}\n{MODEL_ARG}\n{BENCH_OPTIONS}\n{LOAD_OPTIONS}"),
        HelpTopic::Check => CHECK.to_string(),
    }
}
