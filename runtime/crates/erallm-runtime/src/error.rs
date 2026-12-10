//! Structured error taxonomy shared across all EraLLM crates.

/// Result alias using [`RuntimeError`].
pub type Result<T> = std::result::Result<T, RuntimeError>;

/// Structured error hierarchy for all EraLLM library crates.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// Invalid or unsupported model/runtime configuration.
    #[error("configuration error: {0}")]
    Config(String),

    /// Caller supplied an invalid argument, token ID, or request payload.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Request or sequence length exceeded the backend's active context capacity.
    #[error("This model's maximum context length is {max_context} tokens. However, your request has {prompt_tokens} input tokens.")]
    ContextLengthExceeded {
        /// Number of prompt or sequence tokens that exceeded the context limit.
        prompt_tokens: usize,
        /// Active maximum context length supported by the backend.
        max_context: usize,
    },

    /// Weight container, safetensors, trellis-w15, or Q4PLES1 format violation.
    #[error("format error: {0}")]
    Format(String),

    /// Tokenizer or chat-template rendering failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Requested accelerator backend is unavailable on this host or build.
    #[error("backend '{backend}' unavailable: {reason}")]
    BackendUnavailable {
        /// Requested backend identifier (e.g. `"metal"`, `"cuda"`, `"auto"`).
        backend: String,
        /// Human-readable reason (platform mismatch, disabled feature, missing device).
        reason: String,
    },

    /// Backend execution or state failure.
    #[error("runtime error: {0}")]
    Runtime(String),

    /// Native C-ABI / FFI boundary failure.
    #[error("ffi error: {0}")]
    Ffi(String),

    /// Underlying I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Underlying JSON parsing/serialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<erallm_format::FormatError> for RuntimeError {
    fn from(e: erallm_format::FormatError) -> Self {
        match e {
            erallm_format::FormatError::Io(io) => Self::Io(io),
            erallm_format::FormatError::Json(j) => Self::Json(j),
            erallm_format::FormatError::Contract(msg) => Self::Format(msg),
            other => Self::Format(other.to_string()),
        }
    }
}

impl RuntimeError {
    /// Stable machine-readable error code for FFI / HTTP boundaries.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config_error",
            Self::InvalidInput(_) => "invalid_input",
            Self::ContextLengthExceeded { .. } => "context_length_exceeded",
            Self::Format(_) => "format_error",
            Self::Tokenizer(_) => "tokenizer_error",
            Self::BackendUnavailable { .. } => "backend_unavailable",
            Self::Runtime(_) => "runtime_error",
            Self::Ffi(_) => "ffi_error",
            Self::Io(_) => "io_error",
            Self::Json(_) => "json_error",
        }
    }
}
