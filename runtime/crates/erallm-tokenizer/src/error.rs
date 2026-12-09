//! Tokenizer error taxonomy (independent of `erallm-runtime`; mapped at the server seam).

/// Result alias using [`TokenizerError`].
pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Errors raised while loading tokenizer assets or rendering/validating chat requests.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// Caller supplied an invalid argument, message list, tool schema, or request option.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Tokenizer asset or chat-template rendering failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Underlying I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Underlying JSON parsing error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl TokenizerError {
    /// Stable machine-readable error code (matches `erallm_runtime::RuntimeError::code`).
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) => "invalid_input",
            Self::Tokenizer(_) => "tokenizer_error",
            Self::Io(_) => "io_error",
            Self::Json(_) => "json_error",
        }
    }
}
