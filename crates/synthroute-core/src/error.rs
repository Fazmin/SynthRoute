//! The error type shared across SynthRoute.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, SynthError>;

#[derive(Debug, Error)]
pub enum SynthError {
    #[error("file error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("could not read CSV at {path}: {message}")]
    Csv { path: String, message: String },

    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid metadata: {0}")]
    Metadata(String),

    #[error("data does not match the metadata: {0}")]
    Data(String),

    #[error("unknown column '{0}'")]
    UnknownColumn(String),

    #[error("unknown table '{0}'")]
    UnknownTable(String),

    #[error("invalid configuration: {0}")]
    Config(String),

    #[error("constraint violated: {0}")]
    Constraint(String),

    #[error("could not generate the requested rows: {0}")]
    Sampling(String),

    #[error("not supported: {0}")]
    Unsupported(String),

    #[error("the model has not been fitted yet")]
    NotFitted,

    #[error("could not read the model file: {0}")]
    ModelFile(String),

    #[error("the app's database reported a problem: {0}")]
    Store(String),

    #[error("numerical failure: {0}")]
    Numeric(String),

    #[error("the job was cancelled")]
    Cancelled,
}

impl SynthError {
    /// Wraps an I/O error with the path it happened on.
    pub fn io(path: impl Into<String>, source: std::io::Error) -> Self {
        SynthError::Io {
            path: path.into(),
            source,
        }
    }
}
