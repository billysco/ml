use serde::{Deserialize, Serialize};

/// A single training sample from the database
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingSample {
    pub id: i64,
    pub model_id: Option<String>,
    pub payload: TrainingSamplePayload,
    #[serde(with = "chrono::serde::ts_seconds")]
    pub created_at: chrono::DateTime<chrono::Utc>,
    #[serde(with = "chrono::serde::ts_seconds")]
    pub updated_at: chrono::DateTime<chrono::Utc>,
}

/// The JSON payload structure for training samples.
/// Supports both single text classification and text pair similarity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TrainingSamplePayload {
    /// Single text with optional label for classification
    Classification {
        text: String,
        label: Option<String>,
    },
    /// Pair of texts with similarity label
    Similarity {
        text_a: String,
        text_b: String,
        /// "similar" or "dissimilar", or numeric score 0-1
        label: String,
    },
}

/// Configuration for a training job
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// Model to finetune
    pub model_id: String,
    
    /// Batch size for training
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    
    /// Number of training epochs
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    
    /// Learning rate
    #[serde(default = "default_learning_rate")]
    pub learning_rate: f64,
    
    /// Maximum number of samples to use (None = all available)
    pub max_samples: Option<usize>,
    
    /// Fraction of data to use for validation (0.0 to 1.0)
    #[serde(default = "default_validation_split")]
    pub validation_split: f32,
    
    /// Whether to freeze transformer layers (train only the head)
    #[serde(default)]
    pub freeze_transformer: bool,
    
    /// Optional early stopping patience (epochs without improvement)
    pub early_stopping_patience: Option<usize>,
}

fn default_batch_size() -> usize { 32 }
fn default_epochs() -> usize { 3 }
fn default_learning_rate() -> f64 { 2e-5 }
fn default_validation_split() -> f32 { 0.1 }

/// Request to start a training job
#[derive(Debug, Serialize, Deserialize)]
pub struct StartTrainingRequest {
    pub config: TrainingConfig,
}

/// Response when a training job is created
#[derive(Debug, Serialize, Deserialize)]
pub struct StartTrainingResponse {
    pub job_id: String,
    pub status: JobStatus,
}

/// Status of a training job
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Canceled,
}

impl JobStatus {
    pub fn is_terminal(&self) -> bool {
        matches!(self, JobStatus::Completed | JobStatus::Failed | JobStatus::Canceled)
    }
}

/// Detailed information about a training job
#[derive(Debug, Serialize, Deserialize)]
pub struct TrainingJobDetail {
    pub job_id: String,
    pub model_id: String,
    pub status: JobStatus,
    pub config: TrainingConfig,
    pub progress: TrainingProgress,
    pub artifacts: Vec<String>,
    pub error_message: Option<String>,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub started_at: Option<chrono::DateTime<chrono::Utc>>,
    pub completed_at: Option<chrono::DateTime<chrono::Utc>>,
}

/// Progress metrics for a running training job
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrainingProgress {
    pub current_epoch: usize,
    pub total_epochs: usize,
    pub examples_seen: usize,
    pub current_loss: Option<f32>,
    pub validation_loss: Option<f32>,
    pub validation_metric: Option<f32>,
}

/// A single event/log entry for a training job
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingEvent {
    pub job_id: String,
    pub timestamp: chrono::DateTime<chrono::Utc>,
    pub event_type: TrainingEventType,
    pub message: String,
    pub metrics: Option<serde_json::Value>,
}

/// Type of training event
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum TrainingEventType {
    Info,
    Progress,
    Warning,
    Error,
    Metric,
}

