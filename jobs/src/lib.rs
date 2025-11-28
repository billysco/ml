pub mod repository;
pub mod worker;

use domain::{JobStatus, TrainingConfig, TrainingEvent, TrainingProgress};
use sqlx::FromRow;

/// Database representation of a training job
#[derive(Debug, Clone, FromRow)]
pub struct TrainingJobRow {
    pub id: String,
    pub model_id: String,
    pub status: String,
    pub config: sqlx::types::Json<TrainingConfig>,
    pub progress: Option<sqlx::types::Json<TrainingProgress>>,
    pub error_message: Option<String>,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub started_at: Option<chrono::DateTime<chrono::Utc>>,
    pub completed_at: Option<chrono::DateTime<chrono::Utc>>,
}

impl TrainingJobRow {
    pub fn parse_status(&self) -> Result<JobStatus, JobError> {
        match self.status.as_str() {
            "queued" => Ok(JobStatus::Queued),
            "running" => Ok(JobStatus::Running),
            "completed" => Ok(JobStatus::Completed),
            "failed" => Ok(JobStatus::Failed),
            "canceled" => Ok(JobStatus::Canceled),
            _ => Err(JobError::InvalidStatus(self.status.clone())),
        }
    }
}

/// Database representation of a training event
#[derive(Debug, Clone, FromRow)]
pub struct TrainingEventRow {
    pub id: i64,
    pub job_id: String,
    pub event_type: String,
    pub message: String,
    pub metrics: Option<sqlx::types::Json<serde_json::Value>>,
    pub created_at: chrono::DateTime<chrono::Utc>,
}

impl TrainingEventRow {
    pub fn into_domain(self) -> Result<TrainingEvent, JobError> {
        let event_type = match self.event_type.as_str() {
            "info" => domain::TrainingEventType::Info,
            "progress" => domain::TrainingEventType::Progress,
            "warning" => domain::TrainingEventType::Warning,
            "error" => domain::TrainingEventType::Error,
            "metric" => domain::TrainingEventType::Metric,
            _ => return Err(JobError::InvalidEventType(self.event_type)),
        };
        
        Ok(TrainingEvent {
            job_id: self.job_id,
            timestamp: self.created_at,
            event_type,
            message: self.message,
            metrics: self.metrics.map(|m| m.0),
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum JobError {
    #[error("Database error: {0}")]
    Database(#[from] sqlx::Error),
    
    #[error("Invalid job status: {0}")]
    InvalidStatus(String),
    
    #[error("Invalid event type: {0}")]
    InvalidEventType(String),
    
    #[error("Job not found: {0}")]
    NotFound(String),
    
    #[error("Job already in terminal state: {0}")]
    AlreadyTerminal(String),
}

