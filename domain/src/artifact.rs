use serde::{Deserialize, Serialize};
use crate::{Precision, QuantizationMetadata, TrainingConfig};

/// Metadata for a model artifact
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactMetadata {
    pub model_id: String,
    pub job_id: String,
    pub precision: Precision,
    pub timestamp: chrono::DateTime<chrono::Utc>,
    pub training_config: TrainingConfig,
    pub training_metrics: TrainingMetrics,
    pub quantization: Option<QuantizationMetadata>,
    pub file_path: String,
    pub estimated_size_mb: f32,
    pub is_recommended: bool,
}

/// Final training metrics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingMetrics {
    pub final_loss: f32,
    pub validation_loss: Option<f32>,
    pub validation_metric: Option<f32>,
    pub total_epochs: usize,
    pub total_samples: usize,
}

/// Response listing artifacts for a model
#[derive(Debug, Serialize, Deserialize)]
pub struct ArtifactsResponse {
    pub model_id: String,
    pub artifacts: Vec<ArtifactMetadata>,
    pub recommended: Option<ArtifactMetadata>,
}

/// Request to generate embeddings
#[derive(Debug, Deserialize)]
pub struct EmbedRequest {
    pub model_id: String,
    pub job_id: Option<String>,
    pub precision: Option<Precision>,
    pub texts: Vec<String>,
}

/// Response containing embeddings
#[derive(Debug, Serialize)]
pub struct EmbedResponse {
    pub embeddings: Vec<Vec<f32>>,
    pub model_id: String,
    pub precision: Precision,
    pub dimension: usize,
}

