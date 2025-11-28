use serde::{Deserialize, Serialize};

/// Configuration for a model in the model garden.
/// This represents metadata about available embedding models that can be finetuned.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    /// Unique identifier for the model (e.g., "all-minilm-l6-v2")
    pub id: String,
    
    /// Human-readable display name
    pub display_name: String,
    
    /// Provider information (e.g., "Hugging Face", "sentence-transformers")
    pub provider: String,
    
    /// Full repository identifier (e.g., "sentence-transformers/all-MiniLM-L6-v2")
    pub repository: String,
    
    /// Embedding dimension output by this model
    pub embedding_dim: usize,
    
    /// Estimated parameter count (millions)
    pub parameter_count_millions: f32,
    
    /// Approximate size on disk in FP32 (MB)
    pub size_fp32_mb: f32,
    
    /// Intended use case description
    pub intended_use: String,
    
    /// Tags for categorization (e.g., "fast", "multilingual", "domain-specific")
    pub tags: Vec<String>,
    
    /// Whether this model supports finetuning in this application
    pub finetuning_supported: bool,
    
    /// Architecture type (for future extensibility)
    pub architecture: ModelArchitecture,
}

/// Type of model architecture
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelArchitecture {
    /// BERT-style encoder (e.g., BERT, RoBERTa, DistilBERT)
    Bert,
    /// Sentence-Transformers style model
    SentenceTransformer,
    /// Other architecture (not yet supported)
    Other,
}

/// Response containing a list of models
#[derive(Debug, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub models: Vec<ModelConfig>,
    pub total: usize,
}

/// Response for a single model with optional training history
#[derive(Debug, Serialize, Deserialize)]
pub struct ModelDetailResponse {
    pub model: ModelConfig,
    pub training_runs: Vec<TrainingJobSummary>,
}

/// Summary of a training job for display in model details
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingJobSummary {
    pub job_id: String,
    pub status: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub completed_at: Option<chrono::DateTime<chrono::Utc>>,
    pub final_loss: Option<f32>,
}

