use domain::{ModelArchitecture, ModelConfig};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Static model garden containing all available models
pub static MODEL_GARDEN: OnceLock<ModelGarden> = OnceLock::new();

/// Get the model garden singleton
pub fn get_model_garden() -> &'static ModelGarden {
    MODEL_GARDEN.get_or_init(|| ModelGarden::new())
}

/// Model garden containing curated embedding models
#[derive(Debug, Clone)]
pub struct ModelGarden {
    models: HashMap<String, ModelConfig>,
}

impl ModelGarden {
    /// Create a new model garden with hardcoded models
    pub fn new() -> Self {
        let models = vec![
            ModelConfig {
                id: "all-minilm-l6-v2".to_string(),
                display_name: "All-MiniLM-L6-v2".to_string(),
                provider: "sentence-transformers".to_string(),
                repository: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
                embedding_dim: 384,
                parameter_count_millions: 22.7,
                size_fp32_mb: 90.0,
                intended_use: "Fast general-purpose semantic similarity. Great for CPU inference with reasonable quality.".to_string(),
                tags: vec!["fast".to_string(), "cpu-friendly".to_string(), "general-purpose".to_string()],
                finetuning_supported: true,
                architecture: ModelArchitecture::SentenceTransformer,
            },
            ModelConfig {
                id: "all-mpnet-base-v2".to_string(),
                display_name: "All-MPNet-Base-v2".to_string(),
                provider: "sentence-transformers".to_string(),
                repository: "sentence-transformers/all-mpnet-base-v2".to_string(),
                embedding_dim: 768,
                parameter_count_millions: 109.0,
                size_fp32_mb: 438.0,
                intended_use: "Higher quality general-purpose embeddings. Best overall performance but slower than MiniLM.".to_string(),
                tags: vec!["high-quality".to_string(), "general-purpose".to_string()],
                finetuning_supported: true,
                architecture: ModelArchitecture::SentenceTransformer,
            },
            ModelConfig {
                id: "paraphrase-multilingual-minilm".to_string(),
                display_name: "Paraphrase-Multilingual-MiniLM-L12-v2".to_string(),
                provider: "sentence-transformers".to_string(),
                repository: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2".to_string(),
                embedding_dim: 384,
                parameter_count_millions: 117.0,
                size_fp32_mb: 470.0,
                intended_use: "Multilingual semantic similarity supporting 50+ languages. Good balance of speed and quality for cross-lingual tasks.".to_string(),
                tags: vec!["multilingual".to_string(), "cross-lingual".to_string(), "medium-speed".to_string()],
                finetuning_supported: true,
                architecture: ModelArchitecture::SentenceTransformer,
            },
            ModelConfig {
                id: "distilbert-base-nli".to_string(),
                display_name: "DistilBERT Base NLI".to_string(),
                provider: "sentence-transformers".to_string(),
                repository: "sentence-transformers/distilbert-base-nli-mean-tokens".to_string(),
                embedding_dim: 768,
                parameter_count_millions: 66.0,
                size_fp32_mb: 265.0,
                intended_use: "Lightweight BERT variant trained on NLI data. Good for semantic search and similarity tasks.".to_string(),
                tags: vec!["fast".to_string(), "bert-family".to_string(), "nli".to_string()],
                finetuning_supported: true,
                architecture: ModelArchitecture::Bert,
            },
            ModelConfig {
                id: "msmarco-minilm-l6".to_string(),
                display_name: "MS MARCO MiniLM-L6".to_string(),
                provider: "sentence-transformers".to_string(),
                repository: "sentence-transformers/msmarco-MiniLM-L6-cos-v5".to_string(),
                embedding_dim: 384,
                parameter_count_millions: 22.7,
                size_fp32_mb: 90.0,
                intended_use: "Optimized for passage retrieval and search. Trained on MS MARCO dataset for information retrieval tasks.".to_string(),
                tags: vec!["fast".to_string(), "search".to_string(), "retrieval".to_string(), "domain-specific".to_string()],
                finetuning_supported: true,
                architecture: ModelArchitecture::SentenceTransformer,
            },
        ];
        
        let models = models.into_iter()
            .map(|m| (m.id.clone(), m))
            .collect();
        
        Self { models }
    }
    
    /// Get all models
    pub fn list_models(&self) -> Vec<&ModelConfig> {
        self.models.values().collect()
    }
    
    /// Get a specific model by ID
    pub fn get_model(&self, id: &str) -> Option<&ModelConfig> {
        self.models.get(id)
    }
    
    /// Get models filtered by tags
    pub fn get_models_by_tag(&self, tag: &str) -> Vec<&ModelConfig> {
        self.models.values()
            .filter(|m| m.tags.iter().any(|t| t == tag))
            .collect()
    }
    
    /// Check if a model exists and supports finetuning
    pub fn can_finetune(&self, model_id: &str) -> bool {
        self.models.get(model_id)
            .map(|m| m.finetuning_supported)
            .unwrap_or(false)
    }
}

impl Default for ModelGarden {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_model_garden() {
        let garden = ModelGarden::new();
        
        // Should have at least 5 models
        assert!(garden.list_models().len() >= 5);
        
        // Should be able to get specific model
        let model = garden.get_model("all-minilm-l6-v2");
        assert!(model.is_some());
        assert_eq!(model.unwrap().display_name, "All-MiniLM-L6-v2");
        
        // Should find fast models
        let fast_models = garden.get_models_by_tag("fast");
        assert!(!fast_models.is_empty());
    }
    
    #[test]
    fn test_finetuning_support() {
        let garden = ModelGarden::new();
        
        // All our models support finetuning
        assert!(garden.can_finetune("all-minilm-l6-v2"));
        
        // Non-existent model doesn't support finetuning
        assert!(!garden.can_finetune("non-existent-model"));
    }
}

