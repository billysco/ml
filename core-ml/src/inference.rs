use domain::Precision;
use std::path::Path;
use anyhow::{Context, Result};
use burn_ndarray::{NdArray, NdArrayDevice};
use burn::tensor::Tensor;

use crate::simple_model::{SimpleEmbeddingModel, SimpleModelConfig};
use crate::tokenizer::Tokenizer;
use crate::simple_training::SimpleTrainer;

/// Inference engine for generating embeddings from trained models
pub struct InferenceEngine {
    model: SimpleEmbeddingModel<NdArray>,
    tokenizer: Tokenizer,
    model_id: String,
    precision: Precision,
    embedding_dim: usize,
}

impl InferenceEngine {
    /// Load a model for inference
    pub async fn load(
        model_path: &Path,
        model_id: String,
        precision: Precision,
        embedding_dim: usize,
    ) -> anyhow::Result<Self> {
        tracing::info!("Loading model from: {:?}", model_path);
        
        // Load tokenizer
        let tokenizer_path = model_path.parent()
            .ok_or_else(|| anyhow::anyhow!("Invalid model path"))?
            .join("tokenizer.json");
        
        let tokenizer = if tokenizer_path.exists() {
            Tokenizer::from_file(&tokenizer_path, 512)?
        } else {
            tracing::warn!("Tokenizer file not found, creating new one");
            Tokenizer::from_pretrained(&model_id, 512)?
        };
        
        // Get model configuration
        let model_config = Self::get_model_config(&model_id)?;
        
        // Load model
        let device = NdArrayDevice::Cpu;
        let model = SimpleTrainer::<NdArray>::load(model_path, &model_config, &device)
            .context("Failed to load model")?;
        
        tracing::info!("Model loaded successfully");
        
        Ok(Self {
            model,
            tokenizer,
            model_id,
            precision,
            embedding_dim,
        })
    }
    
    /// Load a pretrained model (not fine-tuned)
    pub async fn load_pretrained(
        model_id: String,
        embedding_dim: usize,
    ) -> anyhow::Result<Self> {
        tracing::info!("Loading pretrained model: {}", model_id);
        
        // Load tokenizer
        let tokenizer = Tokenizer::from_pretrained(&model_id, 512)?;
        
        // Get model configuration
        let model_config = Self::get_model_config(&model_id)?;
        
        // Create fresh model (not trained)
        let device = NdArrayDevice::Cpu;
        let model = SimpleEmbeddingModel::new(&model_config, &device);
        
        tracing::info!("Pretrained model initialized");
        
        Ok(Self {
            model,
            tokenizer,
            model_id,
            precision: Precision::FP32,
            embedding_dim,
        })
    }
    
    /// Generate embeddings for a batch of texts
    pub fn embed(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        
        // Tokenize texts
        let tokenized = self.tokenizer.encode_batch(texts, true)?;
        
        // Convert to tensors
        let batch_size = tokenized.len();
        let seq_length = tokenized[0].input_ids.len();
        
        let input_ids_data: Vec<i32> = tokenized
            .iter()
            .flat_map(|t| t.input_ids.iter().map(|&x| x as i32))
            .collect();
        
        let device = NdArrayDevice::Cpu;
        
        let input_ids = Tensor::<NdArray, 2, burn::tensor::Int>::from_data(
            input_ids_data.as_slice(),
            &device,
        ).reshape([batch_size, seq_length]);
        
        // Forward pass
        let embeddings_tensor = self.model.forward(input_ids);
        
        // Convert tensor to vectors
        let embeddings_data = embeddings_tensor.to_data();
        let embeddings_vec = embeddings_data.to_vec::<f32>().unwrap();
        
        // Reshape into Vec<Vec<f32>>
        let embeddings: Vec<Vec<f32>> = embeddings_vec
            .chunks(self.embedding_dim)
            .map(|chunk| chunk.to_vec())
            .collect();
        
        Ok(embeddings)
    }
    
    /// Get embedding dimension
    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }
    
    /// Get model ID
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
    
    /// Get precision
    pub fn precision(&self) -> Precision {
        self.precision
    }
    
    /// Get model configuration based on model ID
    fn get_model_config(model_id: &str) -> Result<SimpleModelConfig> {
        match model_id {
            "all-minilm-l6-v2" => Ok(SimpleModelConfig::all_minilm_l6_v2()),
            "all-mpnet-base-v2" => Ok(SimpleModelConfig::all_mpnet_base_v2()),
            "distilbert-base-nli" => Ok(SimpleModelConfig::distilbert_base()),
            "paraphrase-multilingual-minilm" => {
                Ok(SimpleModelConfig::new(250002, 384, 512))
            }
            "msmarco-minilm-l6" => Ok(SimpleModelConfig::all_minilm_l6_v2()),
            _ => anyhow::bail!("Unknown model ID: {}", model_id),
        }
    }
}

