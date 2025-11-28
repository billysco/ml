use domain::{TrainingSample, TrainingConfig, TrainingProgress};
use std::path::Path;
use burn_ndarray::{NdArray, NdArrayDevice};
use anyhow::{Context, Result};

use crate::simple_model::SimpleModelConfig;
use crate::tokenizer::Tokenizer;
use crate::simple_training::{SimpleTrainer, SimpleTrainConfig};

/// Trainer for finetuning embedding models
/// 
/// This encapsulates the entire training pipeline:
/// - Loading the base model
/// - Streaming training data from the database
/// - Running the training loop with Burn
/// - Saving checkpoints
pub struct EmbeddingTrainer {
    config: TrainingConfig,
}

impl EmbeddingTrainer {
    pub fn new(config: TrainingConfig) -> Self {
        Self { config }
    }
    
    /// Run the full training pipeline
    /// 
    /// This will:
    /// 1. Load the base model specified in config
    /// 2. Stream training samples from the provided iterator
    /// 3. Run the training loop
    /// 4. Save the trained model
    /// 5. Return metrics and the path to saved artifacts
    pub async fn train<I>(
        &self,
        samples: I,
        output_dir: &Path,
        progress_callback: impl Fn(TrainingProgress) + Send + 'static,
    ) -> anyhow::Result<TrainedModelArtifact>
    where
        I: Iterator<Item = TrainingSample> + Send,
    {
        tracing::info!("Starting training for model: {}", self.config.model_id);
        
        // Collect samples
        let all_samples: Vec<_> = samples.collect();
        tracing::info!("Collected {} training samples", all_samples.len());
        
        if all_samples.is_empty() {
            anyhow::bail!("No training samples provided");
        }
        
        // Create output directory
        std::fs::create_dir_all(output_dir)
            .context("Failed to create output directory")?;
        
        // Load tokenizer
        tracing::info!("Loading tokenizer for model: {}", self.config.model_id);
        let tokenizer = Tokenizer::from_pretrained(
            &self.config.model_id,
            512, // max sequence length
        )
        .context("Failed to load tokenizer")?;
        
        // Get model configuration
        let model_config = self.get_model_config(&self.config.model_id)?;
        
        // Split into train and validation
        let dataset = TrainingDataset::new(all_samples);
        let (train_samples, val_samples) = dataset.split(self.config.validation_split);
        
        tracing::info!(
            "Split data: {} training, {} validation",
            train_samples.len(),
            val_samples.len()
        );
        
        // Create training config
        let train_config = SimpleTrainConfig {
            batch_size: self.config.batch_size,
            epochs: self.config.epochs,
            learning_rate: self.config.learning_rate,
            validation_split: self.config.validation_split,
        };
        
        // Create device (CPU for now)
        let device = NdArrayDevice::Cpu;
        
        // Create trainer
        tracing::info!("Initializing model and optimizer");
        let mut trainer = SimpleTrainer::<NdArray>::new(
            model_config,
            train_config,
            tokenizer,
            device,
        );
        
        // Train
        tracing::info!("Starting training loop");
        let metrics = trainer.train(
            train_samples,
            val_samples,
            progress_callback,
        )?;
        
        // Save model
        let model_path = output_dir.join("model.bin");
        tracing::info!("Saving model to: {:?}", model_path);
        trainer.save(&model_path)?;
        
        // Save training config
        let config_path = output_dir.join("config.json");
        std::fs::write(
            &config_path,
            serde_json::to_string_pretty(&self.config)?,
        )?;
        
        tracing::info!("Training complete! Final loss: {:.4}", metrics.final_train_loss);
        
        Ok(TrainedModelArtifact {
            model_path,
            final_loss: metrics.final_train_loss,
            validation_loss: metrics.final_val_loss,
            validation_metric: None,
            total_samples: metrics.total_samples,
        })
    }
    
    /// Get model configuration based on model ID
    fn get_model_config(&self, model_id: &str) -> Result<SimpleModelConfig> {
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

/// Result of a training run
#[derive(Debug)]
pub struct TrainedModelArtifact {
    pub model_path: std::path::PathBuf,
    pub final_loss: f32,
    pub validation_loss: Option<f32>,
    pub validation_metric: Option<f32>,
    pub total_samples: usize,
}

/// Dataset abstraction for streaming training samples
/// 
/// This converts database rows into Burn-compatible batches
pub struct TrainingDataset {
    samples: Vec<TrainingSample>,
}

impl TrainingDataset {
    pub fn new(samples: Vec<TrainingSample>) -> Self {
        Self { samples }
    }
    
    pub fn len(&self) -> usize {
        self.samples.len()
    }
    
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
    
    /// Split into train and validation sets
    pub fn split(&self, validation_fraction: f32) -> (Vec<TrainingSample>, Vec<TrainingSample>) {
        let n_val = ((self.samples.len() as f32) * validation_fraction) as usize;
        let n_train = self.samples.len() - n_val;
        
        let mut train = Vec::with_capacity(n_train);
        let mut val = Vec::with_capacity(n_val);
        
        for (i, sample) in self.samples.iter().enumerate() {
            if i < n_train {
                train.push(sample.clone());
            } else {
                val.push(sample.clone());
            }
        }
        
        (train, val)
    }
}

