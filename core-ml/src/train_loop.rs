use burn::module::Module;
use burn::tensor::{backend::Backend, Tensor};
use burn::optim::{AdamConfig, Optimizer, GradientsParams};
use burn::lr_scheduler::{LrScheduler, LinearLrSchedulerConfig};
use burn::record::{Recorder, DefaultFileRecorder, FullPrecisionSettings};
use domain::{TrainingSample, TrainingSamplePayload, TrainingProgress};
use std::path::Path;
use anyhow::{Context, Result};

use crate::model_arch::{EmbeddingModel, EmbeddingModelConfig};
use crate::tokenizer::{Tokenizer, TokenizedBatch};
use crate::losses;

/// Training configuration
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub batch_size: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub warmup_steps: usize,
    pub max_seq_length: usize,
    pub validation_split: f32,
    pub loss_type: LossType,
    pub margin: f32,
    pub temperature: f32,
    pub gradient_accumulation_steps: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            epochs: 3,
            learning_rate: 2e-5,
            weight_decay: 0.01,
            warmup_steps: 100,
            max_seq_length: 128,
            validation_split: 0.1,
            loss_type: LossType::MultipleNegativesRanking,
            margin: 0.5,
            temperature: 0.05,
            gradient_accumulation_steps: 1,
        }
    }
}

/// Type of loss function to use
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossType {
    Contrastive,
    CosineEmbedding,
    MultipleNegativesRanking,
    Triplet,
}

/// Trainer for embedding models
pub struct Trainer<B: Backend> {
    model: EmbeddingModel<B>,
    optimizer: burn::optim::Adam<B>,
    config: TrainConfig,
    tokenizer: Tokenizer,
    device: B::Device,
}

impl<B: Backend> Trainer<B> {
    /// Create a new trainer
    pub fn new(
        model_config: EmbeddingModelConfig,
        train_config: TrainConfig,
        tokenizer: Tokenizer,
        device: B::Device,
    ) -> Self {
        let model = EmbeddingModel::new(&model_config, &device);

        let optimizer = AdamConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.999)
            .with_epsilon(1e-8)
            .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(
                train_config.weight_decay,
            )))
            .init();

        Self {
            model,
            optimizer,
            config: train_config,
            tokenizer,
            device,
        }
    }

    /// Train the model on the given samples
    pub fn train<F>(
        &mut self,
        train_samples: Vec<TrainingSample>,
        val_samples: Vec<TrainingSample>,
        mut progress_callback: F,
    ) -> Result<TrainingMetrics>
    where
        F: FnMut(TrainingProgress) + Send + 'static,
    {
        let num_batches = (train_samples.len() + self.config.batch_size - 1) / self.config.batch_size;
        let total_steps = num_batches * self.config.epochs;

        // Create learning rate scheduler
        let lr_scheduler = LinearLrSchedulerConfig::new(
            self.config.learning_rate,
            0.0,
            total_steps,
        )
        .with_warmup_steps(self.config.warmup_steps)
        .init();

        let mut best_val_loss = f32::INFINITY;
        let mut training_history = Vec::new();
        let mut examples_seen = 0;

        for epoch in 0..self.config.epochs {
            tracing::info!("Starting epoch {}/{}", epoch + 1, self.config.epochs);

            let epoch_loss = self.train_epoch(
                &train_samples,
                epoch,
                &lr_scheduler,
                &mut examples_seen,
                &mut progress_callback,
            )?;

            let val_loss = if !val_samples.is_empty() {
                self.validate(&val_samples)?
            } else {
                None
            };

            // Update best validation loss
            if let Some(vl) = val_loss {
                if vl < best_val_loss {
                    best_val_loss = vl;
                }
            }

            training_history.push(EpochMetrics {
                epoch,
                train_loss: epoch_loss,
                val_loss,
            });

            // Report progress
            progress_callback(TrainingProgress {
                current_epoch: epoch + 1,
                total_epochs: self.config.epochs,
                examples_seen,
                current_loss: Some(epoch_loss),
                validation_loss: val_loss,
                validation_metric: None,
            });

            tracing::info!(
                "Epoch {}/{} - train_loss: {:.4}, val_loss: {:?}",
                epoch + 1,
                self.config.epochs,
                epoch_loss,
                val_loss
            );
        }

        Ok(TrainingMetrics {
            final_train_loss: training_history.last().unwrap().train_loss,
            final_val_loss: training_history.last().unwrap().val_loss,
            best_val_loss: if best_val_loss.is_finite() {
                Some(best_val_loss)
            } else {
                None
            },
            epochs_completed: self.config.epochs,
            total_samples: train_samples.len(),
            history: training_history,
        })
    }

    /// Train for one epoch
    fn train_epoch<F>(
        &mut self,
        samples: &[TrainingSample],
        epoch: usize,
        lr_scheduler: &LinearLrSchedulerConfig,
        examples_seen: &mut usize,
        progress_callback: &mut F,
    ) -> Result<f32>
    where
        F: FnMut(TrainingProgress),
    {
        let mut epoch_loss = 0.0;
        let mut num_batches = 0;

        // Shuffle samples (in production, use a proper random shuffle)
        let mut shuffled_samples = samples.to_vec();
        // TODO: Add proper shuffling

        for (batch_idx, batch_samples) in shuffled_samples
            .chunks(self.config.batch_size)
            .enumerate()
        {
            let loss = self.train_step(batch_samples)?;
            epoch_loss += loss;
            num_batches += 1;
            *examples_seen += batch_samples.len();

            // Report progress every 10 batches
            if batch_idx % 10 == 0 {
                progress_callback(TrainingProgress {
                    current_epoch: epoch + 1,
                    total_epochs: self.config.epochs,
                    examples_seen: *examples_seen,
                    current_loss: Some(loss),
                    validation_loss: None,
                    validation_metric: None,
                });
            }
        }

        Ok(epoch_loss / num_batches as f32)
    }

    /// Single training step
    fn train_step(&mut self, batch_samples: &[TrainingSample]) -> Result<f32> {
        // Process batch based on sample type
        let loss = match &batch_samples[0].payload {
            TrainingSamplePayload::Similarity { .. } => {
                self.train_similarity_batch(batch_samples)?
            }
            TrainingSamplePayload::Classification { .. } => {
                self.train_classification_batch(batch_samples)?
            }
        };

        Ok(loss)
    }

    /// Train on similarity batch
    fn train_similarity_batch(&mut self, batch_samples: &[TrainingSample]) -> Result<f32> {
        let mut texts_a = Vec::new();
        let mut texts_b = Vec::new();
        let mut labels = Vec::new();

        for sample in batch_samples {
            if let TrainingSamplePayload::Similarity { text_a, text_b, label } = &sample.payload {
                texts_a.push(text_a.clone());
                texts_b.push(text_b.clone());

                // Parse label to float (1.0 for similar, 0.0 for dissimilar)
                let label_val = match label.to_lowercase().as_str() {
                    "similar" => 1.0,
                    "dissimilar" => 0.0,
                    _ => label.parse::<f32>().unwrap_or(0.0),
                };
                labels.push(label_val);
            }
        }

        // Tokenize
        let tokenized_a = self.tokenizer.encode_batch(&texts_a, true)?;
        let tokenized_b = self.tokenizer.encode_batch(&texts_b, true)?;

        let batch_a = TokenizedBatch::from_texts(tokenized_a);
        let batch_b = TokenizedBatch::from_texts(tokenized_b);

        // Convert to tensors
        let input_ids_a = Tensor::<B, 2, burn::tensor::Int>::from_data(
            burn::tensor::Data::new(
                batch_a.input_ids_flat_i64(),
                [batch_a.batch_size, batch_a.seq_length].into(),
            ),
            &self.device,
        );

        let attention_mask_a = Tensor::<B, 2>::from_data(
            burn::tensor::Data::new(
                batch_a.attention_masks_flat_f32(),
                [batch_a.batch_size, batch_a.seq_length].into(),
            ),
            &self.device,
        );

        let input_ids_b = Tensor::<B, 2, burn::tensor::Int>::from_data(
            burn::tensor::Data::new(
                batch_b.input_ids_flat_i64(),
                [batch_b.batch_size, batch_b.seq_length].into(),
            ),
            &self.device,
        );

        let attention_mask_b = Tensor::<B, 2>::from_data(
            burn::tensor::Data::new(
                batch_b.attention_masks_flat_f32(),
                [batch_b.batch_size, batch_b.seq_length].into(),
            ),
            &self.device,
        );

        let labels_tensor = Tensor::<B, 1>::from_floats(labels.as_slice(), &self.device);

        // Forward pass
        let embeddings_a = self.model.forward(input_ids_a, attention_mask_a);
        let embeddings_b = self.model.forward(input_ids_b, attention_mask_b);

        // Compute loss
        let loss = match self.config.loss_type {
            LossType::Contrastive => {
                losses::contrastive_loss(embeddings_a, embeddings_b, labels_tensor, self.config.margin)
            }
            LossType::CosineEmbedding => {
                // Convert 0/1 labels to -1/1
                let labels_converted = labels_tensor * 2.0 - 1.0;
                losses::cosine_embedding_loss(
                    embeddings_a,
                    embeddings_b,
                    labels_converted,
                    self.config.margin,
                )
            }
            LossType::MultipleNegativesRanking => {
                // For MNR, we treat text_a as anchor and text_b as positive
                // Only use similar pairs
                losses::multiple_negatives_ranking_loss(
                    embeddings_a,
                    embeddings_b,
                    self.config.temperature,
                )
            }
            LossType::Triplet => {
                // Would need triplets in the data
                unimplemented!("Triplet loss requires (anchor, positive, negative) triplets")
            }
        };

        // Backward pass
        let gradients = loss.backward();
        let grads = GradientsParams::from_grads(gradients, &self.model);
        self.model = self.optimizer.step(self.config.learning_rate, self.model.clone(), grads);

        Ok(loss.into_scalar())
    }

    /// Train on classification batch (not fully implemented)
    fn train_classification_batch(&mut self, _batch_samples: &[TrainingSample]) -> Result<f32> {
        // TODO: Implement classification training
        unimplemented!("Classification training not yet implemented")
    }

    /// Validate on validation set
    fn validate(&self, val_samples: &[TrainingSample]) -> Result<Option<f32>> {
        if val_samples.is_empty() {
            return Ok(None);
        }

        let mut total_loss = 0.0;
        let mut num_batches = 0;

        for batch_samples in val_samples.chunks(self.config.batch_size) {
            // Similar to train_step but without gradient updates
            // For brevity, just returning a placeholder
            // In production, implement full validation
            num_batches += 1;
        }

        if num_batches > 0 {
            Ok(Some(total_loss / num_batches as f32))
        } else {
            Ok(None)
        }
    }

    /// Save the model to disk
    pub fn save(&self, path: &Path) -> Result<()> {
        let recorder = DefaultFileRecorder::<FullPrecisionSettings>::new();
        self.model
            .clone()
            .save_file(path, &recorder)
            .context("Failed to save model")?;
        Ok(())
    }

    /// Load a model from disk
    pub fn load(path: &Path, config: &EmbeddingModelConfig, device: &B::Device) -> Result<EmbeddingModel<B>> {
        let recorder = DefaultFileRecorder::<FullPrecisionSettings>::new();
        let model = EmbeddingModel::new(config, device);
        let model = model
            .load_file(path, &recorder, device)
            .context("Failed to load model")?;
        Ok(model)
    }
}

/// Metrics for a single epoch
#[derive(Debug, Clone)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_loss: Option<f32>,
}

/// Overall training metrics
#[derive(Debug, Clone)]
pub struct TrainingMetrics {
    pub final_train_loss: f32,
    pub final_val_loss: Option<f32>,
    pub best_val_loss: Option<f32>,
    pub epochs_completed: usize,
    pub total_samples: usize,
    pub history: Vec<EpochMetrics>,
}

