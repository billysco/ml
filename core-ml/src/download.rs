use std::path::PathBuf;
use std::process::Command;
use tokio::fs;
use tracing::{info, warn, error};

/// Model downloader for fetching models from Hugging Face as ONNX files
/// 
/// This module provides a Rust interface to download models from Hugging Face
/// and convert them to ONNX format, which can be compiled for use with Burn.
/// The actual downloading is handled by a Python script for better HuggingFace integration.
pub struct ModelDownloader {
    cache_dir: PathBuf,
    python_cmd: String,
}

impl ModelDownloader {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            python_cmd: "python3".to_string(), // Use python3 by default
        }
    }
    
    /// Create a new downloader with custom Python command
    pub fn with_python_cmd(cache_dir: impl Into<PathBuf>, python_cmd: impl Into<String>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            python_cmd: python_cmd.into(),
        }
    }
    
    /// Get the local path for a model (creates directory if needed)
    pub async fn get_model_path(&self, model_id: &str) -> anyhow::Result<PathBuf> {
        let model_path = self.cache_dir.join(model_id);
        
        if !model_path.exists() {
            info!("Creating model cache directory: {:?}", model_path);
            fs::create_dir_all(&model_path).await?;
        }
        
        Ok(model_path)
    }
    
    /// Download a model from Hugging Face and convert to ONNX format
    /// 
    /// This method downloads a model from HuggingFace Hub and converts it to ONNX format
    /// using the Python-based download script. The ONNX model can then be compiled for Burn.
    /// 
    /// # Arguments
    /// * `repository` - HuggingFace repository ID (e.g., "sentence-transformers/all-MiniLM-L6-v2")
    /// * `model_id` - Local identifier for the model (e.g., "all-minilm-l6-v2")
    /// 
    /// # Returns
    /// Path to the downloaded model directory containing:
    /// - model.onnx: The ONNX model file
    /// - tokenizer.json: The tokenizer configuration
    /// - config/: Additional configuration files
    pub async fn download_model(&self, repository: &str, model_id: &str) -> anyhow::Result<PathBuf> {
        let model_path = self.get_model_path(model_id).await?;
        let onnx_file = model_path.join("model.onnx");
        let tokenizer_file = model_path.join("tokenizer.json");
        
        // Check if model already exists
        if onnx_file.exists() && tokenizer_file.exists() {
            info!("Model {} already cached at {:?}", model_id, model_path);
            return Ok(model_path);
        }
        
        info!("Downloading model {} from {}", model_id, repository);
        
        // Get the path to the Python download script
        let script_path = std::env::current_dir()?.join("scripts").join("download_model.py");
        
        if !script_path.exists() {
            return Err(anyhow::anyhow!(
                "Download script not found at {:?}. Please ensure scripts/download_model.py exists.",
                script_path
            ));
        }
        
        // Call the Python script to download and convert the model
        info!("Executing Python download script...");
        let output = Command::new(&self.python_cmd)
            .arg(script_path.to_str().unwrap())
            .arg("--repository")
            .arg(repository)
            .arg("--model-id")
            .arg(model_id)
            .arg("--cache-dir")
            .arg(self.cache_dir.to_str().unwrap())
            .output()
            .map_err(|e| {
                anyhow::anyhow!(
                    "Failed to execute Python script. Make sure Python 3 and required packages are installed.\n\
                     Install packages with: pip install -r requirements.txt\n\
                     Error: {}",
                    e
                )
            })?;
        
        // Check if the command succeeded
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            error!("Python download script failed:");
            error!("STDOUT: {}", stdout);
            error!("STDERR: {}", stderr);
            return Err(anyhow::anyhow!(
                "Failed to download model. Python script exited with status: {}\n{}",
                output.status,
                stderr
            ));
        }
        
        let stdout = String::from_utf8_lossy(&output.stdout);
        info!("Download script output:\n{}", stdout);
        
        // Verify the model was downloaded
        if !onnx_file.exists() {
            return Err(anyhow::anyhow!(
                "Model file not found after download: {:?}",
                onnx_file
            ));
        }
        
        info!("Successfully downloaded model {} to {:?}", model_id, model_path);
        Ok(model_path)
    }
    
    /// Download a model with force re-download option
    pub async fn download_model_force(&self, repository: &str, model_id: &str) -> anyhow::Result<PathBuf> {
        let model_path = self.cache_dir.join(model_id);
        
        // Remove existing model if present
        if model_path.exists() {
            warn!("Removing existing model at {:?}", model_path);
            fs::remove_dir_all(&model_path).await?;
        }
        
        self.download_model(repository, model_id).await
    }
    
    /// Load tokenizer for a model
    pub async fn get_tokenizer(&self, model_id: &str) -> anyhow::Result<tokenizers::Tokenizer> {
        let model_path = self.get_model_path(model_id).await?;
        let tokenizer_file = model_path.join("tokenizer.json");
        
        if tokenizer_file.exists() {
            Ok(tokenizers::Tokenizer::from_file(&tokenizer_file)
                .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?)
        } else {
            Err(anyhow::anyhow!(
                "Tokenizer not found for model {}. Please download the model first.",
                model_id
            ))
        }
    }
    
    /// Get the path to the ONNX model file
    pub async fn get_onnx_path(&self, model_id: &str) -> anyhow::Result<PathBuf> {
        let model_path = self.get_model_path(model_id).await?;
        let onnx_file = model_path.join("model.onnx");
        
        if onnx_file.exists() {
            Ok(onnx_file)
        } else {
            Err(anyhow::anyhow!(
                "ONNX model file not found for {}. Please download the model first.",
                model_id
            ))
        }
    }
}

impl Default for ModelDownloader {
    fn default() -> Self {
        Self::new("./models_cache")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[tokio::test]
    async fn test_get_model_path() {
        let downloader = ModelDownloader::new("./test_cache");
        let path = downloader.get_model_path("test-model").await.unwrap();
        assert!(path.to_str().unwrap().contains("test-model"));
    }
    
    #[test]
    fn test_with_custom_python_cmd() {
        let downloader = ModelDownloader::with_python_cmd("./cache", "python");
        assert_eq!(downloader.python_cmd, "python");
    }
}

