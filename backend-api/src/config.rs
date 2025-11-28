use anyhow::Result;
use serde::Deserialize;

/// Application configuration
#[derive(Debug, Clone, Deserialize)]
pub struct AppConfig {
    /// Server host
    pub host: String,
    
    /// Server port
    pub port: u16,
    
    /// Database URL
    pub database_url: String,
    
    /// Directory for model artifacts
    pub artifacts_dir: String,
    
    /// Directory for model cache
    pub models_cache_dir: String,
    
    /// Whether to run the background worker in this process
    pub enable_worker: bool,
}

impl AppConfig {
    /// Load configuration from environment variables
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            host: std::env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string()),
            port: std::env::var("PORT")
                .ok()
                .and_then(|p| p.parse().ok())
                .unwrap_or(3000),
            database_url: std::env::var("DATABASE_URL")
                .unwrap_or_else(|_| "mysql://root:password@localhost:3306/finetuning".to_string()),
            artifacts_dir: std::env::var("ARTIFACTS_DIR")
                .unwrap_or_else(|_| "./artifacts".to_string()),
            models_cache_dir: std::env::var("MODELS_CACHE_DIR")
                .unwrap_or_else(|_| "./models_cache".to_string()),
            enable_worker: std::env::var("ENABLE_WORKER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(true),
        })
    }
}

