use crate::config::AppConfig;
use jobs::{repository::JobRepository, worker::TrainingWorker};
use sqlx::MySqlPool;

/// Shared application state
pub struct AppState {
    pub pool: MySqlPool,
    pub config: AppConfig,
    pub job_repo: JobRepository,
}

impl AppState {
    pub fn new(pool: MySqlPool, config: AppConfig) -> Self {
        let job_repo = JobRepository::new(pool.clone());
        
        Self {
            pool,
            config,
            job_repo,
        }
    }
    
    /// Start the background worker
    pub async fn start_worker(&self) -> anyhow::Result<()> {
        let worker = TrainingWorker::new(self.pool.clone());
        worker.run().await
    }
}

