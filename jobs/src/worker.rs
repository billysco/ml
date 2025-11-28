use crate::repository::JobRepository;
use domain::{JobStatus, TrainingEventType};
use sqlx::MySqlPool;
use tokio::time::{sleep, Duration};
use tracing::{info, error, warn};

/// Background worker that processes training jobs
pub struct TrainingWorker {
    repository: JobRepository,
    poll_interval: Duration,
}

impl TrainingWorker {
    pub fn new(pool: MySqlPool) -> Self {
        Self {
            repository: JobRepository::new(pool),
            poll_interval: Duration::from_secs(5),
        }
    }
    
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }
    
    /// Start the worker loop (runs indefinitely)
    pub async fn run(&self) -> anyhow::Result<()> {
        info!("Starting training worker");
        
        loop {
            match self.process_next_job().await {
                Ok(processed) => {
                    if !processed {
                        // No jobs available, wait before polling again
                        sleep(self.poll_interval).await;
                    }
                },
                Err(e) => {
                    error!("Error processing job: {}", e);
                    sleep(self.poll_interval).await;
                }
            }
        }
    }
    
    /// Process the next available job, returning true if a job was processed
    async fn process_next_job(&self) -> anyhow::Result<bool> {
        // Get next queued job
        let job = match self.repository.get_next_queued_job().await? {
            Some(job) => job,
            None => return Ok(false),
        };
        
        info!("Picked up job {} for model {}", job.id, job.model_id);
        
        // Mark as running
        if let Err(e) = self.repository.update_status(&job.id, JobStatus::Running, None).await {
            error!("Failed to update job {} status to running: {}", job.id, e);
            return Err(e.into());
        }
        
        self.repository.add_event(
            &job.id,
            TrainingEventType::Info,
            "Job started",
            None,
        ).await?;
        
        // TODO: This will be implemented once core-ml training is ready
        // For now, just log that we would train
        warn!("Training execution not yet implemented for job {}", job.id);
        
        // Mark as completed (placeholder)
        self.repository.update_status(&job.id, JobStatus::Completed, None).await?;
        self.repository.add_event(
            &job.id,
            TrainingEventType::Info,
            "Job completed",
            None,
        ).await?;
        
        Ok(true)
    }
}

