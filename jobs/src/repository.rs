use crate::{TrainingEventRow, TrainingJobRow, JobError};
use domain::{JobStatus, TrainingConfig, TrainingEvent, TrainingEventType, TrainingProgress};
use sqlx::MySqlPool;
use uuid::Uuid;

/// Repository for managing training jobs in the database
pub struct JobRepository {
    pool: MySqlPool,
}

impl JobRepository {
    pub fn new(pool: MySqlPool) -> Self {
        Self { pool }
    }
    
    /// Create a new training job
    pub async fn create_job(
        &self,
        model_id: &str,
        config: &TrainingConfig,
    ) -> Result<String, JobError> {
        let job_id = Uuid::new_v4().to_string();
        let config_json = serde_json::to_value(config)
            .map_err(|e| sqlx::Error::Decode(Box::new(e)))?;
        
        sqlx::query(
            r#"
            INSERT INTO training_jobs (id, model_id, status, config)
            VALUES (?, ?, 'queued', ?)
            "#
        )
        .bind(&job_id)
        .bind(model_id)
        .bind(config_json)
        .execute(&self.pool)
        .await?;
        
        Ok(job_id)
    }
    
    /// Get a job by ID
    pub async fn get_job(&self, job_id: &str) -> Result<TrainingJobRow, JobError> {
        sqlx::query_as::<_, TrainingJobRow>(
            r#"
            SELECT id, model_id, status, config, progress, error_message,
                   created_at, started_at, completed_at
            FROM training_jobs
            WHERE id = ?
            "#
        )
        .bind(job_id)
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| JobError::NotFound(job_id.to_string()))
    }
    
    /// Get all jobs for a model
    pub async fn get_jobs_for_model(&self, model_id: &str) -> Result<Vec<TrainingJobRow>, JobError> {
        sqlx::query_as::<_, TrainingJobRow>(
            r#"
            SELECT id, model_id, status, config, progress, error_message,
                   created_at, started_at, completed_at
            FROM training_jobs
            WHERE model_id = ?
            ORDER BY created_at DESC
            "#
        )
        .bind(model_id)
        .fetch_all(&self.pool)
        .await
        .map_err(Into::into)
    }
    
    /// Update job status
    pub async fn update_status(
        &self,
        job_id: &str,
        status: JobStatus,
        error_message: Option<&str>,
    ) -> Result<(), JobError> {
        let status_str = format!("{:?}", status).to_lowercase();
        let now = chrono::Utc::now();
        
        // Set started_at if moving to running, completed_at if terminal
        match status {
            JobStatus::Running => {
                sqlx::query(
                    r#"
                    UPDATE training_jobs
                    SET status = ?, started_at = COALESCE(started_at, ?)
                    WHERE id = ?
                    "#
                )
                .bind(&status_str)
                .bind(now)
                .bind(job_id)
                .execute(&self.pool)
                .await?;
            },
            _ if status.is_terminal() => {
                sqlx::query(
                    r#"
                    UPDATE training_jobs
                    SET status = ?, completed_at = ?, error_message = ?
                    WHERE id = ?
                    "#
                )
                .bind(&status_str)
                .bind(now)
                .bind(error_message)
                .bind(job_id)
                .execute(&self.pool)
                .await?;
            },
            _ => {
                sqlx::query(
                    r#"
                    UPDATE training_jobs
                    SET status = ?
                    WHERE id = ?
                    "#
                )
                .bind(&status_str)
                .bind(job_id)
                .execute(&self.pool)
                .await?;
            }
        }
        
        Ok(())
    }
    
    /// Update job progress
    pub async fn update_progress(
        &self,
        job_id: &str,
        progress: &TrainingProgress,
    ) -> Result<(), JobError> {
        let progress_json = serde_json::to_value(progress)
            .map_err(|e| sqlx::Error::Decode(Box::new(e)))?;
        
        sqlx::query(
            r#"
            UPDATE training_jobs
            SET progress = ?
            WHERE id = ?
            "#
        )
        .bind(progress_json)
        .bind(job_id)
        .execute(&self.pool)
        .await?;
        
        Ok(())
    }
    
    /// Add an event to a job
    pub async fn add_event(
        &self,
        job_id: &str,
        event_type: TrainingEventType,
        message: &str,
        metrics: Option<&serde_json::Value>,
    ) -> Result<(), JobError> {
        let event_type_str = format!("{:?}", event_type).to_lowercase();
        
        sqlx::query(
            r#"
            INSERT INTO training_job_events (job_id, event_type, message, metrics)
            VALUES (?, ?, ?, ?)
            "#
        )
        .bind(job_id)
        .bind(&event_type_str)
        .bind(message)
        .bind(metrics)
        .execute(&self.pool)
        .await?;
        
        Ok(())
    }
    
    /// Get events for a job
    pub async fn get_events(&self, job_id: &str, limit: Option<i64>) -> Result<Vec<TrainingEvent>, JobError> {
        let limit = limit.unwrap_or(100);
        
        let rows = sqlx::query_as::<_, TrainingEventRow>(
            r#"
            SELECT id, job_id, event_type, message, metrics, created_at
            FROM training_job_events
            WHERE job_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            "#
        )
        .bind(job_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        
        rows.into_iter()
            .map(|row| row.into_domain())
            .collect()
    }
    
    /// Get next queued job (for worker to pick up)
    pub async fn get_next_queued_job(&self) -> Result<Option<TrainingJobRow>, JobError> {
        sqlx::query_as::<_, TrainingJobRow>(
            r#"
            SELECT id, model_id, status, config, progress, error_message,
                   created_at, started_at, completed_at
            FROM training_jobs
            WHERE status = 'queued'
            ORDER BY created_at ASC
            LIMIT 1
            "#
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_job_status_parsing() {
        // Test status parsing logic
        let job = TrainingJobRow {
            id: "test".to_string(),
            model_id: "test-model".to_string(),
            status: "queued".to_string(),
            config: sqlx::types::Json(TrainingConfig {
                model_id: "test-model".to_string(),
                batch_size: 32,
                epochs: 3,
                learning_rate: 2e-5,
                max_samples: None,
                validation_split: 0.1,
                freeze_transformer: false,
                early_stopping_patience: None,
            }),
            progress: None,
            error_message: None,
            created_at: chrono::Utc::now(),
            started_at: None,
            completed_at: None,
        };
        
        assert_eq!(job.parse_status().unwrap(), JobStatus::Queued);
    }
}

