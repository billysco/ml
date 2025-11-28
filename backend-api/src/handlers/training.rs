use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use axum::{
    extract::{Path, State},
    Json,
};
use domain::{
    JobStatus, StartTrainingRequest, StartTrainingResponse, TrainingEvent, TrainingJobDetail,
};
use std::sync::Arc;

/// Start a new training job
pub async fn start_training(
    State(state): State<Arc<AppState>>,
    Json(request): Json<StartTrainingRequest>,
) -> ApiResult<Json<StartTrainingResponse>> {
    // Validate that model exists and supports finetuning
    let garden = core_ml::model_garden::get_model_garden();
    
    if !garden.can_finetune(&request.config.model_id) {
        return Err(ApiError::BadRequest(format!(
            "Model {} does not support finetuning or does not exist",
            request.config.model_id
        )));
    }
    
    // Create job in database
    let job_id = state
        .job_repo
        .create_job(&request.config.model_id, &request.config)
        .await?;
    
    tracing::info!("Created training job {} for model {}", job_id, request.config.model_id);
    
    Ok(Json(StartTrainingResponse {
        job_id,
        status: JobStatus::Queued,
    }))
}

/// Get status of a training job
pub async fn get_training_job(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> ApiResult<Json<TrainingJobDetail>> {
    let job = state.job_repo.get_job(&job_id).await?;
    
    let status = job.parse_status().map_err(|e| ApiError::Internal(e.to_string()))?;
    
    Ok(Json(TrainingJobDetail {
        job_id: job.id,
        model_id: job.model_id,
        status,
        config: job.config.0,
        progress: job.progress.map(|p| p.0).unwrap_or_default(),
        artifacts: vec![], // TODO: Query artifacts from database
        error_message: job.error_message,
        created_at: job.created_at,
        started_at: job.started_at,
        completed_at: job.completed_at,
    }))
}

/// Get events/logs for a training job
pub async fn get_training_events(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> ApiResult<Json<Vec<TrainingEvent>>> {
    let events = state.job_repo.get_events(&job_id, Some(100)).await?;
    Ok(Json(events))
}

