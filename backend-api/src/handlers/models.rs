use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use axum::{
    extract::{Path, State},
    Json,
};
use domain::{ModelDetailResponse, ModelsResponse, TrainingJobSummary};
use std::sync::Arc;

/// List all models in the model garden
pub async fn list_models() -> ApiResult<Json<ModelsResponse>> {
    let garden = core_ml::model_garden::get_model_garden();
    let models: Vec<_> = garden.list_models().into_iter().cloned().collect();
    let total = models.len();
    
    Ok(Json(ModelsResponse { models, total }))
}

/// Get a specific model with its training history
pub async fn get_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<ModelDetailResponse>> {
    let garden = core_ml::model_garden::get_model_garden();
    
    let model = garden
        .get_model(&id)
        .ok_or_else(|| ApiError::NotFound(format!("Model not found: {}", id)))?
        .clone();
    
    // Get training runs for this model
    let jobs = state.job_repo.get_jobs_for_model(&id).await?;
    
    let training_runs: Vec<TrainingJobSummary> = jobs
        .into_iter()
        .map(|job| TrainingJobSummary {
            job_id: job.id,
            status: job.status,
            created_at: job.created_at,
            completed_at: job.completed_at,
            final_loss: job.progress.and_then(|p| p.0.current_loss),
        })
        .collect();
    
    Ok(Json(ModelDetailResponse {
        model,
        training_runs,
    }))
}

