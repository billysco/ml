use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use axum::{
    extract::{Path, State},
    Json,
};
use domain::{ArtifactsResponse, Precision};
use std::sync::Arc;

/// List artifacts for a model
pub async fn list_artifacts(
    State(_state): State<Arc<AppState>>,
    Path(model_id): Path<String>,
) -> ApiResult<Json<ArtifactsResponse>> {
    // TODO: Query artifacts from database
    // For now, return empty list
    
    Ok(Json(ArtifactsResponse {
        model_id,
        artifacts: vec![],
        recommended: None,
    }))
}

/// Download a specific artifact
pub async fn download_artifact(
    State(_state): State<Arc<AppState>>,
    Path((model_id, job_id, precision_str)): Path<(String, String, String)>,
) -> ApiResult<Vec<u8>> {
    let _precision: Precision = match precision_str.as_str() {
        "fp32" => Precision::FP32,
        "fp16" => Precision::FP16,
        "int8" => Precision::INT8,
        "int4" => Precision::INT4,
        _ => return Err(ApiError::BadRequest(format!("Invalid precision: {}", precision_str))),
    };
    
    // TODO: Actually read and return the artifact file
    Err(ApiError::NotFound(format!(
        "Artifact not found: {}/{}/{}",
        model_id, job_id, precision_str
    )))
}

