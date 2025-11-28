use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use axum::{extract::State, Json};
use domain::{EmbedRequest, EmbedResponse, Precision};
use std::sync::Arc;

/// Generate embeddings for texts
pub async fn embed(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<EmbedRequest>,
) -> ApiResult<Json<EmbedResponse>> {
    // Validate model exists
    let garden = core_ml::model_garden::get_model_garden();
    let model = garden
        .get_model(&request.model_id)
        .ok_or_else(|| ApiError::NotFound(format!("Model not found: {}", request.model_id)))?;
    
    // TODO: Load actual model and generate real embeddings
    // For now, return dummy embeddings
    
    let precision = request.precision.unwrap_or(Precision::FP32);
    let dimension = model.embedding_dim;
    
    let embeddings: Vec<Vec<f32>> = request
        .texts
        .iter()
        .map(|_| vec![0.0; dimension])
        .collect();
    
    Ok(Json(EmbedResponse {
        embeddings,
        model_id: request.model_id,
        precision,
        dimension,
    }))
}

