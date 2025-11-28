use crate::handlers;
use crate::state::AppState;
use axum::{
    routing::{get, post},
    Router,
};
use std::sync::Arc;

/// Create the main application router
pub fn create_router(state: Arc<AppState>) -> Router {
    Router::new()
        // Health check
        .route("/health", get(handlers::health_check))
        
        // Model garden endpoints
        .route("/api/models", get(handlers::list_models))
        .route("/api/models/:id", get(handlers::get_model))
        
        // Training job endpoints
        .route("/api/train", post(handlers::start_training))
        .route("/api/train/:job_id", get(handlers::get_training_job))
        .route("/api/train/:job_id/events", get(handlers::get_training_events))
        
        // Artifact endpoints
        .route("/api/artifacts/:model_id", get(handlers::list_artifacts))
        .route("/api/artifacts/:model_id/:job_id/:precision", get(handlers::download_artifact))
        
        // Inference endpoint
        .route("/api/embed", post(handlers::embed))
        
        .with_state(state)
}

