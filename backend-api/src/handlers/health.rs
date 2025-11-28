use axum::Json;
use serde_json::{json, Value};

/// Health check endpoint
pub async fn health_check() -> Json<Value> {
    Json(json!({
        "status": "healthy",
        "service": "embedding-finetuning-api",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

