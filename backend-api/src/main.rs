mod config;
mod routes;
mod state;
mod handlers;
mod error;

use crate::config::AppConfig;
use crate::state::AppState;
use crate::routes::create_router;
use anyhow::Result;
use sqlx::mysql::MySqlPoolOptions;
use std::sync::Arc;
use tokio::net::TcpListener;
use tower_http::cors::{CorsLayer, Any};
use tower_http::trace::TraceLayer;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize tracing
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "backend_api=debug,tower_http=debug".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();
    
    // Load configuration
    dotenvy::dotenv().ok();
    let config = AppConfig::from_env()?;
    
    tracing::info!("Starting backend API on {}:{}", config.host, config.port);
    tracing::info!("Connecting to database at {}", config.database_url);
    
    // Create database pool
    let pool = MySqlPoolOptions::new()
        .max_connections(10)
        .connect(&config.database_url)
        .await?;
    
    tracing::info!("Database connection established");
    
    // Initialize model garden
    let _garden = core_ml::model_garden::get_model_garden();
    tracing::info!("Model garden initialized with {} models", _garden.list_models().len());
    
    // Create application state
    let state = Arc::new(AppState::new(pool, config.clone()));
    
    // Start background worker if enabled
    if config.enable_worker {
        let worker_state = state.clone();
        tokio::spawn(async move {
            tracing::info!("Starting background training worker");
            if let Err(e) = worker_state.start_worker().await {
                tracing::error!("Worker error: {}", e);
            }
        });
    }
    
    // Create router
    let app = create_router(state)
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any)
        )
        .layer(TraceLayer::new_for_http());
    
    // Start server
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr).await?;
    tracing::info!("Listening on {}", addr);
    
    axum::serve(listener, app).await?;
    
    Ok(())
}

