//! The resident HTTP service: load the startup model once, own one GPU engine
//! thread, and serve the native and OpenAI-compatible endpoints.
//!
//! Every GGUF in the Hugging Face cache is listed on `/v1/models` and can be
//! asked for by id; the engine swaps the resident weights when a request names
//! a model other than the one loaded.

pub mod api;
pub mod config;
pub mod engine;
pub mod error;
pub mod registry;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hoshino_hub::{ModelSpec, ModelStore};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

pub use config::ServeConfig;
pub use error::ApiError;

use crate::serve::api::AppState;
use crate::serve::engine::{Engine, TokenEvent};
use crate::serve::registry::Registry;

/// Resolve the startup model, bind the listener, warm up, then serve until
/// SIGTERM.
pub async fn run(cfg: ServeConfig) -> Result<(), String> {
    let store = Arc::new(ModelStore::from_env()?);
    let spec = ModelSpec::from_args(
        cfg.model.as_deref(),
        cfg.repo.as_deref(),
        cfg.file.as_deref(),
    )?;
    let resolved = store.resolve(&spec)?;
    let registry = Arc::new(Registry::new(
        store.clone(),
        registry::startup_model(&resolved),
    ));
    let default_model = registry
        .id_of(&resolved.path)
        .unwrap_or_else(|| resolved.id.clone());
    tracing::info!(
        model = %default_model,
        path = %resolved.path.display(),
        cache = %store.cache_dir().display(),
        offline = store.is_offline(),
        "serving the Hugging Face cache"
    );

    let engine = Arc::new(Engine::spawn(
        cfg.queue,
        cfg.ctx,
        cfg.runtime.trunk_config(),
    ));
    let ready = Arc::new(AtomicBool::new(false));
    let state = Arc::new(AppState::new(
        engine,
        registry,
        cfg.ctx,
        default_model,
        ready.clone(),
    ));

    let app = api::router(state.clone())
        .layer(RequestBodyLimitLayer::new(cfg.body_limit))
        .layer(TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind(cfg.bind)
        .await
        .map_err(|e| format!("bind {}: {e}", cfg.bind))?;
    tracing::info!(bind = %cfg.bind, "listening");

    // Warm every kernel before flipping readiness, so the first real request
    // does not pay for shader compilation.
    let warm = state.clone();
    tokio::spawn(async move {
        let Ok(model) = warm.model(None).await else {
            return;
        };
        let Ok(ids) = model.tokenizer.encode("Hello") else {
            return;
        };
        if let Ok((mut rx, _cancel)) =
            warm.start(&model, ids, hoshino_core::GenerateOptions::greedy(2))
        {
            while let Some(ev) = rx.recv().await {
                if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
                    break;
                }
            }
        }
        warm.ready.store(true, Ordering::Relaxed);
        tracing::info!("warm-up done, ready");
    });

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("server error: {e}"))?;
    tracing::info!("shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
