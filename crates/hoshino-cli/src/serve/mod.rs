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
pub mod llama;
pub mod registry;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hoshino_hub::{ModelSpec, ModelStore};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

pub use config::ServeConfig;

use crate::serve::api::AppState;
use crate::serve::engine::{Engine, TokenEvent};
use crate::serve::registry::Registry;

/// Resolve the startup model, bind the listener, warm up, then serve until
/// SIGTERM.
pub async fn run(cfg: ServeConfig) -> Result<(), String> {
    let store = Arc::new(ModelStore::with_offline(cfg.runtime.offline)?);
    let startup = match (
        cfg.model.as_deref(),
        cfg.repo.as_deref(),
        cfg.file.as_deref(),
    ) {
        (None, None, None) => None,
        _ => {
            let spec = ModelSpec::from_args(
                cfg.model.as_deref(),
                cfg.repo.as_deref(),
                cfg.file.as_deref(),
            )?;
            let resolved = store.resolve(&spec)?;
            Some((resolved, spec))
        }
    };
    let (resolved, startup_id) = match startup {
        Some((resolved, _)) => {
            let id = registry::startup_model(&resolved).id;
            (Some(resolved), id)
        }
        None => (None, String::new()),
    };
    let registry = Arc::new(Registry::new(
        store.clone(),
        resolved.as_ref().map(registry::startup_model),
    ));
    // A path named on the command line is usually in the cache too, where the
    // listing gives it a `repo:QUANT` id. That is the only spelling a client
    // can see, so it is the one requests fall back to.
    let default_model = resolved
        .as_ref()
        .and_then(|r| registry.id_of(&r.path))
        .unwrap_or(startup_id);
    tracing::info!(
        cache = %store.cache_dir().display(),
        offline = store.is_offline(),
        default_model = %default_model,
        slots = cfg.slots,
        "serving the Hugging Face cache"
    );

    let engine = Arc::new(Engine::spawn(
        cfg.queue,
        cfg.slots,
        cfg.runtime.trunk_config(),
    ));
    let residency = engine.residency();
    let ready = Arc::new(AtomicBool::new(false));
    let state = Arc::new(AppState::new(
        engine,
        registry,
        cfg.ctx,
        cfg.slots,
        default_model,
        ready.clone(),
        residency,
    ));

    let app = api::router(state.clone())
        .layer(RequestBodyLimitLayer::new(cfg.body_limit))
        .layer(TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind(cfg.bind)
        .await
        .map_err(|e| format!("bind {}: {e}", cfg.bind))?;
    tracing::info!(bind = %cfg.bind, "listening");

    // Warm every kernel before flipping readiness, so the first real request
    // does not pay for shader compilation. With no startup model there is
    // nothing to warm; readiness flips immediately.
    let warm = state.clone();
    tokio::spawn(async move {
        if warm.default_model.is_empty() {
            warm.ready.store(true, Ordering::Relaxed);
            tracing::info!("no startup model; ready");
            return;
        }
        let Ok(model) = warm.model(None).await else {
            warm.ready.store(true, Ordering::Relaxed);
            return;
        };
        let Ok(ids) = model.tokenizer.encode("Hello") else {
            warm.ready.store(true, Ordering::Relaxed);
            return;
        };
        if let Ok((mut rx, _cancel)) =
            warm.start(&model, ids, hoshino_core::GenerateOptions::greedy(2), true)
        {
            while let Some(ev) = rx.recv().await {
                if matches!(ev, TokenEvent::Done(_) | TokenEvent::Failed(_)) {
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
