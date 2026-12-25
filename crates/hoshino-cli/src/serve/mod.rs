//! The resident HTTP service: load the model once, own one GPU engine thread,
//! and serve the native and OpenAI-compatible endpoints.

pub mod api;
pub mod config;
pub mod engine;
pub mod error;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hoshino_chat::ChatTemplate;
use hoshino_gguf::metadata_str;
use hoshino_hub::{ModelSpec, ModelStore};
use hoshino_text::PromptTokenizer;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

pub use config::ServeConfig;
pub use error::ApiError;

use crate::serve::api::FimMarkers;
use crate::serve::engine::{Engine, TokenEvent};

/// Load the model, bind the listener, warm up, then serve until SIGTERM.
pub async fn run(cfg: ServeConfig) -> Result<(), String> {
    let store = ModelStore::from_env()?;
    let spec = ModelSpec::from_args(
        cfg.model.as_deref(),
        cfg.repo.as_deref(),
        cfg.file.as_deref(),
    )?;
    let resolved = store.resolve(&spec)?;
    tracing::info!(
        model = %resolved.path.display(),
        id = %resolved.id,
        cache = %store.cache_dir().display(),
        offline = store.is_offline(),
        "loading model"
    );
    let gguf = hoshino_gguf::open_gguf(&resolved.path)?;
    let family = metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
    let tokenizer = Arc::new(PromptTokenizer::from_gguf(&gguf)?);
    let template = Arc::new(ChatTemplate::from_gguf(&gguf)?);
    let fim = fim_markers(&gguf);
    let model_id = resolved.id.clone();

    let arch = crate::load_arch(&gguf, family, cfg.ctx)?;
    let engine = Arc::new(Engine::spawn(arch, cfg.queue));
    let ready = Arc::new(AtomicBool::new(false));
    let state = Arc::new(api::AppState {
        engine: engine.clone(),
        model_id,
        template,
        tokenizer,
        ctx: cfg.ctx,
        ready: ready.clone(),
        fim,
    });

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
        let Ok(ids) = warm.tokenizer.encode("Hello") else {
            return;
        };
        if let Ok(mut rx) = warm.engine.submit(
            ids,
            hoshino_core::GenerateOptions::greedy(2),
            Arc::new(AtomicBool::new(false)),
        ) {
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

fn fim_markers(file: &hoshino_gguf::GgufFile) -> Option<FimMarkers> {
    let tokens = file.vocab().ok()?;
    let has = |s: &str| tokens.iter().any(|t| t == s);
    if has("<|fim_prefix|>") && has("<|fim_suffix|>") && has("<|fim_middle|>") {
        Some(FimMarkers {
            prefix: "<|fim_prefix|>".into(),
            suffix: "<|fim_suffix|>".into(),
            middle: "<|fim_middle|>".into(),
        })
    } else {
        None
    }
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
