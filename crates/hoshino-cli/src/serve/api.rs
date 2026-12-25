//! HTTP routes: the native `/generate`, OpenAI-compatible
//! `/v1/chat/completions` and legacy `/v1/completions` (with fill-in-the-middle), plus `/health` and `/v1/models`.
//!
//! Handlers translate a wire request into prompt ids, submit it to the
//! [`GenerationHandle`], and turn token ids back into text or SSE chunks.
//! Nothing here touches the GPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use futures_util::stream::Stream;
use hoshino_chat::{ChatMessage, ChatTemplate};
use hoshino_core::StopReason;
use hoshino_text::PromptTokenizer;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::engine::{GenerationHandle, TokenEvent};
use super::error::ApiError;

pub struct AppState {
    pub engine: Arc<dyn GenerationHandle>,
    pub model_id: String,
    pub template: Arc<ChatTemplate>,
    pub tokenizer: Arc<PromptTokenizer>,
    pub ctx: usize,
    pub ready: Arc<AtomicBool>,
    /// Fill-in-the-middle markers resolved from the GGUF vocabulary, if any.
    pub fim: Option<FimMarkers>,
}

#[derive(Debug, Clone)]
pub struct FimMarkers {
    pub prefix: String,
    pub suffix: String,
    pub middle: String,
}

impl AppState {
    pub fn check_model(&self, model: &str) -> Result<(), ApiError> {
        if model == self.model_id {
            Ok(())
        } else {
            Err(ApiError::unknown_model(model))
        }
    }

    /// Validate and schedule one job, returning its token stream and the
    /// cancellation flag the caller must keep alive.
    fn start(
        &self,
        prompt_ids: Vec<u32>,
        max_tokens: usize,
    ) -> Result<(mpsc::UnboundedReceiver<TokenEvent>, Arc<AtomicBool>), ApiError> {
        if prompt_ids.is_empty() {
            return Err(ApiError::invalid("prompt is empty"));
        }
        if max_tokens == 0 {
            return Err(ApiError::invalid("max_tokens must be at least 1"));
        }
        if prompt_ids.len() + max_tokens > self.ctx {
            return Err(ApiError::invalid(format!(
                "prompt ({} tokens) + max_tokens ({}) exceeds the context window of {}",
                prompt_ids.len(),
                max_tokens,
                self.ctx
            )));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = self
            .engine
            .submit(
                prompt_ids,
                hoshino_core::GenerateOptions::greedy(max_tokens),
                cancel.clone(),
            )
            .map_err(|_| ApiError::busy())?;
        Ok((rx, cancel))
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", axum::routing::get(health))
        .route("/v1/models", axum::routing::get(models))
        .route("/generate", axum::routing::post(generate))
        .route("/v1/chat/completions", axum::routing::post(chat))
        .route("/v1/completions", axum::routing::post(completions))
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.ready.load(Ordering::Relaxed) {
        (
            StatusCode::OK,
            Json(json!({"status": "ok", "model": state.model_id})),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "loading", "model": state.model_id})),
        )
            .into_response()
    }
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "hoshino",
        }],
    }))
    .into_response()
}

// ---- native /generate ----

#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
}

async fn generate(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateRequest>,
) -> Result<Response, ApiError> {
    let ids = encode(&state, &req.prompt)?;
    let max_tokens = req.max_tokens.unwrap_or(64);
    let (rx, cancel) = state.start(ids, max_tokens)?;
    if req.stream {
        Ok(sse_response(native_stream(state, rx, cancel)))
    } else {
        let out = collect(&state, rx, max_tokens).await?;
        Ok(Json(json!({
            "text": out.text,
            "tokens": out.ids,
            "stop_reason": stop_reason_str(out.stop),
            "prompt_tokens": out.prompt_tokens,
            "gen_tokens": out.gen_tokens,
        }))
        .into_response())
    }
}

// ---- /v1/chat/completions ----

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    enable_thinking: Option<bool>,
}

async fn chat(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    if let Some(model) = &req.model {
        state.check_model(model)?;
    }
    let prompt = state
        .template
        .render(&req.messages, true, req.enable_thinking.unwrap_or(false))
        .map_err(|e| ApiError::invalid(e))?;
    let ids = encode(&state, &prompt)?;
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(256);
    let (rx, cancel) = state.start(ids, max_tokens)?;
    if req.stream {
        Ok(sse_response(chat_stream(state, rx, cancel)))
    } else {
        let out = collect(&state, rx, max_tokens).await?;
        Ok(Json(json!({
            "id": "chatcmpl-hoshino",
            "object": "chat.completion",
            "model": state.model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": out.text},
                "finish_reason": stop_reason_str(out.stop),
            }],
            "usage": usage(out.prompt_tokens, out.gen_tokens),
        }))
        .into_response())
    }
}

// ---- /v1/completions (with fill-in-the-middle) ----

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    suffix: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    if let Some(model) = &req.model {
        state.check_model(model)?;
    }
    let text = match req.suffix {
        Some(suffix) if !suffix.is_empty() => {
            let fim = state
                .fim
                .as_ref()
                .ok_or_else(|| ApiError::invalid("this model has no fill-in-the-middle tokens"))?;
            format!(
                "{}{}{}{}{}",
                fim.prefix, req.prompt, fim.suffix, suffix, fim.middle
            )
        }
        _ => req.prompt.clone(),
    };
    let ids = encode(&state, &text)?;
    let max_tokens = req.max_tokens.unwrap_or(64);
    let (rx, cancel) = state.start(ids, max_tokens)?;
    if req.stream {
        Ok(sse_response(chat_stream(state, rx, cancel)))
    } else {
        let out = collect(&state, rx, max_tokens).await?;
        Ok(Json(json!({
            "id": "cmpl-hoshino",
            "object": "text_completion",
            "model": state.model_id,
            "choices": [{
                "index": 0,
                "text": out.text,
                "finish_reason": stop_reason_str(out.stop),
            }],
            "usage": usage(out.prompt_tokens, out.gen_tokens),
        }))
        .into_response())
    }
}

// ---- shared plumbing ----

fn encode(state: &AppState, text: &str) -> Result<Vec<u32>, ApiError> {
    state.tokenizer.encode(text).map_err(ApiError::invalid)
}

fn stop_reason_str(stop: StopReason) -> &'static str {
    match stop {
        StopReason::Eos => "stop",
        StopReason::MaxTokens => "length",
        StopReason::Cancelled => "cancelled",
    }
}

fn usage(prompt_tokens: usize, gen_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": gen_tokens,
        "total_tokens": prompt_tokens + gen_tokens,
    })
}

struct Collected {
    ids: Vec<u32>,
    text: String,
    stop: StopReason,
    prompt_tokens: usize,
    gen_tokens: usize,
}

async fn collect(
    state: &AppState,
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    _max_tokens: usize,
) -> Result<Collected, ApiError> {
    let mut ids = Vec::new();
    let _ = state;
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(t) => ids.push(t),
            TokenEvent::Done {
                stop,
                prompt_tokens,
                gen_tokens,
            } => {
                let text = state.tokenizer.decode(&ids);
                return Ok(Collected {
                    ids,
                    text,
                    stop,
                    prompt_tokens,
                    gen_tokens,
                });
            }
            TokenEvent::Failed(e) => return Err(ApiError::internal(e)),
        }
    }
    Err(ApiError::internal("engine closed the stream"))
}

fn sse_response(
    stream: impl Stream<Item = Result<Event, axum::Error>> + Send + 'static,
) -> Response {
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Decode incrementally: each token adds to the accumulated ids and only the
/// new suffix is emitted, so a token boundary inside a multibyte character
/// never produces invalid UTF-8.
struct DeltaDecoder {
    ids: Vec<u32>,
    emitted: String,
}

impl DeltaDecoder {
    fn new() -> Self {
        Self {
            ids: Vec::new(),
            emitted: String::new(),
        }
    }

    fn push(&mut self, tokenizer: &PromptTokenizer, id: u32) -> String {
        self.ids.push(id);
        let text = tokenizer.decode(&self.ids);
        let delta = if text.len() > self.emitted.len() && text.starts_with(&self.emitted) {
            text[self.emitted.len()..].to_string()
        } else {
            String::new()
        };
        self.emitted = text;
        delta
    }
}

fn native_stream(
    state: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: Arc<AtomicBool>,
) -> impl Stream<Item = Result<Event, axum::Error>> + Send + 'static {
    futures_util::stream::unfold(
        (rx, state, cancel, false),
        |(mut rx, state, cancel, done)| async move {
            if done {
                return None;
            }
            let ev = rx.recv().await?;
            let (event, done) = match ev {
                TokenEvent::Token(t) => {
                    let text = state.tokenizer.decode(&[t]);
                    (
                        Event::default().data(json!({"token": t, "text": text}).to_string()),
                        false,
                    )
                }
                TokenEvent::Done {
                    stop,
                    prompt_tokens,
                    gen_tokens,
                } => (
                    Event::default().data(
                        json!({
                            "done": true,
                            "stop_reason": stop_reason_str(stop),
                            "prompt_tokens": prompt_tokens,
                            "gen_tokens": gen_tokens,
                        })
                        .to_string(),
                    ),
                    true,
                ),
                TokenEvent::Failed(e) => {
                    (Event::default().data(json!({"error": e}).to_string()), true)
                }
            };
            let _ = cancel.load(Ordering::Relaxed);
            Some((Ok(event), (rx, state, cancel, done)))
        },
    )
}

fn chat_stream(
    state: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: Arc<AtomicBool>,
) -> impl Stream<Item = Result<Event, axum::Error>> + Send + 'static {
    let decoder = DeltaDecoder::new();
    // (receiver, state, cancel, decoder, finished, done-sentinel-sent)
    futures_util::stream::unfold(
        (rx, state, cancel, decoder, false, false),
        |(mut rx, state, cancel, mut decoder, finished, sentinel)| async move {
            if sentinel {
                return None;
            }
            if finished {
                return Some((
                    Ok(Event::default().data("[DONE]")),
                    (rx, state, cancel, decoder, true, true),
                ));
            }
            let ev = rx.recv().await?;
            let _ = cancel.load(Ordering::Relaxed);
            match ev {
                TokenEvent::Token(t) => {
                    let delta = decoder.push(&state.tokenizer, t);
                    let event = Event::default().data(
                        json!({
                            "id": "chatcmpl-hoshino",
                            "object": "chat.completion.chunk",
                            "model": state.model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": delta},
                                "finish_reason": null,
                            }],
                        })
                        .to_string(),
                    );
                    Some((Ok(event), (rx, state, cancel, decoder, false, false)))
                }
                TokenEvent::Done { stop, .. } => {
                    let event = Event::default().data(
                        json!({
                            "id": "chatcmpl-hoshino",
                            "object": "chat.completion.chunk",
                            "model": state.model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": stop_reason_str(stop),
                            }],
                        })
                        .to_string(),
                    );
                    Some((Ok(event), (rx, state, cancel, decoder, true, false)))
                }
                TokenEvent::Failed(e) => Some((
                    Ok(Event::default().data(json!({"error": {"message": e}}).to_string())),
                    (rx, state, cancel, decoder, true, true),
                )),
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::engine::GenerationHandle;
    use axum::body::Body;
    use axum::http::Request;
    use hoshino_core::StopReason;
    use std::sync::atomic::AtomicBool;
    use tower::ServiceExt;

    const TINY_TOKENIZER: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "vocab": {"a": 0, "b": 1, "ab": 2, "<unk>": 3}, "merges": ["a b"]}
    }"#;

    struct FakeEngine;

    impl GenerationHandle for FakeEngine {
        fn submit(
            &self,
            _prompt_ids: Vec<u32>,
            _options: hoshino_core::GenerateOptions,
            _cancel: Arc<AtomicBool>,
        ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String> {
            let (tx, rx) = mpsc::unbounded_channel();
            let _ = tx.send(TokenEvent::Done {
                stop: StopReason::Eos,
                prompt_tokens: 1,
                gen_tokens: 1,
            });
            Ok(rx)
        }
    }

    fn test_state(ready: bool) -> Arc<AppState> {
        Arc::new(AppState {
            engine: Arc::new(FakeEngine),
            model_id: "test-model".into(),
            template: Arc::new(ChatTemplate::new("{{ messages|length }}".into()).unwrap()),
            // These router tests never reach the tokenizer (health, model
            // list, validation), but AppState needs one.
            tokenizer: Arc::new(PromptTokenizer::from_json(TINY_TOKENIZER).unwrap()),
            ctx: 128,
            ready: Arc::new(AtomicBool::new(ready)),
            fim: None,
        })
    }

    async fn call(app: axum::Router, uri: &str, method: &str, body: &str) -> Response {
        app.oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn health_tracks_readiness() {
        let state = test_state(false);
        let app = router(state.clone());
        assert_eq!(call(app.clone(), "/health", "GET", "").await.status(), 503);
        state.ready.store(true, Ordering::Relaxed);
        assert_eq!(call(app, "/health", "GET", "").await.status(), 200);
    }

    #[tokio::test]
    async fn models_lists_one_model() {
        let resp = call(router(test_state(true)), "/v1/models", "GET", "").await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["data"].as_array().unwrap().len(), 1);
        assert_eq!(v["data"][0]["id"], "test-model");
    }

    #[tokio::test]
    async fn validation_and_unknown_model() {
        let app = router(test_state(true));
        let bad = call(
            app.clone(),
            "/generate",
            "POST",
            r#"{"prompt":"hi","max_tokens":0}"#,
        )
        .await;
        assert_eq!(bad.status(), 400);
        let missing = call(
            app.clone(),
            "/v1/chat/completions",
            "POST",
            r#"{"model":"other","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(missing.status(), 404);
        let body = axum::body::to_bytes(missing.into_body(), 4096)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_not_found");
    }
}
