//! HTTP routes: the native `/generate`, OpenAI-compatible
//! `/v1/chat/completions` and legacy `/v1/completions` (with fill-in-the-middle), the
//! llama-server lane (`/completion`, `/props`, `/slots`), plus `/health` and `/v1/models`.
//!
//! Handlers translate a wire request into prompt ids, submit it to the
//! [`GenerationHandle`], and turn token ids back into text or SSE chunks.
//! Nothing here touches the GPU.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use futures_util::stream::{Stream, pending};
use hoshino_chat::ChatMessage;
use hoshino_core::StopReason;
use hoshino_text::PromptTokenizer;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::engine::{GenerationHandle, ModelTarget, Residency, TokenEvent};
use super::error::ApiError;
use super::llama;
use super::registry::{ModelContext, Registry};

pub struct AppState {
    pub engine: Arc<dyn GenerationHandle>,
    /// Every model the server can load: the HF cache plus the startup model.
    pub registry: Arc<Registry>,
    /// Opened metadata (tokenizer, template, FIM) per model id. The first
    /// request for a model reads its GGUF header; later ones reuse it.
    contexts: Mutex<HashMap<String, Arc<ModelContext>>>,
    /// The window a model may grow to: the `--context` flag, else its own.
    pub ctx: usize,
    /// What the engine currently holds on the device; `/slots` reads it.
    pub residency: Arc<Residency>,
    /// How many models the engine keeps resident; `/props` reports it as
    /// `total_slots` so a client can see the residency cap.
    pub slots: usize,
    pub ready: Arc<AtomicBool>,
    /// The model warmed at startup, and where a request that names none goes.
    pub default_model: String,
    /// The `--context` the server was given; zero means each model's own.
    pub configured_ctx: usize,
}

#[derive(Debug, Clone)]
pub struct FimMarkers {
    pub prefix: String,
    pub suffix: String,
    pub middle: String,
}

impl AppState {
    pub fn new(
        engine: Arc<dyn GenerationHandle>,
        registry: Arc<Registry>,
        ctx: usize,
        slots: usize,
        default_model: String,
        ready: Arc<AtomicBool>,
        residency: Arc<Residency>,
    ) -> Self {
        Self {
            engine,
            registry,
            contexts: Mutex::new(HashMap::new()),
            ctx,
            residency,
            slots,
            ready,
            default_model,
            configured_ctx: ctx,
        }
    }

    /// The model a request names, or the default one. Opening a model's
    /// metadata parses its GGUF header on a blocking thread; the engine swaps
    /// the resident weights when the job starts.
    pub async fn model(&self, requested: Option<&str>) -> Result<Arc<ModelContext>, ApiError> {
        let id = match requested {
            Some(m) if !m.is_empty() => m.to_string(),
            _ => {
                if self.default_model.is_empty() {
                    return Err(ApiError::invalid("no model specified"));
                }
                self.default_model.clone()
            }
        };
        if let Some(ctx) = self.contexts.lock().unwrap().get(&id) {
            return Ok(ctx.clone());
        }
        let registry = self.registry.clone();
        let want = id.clone();
        let entry = tokio::task::spawn_blocking(move || registry.lookup(&want))
            .await
            .map_err(|e| ApiError::internal(format!("model lookup failed: {e}")))?
            .ok_or_else(|| ApiError::unknown_model(&id))?;
        let configured = self.configured_ctx;
        let opened = tokio::task::spawn_blocking(move || ModelContext::open(&entry, configured))
            .await
            .map_err(|e| ApiError::internal(format!("model open failed: {e}")))?
            .map_err(ApiError::internal)?;
        let ctx = Arc::new(opened);
        self.contexts.lock().unwrap().insert(id, ctx.clone());
        Ok(ctx)
    }

    /// The window a model runs with right now, or the largest it would be
    /// opened at when it is not resident. Everything a client sees — `/props`,
    /// `/slots`, the default `n_predict` — comes from here, so a request is
    /// never sized against a training length the card cannot hold.
    pub fn window(&self, model: &ModelContext) -> usize {
        self.engine
            .window(&model.id)
            .unwrap_or_else(|| Residency::ceiling(model.ctx))
    }

    /// Validate and schedule one job, returning its token stream and the
    /// cancellation flag the caller must keep alive.
    pub(super) fn start(
        &self,
        model: &ModelContext,
        prompt_ids: Vec<u32>,
        options: hoshino_core::GenerateOptions,
        quiet: bool,
    ) -> Result<(mpsc::UnboundedReceiver<TokenEvent>, Arc<AtomicBool>), ApiError> {
        let max_tokens = options.max_tokens;
        let window = self.window(model);
        if prompt_ids.is_empty() {
            return Err(ApiError::invalid("prompt is empty"));
        }
        if max_tokens == 0 {
            return Err(ApiError::invalid("max_tokens must be at least 1"));
        }
        if prompt_ids.len() + max_tokens > window {
            return Err(ApiError::invalid(format!(
                "prompt ({} tokens) + max_tokens ({}) exceeds the window of {} tokens this card can hold for the model",
                prompt_ids.len(),
                max_tokens,
                window
            )));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let target = ModelTarget {
            id: model.id.clone(),
            path: model.path.clone(),
            ctx: model.ctx,
        };
        let rx = self
            .engine
            .submit(target, prompt_ids, options, cancel.clone(), quiet)
            .map_err(|_| ApiError::busy())?;
        Ok((rx, cancel))
    }
}

/// Sampling fields shared by the three generation routes. Omitted fields stay
/// at the greedy identity: temperature 0, not OpenAI's 1 or llama.cpp's 0.8.
///
/// `serde_json` reads integer JSON numbers into `f32` directly, so
/// SillyTavern's `temperature: 1` works without a custom deserializer.
#[derive(Deserialize, Default)]
struct SamplingFields {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    typical_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<i64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    logit_bias: Option<Value>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Deserialize, Default)]
struct ReasoningBody {
    #[serde(default)]
    effort: Option<String>,
}

/// Deserialize a JSON body, logging the raw bytes on failure so we can see
/// what clients like SillyTavern actually send when it doesn't match our
/// schema.
fn parse_body<T: serde::de::DeserializeOwned>(body: &Bytes, what: &str) -> Result<T, ApiError> {
    let mut de = serde_json::Deserializer::from_slice(body);
    serde_path_to_error::deserialize(&mut de).map_err(|e| {
        let path = e.path().to_string();
        let inner = e.into_inner();
        tracing::warn!(
            body = %String::from_utf8_lossy(body),
            path = %path,
            error = %inner,
            "failed to deserialize {what}"
        );
        ApiError::invalid(format!("invalid {what} body at `{path}`: {inner}"))
    })
}

/// Log the raw request body at debug level so client payloads (SillyTavern,
/// Open WebUI) can be captured and replayed for testing. Debug keeps request
/// dumps out of the wgpu trace flood. Call once per route after successful
/// deserialization.
fn trace_body(body: &Bytes, what: &str) {
    tracing::debug!(body = %String::from_utf8_lossy(body), "received {what}");
}

struct Prepared {
    options: hoshino_core::GenerateOptions,
    stops: Vec<String>,
    /// Split `<think>`…`</think>` out of the completion.
    thinking: bool,
}

/// OpenAI's pair: `logprobs` turns reporting on, `top_logprobs` says how many
/// alternatives per token. Both arrive as untyped JSON because clients send
/// `true`, `1` and `{}` for the flag. llama.cpp defaults the count to 20 and
/// caps it there, so an enabled request with no count still reports the ladder.
fn logprobs_top(wanted: Option<&Value>, count: Option<&Value>) -> usize {
    if !logprobs_enabled(wanted) {
        return 0;
    }
    count.and_then(Value::as_u64).unwrap_or(20).min(20) as usize
}

fn logprobs_enabled(wanted: Option<&Value>) -> bool {
    match wanted {
        Some(Value::Bool(b)) => *b,
        Some(v) => !v.is_null(),
        None => false,
    }
}

/// JSON has no infinities, so a token the model ruled out goes out as the
/// lowest f32 instead of `null`, matching llama.cpp's `logarithm`.
fn finite(p: f32) -> f32 {
    if p.is_finite() { p } else { f32::MIN }
}

/// The chat `logprobs` object: one entry per generated token with the
/// alternatives it beat. Chat uses a per-token array where completions use
/// parallel arrays, so a client reading either engine sees the same shape.
fn chat_logprobs_json(tokens: &[hoshino_core::Token], tokenizer: &PromptTokenizer) -> Value {
    let with_lp: Vec<_> = tokens
        .iter()
        .filter_map(|t| t.logprob.as_ref().map(|lp| (t.id, lp)))
        .collect();
    if with_lp.is_empty() {
        return Value::Null;
    }
    let entry = |tok: u32, lp: f32| {
        let text = tokenizer.decode(&[tok]);
        json!({
            "id": tok,
            "token": text,
            "bytes": text.as_bytes(),
            "logprob": finite(lp),
        })
    };
    let content: Vec<Value> = with_lp
        .into_iter()
        .map(|(id, lp)| {
            let mut item = entry(id, lp.logprob);
            let top: Vec<Value> = lp.top.iter().map(|&(t, p)| entry(t, p)).collect();
            item["top_logprobs"] = json!(top);
            item
        })
        .collect();
    json!({"content": content})
}

/// The completions `logprobs` object: parallel arrays over the generated
/// tokens, with the alternatives per position keyed by their decoded text.
/// `null` when the request did not ask, which is also what llama.cpp sends.
fn logprobs_json(tokens: &[hoshino_core::Token], tokenizer: &PromptTokenizer) -> Value {
    let with_lp: Vec<_> = tokens
        .iter()
        .filter_map(|t| t.logprob.as_ref().map(|lp| (t.id, lp)))
        .collect();
    if with_lp.is_empty() {
        return Value::Null;
    }
    let mut texts = Vec::with_capacity(with_lp.len());
    let mut probs = Vec::with_capacity(with_lp.len());
    let mut alts = Vec::with_capacity(with_lp.len());
    let mut offsets = Vec::with_capacity(with_lp.len());
    let mut cursor = 0usize;
    for (id, lp) in with_lp {
        let text = tokenizer.decode(&[id]);
        offsets.push(cursor);
        cursor += text.len();
        texts.push(Value::String(text));
        probs.push(json!(lp.logprob));
        let mut best = serde_json::Map::new();
        for (tok, p) in &lp.top {
            best.insert(tokenizer.decode(&[*tok]), json!(p));
        }
        alts.push(Value::Object(best));
    }
    json!({
        "tokens": texts,
        "token_logprobs": probs,
        "top_logprobs": alts,
        "text_offset": offsets,
    })
}

fn prepare(
    fields: &SamplingFields,
    max_tokens: usize,
    tokenizer: &PromptTokenizer,
    thinking: bool,
    budget: Option<u64>,
) -> Result<Prepared, ApiError> {
    let mut sample = hoshino_core::SampleParams::greedy();
    // An omitted seed draws a fresh one. `greedy()` carries a fixed seed so
    // unit tests replay; a request that did not ask for that should not.
    sample.seed = fields.seed;
    if let Some(t) = fields.temperature {
        if !t.is_finite() || t < 0.0 {
            return Err(ApiError::invalid("temperature must be >= 0"));
        }
        sample.temperature = t;
    }
    if let Some(p) = fields.top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ApiError::invalid("top_p must be in (0, 1]"));
        }
        sample.top_p = p;
    }
    if let Some(k) = fields.top_k {
        if k <= 0 {
            sample.top_k = 0;
        } else {
            sample.top_k = u32::try_from(k).map_err(|_| ApiError::invalid("top_k is too large"))?;
        }
    }
    if let Some(p) = fields.min_p {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ApiError::invalid("min_p must be in [0, 1]"));
        }
        sample.min_p = p;
    }
    if let Some(p) = fields.typical_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ApiError::invalid("typical_p must be in (0, 1]"));
        }
        sample.typical_p = p;
    }
    if let Some(p) = fields.repeat_penalty {
        if !p.is_finite() || p <= 0.0 {
            return Err(ApiError::invalid("repeat_penalty must be > 0"));
        }
        sample.repeat_penalty = p;
    }
    if let Some(p) = fields.presence_penalty {
        if !p.is_finite() {
            return Err(ApiError::invalid("presence_penalty must be finite"));
        }
        sample.presence_penalty = p;
    }
    if let Some(p) = fields.frequency_penalty {
        if !p.is_finite() {
            return Err(ApiError::invalid("frequency_penalty must be finite"));
        }
        sample.frequency_penalty = p;
    }
    if let Some(n) = fields.repeat_last_n {
        sample.repeat_last_n = i32::try_from(n).unwrap_or(i32::MAX);
    }
    if let Some(v) = &fields.logit_bias {
        sample.logit_bias = parse_logit_bias(v, tokenizer)?;
    }
    sample.ignore_eos = fields.ignore_eos.unwrap_or(false);
    let stops = parse_stops(fields.stop.as_ref())?;
    let (budget, think_end) = think_budget(tokenizer, thinking, budget)?;
    Ok(Prepared {
        options: hoshino_core::GenerateOptions {
            max_tokens,
            sample,
            reasoning_budget: budget,
            think_end,
            logprobs_top: 0,
            cache_boundary: 0,
            cancel: None,
        },
        stops,
        thinking,
    })
}

/// `none` closes the think span. The other OpenAI efforts open it. An explicit/// `enable_thinking` wins over either.
fn resolve_thinking(explicit: Option<bool>, effort: Option<&str>) -> Result<bool, ApiError> {
    if let Some(v) = explicit {
        return Ok(v);
    }
    match effort.map(|s| s.to_ascii_lowercase()).as_deref() {
        None => Ok(false),
        Some("none" | "off" | "false") => Ok(false),
        Some("minimal" | "low" | "medium" | "high") => Ok(true),
        Some(other) => Err(ApiError::invalid(format!(
            "unknown reasoning_effort `{other}`"
        ))),
    }
}

fn think_budget(
    tokenizer: &PromptTokenizer,
    thinking: bool,
    budget: Option<u64>,
) -> Result<(Option<usize>, Option<u32>), ApiError> {
    let Some(budget) = budget else {
        return Ok((None, None));
    };
    if !thinking {
        return Ok((None, None));
    }
    let budget =
        usize::try_from(budget).map_err(|_| ApiError::invalid("reasoning_budget is too large"))?;
    let ids = tokenizer
        .encode("</think>")
        .map_err(|e| ApiError::invalid(format!("cannot tokenize </think>: {e}")))?;
    let [id] = ids.as_slice() else {
        return Err(ApiError::invalid(
            "reasoning_budget needs </think> to be one token in this vocabulary",
        ));
    };
    Ok((Some(budget), Some(*id)))
}

fn parse_stops(value: Option<&Value>) -> Result<Vec<String>, ApiError> {
    let stops = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => {
            let mut stops = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(ApiError::invalid("stop entries must be strings"));
                };
                stops.push(s.to_string());
            }
            stops
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "stop must be a string or an array of strings",
            ));
        }
    };
    if stops.iter().any(|s| s.is_empty()) {
        return Err(ApiError::invalid("stop strings must not be empty"));
    }
    Ok(stops)
}

fn parse_logit_bias(
    value: &Value,
    tokenizer: &PromptTokenizer,
) -> Result<Vec<(u32, f32)>, ApiError> {
    let mut out = Vec::new();
    match value {
        Value::Null => {}
        Value::Object(map) => {
            for (key, bias) in map {
                let bias = bias_value(bias)?;
                for id in bias_tokens(key, tokenizer)? {
                    out.push((id, bias));
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                let Value::Array(pair) = item else {
                    return Err(ApiError::invalid("logit_bias pairs must be [token, bias]"));
                };
                if pair.len() != 2 {
                    return Err(ApiError::invalid("logit_bias pairs must be [token, bias]"));
                }
                let bias = bias_value(&pair[1])?;
                let ids = match &pair[0] {
                    Value::Number(n) => vec![number_token(n)?],
                    Value::String(s) => bias_tokens(s, tokenizer)?,
                    _ => {
                        return Err(ApiError::invalid(
                            "logit_bias token must be an id or a string",
                        ));
                    }
                };
                for id in ids {
                    out.push((id, bias));
                }
            }
        }
        _ => {
            return Err(ApiError::invalid(
                "logit_bias must be an object or an array of pairs",
            ));
        }
    }
    Ok(out)
}

fn bias_tokens(key: &str, tokenizer: &PromptTokenizer) -> Result<Vec<u32>, ApiError> {
    if let Ok(id) = key.parse::<u32>() {
        return Ok(vec![id]);
    }
    let ids = tokenizer
        .encode(key)
        .map_err(|e| ApiError::invalid(format!("logit_bias key `{key}`: {e}")))?;
    if ids.is_empty() {
        return Err(ApiError::invalid(format!(
            "logit_bias key `{key}` tokenizes to nothing"
        )));
    }
    Ok(ids)
}

fn number_token(n: &serde_json::Number) -> Result<u32, ApiError> {
    let Some(v) = n.as_u64() else {
        return Err(ApiError::invalid(
            "logit_bias token id must be a non-negative integer",
        ));
    };
    u32::try_from(v).map_err(|_| ApiError::invalid("logit_bias token id is too large"))
}

fn bias_value(value: &Value) -> Result<f32, ApiError> {
    match value {
        Value::Bool(false) => Ok(f32::NEG_INFINITY),
        Value::Number(n) => {
            let Some(v) = n.as_f64() else {
                return Err(ApiError::invalid("logit_bias must be a finite number"));
            };
            if !v.is_finite() {
                return Err(ApiError::invalid("logit_bias must be a finite number"));
            }
            Ok(v as f32)
        }
        _ => Err(ApiError::invalid(
            "logit_bias must be a number, or false to ban the token",
        )),
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", axum::routing::get(health))
        .route("/v1/models", axum::routing::get(models))
        .route("/generate", axum::routing::post(generate))
        .route("/v1/chat/completions", axum::routing::post(chat))
        .route("/v1/completions", axum::routing::post(completions))
        .route("/completion", axum::routing::post(completion))
        .route("/props", axum::routing::get(props).post(props))
        .route("/slots", axum::routing::get(slots))
        .route("/tokenize", axum::routing::post(tokenize))
        .route("/detokenize", axum::routing::post(detokenize))
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.ready.load(Ordering::Relaxed) {
        (
            StatusCode::OK,
            Json(json!({"status": "ok", "model": state.default_model})),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "loading", "model": state.default_model})),
        )
            .into_response()
    }
}

/// Every model the server can load, rescanned on request so a model pulled into
/// the cache while the server runs is listed without a restart.
async fn models(State(state): State<Arc<AppState>>) -> Response {
    let registry = state.registry.clone();
    let listed = tokio::task::spawn_blocking(move || registry.list())
        .await
        .unwrap_or_default();
    let data: Vec<Value> = listed
        .into_iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": 0,
                "owned_by": m.repo,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

// ---- native /generate ----

#[derive(Deserialize)]
struct GenerateRequest {
    /// Model id; omitted means the default.
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(flatten)]
    sampling: SamplingFields,
}

async fn generate(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let req: GenerateRequest = parse_body(&body, "generate request")?;
    trace_body(&body, "generate request");
    let model = state.model(req.model.as_deref()).await?;
    let ids = encode(&model, &req.prompt)?;
    let max_tokens = req.max_tokens.unwrap_or(64);
    let prepared = prepare(&req.sampling, max_tokens, &model.tokenizer, false, None)?;
    let (rx, cancel) = state.start(&model, ids, prepared.options, false)?;
    if req.stream {
        Ok(sse_response(
            cancel.clone(),
            native_stream(model, rx, cancel, prepared.stops),
        ))
    } else {
        let parser = hoshino_chat::parser::plain(prepared.stops.clone());
        let guard = CancelGuard::new(cancel.clone());
        let out = collect(&model, rx, &cancel, &prepared.stops, parser, false).await?;
        guard.disarm();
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
    /// OpenAI. `none` closes thinking; `minimal`/`low`/`medium`/`high` open it.
    #[serde(default)]
    reasoning_effort: Option<String>,
    /// OpenRouter's `{ "effort": "low" }`.
    #[serde(default)]
    reasoning: Option<ReasoningBody>,
    #[serde(default)]
    reasoning_budget: Option<u64>,
    #[serde(default)]
    thinking_budget: Option<u64>,
    /// OpenAI tool definitions; the model's own chat template renders them.
    #[serde(default)]
    tools: Option<Vec<Value>>,
    /// OpenAI `logprobs`: report the chosen token's log probability and the
    /// alternatives. Refused together with tools while streaming, as
    /// llama.cpp does, because tool deltas are not per-token.
    #[serde(default)]
    logprobs: Option<Value>,
    /// OpenAI `top_logprobs`: how many alternatives per token. Requires
    /// `logprobs`, matching llama.cpp's validation.
    #[serde(default)]
    top_logprobs: Option<Value>,
    #[serde(flatten)]
    sampling: SamplingFields,
}

async fn chat(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let req: ChatRequest = parse_body(&body, "chat request")?;
    trace_body(&body, "chat request");
    if req.top_logprobs.as_ref().is_some_and(|v| !v.is_null())
        && !logprobs_enabled(req.logprobs.as_ref())
    {
        return Err(ApiError::invalid(
            "top_logprobs requires logprobs to be set to true",
        ));
    }
    if logprobs_enabled(req.logprobs.as_ref())
        && req.stream
        && req.tools.as_ref().is_some_and(|t| !t.is_empty())
    {
        return Err(ApiError::invalid(
            "logprobs is not supported with tools + stream",
        ));
    }
    let model = state.model(req.model.as_deref()).await?;
    let effort = req
        .reasoning_effort
        .clone()
        .or_else(|| req.reasoning.as_ref().and_then(|r| r.effort.clone()));
    let thinking = resolve_thinking(req.enable_thinking, effort.as_deref())?;
    let prompt = model
        .template
        .render_tools(
            &req.messages,
            true,
            thinking,
            effort.as_deref(),
            &model.tokenizer.bos_token(),
            &model.tokenizer.eos_token(),
            req.tools.as_deref().unwrap_or(&[]),
        )
        .map_err(ApiError::invalid)?;
    let ids = encode(&model, &prompt)?;
    let marker = cache_boundary(
        &model,
        &req.messages,
        thinking,
        effort.as_deref(),
        req.tools.as_deref().unwrap_or(&[]),
        &ids,
    )?;
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(256);
    let budget = req.reasoning_budget.or(req.thinking_budget);
    let prepared = prepare(
        &req.sampling,
        max_tokens,
        &model.tokenizer,
        thinking,
        budget,
    )?;
    let mut prepared = prepared;
    prepared.options.logprobs_top = logprobs_top(req.logprobs.as_ref(), req.top_logprobs.as_ref());
    prepared.options.cache_boundary = marker;
    // Chat turns always stop at the template's end-of-turn marker and the
    // model's eos token, even when the client did not send `stop`.
    let mut stops = prepared.stops.clone();
    for s in [model.eos_token.as_str(), "<|im_end|>", "<|eot_id|>", "</s>"] {
        if !s.is_empty() && !stops.iter().any(|x| x == s) {
            stops.push(s.to_string());
        }
    }
    let (rx, cancel) = state.start(&model, ids, prepared.options, false)?;
    if req.stream {
        let parser = hoshino_chat::parser::for_model(
            &model.family,
            stops.clone(),
            prepared.thinking,
            hoshino_chat::parser::prompt_opens_thinking(&prompt),
        );
        Ok(sse_response(
            cancel.clone(),
            chat_stream(model, rx, cancel, stops, parser),
        ))
    } else {
        let parser = hoshino_chat::parser::for_model(
            &model.family,
            stops.clone(),
            prepared.thinking,
            hoshino_chat::parser::prompt_opens_thinking(&prompt),
        );
        let guard = CancelGuard::new(cancel.clone());
        let out = collect(&model, rx, &cancel, &stops, parser, prepared.thinking).await?;
        guard.disarm();
        let finish = if out.tool_calls.is_empty() {
            stop_reason_str(out.stop)
        } else {
            "tool_calls"
        };
        Ok(Json(json!({
            "id": "chatcmpl-hoshino",
            "object": "chat.completion",
            "model": model.id,
            "choices": [{
                "index": 0,
                "message": assistant_message(&out),
                "logprobs": chat_logprobs_json(&out.report.tokens, &model.tokenizer),
                "finish_reason": finish,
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
    #[serde(default)]
    echo: bool,
    /// OpenAI `logprobs`: include log probabilities. Accepted but not yet
    /// computed by the backend; returned as `null`.
    #[serde(default)]
    logprobs: Option<serde_json::Value>,
    /// OpenAI `top_logprobs`: how many alternatives per token. Accepted but
    /// not yet computed; returned as `null`.
    #[serde(default)]
    top_logprobs: Option<serde_json::Value>,
    /// OpenAI `n`: how many completions. Only `1` is supported (matching
    /// llama.cpp / infr behavior).
    #[serde(default)]
    n: Option<u64>,
    /// llama.cpp/vLLM extension. Only `best_of = 1` is supported (matching
    /// llama.cpp / infr behavior).
    #[serde(default)]
    best_of: Option<u64>,
    /// OpenAI `stream_options`; only `include_usage` is read.
    #[serde(default)]
    stream_options: Option<serde_json::Value>,
    #[serde(flatten)]
    sampling: SamplingFields,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let req: CompletionRequest = parse_body(&body, "completions request")?;
    trace_body(&body, "completions request");
    // llama.cpp / infr reject n > 1 and best_of > 1; match that here.
    if req.n.unwrap_or(1) > 1 {
        return Err(ApiError::invalid("n must be 1"));
    }
    if req.best_of.unwrap_or(1) > 1 {
        return Err(ApiError::invalid("best_of must be 1"));
    }
    let model = state.model(req.model.as_deref()).await?;
    let text = match &req.suffix {
        Some(suffix) if !suffix.is_empty() => {
            let fim = model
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
    let ids = encode(&model, &text)?;
    let max_tokens = req.max_tokens.unwrap_or(64);
    let mut prepared = prepare(&req.sampling, max_tokens, &model.tokenizer, false, None)?;
    prepared.options.logprobs_top = logprobs_top(req.logprobs.as_ref(), req.top_logprobs.as_ref());
    // Completions always stop at the model's eos token even when the client
    // did not send `stop`, matching llama.cpp / infr behavior.
    let mut stops = prepared.stops.clone();
    let eos = model.eos_token.as_str();
    if !eos.is_empty() && !stops.iter().any(|x| x == eos) {
        stops.push(eos.to_string());
    }
    let (rx, cancel) = state.start(&model, ids, prepared.options, false)?;
    if req.stream {
        let created = now_seconds();
        let id = format!("cmpl-{created}");
        let parser = hoshino_chat::parser::plain(stops.clone());
        Ok(sse_response(
            cancel.clone(),
            text_stream(model, rx, cancel, stops, parser, id, created),
        ))
    } else {
        let parser = hoshino_chat::parser::plain(stops.clone());
        let guard = CancelGuard::new(cancel.clone());
        let out = collect(&model, rx, &cancel, &stops, parser, false).await?;
        guard.disarm();
        let created = now_seconds();
        let text_out = if req.echo {
            format!("{}{}", text, out.text)
        } else {
            out.text
        };
        Ok(Json(json!({
            "id": format!("cmpl-{created}"),
            "object": "text_completion",
            "created": created,
            "model": model.id,
            "choices": [{
                "index": 0,
                "text": text_out,
                "logprobs": logprobs_json(&out.report.tokens, &model.tokenizer),
                "finish_reason": stop_reason_str(out.stop),
            }],
            "usage": usage(out.prompt_tokens, out.gen_tokens),
        }))
        .into_response())
    }
}

// ---- llama-server lane: /completion, /props, /slots ----
//
// A SillyTavern connection with the llama.cpp backend posts here and reads
// these objects, so the shapes are llama's rather than OpenAI's.

/// `POST /completion`. Unknown fields are dropped, the way llama drops them,
/// because a client sends its whole sampler set whether or not the server
/// implements it.
#[derive(Deserialize)]
struct LlamaCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    /// A string, an array of token ids, or an array of strings; llama takes
    /// all three.
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(
        default,
        alias = "max_tokens",
        alias = "max_completion_tokens",
        alias = "max_new_tokens"
    )]
    n_predict: Option<i64>,
    #[serde(default, alias = "logprobs")]
    n_probs: Option<i64>,
    #[serde(default, alias = "n")]
    n_cmpl: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    return_tokens: Option<bool>,
    /// llama spells "draw a fresh seed" as `-1`, which the `u64` in
    /// `SamplingFields` would refuse, so it is read here instead of there.
    #[serde(default)]
    seed: Option<i64>,
    #[serde(flatten)]
    sampling: SamplingFields,
}

async fn completion(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let req: LlamaCompletionRequest = parse_body(&body, "completion request")?;
    trace_body(&body, "completion request");
    if req.n_cmpl.unwrap_or(1) > 1 {
        return Err(ApiError::invalid("n must be 1"));
    }
    let model = state.model(req.model.as_deref()).await?;
    let (ids, prompt_text) = llama_prompt(&model, req.prompt.as_ref())?;
    let max_tokens = llama_max_tokens(
        req.n_predict,
        state.window(&model).saturating_sub(ids.len()),
    );
    let mut sampling = req.sampling;
    if let Some(seed) = req.seed {
        sampling.seed = (seed >= 0).then_some(seed as u64);
    }
    let n_probs = req.n_probs.unwrap_or(0).clamp(0, 64) as usize;
    let settings = |prepared: &Prepared| {
        llama::generation_settings(
            &prepared.options.sample,
            max_tokens,
            &prepared.stops,
            n_probs,
            req.stream,
        )
    };
    // `n_predict: 0` means "evaluate the prompt, sample nothing". Nothing ran,
    // so there is no report, but the client still expects a full object.
    if max_tokens == 0 {
        let prepared = prepare(&sampling, 1, &model.tokenizer, false, None)?;
        let out = llama::Final {
            model: model.id.clone(),
            content: String::new(),
            prompt: prompt_text,
            tokens: Vec::new(),
            prompt_tokens: ids.len(),
            predicted: 0,
            stop_type: "limit".into(),
            stopping_word: String::new(),
            generation_settings: settings(&prepared),
            timings: llama::timings(&hoshino_core::GenReport::new(ids.len())),
            completion_probabilities: Value::Null,
            has_new_line: false,
        };
        return Ok(Json(out.json()).into_response());
    }
    let mut prepared = prepare(&sampling, max_tokens, &model.tokenizer, false, None)?;
    prepared.options.logprobs_top = n_probs;
    let stops = prepared.stops.clone();
    let settings = settings(&prepared);
    let (rx, cancel) = state.start(&model, ids.clone(), prepared.options, false)?;
    if req.stream {
        Ok(sse_response(
            cancel.clone(),
            llama_stream(
                model,
                rx,
                cancel,
                stops,
                settings,
                prompt_text,
                ids.len(),
                req.return_tokens.unwrap_or(false),
            ),
        ))
    } else {
        let parser = hoshino_chat::parser::plain(stops.clone());
        let guard = CancelGuard::new(cancel.clone());
        let out = collect(&model, rx, &cancel, &stops, parser, false).await?;
        guard.disarm();
        let tokens = if req.return_tokens.unwrap_or(false) {
            out.ids.clone()
        } else {
            Vec::new()
        };
        let content = cut_at_stop(&out.text, &stops);
        let out = llama::Final {
            model: model.id.clone(),
            content: content.to_string(),
            prompt: prompt_text,
            tokens,
            prompt_tokens: out.prompt_tokens,
            predicted: out.gen_tokens,
            stop_type: llama::stop_type(out.stop, &out.stopping_word).to_string(),
            stopping_word: out.stopping_word.clone(),
            generation_settings: settings,
            timings: llama::timings(&out.report),
            completion_probabilities: llama::completion_probabilities(
                &out.report.tokens,
                &model.tokenizer,
            ),
            has_new_line: content.contains('\n'),
        };
        Ok(Json(out.json()).into_response())
    }
}

/// The prompt ids and the text they came from. llama accepts text, ids, or a
/// list of pieces, and echoes the text it evaluated.
fn llama_prompt(
    model: &ModelContext,
    prompt: Option<&Value>,
) -> Result<(Vec<u32>, String), ApiError> {
    match prompt {
        Some(Value::String(s)) => Ok((encode(model, s)?, s.clone())),
        Some(Value::Array(items)) if items.iter().all(Value::is_string) => {
            let text: String = items.iter().filter_map(Value::as_str).collect();
            Ok((encode(model, &text)?, text))
        }
        Some(Value::Array(items)) if items.iter().all(Value::is_number) => {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                let n = item
                    .as_number()
                    .ok_or_else(|| ApiError::invalid("prompt token ids must be integers"))?;
                ids.push(number_token(n)?);
            }
            let text = model.tokenizer.decode(&ids);
            Ok((ids, text))
        }
        Some(_) => Err(ApiError::invalid(
            "prompt must be a string, a list of strings, or a list of token ids",
        )),
        None => Err(ApiError::invalid("prompt is required")),
    }
}

/// llama's `n_predict`: `-1` (or absent) runs to the end of the context, `0`
/// evaluates the prompt only, anything else is a hard cap. A cap past the
/// context is clamped, so the run ends on `limit` rather than being refused.
fn llama_max_tokens(n_predict: Option<i64>, room: usize) -> usize {
    match n_predict.unwrap_or(-1) {
        0 => 0,
        n if n < 0 => room.max(1),
        n => (n as usize).min(room.max(1)),
    }
}

/// The text before the first stop string, which llama excludes from `content`.
fn cut_at_stop<'a>(text: &'a str, stops: &[String]) -> &'a str {
    match earliest_stop(text, stops) {
        Some(at) => &text[..at],
        None => text,
    }
}

#[derive(Deserialize, Default)]
struct NamedModel {
    #[serde(default)]
    model: Option<String>,
}

/// `GET /props` and `POST /props`. A client reads the chat template here
/// before it can format a conversation; the model may arrive as `?model=` or
/// in the POST body.
async fn props(
    State(state): State<Arc<AppState>>,
    Query(query): Query<NamedModel>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let posted = serde_json::from_slice::<NamedModel>(&body)
        .ok()
        .and_then(|n| n.model);
    let model = state.model(query.model.or(posted).as_deref()).await?;
    // Report the window the model actually runs with once it is resident; a
    // model that has not loaded yet reports the ceiling the engine would try,
    // never the training length it declares.
    let ctx = state.window(&model);
    Ok(Json(llama::props(&model, ctx, state.slots)).into_response())
}

/// `GET /slots`: the models the engine holds, which is what a slot means here.
/// Before the first request nothing is loaded, so the default model is shown
/// with the window it would open at and no work in flight.
async fn slots(State(state): State<Arc<AppState>>) -> Result<Response, ApiError> {
    let resident = state.residency.list();
    if resident.is_empty() {
        let model = state.model(None).await?;
        let ctx = state.window(&model);
        return Ok(Json(json!([llama::resident(0, &model.id, ctx, false)])).into_response());
    }
    let slots: Vec<Value> = resident
        .into_iter()
        .enumerate()
        .map(|(i, r)| llama::resident(i, &r.id, r.ctx, r.busy))
        .collect();
    Ok(Json(json!(slots)).into_response())
}

// ---- /tokenize, /detokenize (llama-server compatible) ----

#[derive(Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    content: String,
}

#[derive(Deserialize)]
struct DetokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    tokens: Vec<u32>,
}

/// Token ids for a string, using the same encoding the generation path uses,
/// so a parity test can compare prompts against another engine's tokenizer.
async fn tokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let req: TokenizeRequest = parse_body(&body, "tokenize request")?;
    let model = state.model(req.model.as_deref()).await?;
    let ids = encode(&model, &req.content)?;
    Ok(Json(json!({ "tokens": ids, "count": ids.len() })).into_response())
}

async fn detokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let req: DetokenizeRequest = parse_body(&body, "detokenize request")?;
    let model = state.model(req.model.as_deref()).await?;
    let content = model.tokenizer.decode(&req.tokens);
    Ok(Json(json!({ "content": content })).into_response())
}

// ---- shared plumbing ----

fn encode(model: &ModelContext, text: &str) -> Result<Vec<u32>, ApiError> {
    model.tokenizer.encode(text).map_err(ApiError::invalid)
}

/// Index of the boundary a chat turn's next prompt will re-send: the longest
/// common prefix of the prompt rendered with and without the template's
/// generation prompt.
///
/// A client re-sends its messages, never the generation prompt, so the next
/// turn's prompt ends where this one's messages ended. Caching a snapshot at
/// that index is the only way a warm turn can continue, because a recurrent
/// state cannot be rewound.
fn cache_boundary(
    model: &ModelContext,
    messages: &[ChatMessage],
    thinking: bool,
    effort: Option<&str>,
    tools: &[Value],
    full: &[u32],
) -> Result<usize, ApiError> {
    let bare = model
        .template
        .render_tools(
            messages,
            false,
            thinking,
            effort,
            &model.tokenizer.bos_token(),
            &model.tokenizer.eos_token(),
            tools,
        )
        .map_err(ApiError::invalid)?;
    let head = encode(model, &bare)?;
    Ok(head.iter().zip(full).take_while(|(a, b)| a == b).count())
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

/// Unix seconds, matching the OpenAI `created` field convention llama.cpp /
/// infr report. Falls back to 0 if the clock is not available.
fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

struct Collected {
    ids: Vec<u32>,
    text: String,
    reasoning: Option<String>,
    tool_calls: Vec<(String, String)>,
    stop: StopReason,
    /// The antiprompt that ended the run, empty when none matched.
    stopping_word: String,
    prompt_tokens: usize,
    gen_tokens: usize,
    /// The engine's own report, which carries the timings and the per-token
    /// probabilities an emitted token may have.
    report: hoshino_core::GenReport,
}

fn assistant_message(out: &Collected) -> Value {
    let mut msg = json!({"role": "assistant", "content": out.text});
    if let Some(reasoning) = &out.reasoning {
        msg["reasoning_content"] = json!(reasoning);
    }
    if !out.tool_calls.is_empty() {
        let calls: Vec<Value> = out
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, (name, arguments))| {
                json!({
                    "id": format!("call_{i}"),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                })
            })
            .collect();
        msg["tool_calls"] = json!(calls);
    }
    msg
}

async fn collect(
    model: &ModelContext,
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: &AtomicBool,
    stops: &[String],
    mut parser: Box<dyn hoshino_chat::ResponseParser>,
    thinking: bool,
) -> Result<Collected, ApiError> {
    let mut ids = Vec::new();
    let mut closed = false;
    let mut stopping_word = String::new();
    let mut ignore = |_: hoshino_chat::Delta| {};
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(t) => {
                if closed {
                    continue;
                }
                ids.push(t);
                let raw = model.tokenizer.decode(&ids);
                let piece = hoshino_chat::decoded_suffix(parser.raw(), &raw, false);
                if !piece.is_empty() {
                    parser.push(piece, &mut ignore);
                }
                if let Some(word) = stops
                    .iter()
                    .find(|s| !s.is_empty() && parser.raw().contains(s.as_str()))
                {
                    closed = true;
                    stopping_word = word.clone();
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            TokenEvent::Done(rep) => {
                let raw = model.tokenizer.decode(&ids);
                let piece = hoshino_chat::decoded_suffix(parser.raw(), &raw, true);
                if !piece.is_empty() {
                    parser.push(piece, &mut ignore);
                }
                parser.finish(&mut ignore);
                let stop = if closed {
                    StopReason::Eos
                } else {
                    rep.stop_reason
                };
                let out = parser.output();
                let reasoning = thinking.then(|| out.reasoning.clone());
                return Ok(Collected {
                    gen_tokens: ids.len(),
                    ids,
                    text: out.content.clone(),
                    reasoning,
                    tool_calls: out.tool_calls.clone(),
                    stop,
                    stopping_word,
                    prompt_tokens: rep.prompt_tokens,
                    report: rep,
                });
            }
            TokenEvent::Failed(e) => return Err(ApiError::internal(e)),
        }
    }
    Err(ApiError::internal("engine closed the stream"))
}

struct Visible {
    reasoning: String,
    content: String,
    stop: bool,
}

/// The part of `raw` that is safe to show. A stop match ends the text before
/// the match. Until a stop or `</think>` is complete, a suffix that is still a
/// prefix of one is held back so it is not emitted and then retracted.
fn visible_parts(raw: &str, stops: &[String], thinking: bool) -> Visible {
    let (safe, stop) = if let Some(at) = earliest_stop(raw, stops) {
        (&raw[..at], true)
    } else {
        let hold = suffix_prefix(raw, stops);
        (&raw[..raw.len() - hold], false)
    };
    if !thinking {
        return Visible {
            reasoning: String::new(),
            content: safe.to_string(),
            stop,
        };
    }
    const END: &str = "</think>";
    if let Some(i) = safe.find(END) {
        let content = safe[i + END.len()..].trim_start_matches('\n').to_string();
        return Visible {
            reasoning: strip_open(&safe[..i]).to_string(),
            content,
            stop,
        };
    }
    let hold = suffix_prefix(safe, &["</think>", "<think>"]);
    let shown = &safe[..safe.len() - hold];
    Visible {
        reasoning: strip_open(shown).to_string(),
        content: String::new(),
        stop,
    }
}

fn strip_open(text: &str) -> &str {
    text.strip_prefix("<think>\n")
        .or_else(|| text.strip_prefix("<think>"))
        .unwrap_or(text)
}

fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s)).min()
}

/// Longest suffix of `text` that is a strict prefix of some needle.
fn suffix_prefix(text: &str, needles: &[impl AsRef<str>]) -> usize {
    let mut best = 0usize;
    for needle in needles {
        let needle = needle.as_ref();
        if needle.is_empty() {
            continue;
        }
        let max = needle.len().saturating_sub(1).min(text.len());
        for len in (1..=max).rev() {
            let start = text.len() - len;
            if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
                best = best.max(len);
                break;
            }
        }
    }
    best
}

fn suffix_delta(prev: &str, next: &str) -> String {
    if let Some(stripped) = next.strip_prefix(prev) {
        stripped.to_string()
    } else {
        String::new()
    }
}

/// Holds a cancellation flag; sets it to true on drop so an in-flight request
/// is cancelled when the handler future is abandoned (client disconnect).
/// Call `disarm()` when the request completes normally so the flag is not set.
struct CancelGuard {
    cancel: Arc<AtomicBool>,
    armed: bool,
}

impl CancelGuard {
    fn new(cancel: Arc<AtomicBool>) -> Self {
        Self {
            cancel,
            armed: true,
        }
    }

    fn disarm(mut self) {
        self.armed = false;
        drop(self);
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Wraps a response stream so that when it is dropped (client disconnected or
/// stream done), the engine's cancellation flag is set, stopping generation.
/// Setting the flag after a stream has already finished is harmless.
struct Cancellable<S> {
    stream: S,
    cancel: Arc<AtomicBool>,
}

impl<S: Stream> Stream for Cancellable<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Safety: we only poll the inner stream in place; we never move it out.
        let stream = unsafe { self.map_unchecked_mut(|s| &mut s.stream) };
        stream.poll_next(cx)
    }
}

impl<S> Drop for Cancellable<S> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn sse_response(
    cancel: Arc<AtomicBool>,
    stream: impl Stream<Item = Result<Event, axum::Error>> + Send + 'static,
) -> Response {
    Sse::new(Cancellable { stream, cancel })
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn native_stream(
    model: Arc<ModelContext>,
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: Arc<AtomicBool>,
    stops: Vec<String>,
) -> impl Stream<Item = Result<Event, axum::Error>> + Send + 'static {
    futures_util::stream::unfold(
        (rx, model, cancel, stops, Vec::<u32>::new(), false, false),
        |(mut rx, model, cancel, stops, mut ids, mut closed, done)| async move {
            if done {
                return None;
            }
            let ev = loop {
                let ev = rx.recv().await?;
                if matches!(ev, TokenEvent::Token(_)) && closed {
                    continue;
                }
                break ev;
            };
            let (event, done) = match ev {
                TokenEvent::Token(t) => {
                    ids.push(t);
                    let raw = model.tokenizer.decode(&ids);
                    let parts = visible_parts(&raw, &stops, false);
                    closed = parts.stop;
                    if closed {
                        cancel.store(true, Ordering::Relaxed);
                    }
                    let text = model.tokenizer.decode(&[t]);
                    (
                        Event::default().data(json!({"token": t, "text": text}).to_string()),
                        false,
                    )
                }
                TokenEvent::Done(rep) => {
                    let stop = if closed {
                        StopReason::Eos
                    } else {
                        rep.stop_reason
                    };
                    (
                        Event::default().data(
                            json!({
                                "done": true,
                                "stop_reason": stop_reason_str(stop),
                                "prompt_tokens": rep.prompt_tokens,
                                "gen_tokens": rep.gen_tokens(),
                            })
                            .to_string(),
                        ),
                        true,
                    )
                }
                TokenEvent::Failed(e) => {
                    (Event::default().data(json!({"error": e}).to_string()), true)
                }
            };
            Some((Ok(event), (rx, model, cancel, stops, ids, closed, done)))
        },
    )
}

fn chat_delta(kind: &str, text: &str) -> Value {
    json!({ kind: text })
}

fn chat_stream(
    model: Arc<ModelContext>,
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: Arc<AtomicBool>,
    stops: Vec<String>,
    mut parser: Box<dyn hoshino_chat::ResponseParser>,
) -> impl Stream<Item = Result<Event, axum::Error>> + Send + 'static {
    let pending = std::collections::VecDeque::<Event>::new();
    futures_util::stream::unfold(
        (
            rx,
            model,
            cancel,
            stops,
            Vec::<u32>::new(),
            parser,
            String::new(),
            String::new(),
            false,
            false,
            false,
            pending,
        ),
        |(
            mut rx,
            model,
            cancel,
            stops,
            mut ids,
            mut parser,
            mut sent_reasoning,
            mut sent_content,
            mut closed,
            mut finished,
            sentinel,
            mut pending,
        )| async move {
            loop {
                if let Some(event) = pending.pop_front() {
                    return Some((
                        Ok(event),
                        (
                            rx,
                            model,
                            cancel,
                            stops,
                            ids,
                            parser,
                            sent_reasoning,
                            sent_content,
                            closed,
                            finished,
                            sentinel,
                            pending,
                        ),
                    ));
                }
                if sentinel {
                    return None;
                }
                if finished {
                    return Some((
                        Ok(Event::default().data("[DONE]")),
                        (
                            rx,
                            model,
                            cancel,
                            stops,
                            ids,
                            parser,
                            sent_reasoning,
                            sent_content,
                            closed,
                            true,
                            true,
                            pending,
                        ),
                    ));
                }
                let ev = rx.recv().await?;
                match ev {
                    TokenEvent::Token(t) if closed => {
                        let _ = t;
                    }
                    TokenEvent::Token(t) => {
                        ids.push(t);
                        let raw = model.tokenizer.decode(&ids);
                        let stable = raw.trim_end_matches('\u{FFFD}');
                        let piece = hoshino_chat::decoded_suffix(parser.raw(), stable, false);
                        if !piece.is_empty() {
                            parser.push(piece, &mut |_| {});
                        }
                        let out = parser.output();
                        let new_r = out.reasoning.clone();
                        let new_c = out.content.clone();
                        if stops
                            .iter()
                            .any(|s| !s.is_empty() && raw.contains(s.as_str()))
                        {
                            closed = true;
                            cancel.store(true, Ordering::Relaxed);
                        }
                        let reasoning = suffix_delta(&sent_reasoning, &new_r);
                        let content = suffix_delta(&sent_content, &new_c);
                        sent_reasoning = new_r;
                        sent_content = new_c;
                        if !reasoning.is_empty() {
                            pending.push_back(chat_event(
                                &model.id,
                                &chat_delta("reasoning_content", &reasoning),
                                None,
                                Value::Null,
                            ));
                        }
                        if !content.is_empty() {
                            pending.push_back(chat_event(
                                &model.id,
                                &chat_delta("content", &content),
                                None,
                                Value::Null,
                            ));
                        }
                    }
                    TokenEvent::Done(rep) => {
                        let stop = if closed {
                            StopReason::Eos
                        } else {
                            rep.stop_reason
                        };
                        let raw = model.tokenizer.decode(&ids);
                        let piece = hoshino_chat::decoded_suffix(parser.raw(), &raw, true);
                        if !piece.is_empty() {
                            parser.push(piece, &mut |_| {});
                        }
                        parser.finish(&mut |_| {});
                        for (i, (name, arguments)) in parser.output().tool_calls.iter().enumerate()
                        {
                            pending.push_back(chat_event(
                                &model.id,
                                &json!({"tool_calls": [{
                                    "index": i,
                                    "id": format!("call_{i}"),
                                    "type": "function",
                                    "function": {"name": name, "arguments": arguments},
                                }]}),
                                None,
                                Value::Null,
                            ));
                        }
                        // The per-token ladder goes on the closing chunk, the way
                        // llama.cpp attaches it to the last delta of a batch.
                        pending.push_back(chat_event(
                            &model.id,
                            &json!({}),
                            Some(stop_reason_str(stop)),
                            chat_logprobs_json(&rep.tokens, &model.tokenizer),
                        ));
                        finished = true;
                    }
                    TokenEvent::Failed(e) => {
                        return Some((
                            Ok(Event::default().data(json!({"error": {"message": e}}).to_string())),
                            (
                                rx,
                                model,
                                cancel,
                                stops,
                                ids,
                                parser,
                                sent_reasoning,
                                sent_content,
                                closed,
                                true,
                                true,
                                pending,
                            ),
                        ));
                    }
                }
            }
        },
    )
}

fn text_stream(
    model: Arc<ModelContext>,
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: Arc<AtomicBool>,
    stops: Vec<String>,
    mut parser: Box<dyn hoshino_chat::ResponseParser>,
    id: String,
    created: u64,
) -> impl Stream<Item = Result<Event, axum::Error>> + Send + 'static {
    let pending = std::collections::VecDeque::<Event>::new();
    futures_util::stream::unfold(
        (
            rx,
            model,
            cancel,
            stops,
            Vec::<u32>::new(),
            parser,
            String::new(),
            false,
            false,
            false,
            pending,
            id,
            created,
        ),
        |(
            mut rx,
            model,
            cancel,
            stops,
            mut ids,
            mut parser,
            mut sent_content,
            mut closed,
            mut finished,
            sentinel,
            mut pending,
            id,
            created,
        )| async move {
            loop {
                if let Some(event) = pending.pop_front() {
                    return Some((
                        Ok(event),
                        (
                            rx,
                            model,
                            cancel,
                            stops,
                            ids,
                            parser,
                            sent_content,
                            closed,
                            finished,
                            sentinel,
                            pending,
                            id,
                            created,
                        ),
                    ));
                }
                if sentinel {
                    return None;
                }
                if finished {
                    return Some((
                        Ok(Event::default().data("[DONE]")),
                        (
                            rx,
                            model,
                            cancel,
                            stops,
                            ids,
                            parser,
                            sent_content,
                            closed,
                            finished,
                            true,
                            pending,
                            id,
                            created,
                        ),
                    ));
                }
                let ev = rx.recv().await?;
                match ev {
                    TokenEvent::Token(t) if closed => {
                        let _ = t;
                    }
                    TokenEvent::Token(t) => {
                        ids.push(t);
                        let raw = model.tokenizer.decode(&ids);
                        let stable = raw.trim_end_matches('\u{FFFD}');
                        let piece = hoshino_chat::decoded_suffix(parser.raw(), stable, false);
                        if !piece.is_empty() {
                            parser.push(piece, &mut |_| {});
                        }
                        let out = parser.output();
                        let new_c = out.content.clone();
                        if stops
                            .iter()
                            .any(|s| !s.is_empty() && raw.contains(s.as_str()))
                        {
                            closed = true;
                            cancel.store(true, Ordering::Relaxed);
                        }
                        let content = suffix_delta(&sent_content, &new_c);
                        sent_content = new_c;
                        if !content.is_empty() {
                            pending.push_back(text_event(&model.id, &id, created, &content, None));
                        }
                    }
                    TokenEvent::Done(rep) => {
                        let stop = if closed {
                            StopReason::Eos
                        } else {
                            rep.stop_reason
                        };
                        let raw = model.tokenizer.decode(&ids);
                        let piece = hoshino_chat::decoded_suffix(parser.raw(), &raw, true);
                        if !piece.is_empty() {
                            parser.push(piece, &mut |_| {});
                        }
                        parser.finish(&mut |_| {});
                        pending.push_back(text_event(
                            &model.id,
                            &id,
                            created,
                            "",
                            Some(stop_reason_str(stop)),
                        ));
                        finished = true;
                    }
                    TokenEvent::Failed(e) => {
                        return Some((
                            Ok(Event::default().data(json!({"error": {"message": e}}).to_string())),
                            (
                                rx,
                                model,
                                cancel,
                                stops,
                                ids,
                                parser,
                                sent_content,
                                closed,
                                true,
                                true,
                                pending,
                                id,
                                created,
                            ),
                        ));
                    }
                }
            }
        },
    )
}

fn text_event(model: &str, id: &str, created: u64, text: &str, finish: Option<&str>) -> Event {
    Event::default().data(
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": null,
                "finish_reason": finish,
            }],
        })
        .to_string(),
    )
}

/// The state a llama `/completion` stream carries between frames.
struct LlamaStreamState {
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    model: Arc<ModelContext>,
    cancel: Arc<AtomicBool>,
    stops: Vec<String>,
    parser: Box<dyn hoshino_chat::ResponseParser>,
    ids: Vec<u32>,
    /// Content already sent, so each frame carries only the new tail.
    sent: String,
    stopping_word: String,
    prompt: String,
    prompt_tokens: usize,
    settings: Value,
    return_tokens: bool,
    pending: std::collections::VecDeque<Event>,
    done: bool,
}

/// llama's legacy stream: `content` frames followed by one closing object with
/// `stop: true`. There is no `[DONE]` sentinel — llama's stream simply ends —
/// and the stop string is never part of `content`.
fn llama_stream(
    model: Arc<ModelContext>,
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel: Arc<AtomicBool>,
    stops: Vec<String>,
    settings: Value,
    prompt: String,
    prompt_tokens: usize,
    return_tokens: bool,
) -> impl Stream<Item = Result<Event, axum::Error>> + Send + 'static {
    let parser = hoshino_chat::parser::plain(stops.clone());
    let state = LlamaStreamState {
        rx,
        model,
        cancel,
        stops,
        parser,
        ids: Vec::new(),
        sent: String::new(),
        stopping_word: String::new(),
        prompt,
        prompt_tokens,
        settings,
        return_tokens,
        pending: std::collections::VecDeque::new(),
        done: false,
    };
    futures_util::stream::unfold(state, |mut s| async move {
        loop {
            if let Some(event) = s.pending.pop_front() {
                return Some((Ok(event), s));
            }
            if s.done {
                return None;
            }
            let ev = s.rx.recv().await?;
            match ev {
                TokenEvent::Token(t) => {
                    s.ids.push(t);
                    let raw = s.model.tokenizer.decode(&s.ids);
                    let piece = hoshino_chat::decoded_suffix(
                        s.parser.raw(),
                        raw.trim_end_matches('\u{FFFD}'),
                        false,
                    );
                    if !piece.is_empty() {
                        s.parser.push(piece, &mut |_| {});
                    }
                    if let Some(word) = s
                        .stops
                        .iter()
                        .find(|w| !w.is_empty() && raw.contains(w.as_str()))
                        .cloned()
                    {
                        s.stopping_word = word;
                        s.cancel.store(true, Ordering::Relaxed);
                    }
                    let visible = {
                        let out = s.parser.output();
                        cut_at_stop(&out.content, &s.stops).to_string()
                    };
                    let delta = suffix_delta(&s.sent, &visible);
                    s.sent = visible;
                    if !delta.is_empty() {
                        let frame = llama::progress(&delta, s.ids.len(), s.prompt_tokens);
                        s.pending
                            .push_back(Event::default().data(frame.to_string()));
                    }
                }
                TokenEvent::Done(rep) => {
                    let raw = s.model.tokenizer.decode(&s.ids);
                    let piece = hoshino_chat::decoded_suffix(s.parser.raw(), &raw, true);
                    if !piece.is_empty() {
                        s.parser.push(piece, &mut |_| {});
                    }
                    s.parser.finish(&mut |_| {});
                    let content = {
                        let out = s.parser.output();
                        cut_at_stop(&out.content, &s.stops).to_string()
                    };
                    let delta = suffix_delta(&s.sent, &content);
                    s.sent = content.clone();
                    if !delta.is_empty() {
                        let frame = llama::progress(&delta, s.ids.len(), s.prompt_tokens);
                        s.pending
                            .push_back(Event::default().data(frame.to_string()));
                    }
                    let object = llama::Final {
                        model: s.model.id.clone(),
                        content: content.clone(),
                        prompt: s.prompt.clone(),
                        tokens: if s.return_tokens {
                            s.ids.clone()
                        } else {
                            Vec::new()
                        },
                        prompt_tokens: rep.prompt_tokens,
                        predicted: s.ids.len(),
                        stop_type: llama::stop_type(rep.stop_reason, &s.stopping_word).to_string(),
                        stopping_word: s.stopping_word.clone(),
                        generation_settings: s.settings.clone(),
                        timings: llama::timings(&rep),
                        completion_probabilities: llama::completion_probabilities(
                            &rep.tokens,
                            &s.model.tokenizer,
                        ),
                        has_new_line: content.contains('\n'),
                    };
                    s.pending
                        .push_back(Event::default().data(object.json().to_string()));
                    s.done = true;
                }
                TokenEvent::Failed(e) => {
                    let frame = json!({"error": {"message": e, "type": "server_error"}});
                    s.pending
                        .push_back(Event::default().data(frame.to_string()));
                    s.done = true;
                }
            }
        }
    })
}

fn chat_event(model: &str, delta: &Value, finish: Option<&str>, logprobs: Value) -> Event {
    let mut choice = json!({
        "index": 0,
        "delta": delta,
        "finish_reason": finish,
    });
    if !logprobs.is_null() {
        choice["logprobs"] = logprobs;
    }
    Event::default().data(
        json!({
            "id": "chatcmpl-hoshino",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [choice],
        })
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::engine::GenerationHandle;
    use axum::body::Body;
    use axum::http::Request;
    use hoshino_chat::ChatTemplate;
    use hoshino_core::StopReason;
    use hoshino_hub::CachedModel;
    use std::path::PathBuf;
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
            _model: ModelTarget,
            _prompt_ids: Vec<u32>,
            options: hoshino_core::GenerateOptions,
            _cancel: Arc<AtomicBool>,
            _quiet: bool,
        ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String> {
            let (tx, rx) = mpsc::unbounded_channel();
            let mut rep = hoshino_core::GenReport {
                tokens: vec![hoshino_core::Token::plain(1)],
                stop_reason: StopReason::Eos,
                ..hoshino_core::GenReport::new(1)
            };
            if options.logprobs_top > 0 {
                rep.tokens[0].logprob = Some(hoshino_core::sample::TokenLogprob {
                    logprob: -0.25,
                    top: vec![(1, -0.25), (0, -1.75)],
                });
            }
            let _ = tx.send(TokenEvent::Done(rep));
            Ok(rx)
        }
    }

    fn entry(id: &str) -> CachedModel {
        CachedModel {
            id: id.into(),
            repo: "local".into(),
            file: format!("{id}.gguf"),
            path: PathBuf::from(format!("/models/{id}.gguf")),
        }
    }

    fn test_state(ready: bool) -> Arc<AppState> {
        // Router tests never load weights; the one model they may reach is
        // opened from these in-memory pieces instead of a GGUF.
        state_with_template(ready, "{{ messages|length }}")
    }

    /// Same state with a chat template that renders to a token the tiny
    /// vocabulary actually has, so a request can reach the response path.
    fn state_with_template(ready: bool, template: &str) -> Arc<AppState> {
        let opened = Arc::new(ModelContext {
            id: "test-model".into(),
            path: PathBuf::from("/models/test-model.gguf"),
            family: "llama".into(),
            ctx: 128,
            tokenizer: Arc::new(PromptTokenizer::from_json(TINY_TOKENIZER).unwrap()),
            template: Arc::new(ChatTemplate::new(template.into()).unwrap()),
            eos_token: "</s>".into(),
            fim: None,
        });
        let mut contexts = HashMap::new();
        contexts.insert("test-model".to_string(), opened);
        Arc::new(AppState {
            engine: Arc::new(FakeEngine),
            registry: Arc::new(Registry::fixed(vec![entry("test-model")])),
            contexts: Mutex::new(contexts),
            ctx: 128,
            residency: Arc::new(Residency::default()),
            slots: 1,
            ready: Arc::new(AtomicBool::new(ready)),
            default_model: "test-model".into(),
            configured_ctx: 128,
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
    async fn chat_returns_logprobs_when_asked() {
        let resp = call(
            router(state_with_template(true, "ab")),
            "/v1/chat/completions",
            "POST",
            r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"logprobs":true,"top_logprobs":2}"#,
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 8192).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let content = v["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap_or_else(|| panic!("chat logprobs content in {v}"));
        assert_eq!(content[0]["logprob"], -0.25);
        assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn chat_rejects_a_count_without_the_flag() {
        let resp = call(
            router(test_state(true)),
            "/v1/chat/completions",
            "POST",
            r#"{"messages":[{"role":"user","content":"Hi"}],"top_logprobs":2}"#,
        )
        .await;
        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn chat_rejects_logprobs_with_tools_while_streaming() {
        let resp = call(
            router(test_state(true)),
            "/v1/chat/completions",
            "POST",
            r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true,"logprobs":true,"tools":[{"type":"function","function":{"name":"f"}}]}"#,
        )
        .await;
        assert_eq!(resp.status(), 400);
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
    async fn models_lists_every_cached_model() {
        let state = Arc::new(AppState {
            engine: Arc::new(FakeEngine),
            registry: Arc::new(Registry::fixed(vec![entry("one"), entry("two")])),
            contexts: Mutex::new(HashMap::new()),
            ctx: 128,
            residency: Arc::new(Residency::default()),
            slots: 1,
            ready: Arc::new(AtomicBool::new(true)),
            default_model: "one".into(),
            configured_ctx: 128,
        });
        let resp = call(router(state), "/v1/models", "GET", "").await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let ids: Vec<&str> = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["one", "two"]);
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

    fn tiny_tok() -> PromptTokenizer {
        PromptTokenizer::from_json(TINY_TOKENIZER).unwrap()
    }

    #[test]
    fn omitted_sampling_stays_greedy() {
        let prepared = prepare(&SamplingFields::default(), 8, &tiny_tok(), false, None).unwrap();
        assert!(prepared.options.sample.is_greedy());
        assert!(prepared.options.sample.seed.is_none());
        assert!(prepared.stops.is_empty());
    }

    #[test]
    fn sampling_fields_match_the_llama_cpp_chain() {
        let req: GenerateRequest = serde_json::from_str(
            r#"{
                "prompt": "hi",
                "temperature": 0.7,
                "top_k": 10,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.1,
                "seed": 3,
                "logit_bias": {"0": false, "1": -0.5},
                "stop": ["\n\n", "END"]
            }"#,
        )
        .unwrap();
        let prepared = prepare(&req.sampling, 16, &tiny_tok(), false, None).unwrap();
        let sample = &prepared.options.sample;
        assert_eq!(sample.temperature, 0.7);
        assert_eq!(sample.top_k, 10);
        assert_eq!(sample.top_p, 0.9);
        assert_eq!(sample.min_p, 0.05);
        assert_eq!(sample.repeat_penalty, 1.1);
        assert_eq!(sample.seed, Some(3));
        assert!(!sample.is_greedy());
        let ban = sample.logit_bias.iter().find(|(id, _)| *id == 0).unwrap();
        assert!(ban.1.is_infinite() && ban.1.is_sign_negative());
        assert_eq!(prepared.stops, vec!["\n\n".to_string(), "END".to_string()]);

        let pairs: GenerateRequest =
            serde_json::from_str(r#"{"prompt": "hi", "logit_bias": [[1, 0.25], ["a", false]]}"#)
                .unwrap();
        let prepared = prepare(&pairs.sampling, 4, &tiny_tok(), false, None).unwrap();
        assert_eq!(prepared.options.sample.logit_bias[0], (1, 0.25));
        assert_eq!(prepared.options.sample.logit_bias[1].0, 0);

        let bad: GenerateRequest =
            serde_json::from_str(r#"{"prompt": "hi", "temperature": -1}"#).unwrap();
        assert!(prepare(&bad.sampling, 4, &tiny_tok(), false, None).is_err());
    }

    #[test]
    fn reasoning_effort_opens_or_closes_thinking() {
        assert!(!resolve_thinking(None, None).unwrap());
        assert!(!resolve_thinking(None, Some("none")).unwrap());
        assert!(resolve_thinking(None, Some("Low")).unwrap());
        assert!(!resolve_thinking(Some(false), Some("high")).unwrap());
        assert!(resolve_thinking(None, Some("banana")).is_err());
    }

    #[test]
    fn visible_parts_holds_a_partial_stop_and_splits_thinking() {
        let stops = vec!["STOP".to_string()];
        let held = visible_parts("hello ST", &stops, false);
        assert!(!held.stop);
        assert_eq!(held.content, "hello ");
        let cut = visible_parts("hello STOP more", &stops, false);
        assert!(cut.stop);
        assert_eq!(cut.content, "hello ");
        let partial = visible_parts("abc</thi", &[], true);
        assert_eq!(partial.reasoning, "abc");
        assert!(partial.content.is_empty());
        let done = visible_parts("<think>\nabc</think>\n\nok", &[], true);
        assert_eq!(done.reasoning, "abc");
        assert_eq!(done.content, "ok");
    }

    #[test]
    fn sampling_fields_accept_integer_floats() {
        // SillyTavern sends integers like `temperature: 1`, `top_p: 1`.
        let fields: GenerateRequest = serde_json::from_str(
            r#"{"prompt": "hi", "temperature": 1, "top_p": 1, "min_p": 0,
               "presence_penalty": 0, "frequency_penalty": 0, "repeat_penalty": 1}"#,
        )
        .unwrap();
        assert_eq!(fields.sampling.temperature, Some(1.0));
        assert_eq!(fields.sampling.top_p, Some(1.0));
        assert_eq!(fields.sampling.min_p, Some(0.0));
        assert_eq!(fields.sampling.presence_penalty, Some(0.0));
        assert_eq!(fields.sampling.frequency_penalty, Some(0.0));
        assert_eq!(fields.sampling.repeat_penalty, Some(1.0));

        // Plain floats still work.
        let fields: GenerateRequest =
            serde_json::from_str(r#"{"prompt": "hi", "temperature": 0.7}"#).unwrap();
        assert_eq!(fields.sampling.temperature, Some(0.7));
    }

    #[test]
    fn chat_request_accepts_the_sillytavern_payload() {
        // Exact SillyTavern payload that failed at the HTTP layer.
        let req: ChatRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"Hi"}],"model":"Qwen3.5-4B-Q4_K_M","temperature":1,"max_tokens":512,"stream":false,"presence_penalty":0,"frequency_penalty":0,"top_p":0.95,"logprobs":true,"top_logprobs":5}"#,
        )
        .unwrap();
        assert_eq!(req.sampling.temperature, Some(1.0));
        assert_eq!(req.sampling.top_p, Some(0.95));
        assert_eq!(req.sampling.presence_penalty, Some(0.0));
    }

    #[test]
    fn completion_request_accepts_integer_sampling() {
        let req: CompletionRequest = serde_json::from_str(
            r#"{"model":"Qwen3.5-4B-Q4_K_M","prompt":"Hello","temperature":1,"top_p":1,"max_tokens":50,"stream":true,"presence_penalty":0,"frequency_penalty":0}"#,
        )
        .unwrap();
        assert_eq!(req.sampling.temperature, Some(1.0));
        assert_eq!(req.sampling.top_p, Some(1.0));
        assert!(req.stream);
    }

    #[tokio::test]
    async fn unknown_reasoning_effort_is_rejected() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/chat/completions",
            "POST",
            r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"banana"}"#,
        )
        .await;
        assert_eq!(resp.status(), 400);
    }

    fn sse_frames(body: &str) -> Vec<Value> {
        body.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    #[test]
    fn logprobs_flag_and_count_parse_loosely() {
        assert_eq!(logprobs_top(None, None), 0);
        assert_eq!(logprobs_top(Some(&json!(false)), Some(&json!(5))), 0);
        // llama.cpp reports 20 when the count is omitted.
        assert_eq!(logprobs_top(Some(&json!(true)), None), 20);
        assert_eq!(logprobs_top(Some(&json!(true)), Some(&json!(5))), 5);
        assert_eq!(logprobs_top(Some(&json!(true)), Some(&json!(99))), 20);
        assert_eq!(logprobs_top(Some(&Value::Null), Some(&json!(5))), 0);
    }

    #[test]
    fn chat_logprobs_use_the_per_token_shape() {
        let tok = tiny_tok();
        let lps = vec![hoshino_core::Token {
            id: 1,
            logprob: Some(hoshino_core::sample::TokenLogprob {
                logprob: -0.5,
                top: vec![(1, -0.5), (0, f32::NEG_INFINITY)],
            }),
        }];
        let v = chat_logprobs_json(&lps, &tok);
        let content = v["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["logprob"], -0.5);
        assert!(content[0]["token"].is_string());
        assert!(content[0]["bytes"].is_array());
        let top = content[0]["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 2);
        // A ruled-out token serialises as the lowest f32, never null.
        assert!(top[1]["logprob"].is_number());
        assert!(chat_logprobs_json(&[], &tok).is_null());
    }

    #[test]
    fn logprobs_json_lists_the_chosen_token_and_alternatives() {
        let tok = tiny_tok();
        let lps = vec![hoshino_core::Token {
            id: 1,
            logprob: Some(hoshino_core::sample::TokenLogprob {
                logprob: -0.5,
                top: vec![(1, -0.5), (0, -1.5)],
            }),
        }];
        let v = logprobs_json(&lps, &tok);
        assert!(v["tokens"][0].is_string());
        assert_eq!(v["token_logprobs"][0], -0.5);
        assert_eq!(v["text_offset"][0], 0);
        let alts = v["top_logprobs"][0].as_object().unwrap();
        assert_eq!(alts.len(), 2);
        assert!(logprobs_json(&[], &tok).is_null());
    }

    #[tokio::test]
    async fn completions_non_stream_returns_text_completion() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/completions",
            "POST",
            r#"{"model":"test-model","prompt":"ab","stream":false}"#,
        )
        .await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["object"], "text_completion");
        assert!(v["id"].as_str().unwrap().starts_with("cmpl-"));
        assert!(v["created"].is_number());
        assert_eq!(v["model"], "test-model");
        assert_eq!(v["choices"][0]["index"], 0);
        assert_eq!(v["choices"][0]["text"], "");
        assert_eq!(v["choices"][0]["logprobs"], Value::Null);
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["prompt_tokens"], 1);
        assert_eq!(v["usage"]["completion_tokens"], 0);
        assert_eq!(v["usage"]["total_tokens"], 1);
    }

    #[tokio::test]
    async fn completions_stream_returns_text_completion_frames() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/completions",
            "POST",
            r#"{"model":"test-model","prompt":"ab","stream":true}"#,
        )
        .await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        let frames = sse_frames(&body);
        assert!(!frames.is_empty());
        let last = frames.last().unwrap();
        assert_eq!(last["object"], "text_completion");
        assert_eq!(last["model"], "test-model");
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert!(body.contains("data: [DONE]"));
    }

    #[test]
    fn cancel_guard_drops_set_cancel() {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let _guard = CancelGuard::new(cancel.clone());
        }
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn cancel_guard_disarm_prevents_cancel() {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let guard = CancelGuard::new(cancel.clone());
            guard.disarm();
        }
        assert!(!cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn cancellable_stream_drop_sets_cancel() {
        let cancel = Arc::new(AtomicBool::new(false));
        let stream = futures_util::stream::pending::<Result<Event, axum::Error>>();
        let mut cancellable = Cancellable {
            stream,
            cancel: cancel.clone(),
        };
        drop(cancellable);
        assert!(cancel.load(Ordering::Relaxed));
    }

    // ---- Completions parity tests vs llama.cpp / infr ----

    #[tokio::test]
    async fn completions_rejects_n_greater_than_one() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/completions",
            "POST",
            r#"{"model":"test-model","prompt":"hi","n":2}"#,
        )
        .await;
        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn completions_rejects_best_of_greater_than_one() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/completions",
            "POST",
            r#"{"model":"test-model","prompt":"hi","best_of":2}"#,
        )
        .await;
        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn completions_echo_prepends_prompt() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/completions",
            "POST",
            r#"{"model":"test-model","prompt":"ab","stream":false,"echo":true}"#,
        )
        .await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], "ab");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn completions_default_echo_omits_prompt() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/v1/completions",
            "POST",
            r#"{"model":"test-model","prompt":"ab","stream":false}"#,
        )
        .await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], "");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn completion_answers_in_the_llama_object_shape() {
        let app = router(test_state(true));
        let resp = call(
            app,
            "/completion",
            "POST",
            r#"{"prompt":"ab","n_predict":8,"temperature":0.8,"repeat_penalty":1.2,"top_p":0.95,"n_probs":2,"return_tokens":true}"#,
        )
        .await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 8192).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["index"], 0);
        assert_eq!(v["stop"], true);
        assert_eq!(v["prompt"], "ab");
        assert_eq!(v["stop_type"], "eos");
        assert!(v["tokens_evaluated"].as_u64().unwrap() >= 1);
        let penalty = v["generation_settings"]["repeat_penalty"].as_f64().unwrap();
        assert!((penalty - 1.2).abs() < 1e-3);
        assert!(v["timings"]["prompt_per_second"].is_number());
        assert!(v["timings"]["predicted_per_second"].is_number());
        assert!(v["completion_probabilities"].is_array());
    }

    #[tokio::test]
    async fn props_carry_the_template_and_the_slot_cap() {
        let app = router(test_state(true));
        let resp = call(app, "/props", "GET", "").await;
        assert_eq!(resp.status(), 200);
        let body = axum::body::to_bytes(resp.into_body(), 8192).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["total_slots"], 1);
        assert!(v["default_generation_settings"]["n_ctx"].is_number());
        assert!(v["default_generation_settings"]["params"]["n_predict"].is_number());
        assert!(!v["chat_template"].as_str().unwrap().is_empty());
        assert_eq!(v["model_alias"], "test-model");
    }
}
