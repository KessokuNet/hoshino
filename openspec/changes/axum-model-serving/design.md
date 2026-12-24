# Design

## Context

See proposal.md for motivation and the two spec deltas for the behavior contract. This design sits directly on the milestone-1 engine: `src/{cli,model,tokenizer,engine,kernels}.rs` behind one binary crate, one forward path, all buffers allocated at init from a fixed budget, and zero allocation in the token loop (`milestone-1-single-token` design). The serving layer must not disturb those invariants; it adds a process lifetime and a concurrency contract around code that was written for a single short-lived CLI run.

## Goals / Non-Goals

**Goals:**

- Axum + Tower HTTP surface with native `/generate`, OpenAI-compatible `/v1/chat/completions`, legacy `/v1/completions` (with `suffix` FIM), `/v1/models`, `/health`.
- One GPU engine task per process; requests are serialized with a bounded queue; streams deliver tokens as they are sampled.
- Protocol translation isolated from the engine so a new wire shape never touches the token loop.

**Non-Goals:**

- Continuous batching or multi-request KV sharing (one sequence at a time is the engine's shape today).
- Runtime model swap, multi-model routing, auth, metrics exporter beyond what `/health` covers.
- Replacing the CLI forward path; the engine is refactored behind a handle, not rewritten.

## Decisions

**Engine as a single-owner task reached over channels.** A dedicated `tokio` task owns the Vulkan device, packed weights, KV cache, and buffers, and loops on a bounded `mpsc` of `GenerateJob { input_ids, params, token_tx, cancel }`. Handlers never touch the device. Admission is the channel capacity itself: when `try_send` fails because the queue is full, the handler maps that to a busy `503`. Rejected: `Arc<Mutex<Engine>>`, because a mutex held across the token loop cannot be cancelled from another task and couples the stream's lifetime to a lock guard; also rejected is spawning a generation per request, which would need two engine replicas and double the 8 GB VRAM footprint.

**Engine emits token ids, not text; decoding lives in the handler.** The engine sends `TokenEvent::Token(u32)` and a final `StopReason` over the channel; the per-request `tokenizers` decoder turns ids into text deltas in the async task. Keeping the token loop ids-only preserves zero allocation there and lets the SSE encoding, UTF-8 boundary handling (a token can end mid-multibyte-character), and OpenAI chunk shaping share one path. Alternatives: detokenizing in the engine (adds allocation to the hot loop) or buffering the whole completion before streaming (loses time-to-first-token, the point of streaming).

**Cancellation via a per-job flag and stream drop guard.** Each job carries a shared `AtomicBool` (or a `tokio_util::sync::CancellationToken`). The handler holds a guard whose `Drop` flips it; the engine checks it once per token boundary (and between prefill chunks) and exits with `StopReason::Cancelled`. Dropping the SSE response body cancels hyper's response future, which drops the guard. Rejected: aborting the task with a `JoinHandle`, because the engine task is shared and long-lived.

**FIM as prompt templating for `/v1/completions` only.** The `completions` handler maps `prompt` + optional `suffix` into the model's FIM layout using the special-token strings resolved from the GGUF vocabulary at startup (`fim_prefix`, `fim_middle`, `fim_suffix`), never hardcoded literals. If the loaded model has no FIM tokens, a request with a non-empty `suffix` is a `400` rather than silently ignoring the suffix. The native `/generate` endpoint always takes a pre-templated prompt, so it adds no FIM logic.

**One internal request type, protocol adapters outside it.** `ChatRequest`, `CompletionRequest`, and `GenerateRequest` each validate and convert into one internal `GenerationInput { input_ids, max_tokens, sampling, stream }`. Sample parameters that the engine does not implement are ignored with a warning rather than rejected, so OpenAI clients sending full parameter sets still work; `n > 1` is rejected since the engine runs one sequence.

**Middleware ordered by cost.** Router layers: `TraceLayer` (custom `on_response` logging method, path, status, latency, no bodies) → `SetRequestHeaderLayer` `x-request-id` → `RequestBodyLimitLayer` → handler. A request timeout applies to *admission and buffered generation only*; a streaming response must not be killed mid-stream by the same timeout, so those requests are bounded by one total generation deadline the engine honors. SSE responses emit a keep-alive comment so idle proxies do not drop them.

**Startup order: load, bind, warm up, ready.** Model resolve/load and device init happen before binding, so an unrecoverable startup fails without a listener (spec: startup failure). The listener then binds and serves `/health` with `503` until kernel warm-up finishes and a ready flag flips, which makes the unready state observable and gives systemd a socket to probe. Rejected: binding first then loading, which would expose a listener the process cannot serve and make a load failure look like a runtime hang.

**Errors as one `ApiError` type.** `ApiError { status, code, message }` implements `IntoResponse` and serializes to `{"error":{"message":..., "type":..., "code":...}}`, which is already OpenAI's error shape, so `/v1/*` and native routes share it without a second format. Validation failures map to `400`, unknown model to `404`, full queue to `503`, engine failure to `500`.

**Configuration and process model.** A new `serve` subcommand on the existing clap parser with flags and matching env vars (bind address default `127.0.0.1:8080`, model path, request timeout, body limit, queue capacity, max context/token budget). Logging stays `tracing-subscriber` to stderr for journald. The systemd unit is `Type=exec` with `MemoryMax=`, `Restart=on-failure`, and `with_graceful_shutdown` wired to `SIGTERM`/`SIGINT`, draining the listener and cancelling the active job after the grace period before releasing the device.

**Testing seam is the channel boundary.** The router takes a `GenerationHandle` trait (or a channel sender behind a small struct) so tests exercise routes with `tower::ServiceExt::oneshot` against a scripted fake engine that emits queued token ids — no GPU, no model file. Real-engine tests remain behind the existing model fixture and systemd-free host invocation.

## Risks / Trade-offs

- [A long generation blocks every queued request] → the queue is bounded and admission fails fast with `503`; a per-job token budget and the buffered-request timeout cap how long one job can hold the engine.
- [Cancellation cannot preempt a running kernel or a long prefill] → cancellation is checked between prefill chunks and each token, so worst-case cancel latency is one chunk; documented rather than hidden.
- [SSE timeout layers break long streams] → the `TimeoutLayer` wraps admission only; streaming uses the engine's total deadline plus keep-alive comments.
- [A token boundary can split a UTF-8 character] → decoding happens on the handler side with an incremental decoder, and only complete characters are emitted in each SSE chunk.
- [Middleware and OpenAI shape code creep into the engine module] → both live under `src/serve/`, with the engine crate module exposing only the handle and `TokenEvent` types.

## Migration Plan

Additive only: the existing CLI path is unchanged and `serve` is a new subcommand. Deploy by installing the new systemd unit and pointing it at `hoshino serve --model <path>`; rollback is stopping the unit and running the milestone-1 CLI as before. No persisted state or schema to migrate.
