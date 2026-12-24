# Proposal

## Why

The runtime currently only exists as a one-shot CLI: every token costs a process start, a model load, and a warm-up, which is the opposite of serving a model. Exposing the inference path over HTTP with Axum and Tower turns a proven forward pass into a resident service that other programs can call, streams tokens instead of buffering a whole response, and owns one set of device buffers for its whole lifetime instead of one per request.

## What Changes

- Add a long-lived `serve` subcommand that binds an HTTP listener on Axum and runs the inference engine as a single-owner task, so the Vulkan device, packed weights, and preallocated buffers are created once at startup.
- Expose a small native surface for this model: `GET /health`, `GET /metrics` (optional), `POST /generate` returning either a JSON completion or a token stream (SSE) depending on `stream`.
- Expose an OpenAI-compatible layer over the same core: `GET /v1/models`, `POST /v1/chat/completions` with both buffered JSON and SSE streaming, and the legacy `POST /v1/completions` (including fill-in-the-middle via the `suffix` field), translating chat messages and completions into the model's prompt format and emitting OpenAI-shaped chunks including the terminal `[DONE]` sentinel.
- Serialize inference on one GPU engine: a bounded request queue with a single in-flight generation, explicit busy/backpressure responses (`503`/`429`) rather than unbounded queuing, and cancellation when a client disconnects mid-stream so a dropped connection stops the token loop at the next token boundary.
- Apply Tower middleware for request tracing, body size limits, and timeouts, and define one JSON error envelope with status mapping (validation `400`, busy `503`, engine failure `500`).
- Keep the service headless and systemd-owned: bind address and port come from flags/environment, logs go to stderr for journald, shutdown is graceful (`SIGTERM` stops accepting, finishes or cancels the active request, releases the device), and a `Type=exec` unit plus `MemoryMax` cap replaces the CLI invocation.
- Keep request handling out of the token loop: no allocation and no host readback added to the forward path; SSE framing happens in the async task, not the kernel loop.

Explicitly out of scope: model unloading/swapping at runtime, multi-model routing, batching multiple prompts per forward pass, auth/RBAC (the listener is expected to bind loopback or a trusted network), a chat UI, and sampling features the engine does not already implement.

## Capabilities

### New Capabilities

- `model-serving-api`: the HTTP surface — native `/generate`, OpenAI-compatible `/v1/chat/completions`, legacy `/v1/completions` with FIM, and `/v1/models`, the request/response and error contract, SSE token streaming, and health reporting.
- `inference-service-runtime`: the resident service process — startup model load, single-owner GPU engine with a bounded request queue and cancellation, Tower middleware for tracing, limits and timeouts, configuration, and graceful shutdown under systemd.

### Modified Capabilities

None — the specs this change builds on (`single-token-inference`, `hf-cache-model-loading`, `bounded-vulkan-runtime`) live in the in-flight `milestone-1-single-token` change and are not yet in `openspec/specs/`; this change adds the serving surface on top of them without altering their requirements.

## Impact

- New dependencies: `axum`, `tower`, `tower-http` (trace, limit, timeout), `tokio`, `futures`, `serde`/`serde_json`, `async-stream` (or equivalent), all built on the existing `burn`/`cubecl` engine.
- Code: a new service module that wraps the existing tokenizer + forward + sampler path behind a channel-based engine handle, plus route handlers and protocol translation kept separate from the engine.
- Runtime: a new bind address/port configuration, a systemd unit with `Type=exec`, and journald-only logging.
- API: no breaking change to the milestone-1 CLI; `serve` is an additional subcommand.

## Discipline Skills

`observability-instrumentation` (per-request tracing and health endpoint), `security-hardening` (untrusted HTTP bodies, size limits, validation), `performance-optimization` (queued single-engine access, cancellation, allocation-free token path).
