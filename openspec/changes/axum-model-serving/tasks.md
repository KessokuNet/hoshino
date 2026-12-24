# Tasks

## 1. Service scaffolding and configuration

- [ ] 1.1 Add `axum`, `tower`, `tower-http` (trace, limit, timeout, request-id), `tokio` (rt-multi-thread, macros, signal, sync), `futures`, `serde`, `serde_json`, and `tokio-util` to `Cargo.toml`; verify `cargo check` resolves the graph with the existing burn/cubecl features unchanged.
- [ ] 1.2 Add the `serve` subcommand to the clap CLI with flags and matching env vars for bind address (default `127.0.0.1:8080`), model path, request timeout, body limit, queue capacity, and max context/token budget; verify `cargo run -- serve --help` lists them and a bad bind address fails at parse time.
- [ ] 1.3 Create the `src/serve/` module tree (`mod.rs`, `config.rs`, `error.rs`, `api/`, `engine.rs`) and keep `src/main.rs` wiring only; verify `cargo check` and that no `serve` module is referenced from the token path.

## 2. Engine handle and request scheduling

- [ ] 2.1 Wrap the milestone-1 engine behind a single-owner task that receives `GenerateJob` values over a bounded `mpsc` and emits `TokenEvent::Token(u32)` plus a final stop reason to a per-job channel; verify with a unit test that a job's tokens arrive in order and the loop keeps serving a second job after the first.
- [ ] 2.2 Implement queue admission with the channel capacity so a full queue returns a busy error instead of blocking; verify with a test that issue two jobs then a third and assert the third is rejected while the first is still running.
- [ ] 2.3 Add a per-job cancellation flag checked at each token boundary and each prefill chunk, with a drop guard owned by the handler; verify with a test that setting the flag stops the job within one token and that the next job runs.
- [ ] 2.4 Expose a `GenerationHandle` seam the router accepts and add a scripted fake engine for tests; verify a fake that emits a known token sequence and a fake that errors both satisfy the handle contract.

## 3. HTTP surface and protocol translation

- [ ] 3.1 Implement the shared `ApiError` type and `IntoResponse` with the OpenAI-shaped error envelope and status mapping (`400`/`404`/`503`/`500`); verify a unit test round-trips each mapping and that streaming errors serialize a terminal error event.
- [ ] 3.2 Add `GET /health` reflecting the ready flag and `GET /v1/models` returning the single served model id; verify with `tower::ServiceExt::oneshot` against the fake engine that health is `503` when unready and `200` when ready, and models returns exactly one entry.
- [ ] 3.3 Implement `POST /generate` (buffered JSON with text, token ids, stop reason, plus SSE when `stream` is true) over the shared internal `GenerationInput`; verify tests cover the buffered object shape, token-delta SSE events, a terminal event, and `400` on a missing prompt or zero tokens.
- [ ] 3.4 Implement `POST /v1/chat/completions` translating messages into the model prompt and emitting OpenAI-shaped buffered and streaming responses (delta chunks then `[DONE]`); verify tests cover both modes, the model id field, and `404` for an unknown model.
- [ ] 3.5 Implement `POST /v1/completions` with optional `suffix`, resolving FIM markers from the GGUF vocabulary at startup and rejecting a suffix when the model has no FIM tokens; verify tests cover FIM-templated input, plain completion without suffix, streaming with `[DONE]`, and the `400` no-FIM case.
- [ ] 3.6 Implement handler-side incremental decoding that emits only complete UTF-8 characters and counts usage from emitted token ids; verify a test with a token boundary inside a multibyte character emits valid UTF-8 deltas and reports matching prompt/completion counts.

## 4. Middleware, limits, and request lifecycle

- [ ] 4.1 Stack the router middleware: tracing with method/path/status/latency and no prompt bodies, request-id header, body size limit; verify a test that an oversized body is rejected with `4xx` and that the recorded trace event carries no prompt text.
- [ ] 4.2 Apply the request timeout to admission and buffered generation only, with a total generation deadline for streaming and SSE keep-alive comments; verify tests show a timed-out buffered request returns an error and stops its job while a streaming request longer than the timeout still completes.
- [ ] 4.3 Enforce prompt/token-budget validation against the configured context window before scheduling; verify a test with an over-budget prompt gets a `400` naming the limit and that no job is enqueued.
- [ ] 4.4 Wire client disconnect to the cancellation guard so dropping a response body cancels the job; verify a test that drops the SSE body mid-stream and asserts the fake engine saw the cancel flag and the queued next job started.

## 5. Process lifecycle and deployment

- [ ] 5.1 Order startup as model resolve/load and device init, then bind, then kernel warm-up with readiness flipping only after warm-up; verify a test or run that a failed model load exits non-zero without binding and `/health` stays `503` until warm-up completes.
- [ ] 5.2 Implement graceful shutdown on `SIGTERM`/`SIGINT`: stop accepting, let the active request finish or cancel within the grace period, release the device, exit zero; verify by starting the service, holding an SSE connection, sending `SIGTERM`, and observing the terminal event plus exit code zero.
- [ ] 5.3 Keep logging on stderr for journald and add a `Type=exec` systemd unit with `Restart=on-failure`, `MemoryMax=`, and the bind/model flags; verify `systemd-analyze verify` passes and a greeter-state start produces journal lines and no files under `/tmp` or the home directory.
- [ ] 5.4 Document the `serve` subcommand, endpoints, request/response shapes, and error contract in the project docs; verify the documented curl examples run as written against a fake or real engine.

## 6. Integration checks

- [ ] 6.1 Run an end-to-end check against a real listener: buffered `/generate`, streaming `/v1/chat/completions`, FIM `/v1/completions`, and concurrent requests hitting the queue limit; verify status codes, stream termination, and that no request interleaves tokens with another.
- [ ] 6.2 Confirm the serving layer added no allocation or host readback to the token path and that GPU memory grew only by the fixed init budget; verify via the existing measurement report and an idle-versus-loaded VRAM comparison.
