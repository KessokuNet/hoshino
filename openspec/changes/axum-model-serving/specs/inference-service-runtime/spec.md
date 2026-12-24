# Spec Delta

## Purpose

Defines how the model-serving process behaves as a resident service: one device residency for the process lifetime, serialized access to the single GPU engine with bounded queuing, request cancellation, safe handling of untrusted HTTP input, and graceful shutdown.

## ADDED Requirements

### Requirement: Model loaded once for the process lifetime

The service SHALL load the model, tokenizer, and device buffers once at startup before accepting requests, and SHALL NOT reload or reallocate them per request.

#### Scenario: Cold start

- **WHEN** the service starts with a valid model path
- **THEN** it completes model load and warm-up before reporting healthy, and the first request uses those existing buffers

#### Scenario: Startup failure

- **WHEN** the model cannot be resolved or the device cannot be initialised
- **THEN** the process logs the cause and exits with a non-zero status without binding the listener

### Requirement: Single-engine serialized scheduling

The service SHALL execute one generation at a time on the single GPU engine. Concurrent requests SHALL wait in a bounded queue, and requests arriving when the queue is full SHALL be rejected with a busy status rather than blocking indefinitely.

#### Scenario: Concurrent requests

- **WHEN** two requests arrive while the engine is busy and the queue has room
- **THEN** the second request waits and runs after the first completes, and neither interleaves tokens with the other

#### Scenario: Queue full

- **WHEN** a request arrives while the queue is at its configured capacity
- **THEN** the service responds with a busy status from the error contract and does not enqueue the request

### Requirement: Request cancellation frees the engine

The service SHALL observe client disconnects and, when a stream or wait is abandoned, stop the in-flight generation at the next token boundary and release the engine for the next queued request.

#### Scenario: Client drops a stream

- **WHEN** a streaming client disconnects before the stream completes
- **THEN** generation stops at the next token and the next queued request starts without waiting for the abandoned token budget

### Requirement: Untrusted input is bounded

The service SHALL enforce a maximum request body size, a maximum prompt length, and a maximum token budget before scheduling any inference, rejecting oversized input with a validation error.

#### Scenario: Oversized body

- **WHEN** a request body exceeds the configured limit
- **THEN** the service rejects it with a `4xx` response and schedules nothing

#### Scenario: Prompt over budget

- **WHEN** a prompt tokenizes to more tokens than fit in the configured context window with the requested output
- **THEN** the service rejects the request with a validation error naming the limit

### Requirement: Middleware on every request

Every request SHALL pass through shared middleware for structured tracing, a request timeout, and body-size limiting; each request's log line SHALL record method, path, status, and duration without logging prompt content by default.

#### Scenario: Request logged

- **WHEN** a request is served
- **THEN** one trace event records method, path, status, and latency, and the prompt text is not written to the log

#### Scenario: Request timeout

- **WHEN** a buffered request exceeds the configured timeout
- **THEN** the service returns a timeout error and stops the generation it started

### Requirement: Configuration and binding

The service SHALL be configurable at launch for bind address and port, model path, request timeout, body limit, queue capacity, and token budget, with a default bind on loopback.

#### Scenario: Bind on launch

- **WHEN** the operator starts the service with an address and port
- **THEN** it listens only on that address and reports the bound address in the startup log

### Requirement: Graceful shutdown

On `SIGTERM` or `SIGINT` the service SHALL stop accepting new connections, finish or cancel the active request within a bounded grace period, and release the device before exiting with status zero.

#### Scenario: Systemd stop

- **WHEN** systemd stops the unit while a request is streaming
- **THEN** the stream terminates with a final error or stop event, the listener closes, the device is released, and the process exits cleanly within the grace period

### Requirement: Headless journal logging

The service SHALL run without a graphical session or window system, log only through stderr for journald, and write no log files of its own.

#### Scenario: Greeter-state start

- **WHEN** the service is started by systemd with no active user session
- **THEN** it loads the model, serves `/health`, and its logs appear in the journal with no files created under `/tmp` or the home directory

### Requirement: Health reflects readiness

The service SHALL report unhealthy, with a non-200 status, until model load and warm-up finish, and healthy afterwards.

#### Scenario: Health before ready

- **WHEN** a client calls `/health` before startup finishes
- **THEN** the response is not `200` and states the model is not yet ready
