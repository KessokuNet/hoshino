# Spec Delta

## Purpose

Defines the HTTP contract other programs use to call the resident model: the native generation endpoint, an OpenAI-compatible chat layer on the same engine, token streaming, and one consistent error shape.

## ADDED Requirements

### Requirement: Native generation endpoint

The service SHALL expose `POST /generate` accepting a JSON body with a prompt, a maximum token count, optional sampling parameters, and a `stream` flag. Without `stream` it SHALL return one JSON object with the generated text, token ids, and stop reason.

#### Scenario: Buffered native generation

- **WHEN** a client posts a prompt to `/generate` with `stream` omitted or false
- **THEN** the response is `200` with a JSON object containing the complete generated text, the emitted token ids, and a stop reason

#### Scenario: Invalid request body rejected

- **WHEN** the body is missing a prompt, has a token count of zero, or is malformed JSON
- **THEN** the response is `400` with the error envelope and no inference is scheduled

### Requirement: OpenAI-compatible chat completions

The service SHALL expose `POST /v1/chat/completions` accepting OpenAI chat messages, model, max tokens, and sampling fields. It SHALL render the messages into the model's prompt format and by default return an OpenAI-shaped completion object referencing the served model id.

#### Scenario: Buffered chat completion

- **WHEN** a client posts chat messages with `stream` false
- **THEN** the response is `200` with an OpenAI-shaped object whose `choices[0].message.content` holds the generated text and `model` is the served model id

#### Scenario: Unknown model rejected

- **WHEN** the request names a model other than the one being served
- **THEN** the response is `404` with an OpenAI-shaped error and no generation runs

### Requirement: Legacy completions with fill-in-the-middle

The service SHALL expose the OpenAI legacy `POST /v1/completions` endpoint, accepting a `prompt` and an optional `suffix`, rendering them with the model's FIM markers when `suffix` is present, and returning an OpenAI-shaped completion either buffered or streamed as SSE.

#### Scenario: Fill-in-the-middle completion

- **WHEN** a client posts a `prompt` and a non-empty `suffix` to `/v1/completions`
- **THEN** the model is prompted with the FIM prefix and suffix markers around the inputs and the completion text contains only the generated middle

#### Scenario: Plain completion without suffix

- **WHEN** a client posts a `prompt` without `suffix`
- **THEN** the completion is generated from the prompt as-is with no FIM markers added

#### Scenario: Streaming legacy completion

- **WHEN** a client posts to `/v1/completions` with `stream` true
- **THEN** each token is delivered as an OpenAI SSE `data:` chunk and the stream ends with `data: [DONE]`

### Requirement: Model listing

The service SHALL expose `GET /v1/models` returning the model id it serves and its readiness state so clients can discover what the endpoint hosts.

#### Scenario: Client asks for models

- **WHEN** a client issues `GET /v1/models`
- **THEN** the response lists exactly the one served model id

### Requirement: Token streaming over SSE

Requests with `stream` true SHALL return a `text/event-stream` response whose events carry each token as soon as it is sampled, ending with a terminal event and, for the OpenAI-compatible endpoint, the `[DONE]` sentinel.

#### Scenario: Streaming native generation

- **WHEN** a client posts to `/generate` with `stream` true
- **THEN** tokens arrive as separate SSE events and the stream closes after the terminal event

#### Scenario: Streaming chat completion

- **WHEN** a client posts to `/v1/chat/completions` with `stream` true
- **THEN** each chunk is an OpenAI SSE `data:` object with a delta, followed by `data: [DONE]`

#### Scenario: Stream cancellation

- **WHEN** the client disconnects mid-stream
- **THEN** the service stops generating at the next token boundary and releases the engine for the next request

### Requirement: Consistent error envelope

All non-streaming errors SHALL share one JSON envelope with a stable code and human-readable message, mapped to `400` for validation, `404` for unknown model, `429` or `503` for a full queue or busy engine, and `500` for an engine failure.

#### Scenario: Error during generation

- **WHEN** the engine fails after a request was accepted
- **THEN** a buffered call returns `500` with the error envelope, and a streaming call terminates the stream with an error event

### Requirement: Health endpoint

The service SHALL expose `GET /health` reporting whether startup completed, the model is loaded, and the engine is ready to accept work.

#### Scenario: Health after startup

- **WHEN** the service has finished loading the model
- **THEN** `GET /health` returns `200` with a body stating the model is ready
