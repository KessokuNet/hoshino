# hoshino

A pure-pure-Rust inference engine for legacy GPUs.

## Usage

```
cargo run --release -p hoshino-cli -- generate --model <model.gguf> "your prompt" --max-tokens 1
```

The `generate` subcommand tokenizes the prompt, prefills it, generates greedily,
prints the text and a JSON timing summary, and exits. It does not start a server
or a chat loop. `--help` lists the model-path, context and warmup options.

## Recipes

- `just build`
- `just test`
- `just lint`
- `just fmt`
- `just run "prompt"`

## Serving

```
cargo run --release -p hoshino-cli -- serve --bind 127.0.0.1:8080
```

`serve` loads the startup model once, warms the kernels, and listens. Every
GGUF in the Hugging Face cache (`HF_HUB_CACHE`) is listed on `/v1/models`,
addressed by its file stem, and loaded on demand: a request naming a different
model drops the resident one and loads that one, so one model holds the card at
a time and the first request for a model pays the load. A request that names no
model gets the startup one. A model pulled into the cache while the server runs
shows up without a restart. Two files sharing a stem are listed as
`repo:stem`. An OpenAI client can point at it as-is:

```
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen3.5-4B-Q4_K_M","messages":[{"role":"user","content":"Hello"}]}'
```

Endpoints:

- `POST /v1/chat/completions` — messages rendered through the GGUF chat
  template (`tokenizer.chat_template`, jinja); buffered JSON or SSE deltas
  ending in `data: [DONE]`.
- `POST /v1/completions` — legacy completions; a `suffix` renders the model's
  fill-in-the-middle markers and returns only the generated middle.
- `POST /generate` — native: prompt text in, `{text, tokens, stop_reason}` out,
  or SSE with one event per token.
- `GET /v1/models`, `GET /health` (503 until warm-up finishes).

One generation runs at a time; a bounded queue answers `503` when full, and
dropping a stream cancels its job at the next token boundary. Errors share the
OpenAI `{"error":{...}}` shape.

Sampling accepts llama.cpp's OpenAI fields: `temperature`, `top_p`, `top_k`,
`min_p`, `typical_p`, `presence_penalty`, `frequency_penalty`,
`repeat_penalty`, `repeat_last_n`, `logit_bias` (object or `[token, bias]`
pairs; `false` bans), `seed`, `ignore_eos`, and `stop`. Leaving them out stays
greedy, which is what the prefix cache assumes. `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, also OpenRouter's `reasoning.effort`)
turns the Qwen think span on or off, and `reasoning_budget` or
`thinking_budget` caps it by forcing `</think>`. A closed span comes back as
`reasoning_content` with the answer in `content`.

## Service units

`systemd/hoshino.service` runs the CLI headless; `systemd/hoshino-serve.service`
runs the HTTP service. Both are journald-only with a `MemoryMax` cap.

## License

GNU Affero General Public License v3.0 only (AGPL-3.0-only). See `LICENSE`.

