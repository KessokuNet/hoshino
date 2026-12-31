# hoshino

A pure-pure-Rust inference engine for legacy GPUs powered by [Burn](burn.dev) and CubeCL
## Usage

```
hoshino generate --model <model.gguf> "your prompt"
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
servable GGUF in the Hugging Face cache (`HF_HUB_CACHE`) is listed on
`/v1/models` under `repo:QUANT` — the same shape `--repo` takes, so a listed id
can be handed straight back — and loaded on demand: a request naming a different
model drops the resident one and loads that one, so one model holds the card at
a time and the first request for a model pays the load. A request that names no
model gets the startup one. A model pulled into the cache while the server runs
shows up without a restart. `--slots N` keeps up to N models resident and
unloads the least recently used when a new one arrives; the default of one
always drops the previous model. `--context 0` (the default) takes the window
from the GGUF, capped at 4096 tokens — the training length of the 4B models is
262144, which will not fit a card.

The list holds models, not files: a sharded model appears once, under the first
shard a loader opens, and the companion files a repo ships next to a model — the
`mmproj` vision projectors and the `dflash`/`mtp`/`eagle3`/`dspark` drafters —
are left out, since none of them can be served on its own. Two quants of one
repo that share a tag are told apart by their whole file name.

An OpenAI client can point at it as-is:

```
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"unsloth/Qwen3.5-4B-GGUF:Q4_K_M","messages":[{"role":"user","content":"Hello"}]}'
```

Endpoints:

- `POST /v1/chat/completions` — messages rendered through the GGUF chat
  template (`tokenizer.chat_template`, jinja); buffered JSON or SSE deltas
  ending in `data: [DONE]`.
- `POST /v1/completions` — legacy completions; a `suffix` renders the model's
  fill-in-the-middle markers and returns only the generated middle.
- `POST /generate` — native: prompt text in, `{text, tokens, stop_reason}` out,
  or SSE with one event per token.
- `POST /completion` — llama-server's completion endpoint, which is what
  SillyTavern drives: string, token-list and batched prompts, raw logits
  probabilities under `n_probs`, llama's stop-string semantics (`stop_type` /
  `stopping_word`, text cut mid-token, token lists trimmed), streamed progress
  frames and no `[DONE]`.
- `GET /props`, `GET /slots` — llama-server's view of the model and its context.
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

## Hardware

`docs/hardware.md` covers the two settings that decide throughput on a GCN
card: VRAM headroom, and a large BAR so expert uploads land in VRAM instead of
through a staging buffer. The second one normally needs Above 4G Decoding plus
`amdgpu.rebar=1`; the doc has the commands and what the aperture does not fix.
Work that changes how hoshino spends its time is written up in
`docs/profiling.md`.

## Service units

`systemd/hoshino.service` runs the CLI headless; `systemd/hoshino-serve.service`
runs the HTTP service. Both are journald-only with a `MemoryMax` cap.

## License

GNU Affero General Public License v3.0 only (AGPL-3.0-only). See `LICENSE`.

