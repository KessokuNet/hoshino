# hoshino

A pure-Rust inference engine for quantized GGUF models on legacy GPUs:
Vulkan/RADV on GCN-class cards that have no packed FP16 math (the reference
target is an RX 580, gfx803). Weights stay packed in VRAM; kernels dequantize
on the fly in scalar FP32.

Machine-specific setup (model path, caches, GPU, ops rules) is not in this
repository: see `.agents/private/` on the host.

## Workspace layout

- `crates/hoshino-core` — front-end: `ModelArch` trait and report types,
  buffer/allocator discipline (256-token grid, byte budget, warmup, staged
  copies), and the architectures under `src/arch/`. `qwen35`, `lfm3` and
  `dory2` generate; the rest of infr's set is a stub, listed in
  [`docs/architectures.md`](docs/architectures.md).
- `crates/hoshino-gguf` — GGUF parsing only: tensor table, metadata, vocabulary
  and chat-template accessors.
- `crates/hoshino-hub` — the model store: resolves `--model` paths or
  `owner/name` repo ids and downloads through the official `hf-hub` client, so
  the Hub's own env contract (`HF_HUB_CACHE`, `HF_HOME`, `HF_ENDPOINT`,
  `HF_TOKEN`, `HF_HUB_OFFLINE`) applies unchanged.
- `crates/hoshino-text` — the BPE tokenizer built from GGUF vocabulary metadata.
- `crates/hoshino-chat` — chat prompt rendering: GGUF chat templates (jinja) and
  the OpenAI-shaped message type.
- `crates/hoshino-num` — number types and GGML block formats: F16/BF16
  (`half`), F8E4M3/F8E5M2 (`float8`), and one module per quantized format
  (`blocks/q4_k`, `q5_k`, `q6_k`, `q8_0`, `q4_0`) holding its layout constants,
  a plain-Rust `dequant_*` test oracle, and the `#[derive(CubeType)]` word type
  the kernels read a lane's slice of a block through.
- `crates/hoshino-kernels` — cubecl `#[cube]` kernels: quantized matvec
  (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0), rmsnorm, rope, attention, gated delta-net,
  sampler.
- `crates/hoshino-cli` — the `hoshino` binary: args, tracing setup, benchmark
  entrypoint.

## Usage

```
cargo run --release -p hoshino-cli -- "your prompt" --max-tokens 1
```

The process tokenizes the prompt, prefills it, generates greedily, prints the
text and a JSON timing summary, and exits. It does not start a server or a chat
loop. `--help` lists the model-path, context and warmup options.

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
