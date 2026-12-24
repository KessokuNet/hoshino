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
  copies), and the architectures under `src/arch/` (`qwen35.rs`, `gemma4.rs`
  stub).
- `crates/hoshino-gguf` — GGUF loader, model path resolution, tokenizer wiring.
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

## Service

`systemd/hoshino.service` runs the CLI headless with a `MemoryMax` cap and
journal-only logging.
