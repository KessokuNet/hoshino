# hoshino

Qwen3.5-4B (Q4_K_M) inference on kikuri's RX 580 (gfx803, Vulkan/RADV).

## Workspace layout

- `core/` (`hoshino-core`) — shared front-end: `ModelArch` trait + registry types, buffer/allocator discipline (256-token grid, byte budget, warmup, staged copies), KV cache helpers.
- `gguf/` (`hoshino-gguf`) — GGUF loader, HF cache path resolution, tokenizer wiring.
- `num/` (`hoshino-num`) — pure-Rust number types: F16/BF16 (`half`), F8E4M3/F8E5M2 (`float8`), GGML block layouts (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0) as shared consts, scalar dequantization + fused Q4_K/Q8_0 matvec/matmul reference (the test oracle for the kernels; CPU only, no GPU code).
- `kernels/` (`hoshino-kernels`) — cubecl `#[cube]` kernels: quantized matvec (Q4_K/Q5_K/Q6_K/Q8_0), rmsnorm, rope, attention, gated delta-net, sampler.
- `arch-qwen35/` (`hoshino-arch-qwen35`) — `arch/qwen35.rs`: Qwen3.5 dense forward implementation of `ModelArch`.
- `arch-gemma4/` (`hoshino-arch-gemma4`) — placeholder stub for the future Gemma milestone.
- `cli/` (`hoshino-cli`) — the `hoshino` binary: args, tracing setup, benchmark entrypoint.

## Model location

Weights are read from the Hugging Face cache on the WD Blue store, never from the boot SSD:

`HF_HUB_CACHE=/mnt/scratch/hf/hub`

The default model path is `/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (repo `unsloth/Qwen3.5-4B-GGUF`, file `Qwen3.5-4B-Q4_K_M.gguf`). Pass `--model` to point at another GGUF under the same cache.

## One-token interface

```
cargo run --release -p hoshino-cli -- "your prompt" --max-tokens 1
```

The process tokenizes the prompt, runs one forward pass, samples one greedy token, prints it, and exits. It does not start a server or a chat loop.

## Recipes

- `just build`
- `just test`
- `just lint`
- `just fmt`
- `just run "prompt"`

## Service

`systemd/hoshino.service` runs the CLI headless with a `MemoryMax` cap and journal-only logging.
