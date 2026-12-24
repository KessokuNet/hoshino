# Proposal

## Why

Kikuri's RX 580 (gfx803 Polaris, 8 GB) has no usable ROCm path — KFD probes hang and hipMalloc fails at ctx >= 288 — so inference there has to be Vulkan-only. This milestone proves a pure-Rust Burn/CubeCL stack can load a real quantized model and emit one correct token within the card's memory and driver limits, before any service or larger model work is attempted.

## What Changes

- Add a `hoshino` CLI that resolves and reads `Qwen3.5-4B-Q4_K_M.gguf` from `HF_HUB_CACHE` (`/mnt/scratch/hf/hub`), or from an explicit path inside that cache; model weights are never written to the boot SSD or `~/models`.
- Run a single forward path: tokenizer -> prefill -> logits -> sampler -> **one token** on stdout. No HTTP server, chat UI, MoE, or JEPA.
- Use Burn's Vulkan backend with `#[cube]` kernels for quantized matmul, attention, and sampling. No Python, hand-written WGSL/GLSL, raw `ash`, or ROCm. Q4_K_M weights stay packed in device memory; FP16 is storage-only if used at all, with FP32 compute on gfx803 (no `v_fma_mix`/`fdot2`).
- Apply the gfx803 discipline proven by the Strata port: prefill in 256-token chunks, allocate every buffer once at init from an explicit byte budget, zero allocations in the token path, warm up kernels before timing, no host readbacks in the hot loop, staged copies only (no pin-in-place transfers).
- Emit a measurement report: prefill ms at ctx 512/1k/2k, peak VRAM, and a `dmesg` tail showing no ring timeouts.
- Run headless and greeter-safe with journal-only logging (no `/tmp/*.log`) and a `MemoryMax` cap; no desktop session required.
- Verify next-token parity with llama.cpp on this host for the same prompt and greedy sampling.

Explicitly out of scope (Milestone 2 and later): axum + tower service surface, OpenAI-compatible API, chat UI, multi-model support, 9B models, MoE, JEPA.

## Capabilities

### New Capabilities

- `hf-cache-model-loading`: resolving and reading a quantized GGUF model and its tokenizer data from the configured Hugging Face cache, with no writes outside it.
- `single-token-inference`: the CLI forward path that turns one prompt into one token and agrees with llama.cpp on that token.
- `bounded-vulkan-runtime`: fixed-budget, headless Vulkan execution and the prefill/VRAM/driver-health report that demonstrates it.

### Modified Capabilities

None — the repository has no existing specs.

## Impact

- New Rust workspace, CLI, and systemd unit in a currently empty repository.
- Dependencies: `burn` (`vulkan`, `cubecl`, `tracing`), `cubecl` kernels via Burn's re-export, `gguf-rs` for GGUF metadata/tensor reads, `hf-hub` for cache resolution, `tokenizers` for prompt encoding, `clap` for the CLI, `tracing` for journal output.
- External fixtures: the GGUF at `/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (already downloaded) and llama.cpp on kikuri for the parity check.
- No model-payload writes to `/home/cappy/models`, `/mnt/scratch/models`, or the boot SSD; no /tmp log files.

## Discipline Skills

`performance-optimization` (gfx803 bandwidth budget, chunked prefill, allocation-free token path), `code-simplification` (one forward path, no service or multi-model abstraction).
