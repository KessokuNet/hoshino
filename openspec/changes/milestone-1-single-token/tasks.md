# Tasks

## 1. Project scaffold and runtime envelope

- [x] 1.1 Create the single Rust binary crate with pinned `burn` (`vulkan`, `cubecl`, `tracing`), `gguf-rs`, `hf-hub` (`blocking`), `tokenizers`, `clap`, and `tracing` dependencies; verify `cargo check` succeeds on kikuri and `Cargo.lock` records the resolved versions.
- [x] 1.2 Add a `justfile` with `build`, `test`, `lint`, `fmt`, and `run` recipes plus a README naming the HF cache path and the one-token interface; verify `just --list` shows every recipe.
- [x] 1.3 Add a systemd unit with `MemoryMax`, journal-only stdout/stderr, and no desktop dependencies; verify `systemd-analyze verify` accepts the unit.

## 2. Model and tokenizer loading

- [x] 2.1 Implement model path resolution that defaults to `/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf`, accepts `--model` only under `HF_HUB_CACHE`, and rejects `~/models` and other paths; verify path unit tests cover accepted, explicit, and rejected cases.
- [x] 2.2 Implement GGUF parsing with `get_gguf_container_array_size`, Q4_K_M/architecture validation, and an init-only mmap read; verify an integration test loads the real 2.74 GB file and asserts its tensor count and quantization.
- [x] 2.3 Wire `tokenizers` to the GGUF token/merge arrays with a cached `tokenizer.json` fallback for the `qwen35` pre-tokenizer; verify a golden test reproduces the token ids of the parity prompt with no partial-vocabulary encoding.

## 3. Vulkan forward path with fixed buffers

- [x] 3.1 Initialize `Device::vulkan(..)` and allocate the byte-budgeted buffer set (weights, KV cache, 256-token staging) before tokenization; verify a ctx-2048 startup reports a high-water mark inside the budget and an oversized context fails with byte counts.
- [ ] 3.2 Implement the `#[cube]` Q4_K_M dequantize/matmul kernel in FP32 and a small scalar FP32 reference test; verify `cargo test` passes the kernel fixture on gfx803.
- [ ] 3.3 Implement 256-token chunked prefill with KV cache and staged copies; verify a 2k prompt runs as eight chunks with no allocation or host readback during the chunks.
- [ ] 3.4 Implement attention and greedy sampling on device with a single final token-id copy; verify a short prompt emits exactly one token and the process exits without binding a socket.

## 4. Parity, measurement, and headless acceptance

- [ ] 4.1 Provision llama.cpp on kikuri as a test oracle outside this repository; verify `llama-cli --version` runs and record the build path in the README.
- [ ] 4.2 Run the same prompt and greedy sampling through llama.cpp and the CLI; verify both next token ids match, and that a deliberate mismatch makes the parity test fail with both ids.
- [ ] 4.3 Implement warmup and the measurement mode; verify one report contains warmed prefill ms at 512/1k/2k, peak VRAM for the run, and a `dmesg` tail with no ring timeouts, and that an injected timeout line fails the report.
- [ ] 4.4 Start the systemd unit with no desktop session; verify the journal contains the token and report, `MemoryMax` is enforced, and no `/tmp/*.log` file was created.
