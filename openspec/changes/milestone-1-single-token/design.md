# Design

## Context

Hoshino is a greenfield repository; see proposal.md for motivation. The only runtime target is kikuri: RX 580 / gfx803 Polaris with 8 GB VRAM, Fedora 45, kernel 7.3.9, Mesa 26.3.2 RADV. ROCm is excluded by observation (KFD probe hang, hipMalloc OOM at ctx >= 288), so Vulkan is the only compute path. gfx803 has no packed FP16 arithmetic, making Q4_K_M a bandwidth win, not a flop win. The strict buffer and transfer rules come from the Strata gfx803 port that already works on this card.

Verified during planning: `unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (2.74 GB) is present at `/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf`; `~/.zshenv` sets `HF_HUB_CACHE=/mnt/scratch/hf/hub` and `HF_DATASETS_CACHE=/srv/stuff/cappy/hf/datasets` on the WD Blue / CephFS stores. No llama.cpp binary is on kikuri's PATH, so the parity oracle needs its own setup task.

## Goals / Non-Goals

**Goals:**

- One CLI process, one prompt, one token, on Vulkan, with llama.cpp parity.
- Prefill at 512/1k/2k with reported timings, peak VRAM, and driver health.
- A shape-fixed execution path that never grows buffers or reads back intermediate state.

**Non-Goals:**

- HTTP service (axum + tower belongs to Milestone 2), chat UI, OpenAI compatibility, multi-model dispatch, MoE, JEPA, 9B weights.
- Runtime model downloads: weights are resolved on disk, never fetched during inference.
- Any ROCm/HIP, Python, hand-written shader, or raw Vulkan API usage in hoshino.

## Decisions

**One binary crate, small module boundaries.** `src/{cli,model,tokenizer,engine,kernels,report}.rs` behind one `Cargo.toml`; no workspace, no trait-per-model abstraction. A second model would be a new change. This keeps the "one forward path" rule visible in the code layout.

**Burn Vulkan backend with CubeCL kernels.** Use `burn` with `vulkan` and `cubecl` features and `Device::vulkan(..)` explicitly, so no backend auto-selection or desktop surface is involved. Custom math lives in `#[cube]` kernels through Burn's CubeCL re-export. `burn`'s `tracing` feature compiles backend spans, but a subscriber at `trace` level is still needed to see them. Alternatives rejected: ROCm (proven dead end here), llama.cpp FFI and Python runtimes (not pure Rust), raw `ash` and hand-written WGSL/GLSL (excluded by the brief). Pin crate versions in `Cargo.lock`; docs.rs currently shows Burn 0.22.

**Model resolution via explicit path first, hf-hub second.** The file fetched with `hf download --local-dir` lives under `HF_HUB_CACHE` but not in hf-hub's content-addressed `models--owner--name/snapshots/...` layout. M1 therefore takes `--model` pointing inside the cache (default: the verified path above) and validates that the path is under `HF_HUB_CACHE`. A repository/file mode can use `hf-hub` 1 (`HFClientSync::new()`, `download_file().filename(..).send()`), which honours `HF_HUB_CACHE`; it is an alternative resolver, not a second model mode. Reject `~/models` and other paths with an error. No model writes outside the cache at any point.

**gguf-rs for parsing, with the tokenizer-array caveat.** gguf-rs 0.1 provides `get_gguf_container`, `GGUFModel`, tensor descriptors and GGMLType, plus an optional `mmap` API. Its documented `get_gguf_container` truncates tokenizer arrays to length 3, so the loader must use `get_gguf_container_array_size` with a bound above the vocab size and fail when arrays are incomplete. mmap is for initialization-time reading only: copy needed bytes into preallocated device buffers and drop the mapping before the token path, so disk page faults cannot surface inside the measured loop. No GGUF writer or generic quant abstraction.

**`tokenizers` for prompt encoding.** Feed the GGUF token/merge arrays (or the model repo's `tokenizer.json` cached under `HF_HUB_CACHE`) into the `tokenizers` crate rather than writing a BPE pre-tokenizer. Qwen3.5 GGUFs carry a `qwen35` pre-tokenizer marker that llama.cpp maps specially; parity is enforced by a golden test of token ids for the chosen prompt, not by assuming the two encoders agree. If ids differ, the fix goes into tokenizer configuration, not into a custom encoder.

**Q4_K_M stays packed in VRAM.** Dequantize Q4_K blocks into FP32 inside `#[cube]` kernels at compute time; do not materialize a 16 GB FP32 copy of 4B weights in an 8 GB card. Activations and attention math are FP32. If FP16 is introduced later it is a storage format only, never an input to `v_fma_mix`/`fdot2` paths that gfx803 lacks. Batch is fixed at 1 for M1.

**Fixed shape and staged transfers.** At init, choose max context, derive the 256-token prefill tile shape and KV-cache size, allocate all device buffers and host staging buffers from one byte budget, then warm every kernel. Prefill processes 256-token chunks through those same buffers. Transfers go through staging buffers and are explicitly reused; no pinned-in-place transfer scheme that has wedged this card before. Sampler runs on device; the only host copy is the final token id after the last kernel completes.

**Measurement and health reporting.** Timings start after warmup and use device-scoped timing where available, otherwise host timing around submission plus synchronization at the end of the measured region, never inside prefill chunks. Report prefill ms at 512/1k/2k, allocator high-water VRAM for the run (cross-checked against driver-reported usage where the platform exposes it), and a `dmesg`/kernel-journal tail collected once after the runs. A ring timeout fails the report. Timing runs are separate from the parity run.

**Headless operation.** No window, surface, or session bus. A systemd unit starts the CLI with `MemoryMax=`, logs to stdout/stderr only (journald), writes no `/tmp` files, and works under the greeter with no desktop login.

## Risks / Trade-offs

- Qwen3.5 tokenizer parity may not follow from GGUF metadata alone (`qwen35` pre-tokenizer) → golden token-id comparison against llama.cpp before any sampler tuning; fall back to the cached `tokenizer.json` from `Qwen/Qwen3.5-4B`.
- gguf-rs is 0.1 and its truncated-array default is easy to hit → centralize parsing in `model.rs`, assert tensor count and tokenizer array lengths at load, pin the crate version.
- gfx803 compiler limits may reject an assumed CubeCL kernel pattern → keep kernels scalar FP32 and test each with a small fixture before wiring the forward path; avoid autotune during measured runs.
- 8 GB budget: 2.74 GB weights plus KV cache and staging at ctx 2048 → explicit budget check at startup, fail early with required bytes rather than oversubscribing.
- No llama.cpp on PATH → parity task provisions the reference binary outside hoshino; it is a test oracle, never a runtime dependency.
- Driver timeouts on large transfers → staged copies only, warmup before measurement, `dmesg` tail in every report; abort on the first timeout.

## Migration Plan

None: new repository, no deployed interface to preserve. The change is adopted by running the new systemd unit; rollback is disabling the unit and deleting its build artifacts.

## Open Questions

None that alter specs or tasks. Exact sampling defaults outside greedy parity, 9B layout, and the HTTP surface are future-milestone decisions.
