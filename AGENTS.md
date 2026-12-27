# hoshino

## Project Overview

A pure-Rust inference engine for quantized GGUF models on legacy GPUs
(Vulkan/RADV on GCN-class cards without packed FP16 math). Weights stay packed
in VRAM and kernels dequantize on the fly in scalar FP32.

> Keep this root file lean. It loads into every agent turn — verbose doctrine
> buries the rules the model must follow (signal dilution). Route per-file and
> task-specific detail into the directory `AGENTS.md` tree and `docs/`; keep
> only always-on doctrine here.

## Local environment

Machine-specific setup (model path, HF cache, GPU, ops rules) lives in
`.agents/private/` on the host. It is gitignored: read it there, never copy it
into tracked files.

## Commands

```bash
cargo fmt --check                               # formatting gate
cargo clippy --workspace -- -D warnings          # lint gate (uses clippy.toml)
cargo test -p hoshino-num                       # quant block oracle (fast, CPU only)
cargo test -p hoshino-text -p hoshino-chat       # tokenizer + chat template
cargo test -p hoshino-kernels                    # incl. the #[ignore]d GPU-vs-oracle test
cargo test --workspace                           # full suite
cargo build --release --workspace                # build (systemd-run MemoryMax + pueue on shared hosts)
```
