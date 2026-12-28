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
just fmt-check                                  # formatting gate
just lint                                       # lint check (uses clippy.toml)
just test-num                                   # quant block oracle (fast, CPU only)
just test-text                                  # tokenizer + chat template
just test-kernels                               # incl. the #[ignore]d GPU-vs-oracle test
just test                                       # full suite
just build                                      # build (systemd-run MemoryMax + pueue on shared hosts)
MODEL_PATH=<eq1.gguf> just bench-prefill        # end-to-end prefill throughput
MODEL_PATH=<eq1.gguf> just profile-prefill      # tracing span profile via --profile-time
just bench-kernels                              # kernel-level prefill benchmark
```
