# hoshino

## Project Overview

A pure-Rust inference engine for quantized GGUF models on legacy GPUs
(Vulkan/RADV on GCN-class cards without packed FP16 math). Weights stay packed
in VRAM and kernels dequantize on the fly in scalar FP32.

> Keep this root file lean. It loads into every agent turn — verbose doctrine
> buries the rules the model must follow (signal dilution). Route per-file and
> task-specific detail into the directory `AGENTS.md` tree and `docs/`; keep
> only always-on doctrine here.

## Code Instructions

Behavioral guidelines to reduce common coding mistakes. Bias toward caution over
speed. For trivial tasks, use judgment.

### 1. Think Before Coding

- State assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- Never speculate about code you have not opened: read the specific file.
- Before any major change, confirm the plan.

### 2. Simplicity First

- Minimum code that solves the problem. Nothing speculative.
- No features beyond what was asked; no abstractions for single-use code.
- No error handling for impossible scenarios.
- DRY: extract a shared helper when a pattern repeats; don't pre-extract for one call site.

### 3. Surgical Changes

- Touch only what you must. Match existing style.
- Don't refactor things that aren't broken.
- Remove imports/variables your changes made unused; leave pre-existing dead code (mention it).
- Every changed line traces directly to the request.

### 4. Goal-Driven Execution (TDD)

- Turn tasks into verifiable goals with explicit success criteria.
- Write or update tests first, verify they fail, then write the minimal implementation to pass.
- For multi-step tasks, state a brief plan with a verify step each.

### 5. Communication

- Give a high-level explanation of what changed — don't dump diffs without summary.

### 6. Finished slices

A slice is one logical change that builds and whose tests pass. Commit it as
soon as it is done, then push the current branch, before starting the next
slice. One slice per commit, so `git bisect` can land on it. Do not batch
unrelated work, and do not leave a finished slice uncommitted. The commit and
push steps are in the `hoshino-style` skill.

## Local environment

Machine-specific setup (model path, HF cache, GPU, ops rules) lives in
`.agents/private/` on the host. It is gitignored: read it there, never copy it
into tracked files.

## Commands

```bash
cargo test -p hoshino-num                       # quant block oracle (fast, CPU only)
cargo test -p hoshino-text -p hoshino-chat       # tokenizer + chat template
cargo test -p hoshino-kernels                    # incl. the #[ignore]d GPU-vs-oracle test
cargo test --workspace                           # full suite
cargo build --release --workspace                # build (systemd-run MemoryMax + pueue on shared hosts)
```
