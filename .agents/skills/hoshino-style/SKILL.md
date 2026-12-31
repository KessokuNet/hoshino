---
name: hoshino-style
description: hoshino's programming style — crate and module layout, typed device views instead of raw byte slicing, doc comments that give the reason, measured perf commits, and no host-specific detail in tracked files. Use when adding crates, modules, block formats, kernels or docs to hoshino.
---

# hoshino programming style

This project is a specialized inference engine for legacy GPUs (Vulkan/RADV,
gfx803), not a generic runner. Design choices follow from that; say the
hardware reason in a comment when you encode one.

## One responsibility per crate

Each crate owns exactly one concern, and a change that blurs that split is a
change to the split, not a shortcut. The current boundaries:

| crate | owns |
|---|---|
| `hoshino-gguf` | parsing the GGUF container: tensor table, metadata, vocab/merge/chat-template *accessors*. Nothing else. |
| `hoshino-hub` | the model store: resolving a model spec and downloading through the HF Hub client and its cache/env contract. |
| `hoshino-text` | turning text into token ids (the BPE tokenizer built from GGUF vocab metadata). |
| `hoshino-chat` | turning messages into prompt text (GGUF chat templates via minijinja). |
| `hoshino-num` | number types, quantized block formats (per-format modules), the `QuantFormat` descriptor, host oracle + `#[cube]` word types. |
| `hoshino-kernels` | the `#[cube]` kernels and their launch wrappers. |
| `hoshino-core` | the model architectures, forward pass, buffer discipline. |
| `hoshino-cli` | the binary: `run`, `serve`, HTTP API. |

So: GGUF parsing never learns about the Hub, the cache, tokenization or prompt
rendering; chat templating never reads a GGUF byte itself; a download never
knows what a tensor is.

## One mechanism per concern

The same rule applies inside `hoshino-core`: state, memory and cache machinery
is a shared module that every architecture composes, never a per-arch copy.
When a second architecture needs something the first one grew privately, lift
it into the shared module in the same change instead of duplicating it.

| module | owns |
|---|---|
| `crates/hoshino-core/src/kv.rs` | the paged KV pool: allocation, block spans, slot tables, restore. |
| `crates/hoshino-core/src/prefix.rs` | prefix snapshots and their store: capture, key, warm entries, RAM/disk budgets. |
| `crates/hoshino-core/src/stepped.rs` | what a resident state holds, so the next prompt can be recognised as a continuation of it. |
| `crates/hoshino-core/src/resident.rs` | keeping a loaded model's weights and state alive across requests. |

An architecture implements what is genuinely its own — projections, attention,
router, head — and calls the shared mechanism for the rest. A parameter that
two architectures need (`cpu_expert_layers`, prefix directory, context length)
travels through `TrunkConfig`, not through a new per-arch field.

## Layout

- Workspace crates live under `crates/hoshino-*`. Model architectures are
  modules inside `hoshino-core` (`crates/hoshino-core/src/arch/qwen35.rs`,
  `gemma4.rs`), not separate crates.
- A tensor's format is a `hoshino_num::QuantFormat` value, not a bare `ggml_type` number: it carries the block geometry (`block_elems`, `block_bytes`, `row_bytes`, `row_words`, `row_vectors`) so kernels and launch code never re-derive sizes from magic constants. Add a format by adding a `QuantFormat` constant and its block module.
- One module per concept: a quantized block format is
  `crates/hoshino-num/src/blocks/<format>.rs` holding its layout constants,
  the plain-Rust `dequant_*` oracle and the `#[derive(CubeType)]` device word
  type. Shared device helpers stay in `crates/hoshino-num/src/cube.rs`.
- Kernels live in `crates/hoshino-kernels/src/ops.rs` with a matching launch
  wrapper in `Ops`. Scratch/benchmark harnesses are `examples/` under the crate
  they exercise (`gemmbench`, `phasebench`, `readbench`).

## Types before bytes

- A kernel never indexes raw `&[u8]` weight bytes. Add a `#[derive(CubeType)]`
  value type that exposes exactly what a lane reads, and keep the plain-Rust
  oracle as the reference the kernel is tested against.
- Layout constants are defined once in the format module and imported by both
  the oracle and the device code.
- Make invalid states hard: explicit `usize::cast_from` / `u32::cast_from`
  conversions, typed constants, no `as` shortcuts.

## Kernel and codec shape

- Don't dequantize an op when a fused unpack-and-dot can serve it
  (`dot_q8`, `pq2_word_dot`); materialized f32 weight slices are
  bootstrap-only.
- Per-codec decoders in `hoshino-num` are tiny pure functions
  (`unpack_block`, `slice_dot`, `apply_scale`); the arch/kernel layer
  composes them. No monolithic decode-everything functions.
- Batch at layer/expert-group granularity: one batched pass over a token's
  routed experts, not per-expert one-off calls.
- Parallelize independent work: host block decode spans cores; no serial
  scalar loops in hot paths.

## Comments

- Every type and kernel gets a doc comment that says *why* — the hardware fact,
  the layout math, or the measured cost that made it this way.
- Inline comments only where the code cannot say it. No investigation history,
  no "the old code did X", no restating the line below.
- If a comment no longer matches the code, fix or delete it in the same change.

## Measurement before and after

- Performance work is not done until it is measured: extend a bench example
  and use the justfile recipes (`just bench-prefill`, `just profile-prefill`,
  `just bench-kernels`); run before and after on the GPU and put both numbers
  in the commit body.
- Prefer the smallest change that moves the measured number; report what is
  still on the table instead of guessing further.

## Profiling

- Split code into small, focused functions whenever possible — even single-use stages — so each stage can carry `#[tracing::instrument]` and profiles read as named functions instead of ad-hoc scoped spans. `in_scope` is the fallback for a block that genuinely cannot be its own function.
- Time work with tracing spans, never hand-rolled `Instant` accumulators or
  profile structs threaded through the model. Put `#[tracing::instrument]` on
  the functions that do the work (step, block, MoE FFN, head); for a section
  that is not a function, run it inside `tracing::trace_span!("name").in_scope(|| { ... })`
  instead of holding an `.entered()` guard and dropping it by hand. `in_scope`
  keeps the span's lifetime tied to the closure and avoids the enter/drop
  dance. Never hold an `Entered`/`EnteredSpan` guard across an `.await`.
- Reports and benches read span aggregates from the tracing subscriber (the
  CLI's `SpanTimeLayer`) instead of adding timing fields to `GenReport` or
  other shared types. The same spans are then what the logs and Tracy show.
- Scope a measurement to the phase under study with a parent span (e.g.
  `decode`), so prefill and warmup spans are excluded without ad-hoc counters.
- Instrument attributes to use on hot functions:
  - `skip_all` (or `skip(self, ...)`) to avoid Debug-printing tensors/buffers;
    add back only cheap identifiers via `fields(...)`.
  - `fields(pos, layer, ...)` and dotted fields (`hc.mix`, `http.uri`); use
    `field::Empty` plus `span.record("name", &value)` / `record_all!` for
    values computed mid-function (results, counts, bytes).
  - `%x` / `?x` in both macros and `fields(...)` to pick Display vs Debug.
  - `ret` / `ret(Display)` and `err` / `err(Debug)` on `Result`-returning
    functions so outcomes are recorded automatically; `ret(level = ...)` /
    `err(level = ...)` to tune verbosity.
  - `parent = None` for a fresh root, `parent = &self.span` to nest under a
    stored span, `follows_from = ...` for causal (non-parent) links.
  - `name = "..."`, `target = "..."`, `level = "trace"|"debug"|...` to keep
    the trace tree readable and filterable.
- Async/threads: use `#[instrument]` on `async fn` or `.instrument(span)` on
  futures; use `span.or_current()` when propagating to spawned tasks/threads so
  a disabled child still inherits its parent.
- Levels: per-step inference and GPU/device spans are `trace` (including
  `#[tracing::instrument(..., level = "trace")]` and `trace_span!`); `info`
  is for one-off phases such as model load and warmup. Per-token `info`
  spans flood stderr and break streaming output, so rely on the tracing
  filter at `trace` for profiling detail. Use `target:` to categorize
  (e.g. `"hoshino::moe"`).
- Prefer `in_scope` for sync sections and `#[instrument]` for functions; use
  `entered()` only when the guard must outlive the construction expression, and
  never send an `EnteredSpan` across threads.

  Example:

  ```rust
  #[tracing::instrument(skip_all, level = "trace", fields(pos, tok))]
  pub fn step(&mut self, token: u32, pos: usize, state: &mut TrunkState) -> Result<u32, String> {
      let mixed = self.forward_trunk(token, pos, state)?;
      let tok = tracing::trace_span!("head").in_scope(|| self.head.greedy_device(&mixed, &self.head_dev))?;
      tracing::Span::current().record("tok", tok);
      Ok(tok)
  }
  ```

  For a block of work that is not its own function:

  ```rust
  let out = tracing::trace_span!("moe_route_sync").in_scope(|| backend::read_f32(&router_t, n))?;
  ```

  For a Result-returning leaf:

  ```rust
  #[tracing::instrument(skip_all, err, ret)]
  fn read_f32(buf: &Tensor, n: usize) -> Result<Vec<f32>, String> { ... }
  ```

  More patterns:

  ```rust
  use tracing::{field, instrument, trace_span};

  // Display vs Debug sigils, dotted field, empty field recorded later.
  #[instrument(skip_all, level = "trace", fields(layer, out_dim, in_dim, ms = field::Empty))]
  pub fn matvec(&mut self, x: &Tensor, w: &Weights) -> Result<Tensor, String> {
      let span = tracing::Span::current();
      let y = trace_span!("matvec_kernel", %w.name, ?x.shape).in_scope(|| w.dot(x))?;
      span.record("out_elems", y.len());
      Ok(y)
  }

  // Constant as field name, quoted/reserved names, local shorthand.
  const OP: &str = "decode";
  #[instrument(skip_all, level = "trace", fields({OP} = "step", "type" = "fwd", user))]
  pub fn step(&mut self, user: &str) -> Result<u32, String> { ... }

  // Parent / follows_from / or_current for spawned work.
  #[instrument(skip_all, level = "trace", parent = &self.span)]
  pub fn block(&mut self, layer: usize) -> Result<(), String> { ... }

  pub fn spawn_decode(&self, cause: tracing::span::Id) {
      let span = trace_span!("decode_task").or_current();
      // causal, not parent:
      span.follows_from(cause);
      std::thread::spawn(move || span.in_scope(|| { /* ... */ }));
  }

  // Async function: span enters/exits on every poll.
  #[instrument(skip_all, fields(req_id))]
  pub async fn serve(&self, req_id: u64) -> Result<(), String> {
      let v = self.compute().await?; // span correctly suspended across await
      Ok(v)
  }

  // record_all! for several late values at once.
  pub fn finish(&self) {
      let span = tracing::trace_span!("finish", a = field::Empty, b = field::Empty);
      let _e = span.entered();
      record_all!(span, a = ?self.a, b = %self.b);
  }
  ```

## Repository hygiene

- Machine-specific facts (model paths, caches, GPU, ops rules, oracle server)
  belong in gitignored `.agents/private/`, never in `README.md`, `AGENTS.md`,
  examples or tests. Tracked files point at that directory instead.
- Delete stale harness scaffolding and boilerplate outright rather than keeping
  it "for reference".
- Keep `AGENTS.md` lean; per-file detail goes in a directory `AGENTS.md` or
  `docs/`.

## Commits

A finished slice is committed and pushed before the next one starts. A slice is
one logical change: it builds, and the tests that cover it pass. Leaving several
slices in the working tree makes `git bisect` land on a mix of them.

- Conventional Commits: `<type>(<scope>): <subject>`. The body states the
  problem, the change, and, for performance work, the measured before and after.
  `BREAKING CHANGE:` goes in the footer.
- No attribution trailers — model routing means the author is not the model.
- Commit only the files in that slice. Leave unrelated dirty files alone.
- Push the current branch to `origin` immediately after the commit. This repo
  lands on the branch it is already on, including `main`. No pull requests.
- Do not force-push or rewrite history unless asked.
- Never commit secrets, `.agents/private/`, or build output.

## Rust specifics

`~/.agents/skills/rust-cappy/SKILL.md` (invoke with `/rust-cappy`) records this
author's Rust conventions on top of the `rust-skills` catalog — errors, module
naming, comment hygiene, test naming, fmt/clippy/test order. It wins over
anything here that repeats it.
