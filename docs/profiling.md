# Profiling hoshino

Two profiling routes are available.

## Call tree (always on)

`hoshino` always installs `tracing-profile`'s `PrintTreeLayer`, so a call
graph is printed to stdout at process exit. Tune with
`TREE_LAYER_HIDE_BELOW`, `TREE_LAYER_RELEVANT_ABOVE`,
`TREE_LAYER_ATTENTION_ABOVE`, `TREE_LAYER_DISPLAY_UNACCOUNTED`,
`TREE_LAYER_ACCUMULATE_EVENTS`, `NO_COLOR`.

## Per-span timings (HOSHINO_LOG / RUST_LOG)

`HOSHINO_LOG=trace` (or `RUST_LOG=trace`) prints CLOSE events for every span,
including the per-step inference spans `decode:step:block:moe_ffn_device`:

```bash
HOSHINO_LOG=trace cargo run --release -p hoshino-cli -- generate ...
```

`HOSHINO_LOG` takes precedence over `RUST_LOG`. The CLI also prints aggregate
`decode_ms_per_tok`, `moe_ms_per_tok`, etc.

Printing a line per span close is a synchronous write on the thread doing
inference, and at prefill span rates it costs measurable time. Use the
in-memory sink below when the number matters more than the log.

## In-memory span totals (`HOSHINO_PROFILE=1`)

`span_time::SpanTimeLayer` (crates/hoshino-core/src/span_time.rs) is a
`tracing_subscriber::Layer` that records every span's self time in a hash map
instead of formatting it, so profiling stays free. `tracing_init` installs it
only when `HOSHINO_PROFILE` is set, and switches the fmt layer to
`FmtSpan::NONE` in that case. At exit `ProfileGuard` prints

```
span busy time (top-level 5359 ms):
  busy ms   count  per-call  span
   5356.2      11    486.9  prefill
   3784.1     440      8.6  phase_moe
   1484.0     400      3.7  phase_dense
    709.0       1    709.0  phase_ple
    836.9     440      1.9  router_gemm_sync
```

```bash
MODEL_PATH=<model.gguf> HOSHINO_PROFILE=1 HOSHINO_PHASE_SYNC=1 \
  cargo bench -p hoshino-core --bench prefill_e2e
```

Two things to know before reading those numbers.

`HOSHINO_PHASE_SYNC=1` makes `span_time::step_fence()` call `backend::sync()`
after every instrumented step, not just the four layer phases. Without it a
span around a kernel launch times only the enqueue, because cubecl-wgpu has one
wgpu queue and the work stays queued; with it, the first stall after a launch
is inside that step's own span. A span that launches work with no fence after
it reports almost nothing.

Inside `phase_dense` the steps are `dense_mix_attn`, `prefill_mixer` (and inside
it `gdn_act_q8`, `gdn_proj_qkv`, `gdn_proj_gate`, `gdn_chunk_scan`,
`gdn_proj_out`), `dense_combine_attn`, `dense_mix_ffn`. Fenced, one Qwen4
iteration splits as

```
  gdn_proj_qkv        984 ms    dense_combine_attn  632 ms
  gdn_proj_out        513      dense_mix_attn      203
  gdn_proj_gate       304      gdn_chunk_scan      166
  dense_mix_ffn       152      attention_prefill   122
```

Read those as upper bounds, not as kernel costs. A fence waits for everything
queued before it, so each step's span also carries whatever the previous step
left in flight, and a step that follows a heavy launch looks expensive.
`dense_combine_attn` is the clearest case: 440 calls averaging 1.4 ms to move
about 18 MB is 13 GB/s, ordinary for a read-modify-write elementwise pass, yet
in the fenced flamegraph it sits next to `gdn_proj_gate`, a real GEMM.

Ranking kernels against each other needs a kernel-level benchmark that times
one launch against itself (`just bench-kernels`), not a fence inside the
forward pass.

A span name shared between an `#[instrument]` attribute and a manual
`trace_span!` merges both rows and inflates one phase by another's duration.
`Trunk::prefill` had exactly that bug: the manual span at the end of the
prefill loop was also called `prefill` and doubled its row.

## Flamegraphs (`HOSHINO_FLAMEGRAPH=<path>`)

`just flamegraph out scope` runs the bench with `HOSHINO_FLAMEGRAPH=out` and
renders it. The same layer writes `out.folded` (`inferno-flamegraph`) and
`out.json`, a chrome trace that opens in Perfetto or `chrome://tracing`:

```bash
MODEL_PATH=<model.gguf> HOSHINO_PHASE_SYNC=1 just flamegraph /tmp/prefill
```

It records the first root span only, because a bench runs a dozen prefills and
400+ frames per layer name make every frame too narrow to label; set
`HOSHINO_FLAMEGRAPH_ALL=1` for every iteration. Set `HOSHINO_PHASE_SYNC=1` too,
or the graph shows one readback absorbing the whole pipeline instead of the
phase that spent the time.

## Measured Qwen4-35B-A3B prefill attribution

Qwen4-35B-A3B, IQ1_S, 241-token prompt, 40 layers, one healthy machine.
Per layer: `layer` 133.9 ms, of which `phase_moe` 94.6 ms, `phase_dense`
37.1 ms, `phase_combine` 0.4 ms; `phase_ple` runs on the single PLE layer.

What that decomposes into is the shape of the problem rather than a list of
bugs. From the GGUF header, `embedding_length` 2048, `expert_feed_forward_length`
512, `expert_count` 256, `expert_used_count` 8, so prefill runs

```
3 projections x 512 x 2048 x 2 x 8 experts x 241 tokens x 40 layers = 485 GFLOP
```

of IQ1_S expert math. llama.cpp does the same 485 GFLOP in 3.21 s (151
GFLOP/s); hoshino's healthy 3.55 s is 137 GFLOP/s, inside the 85-156 GFLOP/s
band this repo's IQ codecs measure at. The expert math is the prefill, and it
runs at what scalar IQ1_S decoding costs on a card with no `dp4a`.

The rest is mostly PCIe. Expert banks are mmap'd host memory that gets staged
into a device slab batch by batch (`stage_slab`), about 4.3 GB per prefill at
the ~5 GB/s cubecl write path, roughly 0.86 s. Staging and GEMM cannot overlap
because both land on that one wgpu queue, and cubecl does not expose a second
one, so double-buffering or a background copy thread only adds contention.
`docs/hardware.md` covers the large-BAR setting that removes the staging bounce
under this copy.

That bound is why the cheap-looking levers measured flat or worse, each in its
own experiment: a device-side top-k instead of a host readback, one grouped
launch per projection instead of one per expert, four GEMM shapes for the
router, upload piece sizes from 64 KiB to 4 MiB, expert batch 8/16/32/64/128,
and a branch-free `iq1_code`. Only the last two rounds of wins were real, and
they were in the PLE: projecting `key_w`/`value_w` on the GPU instead of per
token on the CPU took prefill from 4.36 s to 3.55 s.

## Emulated instructions on gfx803, and what they cost

A prefill kernel that looks cheap in Rust can expand into a long sequence once
the backend substitutes a polyfill, so the decode path was audited for exactly
that. Three findings, one of them measured rather than assumed.

**`dp4a` is a polyfill here, and that is fine.** `cubecl-core`'s
`frontend/operation/dp4a.rs` lowers to a real packed dot product on CUDA and to
`dp4a_polyfill` (frontend/polyfills.rs:278) on Vulkan targets without one. The
polyfill sign-extends both operands byte by byte, so it looks like a 4x waste.
It is not, where the codes are already `i32`: `pack_i8x4` followed by that
extraction is pure bit arithmetic on the same value, so the optimiser folds the
round trip to nothing. Rewriting `dot_bytes_iq1` to pair the codes straight
with the activation bytes measured 5.42 s against a 5.14 s baseline and was
reverted; the change is in the tree's history, not in it.

**f16 to f32 goes through hardware.** `f16_bits_to_f32`
(crates/hoshino-num/src/cube.rs:34) casts through `half::f16` so the backend
emits `v_cvt_f32_f16`. The hand-unpacked sign/exponent/mantissa version it
replaced was a branchy fifteen-instruction sequence running once per q-word,
which is why that file documents the constraint at the top.

**Byte addressing is already word addressing.** A byte index into a storage
buffer becomes a scalar load plus a shift per byte on this card, so blocks
reach the kernels as `&[u32]` with `word_at`'s funnel shift for the formats
whose block base is not word aligned. IQ1_S reads at `base + 2 + chunk * 4`,
a word multiple, so it takes the aligned branch and never funnel-shifts.

What has not been addressed is 64-bit integer arithmetic. Every offset in the
decode path is `usize`, which is 64-bit on the device, and this card runs
64-bit integer ops below its 32-bit rate. Narrowing the inner offsets to `u32`
is the next audit, and unlike the `dp4a` idea it changes real instruction
selection rather than only the spelling of the same ops.

## Where the two reference ports sit

Nothing above needs asm on Vulkan, but the packed two-product multiply does: SPIR-V
has no such instruction. The HIP side therefore lowers `gpu_asm!` to a call of a
`__device__` helper (`third_party/cubecl-cpp/src/hip/asm.rs`), the helpers for the
GCN instructions hoshino uses are in that backend's `hip/extension.rs`, and the
cube wrappers are `crates/hoshino-kernels/src/gcn.rs`:
`v_mad_i32_i24`, `v_sad_u8`, `v_bfe_i32`/`u32`, `v_lshl_add_u32` and `v_perm`.
`crates/hoshino-kernels/examples/gcn_check.rs` builds with
`--features rocm` and compares each against host arithmetic on the card, including
the packed two-int8-rows-in-one-operand form.

The gfx803 port of Strata is `/home/cappy/Projects/strata-gfx803`, and its
`results/0242-native/SUMMARY.md` prices the whole design on this class of
card, IQ3_S with int8 KV cache on an RX 580:

```
| none of ours (`normal` mode)                            | 231.7 tok/s |
| matrix and int8 expert kernels                          | 283.6 tok/s |
| plus the one-pass attention kernel (`performance` mode) | 301.5 and 302.1 tok/s |
```

Read those rows together: the stock engine already runs 231.7 tok/s at 8k
prompt, so 77% of their prefill speed is not a kernel at all. That is the
number to beat, not 302. Their own kernel gain is the top 23%, and it buys
their fastest mode, not the order of magnitude.

`/home/cappy/Projects/strata-gfx803/patches/strata-v0.2.42-gfx803-kernels.patch`
is the q8/int8 expert path on Polaris, and its comments state the mechanism
and the gate:

```c
// codes of two entries travel in one operand, a0 + (a1 << 16) (|a| <= 127: fits 24 bits signed), and one v_mad_i32_i24 makes both products.
__asm__("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
__host__ __device__ constexpr bool i8p_type(int t) { return t == 18 || t == 21; }
```

`t == 18` is IQ3_XXS and `t == 21` is IQ3_S; IQ1_S is 19 and is absent, so
their gfx803 port cannot help our model as it stands. The patch also gates on
`std::strncmp(p.gcnArchName, "gfx803", 6) == 0`, which is why none of it runs
by default.

## The remaining lever, and why it is kernel math

`/home/cappy/Projects/Strata/engine/src/kernels/cuda/iq_kernels.cu:1477`
implements IQ1_S as `Split<19>`, splitting the codec into a `load` that
expands a block once into `{ int g[8]; float delta; int sc; float dw; }` and
an `apply` that dots that expanded form against q8_1 activations with eight
`ggml_cuda_dp4a` calls plus one for the byte sum, settling as
`d * sc * (sumi + delta * sumy)`. Their Polaris patch goes further and packs
two activation codes into one 24-bit operand so a single `v_mad_i32_i24`
produces both products, which is how they get IQ3_S expert math on gfx803
without byte dots. `i8p_type(t)` there accepts only IQ3_XXS(18) and IQ3_S(21),
so IQ1_S has no packed-integer path in their tree either: bringing it to
hoshino means writing one, and verifying it against `just test-num`.
