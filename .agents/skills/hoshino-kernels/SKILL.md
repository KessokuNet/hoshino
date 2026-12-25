---
name: hoshino-kernels
description: Writing cubecl #[cube] kernels for hoshino on gfx803 (RX 580, Vulkan/RADV) — wavefront-sized workgroups, word-addressed weights, Q8 activation dot products, plane reductions, and the cubecl 0.11 limitations to work around. Use when adding or changing a kernel in crates/hoshino-kernels or a device type in crates/hoshino-num.
---

# hoshino kernels (gfx803, Vulkan/RADV)

## Hardware facts that shape every kernel

- A GCN wavefront is 64 lanes; a workgroup of 64 is one wavefront. One plane
  per output row (matvec) or per head (norm/attention) keeps reductions in
  `plane_sum` with no shared memory.
- No packed FP16 math: compute is scalar FP32 or integer.
- A workgroup of 64 lanes fills only 40% of a CU (16 workgroups/CU cap), so
  matvec workgroups run `ROWS_PER_GROUP = 4` rows (CubeDim `64 * 4`). One
  64-lane plane per row is still the mapping inside the workgroup.
- Vulkan caps one dispatch dimension at 65535 workgroups. Spill rows onto the
  grid's y axis: `row = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X`.

## Reading weights

- Weights reach kernels as `&[u32]`, never `&[u8]`: byte indexing lowers to a
  scalar load plus shift per byte.
- Block bases are word aligned only when the block size is a multiple of 4
  (Q4_K 144, Q5_K 176). Q6_K (210), Q8_0 (34) and Q4_0 (18) use
  `hoshino_num::cube::word_at`, which funnel-shifts across two words. Weight
  uploads are padded one word past the tensor end for that read.
- Load a lane's slice with the format's word type (`load_q4k_word` etc.) rather
  than unpacking the whole block into scratch arrays.

## Reading activations

- Activations are Q8-quantized once per layer (`Ops::quantize_q8`): int8 values
  sign-extended into `i32` lanes plus one f32 scale per 32-element block.
- `dot_q8` accumulates `sum(q*y)` and `sum(y)` as integers and applies the
  block's super-scale/min to the sums, never per element.
- The activation row is `&[Vector<i32, Const<4>>]`; read four elements per load
  and unroll with `#[unroll]` + `v.extract(k)`. Scalar per-element activation
  loads were the measured bottleneck, not the arithmetic.

## cubecl 0.11 pitfalls (hit and verified here)

- `#[derive(CubeType)]` structs cannot hold fixed-size arrays (`[T; N]`) — use
  scalar fields (or `Array<T>`, which costs a local allocation per block).
- Mutable tuple destructuring (`let (mut a, mut b) = (0, 0)`) compiles on the
  host and then fails IR verification at launch with `Expected operand type
  cube.ptr, but found builtin.integer`. Use one `let mut` per line.
- `f32::max` does not exist in cube code; write `if a > b { a } else { b }`.
- Kernel arguments: pass element counts to `arg(handle, len)` matching the
  declared element type (words for `&[u32]`, vectors for
  `&[Vector<i32, Const<4>>]`).

## Testing and measuring

- Every device type is checked against the plain-Rust oracle by an
  `#[ignore = "needs Vulkan GPU; ..."]` test in `hoshino-kernels::quant::tests`;
  run it with `--ignored` after checking the GPU is idle.
- Timings come from the bench examples: `gemmbench <model.gguf>` (per-matvec
  ms and GB/s), `phasebench <ctx>` (per-op decode timings), `readbench
  <model.gguf>` (raw word-stream roofline — the number to compare against).
- On this host run benchmarks through
  `systemd-run --user --pipe --wait -p MemoryMax=12G -p WorkingDirectory=$PWD -E PATH="$PATH" cargo run --release ...`.
- The card's DPM state changes the roofline by an order of magnitude; read
  `/sys/class/drm/card*/device/pp_dpm_{sclk,mclk}` before drawing conclusions.
- A kernel or perf change that has been checked is a finished slice. Commit and
  push it, with both numbers in the body, before the next kernel change. The
  steps are in the Commits section of `hoshino-style`.
