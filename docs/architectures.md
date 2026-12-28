# Architectures

Infr's `arch::ALL` is the list. A GGUF is dispatched on `general.architecture`,
and that string also prefixes its metadata keys. Names infr does not run are
not added here. LFM2 is one of those: it is a different model, and it is not in
that list. `qwen3next` is not either; its DeltaNet head layout is not Qwen3.5's,
and infr rejects the file rather than running it. `dory2` is the exception:
it is not in infr's set, and it does run here.

Three architectures generate:

| architecture | what runs |
|---|---|
| `qwen35` | dense Qwen3.5 / 3.6: gated DeltaNet hybrid, full attention every few layers. |
| `lfm3` | Liquid LFM3: gated short convolution or QK-norm attention (full or sliding window) per layer, interleaved RoPE, per-head sigmoid. |
| `dory2` | NVIDIA Dory 2.0: input block, a recurrent block repeated `num_loops` times, then an output block. Layers are Gated Delta Product (`M`), full attention (`*`) or squared-ReLU MLP (`-`). `--dory-loops` (env `HOSHINO_DORY_LOOPS`) overrides the loop count (the 4B file stores 4; the card recommends 2). `--dory-kv` (env `HOSHINO_DORY_KV`) is `last_loop` or `per_loop`; the 4B file's default is `per_loop`. |

`hoshino` and `hoshino serve` both load through `load_arch`. An architecture is served as soon as that function returns it; a stub is refused there, before the listener binds.

Everything else infr runs is a stub. Loading one fails with the reason in
`crates/hoshino-core/src/arch/plan.rs` instead of as an unknown architecture.

The order below is the order the missing pieces stack. A later row waits on an
earlier one.

1. **The plain block.** RMS pre-norm, separate Q/K/V, interleaved or NEOX RoPE,
   SwiGLU. `llama`, then `qwen2` (biases and the rotate-half permute), `qwen3`
   (QK-norm, no recurrent mixer), `smollm3` (rope skipped on a fixed step),
   `ernie4_5` (optional q/k/v bias). `bitnet` and `bitnet-b1.58` are this block
   plus two extra RMSNorms and ternary weights (`TQ1_0` / `i2_s`). The ternary
   formats are not an architecture of their own.
2. **A router on that block.** `qwen3moe`, `ernie4_5-moe`, `deepseek` (softmax
   MoE, ungated shared expert), `llama4` (sigmoid MoE, dense shared expert,
   iRoPE). `qwen35moe` is the running Qwen3.5 mixer with a routed expert and a
   sigmoid-gated shared expert on every layer.
3. **Gemma.** `gemma3` (sliding window, dual RoPE, GeGLU), then `gemma4`
   (per-layer dims, V-norm, softcap, freq factors). `gemma-embedding2` is that
   block run bidirectionally. `diffusion-gemma` is a diffusion loop, not another
   decoder.
4. **DeepSeek attention, which does not reuse the plain block.** `deepseek2`
   (multi-head latent attention), `deepseek32` (that, plus an indexer), and
   `deepseek4` (hyper-connections, compressed attention, hash routing). V4 is
   not a flag on V2.
5. **`qwen4exp` last.** Hyper-connections replace its norms, and it adds n-gram
   embeddings and a lightning indexer. Infr refuses to load it on Vulkan until
   those exist there too.

What `qwen4exp` has landed and what it still needs, since T-Qwen4-35B-A3B is
that architecture and its experts are what the streaming work is for:

- Landed, on the host: the per-layer n-gram embedding, the indexer's pool
  scoring, the attention's partial RoPE and its masked scores, and the
  gather that puts the head's two halves into vocabulary order.
  `Qwen4expArch` runs that trunk through
  `load_arch`. Routed experts stay mapped and are prefetched before the step
  reads the first of them. The router file pages are pinned with `mlock2`;
  an expert is pinned one at a time, not the bank. `--prefix-cache`
  resumes a qwen4exp prompt on a 256-token boundary; the stored KV is f32.
  Attention keys live in pages of 16 tokens. Past 256 hot pages the oldest
  page moves to a host spill list, and the score reads it through the block
  table. Routed expert slices stay uploaded for one full route per layer;
  a repeat of the same expert is a hit, and the run reports the counts.
  The engram table
  (`per_layer_token_embd`) stays in
  host RAM and is read by window.
- A token's hyper-connection mix, its gated DeltaNet, its FFN and its
  attention projections run on the device. The attention head norm does too.
  The indexer's query and key projections run on the device too. The device
  RoPE rotates the front of a head, and this layer rotates the tail, so that
  and the pool scores stay on the host. The head dots each packed half on
  the device and gathers the two result vectors by `output_inv_perm`. The
  FFN dots the
  routed experts with the `P5_1`, `T3_2`, `U27_1` and `U81_1` matvec, after a
  Q8 quantize of the activation. The indexer's pool scoring and the head
  gather stay on the host, so a `Qwen4expArch` report keeps `vram_peak_mb`
  at 0.
