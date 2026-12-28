# Architectures

`load_arch` dispatches on `general.architecture` in the GGUF.

| architecture | what runs |
|---|---|
| `qwen35` | dense Qwen3.5 / 3.6: gated DeltaNet hybrid, full attention every few layers. |
| `lfm3` | Liquid LFM3: gated short convolution or QK-norm attention (full or sliding window) per layer, interleaved RoPE, per-head sigmoid. |
| `dory2` | NVIDIA Dory 2.0: input block, a recurrent block repeated `num_loops` times, then an output block. Layers are Gated Delta Product (`M`), full attention (`*`) or squared-ReLU MLP (`-`). `--dory-loops` overrides the loop count (the 4B file stores 4; the card recommends 2). `--dory-kv` is `last_loop` or `per_loop`; the 4B file's default is `per_loop`. |
| `qwen4exp` | Hyper-connections, gated DeltaNet, routed experts, n-gram embeddings and a lightning indexer. Runs on Vulkan. |

The `hoshino` subcommands (`generate`, `chat`, `serve`, `bench`) all load
through `load_arch`. A GGUF for an architecture that does not run yet fails
with the missing piece from `crates/hoshino-core/src/arch/plan.rs`

an unknown
string fails as an unsupported architecture.

## qwen4exp

The trunk runs on the device: hyper-connection mixing, gated DeltaNet, FFN and
attention projections, the indexer's query and key projections, the partial
RoPE, the indexer's head dots and the head's two packed halves. The pool scores,
the masked dots and the `output_inv_perm` gather stay on the host, so a
`Qwen4expArch` report keeps `vram_peak_mb` at 0.

Routed experts stay mapped and are prefetched before the step reads the first
of them. The router file pages are pinned with `mlock2`.

an expert is pinned one
at a time, not the bank. `--prefix-cache` resumes a qwen4exp prompt on a
256-token boundary; the stored KV is f32. Attention keys live in pages of 16
tokens; past 256 hot pages the oldest page moves to a host spill list, and the
score reads it through the block table. Routed expert slices stay uploaded for
one full route per layer; a repeat of the same expert is a hit, and the run
reports the counts. The engram table (`per_layer_token_embd`) stays in host RAM
and is read by window.
