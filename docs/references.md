# References

Patterns borrowed from read sources, and where each lives here.

| source read | pattern | hoshino |
|---|---|---|
| `magnitude/inference/seismic/native-cpu/src/components.rs` | `dot_q8` / `dot_q8_tiles`: fused unpack-and-dot, no materialized f32 row | `hoshino-num` `dequant_matvec` (31fe31e) |
| `magnitude/inference/seismic/backends/vulkan/src/transfer.rs` | one batched copy command per layer, regions in order, timeline fence | bracket arena flush `write_owned_at_many` / `flush_pending` (ccb5f31, 8ad3587); side queue not exposed by cubecl |
| `magnitude/inference/engine/executor/src/experts/conveyor.rs` | host-addressed records read ahead of the round that uses them | `ExpertGroup::prefetch` readahead, parallel over the route, plus `pin_route` (cd7e32e, 8ad3587, e1cbeca) |
| `magnitude/inference/engine/executor/src/experts/pool.rs` | slot state machine, extent-compatible pooling | chunked `ExpertArena`, slot -> (chunk, local) (a4f6f45) |
| `magnitude/inference/engine/executor/src/planning/bank/sizing.rs` | `least_records` floor = one decode set + reserve | arena budget / slot sizing (0c5fc68) |
| `llama.cpp/ggml/src/ggml-cpu/ops.cpp:1603` `ggml_compute_forward_argmax_f32` | top-k/argmax over a single tensor read back once | `routed_topk` + single 2k-buffer readback (05f4e82, 8f9a3f8) |
| `llama.cpp/ggml/src/ggml-quants.c` | IQ2/IQ3/IQ1/IQ4 block codecs | `blocks/iq.rs` dequant oracles |
