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