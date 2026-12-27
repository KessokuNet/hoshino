# Profiling hoshino

Two profiling routes are available.

## Call tree (always on)

`hoshino` always installs `tracing-profile`'s `PrintTreeLayer`, so a call
graph is printed to stdout at process exit. Tune with
`TREE_LAYER_HIDE_BELOW`, `TREE_LAYER_RELEVANT_ABOVE`,
`TREE_LAYER_ATTENTION_ABOVE`, `TREE_LAYER_DISPLAY_UNACCOUNTED`,
`TREE_LAYER_ACCUMULATE_EVENTS`, `NO_COLOR`.

## Per-span timings (HOSHINO_LOG / RUST_LOG)

`HOSHINO_LOG=debug` (or `RUST_LOG=debug`) prints CLOSE events for every span,
including `decode:step:block:moe_ffn_device:*`:

```bash
HOSHINO_LOG=debug cargo run --release -p hoshino-cli -- generate ...
```

`HOSHINO_LOG` takes precedence over `RUST_LOG`. The CLI also prints aggregate
`decode_ms_per_tok`, `moe_ms_per_tok`, etc.
"><|end|><|start|> assistant<|channel|>final<|message|>Added `docs/profiling.md` with both profiling routes. Committed? Let me commit it.<|end|><|start|>start_of_turn<|channel|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="command">
cd /home/cappy/Projects/hoshino && git add docs/profiling.md && git commit -m "docs: add profiling guide (tracing-profile + RUST_LOG)" 2>&1 | tail -3