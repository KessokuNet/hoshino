# Profiling hoshino

Two profiling routes are available.

## Call tree (tracing-profile)

Build with the optional feature:

```bash
cargo run --release -p hoshino-cli --features profile -- generate \
  --model <gguf> --context 128 --max-tokens 8 --warmup "Once upon a time"
```

`tracing-profile`'s `init_tracing()` replaces the subscriber and prints a
call graph to stdout at process exit (via `PrintTreeLayer`). Tune with
`TREE_LAYER_HIDE_BELOW`, `TREE_LAYER_RELEVANT_ABOVE`,
`TREE_LAYER_ATTENTION_ABOVE`, `TREE_LAYER_DISPLAY_UNACCOUNTED`,
`TREE_LAYER_ACCUMULATE_EVENTS`, `NO_COLOR`.

## Per-span timings (RUST_LOG)

Without the feature, `RUST_LOG=debug` prints CLOSE events for every span,
including `decode:step:block:moe_ffn_device:*`:

```bash
RUST_LOG=debug cargo run --release -p hoshino-cli -- generate ...
```

The CLI also prints aggregate `decode_ms_per_tok`, `moe_ms_per_tok`, etc.
"><|end|><|start|> assistant<|channel|>final<|message|>Added `docs/profiling.md` with both profiling routes. Committed? Let me commit it.<|end|><|start|>start_of_turn<|channel|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="command">
cd /home/cappy/Projects/hoshino && git add docs/profiling.md && git commit -m "docs: add profiling guide (tracing-profile + RUST_LOG)" 2>&1 | tail -3