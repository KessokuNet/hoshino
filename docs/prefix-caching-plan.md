# Prefix caching rollout

Prefix caching is implemented for `qwen35` and `qwen4exp` (see
`docs/prefix-cache.md`). `lfm3` and `dory2` still report `prefix_cached: 0`.
This note lists what each needs.

## lfm3

State to capture/restore (per layer, from `Inference`):

- `kv: HashMap<usize, (Handle, Handle)>` — full-attention KV (kinds 1, 2).
  Sliding-window layers only need the last `window` rows; capture the full
  stored slice and let `load_flat` truncate.
- `conv: HashMap<usize, Handle>` — conv ring (kind 4), one per conv layer.

Work:

1. Add `prefix: Option<crate::prefix::Cache>` to `Lfm3Arch`, built in `setup`
   via `Cache::from_env_f32` with an arch string covering dims + conv window.
2. `take_prefix` / `store_boundary` / `capture_prefix` / `write_prefix` in
   `lfm3.rs`, mirroring `forward.rs`:
   - `capture_prefix`: read `kv` handles to host vectors and `conv` handles
     to host vectors; store greedy token.
   - `write_prefix`: `load_flat` for attention layers, copy conv ring back
     into the `Handle`, truncate `tokens`.
3. In `generate_stream`: replace the unconditional `reset_state()` + full
   prefill with `take_prefix` first, then prefill only the suffix; call
   `store_boundary` every `PREFILL_CHUNK` (256) tokens.
4. Report `prefix_cached: resume` instead of `0`.

## dory2

Inspect `Dory2Arch` / `Inference` state (search `kv`, `conv`, `state` in
`dory2.rs`) and map into the same snapshot kinds. If dory2 has no recurrent
state, only kinds 1 and 2 are needed.

## Shared

- Update `docs/prefix-cache.md` ("Only qwen35 reads the cache") once lfm3/
  dory2 land.
- Add a smoke test per arch: cold vs warm run greedy-token equality at a
  boundary, as qwen4exp already has.
