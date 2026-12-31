# Prefix cache

A hybrid model cannot resume from KV alone. The DeltaNet state and the conv
ring are not a function of the cache, which is why a KV-only restore (the
failure mode on Gemma) is not implemented. A snapshot is the whole boundary.

## Key

blake3 over:

- file name, file length, and the tensor table (name, ggml type, shape, offset, size)
- the arch dims the runner actually used, including the Hadamard version
- the KV storage dtype (`f32` or `pq2_0m`)
- the exact token-id prefix

The chat template is inside the key when the caller passes rendered ids. The
weight bytes are not hashed. Two different blobs with the same table collide.

## Value

File magic `HPFX`, version 1, little endian. Each section is kind, layer,
dtype, length, payload.

| kind | what | dtype |
|---|---|---|
| 1, 2 | full-attention K and V, `n_tokens` rows | `f32` or PQ2_0M |
| 3 | DeltaNet state | f32, always |
| 4 | conv ring | f32, always |
| 5 | greedy token the boundary predicted | 4 raw bytes |
| 6 | indexer K | `f32` |
| 7 | indexer positions | `i32` |
| 8 | PLE | `f32` |

PQ2_0M is GGML type 145: 36 bytes per 128 elements, `f16 d`, `f16 m`, 32 code
bytes. `d = (max − min) / 3`, `m = min`, element `m + code · d` after both
halves are widened. That is two bytes more than PQ2_0, not sixteen. Codes are
chosen against the stored f16 scales. Recurrent state is never this codec.

Grid is 256 tokens, the same as one prefill chunk, because that is when the
device state is consistent. A prompt shorter than 256 stores only at its own
end. Snapshots are written at power-of-two grid boundaries (256, 512, 1024,
...) and at the prompt's exact end — the last of those is where a chat turn
continues from, since the template's generation marker starts the next
prompt's suffix. Storing every boundary would copy the whole prefix at each
256-token chunk and make long prefill quadratic.

## Tiers

One tier: `--prefix-cache` is the directory (env `HOSHINO_PREFIX_CACHE`), and
unset means the cache is off. The store creates it mode 0700 and each file
mode 0600, written to a temp name and renamed. Files are mmapped on lookup and
never copied whole, so the kernel decides what stays resident and a large
cache costs page cache rather than a budget this code has to police. Writes are
queued to one worker thread so prefill does not wait on the disk; if the queue
is full the snapshot is dropped. Eviction is by mtime past the directory budget
(`--prefix-disk`, default `8GiB`).

Every file begins with the token ids it covers, so the directory is its own
index: a restart matches a prompt exactly instead of walking the grid, and a
snapshot is no longer consumed by the hit that uses it.

A recurrent state does not shrink with the prompt — a 4B hybrid model's GDN
and convolution sections are ~53 MB whatever the token count — so entries cost
their full size even at one token.

`--prefix-kv` (env `HOSHINO_PREFIX_KV`) is `pq2_0m` (default) or `f32`.

## Restore

Longest stored prefix of the prompt. The runner clears device state, copies the
snapshot back, and prefills only the suffix. A prompt that ends on a stored
boundary also restores the stored greedy token, so the first sample is not
recomputed.

All supported architectures (`qwen35`, `qwen4exp`, `lfm3`, `dory2`) read and
write the cache. A snapshot that fails to decode is a miss, not a partial KV
restore.

## What is identical

`f32` writes the captured device bytes back. On Ternary-Bonsai-2-9B Q2_0, a
631-token prompt restored at token 512 and the next 8 greedy tokens matched
the cold run (`The above-mentioned 这个字的拼音`). Prefill went from 22.3 s to
4.2 s. That is one prompt, not a general proof.

`pq2_0m` is lossy. The same prompt matched the first generated token (id 3294)
and diverged at the second (f32 id 12, pq2_0m id 373). The load path says the
guarantee does not hold. `--prefix-kv f32` is the exact payload. There
is no silent fallback to KV-only.

On that file the f32 snapshots were 70 MB at 256 tokens and 87 MB at 512.
PQ2_0M was 55 MB and 56 MB: the recurrent state is still f32 (~50 MB), and the
KV itself dropped from 16/32 MB to about 1–2 MB.
