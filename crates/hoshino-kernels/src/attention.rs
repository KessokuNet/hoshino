//! Decode attention through cubek, over the KV cache `kv_store` already writes.
//!
//! The cache is `[position, kv_head, dim]` (position slowest), which is what a
//! token append wants: one contiguous store, no gather. cubek reads keys as
//! `[batch, kv_head, position, dim]`. Those are the same elements with the
//! position and head axes swapped, so the launch binds the cache with those
//! strides instead of copying it. A copy would read and write the whole cache
//! on every token, and this path is already bandwidth-bound on gfx803.
//!
//! One query is a decode step: it attends keys `0..seq_len` (causal, placed
//! last). A prefill chunk is the same launch with the chunk's queries in the
//! last positions, so query `t` stops at its own position. The Q-gate stays
//! outside — cubek writes `softmax(q·kᵀ·scale)·v`, and Qwen3.5 multiplies by
//! the sigmoid of the extra query half after that.
//!
//! [`AttentionStrategy::Heuristic`] runs a tiled kernel when the device lists
//! one and falls back to the unit kernel, which asks nothing of the hardware
//! (no packed FP16 on GCN).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::{Shape, Strides};
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use cubek_attention::{
    Attention, AttentionScoring, AttentionStrategy, AttentionTensors, AttentionVisibility,
    AttentionWorkspace, QueryPlacement, ScoreScale,
};
use cubek_std::tensor::PlainTensor;

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Scratch cubek keeps between launches. Grown to the largest launch it has
/// served; a later smaller problem reuses it, and the attended-length scalar
/// stays when the length has not changed. Launches on one scratch must not
/// overlap — the forward pass runs one layer at a time, so one scratch covers
/// every full-attention layer.
#[derive(Default)]
pub struct DecodeScratch {
    workspace: Option<AttentionWorkspace>,
    lengths: Option<(usize, PlainTensor)>,
}

impl DecodeScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// `out[head, dim] = softmax(q·kᵀ·scale)·v` for the single query at the end of
/// `seq_len` cached positions.
///
/// `q` is `[n_heads, head_dim]`, `kcache` and `vcache` are `[seq_len, n_kv,
/// head_dim]` in the prefix of a larger context buffer, and `out` is
/// `[n_heads, head_dim]`. `n_heads` must divide by `n_kv`.
pub fn decode_attention(
    client: &Client,
    q: &Handle,
    kcache: &Handle,
    vcache: &Handle,
    out: &Handle,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
    scratch: &mut DecodeScratch,
) -> Result<(), String> {
    if seq_len == 0 || n_kv == 0 || head_dim == 0 {
        return Err("cubek attention needs a non-empty cache".into());
    }
    if !n_heads.is_multiple_of(n_kv) {
        return Err(format!(
            "query heads {n_heads} are not a multiple of kv heads {n_kv}"
        ));
    }

    let row = n_heads * head_dim;
    let query = plain(q, [1, n_heads, 1, head_dim], [row, head_dim, head_dim, 1]);
    let output = plain(out, [1, 1, n_heads, head_dim], [row, row, head_dim, 1]);
    launch(
        client, query, output, kcache, vcache, n_kv, head_dim, seq_len, scale, scratch,
    )
}

/// `out[t, head, dim] = softmax(q[t]·kᵀ·scale)·v` for `n_queries` queries placed at
/// the last cache positions. Query `t` attends positions
/// `0..=seq_len - n_queries + t`.
///
/// `q` and `out` are `[n_queries, n_heads, head_dim]`. The cache layout matches
/// [`decode_attention`].
pub fn prefill_attention(
    client: &Client,
    q: &Handle,
    kcache: &Handle,
    vcache: &Handle,
    out: &Handle,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    n_queries: usize,
    seq_len: usize,
    scale: f32,
    scratch: &mut DecodeScratch,
) -> Result<(), String> {
    if n_queries == 0 || n_queries > seq_len {
        return Err(format!(
            "prefill attention wants 1..=seq_len queries, got {n_queries} of {seq_len}"
        ));
    }
    if n_kv == 0 || head_dim == 0 {
        return Err("cubek attention needs a non-empty cache".into());
    }
    if !n_heads.is_multiple_of(n_kv) {
        return Err(format!(
            "query heads {n_heads} are not a multiple of kv heads {n_kv}"
        ));
    }
    let row = n_heads * head_dim;
    // Token-major `[q, h, d]` viewed as cubek's `[b, h, q, d]`.
    let query = plain(
        q,
        [1, n_heads, n_queries, head_dim],
        [n_queries * row, head_dim, row, 1],
    );
    let output = plain(
        out,
        [1, n_queries, n_heads, head_dim],
        [n_queries * row, row, head_dim, 1],
    );
    launch(
        client, query, output, kcache, vcache, n_kv, head_dim, seq_len, scale, scratch,
    )
}

fn launch(
    client: &Client,
    query: PlainTensor,
    out: PlainTensor,
    kcache: &Handle,
    vcache: &Handle,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
    scratch: &mut DecodeScratch,
) -> Result<(), String> {
    // Position is the slow axis in the cache (`pos * n_kv * head_dim`), the
    // kv head the middle one. cubek's sequence axis is the middle one, so the
    // two strides swap.
    let kv_stride = head_dim;
    let pos_stride = n_kv * head_dim;
    let key = plain(
        kcache,
        [1, n_kv, seq_len, head_dim],
        [seq_len * pos_stride, kv_stride, pos_stride, 1],
    );
    let value = plain(
        vcache,
        [1, n_kv, seq_len, head_dim],
        [seq_len * pos_stride, kv_stride, pos_stride, 1],
    );
    let lengths = match &scratch.lengths {
        Some((n, tensor)) if *n == seq_len => tensor.clone(),
        _ => {
            let tensor = PlainTensor::from_u32s(client, &[1], &[seq_len as u32]);
            scratch.lengths = Some((seq_len, tensor.clone()));
            tensor
        }
    };
    let scoring = AttentionScoring {
        visibility: AttentionVisibility::Causal {
            queries: QueryPlacement::Last,
        },
        scale: ScoreScale::Custom(scale),
    };
    let tensors = AttentionTensors::new(client, query, key, value, lengths, scoring, out)
        .map_err(|err| format!("cubek attention declined: {err:?}"))?;
    let attention = Attention::new(AttentionStrategy::Heuristic);
    let bytes = attention.workspace_bytes(&tensors);
    let covers = scratch
        .workspace
        .as_ref()
        .is_some_and(|workspace| workspace.capacity().fits(bytes));
    if !covers {
        scratch.workspace = Some(AttentionWorkspace::allocate(client, bytes));
    }
    let workspace = scratch
        .workspace
        .clone()
        .expect("workspace was just allocated");
    attention
        .execute(&tensors.with_workspace(workspace))
        .map_err(|err| format!("cubek attention declined: {err:?}"))
}

fn plain(handle: &Handle, shape: [usize; 4], strides: [usize; 4]) -> PlainTensor {
    PlainTensor::from_handle(TensorHandle::new(
        handle.clone(),
        Shape::new(shape),
        Strides::new(&strides),
        F32,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Ops;

    fn upload(client: &Client, values: &[f32]) -> Handle {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        client.create_from_slice(&bytes)
    }

    fn download(client: &Client, handle: &Handle, n: usize) -> Vec<f32> {
        let bytes = client.read_one(handle.clone()).expect("read").to_vec();
        bytes
            .chunks_exact(4)
            .take(n)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// The same attention the decode kernel used to run: one query, grouped
    /// heads, scores over `0..seq_len` only.
    fn host(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
    ) -> Vec<f32> {
        let group = n_heads / n_kv;
        let mut out = vec![0.0f32; n_heads * head_dim];
        for h in 0..n_heads {
            let kv = h / group;
            let mut scores = vec![0.0f32; seq_len];
            for t in 0..seq_len {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let qv = q[h * head_dim + d];
                    let kvv = k[t * n_kv * head_dim + kv * head_dim + d];
                    dot += qv * kvv;
                }
                scores[t] = dot * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t in 0..seq_len {
                    acc += scores[t] * inv * v[t * n_kv * head_dim + kv * head_dim + d];
                }
                out[h * head_dim + d] = acc;
            }
        }
        out
    }

    fn assert_close(got: &[f32], expect: &[f32]) {
        let mut max_abs = 0.0f32;
        let mut scale = 1.0f32;
        for (g, e) in got.iter().zip(expect) {
            max_abs = max_abs.max((g - e).abs());
            scale = scale.max(e.abs());
        }
        assert!(
            max_abs / scale < 1e-3,
            "max abs {max_abs} over scale {scale}"
        );
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cubek_decode_matches_host_and_handrolled_attention() {
        let client = crate::probe_client();
        // Small GQA shape, then the Qwen3.5 head geometry at a short cache.
        for (n_heads, n_kv, head_dim, seq_len, ctx) in [(4, 2, 8, 5, 8), (16, 4, 256, 7, 16)] {
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q: Vec<f32> = (0..n_heads * head_dim)
                .map(|i| ((i * 17) % 100) as f32 / 50.0 - 1.0)
                .collect();
            let mut k = vec![0.0f32; ctx * n_kv * head_dim];
            let mut v = vec![0.0f32; ctx * n_kv * head_dim];
            for i in 0..seq_len * n_kv * head_dim {
                k[i] = ((i * 13) % 100) as f32 / 50.0 - 1.0;
                v[i] = ((i * 29) % 100) as f32 / 40.0 - 1.2;
            }
            let expect = host(&q, &k, &v, n_heads, n_kv, head_dim, seq_len, scale);

            let qh = upload(&client, &q);
            let kh = upload(&client, &k);
            let vh = upload(&client, &v);
            let scores = client.empty(n_heads * ctx * 4);
            let hand = client.empty(n_heads * head_dim * 4);
            let cubed = client.empty(n_heads * head_dim * 4);

            Ops::attn_scores(
                &client, &qh, &kh, &scores, n_heads, n_kv, head_dim, seq_len, ctx, scale, 0,
            );
            Ops::attn_softmax(&client, &scores, n_heads, seq_len, ctx, 0);
            Ops::attn_output(
                &client, &scores, &vh, &hand, n_heads, n_kv, head_dim, seq_len, ctx, 0,
            );
            let mut scratch = DecodeScratch::new();
            decode_attention(
                &client,
                &qh,
                &kh,
                &vh,
                &cubed,
                n_heads,
                n_kv,
                head_dim,
                seq_len,
                scale,
                &mut scratch,
            )
            .expect("cubek");

            let n = n_heads * head_dim;
            let hand_v = download(&client, &hand, n);
            let cubed_v = download(&client, &cubed, n);
            assert_close(&hand_v, &expect);
            assert_close(&cubed_v, &expect);
            // A second, shorter cache must reuse the workspace and still match.
            decode_attention(
                &client,
                &qh,
                &kh,
                &vh,
                &cubed,
                n_heads,
                n_kv,
                head_dim,
                seq_len - 2,
                scale,
                &mut scratch,
            )
            .expect("reuse");
            let shorter = host(&q, &k, &v, n_heads, n_kv, head_dim, seq_len - 2, scale);
            assert_close(&download(&client, &cubed, n), &shorter);
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cubek_prefill_matches_host_and_handrolled_attention() {
        let client = crate::probe_client();
        // Queries are the last `n_queries` positions of `seq_len`.
        for (n_heads, n_kv, head_dim, n_queries, seq_len, ctx) in
            [(4, 2, 8, 3, 5, 8), (16, 4, 256, 3, 7, 16)]
        {
            let scale = 1.0 / (head_dim as f32).sqrt();
            let row = n_heads * head_dim;
            let q: Vec<f32> = (0..n_queries * row)
                .map(|i| ((i * 17) % 100) as f32 / 50.0 - 1.0)
                .collect();
            let mut k = vec![0.0f32; ctx * n_kv * head_dim];
            let mut v = vec![0.0f32; ctx * n_kv * head_dim];
            for i in 0..seq_len * n_kv * head_dim {
                k[i] = ((i * 13) % 100) as f32 / 50.0 - 1.0;
                v[i] = ((i * 29) % 100) as f32 / 40.0 - 1.2;
            }
            let qh = upload(&client, &q);
            let kh = upload(&client, &k);
            let vh = upload(&client, &v);
            let cubed = client.empty(n_queries * row * 4);
            let mut scratch = DecodeScratch::new();
            prefill_attention(
                &client,
                &qh,
                &kh,
                &vh,
                &cubed,
                n_heads,
                n_kv,
                head_dim,
                n_queries,
                seq_len,
                scale,
                &mut scratch,
            )
            .expect("cubek");
            let got = download(&client, &cubed, n_queries * row);
            let scores = client.empty(n_heads * ctx * 4);
            let hand = client.empty(row * 4);
            for t in 0..n_queries {
                let attended = seq_len - n_queries + t + 1;
                let expect = host(
                    &q[t * row..(t + 1) * row],
                    &k,
                    &v,
                    n_heads,
                    n_kv,
                    head_dim,
                    attended,
                    scale,
                );
                let qh_t = upload(&client, &q[t * row..(t + 1) * row]);
                Ops::attn_scores(
                    &client, &qh_t, &kh, &scores, n_heads, n_kv, head_dim, attended, ctx, scale, 0,
                );
                Ops::attn_softmax(&client, &scores, n_heads, attended, ctx, 0);
                Ops::attn_output(
                    &client, &scores, &vh, &hand, n_heads, n_kv, head_dim, attended, ctx, 0,
                );
                assert_close(&download(&client, &hand, row), &expect);
                assert_close(&got[t * row..(t + 1) * row], &expect);
            }
        }
    }
}
