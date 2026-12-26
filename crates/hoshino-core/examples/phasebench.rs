//! Per-token decode budget for Qwen3.5-4B: every op of one recurrent layer,
//! one full-attention layer and the output head, measured in isolation and
//! multiplied by its per-token call count.
//! `cargo run --release -p hoshino-core --example phasebench -- <ctx>`.
use hoshino_kernels::{ops::Ops, probe_client};
use hoshino_num::QuantFormat;
use std::time::Instant;

const HIDDEN: usize = 2560;
const N_HEADS: usize = 16;
const N_KV: usize = 4;
const HEAD_DIM: usize = 256;
const FFN: usize = 9216;
const N_V_HEADS: usize = 32;
const GDN_DIM: usize = 128;
const KEY_DIM: usize = 16 * 128;
const VALUE_DIM: usize = 32 * 128;
const CHANNELS: usize = 2 * KEY_DIM + VALUE_DIM;
const VOCAB: usize = 248320;
const RECURRENT_LAYERS: usize = 24;
const FULL_LAYERS: usize = 8;

fn main() {
    let ctx: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let c = probe_client();
    let f = |n: usize| c.empty(n * 4);

    // ---- one recurrent layer ----
    let hidden = f(HIDDEN);
    let norm = f(HIDDEN);
    let ff = f(FFN);
    let qkv = f(CHANNELS);
    let ring = f(4 * CHANNELS);
    let wconv = f(4 * CHANNELS);
    let cq = f(KEY_DIM);
    let ck = f(KEY_DIM);
    let cv = f(VALUE_DIM);
    let gq = f(KEY_DIM);
    let gk = f(KEY_DIM);
    let gy = f(VALUE_DIM);
    let state = f(N_V_HEADS * GDN_DIM * GDN_DIM);
    let inv = f(N_V_HEADS);
    let scale = f(N_V_HEADS);
    let beta = f(N_V_HEADS);
    let normw = f(HIDDEN);
    let qnormw = f(HEAD_DIM);
    let out2560 = f(HIDDEN);

    // ---- one full-attention layer ----
    let qfull = f(N_HEADS * HEAD_DIM * 2);
    let qnorm = f(N_HEADS * HEAD_DIM);
    let kraw = f(N_KV * HEAD_DIM);
    let vattn = f(N_KV * HEAD_DIM);
    let kcache = f(ctx * N_KV * HEAD_DIM);
    let vcache = f(ctx * N_KV * HEAD_DIM);
    let scores = f(N_HEADS * ctx);
    let attn_raw = f(N_HEADS * HEAD_DIM);
    let attn_gated = f(N_HEADS * HEAD_DIM);

    let mut matvec_ms = 0.0;
    let mut attn_ms = 0.0;
    let mut other_ms = 0.0;

    macro_rules! bench {
        ($cat:ident, $n:expr, $count:expr, $body:expr) => {{
            $body;
            let _ = c.read_one(norm.clone());
            let t0 = Instant::now();
            for _ in 0..$n {
                $body;
            }
            let _ = c.read_one(norm.clone());
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / $n as f64;
            $cat += ms * $count as f64;
            ms
        }};
    }

    // ---- weight matvecs (dummy buffers of the real kind and shape) ----
    let mut mv = |kind: u32, out_dim: usize, in_dim: usize, n: usize| -> f64 {
        let fmt = QuantFormat::from_kind(kind).expect("known format");
        let bytes = out_dim * fmt.row_bytes(in_dim);
        let mut w = vec![0u8; bytes + 4];
        // Non-zero header so no denormal shortcuts: repeat a small pattern.
        for i in (0..w.len()).step_by(7) {
            w[i] = 0x11;
        }
        let wh = c.create_from_slice(&w);
        let y = f(in_dim);
        let ys = f(in_dim / 32);
        let out = f(out_dim);
        Ops::matvec(&c, fmt, &wh, &y, &ys, &out, out_dim, in_dim);
        let _ = c.read_one(out.clone());
        let t0 = Instant::now();
        for _ in 0..n {
            Ops::matvec(&c, fmt, &wh, &y, &ys, &out, out_dim, in_dim);
        }
        let _ = c.read_one(out.clone());
        t0.elapsed().as_secs_f64() * 1000.0 / n as f64
    };
    let n = 50;
    // recurrent layer (24x per token)
    for (kind, out_dim, in_dim) in [
        (13u32, 8192usize, 2560usize), // attn_qkv Q5_K
        (12, 4096, 2560),              // attn_gate Q4_K
        (8, 32, 2560),                 // ssm_beta Q8_0
        (8, 32, 2560),                 // ssm_alpha Q8_0
        (13, 4096, 2560),              // ssm_out Q5_K
        (12, 9216, 2560),              // ffn_gate Q4_K
        (12, 9216, 2560),              // ffn_up Q4_K
        (14, 2560, 9216),              // ffn_down Q6_K
    ] {
        matvec_ms += mv(kind, out_dim, in_dim, n) * RECURRENT_LAYERS as f64;
    }
    // full-attention layer (8x per token)
    for (kind, out_dim, in_dim) in [
        (12u32, 8192usize, 2560usize), // attn_q Q4_K
        (12, 1024, 2560),              // attn_k Q4_K
        (14, 1024, 2560),              // attn_v Q6_K
        (12, 4096, 2560),              // attn_output Q4_K
        (12, 9216, 2560),              // ffn_gate Q4_K
        (12, 9216, 2560),              // ffn_up Q4_K
        (14, 2560, 9216),              // ffn_down Q6_K
    ] {
        matvec_ms += mv(kind, out_dim, in_dim, n) * FULL_LAYERS as f64;
    }
    // output head (1x per token)
    matvec_ms += mv(14, VOCAB, 2560, 5);

    // ---- non-matvec ops, per call ----
    let rms = bench!(other_ms, 100, 2 * RECURRENT_LAYERS + 2 * FULL_LAYERS, {
        Ops::rms_norm_heads(&c, &hidden, &normw, &norm, 1, HIDDEN, HIDDEN, 1e-6);
    });
    let quant = bench!(other_ms, 100, 3 * (RECURRENT_LAYERS + FULL_LAYERS) + 1, {
        Ops::quantize_q8(&c, &hidden, &norm, &inv, HIDDEN);
    });
    let swiglu = bench!(other_ms, 100, RECURRENT_LAYERS + FULL_LAYERS, {
        Ops::swiglu(&c, &ff, &ff, &ff, FFN);
    });
    let add = bench!(other_ms, 100, 2 * (RECURRENT_LAYERS + FULL_LAYERS), {
        Ops::add_inplace(&c, &hidden, &norm, HIDDEN);
    });
    let conv = bench!(attn_ms, 100, RECURRENT_LAYERS, {
        Ops::conv1d_silu(&c, &qkv, &ring, &wconv, &cq, &ck, &cv, 5, CHANNELS, KEY_DIM);
    });
    let l2 = bench!(other_ms, 100, 2 * RECURRENT_LAYERS, {
        Ops::l2norm_heads(&c, &cq, &gq, 16, GDN_DIM, 1e-6, 0.1);
    });
    let gates = bench!(attn_ms, 100, RECURRENT_LAYERS, {
        Ops::gdn_gates(&c, &inv, &inv, &scale, &scale, &inv, &beta, N_V_HEADS);
    });
    let gdn = bench!(attn_ms, 100, RECURRENT_LAYERS, {
        Ops::gdn_step(
            &c, &gq, &gk, &cv, &state, &gy, &inv, &beta, N_V_HEADS, 16, GDN_DIM,
        );
    });
    let gnorm = bench!(attn_ms, 100, RECURRENT_LAYERS, {
        Ops::gdn_norm(
            &c, &gy, &inv, &qnormw, &gy, &gy, N_V_HEADS, GDN_DIM, 1e-6, 0,
        );
    });
    let rope = bench!(attn_ms, 100, 2 * FULL_LAYERS, {
        Ops::rope_apply(&c, &qnorm, N_HEADS, HEAD_DIM, 64, 5, 1e7);
    });
    let kv = bench!(attn_ms, 100, FULL_LAYERS, {
        Ops::kv_store(&c, &kraw, &vattn, &kcache, &vcache, 5, N_KV, HEAD_DIM, ctx);
    });
    // Decode stays on the handrolled trio. cubek is the prefill path only:
    // a q=1 launch was slower than these three kernels at every length tried.
    let ascore = bench!(attn_ms, 100, FULL_LAYERS, {
        Ops::attn_scores(
            &c, &qnorm, &kcache, &scores, N_HEADS, N_KV, HEAD_DIM, 64, ctx, 0.0625, 0,
        );
    });
    let asoft = bench!(attn_ms, 100, FULL_LAYERS, {
        Ops::attn_softmax(&c, &scores, N_HEADS, 64, ctx, 0);
    });
    let aout = bench!(attn_ms, 100, FULL_LAYERS, {
        Ops::attn_output(
            &c, &scores, &vcache, &attn_raw, N_HEADS, N_KV, HEAD_DIM, 64, ctx, 0,
        );
    });
    let agate = bench!(attn_ms, 100, FULL_LAYERS, {
        Ops::attn_gate(&c, &attn_raw, &qfull, &attn_gated, N_HEADS, HEAD_DIM);
    });

    let total = matvec_ms + attn_ms + other_ms;
    println!("token budget (ctx={ctx}, 24 recurrent + 8 full-attn layers)");
    println!(
        "  matvec (weights)      {:8.2} ms  {:5.1}%",
        matvec_ms,
        100.0 * matvec_ms / total
    );
    println!(
        "  attention + gdn       {:8.2} ms  {:5.1}%",
        attn_ms,
        100.0 * attn_ms / total
    );
    println!(
        "  norms + other         {:8.2} ms  {:5.1}%",
        other_ms,
        100.0 * other_ms / total
    );
    println!(
        "  total                 {:8.2} ms  (echoes decode_ms_per_tok)",
        total
    );
    println!(
        "  per-op: rms {rms:.4} quant {quant:.4} swiglu {swiglu:.4} add {add:.4} \
         conv {conv:.4} l2 {l2:.4} gates {gates:.4} gdn {gdn:.4} gnorm {gnorm:.4} \
         rope {rope:.4} kv {kv:.4} ascore {ascore:.4} asoft {asoft:.4} aout {aout:.4} agate {agate:.4}"
    );
    println!(
        "{{\"phase_matvec_ms\":{:.2},\"phase_attn_gdn_ms\":{:.2},\"phase_other_ms\":{:.2},\"total_ms\":{:.2}}}",
        matvec_ms, attn_ms, other_ms, total
    );
}
