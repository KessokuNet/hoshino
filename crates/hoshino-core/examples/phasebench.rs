//! Per-op decode-phase timings for one Qwen3.5 layer at a given context
//! length: `cargo run --release -p hoshino-core --example phasebench -- 512`.
use hoshino_kernels::{ops::Ops, probe_client};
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

fn main() {
    let ctx: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let c = probe_client();
    let f = |n: usize| c.empty(n * 4);
    let hidden = f(HIDDEN);
    let norm = f(HIDDEN);
    let ff = f(FFN);
    let qfull = f(N_HEADS * HEAD_DIM * 2);
    let qnorm = f(N_HEADS * HEAD_DIM);
    let kraw = f(N_KV * HEAD_DIM);
    let vattn = f(N_KV * HEAD_DIM);
    let kcache = f(ctx * N_KV * HEAD_DIM);
    let vcache = f(ctx * N_KV * HEAD_DIM);
    let scores = f(N_HEADS * ctx);
    let attn_raw = f(N_HEADS * HEAD_DIM);
    let attn_gated = f(N_HEADS * HEAD_DIM);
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

    let mut results: Vec<(&str, f64)> = Vec::new();
    macro_rules! bench {
        ($name:expr, $n:expr, $body:expr) => {{
            $body;
            let _ = c.read_one(hidden.clone());
            let t0 = Instant::now();
            for _ in 0..$n {
                $body;
            }
            let _ = c.read_one(hidden.clone());
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / $n as f64;
            results.push(($name, ms));
        }};
    }

    bench!("rms_norm(hidden)", 50, {
        Ops::rms_norm_heads(&c, &hidden, &normw, &norm, 1, HIDDEN, HIDDEN, 1e-6);
    });
    bench!("swiglu(ffn)", 50, {
        Ops::swiglu(&c, &ff, &ff, &ff, FFN);
    });
    bench!("add_inplace(hidden)", 50, {
        Ops::add_inplace(&c, &hidden, &norm, HIDDEN);
    });
    bench!("conv1d_silu", 50, {
        Ops::conv1d_silu(&c, &qkv, &ring, &wconv, &cq, &ck, &cv, 5, CHANNELS, KEY_DIM);
    });
    bench!("l2norm_heads x2", 50, {
        Ops::l2norm_heads(&c, &cq, &gq, 16, GDN_DIM, 1e-6, 0.1);
        Ops::l2norm_heads(&c, &ck, &gk, 16, GDN_DIM, 1e-6, 1.0);
    });
    bench!("gdn_gates", 50, {
        Ops::gdn_gates(&c, &inv, &inv, &scale, &scale, &inv, &beta, N_V_HEADS);
    });
    bench!("gdn_step", 50, {
        Ops::gdn_step(&c, &gq, &gk, &cv, &state, &gy, &inv, &beta, N_V_HEADS, GDN_DIM);
    });
    bench!("gdn_norm", 50, {
        Ops::gdn_norm(&c, &gy, &inv, &qnormw, &gy, &gy, N_V_HEADS, GDN_DIM, 1e-6);
    });
    bench!("rope(q)", 50, {
        Ops::rope_apply(&c, &qnorm, N_HEADS, HEAD_DIM, 64, 5, 1e7);
    });
    bench!("kv_store", 50, {
        Ops::kv_store(&c, &kraw, &vattn, &kcache, &vcache, 5, N_KV, HEAD_DIM, ctx);
    });
    bench!("attn_scores", 50, {
        Ops::attn_scores(&c, &qnorm, &kcache, &scores, N_HEADS, N_KV, HEAD_DIM, 128, ctx, 0.0625);
    });
    bench!("attn_softmax", 50, {
        Ops::attn_softmax(&c, &scores, N_HEADS, 128, ctx);
    });
    bench!("attn_output", 50, {
        Ops::attn_output(&c, &scores, &vcache, &attn_raw, N_HEADS, N_KV, HEAD_DIM, 128, ctx);
    });
    bench!("attn_gate", 50, {
        Ops::attn_gate(&c, &attn_raw, &qfull, &attn_gated, N_HEADS, HEAD_DIM);
    });

    let mut total = 0.0;
    for (name, ms) in &results {
        println!("{name:24} {ms:8.3} ms");
        total += ms;
    }
    println!("{:24} {total:8.3} ms  (ctx={ctx})", "sum (one of each)");
}
