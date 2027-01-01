//! Correctness check for the tiled shared-memory GEMM (`matmul_mm_lds`)
//! against the fused per-lane quantized matmul it replaces.
//!
//! Builds deterministic packed weights for Q4_K / Q5_K / Q8_0, dequantizes
//! them on the host for the reference, and compares both device kernels on the
//! same q8 activations. Run with:
//!
//! ```text
//! cargo run --release -p hoshino-kernels --example mm_lds_check
//! ```

use hoshino_kernels::backend;

const OUT: usize = 128;
const IN: usize = 256;
const M: usize = 24;

/// Deterministic byte stream so the check is reproducible.
fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        })
        .collect()
}

/// Pack `OUT` rows of `IN` values for `kind`, with sane f16 scales.
fn pack(kind: u32, block_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    if kind == 8 {
        // Q8_0 stores 32 values per 34-byte block.
        for r in 0..OUT {
            for b in 0..IN / 32 {
                let mut blk = bytes(34, (r * 977 + b * 31) as u64);
                blk[0] = 0x00;
                blk[1] = 0x24;
                out.extend_from_slice(&blk);
            }
        }
        return out;
    }
    let nb = IN / 256;
    for r in 0..OUT {
        for b in 0..nb {
            let mut blk = bytes(block_bytes, (r * 977 + b * 31 + kind as usize) as u64);
            // d = 1/64, dmin = 1/128 in f16, so the dequantized range is sane.
            blk[0] = 0x00;
            blk[1] = 0x24;
            blk[2] = 0x00;
            blk[3] = 0x1C;
            out.extend_from_slice(&blk);
        }
    }
    out
}

/// Host dequantized row-major weights.
fn host_weights(kind: u32, packed: &[u8], in_dim: usize) -> Vec<f32> {
    let rb = hoshino_num::row_bytes(kind, in_dim).expect("row bytes");
    let mut w = Vec::with_capacity(OUT * in_dim);
    for r in 0..OUT {
        let row = &packed[r * rb..(r + 1) * rb];
        w.extend(hoshino_num::dequant_row(kind, row, in_dim).expect("dequant"));
    }
    w
}

/// One-hot activations against real weights: `got[0]` is the weight at that k,
/// so a staging bug shows which k it is.
fn per_k_kind(kind: u32, packed: &[u8], host: &[f32]) {
    let device = backend::vulkan_device();
    let w_dev = backend::upload_bytes(&device, packed);
    let mut bad = 0usize;
    let mut per_si = [0usize; 8];
    for k0 in 0..IN {
        let x: Vec<f32> = (0..M * IN)
            .map(|i| if i % IN == k0 { 1.0 } else { 0.0 })
            .collect();
        let x_dev = backend::upload_f32(&device, &x);
        let y = backend::alloc_f32(&device, M * IN);
        let ys = backend::alloc_f32(&device, M * IN / 32);
        backend::quantize_q8(x_dev, y.clone(), ys.clone(), M * IN);
        let out = backend::alloc_f32(&device, M * OUT);
        backend::matmul_mm_lds(
            kind,
            w_dev.clone(),
            packed.len() / 4,
            y,
            ys,
            out.clone(),
            OUT,
            IN,
            M,
        );
        let got = backend::read_f32(&out, M * OUT).expect("read");
        let w = host[k0];
        if (got[0] - w).abs() > 1e-3 * w.abs().max(1.0) {
            if bad < 16 {
                println!("kind {kind} k {k0}: got {:.4} want {:.4}", got[0], w);
            }
            bad += 1;
            per_si[(k0 % 256usize) / 32usize] += 1;
        }
    }
    println!("kind {kind} per-k bad {bad}/{IN} {per_si:?}");
}

fn check(kind: u32, block_bytes: usize) {
    let packed = pack(kind, block_bytes);
    let host = host_weights(kind, &packed, IN);
    per_k_kind(kind, &packed, &host);

    // Deterministic activations, quantized to q8 on the device exactly as the
    // model path does, then read back so the reference dots the same values.
    let x: Vec<f32> = (0..M * IN)
        .map(|i| ((i as f32 * 0.017).sin() * 1.7) + 0.3 * ((i % 13) as f32))
        .collect();
    let device = backend::vulkan_device();
    let y_dev = backend::alloc_f32(&device, M * IN);
    let ys_dev = backend::alloc_f32(&device, M * IN / 32);
    let x_dev = backend::upload_f32(&device, &x);
    backend::quantize_q8(x_dev.clone(), y_dev.clone(), ys_dev.clone(), M * IN);
    let y_host = backend::read_u32(&y_dev, M * IN / 4).expect("read q8");
    let ys_host = backend::read_f32(&ys_dev, M * IN / 32).expect("read scales");
    let xq: Vec<f32> = (0..M * IN)
        .map(|i| {
            let word = y_host[i / 4];
            let raw = (word >> ((i % 4) * 8)) & 0xFF;
            let v = if raw >= 128 {
                raw as i32 - 256
            } else {
                raw as i32
            };
            v as f32 * ys_host[i / 32]
        })
        .collect();

    let mut want = vec![0.0f32; M * OUT];
    for t in 0..M {
        for r in 0..OUT {
            let mut acc = 0.0f64;
            for k in 0..IN {
                acc += (host[r * IN + k] as f64) * (xq[t * IN + k] as f64);
            }
            want[t * OUT + r] = acc as f32;
        }
    }

    let w_dev = backend::upload_bytes(&device, &packed);
    let out_lds = backend::alloc_f32(&device, M * OUT);
    backend::matmul_mm_lds(
        kind,
        w_dev.clone(),
        packed.len() / 4,
        y_dev.clone(),
        ys_dev.clone(),
        out_lds.clone(),
        OUT,
        IN,
        M,
    );
    let out_ref = backend::alloc_f32(&device, M * OUT);
    backend::matmul(
        kind,
        w_dev,
        y_dev.clone(),
        ys_dev.clone(),
        out_ref.clone(),
        OUT,
        IN,
        M,
    );
    let got = backend::read_f32(&out_lds, M * OUT).expect("read lds");
    let base = backend::read_f32(&out_ref, M * OUT).expect("read ref");
    let dev_err = got
        .iter()
        .zip(&base)
        .map(|(g, b)| (g - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    let err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0f32, f32::max);
    let res = format!(
        "kind {kind}: max rel err vs fused kernel {dev_err:.3e}, vs host reference {err:.3e} over {} values",
        got.len()
    );
    println!("{res}");
    println!("  got  {:.4?}", &got[..4]);
    println!("  fused{:.4?}", &base[..4]);
    println!("  host {:.4?}", &want[..4]);
    if kind == 8 {
        let mut lo = 0.0f64;
        let mut hi = 0.0f64;
        for k in 0..32 {
            let q = packed[2 + k] as i8 as f64;
            let wv = q * (1.0 / 64.0);
            if k < 16 {
                lo += wv * xq[k] as f64;
            } else {
                hi += wv * xq[k] as f64;
            }
        }
        println!(
            "  host row0 block0: lo {lo:.4} hi {hi:.4} sum {:.4}",
            lo + hi
        );
        let rb = hoshino_num::row_bytes(8, IN).expect("q8 row bytes");
        let (mut lo_all, mut hi_all) = (0.0f64, 0.0f64);
        for b in 0..IN / 32 {
            let blk = &packed[b * 34..(b + 1) * 34];
            for k in 0..32 {
                let q = blk[2 + k] as i8 as f64;
                let wv = q * (1.0 / 64.0);
                let idx = b * 32 + k;
                if k < 16 {
                    lo_all += wv * xq[idx] as f64;
                } else {
                    hi_all += wv * xq[idx] as f64;
                }
            }
        }
        println!(
            "  host row0 all blocks: lo {lo_all:.4} hi {hi_all:.4} sum {:.4} (rb {rb})",
            lo_all + hi_all
        );
    }
    assert!(
        dev_err < 2e-4,
        "kind {kind} lds != fused kernel: {dev_err:.3e}"
    );
    assert!(err < 2e-4, "kind {kind} lds != host reference: {err:.3e}");
}

/// IQ1_S tile against the fused kernel on pseudo-random blocks: every byte
/// pattern is a valid grid entry, so this sweeps the whole 2048-entry table.
fn iq1s_check() {
    let device = backend::vulkan_device();
    let mut seed = 0x2545_F491u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as u8
    };
    let bytes: Vec<u8> = (0..OUT * IN / 256 * 50).map(|_| rnd()).collect();
    let w = backend::upload_bytes(&device, &bytes);
    let x: Vec<f32> = vec![1.0; M * IN];
    let x_dev = backend::upload_f32(&device, &x);
    let y = backend::alloc_f32(&device, M * IN);
    let ys = backend::alloc_f32(&device, M * IN / 32);
    backend::quantize_q8(x_dev, y.clone(), ys.clone(), M * IN);
    let o = backend::alloc_f32(&device, M * OUT);
    backend::matmul_mm_lds(
        19,
        w.clone(),
        bytes.len() / 4,
        y.clone(),
        ys.clone(),
        o.clone(),
        OUT,
        IN,
        M,
    );
    let got = backend::read_f32(&o, M * OUT).expect("read");
    let r = backend::alloc_f32(&device, M * OUT);
    backend::matmul(19, w, y, ys, r.clone(), OUT, IN, M);
    let fused = backend::read_f32(&r, M * OUT).expect("read");
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    let mut denom = 1e-9f32;
    // Host ground truth: with unit activations the output is the row's weight
    // sum, straight from the scalar decode.
    let mut host = 0.0f64;
    let mut vals = [0.0f32; 256];
    for b in 0..IN / 256 {
        let blk = &bytes[b * 50..b * 50 + 50];
        hoshino_num::blocks::iq::dequant_iq1_s(blk, &mut vals);
        host += vals.iter().map(|v| *v as f64).sum::<f64>();
    }
    println!(
        "kind 19 row0: host {host:.5} lds {:.5} fused {:.5}",
        got[0], fused[0]
    );
    for i in 0..M * OUT {
        worst = worst.max((got[i] - fused[i]).abs());
        denom = denom.max(fused[i].abs());
    }
    let lds_err = (got[0] as f64 - host).abs() / host.abs().max(1e-9);
    let fused_err = (fused[0] as f64 - host).abs() / host.abs().max(1e-9);
    println!("kind 19: lds vs host {lds_err:.3e}, fused vs host {fused_err:.3e}");
    println!(
        "kind 19: max |lds - fused| {worst:.6e} over {} values",
        M * OUT
    );
    for r in 0..OUT {
        let d = got[r] - fused[r];
        if d.abs() > 1.0e-5f32 {
            println!(
                "row {r}: lds {:.6} fused {:.6} diff {:.6e}",
                got[r], fused[r], d
            );
            break;
        }
    }
}

fn main() {
    per_k_probe();
    ones_probe();
    check(8, 34);
    check(12, 144);
    check(13, 176);
    iq1s_check();
    println!("mm lds matches the reference");
}

/// One nonzero activation per k, all-ones weights: the output is the k's own
/// contribution, so a staging bug shows which k it is.
fn per_k_probe() {
    let mut packed = Vec::new();
    for _r in 0..OUT {
        for _b in 0..IN / 32 {
            let mut blk = vec![1u8; 34];
            blk[0] = 0x00;
            blk[1] = 0x3C;
            packed.extend_from_slice(&blk);
        }
    }
    let device = backend::vulkan_device();
    let w_dev = backend::upload_bytes(&device, &packed);
    let mut worst = (0.0f64, 0usize);
    for k0 in 0..IN {
        let x: Vec<f32> = (0..M * IN)
            .map(|i| if i % IN == k0 { 1.0 } else { 0.0 })
            .collect();
        let x_dev = backend::upload_f32(&device, &x);
        let y = backend::alloc_f32(&device, M * IN);
        let ys = backend::alloc_f32(&device, M * IN / 32);
        backend::quantize_q8(x_dev, y.clone(), ys.clone(), M * IN);
        let out = backend::alloc_f32(&device, M * OUT);
        backend::matmul_mm_lds(
            8,
            w_dev.clone(),
            packed.len() / 4,
            y,
            ys,
            out.clone(),
            OUT,
            IN,
            M,
        );
        let got = backend::read_f32(&out, M * OUT).expect("read");
        let e = (got[0] as f64 - 1.0).abs();
        if e > worst.0 {
            worst = (e, k0);
        }
        if e > 0.02 {
            println!("k {k0}: got {:.4} (want 1.0)", got[0]);
        }
    }
    println!("per-k worst {:.4} at k {}", worst.0, worst.1);
}

/// Every weight is exactly 1.0, so the output is the plain activation sum and
/// any missing k-range shows up as a partial sum.
fn ones_probe() {
    let mut packed = Vec::new();
    for _r in 0..OUT {
        for _b in 0..IN / 32 {
            let mut blk = vec![1u8; 34];
            blk[0] = 0x00;
            blk[1] = 0x3C;
            packed.extend_from_slice(&blk);
        }
    }
    let x: Vec<f32> = (0..M * IN).map(|i| ((i % 7) as f32) - 2.0).collect();
    let device = backend::vulkan_device();
    let x_dev = backend::upload_f32(&device, &x);
    let y_dev = backend::alloc_f32(&device, M * IN);
    let ys_dev = backend::alloc_f32(&device, M * IN / 32);
    backend::quantize_q8(x_dev, y_dev.clone(), ys_dev.clone(), M * IN);
    let y_host = backend::read_u32(&y_dev, M * IN / 4).expect("q8");
    let ys_host = backend::read_f32(&ys_dev, M * IN / 32).expect("ys");
    let xq: Vec<f64> = (0..M * IN)
        .map(|i| {
            let raw = (y_host[i / 4] >> ((i % 4) * 8)) & 0xFF;
            let v = if raw >= 128 {
                raw as i32 - 256
            } else {
                raw as i32
            };
            v as f64 * ys_host[i / 32] as f64
        })
        .collect();
    let w_dev = backend::upload_bytes(&device, &packed);
    let out = backend::alloc_f32(&device, M * OUT);
    backend::matmul_mm_lds(
        8,
        w_dev,
        packed.len() / 4,
        y_dev,
        ys_dev,
        out.clone(),
        OUT,
        IN,
        M,
    );
    let got = backend::read_f32(&out, M * OUT).expect("read");
    let full: f64 = xq[..IN].iter().sum();
    let lo: f64 = (0..IN).filter(|k| k % 32 < 16).map(|k| xq[k]).sum();
    let hi: f64 = (0..IN).filter(|k| k % 32 >= 16).map(|k| xq[k]).sum();
    println!(
        "probe: got {:.4} full {full:.4} lo {lo:.4} hi {hi:.4}",
        got[0]
    );

    // Same probe with the weights zeroed above k%32 == 16, so the output is the
    // low half of the activation tile only.
    let mut packed_lo = Vec::new();
    for _r in 0..OUT {
        for _b in 0..IN / 32 {
            let mut blk = vec![0u8; 34];
            blk[0] = 0x00;
            blk[1] = 0x3C;
            for k in 0..16 {
                blk[2 + k] = 1;
            }
            packed_lo.extend_from_slice(&blk);
        }
    }
    let wlo = backend::upload_bytes(&device, &packed_lo);
    let olo = backend::alloc_f32(&device, M * OUT);
    let ylo = backend::alloc_f32(&device, M * IN);
    let yslo = backend::alloc_f32(&device, M * IN / 32);
    backend::quantize_q8(
        backend::upload_f32(&device, &x),
        ylo.clone(),
        yslo.clone(),
        M * IN,
    );
    backend::matmul_mm_lds(
        8,
        wlo,
        packed_lo.len() / 4,
        ylo,
        yslo,
        olo.clone(),
        OUT,
        IN,
        M,
    );
    let glo = backend::read_f32(&olo, M * OUT).expect("read");
    println!("probe lo-half: got {:.4} want {lo:.4}", glo[0]);
    println!(
        "probe tokens: got {:.4?}",
        (0..M.min(8)).map(|t| got[t * OUT]).collect::<Vec<_>>()
    );

    // Constant activations: the output is the plain weight sum, so any decode
    // error shows up directly.
    let packed = pack(8, 34);
    let host = host_weights(8, &packed, IN);
    let want: f64 = host[..IN].iter().map(|v| *v as f64).sum();
    let x1 = vec![1.0f32; M * IN];
    let x1_dev = backend::upload_f32(&device, &x1);
    let y1 = backend::alloc_f32(&device, M * IN);
    let ys1 = backend::alloc_f32(&device, M * IN / 32);
    backend::quantize_q8(x1_dev, y1.clone(), ys1.clone(), M * IN);
    let w1 = backend::upload_bytes(&device, &packed);
    let o1 = backend::alloc_f32(&device, M * OUT);
    backend::matmul_mm_lds(
        8,
        w1.clone(),
        packed.len() / 4,
        y1.clone(),
        ys1.clone(),
        o1.clone(),
        OUT,
        IN,
        M,
    );
    let g1 = backend::read_f32(&o1, M * OUT).expect("read");
    let r1 = backend::alloc_f32(&device, M * OUT);
    backend::matmul(8, w1, y1, ys1, r1.clone(), OUT, IN, M);
    let b1 = backend::read_f32(&r1, M * OUT).expect("read");
    println!("wsum: host {want:.5} lds {:.5} fused {:.5}", g1[0], b1[0]);

    // One constant per token: every output row must equal wsum * (t + 1), so a
    // token-misaligned activation read is unambiguous.
    let xt: Vec<f32> = (0..M * IN).map(|i| ((i / IN) + 1) as f32).collect();
    let xt_dev = backend::upload_f32(&device, &xt);
    let yt = backend::alloc_f32(&device, M * IN);
    let yst = backend::alloc_f32(&device, M * IN / 32);
    backend::quantize_q8(xt_dev, yt.clone(), yst.clone(), M * IN);
    let wt = backend::upload_bytes(&device, &packed);
    let ot = backend::alloc_f32(&device, M * OUT);
    backend::matmul_mm_lds(
        8,
        wt.clone(),
        packed.len() / 4,
        yt.clone(),
        yst.clone(),
        ot.clone(),
        OUT,
        IN,
        M,
    );
    let gt = backend::read_f32(&ot, M * OUT).expect("read");
    let rt = backend::alloc_f32(&device, M * OUT);
    backend::matmul(8, wt, yt, yst, rt.clone(), OUT, IN, M);
    let bt = backend::read_f32(&rt, M * OUT).expect("read");
    for t in 0..3.min(M) {
        println!(
            "token {t}: want {:.4} lds {:.4} fused {:.4}",
            want * (t + 1) as f64,
            gt[t * OUT],
            bt[t * OUT]
        );
    }
}
