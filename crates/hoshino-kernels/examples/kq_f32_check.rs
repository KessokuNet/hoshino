//! Correctness check for the f32-activation K-quant matvec
//! (`Ops::matvec_f32_act`, ported from infr's `kq_fma` GEMVs).
//!
//! Packs deterministic Q4_K / Q5_K / Q6_K weights, dequantizes them on the
//! host, and compares the device dot against an exact f64 reference over the
//! same f32 activations. Run with:
//!
//! ```text
//! cargo run --release -p hoshino-kernels --example kq_f32_check
//! ```

use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_kernels::ops::Ops;

const OUT: usize = 96;
const IN: usize = 512;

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

/// `OUT` rows of `IN` values for `kind`, with sane f16 scales.
fn pack(kind: u32, block_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let nb = IN / 256;
    for r in 0..OUT {
        for b in 0..nb {
            let mut blk = bytes(block_bytes, (r * 977 + b * 31 + kind as usize) as u64);
            blk[0] = 0x00;
            blk[1] = 0x24;
            if block_bytes >= 4 {
                blk[2] = 0x00;
                blk[3] = 0x1C;
            }
            out.extend_from_slice(&blk);
        }
    }
    out
}

fn host_weights(kind: u32, packed: &[u8]) -> Vec<f32> {
    let rb = hoshino_num::row_bytes(kind, IN).expect("row bytes");
    let mut w = Vec::with_capacity(OUT * IN);
    for r in 0..OUT {
        let row = &packed[r * rb..(r + 1) * rb];
        w.extend(hoshino_num::dequant_row(kind, row, IN).expect("dequant"));
    }
    w
}

fn check(kind: u32, block_bytes: usize) {
    let packed = pack(kind, block_bytes);
    let host = host_weights(kind, &packed);
    let x: Vec<f32> = (0..IN)
        .map(|i| ((i as f32 * 0.011).sin() * 2.3) + 0.2 * ((i % 7) as f32))
        .collect();

    let mut padded = packed.clone();
    padded.extend_from_slice(&[0, 0, 0, 0]);

    let client = hoshino_kernels::probe_client();
    let w = client.create_from_slice(&padded);
    let xd = client.create_from_slice(bytemuck(&x));
    let out = client.empty(OUT * 4);
    Ops::matvec_f32_act(
        &client,
        hoshino_num::QuantFormat::from_kind(kind).expect("format"),
        &w,
        &xd,
        &out,
        OUT,
        IN,
    );
    let got = read_f32_handle(&client, &out, OUT);

    let mut worst = 0.0f32;
    let mut worst_row = 0usize;
    for r in 0..OUT {
        let mut acc = 0.0f64;
        for k in 0..IN {
            acc += (host[r * IN + k] as f64) * (x[k] as f64);
        }
        let want = acc as f32;
        let err = (got[r] - want).abs() / want.abs().max(1.0);
        if err > worst {
            worst = err;
            worst_row = r;
        }
    }
    println!(
        "kind {kind}: max rel err {worst:.3e} (row {worst_row})  got {:.5} want {:.5}",
        got[worst_row],
        {
            let mut acc = 0.0f64;
            for k in 0..IN {
                acc += (host[worst_row * IN + k] as f64) * (x[k] as f64);
            }
            acc as f32
        }
    );
    assert!(worst < 2e-5, "kind {kind} f32 matvec off: {worst:.3e}");
}

fn bytemuck(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn read_f32_handle(client: &Client, buf: &Handle, n: usize) -> Vec<f32> {
    let bytes = client.read_one(buf.clone()).expect("read back");
    let raw: &[u8] = &bytes;
    raw[..n * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    check(12, 144);
    check(13, 176);
    check(14, 210);
    println!("kq f32 matvec matches the host reference");
}
