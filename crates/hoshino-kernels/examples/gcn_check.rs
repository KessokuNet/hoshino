//! Checks the gfx803 instruction wrappers against the host.
//!
//! `v_mad_i32_i24` takes 24-bit signed operands and its sum wraps into 32 bits; the packed trick
//! the expert kernels use puts two 8-bit weight rows in one operand (`w0 + (w1 << 16)`) and reads
//! both products out of the result. Both shapes are compared against i64 arithmetic on the host.
//!
//! ```text
//! HOSHINO_DEVICE=rocm cargo run --release -p hoshino-kernels --features rocm --example gcn_check
//! ```

use cubecl::prelude::*;
use cubecl_runtime::server::Handle;
use hoshino_kernels::gcn;

#[cube(launch)]
fn mad24_check(a: &[i32], b: &[i32], c: &[i32], out: &mut [i32]) {
    let i = ABSOLUTE_POS;
    if i < a.len() {
        out[i] = gcn::mad24(a[i], b[i], c[i]);
    }
}

#[cube(launch)]
fn sad_check(a: &[u32], b: &[u32], out: &mut [i32]) {
    let i = ABSOLUTE_POS;
    if i < a.len() {
        out[i] = gcn::sad_u8(a[i], b[i], 0i32);
    }
}

#[cube(launch)]
fn bfe_check(a: &[i32], offsets: &[i32], widths: &[i32], out: &mut [i32]) {
    let i = ABSOLUTE_POS;
    if i < a.len() {
        out[i] = gcn::bfe_i32(a[i], offsets[i], widths[i]);
    }
}

fn arg(handle: &Handle) -> BufferArg {
    BufferArg::Handle {
        handle: cubecl::frontend::BufferBinding::from(cubecl::frontend::TensorBinding {
            handle: handle.clone().binding(),
            strides: cubecl_zspace::Strides::new(&[1]),
            shape: cubecl_zspace::Shape::new([1]),
            tiling: cubecl_zspace::Tiling::UNTILED,
        }),
    }
}

fn i32s(client: &Client, values: &[i32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn u32s(client: &Client, values: &[u32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn read_i32(client: &Client, handle: &Handle, n: usize) -> Vec<i32> {
    let bytes = client
        .read(vec![handle.clone()])
        .expect("read back")
        .pop()
        .expect("read back");
    bytes
        .chunks_exact(4)
        .take(n)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The 24-bit value `v` as the instruction reads it.
fn sext24(v: u32) -> i64 {
    let low = (v & 0x00FF_FFFF) as i64;
    if low & 0x0080_0000 != 0 {
        low - 0x0100_0000
    } else {
        low
    }
}

fn main() {
    let client = hoshino_kernels::hip_client();
    let n = 64usize;

    // Alternate the sign so a missing sign extension or a plain 32-bit multiply shows up.
    let a: Vec<i32> = (0..n)
        .map(|i| {
            let v = ((i as i64 * 37) % 2000) - 1000;
            if i % 2 == 0 { v as i32 } else { -v as i32 }
        })
        .collect();
    let b: Vec<i32> = (0..n)
        .map(|i| ((i as i64 * 53) % 900) as i32 - 450)
        .collect();
    let c: Vec<i32> = (0..n).map(|i| (i as i32) * 7 - 200).collect();

    let (ha, hb, hc) = (i32s(&client, &a), i32s(&client, &b), i32s(&client, &c));
    let out = client.empty(n * 4);
    mad24_check::launch(
        &client,
        CubeCount::Static((n as u32).div_ceil(64), 1, 1),
        CubeDim::new_1d(64),
        arg(&ha),
        arg(&hb),
        arg(&hc),
        arg(&out),
    );
    let got = read_i32(&client, &out, n);
    let mut bad = 0usize;
    for i in 0..n {
        let want = (a[i] as i64 * b[i] as i64 + c[i] as i64) as i32;
        if got[i] != want {
            if bad < 4 {
                println!("mad24 {i}: got {} want {want}", got[i]);
            }
            bad += 1;
        }
    }
    println!("mad24 mismatches {bad}/{n}");

    // Two int8 rows in one operand: `w0 + (w1 << 16)` times `a0 + (a1 << 16)`.
    let packed_w: Vec<u32> = (0..n)
        .map(|i| {
            let w0 = ((i as i32 * 11) % 255) - 127;
            let w1 = ((i as i32 * 29) % 255) - 127;
            ((w0 as u32) & 0xFF) | (((w1 as u32) & 0xFF) << 16)
        })
        .collect();
    let packed_a: Vec<u32> = (0..n)
        .map(|i| {
            let a0 = ((i as i32 * 7) % 255) - 127;
            let a1 = ((i as i32 * 13) % 255) - 127;
            ((a0 as u32) & 0xFF) | (((a1 as u32) & 0xFF) << 16)
        })
        .collect();
    let hw = u32s(&client, &packed_w);
    let ha2 = u32s(&client, &packed_a);
    let zero = i32s(&client, vec![0i32; n].as_slice());
    let out2 = client.empty(n * 4);
    mad24_check::launch(
        &client,
        CubeCount::Static((n as u32).div_ceil(64), 1, 1),
        CubeDim::new_1d(64),
        arg(&hw),
        arg(&ha2),
        arg(&zero),
        arg(&out2),
    );
    let got2 = read_i32(&client, &out2, n);
    let mut bad2 = 0usize;
    for i in 0..n {
        let want0 = sext24(packed_w[i]) * sext24(packed_a[i]);
        let field = ((got2[i] as u32) & 0xFFFF) as i64;
        let want_low = want0 & 0xFFFF;
        if field != want_low {
            if bad2 < 4 {
                println!(
                    "packed {i}: got low {field} want {want_low} (full {})",
                    got2[i]
                );
            }
            bad2 += 1;
        }
    }
    println!("packed low-field mismatches {bad2}/{n}");

    // Byte sums: `v_sad_u8` adds the four absolute byte differences.
    let ba: Vec<u32> = (0..n)
        .map(|i| 0x0102_0304u32.wrapping_mul(i as u32 + 1))
        .collect();
    let bb: Vec<u32> = (0..n)
        .map(|i| 0x0506_0708u32.wrapping_mul(i as u32 + 3))
        .collect();
    let (hba, hbb) = (u32s(&client, &ba), u32s(&client, &bb));
    let out3 = client.empty(n * 4);
    sad_check::launch(
        &client,
        CubeCount::Static((n as u32).div_ceil(64), 1, 1),
        CubeDim::new_1d(64),
        arg(&hba),
        arg(&hbb),
        arg(&out3),
    );
    let got3 = read_i32(&client, &out3, n);
    let mut bad3 = 0usize;
    for i in 0..n {
        let want: i32 = (0..4)
            .map(|k| {
                let x = ((ba[i] >> (8 * k)) & 0xFF) as i32;
                let y = ((bb[i] >> (8 * k)) & 0xFF) as i32;
                (x - y).abs()
            })
            .sum();
        if got3[i] != want {
            if bad3 < 4 {
                println!("sad {i}: got {} want {want}", got3[i]);
            }
            bad3 += 1;
        }
    }
    println!("sad mismatches {bad3}/{n}");

    // Sign-extended bitfield extract.
    let vals: Vec<i32> = (0..n)
        .map(|i| (i as i32).wrapping_mul(-37_123_457))
        .collect();
    let offs: Vec<i32> = (0..n).map(|i| (i % 24) as i32).collect();
    let widths: Vec<i32> = (0..n).map(|i| 1 + (i % 8) as i32).collect();
    let (hv, ho, hwd) = (
        i32s(&client, &vals),
        i32s(&client, &offs),
        i32s(&client, &widths),
    );
    let out4 = client.empty(n * 4);
    bfe_check::launch(
        &client,
        CubeCount::Static((n as u32).div_ceil(64), 1, 1),
        CubeDim::new_1d(64),
        arg(&hv),
        arg(&ho),
        arg(&hwd),
        arg(&out4),
    );
    let got4 = read_i32(&client, &out4, n);
    let mut bad4 = 0usize;
    for i in 0..n {
        let width = widths[i] as u32;
        let shifted = (vals[i] as u32) >> offs[i];
        let masked = shifted & ((1u32 << width) - 1);
        let signed = ((masked << (32 - width)) as i32) >> (32 - width);
        if got4[i] != signed {
            if bad4 < 4 {
                println!("bfe {i}: got {} want {signed}", got4[i]);
            }
            bad4 += 1;
        }
    }
    println!("bfe mismatches {bad4}/{n}");

    if bad + bad2 + bad3 + bad4 == 0 {
        println!("gcn instructions match the reference");
    } else {
        println!("gcn instructions disagree with the reference");
        std::process::exit(1);
    }
}
