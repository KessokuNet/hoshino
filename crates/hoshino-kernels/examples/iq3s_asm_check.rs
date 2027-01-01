//! Checks the IQ3_S integer dot against integer arithmetic on the host.
//!
//! IQ3_S codes are odd integers of magnitude at most 15, so two weight rows fit one 24-bit
//! operand (`c0 + (c1 << 16)`) and one `v_mad_i32_i24` with an int8 activation accumulates both
//! products. Two terms keep the low field inside int16 (`16 * 15 * 127 = 30480`), so a partial
//! sum starts at `0x8000` and the two fields are read out separately. The activations are the q8
//! blocks `quantize_q8` produces.
//!
//! `UNIFORM=1` zeroes the scale nibbles and sets every activation to 127, which makes each output
//! an exact multiple of 127 and so an exact check of the field extraction, not just a rounded one.
//!
//! ```text
//! cargo run --release -p hoshino-kernels --features rocm --example iq3s_asm_check
//! ```

use cubecl::prelude::*;
use cubecl_runtime::server::Handle;
use hoshino_kernels::gcn;

const BLOCK_BYTES: usize = 110;
const QK_K: usize = 256;

#[cube]
fn byte_at(w: &[u32], at: usize) -> u32 {
    let sh = u32::cast_from((at % 4usize) * 8usize);
    (w[at / 4usize] >> sh) & 0xFFu32
}

#[cube(launch)]
pub fn iq3s_i8_dot(
    w: &[u32],
    grid: &[u32],
    x: &[u32],
    xs: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let p = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let nb = in_dim / QK_K;
    let row_bytes = BLOCK_BYTES * nb;
    let base0 = 2usize * p * row_bytes;
    let base1 = base0 + row_bytes;

    let mut lo = 0.0f32;
    let mut hi = 0.0f32;

    for b in 0..nb {
        let b0 = base0 + b * BLOCK_BYTES;
        let b1 = base1 + b * BLOCK_BYTES;
        let d0 = hoshino_num::f16_word_at(w, b0);
        let d1 = hoshino_num::f16_word_at(w, b1);

        for s in 0..8usize {
            let qs0 = b0 + 2usize + (s / 2usize) * 16usize + (s % 2usize) * 8usize;
            let qs1 = b1 + 2usize + (s / 2usize) * 16usize + (s % 2usize) * 8usize;
            let sg0 = b0 + 74usize + (s / 2usize) * 8usize + (s % 2usize) * 4usize;
            let sg1 = b1 + 74usize + (s / 2usize) * 8usize + (s % 2usize) * 4usize;
            let qh0 = byte_at(w, b0 + 66usize + s);
            let qh1 = byte_at(w, b1 + 66usize + s);

            let step0 = byte_at(w, b0 + 106usize + s / 2usize);
            let step1 = byte_at(w, b1 + 106usize + s / 2usize);
            let n0 = if s % 2usize == 0 {
                step0 & 0xFu32
            } else {
                (step0 >> 4u32) & 0xFu32
            };
            let n1 = if s % 2usize == 0 {
                step1 & 0xFu32
            } else {
                (step1 >> 4u32) & 0xFu32
            };
            let dw0 = d0 * (1.0f32 + 2.0f32 * f32::cast_from(n0));
            let dw1 = d1 * (1.0f32 + 2.0f32 * f32::cast_from(n1));
            let xd = xs[t * (in_dim / 32usize) + b * 8usize + s];
            let xw = (t * in_dim + b * QK_K + s * 32usize) / 4usize;

            for l in 0..4usize {
                let i1_0 = byte_at(w, qs0 + 2usize * l)
                    | ((qh0 << u32::cast_from(8usize - 2usize * l)) & 256u32);
                let i2_0 = byte_at(w, qs0 + 2usize * l + 1usize)
                    | ((qh0 << u32::cast_from(7usize - 2usize * l)) & 256u32);
                let i1_1 = byte_at(w, qs1 + 2usize * l)
                    | ((qh1 << u32::cast_from(8usize - 2usize * l)) & 256u32);
                let i2_1 = byte_at(w, qs1 + 2usize * l + 1usize)
                    | ((qh1 << u32::cast_from(7usize - 2usize * l)) & 256u32);
                let g10 = grid[i1_0 as usize];
                let g20 = grid[i2_0 as usize];
                let g11 = grid[i1_1 as usize];
                let g21 = grid[i2_1 as usize];
                let m0 = byte_at(w, sg0 + l);
                let m1 = byte_at(w, sg1 + l);

                for j in 0..4usize {
                    let bit = u32::cast_from(j);
                    let bit4 = u32::cast_from(4usize + j);
                    let n0 = i32::cast_from((m0 >> bit) & 1u32);
                    let n1 = i32::cast_from((m1 >> bit) & 1u32);
                    let n0b = i32::cast_from((m0 >> bit4) & 1u32);
                    let n1b = i32::cast_from((m1 >> bit4) & 1u32);
                    let sh = u32::cast_from(8usize * j);
                    let a0 = i32::cast_from((g10 >> sh) & 0xFFu32);
                    let b0 = i32::cast_from((g20 >> sh) & 0xFFu32);
                    let a1 = i32::cast_from((g11 >> sh) & 0xFFu32);
                    let b1 = i32::cast_from((g21 >> sh) & 0xFFu32);
                    let c0_a = if n0 == 1i32 { 0i32 - a0 } else { a0 };
                    let c0_b = if n0b == 1i32 { 0i32 - b0 } else { b0 };
                    let c1_a = if n1 == 1i32 { 0i32 - a1 } else { a1 };
                    let c1_b = if n1b == 1i32 { 0i32 - b1 } else { b1 };
                    let iw0 = xw + 2usize * l;
                    let xa =
                        gcn::bfe_i32(x[iw0] as i32, i32::cast_from((j % 4usize) * 8usize), 8i32);
                    let xb = gcn::bfe_i32(
                        x[iw0 + 1usize] as i32,
                        i32::cast_from((j % 4usize) * 8usize),
                        8i32,
                    );
                    // Each term starts from an explicit constant, so the flush bias never depends on
                    // a variable the asm rewrites in place.
                    let wp_a = (c0_a + 16i32) | ((c1_a + 16i32) << 16i32);
                    let mut acc = gcn::mad24(wp_a, xa, 0x8000i32);
                    let wp_b = (c0_b + 16i32) | ((c1_b + 16i32) << 16i32);
                    acc = gcn::mad24(wp_b, xb, acc);
                    let sxa = xa + xb;
                    let s0 = (acc & 0xFFFFi32) - 0x8000i32 - 16i32 * sxa;
                    let s1 = gcn::bfe_i32(acc, 16i32, 16i32) - 16i32 * sxa;
                    lo += f32::cast_from(s0) * dw0 * xd;
                    hi += f32::cast_from(s1) * dw1 * xd;
                }
            }
        }
    }

    out[t * out_dim + 2usize * p] = lo;
    out[t * out_dim + 2usize * p + 1usize] = hi;
}

/// The 32 signed codes of sub-block `s` of `block`, before any scale.
#[cube(launch)]
fn decode_probe(w: &[u32], grid: &[u32], out: &mut [f32]) {
    let s = CUBE_POS_Y as usize;
    let b = CUBE_POS_X as usize;
    let base = b * BLOCK_BYTES;
    let qs = base + 2usize + (s / 2usize) * 16usize + (s % 2usize) * 8usize;
    let sg = base + 74usize + (s / 2usize) * 8usize + (s % 2usize) * 4usize;
    let qh = byte_at(w, base + 66usize + s);
    for l in 0..4usize {
        let i1 =
            byte_at(w, qs + 2usize * l) | ((qh << u32::cast_from(8usize - 2usize * l)) & 256u32);
        let i2 = byte_at(w, qs + 2usize * l + 1usize)
            | ((qh << u32::cast_from(7usize - 2usize * l)) & 256u32);
        let g1 = grid[i1 as usize];
        let g2 = grid[i2 as usize];
        let m = byte_at(w, sg + l);
        for j in 0..4usize {
            let n = i32::cast_from((m >> u32::cast_from(j)) & 1u32);
            let n4 = i32::cast_from((m >> u32::cast_from(4usize + j)) & 1u32);
            let a = i32::cast_from((g1 >> u32::cast_from(8usize * j)) & 0xFFu32);
            let c = i32::cast_from((g2 >> u32::cast_from(8usize * j)) & 0xFFu32);
            let at = b * 256usize + s * 32usize + l * 8usize + j;
            out[at] = f32::cast_from(if n == 1i32 { 0i32 - a } else { a });
            out[at + 4usize] = f32::cast_from(if n4 == 1i32 { 0i32 - c } else { c });
        }
    }
}

/// Eight `mad24`s into one accumulator, the pattern the expert dot uses.
#[cube(launch)]
fn acc_probe(out: &mut [f32]) {
    let mut acc = 0x8000i32;
    for i in 0..8usize {
        let c = i32::cast_from(i) + 1i32;
        acc = gcn::mad24(c, 127i32, acc);
    }
    out[0] = f32::cast_from((acc & 0xFFFFi32) - 0x8000i32);
    out[1] = f32::cast_from(gcn::bfe_i32(acc, 16i32, 16i32));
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

fn u32s(client: &Client, values: &[u32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn f32s(client: &Client, values: &[f32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn read_f32(client: &Client, handle: &Handle, n: usize) -> Vec<f32> {
    let bytes = client
        .read(vec![handle.clone()])
        .expect("read back")
        .pop()
        .expect("read back");
    bytes
        .chunks_exact(4)
        .take(n)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rng(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as u32
}

/// The int8 code of value `g` of sub-block `s` in `block`, as the oracle decodes it.
fn code_at(block: &[u8], s: usize, g: usize) -> i32 {
    let qs = &block[2..66];
    let qh = block[66 + s] as u32;
    let signs = &block[74..106];
    let qsi = (s / 2) * 16 + (s % 2) * 8;
    let signi = (s / 2) * 8 + (s % 2) * 4;
    let l = g / 8;
    let idx = if g % 8 < 4 {
        (qs[qsi + 2 * l] as u32 | ((qh << (8 - 2 * l)) & 256)) as usize
    } else {
        (qs[qsi + 2 * l + 1] as u32 | ((qh << (7 - 2 * l)) & 256)) as usize
    };
    let word = hoshino_num::blocks::iq::iq3s_grid[idx];
    let byte = ((word >> (8 * (g % 4))) & 0xFF) as i32;
    if signs[signi + l] & (1 << (g % 8)) != 0 {
        -byte
    } else {
        byte
    }
}

fn main() {
    let client = hoshino_kernels::hip_client();
    let (out_dim, in_dim, tokens) = (8usize, 512usize, 4usize);
    let nb = in_dim / QK_K;
    let row_bytes = BLOCK_BYTES * nb;
    let uniform = std::env::var("UNIFORM").is_ok();

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut blocks = vec![0u8; out_dim * row_bytes];
    for row in 0..out_dim {
        for b in 0..nb {
            let base = row * row_bytes + b * 110;
            let blk = &mut blocks[base..base + 110];
            blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
            for byte in blk[2..].iter_mut() {
                *byte = rng(&mut state) as u8;
            }
            if uniform {
                blk[106..110].fill(0);
            }
        }
    }

    // Snapshot after every edit to `blocks`: the device reads this copy, the oracle reads `blocks`.
    let mut words = vec![0u32; blocks.len() / 4 + 1];
    for (i, word) in words.iter_mut().take(blocks.len() / 4).enumerate() {
        *word = u32::from_le_bytes([
            blocks[4 * i],
            blocks[4 * i + 1],
            blocks[4 * i + 2],
            blocks[4 * i + 3],
        ]);
    }

    let activations: Vec<f32> = (0..tokens * in_dim)
        .map(|i| {
            let v = i as f32 * 0.37 + 1.0;
            if uniform {
                127.0
            } else if i % 3 == 0 {
                -v
            } else {
                v * 0.5
            }
        })
        .collect();
    let mut x = vec![0u32; tokens * in_dim / 4];
    let mut xs = vec![0f32; tokens * in_dim / 32];
    let mut codes = vec![0i32; tokens * in_dim];
    for blk in 0..tokens * in_dim / 32 {
        let base = blk * 32;
        let amax = activations[base..base + 32]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for k in 0..8 {
            let mut word = 0u32;
            for j in 0..4 {
                let v = activations[base + 4 * k + j] * inv;
                let r = if v >= 0.0 { v + 0.5 } else { v - 0.5 };
                let q = code(r) as u32;
                codes[base + 4 * k + j] = code(r);
                word |= (q & 0xFF) << (8 * j);
            }
            x[base / 4 + k] = word;
        }
        xs[blk] = d;
    }

    let mut want = vec![0f64; tokens * out_dim];
    for t in 0..tokens {
        for row in 0..out_dim {
            let mut sum = 0f64;
            for b in 0..nb {
                let block = &blocks[row * row_bytes + b * 110..row * row_bytes + (b + 1) * 110];
                let d = 1.0f64;
                for s in 0..8 {
                    let step = if s % 2 == 0 {
                        block[106 + s / 2] & 0x0F
                    } else {
                        (block[106 + s / 2] >> 4) & 0x0F
                    } as f64;
                    let scale = d * (1.0 + 2.0 * step);
                    let mut part = 0i64;
                    for g in 0..32 {
                        let idx = b * QK_K + s * 32 + g;
                        part += code_at(block, s, g) as i64 * codes[t * in_dim + idx] as i64;
                    }
                    sum += part as f64 * scale * xs[t * in_dim / 32 + b * 8 + s] as f64;
                }
            }
            want[t * out_dim + row] = sum;
        }
    }

    let grid = u32s(&client, &hoshino_num::blocks::iq::iq3s_grid);
    let hw = u32s(&client, &words);

    // Decode first: the dot is only as good as the codes it multiplies.
    let probe = client.empty(nb * 256 * 4);
    decode_probe::launch(
        &client,
        CubeCount::Static(nb as u32, 8, 1),
        CubeDim::new_1d(1),
        arg(&hw),
        arg(&grid),
        arg(&probe),
    );
    let decoded_all = read_f32(&client, &probe, nb * 256);

    let mut badcodes = 0usize;
    for b in 0..nb {
        let block = &blocks[b * 110..(b + 1) * 110];
        for s in 0..8 {
            for g in 0..32 {
                let want = code_at(block, s, g) as f32;
                let got = decoded_all[b * 256 + s * 32 + g];
                if got != want {
                    if badcodes < 8 {
                        println!("code b={b} s={s} g={g}: got {got} want {want}");
                    }
                    badcodes += 1;
                }
            }
        }
    }
    println!("iq3s decode: {badcodes} mismatches over {}", nb * 256);
    assert!(badcodes == 0, "the IQ3_S decode does not match the oracle");

    let hx = u32s(&client, &x);
    let hxs = f32s(&client, &xs);
    let acc_out = client.empty(2 * 4);
    acc_probe::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        arg(&acc_out),
    );
    let acc_got = read_f32(&client, &acc_out, 2);
    println!("acc_probe {acc_got:?} (want [4572.0, 0.0])");
    assert_eq!(
        acc_got,
        vec![4572.0f32, 0.0],
        "the mad24 accumulator pattern is not exact"
    );

    let out = client.empty(tokens * out_dim * 4);
    iq3s_i8_dot::launch(
        &client,
        CubeCount::Static((out_dim / 2) as u32, tokens as u32, 1),
        CubeDim::new_1d(1),
        arg(&hw),
        arg(&grid),
        arg(&hx),
        arg(&hxs),
        arg(&out),
        out_dim,
        in_dim,
    );
    let got = read_f32(&client, &out, tokens * out_dim);

    let mut worst = 0f64;
    let mut bad = 0usize;
    for i in 0..tokens * out_dim {
        let diff = (got[i] as f64 - want[i]).abs();
        let rel = diff / want[i].abs().max(1.0);
        worst = worst.max(rel);
        if rel > 1e-4 {
            bad += 1;
            if bad < 6 {
                println!("[{i}] got {} want {}", got[i], want[i]);
            }
        }
    }
    println!(
        "iq3s dot: {bad} mismatches over {}, worst relative {worst:.3e}",
        tokens * out_dim
    );
    assert_eq!(bad, 0, "the integer dot does not match the host");
    println!("iq3s integer dot matches the reference");
}

/// Round half away from zero, as the kernel's quantizer does.
fn code(v: f32) -> i32 {
    v as i32
}
