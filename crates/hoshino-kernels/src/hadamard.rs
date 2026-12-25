//! Prism `prism.hadamard` activation transform.
//!
//! A folded weight is stored as `W_f = W·D·H` (or `W·H·D` for explicit-post).
//! `H` is the normalized Sylvester-Walsh-Hadamard matrix, block-diagonal, so
//! `W·x = W_f·(H·(D·x))`. The butterfly below is that product: signs, then the
//! ±1 transform scaled by `1/√block`. `signs_after` swaps the order for the
//! inverse (`D·(H·x)`) and for explicit-post folds.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use crate::ops::arg;

/// Largest block the shared tile holds. Prism's Qwen3.5 folds are 4096.
pub const BLOCK_MAX: usize = 4096;

/// Four waves. A 64-lane group is one wave and leaves the butterfly's shared
/// loads waiting; four cover that latency without growing the 16 KB tile.
const LANES: usize = 256;

#[cube(launch)]
fn hadamard_blocks(
    x: &mut [f32],
    signs: &[f32],
    n_blocks: usize,
    width: usize,
    block: usize,
    signs_after: u32,
) {
    // One block, staged once. A scalar lane re-read the same elements from
    // VRAM at every stage, and that was the whole decode step.
    let mut tile = Shared::<[f32]>::new_slice(BLOCK_MAX);
    let gid = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if gid < n_blocks {
        let per = width / block;
        let row = gid / per;
        let bi = gid % per;
        let base = row * width + bi * block;
        let sign_base = bi * block;
        let mut i = lane;
        while i < block {
            let mut v = x[base + i];
            if signs_after == 0u32 {
                v *= signs[sign_base + i];
            }
            tile[i] = v;
            i += LANES;
        }
        sync_cube();

        let mut len = 1usize;
        while len < block {
            let mut p = lane;
            let pairs = block / 2usize;
            while p < pairs {
                let j = p % len;
                let at = (p / len) * (len + len) + j;
                let a = tile[at];
                let c = tile[at + len];
                tile[at] = a + c;
                tile[at + len] = a - c;
                p += LANES;
            }
            sync_cube();
            len += len;
        }

        let scale = 1.0f32 / f32::sqrt(f32::cast_from(block));
        let mut i = lane;
        while i < block {
            let mut v = tile[i] * scale;
            if signs_after != 0u32 {
                v *= signs[sign_base + i];
            }
            x[base + i] = v;
            i += LANES;
        }
    }
}

/// Move GDN value heads from tiled order (`[hd, nk, rep]`, head dim innermost)
/// to the grouped order the folded `ssm_out` was built with (`[hd, rep, nk]`).
#[cube(launch)]
fn gdn_regroup(src: &[f32], dst: &mut [f32], rows: usize, hd: usize, nk: usize, rep: usize) {
    let width = hd * nk * rep;
    let i = CUBE_POS_Y as usize * CUBE_COUNT_X as usize * 64usize
        + CUBE_POS_X as usize * 64usize
        + UNIT_POS_X as usize;
    let n = rows * width;
    if i < n {
        let row = i / width;
        let e = i % width;
        let h = e % hd;
        let rest = e / hd;
        let k = rest / rep;
        let r = rest % rep;
        let tiled = (r * nk + k) * hd + h;
        dst[row * width + e] = src[row * width + tiled];
    }
}

fn grid(n: usize) -> (CubeCount, CubeDim) {
    let gx = n.min(65535);
    let gy = n.div_ceil(gx.max(1));
    (
        CubeCount::Static(gx as u32, gy as u32, 1),
        CubeDim::new_1d(64),
    )
}

/// In-place Hadamard over `rows` of `width`. `signs` is one ±1 vector of length
/// `width` (not scaled; the `1/√block` lives in the butterfly).
pub fn hadamard(
    client: &Client,
    x: &Handle,
    signs: &Handle,
    rows: usize,
    width: usize,
    block: usize,
    signs_after: bool,
) {
    assert!(
        block.is_power_of_two() && block <= BLOCK_MAX && width.is_multiple_of(block),
        "hadamard block {block} width {width} does not fit the {BLOCK_MAX} tile"
    );
    let n_blocks = rows * (width / block);
    let n = n_blocks.max(1);
    let gx = n.min(65535);
    let gy = n.div_ceil(gx);
    hadamard_blocks::launch(
        client,
        CubeCount::Static(gx as u32, gy as u32, 1),
        CubeDim::new_1d(LANES as u32),
        arg(x, rows * width),
        arg(signs, width),
        n_blocks,
        width,
        block,
        u32::from(signs_after),
    );
}

/// [`gdn_regroup`] for `rows` token-major value vectors.
pub fn regroup(
    client: &Client,
    src: &Handle,
    dst: &Handle,
    rows: usize,
    hd: usize,
    nk: usize,
    rep: usize,
) {
    let n = rows * hd * nk * rep;
    let groups = n.div_ceil(64).max(1);
    let (count, dim) = grid(groups);
    gdn_regroup::launch(
        client,
        count,
        dim,
        arg(src, n),
        arg(dst, n),
        rows,
        hd,
        nk,
        rep,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fwht(x: &mut [f32], block: usize, signs: &[f32], signs_after: bool) {
        let scale = 1.0 / (block as f32).sqrt();
        for (row, chunk) in x.chunks_mut(signs.len()).enumerate() {
            let _ = row;
            if !signs_after {
                for (v, s) in chunk.iter_mut().zip(signs) {
                    *v *= *s;
                }
            }
            for b in chunk.chunks_mut(block) {
                let mut len = 1;
                while len < block {
                    let mut i = 0;
                    while i < block {
                        for j in 0..len {
                            let (a, c) = (b[i + j], b[i + j + len]);
                            b[i + j] = a + c;
                            b[i + j + len] = a - c;
                        }
                        i += 2 * len;
                    }
                    len *= 2;
                }
                for v in b.iter_mut() {
                    *v *= scale;
                }
            }
            if signs_after {
                for (v, s) in chunk.iter_mut().zip(signs) {
                    *v *= *s;
                }
            }
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn hadamard_matches_the_dense_butterfly() {
        let client = crate::probe_client();
        let block = 16usize;
        let width = 32usize;
        let rows = 2usize;
        let mut x: Vec<f32> = (0..rows * width)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0)
            .collect();
        let signs: Vec<f32> = (0..width)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let mut want = x.clone();
        fwht(&mut want, block, &signs, false);
        let xb = client.create_from_slice(&bytes(&x));
        let sb = client.create_from_slice(&bytes(&signs));
        hadamard(&client, &xb, &sb, rows, width, block, false);
        let got = f32s(&client.read_one(xb).expect("read"));
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        x = got;
        let mut back = x.clone();
        fwht(&mut back, block, &signs, true);
        let xb = client.create_from_slice(&bytes(&x));
        hadamard(&client, &xb, &sb, rows, width, block, true);
        let got = f32s(&client.read_one(xb).expect("read"));
        for (a, b) in got.iter().zip(&back) {
            assert!((a - b).abs() < 1e-4, "inverse {a} vs {b}");
        }

        // The decode block. A 16-wide tile hides a lane mapping that only
        // covers the first wave.
        let block = 4096usize;
        let mut x: Vec<f32> = (0..block)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) / 9.0)
            .collect();
        let signs: Vec<f32> = (0..block)
            .map(|i| if i % 5 == 0 { -1.0 } else { 1.0 })
            .collect();
        let mut want = x.clone();
        fwht(&mut want, block, &signs, false);
        let xb = client.create_from_slice(&bytes(&x));
        let sb = client.create_from_slice(&bytes(&signs));
        hadamard(&client, &xb, &sb, 1, block, block, false);
        let got = f32s(&client.read_one(xb).expect("read wide"));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-3 * b.abs().max(1.0);
            assert!((a - b).abs() <= tol, "wide [{i}] {a} vs {b}");
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn regroup_swaps_tiled_value_heads() {
        let client = crate::probe_client();
        let (hd, nk, rep) = (4usize, 2usize, 2usize);
        let width = hd * nk * rep;
        let src: Vec<f32> = (0..width).map(|i| i as f32).collect();
        let sh = client.create_from_slice(&bytes(&src));
        let dh = client.empty(width * 4);
        regroup(&client, &sh, &dh, 1, hd, nk, rep);
        let got = f32s(&client.read_one(dh).expect("read"));
        for k in 0..nk {
            for r in 0..rep {
                for h in 0..hd {
                    let grouped = (k * rep + r) * hd + h;
                    let tiled = (r * nk + k) * hd + h;
                    assert_eq!(got[grouped], src[tiled]);
                }
            }
        }
    }

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}
