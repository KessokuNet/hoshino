//! routed_topk parity: device top-k vs the host route() ordering.
use hoshino_kernels::backend;

fn host_route(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(k);
    let top = logits[order[0]];
    let mut w: Vec<f32> = order.iter().map(|&e| (logits[e] - top).exp()).collect();
    let sum: f32 = w.iter().sum();
    for v in &mut w {
        *v /= sum;
    }
    (order, w)
}

fn main() {
    let device = backend::vulkan_device();
    let n = 256usize;
    let k = 8usize;
    // deterministic pseudo-random logits with a few ties
    let mut logits: Vec<f32> = (0..n)
        .map(|i| ((((i as u32).wrapping_mul(2654435761u32)) >> 8) % 1000) as f32 * 0.013 - 6.0)
        .collect();
    logits[3] = logits[7];
    logits[200] = 3.0;
    let lt = backend::upload_f32(&device, &logits);
    let (sel_t, wt_t) = backend::routed_topk(
        lt,
        backend::alloc_f32(&device, k),
        backend::alloc_f32(&device, k),
        n,
        k,
    );
    let sel = backend::read_f32(&sel_t, k).unwrap();
    let wt = backend::read_f32(&wt_t, k).unwrap();
    let got_e: Vec<usize> = sel.iter().map(|v| *v as usize).collect();
    let (want_e, want_w) = host_route(&logits, k);
    println!("device experts: {got_e:?}");
    println!("host   experts: {want_e:?}");
    println!("device weights: {wt:?}");
    println!("host   weights: {want_w:?}");
    let ok_e = got_e == want_e;
    let ok_w = wt.iter().zip(&want_w).all(|(a, b)| (a - b).abs() < 1e-6);
    println!("experts_match={ok_e} weights_match={ok_w}");
    assert!(ok_e && ok_w, "routed_topk parity failed");
    println!("PARITY OK");
}
