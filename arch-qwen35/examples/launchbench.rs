use hoshino_kernels::{ops::Ops, probe_client};
use std::time::Instant;
fn main() {
    let c = probe_client();
    let buf = c.empty(1024 * 4);
    let t0 = Instant::now();
    for _ in 0..1000 {
        Ops::zero(&c, &buf, 1024);
    }
    let enqueue_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let _ = c.read_one(buf.clone());
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("1000 launches: enqueue={:.1}ms total={:.1}ms per_launch={:.3}ms", enqueue_ms, total_ms, total_ms/1000.0);
    // sync cost
    let t1 = Instant::now();
    for _ in 0..100 { let _ = c.read_one(buf.clone()); }
    println!("100 read_one syncs: {:.2}ms per={:.3}ms", t1.elapsed().as_secs_f64()*1000.0, t1.elapsed().as_secs_f64()*1000.0/100.0);
}
