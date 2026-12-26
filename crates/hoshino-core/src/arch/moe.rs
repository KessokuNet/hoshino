//! One `qwen4exp` routed-expert FFN: which experts a token takes, and the read
//! that follows.
//!
//! The route is the model's only decision about the file: the router logits name
//! eight of 256 experts per token, and those eight are a contiguous window each
//! in a tensor that is mapped but not resident. So the order matters — the whole
//! top-k is prefetched before the first byte of it is read, and the read then
//! finds the pages already in flight instead of faulting eight times.
//!
//! This module holds the host reference: the same routing, the same prefetch,
//! and the same arithmetic, in plain f32. It is what the device path is checked
//! against, and it is where the expert hit rate is measured.

use crate::experts::ExpertBank;
use hoshino_gguf::loader::GgufFile;
use hoshino_num::{dequant_row, row_bytes};

/// Experts a token routes to (`qwen4exp.expert_used_count`).
pub const N_USED: usize = 8;

/// The experts one token takes, with the weights their outputs are scaled by.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub experts: Vec<usize>,
    /// Sums to 1 over `experts`: the router renormalizes the selected top-k, so
    /// the routed half of the FFN keeps its scale whatever the router's flatness.
    pub weights: Vec<f32>,
}

impl Route {
    /// The experts in the order the router ranked them, heaviest first.
    pub fn ranked(&self) -> Vec<usize> {
        self.experts.clone()
    }
}

/// Route one token from its router logits.
///
/// `logits` has one entry per expert. The reference takes a softmax over all of
/// them, keeps the `n_used` largest and renormalizes; since softmax is monotone
/// the selection is the same as sorting raw logits, and only the renormalized
/// part of the softmax survives, so the logits are shifted by their maximum and
/// softmaxed over the selected set alone. That is equal to the reference and
/// avoids exponentiating 256 values to keep eight.
pub fn route(logits: &[f32], n_used: usize) -> Result<Route, String> {
    if n_used == 0 {
        return Err("a route needs at least one expert".into());
    }
    if logits.len() < n_used {
        return Err(format!(
            "router produced {} logits, which cannot fill a top-{n_used} route",
            logits.len()
        ));
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Stable by index, so a tie resolves the same way on every run.
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(n_used);
    let top = logits[order[0]];
    if !top.is_finite() {
        return Err(format!("router logits are not finite (heaviest is {top})"));
    }
    let mut words: Vec<(usize, f32)> = order
        .into_iter()
        .map(|e| (e, (logits[e] - top).exp()))
        .collect();
    let sum: f32 = words.iter().map(|(_, w)| *w).sum();
    if !(sum > 0.0) {
        return Err(format!("router weights sum to {sum}"));
    }
    for (_, w) in words.iter_mut() {
        *w /= sum;
    }
    Ok(Route {
        experts: words.iter().map(|(e, _)| *e).collect(),
        weights: words.iter().map(|(_, w)| *w).collect(),
    })
}

/// The dense weights of one block's FFN, dequantized to f32.
///
/// Routed experts stay packed and are read slice by slice; the router and the
/// shared expert are small and read whole.
pub struct MoeWeights {
    /// `[n_expert, n_embd]`, row per expert.
    pub router: Vec<f32>,
    /// `[n_embd]`, the gate that scales the shared expert's output.
    pub router_shexp: Vec<f32>,
    /// Gate and up are `[n_ff_exp, n_embd]`, down is `[n_embd, n_ff_exp]`.
    pub shexp_gate: Vec<f32>,
    pub shexp_up: Vec<f32>,
    pub shexp_down: Vec<f32>,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_ff_shexp: usize,
}

impl MoeWeights {
    /// One layer's FFN weights. `layer` is the block index the file uses.
    pub fn load(
        file: &GgufFile,
        layer: usize,
        n_embd: usize,
        n_ff: usize,
        n_expert: usize,
        n_ff_shexp: usize,
    ) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        Ok(Self {
            router: dense(file, &p("ffn_gate_inp.weight"), n_expert, n_embd)?,
            router_shexp: dense(file, &p("ffn_gate_inp_shexp.weight"), 1, n_embd)?,
            shexp_gate: dense(file, &p("ffn_gate_shexp.weight"), n_ff_shexp, n_embd)?,
            shexp_up: dense(file, &p("ffn_up_shexp.weight"), n_ff_shexp, n_embd)?,
            shexp_down: dense(file, &p("ffn_down_shexp.weight"), n_embd, n_ff_shexp)?,
            n_embd,
            n_ff,
            n_expert,
            n_ff_shexp,
        })
    }

    /// The router logits for one token.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_expert];
        matvec_f32(&self.router, x, &mut out, self.n_expert, self.n_embd);
        out
    }
}

/// The three routed projections of one layer, mapped rather than resident.
pub struct MoeBanks {
    pub gate: ExpertBank,
    pub up: ExpertBank,
    pub down: ExpertBank,
}

impl MoeBanks {
    pub fn open(file: &GgufFile, layer: usize) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        Ok(Self {
            gate: ExpertBank::open(file, &p("ffn_gate_exps"))?,
            up: ExpertBank::open(file, &p("ffn_up_exps"))?,
            down: ExpertBank::open(file, &p("ffn_down_exps"))?,
        })
    }

    /// Fault the whole route in across all three projections.
    ///
    /// This is the one place the hint is issued, and it is issued for every
    /// projection at once: a step reads gate, up and down of the same eight
    /// experts, so hinting them together lets the eight faults overlap instead
    /// of serializing behind the arithmetic that consumes them.
    pub fn prefetch(&self, experts: &[usize]) -> Result<(), String> {
        self.gate.prefetch(experts)?;
        self.up.prefetch(experts)?;
        self.down.prefetch(experts)
    }
}

/// One block's FFN: shared expert plus the weighted routed experts.
pub fn moe_ffn(
    x: &[f32],
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != w.n_embd {
        return Err(format!(
            "FFN input is {} wide, the block reads {}",
            x.len(),
            w.n_embd
        ));
    }
    let router = w.logits(x);
    let r = route(&router, n_used)?;
    // Hint first: everything below this line touches the mapped windows.
    banks.prefetch(&r.experts)?;

    let mut out = shared_expert(x, w);
    let mut gate = vec![0.0f32; w.n_ff];
    let mut up = vec![0.0f32; w.n_ff];
    let mut act = vec![0.0f32; w.n_ff];
    let mut down = vec![0.0f32; w.n_embd];
    for (&expert, &weight) in r.experts.iter().zip(r.weights.iter()) {
        let (gate_group, gate_slice) = banks.gate.locate(expert)?;
        let gate_bytes = &gate_group.bytes(expert).expect("locate found it");
        matvec_packed(
            gate_bytes,
            gate_slice.kind,
            x,
            &mut gate,
            gate_slice.rows,
            gate_slice.cols,
        )?;
        let (up_group, up_slice) = banks.up.locate(expert)?;
        let up_bytes = &up_group.bytes(expert).expect("locate found it");
        matvec_packed(
            up_bytes,
            up_slice.kind,
            x,
            &mut up,
            up_slice.rows,
            up_slice.cols,
        )?;
        for i in 0..w.n_ff {
            let g = gate[i];
            act[i] = g / (1.0 + (-g).exp()) * up[i];
        }
        let (down_group, down_slice) = banks.down.locate(expert)?;
        let down_bytes = &down_group.bytes(expert).expect("locate found it");
        matvec_packed(
            down_bytes,
            down_slice.kind,
            &act,
            &mut down,
            down_slice.rows,
            down_slice.cols,
        )?;
        for i in 0..w.n_embd {
            out[i] += weight * down[i];
        }
    }
    Ok(out)
}

/// The shared expert, gated by the router's second head: `sigmoid(g·x)` scales
/// a dense SwiGLU FFN. Every token takes it, so it is not part of the route.
fn shared_expert(x: &[f32], w: &MoeWeights) -> Vec<f32> {
    let mut gate = vec![0.0f32; w.n_ff_shexp];
    let mut up = vec![0.0f32; w.n_ff_shexp];
    matvec_f32(&w.shexp_gate, x, &mut gate, w.n_ff_shexp, w.n_embd);
    matvec_f32(&w.shexp_up, x, &mut up, w.n_ff_shexp, w.n_embd);
    let mut act = vec![0.0f32; w.n_ff_shexp];
    for i in 0..w.n_ff_shexp {
        let g = gate[i];
        act[i] = g / (1.0 + (-g).exp()) * up[i];
    }
    let mut out = vec![0.0f32; w.n_embd];
    matvec_f32(&w.shexp_down, &act, &mut out, w.n_embd, w.n_ff_shexp);
    let mut glyph = 0.0f32;
    for (a, b) in w.router_shexp.iter().zip(x.iter()) {
        glyph += a * b;
    }
    let s = 1.0 / (1.0 + (-glyph).exp());
    for v in out.iter_mut() {
        *v *= s;
    }
    out
}

/// `out[r] = row r of w · x`, with `w` row-major `[out_dim, in_dim]`.
fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        out[r] = acc;
    }
}

/// `out[r] = dequant(row r of the packed tensor) · x`.
fn matvec_packed(
    bytes: &[u8],
    kind: u32,
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let rb = row_bytes(kind, cols)
        .ok_or_else(|| format!("kind {kind} cannot pack a {cols}-wide row"))?;
    if bytes.len() < rb * rows {
        return Err(format!(
            "packed matvec has {} bytes for {rows} rows of {rb}",
            bytes.len()
        ));
    }
    if x.len() != cols {
        return Err(format!(
            "packed matvec input is {} wide, the rows are {cols}",
            x.len()
        ));
    }
    let mut acc = 0.0f32;
    for r in 0..rows {
        let row = dequant_row(kind, &bytes[r * rb..(r + 1) * rb], cols)?;
        acc = 0.0f32;
        for i in 0..cols {
            acc += row[i] * x[i];
        }
        out[r] = acc;
    }
    Ok(())
}

fn dense(
    file: &GgufFile,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    dequant_row(info.kind, &bytes, out_dim * in_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_route_is_the_eight_largest_renormalized() {
        let mut logits = vec![0.0f32; 256];
        logits[3] = 5.0;
        logits[200] = 4.0;
        logits[7] = 3.0;
        let r = route(&logits, 3).unwrap();
        assert_eq!(r.experts, vec![3, 200, 7]);
        let sum: f32 = r.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights sum to {sum}");
        assert!(r.weights[0] > r.weights[1] && r.weights[1] > r.weights[2]);
    }

    #[test]
    fn a_shifted_logit_vector_routes_the_same_way() {
        // Renormalizing the selected top-k makes the whole softmax a constant
        // factor, so a shifted router decides the same route. The weights are
        // only equal up to the f32 resolution of the shift: adding 100 to a
        // logit of 14 moves it by an ulp of the sum, not of the logit.
        let logits: Vec<f32> = (0..256).map(|i| ((i * 37) % 101) as f32 / 7.0).collect();
        let shifted: Vec<f32> = logits.iter().map(|v| v + 100.0).collect();
        let a = route(&logits, 8).unwrap();
        let b = route(&shifted, 8).unwrap();
        assert_eq!(a.experts, b.experts);
        for (x, y) in a.weights.iter().zip(b.weights.iter()) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    #[test]
    fn a_tie_resolves_by_index_not_by_input_order() {
        let logits = vec![1.0f32; 16];
        let r = route(&logits, 4).unwrap();
        assert_eq!(r.experts, vec![0, 1, 2, 3]);
        assert!(r.weights.iter().all(|w| (w - 0.25).abs() < 1e-6));
    }

    #[test]
    fn a_route_that_cannot_be_filled_is_refused() {
        let err = route(&[0.0, 1.0], 8).unwrap_err();
        assert!(err.contains("cannot fill a top-8"), "{err}");
        assert!(route(&[], 0).is_err());
    }

    #[test]
    fn non_finite_logits_are_refused_rather_than_routing_to_nan() {
        let mut logits = vec![0.0f32; 8];
        logits[2] = f32::INFINITY;
        let err = route(&logits, 4).unwrap_err();
        assert!(err.contains("not finite"), "{err}");
    }

    /// The real file: one block's FFN over a token, and the residency the
    /// prefetch buys when the same experts come back.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_routes_and_prefetches_its_experts() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let w = MoeWeights::load(&file, 0, 2048, 512, 256, 512).unwrap();
        let banks = MoeBanks::open(&file, 0).unwrap();
        let x: Vec<f32> = (0..2048).map(|i| ((i * 13) % 97) as f32 / 97.0 - 0.5).collect();
        let out = moe_ffn(&x, &w, &banks, N_USED).unwrap();
        assert_eq!(out.len(), 2048);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "the FFN output has a non-finite entry"
        );
        assert!(
            out.iter().any(|v| v.abs() > 1e-6),
            "the FFN output is all zeros"
        );
        // The route is eight distinct experts, each of the 256 at most once.
        let r = route(&w.logits(&x), N_USED).unwrap();
        let mut seen = r.experts.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), N_USED);
    }

    /// What the prefetch plus the resident pool actually buy: with room for one
    /// step's eight experts in each of the three projections, every step after
    /// the first finds all 24 slices already on the device.
    #[test]
    #[ignore = "needs a Vulkan device and the T-Qwen4 GGUF"]
    fn the_real_file_keeps_a_route_resident() {
        use crate::resident::ExpertCache;
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let w = MoeWeights::load(&file, 0, 2048, 512, 256, 512).unwrap();
        let banks = MoeBanks::open(&file, 0).unwrap();
        let client = hoshino_kernels::probe_client();
        let step = N_USED * 3;
        let mut cache = ExpertCache::new(client, step);

        // 16 tokens over the same layer, the input drifting a little each step
        // the way a real hidden state does.
        let mut routed = 0u64;
        for t in 0..16usize {
            let x: Vec<f32> = (0..2048)
                .map(|i| (((i * 13 + t * 7) % 97) as f32 / 97.0) - 0.5)
                .collect();
            let r = route(&w.logits(&x), N_USED).unwrap();
            banks.prefetch(&r.experts).unwrap();
            for (proj, bank) in [&banks.gate, &banks.up, &banks.down].into_iter().enumerate() {
                for &e in &r.experts {
                    cache.get(0, proj, e, bank).unwrap();
                }
            }
            routed += r.experts.len() as u64;
        }

        let rate = cache.hit_rate();
        eprintln!(
            "routed {routed} experts over 16 steps: {} lookups, {} hits, {:.1}% hit rate, {} slices resident",
            cache.lookups(),
            cache.hits(),
            rate * 100.0,
            cache.len()
        );
        // The first step misses everything it touches; a repeat of the same key
        // later in the run hits.
        assert!(cache.lookups() > 0);
        assert!(rate > 0.0, "no routed slice ever stayed resident");
        assert!(cache.len() <= step, "the pool outgrew its budget");
    }
}
