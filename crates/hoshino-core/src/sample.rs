//! Host sampler for one decode step.
//!
//! The GPU argmax stays the path when [`SampleParams::is_greedy`] is true, so a
//! request that sets nothing still matches token-at-a-time greedy decode. Any
//! other request copies the logits and runs the same chain llama.cpp applies
//! for the OpenAI fields: logit bias, repetition penalties, top-k, typical-p,
//! top-p, min-p, then temperature. DRY, XTC, mirostat and grammars are not in
//! that chain.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// One generation. `max_tokens` is the cap. The sampler is greedy unless
/// [`SampleParams`] says otherwise. `reasoning_budget` forces `think_end`
/// once that many tokens have been emitted without it.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub sample: SampleParams,
    pub reasoning_budget: Option<usize>,
    pub think_end: Option<u32>,
    /// How many of the best candidates to report per token, alongside the
    /// chosen token's own log-probability. `0` records nothing, which keeps
    /// decode on the device argmax path; anything above forces the logits to
    /// the host so they can be normalised.
    pub logprobs_top: usize,
    /// Token index of the boundary the client will re-send on the next turn.
    ///
    /// A chat template appends a generation prompt (`<|im_start|>assistant\n`
    /// and the like) that a client never sends back, so the next turn's prompt
    /// diverges exactly there. A snapshot at that index is what lets a warm
    /// turn continue instead of prefilling the whole conversation again. `0`
    /// keeps only the prompt-end snapshot.
    pub cache_boundary: usize,
    /// Set to stop prefill and decode early; the backend checks this at
    /// token, chunk and layer boundaries and drains queued GPU work on abort.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl GenerateOptions {
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            sample: SampleParams::greedy(),
            reasoning_budget: None,
            think_end: None,
            logprobs_top: 0,
            cache_boundary: 0,
            cancel: None,
        }
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }
}

/// Knobs for one sequence. Omitted API fields stay at these identities, which
/// is greedy: this server's clients and the prefix cache assume an argmax, not
/// llama.cpp's 0.8 / top-k 40 server default.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleParams {
    /// `0` is argmax after the filters. Above that, logits are divided by it.
    pub temperature: f32,
    /// `0` keeps every token. Otherwise only this many highest logits survive.
    pub top_k: u32,
    /// Nucleus cutoff in `(0, 1]`. `1` disables it.
    pub top_p: f32,
    /// Drop tokens whose probability is below `min_p` times the top probability.
    pub min_p: f32,
    /// Locally typical cutoff in `(0, 1]`. `1` disables it.
    pub typical_p: f32,
    /// llama.cpp repeat penalty. `1` disables it. Above 1, a repeated token is
    /// divided when its logit is positive and multiplied when it is not.
    pub repeat_penalty: f32,
    /// Subtracted once from each token that appears in the penalty window.
    pub presence_penalty: f32,
    /// Subtracted once per occurrence in the penalty window.
    pub frequency_penalty: f32,
    /// How many trailing context tokens the penalties see. `0` disables them.
    /// Negative means the whole context.
    pub repeat_last_n: i32,
    /// Added to logits in order. A repeated id sums. `-inf` bans the token.
    pub logit_bias: Vec<(u32, f32)>,
    /// `None` draws a fresh seed. `Some` replays, including zero.
    pub seed: Option<u64>,
    /// Set the end-of-sequence logit to `-inf` before the filters.
    pub ignore_eos: bool,
}

impl SampleParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            logit_bias: Vec::new(),
            seed: Some(0),
            ignore_eos: false,
        }
    }

    /// True when the GPU argmax cannot disagree with this chain.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
            && self.logit_bias.is_empty()
            && self.repeat_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.typical_p >= 1.0
            && !self.ignore_eos
    }
}

impl Default for SampleParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// Force the closing think token once `generated` has run out of budget and
/// has not already closed the span. `None` means sample normally.
pub fn reasoning_force(
    generated: &[crate::Token],
    budget: Option<usize>,
    think_end: Option<u32>,
) -> Option<u32> {
    let (budget, end) = (budget?, think_end?);
    if generated.iter().any(|t| t.id == end) || generated.len() < budget {
        None
    } else {
        Some(end)
    }
}

/// xorshift64*. One generator per sequence, so a seed replays the draws.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SampleParams,
    state: u64,
}

impl Sampler {
    pub fn new(params: SampleParams) -> Self {
        let seed = params.seed.unwrap_or_else(fresh_seed);
        Self {
            params,
            state: seed | 1,
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.params.is_greedy()
    }

    /// Pick the next token. `history` is the context already accepted, prompt
    /// included, and does not include the token being chosen. `eos_id` is only
    /// consulted when `ignore_eos` is set.
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32], eos_id: u32) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        for logit in logits.iter_mut() {
            if logit.is_nan() {
                *logit = f32::NEG_INFINITY;
            }
        }
        apply_bias(logits, &self.params.logit_bias);
        if self.params.ignore_eos {
            if let Some(slot) = usize::try_from(eos_id).ok().and_then(|i| logits.get_mut(i)) {
                *slot = f32::NEG_INFINITY;
            }
        }
        apply_penalties(logits, history, &self.params);
        apply_top_k(logits, self.params.top_k);
        if self.params.typical_p < 1.0 {
            apply_typical(logits, self.params.typical_p);
        }
        if self.params.top_p < 1.0 {
            apply_top_p(logits, self.params.top_p);
        }
        if self.params.min_p > 0.0 {
            apply_min_p(logits, self.params.min_p);
        }
        if self.params.temperature <= 0.0 {
            return argmax(logits);
        }
        let temp = self.params.temperature;
        for logit in logits.iter_mut() {
            if logit.is_finite() {
                *logit /= temp;
            }
        }
        let probs = softmax(logits);
        self.draw(&probs).unwrap_or_else(|| argmax(logits))
    }

    fn draw(&mut self, probs: &[f32]) -> Option<u32> {
        let r = self.uniform();
        let mut cum = 0.0f64;
        let mut last = None;
        for (i, &p) in probs.iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            cum += f64::from(p);
            let idx = u32::try_from(i).ok()?;
            last = Some(idx);
            if r < cum {
                return Some(idx);
            }
        }
        last
    }

    fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        let bits = x >> 11;
        // The top 53 bits are an exact f64 mantissa.
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn apply_bias(logits: &mut [f32], bias: &[(u32, f32)]) {
    for &(token, delta) in bias {
        let Some(slot) = usize::try_from(token).ok().and_then(|i| logits.get_mut(i)) else {
            continue;
        };
        if delta.is_nan() {
            continue;
        }
        if slot.is_finite() && delta.is_finite() {
            *slot += delta;
        } else if delta.is_infinite() && delta.is_sign_negative() {
            *slot = f32::NEG_INFINITY;
        } else if delta.is_infinite() {
            *slot = f32::INFINITY;
        }
    }
}

fn apply_penalties(logits: &mut [f32], history: &[u32], params: &SampleParams) {
    if params.repeat_last_n == 0 {
        return;
    }
    let identity = params.repeat_penalty == 1.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    if identity {
        return;
    }
    let n = if params.repeat_last_n < 0 {
        history.len()
    } else {
        usize::try_from(params.repeat_last_n).unwrap_or(0)
    };
    if n == 0 {
        return;
    }
    let start = history.len().saturating_sub(n);
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &token in &history[start..] {
        *counts.entry(token).or_insert(0) += 1;
    }
    for (token, count) in counts {
        let Some(slot) = usize::try_from(token).ok().and_then(|i| logits.get_mut(i)) else {
            continue;
        };
        if !slot.is_finite() {
            continue;
        }
        if params.repeat_penalty != 1.0 {
            if *slot <= 0.0 {
                *slot *= params.repeat_penalty;
            } else {
                *slot /= params.repeat_penalty;
            }
        }
        // A penalty window is far inside the f32 mantissa, so the count is exact.
        *slot -= (count as f32) * params.frequency_penalty + params.presence_penalty;
    }
}

fn apply_top_k(logits: &mut [f32], k: u32) {
    let Some(k) = usize::try_from(k)
        .ok()
        .filter(|&k| k > 0 && k < logits.len())
    else {
        return;
    };
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    for &i in &order[k..] {
        logits[i] = f32::NEG_INFINITY;
    }
}

fn apply_top_p(logits: &mut [f32], top_p: f32) {
    let probs = softmax(logits);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let mut cum = 0.0f32;
    let mut cut = order.len();
    for (n, &i) in order.iter().enumerate() {
        cum += probs[i];
        if cum >= top_p {
            cut = n + 1;
            break;
        }
    }
    cut = cut.max(1);
    for &i in &order[cut..] {
        logits[i] = f32::NEG_INFINITY;
    }
}

fn apply_min_p(logits: &mut [f32], min_p: f32) {
    let probs = softmax(logits);
    let max_p = probs.iter().copied().fold(0.0f32, f32::max);
    if max_p <= 0.0 {
        return;
    }
    let thresh = max_p * min_p;
    let mut kept = 0usize;
    for (logit, p) in logits.iter_mut().zip(probs.iter()) {
        if *p < thresh {
            *logit = f32::NEG_INFINITY;
        } else {
            kept += 1;
        }
    }
    if kept == 0 {
        let best = argmax_index(&probs);
        logits[best] = 0.0;
    }
}

/// Keep the smallest set of tokens whose probability mass reaches `p`, chosen
/// by how close `-log(prob)` is to the distribution's entropy.
fn apply_typical(logits: &mut [f32], p: f32) {
    let probs = softmax(logits);
    let mut entropy = 0.0f32;
    for &prob in &probs {
        if prob > 0.0 {
            entropy -= prob * prob.ln();
        }
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        surprise(probs[a], entropy)
            .total_cmp(&surprise(probs[b], entropy))
            .then(a.cmp(&b))
    });
    let mut cum = 0.0f32;
    let mut cut = order.len();
    for (n, &i) in order.iter().enumerate() {
        cum += probs[i];
        if cum >= p {
            cut = n + 1;
            break;
        }
    }
    cut = cut.max(1);
    for &i in &order[cut..] {
        logits[i] = f32::NEG_INFINITY;
    }
}

fn surprise(prob: f32, entropy: f32) -> f32 {
    if prob <= 0.0 {
        return f32::MAX;
    }
    (-prob.ln() - entropy).abs()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut out = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (slot, &logit) in out.iter_mut().zip(logits.iter()) {
        if !logit.is_finite() {
            continue;
        }
        let e = (logit - max).exp();
        *slot = e;
        sum += e;
    }
    if sum > 0.0 {
        for slot in &mut out {
            *slot /= sum;
        }
    }
    out
}

/// One emitted token's probability, as a request that asked for logprobs sees
/// it: the chosen token plus the best candidates, both normalised over the
/// whole vocabulary. The token id lives on [`crate::Token`], which carries this
/// only when a request asked for it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenLogprob {
    pub logprob: f32,
    /// Highest logits first; empty when the request asked for none.
    pub top: Vec<(u32, f32)>,
}

/// Log-softmax of `chosen` and of the `top` best candidates, taken from the
/// logits as the model produced them, before any sampler filter. llama.cpp's
/// `n_probs` reports the same way, so a parity run can compare distributions
/// rather than only the sampled text.
pub fn token_logprob(logits: &[f32], chosen: u32, top: usize) -> TokenLogprob {
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max {
            max = v;
        }
    }
    if logits.is_empty() || !max.is_finite() {
        return TokenLogprob {
            logprob: f32::NEG_INFINITY,
            top: Vec::new(),
        };
    }
    // f64 accumulation: a 250k vocabulary loses real precision in f32.
    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum += ((v - max) as f64).exp();
        }
    }
    let lse = max as f64 + sum.ln();
    let at = |i: usize| (logits[i] as f64 - lse) as f32;
    let mut best = Vec::new();
    if top > 0 {
        let mut order: Vec<usize> = (0..logits.len())
            .filter(|&i| logits[i].is_finite())
            .collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        order.truncate(top);
        best = order.into_iter().map(|i| (i as u32, at(i))).collect();
    }
    let chosen_lp = usize::try_from(chosen)
        .ok()
        .filter(|&i| i < logits.len())
        .map_or(f32::NEG_INFINITY, at);
    TokenLogprob {
        logprob: chosen_lp,
        top: best,
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    u32::try_from(argmax_index(logits)).unwrap_or(0)
}

fn argmax_index(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            best_i = i;
        }
    }
    best_i
}

fn fresh_seed() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mixed = u64::try_from(nanos & u128::from(u64::MAX)).unwrap_or(0);
    mixed ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> SampleParams {
        SampleParams::greedy()
    }

    #[test]
    fn token_logprob_normalises_over_the_whole_vocabulary() {
        let logits = [1.0f32, 2.0, 3.0];
        let lse = (1.0f64.exp() + 2.0f64.exp() + 3.0f64.exp()).ln();
        let lp = token_logprob(&logits, 1, 2);
        assert!((f64::from(lp.logprob) - (2.0 - lse)).abs() < 1e-6);
        // Highest logit first, and the reported probabilities are a distribution.
        assert_eq!(lp.top[0].0, 2);
        assert_eq!(lp.top[1].0, 1);
        let total: f64 = (0..3)
            .map(|i| f64::from(token_logprob(&logits, i as u32, 0).logprob).exp())
            .sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn token_logprob_ignores_masked_logits_and_missing_tokens() {
        let logits = [0.5f32, f32::NEG_INFINITY, 0.5];
        let lp = token_logprob(&logits, 2, 4);
        // Two live candidates split the mass, so each is ln(0.5).
        assert!((f64::from(lp.logprob) - 0.5f64.ln()).abs() < 1e-6);
        assert_eq!(lp.top.len(), 2);
        let missing = token_logprob(&logits, 7, 0);
        assert_eq!(missing.logprob, f32::NEG_INFINITY);
        assert!(missing.top.is_empty());
    }

    #[test]
    fn greedy_params_skip_the_host_chain() {
        assert!(SampleParams::greedy().is_greedy());
        let mut nudged = SampleParams::greedy();
        nudged.temperature = 0.8;
        assert!(!nudged.is_greedy());
        nudged.temperature = 0.0;
        nudged.logit_bias.push((1, 1.0));
        assert!(!nudged.is_greedy());
    }

    #[test]
    fn temperature_zero_is_argmax() {
        let mut sampler = Sampler::new(params());
        let mut logits = [0.1, 0.4, 0.2];
        assert_eq!(sampler.sample(&mut logits, &[], 0), 1);
    }

    #[test]
    fn logit_bias_moves_the_argmax_and_a_ban_removes_it() {
        let mut biased = params();
        biased.logit_bias = vec![(0, 1.0)];
        let mut sampler = Sampler::new(biased);
        let mut logits = [0.0, 0.5, 0.0];
        assert_eq!(sampler.sample(&mut logits, &[], 0), 0);

        let mut banned = params();
        banned.logit_bias = vec![(1, f32::NEG_INFINITY), (1, 5.0)];
        let mut sampler = Sampler::new(banned);
        let mut logits = [0.0, 4.0, 1.0];
        // The ban is applied before the later +5, and -inf stays -inf.
        assert_eq!(sampler.sample(&mut logits, &[], 0), 2);
    }

    #[test]
    fn repeat_penalty_flips_a_positive_logit() {
        let mut p = params();
        p.repeat_penalty = 2.0;
        p.repeat_last_n = 8;
        let mut sampler = Sampler::new(p);
        let mut logits = [0.2, 0.3, 0.0];
        assert_eq!(sampler.sample(&mut logits, &[1], 99), 0);
    }

    #[test]
    fn frequency_penalty_scales_with_the_count() {
        let mut p = params();
        p.frequency_penalty = 0.5;
        p.repeat_last_n = -1;
        let mut sampler = Sampler::new(p);
        // token 1 occurs twice: 0.4 - 2 * 0.5 = -0.6, so the unseen token wins.
        let mut logits = [0.0, 0.4];
        assert_eq!(sampler.sample(&mut logits, &[1, 1], 99), 0);
    }

    #[test]
    fn top_k_drops_the_tail_before_temperature() {
        let mut p = params();
        p.top_k = 1;
        p.temperature = 1.0;
        let mut sampler = Sampler::new(p);
        let mut logits = [0.0, 5.0, 4.0];
        assert_eq!(sampler.sample(&mut logits, &[], 0), 1);
    }

    #[test]
    fn top_p_keeps_the_nucleus() {
        let mut p = params();
        p.top_p = 0.5;
        let mut sampler = Sampler::new(p);
        // exp(0) is about a third of exp(1), so mass sits on token 1.
        let mut logits = [0.0, 1.0, -10.0];
        assert_eq!(sampler.sample(&mut logits, &[], 0), 1);
    }

    #[test]
    fn min_p_drops_tokens_under_the_top_probability() {
        let mut p = params();
        p.min_p = 0.5;
        let mut sampler = Sampler::new(p);
        let mut logits = [2.0, 0.0, 0.0];
        assert_eq!(sampler.sample(&mut logits, &[], 0), 0);
    }

    #[test]
    fn ignore_eos_will_not_pick_that_id() {
        let mut p = params();
        p.ignore_eos = true;
        let mut sampler = Sampler::new(p);
        let mut logits = [0.0, 3.0, 1.0];
        assert_eq!(sampler.sample(&mut logits, &[], 1), 2);
    }

    #[test]
    fn a_seed_replays_and_a_different_seed_does_not() {
        let draw = |seed| {
            let mut p = params();
            p.temperature = 1.0;
            p.seed = Some(seed);
            let mut sampler = Sampler::new(p);
            let mut out = Vec::new();
            for _ in 0..24 {
                let mut logits = [0.0, 0.4, 0.8];
                out.push(sampler.sample(&mut logits, &[], 0));
            }
            out
        };
        let a = draw(7);
        let b = draw(7);
        let c = draw(8);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn reasoning_budget_forces_the_closer_once_and_then_stops() {
        let one = [crate::Token::plain(1)];
        let two = [crate::Token::plain(1), crate::Token::plain(2)];
        assert_eq!(reasoning_force(&[], Some(0), Some(9)), Some(9));
        assert_eq!(reasoning_force(&two, Some(2), Some(9)), Some(9));
        assert_eq!(reasoning_force(&one, Some(2), Some(9)), None);
        assert_eq!(
            reasoning_force(&[crate::Token::plain(9)], Some(0), Some(9)),
            None
        );
        assert_eq!(reasoning_force(&one, None, Some(9)), None);
    }

    // ---- Parity tests vs llama.cpp sampler behavior ----
    //
    // llama.cpp applies filters in this order: top_k → typical → top_p → min_p
    // → temperature, exactly matching hoshino's chain. These tests pin down the
    // mask each filter produces so a future change can't silently diverge.

    fn survivors(logits: &[f32]) -> Vec<usize> {
        logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn typical_p_parity_keeps_low_surprise_tokens() {
        // logits [0, 1, 2] → probs ~[0.090, 0.245, 0.665].
        // entropy ≈ 0.833; surprises: tok0=1.575, tok1=0.575, tok2=0.425.
        // Sorted by surprise: tok2, tok1, tok0.
        // typical_p=0.5 → cum reaches 0.665 at tok2 → cut=1 → keep only tok2.
        let mut logits = [0.0f32, 1.0, 2.0];
        apply_typical(&mut logits, 0.5);
        assert_eq!(survivors(&logits), vec![2]);

        // typical_p=0.9 → cum reaches 0.910 at tok1 → cut=2 → keep tok2, tok1.
        let mut logits = [0.0f32, 1.0, 2.0];
        apply_typical(&mut logits, 0.9);
        let mut s = survivors(&logits);
        s.sort_unstable();
        assert_eq!(s, vec![1, 2]);

        // typical_p=1.0 disables the filter: nothing is dropped.
        let mut logits = [0.0f32, 1.0, 2.0];
        apply_typical(&mut logits, 1.0);
        assert_eq!(survivors(&logits), vec![0, 1, 2]);
    }

    #[test]
    fn top_p_parity_keeps_nucleus() {
        // logits [0, 1, 2] → probs ~[0.090, 0.245, 0.665].
        // Sorted by logit desc: tok2, tok1, tok0.
        // top_p=0.5 → cum reaches 0.665 at tok2 → cut=1 → keep only tok2.
        let mut logits = [0.0f32, 1.0, 2.0];
        apply_top_p(&mut logits, 0.5);
        assert_eq!(survivors(&logits), vec![2]);

        // top_p=0.95 → cum reaches 1.0 at tok0 → cut=3 → keep all.
        let mut logits = [0.0f32, 1.0, 2.0];
        apply_top_p(&mut logits, 0.95);
        let mut s = survivors(&logits);
        s.sort_unstable();
        assert_eq!(s, vec![0, 1, 2]);

        // top_p=1.0 keeps everything.
        let mut logits = [0.0f32, 1.0, 2.0];
        apply_top_p(&mut logits, 1.0);
        assert_eq!(survivors(&logits), vec![0, 1, 2]);
    }

    #[test]
    fn min_p_parity_uses_top_probability_threshold() {
        // logits [2, 0, 0] → probs ~[0.665, 0.167, 0.167], max_p=0.665.
        // min_p=0.5 → thresh=0.333 → tok0 kept, tok1/tok2 dropped.
        let mut logits = [2.0f32, 0.0, 0.0];
        apply_min_p(&mut logits, 0.5);
        assert_eq!(survivors(&logits), vec![0]);

        // min_p=0.1 → thresh=0.067 → all kept.
        let mut logits = [2.0f32, 0.0, 0.0];
        apply_min_p(&mut logits, 0.1);
        assert_eq!(survivors(&logits), vec![0, 1, 2]);

        // min_p=0.0 disables the filter: nothing is dropped.
        let mut logits = [2.0f32, 0.0, 0.0];
        apply_min_p(&mut logits, 0.0);
        assert_eq!(survivors(&logits), vec![0, 1, 2]);

        // min_p > 1 drops everything below max_p*min_p; the fallback keeps argmax.
        let mut logits = [1.0f32, 1.0, 1.0];
        apply_min_p(&mut logits, 2.0);
        assert_eq!(survivors(&logits), vec![0]);
    }

    #[test]
    fn chain_order_is_typical_then_top_p_then_min_p_then_temperature() {
        // Verify the sample() chain applies filters in llama.cpp order:
        // typical → top_p → min_p → temperature.
        // With all three active, each subsequent filter sees the output of the
        // previous one, so tokens dropped by typical can't be rescued by top_p.
        let mut p = params();
        p.temperature = 1.0;
        p.typical_p = 0.5; // drops tok0, keeps tok2, tok1
        p.top_p = 0.95; // would keep all on raw logits
        p.min_p = 0.1; // would keep all on raw logits
        let mut sampler = Sampler::new(p);
        let mut logits = [0.0f32, 1.0, 2.0];
        // tok0 is dropped by typical_p; even though top_p/min_p would keep it,
        // the chain order means it's already NEG_INFINITY. Only tok2/tok1 can win.
        let choice = sampler.sample(&mut logits, &[], 0);
        assert!(choice == 1 || choice == 2, "unexpected choice {choice}");

        // Reverse: typical_p=1.0 (no-op), top_p=0.5 (drops tok0/tok1), min_p=0.1.
        // top_p runs after typical, so it sees the raw logits and drops tok0/tok1.
        let mut p = params();
        p.temperature = 1.0;
        p.typical_p = 1.0;
        p.top_p = 0.5;
        p.min_p = 0.1;
        let mut sampler = Sampler::new(p);
        let mut logits = [0.0f32, 1.0, 2.0];
        let choice = sampler.sample(&mut logits, &[], 0);
        assert_eq!(choice, 2, "top_p nucleus should force tok2");
    }

    #[test]
    fn temperature_applied_after_filters_matches_llama_cpp() {
        // In llama.cpp, temperature divides logits after filtering. With
        // top_p=0.5 on logits [0, 1, 2], only tok2 survives (probs ~[0.09, 0.245, 0.665],
        // nucleus cum reaches 0.665 at tok2). Temperature then scales the
        // surviving logit; argmax still picks tok2 since it's the only survivor.
        let mut p = params();
        p.temperature = 0.5;
        p.top_p = 0.5;
        let mut sampler = Sampler::new(p);
        let mut logits = [0.0f32, 1.0, 2.0];
        let choice = sampler.sample(&mut logits, &[], 0);
        assert_eq!(choice, 2);
    }

    /// Independent f64 transcription of llama.cpp's filter chain, used to check
    /// the f32 in-kernel versions on distributions no hand-written case covers.
    fn reference_chain(logits: &[f32], top_k: u32, top_p: f32, min_p: f32) -> Vec<usize> {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let limit = if top_k > 0 && (top_k as usize) < logits.len() {
            top_k as usize
        } else {
            order.len()
        };
        let mut keep: Vec<usize> = order[..limit].to_vec();
        let probs = |set: &[usize]| -> Vec<f64> {
            let max = set
                .iter()
                .map(|&i| logits[i] as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = set
                .iter()
                .map(|&i| (logits[i] as f64 - max).exp())
                .collect();
            let sum: f64 = ex.iter().sum();
            ex.iter().map(|e| e / sum).collect()
        };
        if top_p < 1.0 {
            let p = probs(&keep);
            let mut cum = 0.0f64;
            for (n, prob) in p.iter().enumerate() {
                cum += prob;
                if cum >= top_p as f64 {
                    keep.truncate((n + 1).max(1));
                    break;
                }
            }
        }
        if min_p > 0.0 {
            // min_p re-reads the distribution the nucleus filter left behind.
            let p = probs(&keep);
            let max = p.iter().copied().fold(0.0f64, f64::max);
            let thresh = max * min_p as f64;
            keep = keep
                .into_iter()
                .zip(p)
                .filter(|(_, prob)| *prob >= thresh)
                .map(|(i, _)| i)
                .collect();
        }
        let mut out = keep;
        out.sort_unstable();
        out
    }

    #[test]
    fn randomized_nucleus_filters_match_the_reference_chain() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let combos = [
            (5u32, 0.9f32, 0.0f32),
            (0, 0.5, 0.1),
            (3, 0.99, 0.05),
            (0, 0.8, 0.0),
        ];
        for case in 0..200usize {
            let n = 8 + (next() % 24) as usize;
            let logits: Vec<f32> = (0..n)
                .map(|_| ((next() % 4000) as f32 / 100.0) - 20.0)
                .collect();
            for (top_k, top_p, min_p) in combos {
                let mut got = logits.clone();
                apply_top_k(&mut got, top_k);
                apply_top_p(&mut got, top_p);
                apply_min_p(&mut got, min_p);
                let mut got = survivors(&got);
                got.sort_unstable();
                let want = reference_chain(&logits, top_k, top_p, min_p);
                assert_eq!(
                    got, want,
                    "case {case} k={top_k} p={top_p} min_p={min_p} logits={logits:?}"
                );
            }
        }
    }
}
