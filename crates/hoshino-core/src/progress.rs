//! Generation progress in the units llama.cpp prints, so a run can be followed
//! in a log the same way instead of guessing whether prefill is stuck.
//!
//! Every architecture drives the same two phases through [`Progress`]: prefill
//! and decode. The formats live here rather than in each model file, and the
//! architecture's `quiet` flag is what silences them.

use std::time::{Duration, Instant};

/// A chunk of prompt can take a while, so prefill reports on a wall-clock
/// cadence as well as on tenths of the prompt.
const PREFILL_EVERY: Duration = Duration::from_secs(5);
/// Decode reports every this many tokens, or after a few seconds when the
/// model is slow, whichever comes first.
const DECODE_TOKENS: usize = 32;
const DECODE_EVERY: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Prefill,
    Decode,
}

/// Tracks one phase of a generation and reports it.
pub struct Progress {
    quiet: bool,
    phase: Phase,
    started: Instant,
    last: Instant,
    /// What the phase is expected to cover, in tokens. Zero would make every
    /// percentage a division by zero, so it is clamped to one.
    total: usize,
    next_pct: usize,
}

impl Progress {
    fn new(quiet: bool, total: usize, phase: Phase) -> Self {
        Self {
            quiet,
            phase,
            started: Instant::now(),
            last: Instant::now(),
            total: total.max(1),
            next_pct: 10,
        }
    }

    /// The prompt is about to be evaluated.
    pub fn prefill(quiet: bool, tokens: usize) -> Self {
        let progress = Self::new(quiet, tokens, Phase::Prefill);
        if !quiet {
            tracing::info!(tokens, "prompt processing");
        }
        progress
    }

    /// Tokens are about to be generated.
    pub fn decode(quiet: bool, tokens: usize) -> Self {
        Self::new(quiet, tokens, Phase::Decode)
    }

    /// Report `done` tokens so far, throttled so a long prompt and a fast
    /// decode both stay readable.
    pub fn step(&mut self, done: usize) {
        if self.quiet {
            return;
        }
        let pct = done * 100 / self.total;
        let elapsed = self.last.elapsed();
        let due = match self.phase {
            Phase::Prefill => pct >= self.next_pct || elapsed >= PREFILL_EVERY,
            Phase::Decode => {
                pct >= self.next_pct || elapsed >= DECODE_EVERY || done % DECODE_TOKENS == 0
            }
        };
        if !due {
            return;
        }
        if self.phase == Phase::Prefill {
            // A chunk returns once its launches are queued, so draining here is
            // what makes the rate a measured one instead of queue depth.
            hoshino_kernels::backend::sync();
        }
        self.next_pct = pct / 10 * 10 + 10;
        self.last = Instant::now();
        let rate = rate(done, self.started.elapsed());
        let label = self.label();
        tracing::info!(
            "{label}: {done}/{} tokens ({pct}%, {rate:.1} tokens/s)",
            self.total
        );
        tracing::debug!(
            phase = label,
            done,
            total = self.total,
            pct,
            tok_s = rate,
            "progress"
        );
    }

    fn label(&self) -> &'static str {
        match self.phase {
            Phase::Prefill => "prompt processing",
            Phase::Decode => "generating",
        }
    }

    /// The prompt finished: llama.cpp's `prompt eval time` line.
    pub fn prefill_done(&self, tokens: usize) {
        self.report("prompt eval time", tokens);
    }

    /// Generation finished: llama.cpp's `eval time` line.
    pub fn decode_done(&self, tokens: usize) {
        self.report("eval time", tokens);
    }

    fn report(&self, name: &str, tokens: usize) {
        if self.quiet || tokens == 0 {
            return;
        }
        let elapsed = self.started.elapsed();
        let ms = elapsed.as_secs_f64() * 1000.0;
        let per_token = ms / tokens as f64;
        tracing::info!("{}", summary(name, tokens, elapsed));
        tracing::debug!(
            phase = name,
            tokens,
            ms,
            ms_per_token = per_token,
            tok_s = rate(tokens, elapsed),
            "phase done"
        );
    }
}

/// Tokens per second over `elapsed`, zero when nothing has happened yet.
fn rate(done: usize, elapsed: Duration) -> f64 {
    let seconds = elapsed.as_secs_f64();
    if seconds <= 0.0 {
        0.0
    } else {
        done as f64 / seconds
    }
}

/// `prompt eval time = 3554.20 ms / 241 tokens (14.75 ms per token, 67.81
/// tokens per second)`, the shape llama.cpp prints so the two can be compared
/// line for line.
fn summary(name: &str, tokens: usize, elapsed: Duration) -> String {
    let ms = elapsed.as_secs_f64() * 1000.0;
    let per_token = ms / tokens as f64;
    format!(
        "{name} = {ms:.2} ms / {tokens} tokens ({per_token:.2} ms per token, {:.2} tokens per second)",
        rate(tokens, elapsed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_matches_llama_cpp_layout() {
        let line = summary("prompt eval time", 241, Duration::from_millis(3554));
        assert_eq!(
            line,
            "prompt eval time = 3554.00 ms / 241 tokens (14.75 ms per token, 67.81 tokens per second)"
        );
    }

    #[test]
    fn a_zero_length_phase_does_not_divide_by_zero() {
        let mut progress = Progress::decode(false, 0);
        progress.decode_done(0);
        progress.step(0);
    }

    #[test]
    fn quiet_reports_nothing() {
        let progress = Progress::prefill(true, 10);
        progress.prefill_done(10);
    }
}
