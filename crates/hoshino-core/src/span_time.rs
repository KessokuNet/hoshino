//! In-memory span timing so profiling never pays for per-span stdio.
//!
//! The `fmt` layer emits a line per span close, and a synchronous stderr write
//! blocks the inference thread long enough to change the numbers it measures.
//! With `HOSHINO_PROFILE` set this layer aggregates every span's busy time in
//! memory instead, and [`ProfileGuard`] prints one table when the run ends.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tracing::Subscriber;
use tracing::span::{Attributes, Id};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

/// One span name's accumulated busy time and how many times it closed.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpanTotal {
    pub count: u64,
    pub busy_ms: f64,
}

#[derive(Clone, Default)]
pub struct SpanTimes(Arc<Mutex<HashMap<&'static str, SpanTotal>>>);

impl SpanTimes {
    pub fn reset(&self) {
        self.0.lock().expect("span times").clear();
    }

    pub fn get(&self, name: &str) -> SpanTotal {
        self.0
            .lock()
            .expect("span times")
            .get(name)
            .copied()
            .unwrap_or_default()
    }

    fn add(&self, name: &'static str, busy_ms: f64) {
        let mut map = self.0.lock().expect("span times");
        let entry = map.entry(name).or_default();
        entry.count += 1;
        entry.busy_ms += busy_ms;
    }

    /// Totals sorted by descending busy time, so the table reads top-down.
    pub fn snapshot(&self) -> Vec<(&'static str, SpanTotal)> {
        let mut rows: Vec<_> = self
            .0
            .lock()
            .expect("span times")
            .iter()
            .map(|(k, v)| (*k, *v))
            .collect();
        rows.sort_by(|a, b| b.1.busy_ms.total_cmp(&a.1.busy_ms));
        rows
    }
}

/// One closed span, kept only when a flamegraph was asked for.
#[derive(Debug, Clone)]
struct FlameRecord {
    path: String,
    start_ms: f64,
    dur_ms: f64,
    self_ms: f64,
}

static TIMES: OnceLock<SpanTimes> = OnceLock::new();
static ENABLED: OnceLock<bool> = OnceLock::new();
static FLAME: OnceLock<Mutex<Vec<FlameRecord>>> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();
static PHASE_SYNC: OnceLock<bool> = OnceLock::new();

/// Whether `HOSHINO_PHASE_SYNC` asked every instrumented step to fence.
fn phase_sync() -> bool {
    *PHASE_SYNC.get_or_init(|| std::env::var_os("HOSHINO_PHASE_SYNC").is_some())
}

/// Closes a span's worth of queued work before it closes.
///
/// One wgpu queue means a span around a launch times the enqueue, and the GPU
/// time surfaces later, inside whichever readback drains it. Syncing at the end
/// of each step puts that step's GPU time inside its own span, so the split
/// reads as compute instead of as one readback absorbing the whole pipeline.
/// Costs a pipeline drain per step, which is why it stays opt-in.
pub fn step_fence() {
    if !phase_sync() || !enabled() {
        return;
    }
    hoshino_kernels::backend::sync();
}

fn flame_records() -> &'static Mutex<Vec<FlameRecord>> {
    FLAME.get_or_init(|| Mutex::new(Vec::new()))
}

fn flame_enabled() -> bool {
    std::env::var_os("HOSHINO_FLAMEGRAPH").is_some()
}

fn start_clock() -> Instant {
    *START.get_or_init(Instant::now)
}

/// Writes the span tree as folded stacks and as a chrome trace, both at
/// `HOSHINO_FLAMEGRAPH`'s path with `.folded` / `.json` appended.
///
/// Folded stacks feed `inferno-flamegraph`; the chrome trace opens directly in
/// Perfetto or `chrome://tracing`, which draws the same tree as a timeline.
pub fn write_flamegraph() {
    let Some(prefix) = std::env::var_os("HOSHINO_FLAMEGRAPH") else {
        return;
    };
    let base = std::path::PathBuf::from(prefix);
    let all = flame_records().lock().expect("flame records");
    if all.is_empty() {
        return;
    }
    // One iteration by default: a bench runs a dozen prefills and 400+ layers
    // per layer name make every frame too narrow to label.
    let records: Vec<&FlameRecord> = if std::env::var_os("HOSHINO_FLAMEGRAPH_ALL").is_some() {
        all.iter().collect()
    } else {
        let first = all.iter().find(|r| !r.path.contains(';'));
        match first {
            Some(root) => {
                let lo = root.start_ms;
                let hi = root.start_ms + root.dur_ms;
                all.iter()
                    .filter(|r| r.start_ms >= lo && r.start_ms < hi)
                    .collect()
            }
            None => all.iter().collect(),
        }
    };
    if records.is_empty() {
        return;
    }

    let mut folded = String::with_capacity(records.len() * 48);
    let mut json = String::with_capacity(records.len() * 96);
    json.push_str("{\"traceEvents\":[\n");
    for (i, r) in records.iter().enumerate() {
        folded.push_str(&format!(
            "{} {}\n",
            r.path,
            (r.self_ms.max(0.0) * 1_000_000.0) as u64
        ));
        if i > 0 {
            json.push_str(",\n");
        }
        json.push_str(&format!(
            "{{\"name\":\"{}\",\"cat\":\"span\",\"ph\":\"X\",\"ts\":{:.3},\"dur\":{:.3},\"pid\":1,\"tid\":1}}",
            r.path.rsplit(';').next().unwrap_or(&r.path),
            r.start_ms * 1000.0,
            r.dur_ms.max(0.0) * 1000.0
        ));
    }
    json.push_str("\n]}\n");

    let folded_path = base.with_extension("folded");
    let json_path = base.with_extension("json");
    if let Err(e) = std::fs::write(&folded_path, folded) {
        eprintln!("flamegraph: {folded_path:?}: {e}");
    }
    if let Err(e) = std::fs::write(&json_path, json) {
        eprintln!("flamegraph: {json_path:?}: {e}");
    }
    eprintln!(
        "flamegraph: {} spans -> {} (inferno-flamegraph) and {} (chrome trace)",
        records.len(),
        folded_path.display(),
        json_path.display()
    );
}

/// The process-wide totals the installed layer fills.
pub fn times() -> SpanTimes {
    TIMES.get_or_init(SpanTimes::default).clone()
}

/// Whether `HOSHINO_PROFILE` or `HOSHINO_FLAMEGRAPH` asked for in-memory
/// profiling. Asking for a flamegraph implies collecting the numbers.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("HOSHINO_PROFILE").is_some() || flame_enabled())
}

/// Prints the aggregated table; a no-op unless profiling is enabled.
pub fn report() {
    if !enabled() {
        return;
    }
    let rows = times().snapshot();
    if rows.is_empty() {
        return;
    }
    let total: f64 = rows
        .iter()
        .filter(|(name, _)| *name == "prefill" || *name == "decode")
        .map(|(_, t)| t.busy_ms)
        .sum();
    eprintln!("\nspan busy time (top-level {total:.1} ms):");
    eprintln!(
        "{:>10}  {:>7}  {:>10}  {}",
        "busy ms", "count", "per-call", "span"
    );
    for (name, t) in rows {
        let per = if t.count > 0 {
            t.busy_ms / t.count as f64
        } else {
            0.0
        };
        eprintln!(
            "{:>10.2}  {:>7}  {:>9.3}ms  {}",
            t.busy_ms, t.count, per, name
        );
    }
}

/// Keeps the layer alive and prints the table when the run ends.
pub struct ProfileGuard;

impl Drop for ProfileGuard {
    fn drop(&mut self) {
        report();
        write_flamegraph();
    }
}

struct Active {
    depth: u32,
    last: Instant,
    busy_ms: f64,
    path: String,
    start_ms: f64,
    child_ms: f64,
}

pub struct SpanTimeLayer {
    times: SpanTimes,
}

pub fn layer() -> SpanTimeLayer {
    SpanTimeLayer { times: times() }
}

impl<S> Layer<S> for SpanTimeLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, _attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if !enabled() {
            return;
        }
        let now = Instant::now();
        let start_ms = start_clock().elapsed().as_secs_f64() * 1000.0;
        let Some(span) = ctx.span(id) else { return };
        let parent_path = if flame_enabled() {
            span.parent()
                .and_then(|p| p.extensions().get::<Active>().map(|a| a.path.clone()))
        } else {
            None
        };
        let name = span.name();
        let path = match parent_path {
            Some(p) => format!("{p};{name}"),
            None => name.to_string(),
        };
        span.extensions_mut().insert(Active {
            depth: 0,
            last: now,
            busy_ms: 0.0,
            path,
            start_ms,
            child_ms: 0.0,
        });
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if !enabled() {
            return;
        }
        let Some(span) = ctx.span(id) else { return };
        let mut ext = span.extensions_mut();
        if let Some(a) = ext.get_mut::<Active>() {
            if a.depth == 0 {
                a.last = Instant::now();
            }
            a.depth += 1;
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if !enabled() {
            return;
        }
        let Some(span) = ctx.span(id) else { return };
        let mut ext = span.extensions_mut();
        if let Some(a) = ext.get_mut::<Active>() {
            a.depth = a.depth.saturating_sub(1);
            if a.depth == 0 {
                a.busy_ms += a.last.elapsed().as_secs_f64() * 1000.0;
            }
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        if !enabled() {
            return;
        }
        let Some(span) = ctx.span(&id) else { return };
        let name = span.name();
        let Some(a) = span.extensions_mut().remove::<Active>() else {
            return;
        };
        self.times.add(name, a.busy_ms);
        if flame_enabled() {
            if let Some(parent) = span.parent() {
                if let Some(mut p) = parent.extensions_mut().get_mut::<Active>() {
                    p.child_ms += a.busy_ms;
                }
            }
            flame_records()
                .lock()
                .expect("flame records")
                .push(FlameRecord {
                    path: a.path,
                    start_ms: a.start_ms,
                    dur_ms: a.busy_ms,
                    self_ms: a.busy_ms - a.child_ms,
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::Registry;
    use tracing_subscriber::layer::SubscriberExt;

    #[test]
    fn sums_every_span_by_name() {
        // The layer stays off unless the env var is set, so enable it here.
        let _ = ENABLED.set(true);
        let times = SpanTimes::default();
        let sub = Registry::default().with(SpanTimeLayer {
            times: times.clone(),
        });
        tracing::subscriber::with_default(sub, || {
            let _prefill = tracing::info_span!("prefill_unit").entered();
            for _ in 0..3 {
                let _leaf = tracing::info_span!("leaf_unit").entered();
            }
        });
        assert_eq!(times.get("leaf_unit").count, 3);
        assert_eq!(times.get("prefill_unit").count, 1);
        assert!(times.get("leaf_unit").busy_ms >= 0.0);
    }

    #[test]
    fn snapshot_orders_by_busy_time() {
        let times = SpanTimes::default();
        times.add("small", 1.0);
        times.add("big", 100.0);
        let rows = times.snapshot();
        assert_eq!(rows[0].0, "big");
        assert_eq!(rows[1].0, "small");
    }
}
