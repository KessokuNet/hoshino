//! Sums the busy time of the report spans (`step`, `block`,
//! `moe_ffn_device`, `head` under `decode`, plus `load` and `warmup`), so
//! bench numbers come from the same tracing spans the logs and Tracy show.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tracing::Subscriber;
use tracing::span::{Attributes, Id};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

/// One span's accumulated busy time and how many times it closed.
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
}

static TIMES: OnceLock<SpanTimes> = OnceLock::new();

/// The process-wide totals the installed layer fills.
pub fn times() -> SpanTimes {
    TIMES.get_or_init(SpanTimes::default).clone()
}

const REPORTED: [&str; 4] = ["step", "block", "moe_ffn_device", "head"];
const REPORTED_ANY: [&str; 2] = ["load", "warmup"];

struct Active {
    depth: u32,
    last: Instant,
    busy_ms: f64,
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
        if let Some(span) = ctx.span(id) {
            span.extensions_mut().insert(Active {
                depth: 0,
                last: Instant::now(),
                busy_ms: 0.0,
            });
        }
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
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
        let Some(span) = ctx.span(&id) else { return };
        let name = span.name();
        let under_decode = span.scope().any(|s| s.name() == "decode");
        let wanted =
            REPORTED_ANY.contains(&name) || (under_decode && REPORTED.contains(&name));
        if !wanted {
            return;
        }
        if let Some(a) = span.extensions_mut().remove::<Active>() {
            self.times.add(name, a.busy_ms);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::Registry;
    use tracing_subscriber::layer::SubscriberExt;

    #[test]
    fn sums_report_spans_only_under_decode() {
        let times = SpanTimes::default();
        let sub = Registry::default().with(SpanTimeLayer {
            times: times.clone(),
        });
        tracing::subscriber::with_default(sub, || {
            {
                let _load = tracing::info_span!("load").entered();
            }
            {
                let _prefill_step = tracing::info_span!("step").entered();
            }
            {
                let _decode = tracing::info_span!("decode").entered();
                for _ in 0..3 {
                    let _step = tracing::info_span!("step").entered();
                    let _block = tracing::info_span!("block").entered();
                    let _moe = tracing::info_span!("moe_ffn_device").entered();
                }
                let _head = tracing::info_span!("head").entered();
            }
        });
        assert_eq!(times.get("step").count, 3);
        assert_eq!(times.get("load").count, 1);
        assert_eq!(times.get("block").count, 3);
        assert_eq!(times.get("moe_ffn_device").count, 3);
        assert_eq!(times.get("head").count, 1);
        assert!(times.get("step").busy_ms >= 0.0);
    }

    #[test]
    fn reset_clears_the_totals() {
        let times = SpanTimes::default();
        let sub = Registry::default().with(SpanTimeLayer {
            times: times.clone(),
        });
        tracing::subscriber::with_default(sub, || {
            let _decode = tracing::info_span!("decode").entered();
            let _head = tracing::info_span!("head").entered();
        });
        assert_eq!(times.get("head").count, 1);
        times.reset();
        assert_eq!(times.get("head").count, 0);
    }
}
