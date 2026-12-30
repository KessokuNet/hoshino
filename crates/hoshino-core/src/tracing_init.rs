//! Tracing setup shared by tests, benches and examples.

use std::sync::OnceLock;

use crate::span_time::{self, ProfileGuard};

/// Install a stderr tracing subscriber from `HOSHINO_LOG` or `RUST_LOG`.
///
/// Calling this more than once is a no-op, so each test or benchmark entry
/// point can opt in without coordinating with the others. The returned guard
/// prints the in-memory span table on drop when `HOSHINO_PROFILE` is set.
pub fn init_tracing() -> ProfileGuard {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::util::SubscriberInitExt;

        let directive = std::env::var("HOSHINO_LOG")
            .or_else(|_| std::env::var("RUST_LOG"))
            .ok();
        let filter = if span_time::enabled() {
            // The timing spans live at debug/trace, so profiling has to enable
            // them even though the fmt layer stays quiet about span closes.
            tracing_subscriber::EnvFilter::new(format!(
                "{},hoshino_core=trace",
                directive.as_deref().unwrap_or("info")
            ))
        } else {
            directive
                .as_deref()
                .and_then(|s| tracing_subscriber::EnvFilter::try_new(s).ok())
                .unwrap_or_else(|| tracing_subscriber::EnvFilter::new("info"))
        };
        // A line per span close blocks the inference thread on stderr, so when
        // profiling we stay silent and let the in-memory layer carry the data.
        let span_events = if span_time::enabled() {
            tracing_subscriber::fmt::format::FmtSpan::NONE
        } else {
            tracing_subscriber::fmt::format::FmtSpan::CLOSE
        };
        let fmt = tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_span_events(span_events);
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(fmt)
            .with(span_time::layer())
            .try_init();
    });
    ProfileGuard
}
