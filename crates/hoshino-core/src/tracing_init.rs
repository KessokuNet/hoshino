//! Tracing setup shared by tests, benches and examples.

use std::sync::OnceLock;

/// Install a stderr tracing subscriber from `HOSHINO_LOG` or `RUST_LOG`.
///
/// Calling this more than once is a no-op, so each test or benchmark entry
/// point can opt in without coordinating with the others.
pub fn init_tracing() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::util::SubscriberInitExt;

        let filter = std::env::var("HOSHINO_LOG")
            .or_else(|_| std::env::var("RUST_LOG"))
            .ok()
            .and_then(|s| tracing_subscriber::EnvFilter::try_new(s).ok())
            .unwrap_or_else(|| tracing_subscriber::EnvFilter::new("info"));
        let fmt = tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE);
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(fmt)
            .try_init();
    });
}
