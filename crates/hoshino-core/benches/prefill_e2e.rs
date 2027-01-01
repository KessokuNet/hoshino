//! End-to-end prefill throughput bench.
//! `MODEL_PATH=<gguf> just bench-prefill`
use criterion::profiler::Profiler;
use criterion::{Criterion, criterion_group, criterion_main};
use hoshino_core::{TrunkConfig, load_arch};
use hoshino_gguf::loader::open_gguf;
use hoshino_text::PromptTokenizer;
use std::path::{Path, PathBuf};

struct TracingProfiler;

impl Profiler for TracingProfiler {
    fn start_profiling(&mut self, _benchmark_id: &str, _benchmark_dir: &Path) {}

    fn stop_profiling(&mut self, _benchmark_id: &str, _benchmark_dir: &Path) {}
}

fn prefill_e2e(c: &mut Criterion) {
    // Held for the whole run so `HOSHINO_PROFILE=1` prints one table at exit.
    let _profile = hoshino_core::init_tracing();
    let path = PathBuf::from(std::env::var("MODEL_PATH").expect("MODEL_PATH env var required"));
    let gguf = open_gguf(&path).expect("open gguf");
    let family = hoshino_gguf::loader::metadata_str(&gguf.metadata, "general.architecture")
        .unwrap_or("")
        .to_string();
    let tok = PromptTokenizer::from_gguf(&gguf).expect("tokenizer");
    let cpu_expert_layers: usize = std::env::var("CPU_EXPERT_LAYERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let cfg = TrunkConfig {
        cpu_expert_layers,
        ..Default::default()
    };
    // Prompt length scales by repetition so a bench run can quote a speed at
    // the length another engine quotes (`PREFILL_REPEAT=32` ≈ 960 tokens).
    let repeat: usize = std::env::var("PREFILL_REPEAT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let prompt = "The quick brown fox jumps over the lazy dog while the morning sun rises over the quiet valley and the river carries the cold water toward the distant sea. ".repeat(repeat);
    let ids = tok.encode(&prompt).expect("encode");
    // Context must cover the prompt or `generate` short-circuits; keep the old
    // 512 default but grow it to fit a longer `PREFILL_REPEAT`.
    let ctx: usize = std::env::var("PREFILL_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| 512.max(ids.len() + 64));
    let mut model = load_arch(&gguf, &family, ctx, &cfg).expect("load arch");
    let mut group = c.benchmark_group(format!("prefill_{}tok", ids.len()));
    // One element is one prompt token, so criterion's throughput column reads
    // directly as prefill tok/s and can be compared with another engine's.
    group.throughput(criterion::Throughput::Elements(ids.len() as u64));
    group.sample_size(10);
    group.measurement_time(std::time::Duration::from_secs(15));
    group.bench_function("prefill", |b| {
        // The arch keeps last call's state and a repeated prompt resumes from
        // it, which would time a continuation instead of a prefill.
        b.iter(|| {
            model.reset_state();
            let _ = model.generate(&ids, 1, true);
        })
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().with_profiler(TracingProfiler);
    targets = prefill_e2e
}
criterion_main!(benches);
