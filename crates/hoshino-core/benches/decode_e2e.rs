//! End-to-end decode throughput bench.
//! `MODEL_PATH=<gguf> just bench-decode`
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

fn decode_e2e(c: &mut Criterion) {
    // Held for the whole run so `HOSHINO_PROFILE=1` prints one table at exit.
    let _profile = hoshino_core::init_tracing();
    let path = PathBuf::from(std::env::var("MODEL_PATH").expect("MODEL_PATH env var required"));
    let gguf = open_gguf(&path).expect("open gguf");
    let family = hoshino_gguf::loader::metadata_str(&gguf.metadata, "general.architecture")
        .unwrap_or("")
        .to_string();
    let tok = PromptTokenizer::from_gguf(&gguf).expect("tokenizer");
    let cfg = TrunkConfig::default();
    let prompt = "The quick brown fox jumps over the lazy dog while the morning sun rises over the quiet valley and the river carries the cold water toward the distant sea. ".repeat(2);
    let ids = tok.encode(&prompt).expect("encode");
    let mut model = load_arch(&gguf, &family, 512, &cfg).expect("load arch");
    let mut group = c.benchmark_group("decode_e2e");
    group.sample_size(10);
    group.measurement_time(std::time::Duration::from_secs(15));
    group.bench_function("decode_8tok", |b| {
        b.iter(|| {
            let _ = model.generate(&ids, 8, true);
        })
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().with_profiler(TracingProfiler);
    targets = decode_e2e
}
criterion_main!(benches);
