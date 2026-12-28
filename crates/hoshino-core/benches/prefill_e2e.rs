//! End-to-end prefill throughput bench: `MODEL_PATH=<gguf> cargo bench -p hoshino-core --bench prefill_e2e`
//! Measures prefill_tok_s for a fixed prompt. Requires a Qwen4 model.
use criterion::{Criterion, criterion_group, criterion_main};
use hoshino_core::arch::load_arch;
use hoshino_core::TrunkConfig;
use hoshino_gguf::loader::open_gguf;
use hoshino_text::PromptTokenizer;
use std::path::PathBuf;
use std::time::Instant;

fn prefill_e2e(c: &mut Criterion) {
    let path = PathBuf::from(
        std::env::var("MODEL_PATH").expect("MODEL_PATH env var required"),
    );
    let gguf = open_gguf(&path).expect("open gguf");
    let family = hoshino_gguf::loader::metadata_str(&gguf.metadata, "general.architecture")
        .unwrap_or("")
        .to_string();
    let tok = PromptTokenizer::from_gguf(&gguf).expect("tokenizer");
    let cfg = TrunkConfig {
        cpu_expert_layers: 0,
        arena_bytes: 2 << 30,
        kv_vram_bytes: 64 << 20,
    };
    let mut model = load_arch(&gguf, &family, 512, &cfg).expect("load arch");
    let prompt = "The quick brown fox jumps over the lazy dog while the morning sun rises over the quiet valley and the river carries the cold water toward the distant sea. ".repeat(8);
    let ids = tok.encode(&prompt).expect("encode");
    c.bench_function("prefill_240tok", |b| {
        b.iter(|| {
            let mut m = load_arch(&gguf, &family, 512, &cfg).expect("load arch");
            let t0 = Instant::now();
            let _ = m.generate(&ids, 1, true);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let toks = ids.len() as f64;
            criterion::black_box((ms, toks));
        })
    });
}

criterion_group!(benches, prefill_e2e);
criterion_main!(benches);
