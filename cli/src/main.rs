use clap::Parser;
use hoshino_arch_qwen35::Qwen35Arch;
use hoshino_core::ModelArch;
use std::path::PathBuf;
use tracing::info;

#[derive(Parser, Debug)]
#[command(name = "hoshino", about = "Qwen3.5-4B Q4_K_M inference on RADV/Vulkan")]
struct Cli {
    /// Prompt to encode
    prompt: String,

    /// Explicit GGUF path inside HF_HUB_CACHE
    #[arg(long)]
    model: Option<PathBuf>,

    /// Hugging Face repo id in the cache
    #[arg(long)]
    repo: Option<String>,

    /// File name inside the repo
    #[arg(long)]
    file: Option<String>,

    /// Maximum context length
    #[arg(long, default_value_t = 2048)]
    context: usize,

    /// Maximum tokens to generate (greedy, stops at EOS)
    #[arg(long, default_value_t = 1)]
    max_tokens: usize,

    /// Run a warmup pass before the timed run
    #[arg(long)]
    warmup: bool,
}

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
}

fn main() {
    init_tracing();
    let cli = Cli::parse();
    let path = match hoshino_gguf::resolve_model_path(
        cli.model.as_deref(),
        cli.repo.as_deref(),
        cli.file.as_deref(),
    ) {
        Ok(path) => path,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    info!(path = %path.display(), "resolved model");
    let gguf = match hoshino_gguf::open_gguf(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = hoshino_gguf::validate_qwen35_q4_k_m(&gguf) {
        eprintln!("{e}");
        std::process::exit(1);
    }
    let tok = match hoshino_gguf::PromptTokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let eos_id = {
        let v = hoshino_gguf::loader::metadata_u64(&gguf.metadata, "tokenizer.ggml.eos_token_id");
        v.unwrap_or(248046) as u32
    };
    let prompt_ids = match tok.encode(&cli.prompt) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    info!(prompt_tokens = prompt_ids.len(), "prompt tokenized");

    let mut arch = Qwen35Arch::new(&gguf, eos_id);
    if let Err(e) = arch.setup(&gguf, cli.context) {
        eprintln!("{e}");
        std::process::exit(1);
    }
    if cli.warmup {
        let _ = arch.generate(&prompt_ids, 2, true);
    }
    let model: Box<dyn ModelArch> = Box::new(arch);
    let mut model = model;
    match model.generate(&prompt_ids, cli.max_tokens, false) {
        Ok(report) => {
            println!(
                "output: {}",
                tok.decode(&report.generated)
            );
            println!(
                "{}",
                serde_json::json!({
                    "prompt_tokens": report.prompt_tokens,
                    "gen_tokens": report.gen_tokens,
                    "prefill_ms": report.prefill_ms,
                    "prefill_tok_s": report.prefill_tok_s,
                    "decode_ms_per_tok": report.decode_ms_per_tok,
                    "decode_tok_s": report.decode_tok_s,
                    "vram_peak_mb": report.vram_peak_mb,
                })
            );
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
