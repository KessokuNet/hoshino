mod serve;

use clap::{Args, Parser, Subcommand};
use hoshino_core::ModelArch;
use hoshino_core::arch::Qwen35Arch;
use hoshino_hub::{ModelSpec, ModelStore};
use std::path::PathBuf;
use std::time::Duration;
use tracing::info;

#[derive(Parser, Debug)]
#[command(
    name = "hoshino",
    about = "Qwen3.5-4B Q4_K_M inference on RADV/Vulkan",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    #[command(flatten)]
    run: RunArgs,
}

#[derive(Args, Debug)]
struct RunArgs {
    /// Prompt to encode
    prompt: Option<String>,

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

#[derive(Subcommand, Debug)]
enum Command {
    /// Serve the model over HTTP (native + OpenAI-compatible endpoints)
    Serve(ServeArgs),
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// Address to bind the HTTP listener on
    #[arg(long, env = "HOSHINO_BIND", default_value = "127.0.0.1:8080")]
    bind: std::net::SocketAddr,

    /// Explicit GGUF path inside HF_HUB_CACHE
    #[arg(long, env = "HOSHINO_MODEL")]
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

    /// How many requests may wait for the engine
    #[arg(long, default_value_t = 2)]
    queue: usize,

    /// Request body size limit in bytes
    #[arg(long, default_value_t = 1024 * 1024)]
    body_limit: usize,

    /// Request timeout in seconds (buffered generation)
    #[arg(long, default_value_t = 120)]
    timeout_s: u64,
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
    match cli.command {
        Some(Command::Serve(args)) => {
            let cfg = serve::ServeConfig {
                bind: args.bind,
                model: args.model,
                repo: args.repo,
                file: args.file,
                ctx: args.context,
                queue: args.queue,
                body_limit: args.body_limit,
                request_timeout: Duration::from_secs(args.timeout_s),
            };
            let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
            if let Err(e) = rt.block_on(serve::run(cfg)) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        None => run_once(cli.run),
    }
}

fn run_once(args: RunArgs) {
    let Some(prompt) = args.prompt else {
        eprintln!("a prompt is required (or use `hoshino serve`)");
        std::process::exit(2);
    };
    let (path, model_id) = match resolve_model(
        args.model.as_deref(),
        args.repo.as_deref(),
        args.file.as_deref(),
    ) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    info!(path = %path.display(), model = %model_id, "resolved model");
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
    let tok = match hoshino_text::PromptTokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let eos_id = gguf.eos_id().unwrap_or(248046);
    let prompt_ids = match tok.encode(&prompt) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    info!(prompt_tokens = prompt_ids.len(), "prompt tokenized");

    let mut arch = Qwen35Arch::new(&gguf, eos_id);
    if let Err(e) = arch.setup(&gguf, args.context) {
        eprintln!("{e}");
        std::process::exit(1);
    }
    if args.warmup {
        let _ = arch.generate(&prompt_ids, 2, true);
    }
    let model: Box<dyn ModelArch> = Box::new(arch);
    let mut model = model;
    match model.generate(&prompt_ids, args.max_tokens, false) {
        Ok(report) => {
            println!("output: {}", tok.decode(&report.generated));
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

/// Resolve `--model` / `--repo`+`--file` through the model store.
fn resolve_model(
    model: Option<&std::path::Path>,
    repo: Option<&str>,
    file: Option<&str>,
) -> Result<(std::path::PathBuf, String), String> {
    let spec = ModelSpec::from_args(model, repo, file)?;
    let store = ModelStore::from_env()?;
    let resolved = store.resolve(&spec)?;
    Ok((resolved.path, resolved.id))
}
