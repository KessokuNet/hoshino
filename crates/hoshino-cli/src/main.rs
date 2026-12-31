mod chat_tui;
mod serve;
mod span_time;

use bytesize::ByteSize;
use clap::{Args, Parser, Subcommand};
use hoshino_core::ModelArch;
use hoshino_gguf::{metadata_str, metadata_u64};
use hoshino_hub::{ModelSpec, ModelStore};
use hoshino_kernels::probe_client;
use hoshino_num::QuantFormat;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;
use tracing::info;

#[derive(Parser, Debug)]
#[command(name = "hoshino", about = "Qwen3.5 and LFM3 inference on RADV/Vulkan")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum PrefixKvArg {
    #[value(name = "pq2_0m")]
    Pq2_0m,
    #[value(name = "f32")]
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum DoryKvArg {
    #[value(name = "last_loop")]
    LastLoop,
    #[value(name = "per_loop")]
    PerLoop,
}

#[derive(Args, Debug, Clone)]
struct RuntimeArgs {
    /// First N trunk layers compute routed experts on the host from mapped pages (0 = all device)
    #[arg(long, env = "HOSHINO_CPU_EXPERT_LAYERS", default_value_t = 0)]
    cpu_expert_layers: usize,

    /// Expert arena VRAM budget across <=256 MiB chunks, clamped to 4 GiB (e.g. 2GiB)
    #[arg(long, env = "HOSHINO_ARENA_BYTES", default_value = "2GiB")]
    arena_bytes: ByteSize,

    /// Paged KV cache VRAM budget across attention layers (e.g. 64MiB)
    #[arg(long, env = "HOSHINO_KV_VRAM_BYTES", default_value = "64MiB")]
    kv_vram_bytes: ByteSize,

    /// Prefix cache directory (off when unset or empty)
    #[arg(long, env = "HOSHINO_PREFIX_CACHE")]
    prefix_cache: Option<PathBuf>,

    /// Prefix cache full-attention KV storage dtype
    #[arg(long, env = "HOSHINO_PREFIX_KV", value_enum, default_value_t = PrefixKvArg::Pq2_0m)]
    prefix_kv: PrefixKvArg,

    /// Prefix cache RAM LRU budget (e.g. 512MiB)
    #[arg(long, env = "HOSHINO_PREFIX_RAM", default_value = "512MiB")]
    prefix_ram: ByteSize,

    /// Prefix cache disk LRU budget (e.g. 8GiB)
    #[arg(long, env = "HOSHINO_PREFIX_DISK", default_value = "8GiB")]
    prefix_disk: ByteSize,

    /// Leading KV positions kept on the device (default: whole context)
    #[arg(long, env = "HOSHINO_KV_GPU_CTX")]
    kv_gpu_ctx: Option<usize>,

    /// dory2 recurrent loop count override
    #[arg(long, env = "HOSHINO_DORY_LOOPS")]
    dory_loops: Option<usize>,

    /// dory2 recurrent KV cache mode
    #[arg(long, env = "HOSHINO_DORY_KV", value_enum)]
    dory_kv: Option<DoryKvArg>,

    /// Resolve models from the local cache only
    #[arg(long, env = "HOSHINO_OFFLINE")]
    offline: bool,
}

impl Default for RuntimeArgs {
    fn default() -> Self {
        Self {
            cpu_expert_layers: 0,
            arena_bytes: ByteSize::gib(2),
            kv_vram_bytes: ByteSize::mib(64),
            prefix_cache: None,
            prefix_kv: PrefixKvArg::Pq2_0m,
            prefix_ram: ByteSize::mib(512),
            prefix_disk: ByteSize::gib(8),
            kv_gpu_ctx: None,
            dory_loops: None,
            dory_kv: None,
            offline: false,
        }
    }
}

impl RuntimeArgs {
    fn trunk_config(&self) -> hoshino_core::TrunkConfig {
        hoshino_core::TrunkConfig {
            cpu_expert_layers: self.cpu_expert_layers,
            arena_bytes: self.arena_bytes.0 as usize,
            kv_vram_bytes: self.kv_vram_bytes.0 as usize,
            kv_gpu_ctx: self.kv_gpu_ctx,
            dory_loops: self.dory_loops,
            dory_kv: self.dory_kv.map(|m| match m {
                DoryKvArg::LastLoop => hoshino_core::DoryKvMode::LastLoop,
                DoryKvArg::PerLoop => hoshino_core::DoryKvMode::PerLoop,
            }),
            prefix: hoshino_core::prefix::PrefixConfig {
                dir: self.prefix_cache.clone(),
                kv: match self.prefix_kv {
                    PrefixKvArg::Pq2_0m => hoshino_core::prefix::KvDtype::Pq2_0m,
                    PrefixKvArg::F32 => hoshino_core::prefix::KvDtype::F32,
                },
                ram_bytes: self.prefix_ram.0 as usize,
                disk_bytes: self.prefix_disk.0 as usize,
            },
        }
    }
}

#[derive(Args, Debug)]
struct RunArgs {
    /// Prompt to encode
    prompt: Option<String>,

    /// Read the prompt from a file
    #[arg(long, conflicts_with = "prompt")]
    prompt_file: Option<PathBuf>,

    #[command(flatten)]
    runtime: RuntimeArgs,

    /// Path to a GGUF file
    #[arg(long)]
    model: Option<PathBuf>,

    /// Hugging Face repo (`owner/name[:QUANT]`, or use `-hf`)
    #[arg(long, visible_alias = "hf")]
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
    /// Generate text for a prompt
    Generate(RunArgs),
    /// Interactive chat TUI
    Chat(ChatArgs),
    /// Serve the model over HTTP (native + OpenAI-compatible endpoints)
    Serve(ServeArgs),
    /// Run the on-GPU matvec / matmul benchmark against the resolved model's weights
    Bench(BenchArgs),
    /// Print parsed GGUF metadata and tensors as JSON
    Inspect(InspectArgs),
}

#[derive(Args, Debug)]
struct InspectArgs {
    /// Path to a GGUF file
    #[arg(long, conflicts_with = "model_path")]
    model: Option<PathBuf>,

    /// Path to a GGUF file (positional shorthand for --model)
    #[arg(value_name = "MODEL", conflicts_with = "model")]
    model_path: Option<PathBuf>,

    /// Hugging Face repo (`owner/name[:QUANT]`, or use `-hf`)
    #[arg(long, visible_alias = "hf")]
    repo: Option<String>,

    /// File name inside the repo
    #[arg(long)]
    file: Option<String>,

    /// Resolve models from the local cache only
    #[arg(long, env = "HOSHINO_OFFLINE")]
    offline: bool,

    /// Show complete strings and arrays instead of summaries
    #[arg(long)]
    full: bool,
}

#[derive(Args, Debug)]
struct ChatArgs {
    #[command(flatten)]
    runtime: RuntimeArgs,

    /// Path to a GGUF file
    #[arg(long)]
    model: Option<PathBuf>,

    /// Hugging Face repo (`owner/name[:QUANT]`, or use `-hf`)
    #[arg(long, visible_alias = "hf")]
    repo: Option<String>,

    /// File name inside the repo
    #[arg(long)]
    file: Option<String>,

    /// Maximum context length
    #[arg(long, default_value_t = 2048)]
    context: usize,

    /// Maximum tokens to generate per turn (greedy, stops at EOS)
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,

    /// Reasoning effort: none closes thinking; minimal/low/medium/high open it
    #[arg(long, default_value = "medium")]
    reasoning_effort: String,

    /// Cap thinking by forcing </think> after this many tokens
    #[arg(long)]
    reasoning_budget: Option<usize>,
}

#[derive(Args, Debug)]
struct BenchArgs {
    #[command(flatten)]
    runtime: RuntimeArgs,

    /// Path to a GGUF file
    #[arg(long)]
    model: Option<PathBuf>,

    /// Hugging Face repo (`owner/name[:QUANT]`, or use `-hf`)
    #[arg(long, visible_alias = "hf")]
    repo: Option<String>,

    /// File name inside the repo
    #[arg(long)]
    file: Option<String>,

    /// Batch size `m` for the matmul probe
    #[arg(long, default_value_t = 256)]
    m: usize,

    /// Number of matvec launches per tensor
    #[arg(long, default_value_t = 40)]
    n: usize,
}

#[derive(Args, Debug)]
struct ServeArgs {
    #[command(flatten)]
    runtime: RuntimeArgs,

    /// Address to bind the HTTP listener on
    #[arg(long, env = "HOSHINO_BIND", default_value = "127.0.0.1:8080")]
    bind: std::net::SocketAddr,

    /// Path to a GGUF file
    #[arg(long, env = "HOSHINO_MODEL")]
    model: Option<PathBuf>,

    /// Hugging Face repo (`owner/name[:QUANT]`, or use `-hf`)
    #[arg(long, visible_alias = "hf")]
    repo: Option<String>,

    /// File name inside the repo
    #[arg(long)]
    file: Option<String>,

    /// Maximum context length (0 = the model's trained context)
    #[arg(long, env = "HOSHINO_CONTEXT", default_value_t = 0)]
    context: usize,

    /// How many requests may wait for the engine
    #[arg(long, default_value_t = 2)]
    queue: usize,

    /// How many models stay resident; the least recently used one is unloaded
    /// when a request names a model that does not fit
    #[arg(long, env = "HOSHINO_SLOTS", default_value_t = 1)]
    slots: usize,

    /// Request body size limit in bytes
    #[arg(long, default_value_t = 1024 * 1024)]
    body_limit: usize,

    /// Request timeout in seconds (buffered generation)
    #[arg(long, default_value_t = 120)]
    timeout_s: u64,
}

fn init_tracing(quiet: bool) {
    use tracing_profile::{PrintTreeConfig, PrintTreeLayer};
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;

    // HOSHINO_LOG takes precedence over RUST_LOG so the engine's own filter
    // does not collide with libraries that key off RUST_LOG.
    let filter = std::env::var("HOSHINO_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|s| tracing_subscriber::EnvFilter::try_new(s).ok())
        .unwrap_or_else(|| tracing_subscriber::EnvFilter::new("info"));
    // A stderr line per span close blocks the inference thread; when profiling
    // we keep the log stream quiet and take timings from the in-memory layer.
    let span_events = if hoshino_core::span_time::enabled() {
        tracing_subscriber::fmt::format::FmtSpan::NONE
    } else {
        tracing_subscriber::fmt::format::FmtSpan::CLOSE
    };
    let fmt = (!quiet).then(|| {
        tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_span_events(span_events)
            .with_filter(filter.clone())
    });
    let tree_layer = if quiet {
        None
    } else {
        let (tree_layer, guard) = PrintTreeLayer::new(PrintTreeConfig::default());
        std::mem::forget(guard);
        Some(tree_layer.with_filter(filter))
    };

    #[cfg(feature = "tracy")]
    let layer = tracing_subscriber::registry()
        .with(fmt)
        .with(span_time::layer())
        .with(tree_layer)
        .with(tracing_tracy::TracyLayer::default());
    #[cfg(not(feature = "tracy"))]
    let layer = tracing_subscriber::registry()
        .with(fmt)
        .with(span_time::layer())
        .with(tree_layer);

    layer.init();
}

/// llama.cpp's `-hf` spelling is a single-dash multi-char flag, which clap
/// cannot declare; rewrite it to `--repo` before parsing.
fn cli_args() -> Vec<std::ffi::OsString> {
    std::env::args_os()
        .map(|arg| match arg.to_str() {
            Some("-hf") => std::ffi::OsString::from("--repo"),
            Some(s) if s.starts_with("-hf=") => {
                std::ffi::OsString::from(format!("--repo={}", &s[4..]))
            }
            _ => arg,
        })
        .collect()
}

fn main() {
    let cli = Cli::parse_from(cli_args());
    // The TUI owns the terminal; stderr logs would be painted over the screen.
    // `inspect` writes structured data to stdout, so keep stderr quiet too.
    init_tracing(matches!(
        &cli.command,
        Command::Chat(_) | Command::Inspect(_)
    ));
    match cli.command {
        Command::Generate(args) => run_once(args),
        Command::Chat(args) => run_chat(
            RunArgs {
                prompt: None,
                prompt_file: None,
                runtime: args.runtime,
                model: args.model,
                repo: args.repo,
                file: args.file,
                context: args.context,
                max_tokens: args.max_tokens,
                warmup: false,
            },
            &args.reasoning_effort,
            args.reasoning_budget,
        ),
        Command::Bench(args) => {
            if let Err(e) = run_bench(args) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        Command::Inspect(args) => {
            if let Err(e) = run_inspect(args) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        Command::Serve(args) => {
            let cfg = serve::ServeConfig {
                bind: args.bind,
                model: args.model,
                repo: args.repo,
                file: args.file,
                ctx: args.context,
                queue: args.queue,
                slots: args.slots,
                body_limit: args.body_limit,
                request_timeout: Duration::from_secs(args.timeout_s),
                runtime: args.runtime,
            };
            let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
            if let Err(e) = rt.block_on(serve::run(cfg)) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
}

fn run_inspect(args: InspectArgs) -> Result<(), String> {
    let (path, _model_id) = resolve_model(
        args.model.or(args.model_path).as_deref(),
        args.repo.as_deref(),
        args.file.as_deref(),
        args.offline,
    )?;
    let gguf = hoshino_gguf::open_gguf(&path)?;
    let mut formats: BTreeMap<String, usize> = BTreeMap::new();
    let mut tensor_bytes = 0u64;
    let mut tensor_elements = 0u64;
    let tensors: Vec<Value> = gguf
        .tensors
        .iter()
        .map(|t| {
            let format = QuantFormat::from_kind(t.kind);
            let kind = format
                .map(|f| f.name.to_string())
                .unwrap_or_else(|| format!("kind:{}", t.kind));
            *formats.entry(kind.clone()).or_default() += 1;
            tensor_bytes = tensor_bytes.saturating_add(t.size);
            tensor_elements =
                tensor_elements.saturating_add(t.shape.iter().copied().product::<u64>());
            json!({
                "name": t.name,
                "kind": t.kind,
                "type": kind,
                "shape": t.shape,
                "offset": t.offset,
                "size": t.size,
            })
        })
        .collect();
    let architecture = metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
    let context_length = if architecture.is_empty() {
        None
    } else {
        metadata_u64(&gguf.metadata, &format!("{architecture}.context_length"))
    };
    let metadata = if args.full {
        json!(gguf.metadata)
    } else {
        json!(summarize_metadata(&gguf.metadata))
    };
    let output = json!({
        "path": path.display().to_string(),
        "file_size_bytes": std::fs::metadata(&path).map(|m| m.len()).ok(),
        "summary": {
            "architecture": architecture,
            "name": metadata_str(&gguf.metadata, "general.name").unwrap_or(""),
            "file_type": metadata_u64(&gguf.metadata, "general.file_type"),
            "context_length": context_length,
            "metadata_entries": gguf.metadata.len(),
            "tensor_count": gguf.tensors.len(),
            "tensor_elements": tensor_elements,
            "tensor_bytes": tensor_bytes,
            "formats": formats,
        },
        "metadata": metadata,
        "tensors": tensors,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&output).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn summarize_metadata(metadata: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    metadata
        .iter()
        .map(|(k, v)| (k.clone(), summarize_value(v)))
        .collect()
}

fn summarize_value(value: &Value) -> Value {
    const MAX_STRING_CHARS: usize = 160;
    const PREVIEW_ARRAY_ITEMS: usize = 4;
    const MAX_INLINE_ARRAY: usize = 16;

    match value {
        Value::String(s) => {
            let chars = s.chars().count();
            if chars > MAX_STRING_CHARS {
                let preview: String = s.chars().take(120).collect();
                json!({
                    "string_len": chars,
                    "preview": format!("{preview}…"),
                })
            } else {
                json!(s)
            }
        }
        Value::Array(items) => {
            if items.len() > MAX_INLINE_ARRAY {
                let preview: Vec<Value> = items
                    .iter()
                    .take(PREVIEW_ARRAY_ITEMS)
                    .map(summarize_value)
                    .collect();
                json!({
                    "array_len": items.len(),
                    "preview": preview,
                })
            } else {
                Value::Array(items.iter().map(summarize_value).collect())
            }
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), summarize_value(v)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

fn run_bench(args: BenchArgs) -> Result<(), String> {
    let (path, model_id) = match resolve_model(
        args.model.as_deref(),
        args.repo.as_deref(),
        args.file.as_deref(),
        args.runtime.offline,
    ) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    info!(path = %path.display(), model = %model_id, "resolved model");
    let gguf = hoshino_gguf::open_gguf(&path).map_err(|e| e.to_string())?;
    hoshino_gguf::validate_qwen35_q4_k_m(&gguf).map_err(|e| e.to_string())?;
    let c = probe_client();
    let m = args.m;
    for name in [
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.ffn_down.weight",
        "token_embd.weight",
    ] {
        let t = match gguf.tensor(name) {
            Some(t) => t,
            None => {
                println!("{name}: missing, skip");
                continue;
            }
        };
        let bytes = match gguf.read_tensor_bytes_at(t) {
            Ok(b) => b,
            Err(e) => {
                println!("{name}: read err {e}");
                continue;
            }
        };
        let in_dim = t.shape[0] as usize;
        let out_dim = t.shape[1] as usize;
        let mut padded = bytes.clone();
        padded.extend_from_slice(&[0u8; 4]);
        let w = c.create_from_slice(&padded);
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xh = c.create_from_slice(&xb);
        let yh = c.empty(in_dim * 4);
        let ysh = c.empty(in_dim / 32 * 4);
        hoshino_kernels::ops::Ops::quantize_q8(&c, &xh, &yh, &ysh, in_dim);
        let oh = c.empty(out_dim * 4);
        let fmt = QuantFormat::from_kind(t.kind).unwrap();
        let warm = 50usize;
        for _ in 0..warm {
            hoshino_kernels::ops::Ops::matvec(&c, fmt, &w, &yh, &ysh, &oh, out_dim, in_dim);
        }
        c.read_one(oh.clone()).expect("read");
        let n = args.n;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            hoshino_kernels::ops::Ops::matvec(&c, fmt, &w, &yh, &ysh, &oh, out_dim, in_dim);
        }
        c.read_one(oh.clone()).expect("read");
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        let gb = bytes.len() as f64 / 1e9;
        println!(
            "{name} {} out={} in={} matvec={:.3}ms/launch eff_bw={:.1}GB/s",
            fmt.name,
            out_dim,
            in_dim,
            ms,
            gb / (ms / 1000.0)
        );

        // matmul batch
        let xm: Vec<f32> = (0..in_dim * m)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let xmb: Vec<u8> = xm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xmh = c.create_from_slice(&xmb);
        let ymh = c.empty(in_dim * m * 4);
        let ysmh = c.empty((in_dim / 32) * m * 4);
        hoshino_kernels::ops::Ops::quantize_q8(&c, &xmh, &ymh, &ysmh, in_dim * m);
        let omh = c.empty(out_dim * m * 4);
        for _ in 0..10 {
            hoshino_kernels::ops::Ops::matmul(&c, fmt, &w, &ymh, &ysmh, &omh, out_dim, in_dim, m);
        }
        c.read_one(omh.clone()).expect("read");
        let t1 = std::time::Instant::now();
        let nm = 3usize;
        for _ in 0..nm {
            hoshino_kernels::ops::Ops::matmul(&c, fmt, &w, &ymh, &ysmh, &omh, out_dim, in_dim, m);
        }
        c.read_one(omh.clone()).expect("read");
        let msm = t1.elapsed().as_secs_f64() * 1000.0 / (nm as f64 * m as f64);
        let gbm = (bytes.len() as f64 * m as f64) / 1e9;
        let msm_total = t1.elapsed().as_secs_f64() * 1000.0 / nm as f64;
        println!(
            "          matmul  m={m}: {msm_total:.2}ms total, {msm:.3}ms/tok, eff_bw={:.1}GB/s",
            gbm / (msm_total / 1000.0)
        );
    }
    Ok(())
}

fn load_runner(
    args: &RunArgs,
) -> Result<
    (
        hoshino_text::PromptTokenizer,
        Box<dyn ModelArch>,
        hoshino_chat::ChatTemplate,
    ),
    String,
> {
    let (path, model_id) = resolve_model(
        args.model.as_deref(),
        args.repo.as_deref(),
        args.file.as_deref(),
        args.runtime.offline,
    )?;
    info!(path = %path.display(), model = %model_id, "resolved model");
    let gguf = hoshino_gguf::open_gguf(&path).map_err(|e| e.to_string())?;
    let family = metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
    let tok = hoshino_text::PromptTokenizer::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let template = hoshino_chat::ChatTemplate::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let model = hoshino_core::load_arch(&gguf, family, args.context, &args.runtime.trunk_config())?;
    Ok((tok, model, template))
}

fn run_once(args: RunArgs) {
    let prompt = match (args.prompt.as_deref(), args.prompt_file.as_deref()) {
        (Some(p), None) => p.to_string(),
        (None, Some(path)) => match std::fs::read_to_string(path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                std::process::exit(1);
            }
        },
        _ => {
            eprintln!("a prompt is required (or use --prompt-file or `hoshino chat`)");
            std::process::exit(2);
        }
    };
    let times = span_time::times();
    let (tok, mut model, prompt_ids, load_ms) = {
        let _load = tracing::info_span!("load").entered();
        let (tok, model, _template) = match load_runner(&args) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        let prompt_ids = match tok.encode(&prompt) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        drop(_load);
        (tok, model, prompt_ids, times.get("load").busy_ms)
    };
    info!(prompt_tokens = prompt_ids.len(), "prompt tokenized");
    let mut warmup_ms = 0.0f64;
    if args.warmup {
        let warm = prompt_ids.len().min(16);
        {
            let _warm = tracing::info_span!("warmup").entered();
            if let Err(e) = model.generate(&prompt_ids[..warm], 2, true) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        warmup_ms = times.get("warmup").busy_ms;
        times.reset();
    }
    info!(
        load_ms = load_ms,
        warmup_ms = warmup_ms,
        "load phase (resolved->tokenized, includes tensor uploads)"
    );
    match model.generate(&prompt_ids, args.max_tokens, false) {
        Ok(report) => {
            let step = times.get("step");
            let n = step.count.max(1) as f64;
            let block_ms = times.get("block").busy_ms / n;
            let moe_ms = times.get("moe_ffn_device").busy_ms / n;
            let head_ms = times.get("head").busy_ms / n;
            let step_ms = step.busy_ms / n;
            info!(
                step_ms,
                block_ms,
                moe_ms,
                head_ms,
                steps = step.count,
                "decode step spans"
            );
            println!("output: {}", tok.decode(&report.generated()));
            println!(
                "{}",
                serde_json::json!({
                    "prompt_tokens": report.prompt_tokens,
                    "gen_tokens": report.gen_tokens(),
                    "load_ms": load_ms,
                    "warmup_ms": warmup_ms,
                    "prefill_ms": report.prefill_ms,
                    "prefill_tok_s": report.prefill_tok_s,
                    "prefix_cached": report.prefix_cached,
                    "decode_ms_per_tok": report.decode_ms_per_tok,
                    "decode_tok_s": report.decode_tok_s,
                    "step_ms_per_tok": step_ms,
                    "block_ms_per_tok": block_ms,
                    "moe_ms_per_tok": moe_ms,
                    "head_ms_per_tok": head_ms,
                    "expert_lookups": report.counters.expert_lookups,
                    "expert_hits": report.counters.expert_hits,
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

fn run_chat(args: RunArgs, reasoning_effort: &str, reasoning_budget: Option<usize>) {
    chat_tui::run(&args, reasoning_effort, reasoning_budget);
}

/// Resolve `--model` / `--repo`+`--file` through the model store.
fn resolve_model(
    model: Option<&std::path::Path>,
    repo: Option<&str>,
    file: Option<&str>,
    offline: bool,
) -> Result<(std::path::PathBuf, String), String> {
    let spec = ModelSpec::from_args(model, repo, file)?;
    let store = ModelStore::with_offline(offline)?;
    let resolved = store.resolve(&spec)?;
    Ok((resolved.path, resolved.id))
}
