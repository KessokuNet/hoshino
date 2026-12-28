mod serve;
mod span_time;

use bytesize::ByteSize;
use clap::{Args, Parser, Subcommand};
use hoshino_core::ModelArch;
use hoshino_gguf::metadata_str;
use hoshino_hub::{ModelSpec, ModelStore};
use hoshino_kernels::probe_client;
use hoshino_num::QuantFormat;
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

    #[command(flatten)]
    runtime: RuntimeArgs,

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
    /// Generate text for a prompt
    Generate(RunArgs),
    /// Chat interactively from stdin
    Chat(ChatArgs),
    /// Serve the model over HTTP (native + OpenAI-compatible endpoints)
    Serve(ServeArgs),
    /// Run the on-GPU matvec / matmul benchmark against the resolved model's weights
    Bench(BenchArgs),
}

#[derive(Args, Debug)]
struct ChatArgs {
    #[command(flatten)]
    runtime: RuntimeArgs,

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

    /// Maximum tokens to generate per turn (greedy, stops at EOS)
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
}

#[derive(Args, Debug)]
struct BenchArgs {
    #[command(flatten)]
    runtime: RuntimeArgs,

    /// Explicit GGUF path inside HF_HUB_CACHE
    #[arg(long)]
    model: Option<PathBuf>,

    /// Hugging Face repo id in the cache
    #[arg(long)]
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
    let fmt = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .with_filter(filter.clone());
    let (tree_layer, guard) = PrintTreeLayer::new(PrintTreeConfig::default());
    let tree_layer = tree_layer.with_filter(filter);
    std::mem::forget(guard);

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

fn main() {
    init_tracing();
    let cli = Cli::parse();
    match cli.command {
        Command::Generate(args) => run_once(args),
        Command::Chat(args) => run_chat(RunArgs {
            prompt: None,
            runtime: args.runtime,
            model: args.model,
            repo: args.repo,
            file: args.file,
            context: args.context,
            max_tokens: args.max_tokens,
            warmup: false,
        }),
        Command::Bench(args) => {
            if let Err(e) = run_bench(args) {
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
    let Some(prompt) = args.prompt.as_deref() else {
        eprintln!("a prompt is required (or use `hoshino chat`)");
        std::process::exit(2);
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
        let prompt_ids = match tok.encode(prompt) {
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
            println!("output: {}", tok.decode(&report.generated));
            println!(
                "{}",
                serde_json::json!({
                    "prompt_tokens": report.prompt_tokens,
                    "gen_tokens": report.gen_tokens,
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
                    "expert_lookups": report.expert_lookups,
                    "expert_hits": report.expert_hits,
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

fn run_chat(args: RunArgs) {
    use hoshino_chat::ChatMessage;
    use std::io::Write;
    let (tok, mut model, template) = match load_runner(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let stdin = std::io::stdin();
    let mut messages: Vec<ChatMessage> = Vec::new();
    loop {
        eprint!("> ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/exit" || line == "/quit" {
            break;
        }
        if line == "/reset" {
            messages.clear();
            println!("(history cleared)");
            continue;
        }
        messages.push(ChatMessage::new("user", line));
        let prompt =
            match template.render(&messages, true, false, &tok.bos_token(), &tok.eos_token()) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    messages.pop();
                    continue;
                }
            };
        let ids = match tok.encode(&prompt) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("{e}");
                messages.pop();
                continue;
            }
        };
        // Stop sequences: the model's eos token and the common chat turn
        // terminators; the eos id is not always the template's turn marker.
        let mut stops: Vec<String> = vec![
            tok.eos_token(),
            "<|im_end|>".into(),
            "<|eot_id|>".into(),
            "</s>".into(),
        ];
        stops.retain(|s| !s.is_empty());
        stops.sort();
        stops.dedup();

        let mut parser = hoshino_chat::ChatStream::new(stops.clone(), false);
        let mut answer = String::new();
        let mut gen_ids: Vec<u32> = Vec::new();
        let opts = hoshino_core::GenerateOptions::greedy(args.max_tokens);
        let result = model.generate_stream(&ids, &opts, true, &mut |tok_id| {
            gen_ids.push(tok_id);
            let raw = tok.decode(&gen_ids);
            let prev = parser.raw().len();
            if raw.len() > prev {
                let mut out = String::new();
                parser.push(&raw[prev..], &mut |d| {
                    if let hoshino_chat::Delta::Content(c) = d {
                        out.push_str(&c);
                    }
                });
                if !out.is_empty() {
                    print!("{out}");
                    let _ = std::io::stdout().flush();
                    answer.push_str(&out);
                }
            }
            !stops.iter().any(|s| parser.raw().contains(s.as_str()))
        });
        match result {
            Ok(_report) => {
                parser.finish(&mut |d| {
                    if let hoshino_chat::Delta::Content(c) = d {
                        print!("{c}");
                        answer.push_str(&c);
                    }
                });
                println!();
                let text = answer.trim().to_string();
                messages.push(ChatMessage::new("assistant", text));
            }
            Err(e) => {
                eprintln!("{e}");
                messages.pop();
            }
        }
    }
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
