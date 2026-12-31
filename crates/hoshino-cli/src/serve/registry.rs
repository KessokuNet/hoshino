//! Which models this server can serve.
//!
//! The model list is the Hugging Face cache itself, filtered down to things that
//! can actually be served: one `repo:QUANT` entry per model, never a shard or a
//! companion file. Pulling a model with `hf download` is all it takes to serve
//! it. The model named on the command line is always listed, even when it lives
//! outside the cache.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hoshino_chat::ChatTemplate;
use hoshino_hub::{CachedModel, ModelStore, ResolvedModel};
use hoshino_text::PromptTokenizer;

use super::api::FimMarkers;

/// Which models exist, scanned on demand so a model pulled while the server
/// runs shows up without a restart.
pub struct Registry {
    lister: Box<dyn Fn() -> Vec<CachedModel> + Send + Sync>,
}

impl Registry {
    /// The cache, plus the model named at startup (if any), which stays listed
    /// even when it lives outside the cache. With no startup model the server
    /// serves whatever the cache holds and loads models on demand.
    pub fn new(store: Arc<ModelStore>, startup: Option<CachedModel>) -> Self {
        match startup {
            Some(startup) => Self {
                lister: Box::new(move || store.cached_with(vec![startup.clone()])),
            },
            None => Self {
                lister: Box::new(move || store.cached()),
            },
        }
    }

    /// A fixed list with no cache behind it, for the router tests.
    #[cfg(test)]
    pub fn fixed(models: Vec<CachedModel>) -> Self {
        let models = Arc::new(models);
        Self {
            lister: Box::new(move || models.as_ref().clone()),
        }
    }

    /// Every model this server can load, sorted by id.
    pub fn list(&self) -> Vec<CachedModel> {
        (self.lister)()
    }

    /// The entry an id names, scanning the cache once more so a file pulled
    /// after startup is found.
    pub fn lookup(&self, id: &str) -> Option<CachedModel> {
        self.list().into_iter().find(|m| m.id == id)
    }

    /// The id a path is listed under.
    pub fn id_of(&self, path: &Path) -> Option<String> {
        self.list()
            .into_iter()
            .find(|m| m.path == path)
            .map(|m| m.id)
    }
}

/// The registry entry for the model named at startup.
pub fn startup_model(resolved: &ResolvedModel) -> CachedModel {
    let repo = resolved.repo.clone().unwrap_or_else(|| "local".into());
    let file = resolved
        .path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| resolved.id.clone());
    // The id has to be the one the cache listing gives this file, or the same
    // weights end up resident twice under two spellings.
    let id = hoshino_hub::model_id(&repo, &file);
    CachedModel {
        id,
        repo,
        file,
        path: resolved.path.clone(),
    }
}

/// The per-model pieces the HTTP layer works with, opened from the GGUF header
/// on first use and shared by every later request for the same model.
pub struct ModelContext {
    pub id: String,
    pub path: PathBuf,
    pub family: String,
    /// The window this model may grow to: the configured value when one was
    /// given, else the model's declared `context_length`. The engine settles
    /// on the largest size at or below it that the card can hold.
    pub ctx: usize,
    pub tokenizer: Arc<PromptTokenizer>,
    pub template: Arc<ChatTemplate>,
    pub eos_token: String,
    /// Fill-in-the-middle markers resolved from the vocabulary, if any.
    pub fim: Option<FimMarkers>,
}

/// Window used when neither the flag nor the GGUF says anything. It is a
/// fallback, not a clamp: a model's declared length is usually its training
/// window (Qwen3.5 declares 262144), and the engine halves the ceiling until
/// the card holds it rather than starting from an arbitrary 4096.
pub const DEFAULT_CTX: usize = 4096;

impl ModelContext {
    /// Open a model's metadata. `configured` is the server's `--context`; zero
    /// sizes the window from the model, the way `llama-server -c 0` does.
    pub fn open(entry: &CachedModel, configured: usize) -> Result<Self, String> {
        let gguf = hoshino_gguf::open_gguf(&entry.path)?;
        let family = hoshino_gguf::metadata_str(&gguf.metadata, "general.architecture")
            .unwrap_or_default()
            .to_string();
        let ctx = context_window(&gguf, &family, configured);
        tracing::debug!(model = %entry.id, ctx, configured, "context window");
        Ok(Self {
            id: entry.id.clone(),
            path: entry.path.clone(),
            family,
            ctx,
            tokenizer: Arc::new(PromptTokenizer::from_gguf(&gguf)?),
            template: Arc::new(ChatTemplate::from_gguf(&gguf)?),
            eos_token: PromptTokenizer::from_gguf(&gguf)
                .map(|t| t.eos_token())
                .unwrap_or_default(),
            fim: fim_markers(&gguf),
        })
    }
}

/// The window a model may grow to: the flag wins, else the model's declared
/// context, else [`DEFAULT_CTX`] itself. A declared length is only trusted
/// when it is a real number, so a malformed header falls through instead of
/// loading a zero-token context.
///
/// The declared value is a ceiling, not an allocation. The engine fits the
/// model into the card at startup of its first job and reports the size that
/// actually loaded.
fn context_window(file: &hoshino_gguf::GgufFile, family: &str, configured: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    let declared = hoshino_gguf::metadata_u64(&file.metadata, &format!("{family}.context_length"))
        .unwrap_or(0) as usize;
    match declared {
        0 => DEFAULT_CTX,
        n => n,
    }
}

fn fim_markers(file: &hoshino_gguf::GgufFile) -> Option<FimMarkers> {
    let tokens = file.vocab().ok()?;
    let has = |s: &str| tokens.iter().any(|t| t == s);
    if has("<|fim_prefix|>") && has("<|fim_suffix|>") && has("<|fim_middle|>") {
        Some(FimMarkers {
            prefix: "<|fim_prefix|>".into(),
            suffix: "<|fim_suffix|>".into(),
            middle: "<|fim_middle|>".into(),
        })
    } else {
        None
    }
}
