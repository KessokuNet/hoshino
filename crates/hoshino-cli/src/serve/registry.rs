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
    CachedModel {
        id: resolved.id.clone(),
        repo: resolved.repo.clone().unwrap_or_else(|| "local".into()),
        file: resolved
            .path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| resolved.id.clone()),
        path: resolved.path.clone(),
    }
}

/// The per-model pieces the HTTP layer works with, opened from the GGUF header
/// on first use and shared by every later request for the same model.
pub struct ModelContext {
    pub id: String,
    pub path: PathBuf,
    pub family: String,
    pub tokenizer: Arc<PromptTokenizer>,
    pub template: Arc<ChatTemplate>,
    pub eos_token: String,
    /// Fill-in-the-middle markers resolved from the vocabulary, if any.
    pub fim: Option<FimMarkers>,
}

impl ModelContext {
    pub fn open(entry: &CachedModel) -> Result<Self, String> {
        let gguf = hoshino_gguf::open_gguf(&entry.path)?;
        let family = hoshino_gguf::metadata_str(&gguf.metadata, "general.architecture")
            .unwrap_or_default()
            .to_string();
        Ok(Self {
            id: entry.id.clone(),
            path: entry.path.clone(),
            family,
            tokenizer: Arc::new(PromptTokenizer::from_gguf(&gguf)?),
            template: Arc::new(ChatTemplate::from_gguf(&gguf)?),
            eos_token: PromptTokenizer::from_gguf(&gguf)
                .map(|t| t.eos_token())
                .unwrap_or_default(),
            fim: fim_markers(&gguf),
        })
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
