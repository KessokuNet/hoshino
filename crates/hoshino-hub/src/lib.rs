//! Model store: where hoshino gets a GGUF file from.
//!
//! Downloads go through the official `hf-hub` client, so the standard
//! environment contract applies without hoshino re-implementing it:
//!
//! | variable | effect |
//! |---|---|
//! | `HF_HUB_CACHE` (then `HUGGINGFACE_HUB_CACHE`, then `$HF_HOME/hub`) | cache root |
//! | `HF_HOME` | Hugging Face state root |
//! | `HF_ENDPOINT` | alternate Hub endpoint (mirrors) |
//! | `HF_TOKEN` / `HF_TOKEN_PATH` | authentication for gated repos |
//! | `HF_HUB_OFFLINE` or `HOSHINO_OFFLINE` | resolve only from the local cache |
//!
//! The cache layout is the Hub's own (`models--owner--name/snapshots/<rev>/…`,
//! content-addressed blobs under `blobs/`), so a model fetched here is the same
//! file `hf download` would leave and vice versa.

use std::path::{Path, PathBuf};

use hf_hub::HFClientSync;

/// Repo and file hoshino serves by default.
pub const DEFAULT_REPO: &str = "unsloth/Qwen3.5-4B-GGUF";
pub const DEFAULT_FILE: &str = "Qwen3.5-4B-Q4_K_M.gguf";

/// What the caller asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpec {
    /// An explicit GGUF path, used as-is.
    Path(PathBuf),
    /// A repo id (`owner/name`, or a bare name for the owner-less namespace)
    /// and the file inside it.
    Repo { repo: String, file: String },
}

impl ModelSpec {
    /// The default model (`DEFAULT_REPO` / `DEFAULT_FILE`).
    pub fn default_model() -> Self {
        Self::Repo {
            repo: DEFAULT_REPO.to_string(),
            file: DEFAULT_FILE.to_string(),
        }
    }

    /// Build a spec from the CLI shape: `--model <path>` or
    /// `--repo <id> --file <name>`, otherwise the default model.
    pub fn from_args(
        model: Option<&Path>,
        repo: Option<&str>,
        file: Option<&str>,
    ) -> Result<Self, String> {
        match (model, repo) {
            (Some(path), Some(_)) => Err("pass either --model or --repo, not both".into()),
            (Some(path), None) => Ok(Self::Path(path.to_path_buf())),
            (None, Some(repo)) => Ok(Self::Repo {
                repo: repo.to_string(),
                file: file.unwrap_or(DEFAULT_FILE).to_string(),
            }),
            (None, None) => Ok(Self::default_model()),
        }
    }

    /// Stable id used in API responses and logs.
    pub fn id(&self) -> String {
        match self {
            Self::Path(path) => path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "model".into()),
            Self::Repo { file, .. } => Path::new(file)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| file.clone()),
        }
    }
}

/// A model file, resolved to a local path.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub path: PathBuf,
    /// The repo it came from, when it was fetched by id.
    pub repo: Option<String>,
    /// Model id for API responses (`DISTINCT` from the repo id).
    pub id: String,
}

/// The Hub client plus the policy decisions hoshino makes about it.
pub struct ModelStore {
    client: HFClientSync,
    cache: PathBuf,
    offline: bool,
}

impl ModelStore {
    /// Build the store from the environment; `offline` disables all network
    /// access (and falls back to `HF_HUB_OFFLINE`/`HOSHINO_OFFLINE`).
    pub fn from_env() -> Result<Self, String> {
        let client = HFClientSync::new().map_err(|e| format!("Hugging Face client: {e}"))?;
        let cache = hf_hub::resolve_cache_dir();
        let offline = std::env::var("HOSHINO_OFFLINE").is_ok()
            || std::env::var("HF_HUB_OFFLINE").is_ok();
        Ok(Self {
            client,
            cache,
            offline,
        })
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    pub fn is_offline(&self) -> bool {
        self.offline
    }

    /// Resolve a spec to a local file, downloading it into the Hub cache when
    /// it is missing and the store is online.
    pub fn resolve(&self, spec: &ModelSpec) -> Result<ResolvedModel, String> {
        let (path, repo) = match spec {
            ModelSpec::Path(path) => {
                if !path.is_file() {
                    return Err(format!("model file {} not found", path.display()));
                }
                (path.clone(), None)
            }
            ModelSpec::Repo { repo, file } => {
                let (owner, name) = hf_hub::split_id(repo);
                if owner.is_empty() {
                    return Err(format!(
                        "repo id `{repo}` is not `owner/name`; pass --repo owner/name"
                    ));
                }
                tracing::info!(repo = %repo, file = %file, offline = self.offline, "resolving model");
                let found = self
                    .client
                    .model(owner, name)
                    .download_file()
                    .filename(file.clone())
                    .local_files_only(self.offline)
                    .send()
                    .map_err(|e| {
                        format!(
                            "cannot resolve {repo}/{file} through HF_HUB_CACHE ({}): {e}",
                            self.cache.display()
                        )
                    })?;
                (found, Some(repo.clone()))
            }
        };
        Ok(ResolvedModel {
            path,
            repo,
            id: spec.id(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_from_args() {
        let spec = ModelSpec::from_args(None, None, None).unwrap();
        assert_eq!(spec, ModelSpec::default_model());
        assert_eq!(spec.id(), "Qwen3.5-4B-Q4_K_M");

        let spec = ModelSpec::from_args(None, Some("owner/repo"), Some("m.gguf")).unwrap();
        assert_eq!(spec.id(), "m");

        let spec = ModelSpec::from_args(Some(Path::new("/models/x.gguf")), None, None).unwrap();
        assert_eq!(spec.id(), "x");

        assert!(ModelSpec::from_args(Some(Path::new("/m.gguf")), Some("o/r"), None).is_err());
    }

    #[test]
    fn explicit_path_resolves_without_the_hub() {
        let dir = std::env::temp_dir().join(format!("hoshino-hub-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("local.gguf");
        std::fs::write(&file, b"x").unwrap();
        let store = ModelStore::from_env().unwrap();
        let resolved = store.resolve(&ModelSpec::Path(file.clone())).unwrap();
        assert_eq!(resolved.path, file);
        assert_eq!(resolved.id, "local");
        assert!(resolved.repo.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repo_id_must_be_owner_name() {
        let store = ModelStore::from_env().unwrap();
        let err = store
            .resolve(&ModelSpec::Repo {
                repo: "no-owner".into(),
                file: "m.gguf".into(),
            })
            .unwrap_err();
        assert!(err.contains("owner/name"), "{err}");
    }
}
