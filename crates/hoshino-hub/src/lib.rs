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

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hf_hub::HFClientSync;
use hf_hub::cache::HFCacheInfo;

/// Repo and file hoshino serves by default.
pub const DEFAULT_REPO: &str = "unsloth/Qwen3.5-4B-GGUF";
pub const DEFAULT_FILE: &str = "Qwen3.5-4B-Q4_K_M.gguf";

/// How to pick the GGUF inside a repo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepoFile {
    /// Exact file name (`--file`, or the default model).
    Name(String),
    /// Quantization tag from `repo:QUANT` (the llama.cpp `-hf` shape).
    Quant(String),
    /// No file or quant given; accept a repo that ships one GGUF.
    Auto,
}

/// What the caller asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpec {
    /// An explicit GGUF path, used as-is.
    Path(PathBuf),
    /// A repo id (`owner/name`, or a bare name for the owner-less namespace)
    /// and how to pick the file inside it.
    Repo { repo: String, file: RepoFile },
}

impl ModelSpec {
    /// The default model (`DEFAULT_REPO` / `DEFAULT_FILE`).
    pub fn default_model() -> Self {
        Self::Repo {
            repo: DEFAULT_REPO.to_string(),
            file: RepoFile::Name(DEFAULT_FILE.to_string()),
        }
    }

    /// Build a spec from the CLI shape: `--model <path>` or
    /// `--repo <id>[:QUANT]` (`--file <name>` for an exact file), otherwise
    /// the default model.
    pub fn from_args(
        model: Option<&Path>,
        repo: Option<&str>,
        file: Option<&str>,
    ) -> Result<Self, String> {
        match (model, repo) {
            (Some(_), Some(_)) => Err("pass either --model or --repo, not both".into()),
            (Some(path), None) => Ok(Self::Path(path.to_path_buf())),
            (None, Some(repo)) => {
                let (repo_id, quant) = split_repo_quant(repo)?;
                let file = match (file, quant) {
                    (Some(_), Some(_)) => {
                        return Err("pass either --file or repo:QUANT, not both".into());
                    }
                    (Some(name), None) => RepoFile::Name(name.to_string()),
                    (None, Some(quant)) => RepoFile::Quant(quant.to_string()),
                    (None, None) => RepoFile::Auto,
                };
                Ok(Self::Repo {
                    repo: repo_id.to_string(),
                    file,
                })
            }
            (None, None) if file.is_some() => Err(
                "--file names a file inside a --repo; pass --model <path> for a local GGUF".into(),
            ),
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
            Self::Repo { repo, file } => match file {
                RepoFile::Name(name) => stem(name),
                RepoFile::Quant(_) | RepoFile::Auto => repo.clone(),
            },
        }
    }
}

/// Split `owner/name:QUANT` into the repo id and optional quant tag.
fn split_repo_quant(repo: &str) -> Result<(&str, Option<&str>), String> {
    match repo.rsplit_once(':') {
        Some((id, quant)) => {
            if id.is_empty() || quant.is_empty() {
                return Err(format!("repo id `{repo}` has an empty repo or quant part"));
            }
            Ok((id, Some(quant)))
        }
        None => Ok((repo, None)),
    }
}

fn is_gguf(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".gguf")
}

fn is_mmproj(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

/// Match a quant tag against a file name by whole `-`/`.`-separated segment,
/// so `Q4_K` does not swallow `Q4_K_M`.
fn quant_matches(file: &str, quant: &str) -> bool {
    let stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file)
        .to_ascii_lowercase();
    let q = quant.to_ascii_lowercase();
    stem.split(['-', '.']).any(|seg| seg == q) || stem.ends_with(&format!("-{q}"))
}

/// The id a file in `repo` is listed under: `owner/name:QUANT`, or the file
/// stem when the name carries no quantisation tag. The startup model uses this
/// so its id is the one a client reads from `/v1/models`; a second spelling
/// would make the same weights load twice.
pub fn model_id(repo: &str, file: &str) -> String {
    match model_name(file) {
        Some(name) => format!("{repo}:{}", name.tag),
        None => {
            // A name the listing would filter out (a shard, a projector) still
            // has to be addressable when it is the model on the command line.
            let stem = strip_gguf(file).unwrap_or(file);
            format!(
                "{repo}:{}",
                quant_tag(split_shard(stem).0).unwrap_or_else(|| stem.to_string())
            )
        }
    }
}

/// One GGUF the cache holds, ready to be served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedModel {
    /// Addressable id, `repo:TAG` like the `-hf owner/name:QUANT` shape, so a
    /// listed id can be typed straight back into `--repo`. Unique within a
    /// listing.
    pub id: String,
    /// Hub repo the file came from (`owner/name`), or `local` for a path.
    pub repo: String,
    /// File name inside the snapshot.
    pub file: String,
    pub path: PathBuf,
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
    /// access (and still honors `HF_HUB_OFFLINE`).
    pub fn from_env() -> Result<Self, String> {
        let offline = std::env::var("HOSHINO_OFFLINE").is_ok();
        Self::with_offline(offline)
    }

    /// Build the store with an explicit offline flag, as passed from the CLI.
    pub fn with_offline(offline: bool) -> Result<Self, String> {
        let client = HFClientSync::new().map_err(|e| format!("Hugging Face client: {e}"))?;
        let cache = hf_hub::resolve_cache_dir();
        let offline = offline || std::env::var("HF_HUB_OFFLINE").is_ok();
        Ok(Self {
            client,
            cache,
            offline,
        })
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    /// Every GGUF in the cache that can be served on its own, one entry per
    /// model, sorted by id. This is the list `serve` offers: a file
    /// `hf download` left behind appears here without hoshino being told about
    /// it.
    pub fn cached(&self) -> Vec<CachedModel> {
        self.cached_with(Vec::new())
    }

    /// [`cached`](Self::cached) plus `extra` entries for models that live
    /// outside the cache. An extra whose file the scan already lists is dropped,
    /// so the reading of the name that produces `repo:QUANT` ids wins.
    pub fn cached_with(&self, extra: Vec<CachedModel>) -> Vec<CachedModel> {
        let mut models = match self.client.scan_cache().send() {
            Ok(info) => cache_models(&info),
            Err(e) => {
                tracing::warn!(error = %e, "cannot scan the Hugging Face cache");
                Vec::new()
            }
        };
        let mut merged: Vec<CachedModel> = Vec::with_capacity(extra.len() + models.len());
        for model in extra {
            if !models.iter().any(|m| m.path == model.path) {
                merged.push(model);
            }
        }
        merged.append(&mut models);
        number_duplicates(&mut merged);
        merged.sort_by(|a, b| a.id.cmp(&b.id));
        merged
    }

    pub fn is_offline(&self) -> bool {
        self.offline
    }

    /// Resolve a spec to a local file, downloading it into the Hub cache when
    /// it is missing and the store is online.
    pub fn resolve(&self, spec: &ModelSpec) -> Result<ResolvedModel, String> {
        let (path, repo, id) = match spec {
            ModelSpec::Path(path) => {
                if !path.is_file() {
                    return Err(format!("model file {} not found", path.display()));
                }
                (path.clone(), None, spec.id())
            }
            ModelSpec::Repo { repo, file } => {
                let (owner, name) = hf_hub::split_id(repo);
                if owner.is_empty() {
                    return Err(format!(
                        "repo id `{repo}` is not `owner/name`; pass --repo owner/name"
                    ));
                }
                let filename = match file {
                    RepoFile::Name(name) => name.clone(),
                    RepoFile::Quant(quant) => self.pick_gguf(repo, owner, name, Some(quant))?,
                    RepoFile::Auto => self.pick_gguf(repo, owner, name, None)?,
                };
                tracing::info!(repo = %repo, file = %filename, offline = self.offline, "resolving model");
                let found = self
                    .client
                    .model(owner, name)
                    .download_file()
                    .filename(filename.clone())
                    .local_files_only(self.offline)
                    .send()
                    .map_err(|e| {
                        format!(
                            "cannot resolve {repo}/{filename} through HF_HUB_CACHE ({}): {e}",
                            self.cache.display()
                        )
                    })?;
                (found, Some(repo.clone()), stem(&filename))
            }
        };
        Ok(ResolvedModel { path, repo, id })
    }

    /// Choose the GGUF file in `repo`: by quant tag, or the only one when
    /// no tag is given. Network listing falls back to the local cache.
    fn pick_gguf(
        &self,
        repo: &str,
        owner: &str,
        name: &str,
        quant: Option<&str>,
    ) -> Result<String, String> {
        let files = self.repo_ggufs(repo, owner, name)?;
        let mut candidates: Vec<&String> = files.iter().filter(|f| !is_mmproj(f)).collect();
        if candidates.is_empty() {
            candidates = files.iter().collect();
        }
        if candidates.is_empty() {
            return Err(format!("no GGUF files in {repo}"));
        }
        let listing = || {
            candidates
                .iter()
                .map(|f| f.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        match quant {
            Some(q) => {
                let matched: Vec<&&String> =
                    candidates.iter().filter(|f| quant_matches(f, q)).collect();
                match matched.len() {
                    1 => Ok((*matched[0]).clone()),
                    0 => Err(format!(
                        "no GGUF in {repo} matches quant `{q}`; available: {}",
                        listing()
                    )),
                    _ => Err(format!(
                        "quant `{q}` matches several files in {repo}: {}; pass --file",
                        listing()
                    )),
                }
            }
            None => match candidates.as_slice() {
                [only] => Ok((*only).clone()),
                _ => Err(format!(
                    "{repo} ships several GGUF files; pass --repo {repo}:QUANT or --file; available: {}",
                    listing()
                )),
            },
        }
    }

    fn repo_ggufs(&self, repo: &str, owner: &str, name: &str) -> Result<Vec<String>, String> {
        if !self.offline {
            match self.client.model(owner, name).info().send() {
                Ok(info) => {
                    return Ok(info
                        .siblings
                        .unwrap_or_default()
                        .into_iter()
                        .map(|s| s.rfilename)
                        .filter(|f| is_gguf(f))
                        .collect());
                }
                Err(e) => {
                    let cached = self.cached_repo_ggufs(repo);
                    if cached.is_empty() {
                        return Err(format!("cannot list files in {repo}: {e}"));
                    }
                    return Ok(cached);
                }
            }
        }
        Ok(self.cached_repo_ggufs(repo))
    }

    fn cached_repo_ggufs(&self, repo: &str) -> Vec<String> {
        let Ok(info) = self.client.scan_cache().send() else {
            return Vec::new();
        };
        let mut files = Vec::new();
        for r in &info.repos {
            if r.repo_type != "model" || r.repo_id != repo {
                continue;
            }
            for rev in &r.revisions {
                for f in &rev.files {
                    if is_gguf(&f.file_name) && !files.contains(&f.file_name) {
                        files.push(f.file_name.clone());
                    }
                }
            }
        }
        files
    }
}

/// Companion files `hf download` leaves next to a model: vision projectors,
/// speculative-decoding drafters, quantiser matrices. None of them can be
/// served on its own, so they stay out of the model list.
///
/// Matched anywhere in the name and case-insensitively, because a drafter is as
/// often written `Qwen3.5-4B-DFlash-Q8_0` as `dflash-…`, and a file that lands
/// in the list by accident is worse than one that needs `--file`.
fn is_sidecar(stem: &str) -> bool {
    const KEYWORDS: [&str; 6] = ["mmproj", "mtp-", "dflash", "eagle3", "dspark", "imatrix"];
    let lower = stem.to_ascii_lowercase();
    KEYWORDS.iter().any(|k| lower.contains(k))
}

/// What a cache file name says about the model inside it.
struct ModelName<'a> {
    /// Stem with any `-00001-of-00002` shard suffix removed.
    prefix: &'a str,
    /// Quantisation read off the end of the name, uppercased; the prefix itself
    /// when the name carries no tag.
    tag: String,
}

/// Read a cache file name the way llama.cpp does, and return `None` for a file
/// that is not a servable model: a sidecar, or a shard past the first.
fn model_name(file: &str) -> Option<ModelName<'_>> {
    let stem = strip_gguf(file)?;
    if is_sidecar(stem) {
        return None;
    }
    let (prefix, shard) = split_shard(stem);
    if shard != 1 {
        return None;
    }
    let tag = quant_tag(prefix).unwrap_or_else(|| prefix.to_string());
    Some(ModelName { prefix, tag })
}

/// The name without its `.gguf` suffix, or `None` when it is not a GGUF.
fn strip_gguf(file: &str) -> Option<&str> {
    let cut = file.len().checked_sub(5)?;
    let name = file.get(..cut)?;
    file[cut..].eq_ignore_ascii_case(".gguf").then_some(name)
}

/// `-00001-of-00002` on the end of a stem: the prefix and the shard index. A
/// name without the suffix is shard one of one.
fn split_shard(stem: &str) -> (&str, u32) {
    const TAIL: usize = 15; // `-00001-of-00002`
    let bytes = stem.as_bytes();
    if bytes.len() > TAIL {
        let tail = &bytes[bytes.len() - TAIL..];
        let digits = |r: std::ops::Range<usize>| tail[r].iter().all(u8::is_ascii_digit);
        if tail[0] == b'-'
            && digits(1..6)
            && tail[6..10].eq_ignore_ascii_case(b"-of-")
            && digits(10..15)
        {
            let index = tail[1..6]
                .iter()
                .fold(0u32, |n, d| n * 10 + u32::from(d - b'0'));
            return (&stem[..stem.len() - TAIL], index);
        }
    }
    (stem, 1)
}

/// The trailing `-TAG` of a stem, uppercased: `Qwen3.5-4B-Q4_K_M` → `Q4_K_M`,
/// `Qwen3.5-0.8B.F32` → `F32`.
fn quant_tag(prefix: &str) -> Option<String> {
    let bytes = prefix.as_bytes();
    let mut start = bytes.len();
    while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
        start -= 1;
    }
    let separator = *bytes.get(start.checked_sub(1)?)?;
    if separator != b'-' && separator != b'.' || start == bytes.len() {
        return None;
    }
    Some(prefix[start..].to_ascii_uppercase())
}

/// GGUF files in a cache scan that can be served on their own, at their newest
/// revision, with ids assigned so that no two entries share one.
pub fn cache_models(info: &HFCacheInfo) -> Vec<CachedModel> {
    // Same file in two revisions: the newest blob wins.
    let mut latest: HashMap<(String, String), std::time::SystemTime> = HashMap::new();
    let mut models: Vec<(CachedModel, String)> = Vec::new();
    for repo in &info.repos {
        if repo.repo_type != "model" {
            continue;
        }
        for rev in &repo.revisions {
            for file in &rev.files {
                let Some(name) = model_name(&file.file_name) else {
                    continue;
                };
                let key = (repo.repo_id.clone(), file.file_name.clone());
                let modified = file.blob_last_modified;
                let newer = match latest.get(&key) {
                    Some(&seen) => modified > seen,
                    None => true,
                };
                if !newer {
                    continue;
                }
                latest.insert(key, modified);
                let model = CachedModel {
                    id: format!("{}:{}", repo.repo_id, name.tag),
                    repo: repo.repo_id.clone(),
                    file: file.file_name.clone(),
                    path: file.file_path.clone(),
                };
                match models
                    .iter_mut()
                    .find(|(m, _)| m.repo == model.repo && m.file == model.file)
                {
                    Some(slot) => *slot = (model, name.prefix.to_string()),
                    None => models.push((model, name.prefix.to_string())),
                }
            }
        }
    }
    let mut models: Vec<CachedModel> = qualify_colliding_tags(models);
    number_duplicates(&mut models);
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models
}

/// Two files of one repo can share a quant tag (`instruct-Q4_K_M` next to
/// `base-Q4_K_M`); those are named by their whole prefix instead, which carries
/// the only part that tells them apart.
fn qualify_colliding_tags(models: Vec<(CachedModel, String)>) -> Vec<CachedModel> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (m, _) in &models {
        *counts.entry(m.id.clone()).or_default() += 1;
    }
    models
        .into_iter()
        .map(|(mut model, prefix)| {
            if counts[&model.id] > 1 {
                model.id = format!("{}:{}", model.repo, prefix);
            }
            model
        })
        .collect()
}

/// Last resort for ids that collide anyway (two files of one repo whose
/// prefixes match too): number them in listing order.
fn number_duplicates(models: &mut [CachedModel]) {
    let mut seen: HashMap<String, usize> = HashMap::new();
    for model in models {
        let n = seen.entry(model.id.clone()).or_default();
        *n += 1;
        if *n > 1 {
            model.id = format!("{}#{}", model.id, n);
        }
    }
}

fn stem(file: &str) -> String {
    Path::new(file)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| file.to_string())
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
        assert_eq!(
            spec,
            ModelSpec::Repo {
                repo: "owner/repo".into(),
                file: RepoFile::Name("m.gguf".into()),
            }
        );

        let spec = ModelSpec::from_args(None, Some("owner/repo:Q4_K_M"), None).unwrap();
        assert_eq!(
            spec,
            ModelSpec::Repo {
                repo: "owner/repo".into(),
                file: RepoFile::Quant("Q4_K_M".into()),
            }
        );
        assert!(ModelSpec::from_args(None, Some("owner/repo:Q4_K_M"), Some("m.gguf")).is_err());
        assert!(ModelSpec::from_args(None, Some("owner/repo:"), None).is_err());

        let spec = ModelSpec::from_args(Some(Path::new("/models/x.gguf")), None, None).unwrap();
        assert_eq!(spec.id(), "x");

        assert!(ModelSpec::from_args(Some(Path::new("/m.gguf")), Some("o/r"), None).is_err());

        // A bare --file must not fall back to the default model.
        assert!(ModelSpec::from_args(None, None, Some("m.gguf")).is_err());
        assert!(ModelSpec::from_args(None, None, Some("/models/m.gguf")).is_err());
    }

    #[test]
    fn quant_tag_matches_whole_segment() {
        let file = "NVIDIA-Nemotron-Dory2.0-4B-Q4_K_M.gguf";
        assert!(quant_matches(file, "Q4_K_M"));
        assert!(quant_matches(file, "q4_k_m"));
        assert!(!quant_matches(file, "Q4_K"));
        assert!(quant_matches("model-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"));
        assert!(!quant_matches(file, "Q8_0"));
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
    fn cached_models_come_from_the_scan() {
        use hf_hub::cache::{CachedFileInfo, CachedRepoInfo, CachedRevisionInfo};
        use std::time::{Duration, UNIX_EPOCH};

        let file = |repo: &str, name: &str| CachedFileInfo {
            file_name: name.to_string(),
            file_path: PathBuf::from(format!("/cache/{repo}/snapshots/rev/{name}")),
            blob_path: PathBuf::from(format!("/cache/{repo}/blobs/{name}")),
            size_on_disk: 1,
            blob_last_accessed: UNIX_EPOCH,
            blob_last_modified: UNIX_EPOCH + Duration::from_secs(1),
        };
        let repo = |id: &str, files: Vec<CachedFileInfo>| CachedRepoInfo {
            repo_id: id.to_string(),
            repo_type: "model",
            repo_path: PathBuf::from(format!("/cache/{id}")),
            revisions: vec![CachedRevisionInfo {
                commit_hash: "rev".into(),
                snapshot_path: PathBuf::from(format!("/cache/{id}/snapshots/rev")),
                size_on_disk: 1,
                files,
                refs: vec![],
                last_modified: UNIX_EPOCH,
            }],
            nb_files: 1,
            size_on_disk: 1,
            last_accessed: UNIX_EPOCH,
            last_modified: UNIX_EPOCH,
        };
        let info = HFCacheInfo {
            cache_dir: PathBuf::from("/cache"),
            repos: vec![
                repo(
                    "a/one",
                    vec![
                        file("a/one", "Model-Q4_K_M.gguf"),
                        file("a/one", "mmproj-Q8_0.gguf"),
                        file("a/one", "README.md"),
                    ],
                ),
                repo("b/two", vec![file("b/two", "Model-Q4_K_M.gguf")]),
            ],
            size_on_disk: 1,
            warnings: vec![],
        };
        let models = cache_models(&info);
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        // The `mmproj` projector is a sidecar, so only the two real models list,
        // each under `repo:TAG` even though the two files share a name.
        assert_eq!(ids, ["a/one:Q4_K_M", "b/two:Q4_K_M"]);
    }

    #[test]
    fn sidecars_and_late_shards_stay_out_of_the_list() {
        use hf_hub::cache::{CachedFileInfo, CachedRepoInfo, CachedRevisionInfo};
        use std::time::{Duration, UNIX_EPOCH};

        let file = |name: &str| CachedFileInfo {
            file_name: name.to_string(),
            file_path: PathBuf::from(format!("/cache/r/snapshots/rev/{name}")),
            blob_path: PathBuf::from(format!("/cache/r/blobs/{name}")),
            size_on_disk: 1,
            blob_last_accessed: UNIX_EPOCH,
            blob_last_modified: UNIX_EPOCH + Duration::from_secs(1),
        };
        let names = [
            "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
            "Qwen3.5-4B-DFlash-Q8_0.gguf",
            "Qwen4-35B-A3B-DFlash2-EQ4.gguf",
            "Qwen4-35B-A3B-MTP-Q8_0.gguf",
            "mmproj-BF16.gguf",
            "Qwen3.5-4B.imatrix.gguf",
        ];
        let info = HFCacheInfo {
            cache_dir: PathBuf::from("/cache"),
            repos: vec![CachedRepoInfo {
                repo_id: "owner/repo".to_string(),
                repo_type: "model",
                repo_path: PathBuf::from("/cache/owner/repo"),
                revisions: vec![CachedRevisionInfo {
                    commit_hash: "rev".into(),
                    snapshot_path: PathBuf::from("/cache/owner/repo/snapshots/rev"),
                    size_on_disk: 1,
                    files: names.iter().map(|n| file(n)).collect(),
                    refs: vec![],
                    last_modified: UNIX_EPOCH,
                }],
                nb_files: names.len(),
                size_on_disk: 1,
                last_accessed: UNIX_EPOCH,
                last_modified: UNIX_EPOCH,
            }],
            size_on_disk: 1,
            warnings: vec![],
        };
        let models = cache_models(&info);
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["owner/repo:IQ1_S"]);
        // The listed shard is the first one, which is the file a loader opens.
        assert_eq!(models[0].file, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf");
    }

    #[test]
    fn a_file_without_a_quant_tag_lists_under_its_name() {
        let name = model_name("plain.gguf").unwrap();
        assert_eq!(name.prefix, "plain");
        assert_eq!(name.tag, "plain");
        let name = model_name("Owner-Model-BF16.gguf").unwrap();
        assert_eq!(name.tag, "BF16");
        assert!(model_name("notes.txt").is_none());
    }

    #[test]
    fn repo_id_must_be_owner_name() {
        let store = ModelStore::from_env().unwrap();
        let err = store
            .resolve(&ModelSpec::Repo {
                repo: "no-owner".into(),
                file: RepoFile::Name("m.gguf".into()),
            })
            .unwrap_err();
        assert!(err.contains("owner/name"), "{err}");
    }
}
