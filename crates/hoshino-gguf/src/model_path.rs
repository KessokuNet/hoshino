use std::path::{Component, Path, PathBuf};

pub const DEFAULT_CACHE_DIR: &str = "/mnt/scratch/hf/hub";
pub const DEFAULT_REPO: &str = "unsloth/Qwen3.5-4B-GGUF";
pub const DEFAULT_FILE: &str = "Qwen3.5-4B-Q4_K_M.gguf";

pub fn cache_dir() -> PathBuf {
    std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CACHE_DIR))
}

fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub fn resolve_in_cache(
    cache: &Path,
    explicit: Option<&Path>,
    repo: Option<&str>,
    file: Option<&str>,
) -> Result<PathBuf, String> {
    let cache = std::fs::canonicalize(cache)
        .unwrap_or_else(|_| normalize(cache));

    let candidate = match (explicit, repo) {
        (Some(path), _) => {
            let path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                cache.join(path)
            };
            normalize(&path)
        }
        (None, Some(repo)) => {
            let file = file.unwrap_or(DEFAULT_FILE);
            cache_content_path(&cache, repo, file)?
        }
        (None, None) => cache.join("Qwen3.5-4B-GGUF").join(DEFAULT_FILE),
    };

    let candidate_resolved = std::fs::canonicalize(&candidate).unwrap_or(candidate.clone());
    if !candidate_resolved.starts_with(&cache) {
        return Err(format!(
            "model path {} is outside HF_HUB_CACHE {}",
            candidate_resolved.display(),
            cache.display()
        ));
    }
    if !candidate_resolved.is_file() {
        return Err(format!(
            "model file {} not found; fetch it into HF_HUB_CACHE with `hf download {} {}`",
            candidate_resolved.display(),
            repo.unwrap_or(DEFAULT_REPO),
            file.unwrap_or(DEFAULT_FILE)
        ));
    }
    Ok(candidate_resolved)
}

fn cache_content_path(cache: &Path, repo: &str, file: &str) -> Result<PathBuf, String> {
    let dir_name = format!("models--{}", repo.replace('/', "--"));
    let snapshots = cache.join(&dir_name).join("snapshots");
    let entries = std::fs::read_dir(&snapshots).map_err(|e| {
        format!(
            "no Hugging Face cache snapshots at {} ({e}); run `hf download {repo} {file}`",
            snapshots.display()
        )
    })?;
    let mut found: Option<PathBuf> = None;
    for entry in entries.flatten() {
        let candidate = entry.path().join(file);
        if candidate.is_file() {
            found = Some(candidate);
            break;
        }
    }
    found.ok_or_else(|| {
        format!(
            "{file} not present in {}/{}; run `hf download {repo} {file}`",
            cache.display(),
            dir_name
        )
    })
}

pub fn resolve_model_path(
    explicit: Option<&Path>,
    repo: Option<&str>,
    file: Option<&str>,
) -> Result<PathBuf, String> {
    resolve_in_cache(&cache_dir(), explicit, repo, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cache() -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "hoshino-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(p.join("Qwen3.5-4B-GGUF")).unwrap();
        std::fs::write(p.join("Qwen3.5-4B-GGUF").join(DEFAULT_FILE), b"x").unwrap();
        p
    }

    #[test]
    fn default_path_resolves() {
        let cache = temp_cache();
        let p = resolve_in_cache(&cache, None, None, None).unwrap();
        assert!(p.ends_with("Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn explicit_in_cache_path_resolves() {
        let cache = temp_cache();
        let explicit = cache.join("Qwen3.5-4B-GGUF").join(DEFAULT_FILE);
        let p = resolve_in_cache(&cache, Some(&explicit), None, None).unwrap();
        assert_eq!(p, std::fs::canonicalize(explicit).unwrap());
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn path_outside_cache_is_rejected() {
        let cache = temp_cache();
        let outside_dir = std::env::temp_dir().join(format!("hoshino-outside-{}", std::process::id()));
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside = outside_dir.join(DEFAULT_FILE);
        std::fs::write(&outside, b"x").unwrap();
        let err = resolve_in_cache(&cache, Some(&outside), None, None).unwrap_err();
        assert!(err.contains("outside HF_HUB_CACHE"));
        let _ = std::fs::remove_dir_all(&cache);
        let _ = std::fs::remove_dir_all(&outside_dir);
    }

    #[test]
    fn repo_file_resolves_from_snapshot() {
        let cache = temp_cache();
        let snap = cache
            .join("models--unsloth--Qwen3.5-4B-GGUF")
            .join("snapshots")
            .join("abc123");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join(DEFAULT_FILE), b"x").unwrap();
        let p = resolve_in_cache(&cache, None, Some(DEFAULT_REPO), Some(DEFAULT_FILE)).unwrap();
        assert!(p.ends_with(DEFAULT_FILE));
        let _ = std::fs::remove_dir_all(&cache);
    }
}
