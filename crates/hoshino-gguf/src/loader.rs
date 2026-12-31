use gguf_rs::get_gguf_container_array_size;
use hoshino_num::ggml as ggml_kind;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const TOKENIZER_ARRAY_BOUND: u64 = 1_000_000;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub kind: u32,
    pub shape: Vec<u64>,
    /// Offset in the model's concatenated data section, so a tensor read never
    /// has to know which shard holds it.
    pub offset: u64,
    pub size: u64,
}

/// One file of the model. A split GGUF puts a fraction of the tensors in each
/// shard, and a tensor's own offset is relative to its shard's data section;
/// `section_start` is where that section begins once the shards are laid end to
/// end, which is the space [`TensorInfo::offset`] and [`GgufFile::read_at`]
/// work in.
///
/// `map` is the whole file, mapped once. Pages the caller never reads are never
/// faulted in, which is the difference between a 32 GB expert group and the
/// handful of slices one token actually touches.
struct Shard {
    path: PathBuf,
    data_offset: u64,
    data_len: u64,
    section_start: u64,
    map: Arc<memmap2::Mmap>,
    file: Arc<std::os::unix::io::OwnedFd>,
}

pub struct GgufFile {
    /// The shard the caller named, for messages; not necessarily shard 0.
    pub path: PathBuf,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    shards: Vec<Shard>,
}

pub fn open_gguf(path: &Path) -> Result<GgufFile, String> {
    let first = parse(path)?;
    let count = metadata_u64(&first.metadata, "split.count")
        .unwrap_or(1)
        .max(1);
    let number = metadata_u64(&first.metadata, "split.no").unwrap_or(0);
    if count > 1 && !first.metadata.contains_key("split.no") {
        return Err(format!(
            "{} declares split.count {count} but not split.no",
            path.display()
        ));
    }
    // A Magnitude package publishes the second component under a different
    // name (the n-gram table), and names the weight file as shard 1 of 2
    // anyway. A sibling that is not on disk is absent, not a corrupt split;
    // a name that is not `<stem>-NNNNN-of-MMMMM` is one file.
    let mut paths = match shard_paths(path, count, number) {
        Ok(paths) => paths,
        Err(_) => vec![path.to_path_buf()],
    };
    // Magnitude stores the n-gram table beside the weight directory, named
    // `<stem>-ngram-*.gguf`, and numbers the weight file as shard 1 of 2.
    if paths.iter().any(|p| !p.exists())
        && let Some(table) = ngram_sibling(path)
    {
        paths.push(table);
    }

    let mut shards = Vec::with_capacity(count as usize);
    let mut tensors = Vec::new();
    let mut section_start = 0u64;
    // Metadata is duplicated in every shard; the order of the shard files, not
    // the order they were named in, decides which one leads.
    let mut model = None;
    for shard_path in &paths {
        if !shard_path.exists() {
            if shard_path == path {
                return Err(format!("{} does not exist", path.display()));
            }
            continue;
        }
        let container = parse(shard_path)?;
        let data_len = container.data_len;
        for t in &container.tensors {
            tensors.push(TensorInfo {
                name: t.name.clone(),
                kind: t.kind,
                shape: t.shape.clone(),
                offset: section_start + t.offset,
                size: t.size,
            });
        }
        let shard_map = map_file(shard_path)?;
        shards.push(Shard {
            path: shard_path.clone(),
            data_offset: container.data_offset,
            data_len,
            section_start,
            map: shard_map.map,
            file: shard_map.file,
        });
        section_start += data_len;
        if model.is_none() {
            model = Some(container);
        }
    }
    let model = model.expect("a GGUF has at least one shard");
    let mut file = GgufFile {
        path: path.to_path_buf(),
        metadata: model.metadata,
        tensors,
        shards,
    };
    for extra in extra_paths() {
        file.extend(&extra)?;
    }
    Ok(file)
}

/// Companion files named by `HOSHINO_EXTRA_GGUF` (colon-separated).
///
/// A main quant can omit the per-layer embeddings, which a vendor then ships
/// as a separate GGUF whose shard numbering does not relate to the main file;
/// the two are paired by hand, not by the split naming.
fn extra_paths() -> Vec<PathBuf> {
    std::env::var("HOSHINO_EXTRA_GGUF")
        .map(|v| {
            v.split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

impl GgufFile {
    /// Add the tensors of another GGUF with the same architecture.
    ///
    /// Tensors already present win, so a companion file only fills gaps. The
    /// added file is mapped and appended as one more shard, which keeps every
    /// tensor offset meaningful for the mapper.
    pub fn extend(&mut self, path: &Path) -> Result<(), String> {
        let container = parse(path)?;
        let section_start = self
            .shards
            .last()
            .map(|s| s.section_start + s.data_len)
            .unwrap_or(0);
        let data_len = container.data_len;
        let mut added = 0usize;
        for t in &container.tensors {
            if self.tensors.iter().any(|e| e.name == t.name) {
                continue;
            }
            added += 1;
            self.tensors.push(TensorInfo {
                name: t.name.clone(),
                kind: t.kind,
                shape: t.shape.clone(),
                offset: section_start + t.offset,
                size: t.size,
            });
        }
        let shard_map = map_file(path)?;
        self.shards.push(Shard {
            path: path.to_path_buf(),
            data_offset: container.data_offset,
            data_len,
            section_start,
            map: shard_map.map,
            file: shard_map.file,
        });
        let _ = added;
        Ok(())
    }
}

/// Packed byte count for a tensor, computed from the format table in
/// `hoshino_num` rather than from `gguf-rs`.
///
/// `gguf-rs` derives a block size from the type id alone (`kind < 2` is 1,
/// `kind < 10` is 32, everything else 256), which is wrong for every scalar
/// kind past Q8_0 and for the TernaryNet formats. An I32 tensor of 248320
/// entries comes back as 970 entries' worth of bytes, so a reader gets a
/// silently truncated tensor instead of an error.
fn tensor_bytes(kind: u32, shape: &[u64]) -> Option<u64> {
    let mut elems: u64 = 1;
    for d in shape {
        elems = elems.checked_mul(*d)?;
    }
    let unit = hoshino_num::block_bytes(kind)? as u64;
    match hoshino_num::elems_per_block(kind) {
        Some(per) => {
            let per = per as u64;
            if !elems.is_multiple_of(per) {
                return None;
            }
            Some(elems / per * unit)
        }
        None => elems.checked_mul(unit),
    }
}

/// The parsed header of one shard.
struct Container {
    metadata: BTreeMap<String, Value>,
    tensors: Vec<TensorInfo>,
    data_offset: u64,
    data_len: u64,
}

fn parse(path: &Path) -> Result<Container, String> {
    let mut container =
        get_gguf_container_array_size(&path.to_string_lossy(), TOKENIZER_ARRAY_BOUND)
            .map_err(|e| format!("failed to open GGUF {}: {e}", path.display()))?;
    let model = container
        .decode()
        .map_err(|e| format!("failed to decode GGUF {}: {e}", path.display()))?;
    let data_offset = model.data_offset();
    let file_len = std::fs::metadata(path)
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    if file_len < data_offset {
        return Err(format!(
            "{} ends inside its header ({file_len} < {data_offset})",
            path.display()
        ));
    }
    Ok(Container {
        metadata: model.metadata().clone(),
        tensors: model
            .tensors()
            .iter()
            .map(|t| TensorInfo {
                name: t.name.clone(),
                kind: t.kind,
                shape: t.shape.clone(),
                offset: t.offset,
                size: tensor_bytes(t.kind, &t.shape).unwrap_or(t.size),
            })
            .collect(),
        data_offset,
        data_len: file_len - data_offset,
    })
}

/// Every shard's path, given one of them. Split files are named
/// `<stem>-NNNNN-of-MMMMM.gguf`; the stem, the digit width and the directory
/// all come from the file the caller named, so shard 0 need not be the one
/// passed in.
fn shard_paths(path: &Path, count: u64, number: u64) -> Result<Vec<PathBuf>, String> {
    if count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{} is not a file name", path.display()))?;
    let (stem, index, width) = split_name(name).ok_or_else(|| {
        format!(
            "{} is one of {count} shards, which GGUF names <stem>-NNNNN-of-MMMMM.gguf",
            path.display()
        )
    })?;
    if index != number + 1 {
        return Err(format!(
            "{} carries split.no {number} (0-based) but is named shard {index}",
            path.display()
        ));
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    Ok((0..count)
        .map(|n| {
            let digits = format!("{:0width$}", n + 1);
            dir.join(format!("{stem}-{digits}-of-{:0width$}.gguf", count))
        })
        .collect())
}

/// `("prefix", file number, digit width)` for `prefix-00002-of-00003.gguf`.
/// The file number is the 1-based one in the name, one more than `split.no`.
fn split_name(name: &str) -> Option<(&str, u64, usize)> {
    let stem = name.strip_suffix(".gguf")?;
    let of = stem.rfind("-of-")?;
    let (head, tail) = stem.split_at(of);
    let total = &tail[4..];
    if total.is_empty() || !total.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let dash = head.rfind('-')?;
    let index = &head[dash + 1..];
    if index.len() != total.len() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((&head[..dash], index.parse().ok()?, index.len()))
}

pub fn metadata_str<'a>(metadata: &'a BTreeMap<String, Value>, key: &str) -> Option<&'a str> {
    metadata.get(key).and_then(Value::as_str)
}

/// `ngram/<stem>-ngram-*.gguf` beside a Magnitude weight shard, either as a
/// child of the snapshot directory or one level up (a weights subdirectory).
fn ngram_sibling(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let stem = name.split("-00001-of-").next()?;
    let parent = path.parent()?;
    let mut dirs = vec![parent.join("ngram")];
    if let Some(up) = parent.parent() {
        dirs.push(up.join("ngram"));
    }
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut any = None;
        for entry in entries.flatten() {
            let n = entry.file_name();
            let Some(n) = n.to_str() else { continue };
            if !n.ends_with(".gguf") || !n.contains("-ngram-") {
                continue;
            }
            if n.starts_with(&format!("{stem}-ngram-")) {
                return Some(entry.path());
            }
            any = Some(entry.path());
        }
        if any.is_some() {
            return any;
        }
    }
    None
}

pub fn metadata_u64(metadata: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    metadata.get(key).and_then(|v| {
        v.as_u64().or_else(|| {
            // GGUF uint16 comes back as a JSON number that serde may store as
            // a signed integer. split.count and split.no are that width.
            v.as_i64().and_then(|i| u64::try_from(i).ok())
        })
    })
}

/// A `float32` metadata value, widened from the JSON number serde kept.
pub fn metadata_f32(metadata: &BTreeMap<String, Value>, key: &str) -> Option<f32> {
    metadata.get(key).and_then(|v| v.as_f64()).map(|f| f as f32)
}

/// An integer array such as `attention.head_count`, one value per layer.
pub fn metadata_u32_array(metadata: &BTreeMap<String, Value>, key: &str) -> Option<Vec<u32>> {
    let items = metadata.get(key)?.as_array()?;
    items
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .or_else(|| v.as_i64().and_then(|n| u32::try_from(n).ok()))
        })
        .collect()
}

/// A `bool` array. `attention.sliding_window_pattern` is one entry per layer.
pub fn metadata_bool_array(metadata: &BTreeMap<String, Value>, key: &str) -> Option<Vec<bool>> {
    let items = metadata.get(key)?.as_array()?;
    items.iter().map(Value::as_bool).collect()
}

impl GgufFile {
    /// The `tokenizer.ggml.tokens` array: the model's vocabulary, in id order.
    pub fn vocab(&self) -> Result<Vec<String>, String> {
        array_strings(&self.metadata, "tokenizer.ggml.tokens")
    }

    /// The `tokenizer.ggml.merges` array, in rank order.
    pub fn merges(&self) -> Result<Vec<String>, String> {
        array_strings(&self.metadata, "tokenizer.ggml.merges")
    }

    /// The `tokenizer.chat_template` jinja source, when the GGUF carries one.
    pub fn chat_template(&self) -> Option<&str> {
        metadata_str(&self.metadata, "tokenizer.chat_template")
    }

    /// The `tokenizer.ggml.model` family: `gpt2`, `llama`, `gemma4`, ...
    pub fn tokenizer_model(&self) -> Option<&str> {
        metadata_str(&self.metadata, "tokenizer.ggml.model")
    }

    /// The `tokenizer.ggml.token_type` array (GGUF `llama_token_type`):
    /// 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte.
    pub fn token_types(&self) -> Result<Vec<u32>, String> {
        metadata_u32_array(&self.metadata, "tokenizer.ggml.token_type").ok_or_else(|| {
            "tokenizer array tokenizer.ggml.token_type is missing or incomplete".to_string()
        })
    }

    /// End-of-sequence token id (`tokenizer.ggml.eos_token_id`).
    pub fn eos_id(&self) -> Option<u32> {
        metadata_u64(&self.metadata, "tokenizer.ggml.eos_token_id").map(|v| v as u32)
    }

    /// Beginning-of-sequence token id (`tokenizer.ggml.bos_token_id`).
    pub fn bos_id(&self) -> Option<u32> {
        metadata_u64(&self.metadata, "tokenizer.ggml.bos_token_id").map(|v| v as u32)
    }
}

/// A `tokenizer.ggml.*` array of strings; fails when it is missing (gguf-rs
/// truncates arrays by default, so a short array must not be read as complete).
fn array_strings(metadata: &BTreeMap<String, Value>, key: &str) -> Result<Vec<String>, String> {
    let arr = metadata
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("tokenizer array {key} is missing or incomplete"))?;
    arr.iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("tokenizer array {key} contains a non-string entry"))
}

pub fn validate_qwen35_q4_k_m(file: &GgufFile) -> Result<(), String> {
    let family = metadata_str(&file.metadata, "general.architecture")
        .ok_or("GGUF is missing general.architecture")?;
    if family != "qwen35" {
        return Err(format!(
            "unsupported model architecture '{family}', expected qwen35"
        ));
    }
    let file_type = metadata_u64(&file.metadata, "general.file_type")
        .ok_or("GGUF is missing general.file_type")?;
    let folded = file.metadata.contains_key("prism.hadamard.version");
    let q2 = file
        .tensors
        .iter()
        .any(|t| t.kind == ggml_kind::Q2_0 || t.kind == ggml_kind::PQ2_0);
    // Q4_K_M stays the checked path. Q2_0 / PQ2_0 (and a folded basis, which
    // those files carry) are the other weights this arch runs.
    if file_type != 15 && !q2 && !folded {
        return Err(format!(
            "unsupported quantization file_type {file_type}, expected 15 (Q4_K_M)"
        ));
    }
    for tensor in &file.tensors {
        if !matches!(
            tensor.kind,
            ggml_kind::F32
                | ggml_kind::F16
                | ggml_kind::Q8_0
                | ggml_kind::Q2_0
                | ggml_kind::PQ2_0
                | ggml_kind::Q4_K
                | ggml_kind::Q5_K
                | ggml_kind::Q6_K
        ) {
            return Err(format!(
                "tensor {} uses unsupported GGML type {}",
                tensor.name, tensor.kind
            ));
        }
    }
    Ok(())
}

impl TensorInfo {
    /// Packed bytes per block (or per element for scalar kinds), from hoshino-num.
    pub fn block_bytes(&self) -> Option<usize> {
        hoshino_num::block_bytes(self.kind)
    }
}

impl GgufFile {
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self
            .tensor(name)
            .ok_or_else(|| format!("tensor {name} not found"))?;
        self.read_tensor_bytes_at(info)
    }

    pub fn read_tensor_bytes_at(&self, info: &TensorInfo) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; info.size as usize];
        self.read_at(info.offset, &mut out)?;
        Ok(out)
    }

    /// Pin a tensor's file pages with `mlock2(MLOCK_ONFAULT)`.
    ///
    /// The shard keeps the mapping, so the lock outlives this call. A tensor
    /// that has already been read in full charges every page against
    /// `RLIMIT_MEMLOCK`; callers that copy a large weight out should not use
    /// this on it.
    pub fn lock_tensor(&self, name: &str) -> Result<(), String> {
        let info = self
            .tensor(name)
            .ok_or_else(|| format!("tensor {name} not found"))?;
        let mapped = self.map_at(info.offset, info.size)?;
        mapped
            .lock_onfault(0, mapped.len())
            .map_err(|e| format!("lock of {name} failed: {e}"))
    }

    /// Fill `out` from the model's data section at `offset`, across shard
    /// boundaries. Offsets are the ones in [`TensorInfo`], which already account
    /// for the shard a tensor lives in.
    pub fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let mut done = 0usize;
        let end = offset + out.len() as u64;
        for shard in &self.shards {
            let lo = shard.section_start;
            let hi = lo + shard.data_len;
            if end <= lo || offset >= hi {
                continue;
            }
            let from = offset.max(lo) - lo;
            let take = (hi - offset.max(lo)).min((out.len() - done) as u64) as usize;
            copy_mapped(shard, shard.data_offset + from, &mut out[done..done + take])?;
            done += take;
        }
        if done != out.len() {
            return Err(format!(
                "read of {} bytes at {offset} runs past the model",
                out.len()
            ));
        }
        Ok(())
    }

    /// A window of the model's data section that stays mapped, so a caller that
    /// reads the same tensor many times (a routed-expert group, one slice per
    /// token) pays the fault once instead of copying the bytes out each time.
    /// The window is one shard: a tensor never straddles two, because each
    /// shard's data section is its own file.
    pub fn map_at(&self, offset: u64, len: u64) -> Result<Mapped, String> {
        let shard = self.shards.iter().find(|s| {
            let lo = s.section_start;
            let hi = lo + s.data_len;
            offset >= lo && offset + len <= hi
        });
        let Some(shard) = shard else {
            return Err(format!(
                "a window of {len} bytes at {offset} does not fit in one shard"
            ));
        };
        let start = (shard.data_offset + (offset - shard.section_start)) as usize;
        let end = start + len as usize;
        if end > shard.map.len() {
            return Err(format!(
                "{} is {} bytes, short of the window ending at {end}",
                shard.path.display(),
                shard.map.len()
            ));
        }
        Ok(Mapped {
            map: shard.map.clone(),
            file: shard.file.clone(),
            start,
            len: len as usize,
        })
    }

    /// Data-section length of the whole model, all shards together.
    pub fn data_len(&self) -> u64 {
        self.shards.iter().map(|s| s.data_len).sum()
    }
}

/// The whole file, mapped once and shared by every window taken out of it.
struct ShardMap {
    map: Arc<memmap2::Mmap>,
    file: std::sync::Arc<std::os::unix::io::OwnedFd>,
}

fn map_file(path: &Path) -> Result<ShardMap, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    // The file is opened read-only, so the map cannot be written through.
    let map =
        unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("map {}: {e}", path.display()))?;
    Ok(ShardMap {
        map: Arc::new(map),
        file: Arc::new(file.into()),
    })
}

fn copy_mapped(shard: &Shard, offset: u64, out: &mut [u8]) -> Result<(), String> {
    let start = offset as usize;
    let end = start + out.len();
    let Some(src) = shard.map.get(start..end) else {
        return Err(format!(
            "{} is {} bytes, short of a read ending at {end}",
            shard.path.display(),
            shard.map.len()
        ));
    };
    out.copy_from_slice(src);
    Ok(())
}

/// A slice of one mapped shard. Holds its own reference to the map, so it
/// outlives the [`GgufFile`] it was taken from.
pub struct Mapped {
    map: Arc<memmap2::Mmap>,
    file: Arc<std::os::unix::io::OwnedFd>,
    start: usize,
    len: usize,
}

impl Mapped {
    pub fn as_slice(&self) -> &[u8] {
        &self.map[self.start..self.start + self.len]
    }

    /// Ask the kernel to fault `[offset, offset + len)` of this window in.
    ///
    /// A routed expert is a few megabytes inside a tensor of hundreds, and the
    /// first read of a cold one waits on the fault. Advising the window the
    /// router already named lets that I/O overlap the upload of the expert
    /// read first. The range is the window's own bytes: advising past it would
    /// pull in the neighbouring tensor.
    /// Fault in `[offset, offset + len)` now, blocking until the pages are
    /// resident. WILLNEED only starts readahead; the first touch of a cold
    /// expert still faults synchronously inside `to_vec()`. `readahead(2)`
    /// waits for the I/O to land, so the copy that follows reads RAM.
    pub fn readahead(&self, offset: usize, len: usize) -> std::io::Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        #[cfg(target_os = "linux")]
        {
            let file = self.file.as_raw_fd();
            let start = (self.start + offset) as libc::off_t;
            let count = len as libc::off_t;
            loop {
                if count <= 0 {
                    break;
                }
                let n = unsafe { libc::readahead(file, start, count as usize) };
                if n == 0 {
                    break;
                }
                if n < 0 {
                    let e = std::io::Error::last_os_error();
                    if e.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(e);
                }
                break;
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.willneed(offset, len)
        }
    }

    pub fn willneed(&self, offset: usize, len: usize) -> std::io::Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        #[cfg(unix)]
        {
            self.map
                .advise_range(memmap2::Advice::WillNeed, self.start + offset, len)
        }
        #[cfg(not(unix))]
        {
            Ok(())
        }
    }

    /// Lock `[offset, offset + len)` so a page, once faulted, stays resident.
    ///
    /// `mlock2` takes `MLOCK_ONFAULT`. `MCL_ONFAULT` is the `mlockall` flag,
    /// and the kernel returns `EINVAL` if that value is passed here. The
    /// charge is taken at the fault, which is why a routed expert can be
    /// pinned without first faulting the whole group. A range past this
    /// window is refused before the call.
    pub fn lock_onfault(&self, offset: usize, len: usize) -> std::io::Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        #[cfg(target_os = "linux")]
        {
            // Linux's MLOCK_ONFAULT, the mlock2 flag. Not MCL_ONFAULT (4).
            const MLOCK_ONFAULT: i32 = 1;
            let ptr = unsafe { self.map.as_ptr().add(self.start + offset) };
            let rc = unsafe { mlock2(ptr, len, MLOCK_ONFAULT) };
            if rc != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (offset, len);
            Ok(())
        }
    }

    /// Drop a lock taken by [`Self::lock_onfault`].
    pub fn unlock(&self, offset: usize, len: usize) -> std::io::Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe { self.map.as_ptr().add(self.start + offset) };
            let rc = unsafe { munlock(ptr, len) };
            if rc != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (offset, len);
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mlock2(addr: *const u8, len: usize, flags: i32) -> i32;
    fn munlock(addr: *const u8, len: usize) -> i32;
}

impl std::ops::Deref for Mapped {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_names_parse_any_digit_width() {
        assert_eq!(
            split_name("T-Qwen4-8.9GB-00002-of-00003.gguf"),
            Some(("T-Qwen4-8.9GB", 2, 5))
        );
        assert_eq!(split_name("m-1-of-2.gguf"), Some(("m", 1, 1)));
        assert_eq!(split_name("m-0001-of-0002.gguf"), Some(("m", 1, 4)));
    }

    #[test]
    fn names_without_a_shard_index_are_not_split_names() {
        // The stem itself may contain `-of-`; only a trailing numeric pair counts.
        assert_eq!(split_name("out-of-file.gguf"), None);
        assert_eq!(split_name("model.gguf"), None);
        assert_eq!(split_name("m-1-of-x.gguf"), None);
        // Index and total must be written the same width.
        assert_eq!(split_name("m-001-of-00002.gguf"), None);
    }

    #[test]
    fn shard_paths_are_derived_from_any_named_shard() {
        // `split.no` counts from zero, the file name from one.
        let paths = shard_paths(Path::new("/m/m-00002-of-00002.gguf"), 2, 1).expect("split");
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/m/m-00001-of-00002.gguf"),
                PathBuf::from("/m/m-00002-of-00002.gguf"),
            ]
        );
        assert_eq!(
            shard_paths(Path::new("solo.gguf"), 1, 0).expect("single"),
            vec![PathBuf::from("solo.gguf")]
        );
    }

    #[test]
    fn a_shard_named_with_the_wrong_index_is_refused() {
        let err = shard_paths(Path::new("/m/m-00001-of-00002.gguf"), 2, 1).unwrap_err();
        assert!(err.contains("split.no 1"), "{err}");
    }

    #[test]
    fn willneed_covers_the_window_and_refuses_past_it() {
        let path = std::env::temp_dir().join(format!("hoshino-willneed-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; 8192]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // The file is opened read-only, so the map cannot be written through.
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let window = Mapped {
            map: Arc::new(map),
            file: Arc::new(file.try_clone().unwrap().into()),
            start: 100,
            len: 4000,
        };
        window.willneed(0, 4000).expect("the whole window");
        window
            .willneed(3900, 100)
            .expect("a subrange of the window");
        assert!(
            window.willneed(3900, 101).is_err(),
            "one byte past the window"
        );
        assert!(
            window.willneed(usize::MAX, 1).is_err(),
            "offset that overflows"
        );
        drop(window);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn lock_onfault_covers_the_window_and_refuses_past_it() {
        let path = std::env::temp_dir().join(format!("hoshino-lock-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; 8192]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let window = Mapped {
            map: Arc::new(map),
            file: Arc::new(file.try_clone().unwrap().into()),
            start: 0,
            len: 4096,
        };
        window.lock_onfault(0, 4096).expect("the whole window");
        window.unlock(0, 4096).expect("the lock drops");
        assert!(
            window.lock_onfault(4000, 97).is_err(),
            "one byte past the window"
        );
        assert!(
            window.lock_onfault(usize::MAX, 1).is_err(),
            "offset that overflows"
        );
        drop(window);
        drop(file);
        std::fs::remove_file(&path).ok();
    }
}
