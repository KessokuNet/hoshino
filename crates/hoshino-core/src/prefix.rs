//! Prefix cache for hybrid decode: full-attention KV plus the recurrent state
//! a KV-only snapshot cannot rebuild.
//!
//! A hit is a 256-token grid boundary. The key is blake3 over the model stamp
//! (file name, length, tensor table, arch dims) and the exact token-id prefix,
//! so a chat template is part of the key when the caller already rendered it.
//! The value is every layer's KV up to that boundary, every linear layer's
//! DeltaNet state and conv ring, and the greedy token the boundary predicted.
//! Recurrent bytes stay f32. Quantizing them drifts the next step off the cold
//! trajectory. KV may be f32 or PQ2_0M.
//!
//! f32 restore writes the captured device bytes back. PQ2_0M restore is the
//! codec round-trip: lossy, and not a promise of the same greedy tokens.
//! `--prefix-kv f32` selects the exact payload. The default is `pq2_0m`.
//!
//! Set `--prefix-cache` to a directory to turn the cache on. The store
//! creates it mode 0700 and writes files mode 0600, via a temp name and rename.
//! Unset, a prefill starts from scratch. qwen35 stores whatever `--prefix-kv`
//! names. qwen4exp always stores f32: the pq2_0m round trip is not checked
//! against that attention layout.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::SystemTime;

use hoshino_gguf::loader::GgufFile;
use hoshino_num::{dequant_pq2_0m_row, ggml, quantize_pq2_0m};

/// Tokens between snapshots. Also the prefill chunk: the device state is only
/// observable at a chunk boundary, so a finer grid could not be saved.
pub const GRID: usize = 256;
const MAGIC: &[u8; 4] = b"HPFX";
const VERSION: u32 = 1;
const SECTION_CAP: u64 = 1 << 30;

const KIND_KV_K: u32 = 1;
const KIND_KV_V: u32 = 2;
const KIND_GDN: u32 = 3;
const KIND_CONV: u32 = 4;
const KIND_TOKEN: u32 = 5;
const KIND_IDX_K: u32 = 6;
const KIND_IDX_POS: u32 = 7;
const KIND_PLE: u32 = 8;

/// How full-attention KV is stored. Recurrent sections ignore this and stay f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F32 = 0,
    Pq2_0m = 1,
}

/// Prefix cache settings from the CLI / environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixConfig {
    /// Cache directory; `None` disables the cache.
    pub dir: Option<PathBuf>,
    /// How full-attention KV is stored; recurrent sections stay f32.
    pub kv: KvDtype,
    /// RAM LRU budget in bytes.
    pub ram_bytes: usize,
    /// Disk LRU budget in bytes.
    pub disk_bytes: usize,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        Self {
            dir: None,
            kv: KvDtype::Pq2_0m,
            ram_bytes: 512 << 20,
            disk_bytes: 8192 << 20,
        }
    }
}

impl KvDtype {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::Pq2_0m),
            _ => None,
        }
    }

    fn ggml(self) -> u32 {
        match self {
            Self::F32 => ggml::F32,
            Self::Pq2_0m => ggml::PQ2_0M,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Section {
    kind: u32,
    layer: u32,
    dtype: u32,
    bytes: Vec<u8>,
}

/// One grid boundary, ready to write back onto the device.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub n_tokens: u32,
    pub kv_dtype: KvDtype,
    sections: Vec<Section>,
}

impl Snapshot {
    pub fn kv_k(&self, layer: usize) -> Result<Vec<f32>, String> {
        self.f32_section(KIND_KV_K, layer)
    }

    pub fn kv_v(&self, layer: usize) -> Result<Vec<f32>, String> {
        self.f32_section(KIND_KV_V, layer)
    }

    pub fn gdn(&self, layer: usize) -> Result<Vec<f32>, String> {
        self.f32_section(KIND_GDN, layer)
    }

    pub fn conv(&self, layer: usize) -> Result<Vec<f32>, String> {
        self.f32_section(KIND_CONV, layer)
    }

    pub fn idx_k(&self, layer: usize) -> Result<Vec<f32>, String> {
        self.f32_section(KIND_IDX_K, layer)
    }

    pub fn idx_pos(&self, layer: usize) -> Result<Vec<u32>, String> {
        let s = self
            .sections
            .iter()
            .find(|s| s.kind == KIND_IDX_POS && s.layer == layer as u32)
            .ok_or_else(|| format!("prefix snapshot missing indexer positions layer {layer}"))?;
        if s.dtype != ggml::I32 || s.bytes.len() % 4 != 0 {
            return Err(format!(
                "indexer positions layer {layer} are dtype {} and {} bytes",
                s.dtype,
                s.bytes.len()
            ));
        }
        Ok(s.bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn ple(&self, layer: usize) -> Result<Vec<f32>, String> {
        self.f32_section(KIND_PLE, layer)
    }

    pub fn token(&self) -> Result<u32, String> {
        let s = self
            .sections
            .iter()
            .find(|s| s.kind == KIND_TOKEN)
            .ok_or("prefix snapshot has no token")?;
        if s.bytes.len() != 4 {
            return Err(format!("prefix token is {} bytes", s.bytes.len()));
        }
        Ok(u32::from_le_bytes(s.bytes[..4].try_into().unwrap()))
    }

    fn f32_section(&self, kind: u32, layer: usize) -> Result<Vec<f32>, String> {
        let s = self
            .sections
            .iter()
            .find(|s| s.kind == kind && s.layer == layer as u32)
            .ok_or_else(|| format!("prefix snapshot missing kind {kind} layer {layer}"))?;
        match s.dtype {
            ggml::F32 => Ok(f32_from_bytes(&s.bytes)),
            ggml::PQ2_0M => dequant_pq2_0m_row(&s.bytes, packed_elems(s.bytes.len())?),
            other => Err(format!("prefix section dtype {other} is not f32 or pq2_0m")),
        }
    }
}

fn packed_elems(nbytes: usize) -> Result<usize, String> {
    if !nbytes.is_multiple_of(36) {
        return Err(format!(
            "pq2_0m section is {nbytes} bytes, not a multiple of 36"
        ));
    }
    Ok(nbytes / 36 * 128)
}

/// Host floats the device just held. KV is encoded with `kv`; GDN, the conv
/// ring and the greedy token stay f32 / raw.
pub struct Capture {
    pub n_tokens: usize,
    pub kv_k: Vec<(usize, Vec<f32>)>,
    pub kv_v: Vec<(usize, Vec<f32>)>,
    pub gdn: Vec<(usize, Vec<f32>)>,
    pub conv: Vec<(usize, Vec<f32>)>,
    /// Raw indexer keys and the position each one was written at. Empty on an
    /// architecture that does not pool keys.
    pub idx_k: Vec<(usize, Vec<f32>)>,
    pub idx_pos: Vec<(usize, Vec<u32>)>,
    /// Per-layer n-gram conv history. Empty where the layer has none.
    pub ple: Vec<(usize, Vec<f32>)>,
    pub token: u32,
}

impl Capture {
    pub fn snapshot(&self, kv: KvDtype) -> Result<Snapshot, String> {
        let mut sections = Vec::new();
        for (layer, vals) in &self.kv_k {
            sections.push(pack_kv(KIND_KV_K, *layer, vals, kv)?);
        }
        for (layer, vals) in &self.kv_v {
            sections.push(pack_kv(KIND_KV_V, *layer, vals, kv)?);
        }
        for (layer, vals) in &self.gdn {
            sections.push(pack_f32(KIND_GDN, *layer, vals));
        }
        for (layer, vals) in &self.conv {
            sections.push(pack_f32(KIND_CONV, *layer, vals));
        }
        for (layer, vals) in &self.idx_k {
            sections.push(pack_f32(KIND_IDX_K, *layer, vals));
        }
        for (layer, vals) in &self.idx_pos {
            sections.push(pack_u32(KIND_IDX_POS, *layer, vals));
        }
        for (layer, vals) in &self.ple {
            sections.push(pack_f32(KIND_PLE, *layer, vals));
        }
        sections.push(Section {
            kind: KIND_TOKEN,
            layer: 0,
            dtype: ggml::F32,
            bytes: self.token.to_le_bytes().to_vec(),
        });
        sections.sort_by_key(|s| (s.kind, s.layer));
        Ok(Snapshot {
            n_tokens: self.n_tokens as u32,
            kv_dtype: kv,
            sections,
        })
    }
}

fn pack_f32(kind: u32, layer: usize, vals: &[f32]) -> Section {
    Section {
        kind,
        layer: layer as u32,
        dtype: ggml::F32,
        bytes: f32_to_bytes(vals),
    }
}

fn pack_u32(kind: u32, layer: usize, vals: &[u32]) -> Section {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Section {
        kind,
        layer: layer as u32,
        dtype: ggml::I32,
        bytes,
    }
}

fn pack_kv(kind: u32, layer: usize, vals: &[f32], kv: KvDtype) -> Result<Section, String> {
    let bytes = match kv {
        KvDtype::F32 => f32_to_bytes(vals),
        KvDtype::Pq2_0m => quantize_pq2_0m(vals)?,
    };
    Ok(Section {
        kind,
        layer: layer as u32,
        dtype: kv.ggml(),
        bytes,
    })
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn encode(snap: &Snapshot) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, VERSION);
    push_u32(&mut out, snap.n_tokens);
    push_u32(&mut out, snap.kv_dtype as u32);
    push_u32(&mut out, snap.sections.len() as u32);
    for s in &snap.sections {
        push_u32(&mut out, s.kind);
        push_u32(&mut out, s.layer);
        push_u32(&mut out, s.dtype);
        push_u64(&mut out, s.bytes.len() as u64);
        out.extend_from_slice(&s.bytes);
    }
    out
}

pub fn decode(bytes: &[u8]) -> Result<Snapshot, String> {
    let mut c = Cur { b: bytes, i: 0 };
    let magic = c.take(4)?;
    if magic != MAGIC {
        return Err("prefix file magic is not HPFX".into());
    }
    let version = c.u32()?;
    if version != VERSION {
        return Err(format!("prefix file version {version}"));
    }
    let n_tokens = c.u32()?;
    let kv_dtype = KvDtype::from_u32(c.u32()?).ok_or("prefix file kv dtype")?;
    let n = c.u32()? as usize;
    let mut sections = Vec::with_capacity(n);
    for _ in 0..n {
        let kind = c.u32()?;
        let layer = c.u32()?;
        let dtype = c.u32()?;
        let nbytes = c.u64()?;
        if nbytes > SECTION_CAP {
            return Err(format!("prefix section is {nbytes} bytes"));
        }
        let payload = c.take(nbytes as usize)?.to_vec();
        if (kind == KIND_GDN || kind == KIND_CONV) && dtype != ggml::F32 {
            return Err(format!(
                "prefix recurrent section layer {layer} is dtype {dtype}, not f32"
            ));
        }
        sections.push(Section {
            kind,
            layer,
            dtype,
            bytes: payload,
        });
    }
    if c.i != bytes.len() {
        return Err("prefix file has trailing bytes".into());
    }
    Ok(Snapshot {
        n_tokens,
        kv_dtype,
        sections,
    })
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Cur<'a> {
    b: &'a [u8],
    i: usize,
}

impl Cur<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self
            .i
            .checked_add(n)
            .filter(|e| *e <= self.b.len())
            .ok_or("prefix file truncated")?;
        let s = &self.b[self.i..end];
        self.i = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
}

/// Bytes mixed into every key for one loaded file. Name, length and the tensor
/// table, not the weight bytes: two different blobs with the same table collide.
pub fn model_stamp(path: &Path, len: u64, gguf: &GgufFile, arch: &str) -> Vec<u8> {
    let mut stamp = Vec::new();
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    stamp.extend_from_slice(name.as_bytes());
    stamp.push(0);
    stamp.extend_from_slice(&len.to_le_bytes());
    stamp.extend_from_slice(arch.as_bytes());
    stamp.push(0);
    let mut tensors = gguf.tensors.clone();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    for t in tensors {
        stamp.extend_from_slice(t.name.as_bytes());
        stamp.push(0);
        stamp.extend_from_slice(&t.kind.to_le_bytes());
        stamp.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in t.shape {
            stamp.extend_from_slice(&d.to_le_bytes());
        }
        stamp.extend_from_slice(&t.offset.to_le_bytes());
        stamp.extend_from_slice(&t.size.to_le_bytes());
    }
    stamp
}

fn key_bytes(stamp: &[u8], kv: KvDtype, ids: &[u32]) -> blake3::Hash {
    let mut h = blake3::Hasher::new();
    h.update(stamp);
    h.update(&(kv as u32).to_le_bytes());
    h.update(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        h.update(&id.to_le_bytes());
    }
    h.finalize()
}

/// Grid boundaries worth snapshotting: powers of two for shared prefixes,
/// plus the prompt's own last boundary for the next turn's full hit.
/// Storing every grid boundary would make long prefill quadratic in copies.
pub fn should_store(n: usize, prompt_len: usize) -> bool {
    if n == 0 || n > prompt_len || !n.is_multiple_of(GRID) {
        return false;
    }
    n == prompt_len / GRID * GRID || (n / GRID).is_power_of_two()
}

fn key_hex(stamp: &[u8], kv: KvDtype, ids: &[u32]) -> String {
    key_bytes(stamp, kv, ids).to_hex().to_string()
}

struct Ram {
    cap: usize,
    used: usize,
    order: VecDeque<String>,
    map: HashMap<String, Vec<u8>>,
}

impl Ram {
    fn get(&mut self, key: &str) -> Option<Vec<u8>> {
        let bytes = self.map.get(key)?.clone();
        if let Some(i) = self.order.iter().position(|k| k == key) {
            self.order.remove(i);
        }
        self.order.push_back(key.to_string());
        Some(bytes)
    }

    fn put(&mut self, key: String, bytes: Vec<u8>) {
        if bytes.len() > self.cap {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.used -= old.len();
            if let Some(i) = self.order.iter().position(|k| k == &key) {
                self.order.remove(i);
            }
        }
        while self.used + bytes.len() > self.cap {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(prev) = self.map.remove(&old) {
                self.used -= prev.len();
            }
        }
        self.used += bytes.len();
        self.order.push_back(key.clone());
        self.map.insert(key, bytes);
    }
}

/// RAM LRU in front of a directory of snapshot files.
pub struct Store {
    dir: PathBuf,
    ram: Ram,
    disk_cap: u64,
    writer: DiskWriter,
}

struct DiskWriter {
    tx: Option<SyncSender<(String, Vec<u8>)>>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for DiskWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Store {
    pub fn open(dir: PathBuf, ram_cap: usize, disk_cap: u64) -> Result<Self, String> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("prefix cache dir {}: {e}", dir.display()))?;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("prefix cache dir mode: {e}"))?;
        let (tx, rx) = mpsc::sync_channel::<(String, Vec<u8>)>(4);
        let worker_dir = dir.clone();
        let handle = std::thread::Builder::new()
            .name("hoshino-prefix-disk".into())
            .spawn(move || {
                while let Ok((key, bytes)) = rx.recv() {
                    let final_path = worker_dir.join(format!("{key}.bin"));
                    let tmp = worker_dir.join(format!("{key}.{}.tmp", std::process::id()));
                    if let Err(e) = write_atomic(&tmp, &final_path, &bytes) {
                        tracing::warn!(error = %e, "prefix cache write failed");
                        let _ = fs::remove_file(&tmp);
                        continue;
                    }
                    evict_disk(&worker_dir, disk_cap);
                }
            })
            .map_err(|e| format!("prefix disk writer: {e}"))?;
        Ok(Self {
            dir,
            ram: Ram {
                cap: ram_cap,
                used: 0,
                order: VecDeque::new(),
                map: HashMap::new(),
            },
            disk_cap,
            writer: DiskWriter {
                tx: Some(tx),
                handle: Some(handle),
            },
        })
    }

    pub fn get(&mut self, key: &str) -> Option<Vec<u8>> {
        if let Some(hit) = self.ram.get(key) {
            return Some(hit);
        }
        let path = self.dir.join(format!("{key}.bin"));
        let bytes = fs::read(&path).ok()?;
        self.ram.put(key.to_string(), bytes.clone());
        Some(bytes)
    }

    pub fn put(&mut self, key: &str, bytes: Vec<u8>) {
        if bytes.len() <= self.ram.cap {
            self.ram.put(key.to_string(), bytes.clone());
        }
        if bytes.len() as u64 > self.disk_cap {
            return;
        }
        let Some(tx) = self.writer.tx.as_ref() else {
            return;
        };
        match tx.try_send((key.to_string(), bytes)) {
            Ok(()) => {}
            Err(TrySendError::Full((key, _))) => {
                tracing::debug!(key = %key, "prefix disk queue full; dropped");
            }
            Err(TrySendError::Disconnected(_)) => {}
        }
    }
}

fn write_atomic(tmp: &Path, final_path: &Path, bytes: &[u8]) -> Result<(), String> {
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(tmp)
            .map_err(|e| format!("open {}: {e}", tmp.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
    }
    fs::set_permissions(tmp, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("mode {}: {e}", tmp.display()))?;
    fs::rename(tmp, final_path).map_err(|e| format!("rename {}: {e}", final_path.display()))
}

fn evict_disk(dir: &Path, cap: u64) {
    let mut files = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let path = ent.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bin") {
            continue;
        }
        let Ok(meta) = ent.metadata() else { continue };
        let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        files.push((modified, meta.len(), path));
    }
    files.sort_by_key(|(t, _, _)| *t);
    let mut total: u64 = files.iter().map(|(_, n, _)| *n).sum();
    for (_, n, path) in files {
        if total <= cap {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(n);
        }
    }
}

/// qwen35's view of the cache. `None` from [`Cache::open`] means prefill
/// does not look anything up.
pub struct Cache {
    stamp: Vec<u8>,
    kv: KvDtype,
    /// Grid-aligned snapshots on disk and in the LRU. `None` when no directory
    /// is configured; the warm entry above still works without one.
    store: Option<Store>,
    /// Snapshots at exact lengths, kept in RAM.
    ///
    /// The grid exists because a disk entry has to be found by hash from the
    /// token prefix alone. A chat turn re-sends the conversation, so the next
    /// prompt usually ends where the last one did — or, when the template adds
    /// a generation prompt the client does not echo back, one boundary earlier.
    /// Those exact lengths are the only boundaries a warm turn can continue
    /// from, since a 256-token grid redoes everything after the boundary and
    /// a recurrent state cannot be rewound.
    warm: Vec<(Vec<u32>, Snapshot)>,
    /// Total bytes the warm entries may hold, from [`PrefixConfig::ram_bytes`].
    ram_bytes: usize,
}

impl Cache {
    pub fn open(path: &Path, gguf: &GgufFile, arch: &str, cfg: &PrefixConfig) -> Option<Self> {
        Self::open_impl(path, gguf, arch, cfg, false)
    }

    /// Same directory as [`Self::open`], but the stored KV is f32 even when
    /// the config asks for pq2_0m. qwen4exp uses this: that codec has no
    /// parity check against its attention layout.
    pub fn open_f32(path: &Path, gguf: &GgufFile, arch: &str, cfg: &PrefixConfig) -> Option<Self> {
        Self::open_impl(path, gguf, arch, cfg, true)
    }

    fn open_impl(
        path: &Path,
        gguf: &GgufFile,
        arch: &str,
        cfg: &PrefixConfig,
        force_f32: bool,
    ) -> Option<Self> {
        let kv = if force_f32 {
            if cfg.kv == KvDtype::Pq2_0m {
                tracing::warn!(
                    "qwen4exp prefix KV stays f32; pq2_0m is not checked for this layout"
                );
            }
            KvDtype::F32
        } else {
            cfg.kv
        };
        let len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let dir = cfg.dir.as_ref().filter(|d| !d.as_os_str().is_empty());
        let store = dir.and_then(|dir| {
            match Store::open(dir.clone(), cfg.ram_bytes, cfg.disk_bytes as u64) {
                Ok(s) => Some(s),
                Err(e) => {
                    tracing::warn!(error = %e, "prefix cache disabled");
                    None
                }
            }
        });
        if kv == KvDtype::Pq2_0m {
            tracing::warn!(
                "prefix cache KV is pq2_0m; a restored continuation is not guaranteed token-identical"
            );
        }
        Some(Self {
            stamp: model_stamp(path, len, gguf, arch),
            kv,
            store,
            warm: Vec::new(),
            ram_bytes: cfg.ram_bytes,
        })
    }

    pub fn kv_dtype(&self) -> KvDtype {
        self.kv
    }

    /// Whether a grid capture is worth its device readback: a directory is
    /// configured, so a snapshot can be found again by hash after a restart.
    pub fn stores_grid(&self) -> bool {
        self.store.is_some()
    }

    /// Longest warm snapshot that is a prefix of `ids`.
    fn take_warm(&mut self, ids: &[u32]) -> Option<(usize, Snapshot)> {
        let pick = self
            .warm
            .iter()
            .enumerate()
            .filter(|(_, (held, _))| held.len() <= ids.len() && ids[..held.len()] == held[..])
            .max_by_key(|(_, (held, _))| held.len())
            .map(|(i, _)| i);
        let Some(i) = pick else {
            if !self.warm.is_empty() {
                tracing::debug!(
                    ids = ids.len(),
                    "no warm snapshot is a prefix of the prompt"
                );
            }
            return None;
        };
        let (held, snap) = self.warm.remove(i);
        Some((held.len(), snap))
    }

    /// Longest cached prefix of `ids`: a warm snapshot at an exact length, else
    /// the longest grid boundary on disk or in the RAM LRU.
    pub fn longest(&mut self, ids: &[u32]) -> Option<(usize, Snapshot)> {
        if let Some(hit) = self.take_warm(ids) {
            return Some(hit);
        }
        let store = self.store.as_mut()?;
        let mut n = (ids.len() / GRID) * GRID;
        while n >= GRID {
            let key = key_hex(&self.stamp, self.kv, &ids[..n]);
            if let Some(bytes) = store.get(&key) {
                match decode(&bytes) {
                    Ok(snap) if snap.n_tokens as usize == n => return Some((n, snap)),
                    Ok(_) => tracing::warn!(tokens = n, "prefix snapshot length mismatch"),
                    Err(e) => tracing::warn!(tokens = n, error = %e, "prefix snapshot rejected"),
                }
            }
            n -= GRID;
        }
        None
    }

    /// Keep the capture as a snapshot of `ids[..n]`, whatever that length is.
    pub fn store_warm(&mut self, ids: &[u32], capture: &Capture) {
        if capture.n_tokens == 0 || capture.n_tokens > ids.len() {
            return;
        }
        let snap = match capture.snapshot(self.kv) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "prefix snapshot skipped");
                return;
            }
        };
        let bytes: usize = snap.sections.iter().map(|s| s.bytes.len()).sum();
        tracing::debug!(tokens = capture.n_tokens, bytes, "warm snapshot kept");
        self.warm.retain(|(held, _)| held.len() != capture.n_tokens);
        self.warm.push((ids[..capture.n_tokens].to_vec(), snap));
        self.trim_warm();
    }

    /// Keep the capture. A snapshot of the whole prompt takes the warm slot at
    /// its exact length; grid-aligned ones go to the disk-backed LRU.
    pub fn store_capture(&mut self, ids: &[u32], capture: &Capture) {
        if capture.n_tokens == 0 || capture.n_tokens > ids.len() {
            return;
        }
        if capture.n_tokens == ids.len() {
            self.store_warm(ids, capture);
            return;
        }
        let Some(store) = self.store.as_mut() else {
            return;
        };
        if !capture.n_tokens.is_multiple_of(GRID) {
            return;
        }
        let snap = match capture.snapshot(self.kv) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "prefix snapshot skipped");
                return;
            }
        };
        let key = key_hex(&self.stamp, self.kv, &ids[..capture.n_tokens]);
        let bytes = encode(&snap);
        tracing::debug!(
            tokens = capture.n_tokens,
            bytes = bytes.len(),
            kv = ?self.kv,
            "prefix cache store"
        );
        store.put(&key, bytes);
    }

    /// Drop the oldest warm entries until they fit the RAM budget again. The
    /// newest is always kept: a snapshot above the budget is still the only
    /// thing that can spare the next turn a full prefill.
    fn trim_warm(&mut self) {
        let size = |snap: &Snapshot| -> usize { snap.sections.iter().map(|s| s.bytes.len()).sum() };
        let mut total: usize = self.warm.iter().map(|(_, s)| size(s)).sum();
        while total > self.ram_bytes && self.warm.len() > 1 {
            let (_, old) = self.warm.remove(0);
            total -= size(&old);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(kv: KvDtype) -> Snapshot {
        let vals: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.0).collect();
        Capture {
            n_tokens: 256,
            kv_k: vec![(3, vals.clone())],
            kv_v: vec![(3, vals.clone())],
            gdn: vec![(0, vec![0.5, -0.25, 0.125, 1.0])],
            conv: vec![(0, vec![1.0, 2.0, 3.0, 4.0])],
            idx_k: Vec::new(),
            idx_pos: Vec::new(),
            ple: Vec::new(),
            token: 42,
        }
        .snapshot(kv)
        .unwrap()
    }

    #[test]
    fn indexer_and_ple_round_trip() {
        let snap = Capture {
            n_tokens: 256,
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            gdn: Vec::new(),
            conv: Vec::new(),
            idx_k: vec![(3, vec![0.25, -0.5])],
            idx_pos: vec![(3, vec![0, 4])],
            ple: vec![(1, vec![1.0, 2.0, 3.0])],
            token: 7,
        }
        .snapshot(KvDtype::F32)
        .unwrap();
        let back = decode(&encode(&snap)).unwrap();
        assert_eq!(back.idx_k(3).unwrap(), vec![0.25, -0.5]);
        assert_eq!(back.idx_pos(3).unwrap(), vec![0, 4]);
        assert_eq!(back.ple(1).unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(back.token().unwrap(), 7);
    }

    fn f32_round_trip_is_the_same_bytes() {
        let snap = sample(KvDtype::F32);
        let back = decode(&encode(&snap)).unwrap();
        assert_eq!(back.token().unwrap(), 42);
        assert_eq!(back.gdn(0).unwrap(), vec![0.5, -0.25, 0.125, 1.0]);
        assert_eq!(back.kv_k(3).unwrap(), snap.kv_k(3).unwrap());
        let gdn = back.sections.iter().find(|s| s.kind == KIND_GDN).unwrap();
        assert_eq!(gdn.dtype, ggml::F32);
    }

    #[test]
    fn pq2_0m_keeps_recurrent_f32_and_shrinks_kv() {
        let f32_snap = sample(KvDtype::F32);
        let q = sample(KvDtype::Pq2_0m);
        let back = decode(&encode(&q)).unwrap();
        assert_eq!(back.gdn(0).unwrap(), f32_snap.gdn(0).unwrap());
        assert_eq!(back.conv(0).unwrap(), q.conv(0).unwrap());
        let kv = back.sections.iter().find(|s| s.kind == KIND_KV_K).unwrap();
        assert_eq!(kv.dtype, ggml::PQ2_0M);
        assert!(kv.bytes.len() < f32_snap.kv_k(3).unwrap().len() * 4);
        let restored = back.kv_k(3).unwrap();
        let original = f32_snap.kv_k(3).unwrap();
        assert_ne!(restored, original);
        let err = restored
            .iter()
            .zip(&original)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // One code is a third of the block range. The ramp is not on those levels.
        assert!(err < 0.3, "pq2_0m error {err}");
    }

    #[test]
    fn truncated_file_is_rejected() {
        let bytes = encode(&sample(KvDtype::F32));
        assert!(decode(&bytes[..20]).is_err());
    }

    #[test]
    fn disk_round_trip_is_private_and_lru() {
        let dir = std::env::temp_dir().join(format!("hoshino-prefix-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store = Store::open(dir.clone(), 64, 10_000).unwrap();
        let mode = fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        let snap = encode(&sample(KvDtype::F32));
        store.put("abc", snap.clone());
        assert!(store.get("missing").is_none());
        // RAM cap 64 bytes: the snapshot is larger, so it lives on disk only.
        drop(store);
        let path = dir.join("abc.bin");
        let file_mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600);
        assert!(
            dir.read_dir()
                .unwrap()
                .all(|e| { !e.unwrap().path().extension().is_some_and(|x| x == "tmp") })
        );
        let mut store = Store::open(dir.clone(), 64, 10_000).unwrap();
        assert_eq!(store.get("abc").unwrap(), snap);
        assert!(store.get("missing").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_boundaries_are_powers_of_two_and_the_last() {
        assert!(!should_store(0, 1000));
        assert!(!should_store(255, 1000));
        assert!(should_store(256, 1000));
        assert!(should_store(512, 1000));
        assert!(should_store(768, 1000));
        assert!(!should_store(1024, 1000));
        assert!(!should_store(768, 1300));
        assert!(should_store(1024, 1300));
        assert!(should_store(1280, 1300));
    }

    #[test]
    fn different_prefixes_do_not_share_a_key() {
        let stamp = b"model";
        let a = key_hex(stamp, KvDtype::F32, &[1, 2, 3]);
        let b = key_hex(stamp, KvDtype::F32, &[1, 2, 4]);
        let c = key_hex(stamp, KvDtype::Pq2_0m, &[1, 2, 3]);
        assert_ne!(a, b);
        assert_ne!(a, c);
    }

    /// A cache over a temporary directory, without a GGUF to stamp it with.
    fn cache_for_test(dir: &Path, ram_bytes: usize) -> Cache {
        Cache {
            stamp: b"test".to_vec(),
            kv: KvDtype::F32,
            store: Store::open(dir.to_path_buf(), ram_bytes, 1 << 20).ok(),
            warm: Vec::new(),
            ram_bytes,
        }
    }

    fn capture_of(n_tokens: usize) -> Capture {
        Capture {
            n_tokens,
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            gdn: vec![(0, vec![0.5; 4])],
            conv: vec![(0, vec![1.0; 4])],
            idx_k: Vec::new(),
            idx_pos: Vec::new(),
            ple: Vec::new(),
            token: 9,
        }
    }

    #[test]
    fn a_warm_snapshot_serves_a_longer_prompt_only() {
        let dir = std::env::temp_dir().join(format!("hoshino-warm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = cache_for_test(&dir, 1 << 20);
        cache.store_warm(&[1, 2, 3], &capture_of(3));
        // A longer prompt that extends the snapshot continues from it.
        let (n, snap) = cache.longest(&[1, 2, 3, 4, 5]).expect("extension hit");
        assert_eq!(n, 3);
        assert_eq!(snap.token().unwrap(), 9);
        // The hit is spent; the next request has to rebuild.
        assert!(cache.longest(&[1, 2, 3, 4]).is_none());
        cache.store_warm(&[1, 2, 3], &capture_of(3));
        // A prompt that diverges before the snapshot cannot use it.
        assert!(cache.longest(&[1, 2, 9, 4]).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn longer_warm_snapshots_win_and_fit_the_budget() {
        let dir = std::env::temp_dir().join(format!("hoshino-warm-many-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = cache_for_test(&dir, 1);
        cache.store_warm(&[1, 2], &capture_of(2));
        cache.store_warm(&[1, 2, 3, 4], &capture_of(4));
        // The budget is one byte, so only the newest entry survives.
        let (n, _) = cache.longest(&[1, 2, 3, 4, 5]).expect("newest hit");
        assert_eq!(n, 4);
        let _ = fs::remove_dir_all(&dir);
    }
}
