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
//! Files are mapped, not read into a buffer: the OS decides how much of a
//! snapshot stays resident, and a mapping costs one page fault, so the cache
//! needs no RAM budget of its own. Unset, a prefill starts from scratch.
//! qwen35 stores whatever `--prefix-kv` names. qwen4exp always stores f32: the
//! pq2_0m round trip is not checked against that attention layout.
//!
//! Every snapshot records the token prefix it covers, so the directory is its
//! own index: a restart scans the files and matches a new prompt against the
//! stored prefixes exactly, instead of guessing at grid boundaries.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::SystemTime;

use hoshino_gguf::loader::GgufFile;
use hoshino_num::{dequant_pq2_0m_row, ggml, quantize_pq2_0m};
use memmap2::Mmap;

/// Tokens between snapshots. Also the prefill chunk: the device state is only
/// observable at a chunk boundary, so a finer grid could not be saved.
pub const GRID: usize = 256;
const MAGIC: &[u8; 4] = b"HPFX";
const VERSION: u32 = 1;
const SECTION_CAP: u64 = 1 << 30;
/// Mappings kept open at once. Each is a file handle and a range of address
/// space, not a copy, so this only bounds the former.
const HANDLES: usize = 32;
/// Files scanned at open. Past this the grid probe alone answers.
const SCAN_CAP: usize = 4096;

const KIND_KV_K: u32 = 1;
const KIND_KV_V: u32 = 2;
const KIND_GDN: u32 = 3;
const KIND_CONV: u32 = 4;
const KIND_TOKEN: u32 = 5;
const KIND_IDX_K: u32 = 6;
const KIND_IDX_POS: u32 = 7;
const KIND_PLE: u32 = 8;
const KIND_IDS: u32 = 9;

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
    /// Disk LRU budget in bytes.
    pub disk_bytes: usize,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        Self {
            dir: None,
            kv: KvDtype::Pq2_0m,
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

    /// The token prefix this snapshot covers, when it was stored with one.
    pub fn ids(&self) -> Option<Vec<u32>> {
        let s = self.sections.iter().find(|s| s.kind == KIND_IDS)?;
        if s.dtype != ggml::I32 || !s.bytes.len().is_multiple_of(4) {
            return None;
        }
        Some(
            s.bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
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
    pub fn snapshot(&self, kv: KvDtype, ids: &[u32]) -> Result<Snapshot, String> {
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
        // The covered prefix travels with the snapshot so the directory can be
        // matched against a prompt without rehashing candidate lengths.
        let covered = ids.get(..self.n_tokens).unwrap_or(ids);
        sections.push(pack_u32(KIND_IDS, 0, covered));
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

/// A stored prefix that a prompt can continue from.
struct Indexed {
    key: String,
    ids: Vec<u32>,
}

/// A directory of mapped snapshot files.
///
/// There is no in-RAM tier: a file is mapped on the first lookup and the
/// kernel decides how much of it stays resident, so a big cache costs page
/// cache rather than a budget this code has to police. The index holds each
/// file's token prefix (the first section of the file), which is what makes an
/// exact match possible after a restart.
pub struct Store {
    dir: PathBuf,
    disk_cap: u64,
    writer: DiskWriter,
    maps: HashMap<String, Arc<Mmap>>,
    order: VecDeque<String>,
    index: Vec<Indexed>,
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
    pub fn open(dir: PathBuf, disk_cap: u64) -> Result<Self, String> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("prefix cache dir {}: {e}", dir.display()))?;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("prefix cache dir mode: {e}"))?;
        let index = scan(&dir);
        let writer = spawn_writer(&dir, disk_cap)?;
        Ok(Self {
            dir,
            disk_cap,
            writer,
            maps: HashMap::new(),
            order: VecDeque::new(),
            index,
        })
    }

    /// Wait for the queued writes to land. Dropping the writer closes the
    /// channel and joins the thread, so a fresh one starts empty.
    pub fn flush(&mut self) -> Result<(), String> {
        self.writer = spawn_writer(&self.dir, self.disk_cap)?;
        Ok(())
    }

    /// Map `key`'s file. The mapping outlives its slot in the handle cache, so
    /// a caller can keep reading it while another lookup drops the slot.
    pub fn get(&mut self, key: &str) -> Option<Arc<Mmap>> {
        if let Some(hit) = self.maps.get(key) {
            let hit = hit.clone();
            if let Some(i) = self.order.iter().position(|k| k == key) {
                self.order.remove(i);
            }
            self.order.push_back(key.to_string());
            return Some(hit);
        }
        let path = self.dir.join(format!("{key}.bin"));
        let file = fs::File::open(&path).ok()?;
        let map = Arc::new(unsafe { Mmap::map(&file).ok()? });
        self.maps.insert(key.to_string(), map.clone());
        self.order.push_back(key.to_string());
        while self.maps.len() > HANDLES {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            self.maps.remove(&old);
        }
        Some(map)
    }

    /// Stored prefixes that `ids` continues, longest first.
    pub fn candidates(&mut self, ids: &[u32]) -> Vec<(usize, String)> {
        let mut out: Vec<(usize, String)> = self
            .index
            .iter()
            .filter(|e| e.ids.len() <= ids.len() && ids[..e.ids.len()] == e.ids[..])
            .map(|e| (e.ids.len(), e.key.clone()))
            .collect();
        out.sort_by_key(|e| std::cmp::Reverse(e.0));
        // A candidate whose file the key check rejects costs a hash; decoding
        // four is already more than any prompt needs.
        out.truncate(4);
        out
    }

    pub fn put(&mut self, key: &str, bytes: Vec<u8>) {
        // The file's own token list is the index, so a store and a later scan
        // cannot disagree about what the entry covers.
        if let Some(ids) = peek_ids(&bytes) {
            self.index.retain(|e| e.key != key);
            self.index.push(Indexed {
                key: key.to_string(),
                ids,
            });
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

/// Start the thread that writes queued snapshots, then ages the directory.
fn spawn_writer(dir: &Path, disk_cap: u64) -> Result<DiskWriter, String> {
    let (tx, rx) = mpsc::sync_channel::<(String, Vec<u8>)>(4);
    let worker_dir = dir.to_path_buf();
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
    Ok(DiskWriter {
        tx: Some(tx),
        handle: Some(handle),
    })
}

/// Read every mapping's token prefix, so a restart can match a prompt exactly.
///
/// One page per file is faulted in: the token section sits behind the header,
/// and the payload after it is never touched.
fn scan(dir: &Path) -> Vec<Indexed> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut index = Vec::new();
    for ent in rd.flatten().take(SCAN_CAP) {
        let path = ent.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bin") {
            continue;
        }
        let Some(key) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(file) = fs::File::open(&path) else {
            continue;
        };
        let Ok(map) = (unsafe { Mmap::map(&file) }) else {
            continue;
        };
        let Some(ids) = peek_ids(&map) else { continue };
        index.push(Indexed {
            key: key.to_string(),
            ids,
        });
    }
    index
}

/// The `KIND_IDS` section of an encoded snapshot, without decoding the rest.
fn peek_ids(bytes: &[u8]) -> Option<Vec<u32>> {
    let mut c = Cur { b: bytes, i: 0 };
    if c.take(4).ok()? != MAGIC || c.u32().ok()? != VERSION {
        return None;
    }
    let _n_tokens = c.u32().ok()?;
    let _kv = c.u32().ok()?;
    let n = c.u32().ok()? as usize;
    for _ in 0..n {
        let kind = c.u32().ok()?;
        let _layer = c.u32().ok()?;
        let _dtype = c.u32().ok()?;
        let nbytes = c.u64().ok()?;
        if nbytes > SECTION_CAP {
            return None;
        }
        let payload = c.take(nbytes as usize).ok()?;
        // The indexer's `idx_pos` sections are also I32, so matching on the
        // dtype hands back positional indices that never match a prompt.
        if kind == KIND_IDS {
            if !payload.len().is_multiple_of(4) {
                return None;
            }
            return Some(
                payload
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            );
        }
    }
    None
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
    /// Mapped snapshots in the configured directory, indexed by token prefix.
    /// `None` when no directory is set, which turns the cache off.
    store: Option<Store>,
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
        let store = dir.and_then(
            |dir| match Store::open(dir.clone(), cfg.disk_bytes as u64) {
                Ok(s) => Some(s),
                Err(e) => {
                    tracing::warn!(error = %e, "prefix cache disabled");
                    None
                }
            },
        );
        if kv == KvDtype::Pq2_0m {
            tracing::warn!(
                "prefix cache KV is pq2_0m; a restored continuation is not guaranteed token-identical"
            );
        }
        Some(Self {
            stamp: model_stamp(path, len, gguf, arch),
            kv,
            store,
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

    /// Longest stored prefix `ids` continues.
    ///
    /// Files carry their token prefix, so this is an exact match against the
    /// index rather than a walk down the grid. The grid remains as a fallback
    /// for entries written before the token list was part of the file.
    pub fn longest(&mut self, ids: &[u32]) -> Option<(usize, Snapshot)> {
        if ids.is_empty() {
            return None;
        }
        let stamp = self.stamp.clone();
        let kv = self.kv;
        let store = self.store.as_mut()?;
        for (n, key) in store.candidates(ids) {
            if n == 0 || n > ids.len() || key != key_hex(&stamp, kv, &ids[..n]) {
                continue;
            }
            let Some(map) = store.get(&key) else { continue };
            match decode(&map) {
                Ok(snap) if snap.n_tokens as usize == n => return Some((n, snap)),
                Ok(_) => tracing::warn!(tokens = n, "prefix snapshot length mismatch"),
                Err(e) => tracing::warn!(tokens = n, error = %e, "prefix snapshot rejected"),
            }
        }
        let mut n = (ids.len() / GRID) * GRID;
        while n >= GRID {
            if n == ids.len() {
                n -= GRID;
                continue;
            }
            let key = key_hex(&stamp, kv, &ids[..n]);
            if let Some(map) = store.get(&key) {
                match decode(&map) {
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
    /// A chat turn's next prompt ends where the template's generation marker
    /// began, so that exact boundary is the one a warm turn continues from.
    pub fn store_exact(&mut self, ids: &[u32], capture: &Capture) {
        self.store_any(ids, capture);
    }

    /// Keep a grid-aligned capture.
    pub fn store_capture(&mut self, ids: &[u32], capture: &Capture) {
        if capture.n_tokens == ids.len() {
            self.store_any(ids, capture);
            return;
        }
        if !capture.n_tokens.is_multiple_of(GRID) {
            return;
        }
        self.store_any(ids, capture);
    }

    fn store_any(&mut self, ids: &[u32], capture: &Capture) {
        let n = capture.n_tokens;
        if n == 0 || n > ids.len() {
            return;
        }
        let Some(store) = self.store.as_mut() else {
            return;
        };
        let snap = match capture.snapshot(self.kv, &ids[..n]) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "prefix snapshot skipped");
                return;
            }
        };
        let key = key_hex(&self.stamp, self.kv, &ids[..n]);
        let bytes = encode(&snap);
        tracing::debug!(
            tokens = n,
            bytes = bytes.len(),
            kv = ?self.kv,
            "prefix cache store"
        );
        store.put(&key, bytes);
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
        .snapshot(kv, &(0..256).collect::<Vec<u32>>())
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
        .snapshot(KvDtype::F32, &(0..256).collect::<Vec<u32>>())
        .unwrap();
        let back = decode(&encode(&snap)).unwrap();
        assert_eq!(back.idx_k(3).unwrap(), vec![0.25, -0.5]);
        assert_eq!(back.idx_pos(3).unwrap(), vec![0, 4]);
        assert_eq!(back.ple(1).unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(back.token().unwrap(), 7);
        // The indexer sections are I32 as well, so the fast index read has to
        // pick the ids section out of the table rather than the first I32 one.
        let bytes = encode(&snap);
        assert_eq!(peek_ids(&bytes).unwrap(), (0..256).collect::<Vec<u32>>());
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
    fn disk_round_trip_is_private_and_indexed() {
        let dir = std::env::temp_dir().join(format!("hoshino-prefix-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store = Store::open(dir.clone(), 10_000).unwrap();
        let mode = fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        let snap = encode(&sample(KvDtype::F32));
        store.put("abc", snap.clone());
        assert!(store.get("missing").is_none());
        assert_eq!(store.candidates(&[1, 2, 3, 4]).len(), 0);
        store.flush().unwrap();
        assert_eq!(store.candidates(&[1, 2, 3, 4]).len(), 0);
        drop(store);
        let path = dir.join("abc.bin");
        let file_mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600);
        assert!(
            dir.read_dir()
                .unwrap()
                .all(|e| { !e.unwrap().path().extension().is_some_and(|x| x == "tmp") })
        );
        // Reopening reads the token prefix back out of the file.
        let mut store = Store::open(dir.clone(), 10_000).unwrap();
        assert_eq!(&store.get("abc").unwrap()[..], &snap[..]);
        assert!(store.get("missing").is_none());
        // `sample` claims the tokens 0..256, which is what the index reports.
        let covered: Vec<u32> = (0..256).collect();
        assert_eq!(store.candidates(&covered).len(), 1);
        assert!(store.candidates(&(1..257).collect::<Vec<u32>>()).is_empty());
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
    fn cache_for_test(dir: &Path) -> Cache {
        Cache {
            stamp: b"test".to_vec(),
            kv: KvDtype::F32,
            store: Store::open(dir.to_path_buf(), 1 << 20).ok(),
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
    fn a_stored_snapshot_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("hoshino-warm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = cache_for_test(&dir);
        cache.store_exact(&[1, 2, 3], &capture_of(3));
        cache.store.as_mut().unwrap().flush().unwrap();
        // A divergence before the snapshot cannot use it.
        assert!(cache.longest(&[1, 2, 9, 4]).is_none());
        // A second process finds the boundary by reading the file's token list.
        drop(cache);
        let mut cache = cache_for_test(&dir);
        let (n, snap) = cache.longest(&[1, 2, 3, 4, 5]).expect("extension hit");
        assert_eq!(n, 3);
        assert_eq!(snap.token().unwrap(), 9);
        // The mapping is not a one-shot: the same prefix serves again.
        assert_eq!(cache.longest(&[1, 2, 3, 6]).unwrap().0, 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_longest_stored_prefix_wins() {
        let dir = std::env::temp_dir().join(format!("hoshino-warm-many-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = cache_for_test(&dir);
        cache.store_exact(&[1, 2], &capture_of(2));
        cache.store_exact(&[1, 2, 3, 4], &capture_of(4));
        cache.store.as_mut().unwrap().flush().unwrap();
        let (n, _) = cache.longest(&[1, 2, 3, 4, 5]).expect("longest hit");
        assert_eq!(n, 4);
        let _ = fs::remove_dir_all(&dir);
    }
}
