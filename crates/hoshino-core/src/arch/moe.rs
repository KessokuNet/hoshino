//! One `qwen4exp` routed-expert FFN: which experts a token takes, and the read
//! that follows.
//!
//! The route is the model's only decision about the file: the router logits name
//! eight of 256 experts per token, and those eight are a contiguous window each
//! in a tensor that is mapped but not resident. So the order matters — the whole
//! top-k is prefetched before the first byte of it is read, and the read then
//! finds the pages already in flight instead of faulting eight times.
//!
//! This module holds the host reference: the same routing, the same prefetch,
//! and the same arithmetic, in plain f32. It is what the device path is checked
//! against, and it is where the expert hit rate is measured.

use std::collections::{HashMap, VecDeque};

use crate::arch::dense::{Dense, DenseCache};
use crate::experts::ExpertBank;
use hoshino_gguf::loader::GgufFile;
use hoshino_kernels::backend;
use hoshino_num::{dequant_row, row_bytes};

/// Which projection of an expert the packed upload is. Gate, up, down.
pub type ExpertKey = (usize, usize, usize);

/// Uploaded expert slices, least-recently used.
///
/// A decode step asks for the same eight experts again. The first request
/// uploads the packed bytes; a later one reuses the device tensor. `cap` is
/// how many slices stay. Past that the oldest leaves. Recency is a monotonic
/// tick per entry: a hit only bumps its tick, so the lookup path is O(1)
/// instead of scanning an order list of every resident slice.
pub struct KeyCache<T> {
    cap: usize,
    map: HashMap<ExpertKey, (T, u64)>,
    clock: u64,
    lookups: u64,
    hits: u64,
}

impl<T: Clone> KeyCache<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            map: HashMap::new(),
            clock: 0,
            lookups: 0,
            hits: 0,
        }
    }

    pub fn lookups(&self) -> u64 {
        self.lookups
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Key membership without touching the hit/miss counters; the prefetch
    /// pass asks only which slices will actually be fetched.
    pub fn peek(&self, key: ExpertKey) -> bool {
        self.map.contains_key(&key)
    }

    /// The resident tensor, or `None` when this key has to be uploaded.
    pub fn get(&mut self, key: ExpertKey) -> Option<T> {
        self.lookups += 1;
        self.clock += 1;
        let entry = self.map.get_mut(&key)?;
        entry.1 = self.clock;
        self.hits += 1;
        Some(entry.0.clone())
    }

    pub fn insert(&mut self, key: ExpertKey, value: T) {
        if self.cap == 0 {
            return;
        }
        self.clock += 1;
        if let Some(entry) = self.map.get_mut(&key) {
            entry.0 = value;
            entry.1 = self.clock;
            return;
        }
        while self.map.len() >= self.cap {
            if self.pop_lru().is_none() {
                break;
            }
        }
        self.map.insert(key, (value, self.clock));
    }

    /// Remove and return the least-recently-used entry.
    pub fn pop_lru(&mut self) -> Option<(ExpertKey, T)> {
        let key = *self
            .map
            .iter()
            .min_by_key(|(_, (_, tick))| *tick)
            .map(|(k, _)| k)?;
        self.map.remove(&key).map(|(v, _)| (key, v))
    }
}

/// Preallocated device slots for packed expert slices.
///
/// A miss writes the packed bytes into a slot of one long-lived buffer instead
/// of allocating a new tensor and compiling a fresh upload pipeline per
/// expert. The slots are reused in LRU order. A chunk is one tensor and the
/// cube backend refuses a single allocation above 2 GiB (a 3 GiB arena
/// panicked at 2,162,707,200 B), so a chunk stops just under that limit. The
/// default 2 GiB budget fits in one chunk, which lets the batched expert
/// matvec take the whole arena as one buffer; larger budgets split into
/// multiple chunks.
const CHUNK_TARGET_BYTES: usize = (1 << 31) - 4096;

pub struct ExpertArena {
    chunks: Vec<backend::Tensor<1>>,
    chunk_slots: usize,
    slot_bytes: usize,
    slot_words: usize,
    cap: usize,
    next_slot: usize,
    slots: KeyCache<usize>,
}

impl ExpertArena {
    pub fn lookups(&self) -> u64 {
        self.slots.lookups()
    }

    pub fn hits(&self) -> u64 {
        self.slots.hits()
    }

    pub fn new(device: &burn::tensor::Device, slot_bytes: usize, cap: usize) -> Self {
        Self::new_aligned(device, slot_bytes, cap, 1)
    }

    /// Like [`ExpertArena::new`], but each chunk holds a whole number of
    /// `align_slots` groups so a layer's static slices never straddle chunks.
    pub fn new_aligned(
        device: &burn::tensor::Device,
        slot_bytes: usize,
        cap: usize,
        align_slots: usize,
    ) -> Self {
        let slot_words = slot_bytes.max(4).div_ceil(4);
        let slot_bytes = slot_words * 4;
        let cap = cap.max(1);
        let raw_chunk_slots = (CHUNK_TARGET_BYTES / slot_bytes).max(1);
        let align_slots = align_slots.max(1);
        let aligned = (raw_chunk_slots / align_slots) * align_slots;
        let chunk_slots = if aligned >= align_slots {
            aligned
        } else {
            raw_chunk_slots
        };
        let n_chunks = cap.div_ceil(chunk_slots);
        let mut chunks = Vec::with_capacity(n_chunks);
        let mut left = cap;
        for _ in 0..n_chunks {
            let take = left.min(chunk_slots);
            chunks.push(backend::alloc_f32(device, slot_words * take));
            left -= take;
        }
        Self {
            chunks,
            chunk_slots,
            slot_bytes,
            slot_words,
            cap,
            next_slot: 0,
            slots: KeyCache::new(cap),
        }
    }

    fn chunk_of(&self, slot: usize) -> (usize, usize) {
        (slot / self.chunk_slots, slot % self.chunk_slots)
    }

    fn chunk_words(&self, chunk: usize) -> usize {
        self.chunks[chunk].dims()[0]
    }

    /// Whether this slice is already resident; does not move the hit counters.
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.slots.peek(key)
    }

    /// Slot for `key` if resident, else `None`. The batched path counts its
    /// own lookups here; [`ExpertArena::get`] counts its via `slots.get`.
    pub fn peek_slot(&mut self, key: ExpertKey) -> Option<usize> {
        self.slots.get(key)
    }

    fn get(
        &mut self,
        key: ExpertKey,
        kind: u32,
        bytes: &[u8],
    ) -> Result<(u32, backend::Tensor<1>), String> {
        let slot = match self.slots.get(key) {
            Some(s) => s,
            None => {
                let s = self.insert_pending(key, bytes)?;
                let (chunk, local) = self.chunk_of(s);
                backend::write_bytes_at(&self.chunks[chunk], local * self.slot_bytes, bytes);
                s
            }
        };
        let view = self.view_at(slot);
        Ok((kind, view))
    }

    /// Allocate a slot for `bytes` without writing them. The view is rebuilt
    /// on demand because the batched path holds the borrow across the whole
    /// layer's writes.
    fn insert_pending(&mut self, key: ExpertKey, bytes: &[u8]) -> Result<usize, String> {
        let s = if self.slots.len() >= self.cap {
            self.slots.pop_lru().map(|(_, s)| s).unwrap_or(0)
        } else {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        };
        let padded = bytes.len().div_ceil(4) * 4;
        if padded > self.slot_bytes {
            return Err(format!(
                "expert slice is {} bytes, arena slot is {}",
                padded, self.slot_bytes
            ));
        }
        self.slots.insert(key, s);
        Ok(s)
    }

    pub fn slot_bytes_of(&self, _slot: usize) -> usize {
        self.slot_bytes
    }

    /// The arena as one tensor when it fits in a single chunk; batched expert
    /// matvecs index slots inside that buffer.
    pub fn single_chunk(&self) -> Option<backend::Tensor<1>> {
        if self.chunks.len() == 1 {
            Some(self.chunks[0].clone())
        } else {
            None
        }
    }

    /// One resident slice as a device view, for the batched path to launch.
    pub fn view_of_slot(&self, slot: usize) -> backend::Tensor<1> {
        self.view_at(slot)
    }

    /// The gate/up/down slab addresses of a statically placed layer, when
    /// its three banks occupy consecutive slots of one chunk.
    pub fn resident_layer_slab(
        &self,
        layer: usize,
        n_expert: usize,
    ) -> Option<(backend::Tensor<1>, usize, usize, usize, usize)> {
        if n_expert == 0 {
            return None;
        }
        let s0 = self.slots.map.get(&(layer, 0, 0)).map(|(s, _)| *s)?;
        let s1 = self.slots.map.get(&(layer, 1, 0)).map(|(s, _)| *s)?;
        let s2 = self.slots.map.get(&(layer, 2, 0)).map(|(s, _)| *s)?;
        if s1 != s0 + n_expert || s2 != s0 + 2 * n_expert {
            return None;
        }
        if self
            .slots
            .map
            .get(&(layer, 0, n_expert - 1))
            .map(|(s, _)| *s)?
            != s0 + n_expert - 1
            || self
                .slots
                .map
                .get(&(layer, 1, n_expert - 1))
                .map(|(s, _)| *s)?
                != s1 + n_expert - 1
            || self
                .slots
                .map
                .get(&(layer, 2, n_expert - 1))
                .map(|(s, _)| *s)?
                != s2 + n_expert - 1
        {
            return None;
        }
        let (c0, l0) = self.chunk_of(s0);
        let (c1, l1) = self.chunk_of(s1);
        let (c2, l2) = self.chunk_of(s2);
        if c0 != c1 || c0 != c2 {
            return None;
        }
        let total_bytes = self.chunk_words(c0) * 4;
        let end = (l2 + n_expert) * self.slot_bytes;
        if end > total_bytes {
            return None;
        }
        Some((
            self.chunks[c0].clone(),
            l0 * self.slot_bytes,
            l1 * self.slot_bytes,
            l2 * self.slot_bytes,
            self.slot_bytes,
        ))
    }

    /// Cube primitives for every chunk, converted once per layer so the 24
    /// launches do not each re-convert a tensor.
    pub fn arena_cubes(&self) -> Vec<backend::ArenaCube> {
        self.chunks.iter().map(backend::arena_cube).collect()
    }

    /// View like [`ExpertArena::view_of_slot`] off the converted chunk
    /// primitives.
    pub fn view_of_slot_cube(
        &self,
        cubes: &[backend::ArenaCube],
        slot: usize,
    ) -> backend::Tensor<1> {
        let (chunk, local) = self.chunk_of(slot);
        let total_bytes = self.chunk_words(chunk) as u64 * 4;
        backend::view_words_at_cube(
            &cubes[chunk],
            local * self.slot_words,
            self.slot_words,
            total_bytes,
        )
    }

    fn view_at(&self, slot: usize) -> backend::Tensor<1> {
        let (chunk, local) = self.chunk_of(slot);
        backend::view_words_at(
            &self.chunks[chunk],
            local * self.slot_words,
            self.slot_words,
        )
    }

    /// Write every pending slice of one layer in one queued pass, the way
    /// Magnitude batches a transfer run: one conversion, then one write per
    /// region, in order, before any matvec of the layer reads them. Padding
    /// happens here where the Vec is already owned, so the queue write takes
    /// the allocation instead of copying it a second time. Writes are grouped
    /// per chunk so each chunk keeps one primitive for the whole batch.
    fn flush_pending(&self, pending: &[(usize, &[u8])]) {
        if pending.is_empty() {
            return;
        }
        let mut per_chunk: Vec<Vec<(usize, Vec<u8>)>> = vec![Vec::new(); self.chunks.len()];
        for (slot, bytes) in pending {
            let (chunk, local) = self.chunk_of(*slot);
            let mut padded = bytes.to_vec();
            padded.extend(std::iter::repeat_n(0, (4 - padded.len() % 4) % 4));
            per_chunk[chunk].push((local * self.slot_bytes, padded));
        }
        for (chunk, items) in per_chunk.into_iter().enumerate() {
            if !items.is_empty() {
                backend::write_owned_at_many(&self.chunks[chunk], items);
            }
        }
    }
}

/// Decoded trellis experts kept in host RAM, bounded by bytes.
///
/// The EQ codecs have no device word, so a routed expert is decoded to f32
/// before its matvec. A decoded expert is about 29x its packed size (EQ1 stores
/// 256 weights in 35 bytes and f32 is 4 bytes each), so the budget is in bytes
/// rather than slices: one route is 24 slices per layer, 96 MB of f32. The
/// least recently used slice leaves when the budget is full.
pub struct DecodedCache {
    budget_bytes: usize,
    used_bytes: usize,
    order: VecDeque<ExpertKey>,
    map: HashMap<ExpertKey, Vec<f32>>,
    lookups: u64,
    hits: u64,
}

impl DecodedCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            order: VecDeque::new(),
            map: HashMap::new(),
            lookups: 0,
            hits: 0,
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn lookups(&self) -> u64 {
        self.lookups
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// The decoded slice for `key`, or `None` when it has to be decoded.
    pub fn get(&mut self, key: ExpertKey) -> Option<&[f32]> {
        self.lookups += 1;
        if !self.map.contains_key(&key) {
            return None;
        }
        self.hits += 1;
        self.order.retain(|k| *k != key);
        self.order.push_back(key);
        self.map.get(&key).map(|v| v.as_slice())
    }

    /// Keep `data` for `key`, evicting the oldest slices until it fits.
    pub fn insert(&mut self, key: ExpertKey, data: Vec<f32>) {
        let bytes = data.len() * std::mem::size_of::<f32>();
        if self.budget_bytes == 0 || bytes > self.budget_bytes {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.used_bytes -= old.len() * std::mem::size_of::<f32>();
            self.order.retain(|k| *k != key);
        }
        while self.used_bytes + bytes > self.budget_bytes {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(v) = self.map.remove(&old) {
                self.used_bytes -= v.len() * std::mem::size_of::<f32>();
            }
        }
        self.used_bytes += bytes;
        self.order.push_back(key);
        self.map.insert(key, data);
    }
}

/// Experts a token routes to (`qwen4exp.expert_used_count`).
pub const N_USED: usize = 8;

/// The experts one token takes, with the weights their outputs are scaled by.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub experts: Vec<usize>,
    /// Sums to 1 over `experts`: the router renormalizes the selected top-k, so
    /// the routed half of the FFN keeps its scale whatever the router's flatness.
    pub weights: Vec<f32>,
}

impl Route {
    /// The experts in the order the router ranked them, heaviest first.
    pub fn ranked(&self) -> Vec<usize> {
        self.experts.clone()
    }
}

/// Route one token from its router logits.
///
/// `logits` has one entry per expert. The reference takes a softmax over all of
/// them, keeps the `n_used` largest and renormalizes; since softmax is monotone
/// the selection is the same as sorting raw logits, and only the renormalized
/// part of the softmax survives, so the logits are shifted by their maximum and
/// softmaxed over the selected set alone. That is equal to the reference and
/// avoids exponentiating 256 values to keep eight.
pub fn route(logits: &[f32], n_used: usize) -> Result<Route, String> {
    if n_used == 0 {
        return Err("a route needs at least one expert".into());
    }
    if logits.len() < n_used {
        return Err(format!(
            "router produced {} logits, which cannot fill a top-{n_used} route",
            logits.len()
        ));
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Stable by index, so a tie resolves the same way on every run.
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(n_used);
    let top = logits[order[0]];
    if !top.is_finite() {
        return Err(format!("router logits are not finite (heaviest is {top})"));
    }
    let mut words: Vec<(usize, f32)> = order
        .into_iter()
        .map(|e| (e, (logits[e] - top).exp()))
        .collect();
    let sum: f32 = words.iter().map(|(_, w)| *w).sum();
    if sum <= 0.0 {
        return Err(format!("router weights sum to {sum}"));
    }
    for (_, w) in words.iter_mut() {
        *w /= sum;
    }
    Ok(Route {
        experts: words.iter().map(|(e, _)| *e).collect(),
        weights: words.iter().map(|(_, w)| *w).collect(),
    })
}

/// The dense weights of one block's FFN, dequantized to f32.
///
/// Routed experts stay packed and are read slice by slice; the router and the
/// shared expert are small and read whole.
pub struct MoeWeights {
    /// `[n_expert, n_embd]`, row per expert.
    pub router: Dense,
    /// `[n_embd]`, the gate that scales the shared expert's output.
    pub router_shexp: Dense,
    /// Gate and up are `[n_ff_exp, n_embd]`, down is `[n_embd, n_ff_exp]`.
    pub shexp_gate: Dense,
    pub shexp_up: Dense,
    pub shexp_down: Dense,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_ff_shexp: usize,
}

impl MoeWeights {
    /// One layer's FFN weights. `layer` is the block index the file uses.
    pub fn load(
        file: &GgufFile,
        layer: usize,
        n_embd: usize,
        n_ff: usize,
        n_expert: usize,
        n_ff_shexp: usize,
    ) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let built = Self {
            router: crate::arch::dense::load(file, &p("ffn_gate_inp.weight"), n_expert, n_embd)?,
            router_shexp: crate::arch::dense::load(
                file,
                &p("ffn_gate_inp_shexp.weight"),
                1,
                n_embd,
            )?,
            shexp_gate: crate::arch::dense::load(
                file,
                &p("ffn_gate_shexp.weight"),
                n_ff_shexp,
                n_embd,
            )?,
            shexp_up: crate::arch::dense::load(
                file,
                &p("ffn_up_shexp.weight"),
                n_ff_shexp,
                n_embd,
            )?,
            shexp_down: crate::arch::dense::load(
                file,
                &p("ffn_down_shexp.weight"),
                n_embd,
                n_ff_shexp,
            )?,
            n_embd,
            n_ff,
            n_expert,
            n_ff_shexp,
        };
        // The router is a couple of megabytes. Pinning it keeps those pages
        // resident. A failure is the lock limit, not a bad file, so the load
        // still stands. The routed experts are pinned one at a time, never
        // the whole bank.
        let _ = file.lock_tensor(&p("ffn_gate_inp.weight"));
        let _ = file.lock_tensor(&p("ffn_gate_inp_shexp.weight"));
        Ok(built)
    }

    /// The router logits for one token.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_expert];
        matvec_f32(&self.router, x, &mut out, self.n_expert, self.n_embd);
        out
    }
}

/// The three routed projections of one layer, mapped rather than resident.
pub struct MoeBanks {
    pub gate: ExpertBank,
    pub up: ExpertBank,
    pub down: ExpertBank,
}

impl MoeBanks {
    pub fn open(file: &GgufFile, layer: usize) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        Ok(Self {
            gate: ExpertBank::open(file, &p("ffn_gate_exps"))?,
            up: ExpertBank::open(file, &p("ffn_up_exps"))?,
            down: ExpertBank::open(file, &p("ffn_down_exps"))?,
        })
    }

    /// Fault the whole route in across all three projections.
    ///
    /// This is the one place the hint is issued, and it is issued for every
    /// projection at once: a step reads gate, up and down of the same eight
    /// experts, so hinting them together lets the eight faults overlap instead
    /// of serializing behind the arithmetic that consumes them.
    pub fn prefetch(&self, experts: &[usize]) -> Result<(), String> {
        self.gate.prefetch(experts)?;
        self.up.prefetch(experts)?;
        self.down.prefetch(experts)
    }

    /// Pin a route's pages so the next token's faults on the same experts
    /// stay in RAM. `MLOCK_ONFAULT` charges at fault time; with the 8 MiB
    /// soft `RLIMIT_MEMLOCK` on this host only a handful of slices fit per
    /// process before the kernel refuses, so callers pin opportunistically
    /// and ignore refusals, Magnitude-style `least_records` floor logic
    /// shrunk to one route. Unpinned experts keep the fault path.
    pub fn pin_route(&self, experts: &[usize]) {
        for bank in [&self.gate, &self.up, &self.down] {
            for &expert in experts {
                let _ = bank.pin(expert);
            }
        }
    }
}

/// One block's FFN: shared expert plus the weighted routed experts.
pub fn moe_ffn(
    x: &[f32],
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != w.n_embd {
        return Err(format!(
            "FFN input is {} wide, the block reads {}",
            x.len(),
            w.n_embd
        ));
    }
    let router = w.logits(x);
    let r = route(&router, n_used)?;
    // Hint first: everything below this line touches the mapped windows.
    banks.prefetch(&r.experts)?;

    let mut out = shared_expert(x, w);
    let mut gate = vec![0.0f32; w.n_ff];
    let mut up = vec![0.0f32; w.n_ff];
    let mut act = vec![0.0f32; w.n_ff];
    let mut down = vec![0.0f32; w.n_embd];
    for (&expert, &weight) in r.experts.iter().zip(r.weights.iter()) {
        let (gate_group, gate_slice) = banks.gate.locate(expert)?;
        if is_trellis(gate_slice.kind) {
            let gate_mat = gate_group.decode(expert)?;
            matvec_f32(&gate_mat, x, &mut gate, gate_slice.rows, gate_slice.cols);
            let up_mat = banks.up.locate(expert)?.0.decode(expert)?;
            matvec_f32(&up_mat, x, &mut up, gate_slice.rows, gate_slice.cols);
            for i in 0..w.n_ff {
                let g = gate[i];
                act[i] = g / (1.0 + (-g).exp()) * up[i];
            }
            let (down_group, down_slice) = banks.down.locate(expert)?;
            let down_mat = down_group.decode(expert)?;
            matvec_f32(&down_mat, &act, &mut down, down_slice.rows, down_slice.cols);
            for i in 0..w.n_embd {
                out[i] += weight * down[i];
            }
            continue;
        }
        let gate_bytes = &gate_group.bytes(expert).expect("locate found it");
        matvec_packed(
            gate_bytes,
            gate_slice.kind,
            x,
            &mut gate,
            gate_slice.rows,
            gate_slice.cols,
        )?;
        let (up_group, up_slice) = banks.up.locate(expert)?;
        let up_bytes = &up_group.bytes(expert).expect("locate found it");
        matvec_packed(
            up_bytes,
            up_slice.kind,
            x,
            &mut up,
            up_slice.rows,
            up_slice.cols,
        )?;
        for i in 0..w.n_ff {
            let g = gate[i];
            act[i] = g / (1.0 + (-g).exp()) * up[i];
        }
        let (down_group, down_slice) = banks.down.locate(expert)?;
        let down_bytes = &down_group.bytes(expert).expect("locate found it");
        matvec_packed(
            down_bytes,
            down_slice.kind,
            &act,
            &mut down,
            down_slice.rows,
            down_slice.cols,
        )?;
        for i in 0..w.n_embd {
            out[i] += weight * down[i];
        }
    }
    Ok(out)
}

/// A device row-scale table plus the offset of one matrix's rows in it.
struct ScaleRef {
    tensor: backend::Tensor<1>,
    len: usize,
    base1: usize,
}

/// The same FFN on the device, over a device-resident input. The router
/// matvec runs on the device and only its `n_expert` logits come back for the
/// sort. The shared expert and every routed projection are matvecs and run on
/// the device. A routed activation is Q8, which is what the codec kernels dot,
/// so it is not bit-identical to [`moe_ffn`].
#[tracing::instrument(skip_all, level = "trace", fields(layer), err)]
pub fn moe_ffn_device(
    x_t: &backend::Tensor<1>,
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
    layer: usize,
    arena: &mut ExpertArena,
    dense: &mut DenseCache,
) -> Result<backend::Tensor<1>, String> {
    if x_t.dims()[0] != w.n_embd {
        return Err(format!(
            "FFN input is {} wide, the block reads {}",
            x_t.dims()[0],
            w.n_embd
        ));
    }
    let device = backend::vulkan_device();
    let ys = backend::upload_f32(&device, &[0.0]);
    // One Q8 activation of x serves the router, the shared expert and the
    // routed experts' codec dot: quantize once.
    let (qx, qs) = q8(&device, x_t, w.n_embd)?;
    let q8x = (qx.clone(), qs.clone());
    // Skip the on-device top-k kernel: read the router logits back (one sync)
    // and select on the host. Cheaper than routed_topk + sync on this driver.
    let router_t = tracing::trace_span!("moe_router_t").in_scope(|| {
        f32_matvec_q(
            &device,
            dense,
            &ys,
            &w.router,
            x_t,
            Some(&q8x),
            w.n_expert,
            w.n_embd,
        )
    });
    // On-device top-k: the sort runs on the GPU and only the k selected ids
    // and renormalized weights come back (2k numbers, not n_expert logits).
    // Falls back to the host route() on any device-side irregularity (non-finite
    // top logit), which is exactly the host path's error case.
    // One buffer, one sync: ids in [0..k), weights in [k..2k). Split after
    // the readback instead of syncing twice (GGML's argmax reads one tensor
    // back, not two).
    let router_logits = tracing::trace_span!("moe_route_sync")
        .in_scope(|| backend::read_f32(&router_t, w.n_expert))?;
    let r = route(&router_logits, n_used)?;
    let (shared, glyph) = tracing::trace_span!("moe_shared")
        .in_scope(|| shared_expert_launch(&device, dense, &ys, x_t, w, Some(&q8x)));
    // Resolve every expert weight (and thus every arena upload) before any
    // matvec is launched, so the uploads drain in one batch instead of
    // stalling the queue between kernels.
    struct Resolved {
        gate_kind: u32,
        gate_slot: usize,
        gate_rows: usize,
        gate_cols: usize,
        gate_scale: Option<ScaleRef>,
        up_kind: u32,
        up_slot: usize,
        up_rows: usize,
        up_cols: usize,
        up_scale: Option<ScaleRef>,
        down_kind: u32,
        down_slot: usize,
        down_rows: usize,
        down_cols: usize,
        down_scale: Option<ScaleRef>,
        weight: f32,
    }
    // Only slices that will actually be fetched pay the readahead/mlock: the
    // arena holds ~86% of the route, and advising/mlocking those pages is a
    // syscall spent on data nobody will read from the map.
    let missing: Vec<usize> = r
        .experts
        .iter()
        .copied()
        .filter(|&e| {
            !(arena.contains((layer, 0, e))
                && arena.contains((layer, 1, e))
                && arena.contains((layer, 2, e)))
        })
        .collect();
    banks.pin_route(&missing);
    // Prefetch overlaps the fault-in with the shared-expert launches queued
    // above (the dwell after `route()`), instead of stalling before them.
    // Magnitude orders it the same way: issue the transfer hint, then queue
    // independent compute while pages land.
    tracing::trace_span!("moe_prefetch").in_scope(|| banks.prefetch(&missing))?;
    let (pending, resolved) =
        tracing::trace_span!("moe_resolve").in_scope(|| -> Result<_, String> {
            let mut pending: Vec<(usize, &[u8])> = Vec::new();
            let mut resolved: Vec<Resolved> = Vec::with_capacity(r.experts.len());
            for (&expert, &weight) in r.experts.iter().zip(r.weights.iter()) {
                let (gate_group, gate_slice) = banks.gate.locate(expert)?;
                let (gate_kind, gate_slot, gate_bytes) =
                    cached_weight_pending(arena, (layer, 0, expert), gate_group, expert)?;
                let (up_group, up_slice) = banks.up.locate(expert)?;
                let (up_kind, up_slot, up_bytes) =
                    cached_weight_pending(arena, (layer, 1, expert), up_group, expert)?;
                let (down_group, down_slice) = banks.down.locate(expert)?;
                let (down_kind, down_slot, down_bytes) =
                    cached_weight_pending(arena, (layer, 2, expert), down_group, expert)?;
                if let Some(bytes) = gate_bytes {
                    pending.push((gate_slot, bytes));
                }
                if let Some(bytes) = up_bytes {
                    pending.push((up_slot, bytes));
                }
                if let Some(bytes) = down_bytes {
                    pending.push((down_slot, bytes));
                }
                let scale_ref = |group: &crate::experts::ExpertGroup,
                                 expert: usize,
                                 dense: &mut DenseCache|
                 -> Option<ScaleRef> {
                    let s = group.scales();
                    (!s.is_empty()).then(|| ScaleRef {
                        tensor: dense.get(&device, s),
                        len: s.len(),
                        base1: group.scale_offset(expert).expect("scaled expert") + 1,
                    })
                };
                let gate_scale = scale_ref(gate_group, expert, dense);
                let up_scale = scale_ref(up_group, expert, dense);
                let down_scale = scale_ref(down_group, expert, dense);
                resolved.push(Resolved {
                    gate_kind,
                    gate_slot,
                    gate_rows: gate_slice.rows,
                    gate_cols: gate_slice.cols,
                    gate_scale,
                    up_kind,
                    up_slot,
                    up_rows: up_slice.rows,
                    up_cols: up_slice.cols,
                    up_scale,
                    down_kind,
                    down_slot,
                    down_rows: down_slice.rows,
                    down_cols: down_slice.cols,
                    down_scale,
                    weight,
                });
            }
            Ok((pending, resolved))
        })?;
    let arena_cubes = arena.arena_cubes();
    let mut routed = backend::zero(backend::alloc_f32(&device, w.n_embd), w.n_embd);
    let _ls = tracing::trace_span!("moe_launch").entered();
    tracing::trace_span!("moe_flush").in_scope(|| arena.flush_pending(&pending));
    let n_exp = resolved.len();
    let iq_kind = |k: u32| matches!(k, 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29);
    let batched = n_exp > 0
        && arena.single_chunk().is_some()
        && resolved.iter().all(|r| {
            iq_kind(r.gate_kind)
                && iq_kind(r.up_kind)
                && iq_kind(r.down_kind)
                && r.gate_kind == resolved[0].gate_kind
                && r.up_kind == resolved[0].up_kind
                && r.down_kind == resolved[0].down_kind
                && r.gate_rows == w.n_ff
                && r.gate_cols == w.n_embd
                && r.up_rows == w.n_ff
                && r.up_cols == w.n_embd
                && r.down_rows == w.n_embd
                && r.down_cols == w.n_ff
        });
    if batched {
        // Expert-group batching: one launch for all experts' gate, one for up,
        // one for down, reading each expert's slice through the arena slot
        // table instead of 24 launches per layer.
        let arena_w = arena.single_chunk().expect("batched requires one chunk");
        let slot_bytes = arena.slot_bytes_of(0);
        let slots_u32 = |pick: fn(&Resolved) -> usize| {
            backend::upload_u32(
                &device,
                &resolved.iter().map(|r| pick(r) as u32).collect::<Vec<_>>(),
            )
        };
        let gate_slots = slots_u32(|r| r.gate_slot);
        let up_slots = slots_u32(|r| r.up_slot);
        let down_slots = slots_u32(|r| r.down_slot);
        let gate = backend::matvec_iq_slots(
            resolved[0].gate_kind,
            arena_w.clone(),
            gate_slots,
            slot_bytes,
            qx.clone(),
            qs.clone(),
            backend::alloc_f32(&device, n_exp * w.n_ff),
            n_exp,
            w.n_ff,
            w.n_embd,
            0,
        );
        let up = backend::matvec_iq_slots(
            resolved[0].up_kind,
            arena_w.clone(),
            up_slots,
            slot_bytes,
            qx.clone(),
            qs.clone(),
            backend::alloc_f32(&device, n_exp * w.n_ff),
            n_exp,
            w.n_ff,
            w.n_embd,
            0,
        );
        let act = backend::swiglu(gate, up);
        let (qa, qas) = q8(&device, &act, n_exp * w.n_ff)?;
        let down = backend::matvec_iq_slots(
            resolved[0].down_kind,
            arena_w.clone(),
            down_slots,
            slot_bytes,
            qa.clone(),
            qas.clone(),
            backend::alloc_f32(&device, n_exp * w.n_embd),
            n_exp,
            w.n_embd,
            w.n_ff,
            w.n_ff,
        );
        routed = backend::axpy_rows(
            routed,
            down,
            backend::upload_f32(
                &device,
                &resolved.iter().map(|r| r.weight).collect::<Vec<_>>(),
            ),
            n_exp,
            w.n_embd,
        );
    } else {
        for res in &resolved {
            let gate = launch_expert(
                res.gate_kind,
                arena.view_of_slot_cube(&arena_cubes, res.gate_slot),
                res.gate_scale.as_ref(),
                x_t,
                &ys,
                &qx,
                &qs,
                res.gate_rows,
                res.gate_cols,
            );
            let up = launch_expert(
                res.up_kind,
                arena.view_of_slot_cube(&arena_cubes, res.up_slot),
                res.up_scale.as_ref(),
                x_t,
                &ys,
                &qx,
                &qs,
                res.up_rows,
                res.up_cols,
            );
            let act = backend::swiglu(gate, up);
            let (qa, qas) = q8(&device, &act, w.n_ff)?;
            let down = launch_expert(
                res.down_kind,
                arena.view_of_slot_cube(&arena_cubes, res.down_slot),
                res.down_scale.as_ref(),
                &act,
                &ys,
                &qa,
                &qas,
                res.down_rows,
                res.down_cols,
            );
            routed = backend::axpy(routed, down, res.weight, w.n_embd);
        }
    }
    drop(_ls);
    // The gate is folded into the last add: the routed sum, the shared expert
    // and the gate scalar stay on the device for the caller's combine.
    Ok(backend::gated_add(routed, shared, glyph, w.n_embd))
}

/// Runs one grouped matmul per active expert for one projection. `groups` is
/// `(pair_start, n_tokens)` per compacted expert, in the order the expert
/// slices were staged, so expert `j`'s weight sits at `slab_base + j * slice_bytes`.
/// `by_pair` selects the activation-row mapping: 0 = `pair / n_used` (gate
/// and up share the token's activation), 1 = `pair` (down reads the pair's
/// swiglu activation).
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, level = "debug", fields(experts = groups.len()), err)]
fn prefill_expert_projection(
    kind: u32,
    stage: &backend::Tensor<1>,
    w_words: usize,
    slab_base: usize,
    slice_bytes: usize,
    scale: Option<&(backend::Tensor<1>, usize)>,
    scale_bases: &[usize],
    groups: &[(usize, usize)],
    y: &backend::Tensor<1>,
    ys: &backend::Tensor<1>,
    pairs: &backend::Tensor<1>,
    pairs_len: usize,
    out: &backend::Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m_pairs: usize,
    by_pair: u32,
    n_used: usize,
) -> Result<(), String> {
    let is_iq = matches!(kind, 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29);
    let is_eq = (10101..=10108).contains(&kind);
    if kind != 12 && !is_iq && !is_eq {
        return Err(format!(
            "prefill has no grouped matmul for expert codec {kind}"
        ));
    }
    if is_eq && scale.is_some() && scale_bases.len() != groups.len() {
        return Err(format!(
            "{} expert scale offsets for {} groups",
            scale_bases.len(),
            groups.len()
        ));
    }
    for (j, &(pair_start, n_tokens)) in groups.iter().enumerate() {
        let w_base = slab_base + j * slice_bytes;
        // Every kernel addresses weights by byte offset (`word_at` divides
        // internally); only the Q4_K launch rescales to 16-byte vectors.
        if kind == 21
            && !std::env::var("HOSHINO_NO_IQ3S_MM").is_ok_and(|v| v != "0")
            && out_dim.is_multiple_of(2)
            && in_dim.is_multiple_of(256)
            && out_dim > 0
            && in_dim > 0
        {
            // Decode a weight block once and dot it against the whole token
            // group: 8 tokens per decode, 32 row pairs per workgroup. The
            // backend picks packed mad24 or plain int32 multiplies.
            let _ = backend::iq3s_expert_mm_at(
                stage.clone(),
                w_words,
                w_base,
                y.clone(),
                ys.clone(),
                out.clone(),
                out_dim,
                in_dim,
                n_tokens,
                pair_start * out_dim,
                pair_start * in_dim,
            );
        } else if kind == 12 {
            let _ = backend::matmul_q4k_grouped(
                stage.clone(),
                w_words,
                y.clone(),
                ys.clone(),
                pairs.clone(),
                pairs_len,
                out.clone(),
                out_dim,
                in_dim,
                pair_start,
                n_tokens,
                m_pairs,
                w_base,
                by_pair,
                n_used,
            );
        } else if is_eq {
            let (st, slen, base1) = match scale {
                Some((s, len)) => (s.clone(), *len, scale_bases[j]),
                None => (stage.clone(), 0usize, 0usize),
            };
            let _ = backend::matmul_eq_grouped(
                kind,
                stage.clone(),
                w_words,
                st,
                slen,
                base1,
                y.clone(),
                ys.clone(),
                pairs.clone(),
                pairs_len,
                out.clone(),
                out_dim,
                in_dim,
                pair_start,
                n_tokens,
                m_pairs,
                w_base,
                by_pair,
                n_used,
            );
        } else {
            let _ = backend::matmul_iq_grouped(
                kind,
                stage.clone(),
                w_words,
                y.clone(),
                ys.clone(),
                pairs.clone(),
                pairs_len,
                out.clone(),
                out_dim,
                in_dim,
                pair_start,
                n_tokens,
                m_pairs,
                w_base,
                by_pair,
                n_used,
            );
        }
    }
    Ok(())
}

/// The used experts' slices of a batch, contiguous when the batch is full and
/// compacted otherwise.
fn select_slab<'a>(
    slab: &'a [u8],
    slice_bytes: usize,
    e0: usize,
    e1: usize,
    active: &[usize],
) -> std::borrow::Cow<'a, [u8]> {
    if active.len() == e1 - e0 {
        std::borrow::Cow::Borrowed(&slab[e0 * slice_bytes..e1 * slice_bytes])
    } else {
        let mut v = Vec::with_capacity(active.len() * slice_bytes);
        for &e in active {
            let s = e * slice_bytes;
            v.extend_from_slice(&slab[s..s + slice_bytes]);
        }
        std::borrow::Cow::Owned(v)
    }
}

/// Writes `src` into the staging tensor at byte `base` in 256 KiB pieces:
/// cubecl's write path runs near 5 GB/s at 256 KiB and near 0.5 GB/s at
/// hundreds of megabytes, so the expert batches stay on the small-write path.
fn stage_slab(stage: &backend::Tensor<1>, base: usize, src: &[u8]) {
    const PIECE: usize = 256 * 1024;
    let mut off = 0usize;
    while off < src.len() {
        let n = PIECE.min(src.len() - off);
        backend::write_owned_at(stage, base + off, src[off..off + n].to_vec());
        off += n;
    }
}

fn stage_slabs(stage: &backend::Tensor<1>, parts: &[(usize, &[u8])]) {
    const PIECE: usize = 256 * 1024;
    let count: usize = parts.iter().map(|(_, s)| s.len().div_ceil(PIECE)).sum();
    let mut items: Vec<(usize, Vec<u8>)> = Vec::with_capacity(count);
    for &(base, src) in parts {
        let mut off = 0usize;
        while off < src.len() {
            let n = PIECE.min(src.len() - off);
            items.push((base + off, src[off..off + n].to_vec()));
            off += n;
        }
    }
    backend::write_owned_at_many(stage, items);
}

/// Grows the reusable staging tensor when a batch needs more words.
fn ensure_stage(
    stage: &mut Option<backend::Tensor<1>>,
    device: &burn::tensor::Device,
    words: usize,
) -> backend::Tensor<1> {
    match stage {
        Some(t) if t.dims()[0] >= words => t.clone(),
        _ => {
            let t = backend::alloc_f32(device, words);
            *stage = Some(t.clone());
            t
        }
    }
}

/// Experts in `e0..e1` that received at least one routed pair.
fn batch_active(starts: &[usize], e0: usize, e1: usize) -> Vec<usize> {
    (e0..e1).filter(|&e| starts[e + 1] > starts[e]).collect()
}

/// Pair range and length for each active expert, in CSR order.
fn batch_groups(active: &[usize], starts: &[usize]) -> Vec<(usize, usize)> {
    active
        .iter()
        .map(|&e| (starts[e], starts[e + 1] - starts[e]))
        .collect()
}

/// Per-expert scale-row bases for a scaled bank; empty when unscaled.
fn batch_scale_bases(active: &[usize], bank: &ExpertBank, scaled: bool) -> Vec<usize> {
    if !scaled {
        return Vec::new();
    }
    active
        .iter()
        .map(|&e| bank.lo.scale_offset(e).expect("scaled expert") + 1)
        .collect()
}

/// Stages the active experts of one batch into the reusable device buffer,
/// each projection 16-byte aligned, and returns the buffer with each
/// projection's byte base and the buffer's length in words.
fn stage_expert_batch(
    stage: &mut Option<backend::Tensor<1>>,
    device: &burn::tensor::Device,
    parts: &[(&[u8], usize)],
    e0: usize,
    e1: usize,
    active: &[usize],
) -> (backend::Tensor<1>, Vec<usize>, usize) {
    let cows: Vec<_> = parts
        .iter()
        .map(|&(slab, slice_bytes)| select_slab(slab, slice_bytes, e0, e1, active))
        .collect();
    let mut base = 0usize;
    let mut bases = Vec::with_capacity(cows.len());
    for c in &cows {
        bases.push(base);
        base += c.len().next_multiple_of(16);
    }
    let words = base / 4 + 1;
    let t = ensure_stage(stage, device, words);
    for (c, &b) in cows.iter().zip(bases.iter()) {
        stage_slab(&t, b, c);
    }
    (t, bases, words)
}

/// Router matmul + device-side top-k: selects the n_used largest logits per
/// token on the GPU. Returns the expert indices tensor (still on device) and
/// softmax weights. The caller reads back the indices when convenient, so
/// other GPU work (like the shared expert) can overlap with the top-k kernel.
#[tracing::instrument(skip_all, level = "debug", fields(tokens = n), err)]
fn moe_prefill_router_queue(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    x_t: &backend::Tensor<1>,
    w: &MoeWeights,
    n: usize,
) -> Result<backend::Tensor<1>, String> {
    let router_w =
        tracing::trace_span!("router_weights").in_scope(|| dense.get(device, &w.router[..]));
    // Fence before the launch so the span below times only the router GEMM and
    // not the previous layer's queued work draining with it.
    let sync = std::env::var("HOSHINO_SYNC_STAGES").is_ok();
    if sync {
        tracing::trace_span!("pre_router_sync").in_scope(backend::sync);
    }
    let logits = tracing::trace_span!("router_matmul").in_scope(|| {
        backend::matmul_f32(
            router_w,
            x_t.clone(),
            backend::alloc_f32(device, n * w.n_expert),
            w.n_expert,
            w.n_embd,
            n,
        )
    });
    if sync {
        tracing::trace_span!("router_gemm_sync").in_scope(backend::sync);
    }
    Ok(logits)
}

/// Routes every token on the host with the reference `route`, so prefill picks
/// the same experts decode does, and leaves the renormalized weights on the
/// device for the combine.
#[tracing::instrument(skip_all, level = "debug", fields(tokens = n), err)]
fn moe_prefill_router_topk_readback(
    logits: &backend::Tensor<1>,
    n: usize,
    n_expert: usize,
    n_used: usize,
    device: &burn::tensor::Device,
) -> Result<(Vec<u32>, backend::Tensor<1>), String> {
    let host = tracing::trace_span!("router_logits_read")
        .in_scope(|| backend::read_f32(logits, n * n_expert))?;
    let mut ids = Vec::with_capacity(n * n_used);
    let mut weights = Vec::with_capacity(n * n_used);
    for t in 0..n {
        let r = route(&host[t * n_expert..(t + 1) * n_expert], n_used)?;
        ids.extend(r.experts.iter().map(|&e| e as u32));
        weights.extend(r.weights);
    }
    let weights_t = backend::upload_f32(device, &weights);
    Ok((ids, weights_t))
}

/// Builds the pair CSR from device-selected expert indices. Pairs are sorted
/// by expert so one grouped launch per expert takes its whole token list.
/// The softmax weights are already on device from the top-k kernel.
#[tracing::instrument(skip_all, level = "debug", fields(tokens = n), err)]
fn moe_prefill_route_csr_from_ids(
    expert_ids: &[u32],
    n: usize,
    n_used: usize,
    w: &MoeWeights,
    device: &burn::tensor::Device,
    weights_t: backend::Tensor<1>,
) -> Result<(backend::Tensor<1>, backend::Tensor<1>, Vec<usize>, Vec<u32>), String> {
    let m_pairs = n * n_used;
    let mut starts = vec![0usize; w.n_expert + 1];
    for &e in expert_ids {
        starts[e as usize + 1] += 1;
    }
    for e in 0..w.n_expert {
        starts[e + 1] += starts[e];
    }
    let mut cursor = starts.clone();
    let mut sorted = vec![0u32; m_pairs];
    for (p, &e) in expert_ids.iter().enumerate() {
        let e = e as usize;
        sorted[cursor[e]] = p as u32;
        cursor[e] += 1;
    }
    let pairs_t = backend::upload_u32(device, &sorted);
    Ok((pairs_t, weights_t, starts, sorted))
}

/// Shared expert and its router head through the prefill matmul.
#[tracing::instrument(skip_all, level = "debug", fields(tokens = n), err)]
fn moe_prefill_shared_expert(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    x_t: &backend::Tensor<1>,
    w: &MoeWeights,
    q8x: &(backend::Tensor<1>, backend::Tensor<1>),
    n: usize,
) -> Result<(backend::Tensor<1>, backend::Tensor<1>), String> {
    let ne = w.n_embd;
    if w.n_ff_shexp == 0 {
        let shared = backend::zero(backend::alloc_f32(device, n * ne), n * ne);
        let glyph = backend::zero(backend::alloc_f32(device, n), n);
        return Ok((shared, glyph));
    }
    let gate = dense.matmul_q(device, &w.shexp_gate, x_t, Some(q8x), w.n_ff_shexp, ne, n);
    let up = dense.matmul_q(device, &w.shexp_up, x_t, Some(q8x), w.n_ff_shexp, ne, n);
    let act = backend::alloc_f32(device, n * w.n_ff_shexp);
    let act = backend::swiglu_into(gate, up, act, n * w.n_ff_shexp);
    let shared = dense.matmul_q(device, &w.shexp_down, &act, None, ne, w.n_ff_shexp, n);
    let gw = dense.get(device, &w.router_shexp[..]);
    let glyph = backend::matmul_f32(gw, x_t.clone(), backend::alloc_f32(device, n), 1, ne, n);
    Ok((shared, glyph))
}

/// Batched prefill FFN with every routed expert on the device.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, level = "trace", fields(tokens = n), err)]
pub fn moe_ffn_prefill(
    x_t: &backend::Tensor<1>,
    n: usize,
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
    layer: usize,
    arena: &ExpertArena,
    dense: &mut DenseCache,
    stage: &mut Option<backend::Tensor<1>>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Option<backend::Tensor<1>>, String> {
    moe_prefill_impl(
        x_t,
        n,
        w,
        banks,
        n_used,
        Some((layer, arena)),
        dense,
        stage,
        cancel,
    )
}

/// Batched prefill FFN for a layer whose routed experts live in host RAM: the
/// same grouped launches, with each expert batch staged to the device instead
/// of read from a resident slab.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, level = "trace", fields(tokens = n), err)]
pub fn moe_ffn_prefill_host(
    x_t: &backend::Tensor<1>,
    n: usize,
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
    dense: &mut DenseCache,
    stage: &mut Option<backend::Tensor<1>>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Option<backend::Tensor<1>>, String> {
    moe_prefill_impl(x_t, n, w, banks, n_used, None, dense, stage, cancel)
}

/// CPU-batched MoE prefill: expert projections run on the CPU straight from the
/// mmap'd weights, so no expert bytes cross PCIe. Only viable once the decode is
/// vectorized; with the scalar IQ decode it measured 4x slower than the device
/// path (23.5 s vs 5.5 s per 241-token Qwen4 prefill).
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, level = "trace", fields(tokens = n), err)]
pub fn moe_ffn_prefill_cpu(
    x_t: &backend::Tensor<1>,
    n: usize,
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
    dense: &mut DenseCache,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Option<backend::Tensor<1>>, String> {
    let device = backend::vulkan_device();
    let ne = w.n_embd;
    if n == 0 || x_t.dims()[0] != n * ne {
        return Err(format!(
            "FFN prefill reads {n} x {ne}, input has {}",
            x_t.dims()[0]
        ));
    }
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }

    // Read input activations from device to host.
    let x_host =
        tracing::trace_span!("cpu_moe_read_input").in_scope(|| backend::read_f32(x_t, n * ne))?;

    // Router matmul on device (small, fast).
    let logits = moe_prefill_router_queue(&device, dense, x_t, w, n)?;

    // Shared expert on device (small, fast).
    let (qy, qys) = crate::arch::dense::q8_activation_batch(&device, x_t, n * ne);
    let q8x = (qy, qys);
    let (shared_t, glyph_t) = moe_prefill_shared_expert(&device, dense, x_t, w, &q8x, n)?;

    // Read logits back and route on host.
    let (expert_ids, weights) =
        tracing::trace_span!("cpu_moe_route").in_scope(|| -> Result<_, String> {
            let host = backend::read_f32(&logits, n * w.n_expert)?;
            let mut ids = Vec::with_capacity(n * n_used);
            let mut weights = Vec::with_capacity(n * n_used);
            for t in 0..n {
                let r = route(&host[t * w.n_expert..(t + 1) * w.n_expert], n_used)?;
                ids.extend(r.experts.iter().map(|&e| e as u32));
                weights.extend(r.weights);
            }
            Ok((ids, weights))
        })?;

    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }

    // Build CSR: for each expert, which pairs (token, slot) selected it.
    let m_pairs = n * n_used;
    let mut starts = vec![0usize; w.n_expert + 1];
    for &e in &expert_ids {
        starts[e as usize + 1] += 1;
    }
    for e in 0..w.n_expert {
        starts[e + 1] += starts[e];
    }
    let mut cursor = starts.clone();
    let mut sorted = vec![0u32; m_pairs];
    for (p, &e) in expert_ids.iter().enumerate() {
        let e = e as usize;
        sorted[cursor[e]] = p as u32;
        cursor[e] += 1;
    }

    // Run expert projections on CPU. IQ3_S weights go through the int8
    // matmul: one weight decode shared by every token that picked the expert,
    // which is the same tiling the device kernel uses. Any other codec falls
    // back to decoding to f32 and a SIMD matvec per token.
    let routed_host =
        tracing::trace_span!("cpu_moe_experts").in_scope(|| -> Result<Vec<f32>, String> {
            use rayon::prelude::*;
            let n_ff = w.n_ff;
            let groups_ne = ne / hoshino_num::blocks::iq3s_cpu::Q8_GROUP;
            let mut xq = vec![0i8; n * ne];
            let mut xd = vec![0f32; n * groups_ne];
            let mut xrow = vec![0f32; ne];
            for token in 0..n {
                hoshino_num::blocks::iq3s_cpu::quantize_q8(
                    &x_host[token * ne..(token + 1) * ne],
                    &mut xq[token * ne..(token + 1) * ne],
                    &mut xd[token * groups_ne..(token + 1) * groups_ne],
                );
            }
            let _ = &mut xrow;

            let contributions: Result<Vec<Vec<(usize, Vec<f32>)>>, String> = (0..w.n_expert)
                .into_par_iter()
                .map(|e| -> Result<Vec<(usize, Vec<f32>)>, String> {
                    let pair_start = starts[e];
                    let pair_end = starts[e + 1];
                    if pair_start == pair_end {
                        return Ok(Vec::new());
                    }

                    let (_, gate_slice) = banks.gate.locate(e)?;
                    let (_, up_slice) = banks.up.locate(e)?;
                    let (_, down_slice) = banks.down.locate(e)?;
                    let gate_bytes = banks.gate.bytes(e)?;
                    let up_bytes = banks.up.bytes(e)?;
                    let down_bytes = banks.down.bytes(e)?;

                    let iq3s = gate_slice.kind == 21
                        && up_slice.kind == 21
                        && down_slice.kind == 21
                        && ne % 256 == 0
                        && n_ff % 256 == 0;
                    if iq3s {
                        let pairs = &sorted[pair_start..pair_end];
                        let tokens: Vec<usize> =
                            pairs.iter().map(|&p| p as usize / n_used).collect();
                        let mut sub_q = vec![0i8; tokens.len() * ne];
                        let mut sub_d = vec![0f32; tokens.len() * groups_ne];
                        for (i, &t) in tokens.iter().enumerate() {
                            sub_q[i * ne..(i + 1) * ne].copy_from_slice(&xq[t * ne..(t + 1) * ne]);
                            sub_d[i * groups_ne..(i + 1) * groups_ne]
                                .copy_from_slice(&xd[t * groups_ne..(t + 1) * groups_ne]);
                        }
                        let mut gate = vec![0f32; tokens.len() * n_ff];
                        let mut up = vec![0f32; tokens.len() * n_ff];
                        hoshino_num::blocks::iq3s_cpu::matmul_iq3s_q8(
                            gate_bytes,
                            &sub_q,
                            &sub_d,
                            &mut gate,
                            n_ff,
                            ne,
                            tokens.len(),
                        )?;
                        hoshino_num::blocks::iq3s_cpu::matmul_iq3s_q8(
                            up_bytes,
                            &sub_q,
                            &sub_d,
                            &mut up,
                            n_ff,
                            ne,
                            tokens.len(),
                        )?;
                        let mut act = vec![0f32; tokens.len() * n_ff];
                        for i in 0..act.len() {
                            let g = gate[i];
                            act[i] = g / (1.0 + (-g).exp()) * up[i];
                        }
                        let groups_ff = n_ff / hoshino_num::blocks::iq3s_cpu::Q8_GROUP;
                        let mut aq = vec![0i8; act.len()];
                        let mut ad = vec![0f32; tokens.len() * groups_ff];
                        for i in 0..tokens.len() {
                            hoshino_num::blocks::iq3s_cpu::quantize_q8(
                                &act[i * n_ff..(i + 1) * n_ff],
                                &mut aq[i * n_ff..(i + 1) * n_ff],
                                &mut ad[i * groups_ff..(i + 1) * groups_ff],
                            );
                        }
                        let mut down = vec![0f32; tokens.len() * ne];
                        hoshino_num::blocks::iq3s_cpu::matmul_iq3s_q8(
                            down_bytes,
                            &aq,
                            &ad,
                            &mut down,
                            ne,
                            n_ff,
                            tokens.len(),
                        )?;
                        let mut out = Vec::with_capacity(tokens.len());
                        for (i, &token) in tokens.iter().enumerate() {
                            let weight = weights[pair_start + i];
                            let row = &down[i * ne..(i + 1) * ne];
                            out.push((token, row.iter().map(|v| v * weight).collect()));
                        }
                        return Ok(out);
                    }

                    // Decode full expert matrices to f32 (once per expert).
                    let gate_mat = hoshino_num::dequant_row(
                        gate_slice.kind,
                        gate_bytes,
                        gate_slice.rows * gate_slice.cols,
                    )
                    .map_err(|e| format!("gate decode: {e}"))?;
                    let up_mat = hoshino_num::dequant_row(
                        up_slice.kind,
                        up_bytes,
                        up_slice.rows * up_slice.cols,
                    )
                    .map_err(|e| format!("up decode: {e}"))?;
                    let down_mat = hoshino_num::dequant_row(
                        down_slice.kind,
                        down_bytes,
                        down_slice.rows * down_slice.cols,
                    )
                    .map_err(|e| format!("down decode: {e}"))?;

                    let mut gate = vec![0.0f32; n_ff];
                    let mut up = vec![0.0f32; n_ff];
                    let mut act = vec![0.0f32; n_ff];
                    let mut down = vec![0.0f32; ne];
                    let mut out = Vec::with_capacity(pair_end - pair_start);

                    for p in pair_start..pair_end {
                        let pair_idx = sorted[p] as usize;
                        let token = pair_idx / n_used;
                        let weight = weights[pair_idx];
                        let x = &x_host[token * ne..(token + 1) * ne];

                        // Use fast SIMD f32 matvec on decoded weights.
                        matvec_f32(&gate_mat, x, &mut gate, gate_slice.rows, gate_slice.cols);
                        matvec_f32(&up_mat, x, &mut up, up_slice.rows, up_slice.cols);
                        for i in 0..n_ff {
                            let g = gate[i];
                            act[i] = g / (1.0 + (-g).exp()) * up[i];
                        }
                        matvec_f32(&down_mat, &act, &mut down, down_slice.rows, down_slice.cols);

                        let weighted: Vec<f32> = down.iter().map(|&v| weight * v).collect();
                        out.push((token, weighted));
                    }
                    Ok(out)
                })
                .collect();

            let contributions = contributions?;
            let mut routed = vec![0.0f32; n * ne];
            for expert_out in &contributions {
                for &(token, ref weighted) in expert_out {
                    for i in 0..ne {
                        routed[token * ne + i] += weighted[i];
                    }
                }
            }
            Ok(routed)
        })?;

    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }

    // Read shared expert output from device.
    let shared_host = tracing::trace_span!("cpu_moe_read_shared")
        .in_scope(|| backend::read_f32(&shared_t, n * ne))?;
    let glyph_host =
        tracing::trace_span!("cpu_moe_read_glyph").in_scope(|| backend::read_f32(&glyph_t, n))?;

    // Combine: routed + shared * sigmoid(glyph).
    let out_host = tracing::trace_span!("cpu_moe_combine").in_scope(|| {
        let mut out = vec![0.0f32; n * ne];
        for t in 0..n {
            let g = glyph_host[t];
            let s = 1.0 / (1.0 + (-g).exp());
            for i in 0..ne {
                let idx = t * ne + i;
                out[idx] = routed_host[idx] + shared_host[idx] * s;
            }
        }
        out
    });

    // Upload result to device.
    let out_t = backend::upload_f32(&device, &out_host);
    Ok(Some(out_t))
}

/// Batched prefill FFN: every token's route over the whole chunk, the experts
/// grouped by expert so each expert's weights are read once for all tokens
/// that picked it. The layer's expert tensors are streamed through a reusable
/// device staging buffer in expert batches, which is why the whole prompt's
/// tokens are processed together rather than one 256-token chunk at a time.
#[allow(clippy::too_many_arguments)]
fn moe_prefill_impl(
    x_t: &backend::Tensor<1>,
    n: usize,
    w: &MoeWeights,
    banks: &MoeBanks,
    n_used: usize,
    gpu: Option<(usize, &ExpertArena)>,
    dense: &mut DenseCache,
    stage: &mut Option<backend::Tensor<1>>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Option<backend::Tensor<1>>, String> {
    let ne = w.n_embd;
    if n == 0 || x_t.dims()[0] != n * ne {
        return Err(format!(
            "FFN prefill reads {n} x {ne}, input has {}",
            x_t.dims()[0]
        ));
    }
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }
    let device = backend::vulkan_device();
    let m_pairs = n * n_used;
    let (qy, qys) = crate::arch::dense::q8_activation_batch(&device, x_t, n * ne);
    let q8x = (qy, qys);

    // Router matmul: queue it, defer the readback so the shared expert can
    // overlap with the router GEMM.
    let logits = moe_prefill_router_queue(&device, dense, x_t, w, n)?;

    // Shared expert: Q8_0 projections through the prefill matmul. Queued
    // before the top-k readback so the GPU stays busy while we wait.
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }
    let (shared, glyph) = moe_prefill_shared_expert(&device, dense, x_t, w, &q8x, n)?;

    // Now read the logits back (the sync point, with the shared expert matmul
    // already queued behind them) and route on the host.
    let (expert_ids, weights_t) =
        moe_prefill_router_topk_readback(&logits, n, w.n_expert, n_used, &device)?;

    // Build the pair CSR from device-selected expert indices.
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }
    let (pairs_t, weights_t, starts, sorted) =
        moe_prefill_route_csr_from_ids(&expert_ids, n, n_used, w, &device, weights_t)?;
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }

    // The three expert tensors are contiguous in expert order (no split-codec
    // map): stage all of them once in the reusable device buffer.
    let (_, gate_slice) = banks.gate.locate(0)?;
    let (_, up_slice) = banks.up.locate(0)?;
    let (_, down_slice) = banks.down.locate(0)?;
    if gate_slice.rows != w.n_ff
        || gate_slice.cols != ne
        || up_slice.rows != w.n_ff
        || up_slice.cols != ne
        || down_slice.rows != ne
        || down_slice.cols != w.n_ff
    {
        return Err("expert bank geometry does not match the layer FFN".into());
    }
    let gate_slab = banks
        .gate
        .whole_slab()
        .ok_or("prefill needs unified expert banks (no split-codec map)")?;
    let up_slab = banks
        .up
        .whole_slab()
        .ok_or("prefill needs unified expert banks (no split-codec map)")?;
    let down_slab = banks
        .down
        .whole_slab()
        .ok_or("prefill needs unified expert banks (no split-codec map)")?;
    let gate_out = backend::alloc_f32(&device, m_pairs * w.n_ff);
    let up_out = backend::alloc_f32(&device, m_pairs * w.n_ff);
    let act = backend::alloc_f32(&device, m_pairs * w.n_ff);
    let down_out = backend::alloc_f32(&device, m_pairs * ne);

    let gate_scale_tbl = if banks.gate.lo.scales().is_empty() {
        None
    } else {
        let s = banks.gate.lo.scales();
        Some((dense.get(&device, s), s.len()))
    };
    let up_scale_tbl = if banks.up.lo.scales().is_empty() {
        None
    } else {
        let s = banks.up.lo.scales();
        Some((dense.get(&device, s), s.len()))
    };
    let down_scale_tbl = if banks.down.lo.scales().is_empty() {
        None
    } else {
        let s = banks.down.lo.scales();
        Some((dense.get(&device, s), s.len()))
    };

    let eq1_fast = gate_slice.kind == 10101
        && up_slice.kind == 10101
        && down_slice.kind == 10101
        && backend::eq1_group_fma_covers(w.n_ff, ne)
        && backend::eq1_group_fma_covers(ne, w.n_ff)
        && gate_scale_tbl
            .as_ref()
            .is_none_or(|(_, len)| *len == w.n_expert * w.n_ff)
        && up_scale_tbl
            .as_ref()
            .is_none_or(|(_, len)| *len == w.n_expert * w.n_ff)
        && down_scale_tbl
            .as_ref()
            .is_none_or(|(_, len)| *len == w.n_expert * ne);
    // The EQ1 fast path needs the layer's experts reachable as one device
    // buffer, so a host-resident layer streams batches through the path below.
    if eq1_fast && gpu.is_some() {
        if crate::arch::cancel_requested(cancel) {
            return Ok(None);
        }
        let start_u32: Vec<u32> = starts.iter().map(|&v| v as u32).collect();
        let starts_t = backend::upload_u32(&device, &start_u32);
        let resident = gpu.and_then(|(layer, arena)| arena.resident_layer_slab(layer, w.n_expert));
        let (w_gate, g_base, g_stride, w_up, u_base, u_stride, w_down, d_base, d_stride, fallback) =
            match resident {
                Some((chunk, g_off, u_off, d_off, stride)) => (
                    chunk.clone(),
                    g_off,
                    stride,
                    chunk.clone(),
                    u_off,
                    stride,
                    chunk.clone(),
                    d_off,
                    stride,
                    None,
                ),
                None => {
                    let g_len = gate_slab.len();
                    let u_len = up_slab.len();
                    let d_len = down_slab.len();
                    let up_off = g_len.next_multiple_of(16);
                    let down_off = up_off + u_len.next_multiple_of(16);
                    let total = down_off + d_len;
                    let words = total / 4 + 1usize;
                    let stage_t = ensure_stage(stage, &device, words);
                    stage_slabs(
                        &stage_t,
                        &[(0, gate_slab), (up_off, up_slab), (down_off, down_slab)],
                    );
                    (
                        stage_t.clone(),
                        0,
                        gate_slice.bytes,
                        stage_t.clone(),
                        up_off,
                        up_slice.bytes,
                        stage_t.clone(),
                        down_off,
                        down_slice.bytes,
                        Some(stage_t),
                    )
                }
            };
        let g_scale = match &gate_scale_tbl {
            Some((t, len)) => (t.clone(), *len),
            None => (w_gate.clone(), 0usize),
        };
        let u_scale = match &up_scale_tbl {
            Some((t, len)) => (t.clone(), *len),
            None => (w_up.clone(), 0usize),
        };
        let d_scale = match &down_scale_tbl {
            Some((t, len)) => (t.clone(), *len),
            None => (w_down.clone(), 0usize),
        };
        tracing::trace_span!("moe_prefill_eq1_fast").in_scope(|| {
            let _ = backend::matmul_eq1_grouped_all(
                w_gate.clone(),
                g_scale.0,
                x_t.clone(),
                pairs_t.clone(),
                starts_t.clone(),
                gate_out.clone(),
                w.n_ff,
                ne,
                w.n_expert,
                g_stride,
                g_base,
                m_pairs,
                0,
                n_used,
            );
            let _ = backend::matmul_eq1_grouped_all(
                w_up.clone(),
                u_scale.0,
                x_t.clone(),
                pairs_t.clone(),
                starts_t.clone(),
                up_out.clone(),
                w.n_ff,
                ne,
                w.n_expert,
                u_stride,
                u_base,
                m_pairs,
                0,
                n_used,
            );
            let act = backend::swiglu_into(gate_out, up_out, act, m_pairs * w.n_ff);
            let _ = backend::matmul_eq1_grouped_all(
                w_down.clone(),
                d_scale.0,
                act,
                pairs_t.clone(),
                starts_t,
                down_out.clone(),
                ne,
                w.n_ff,
                w.n_expert,
                d_stride,
                d_base,
                m_pairs,
                1,
                n_used,
            );
        });
        let _ = fallback;
        if crate::arch::cancel_requested(cancel) {
            return Ok(None);
        }
        let routed = backend::alloc_f32(&device, n * ne);
        let routed = backend::routed_combine(routed, down_out, weights_t, n, ne, n_used);
        let out = backend::gated_add_batch(routed, shared, glyph, n, ne);
        return Ok(Some(out));
    }
    // Experts staged and launched per GEMM. 16 measured faster than 32 and than
    // staging the whole expert axis at once (5.6-6.2 s vs 6.5-6.6 s on a
    // 241-token Qwen4 prefill); the knob stays for tuning.
    let expert_batch: usize = std::env::var("HOSHINO_EXPERT_BATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&v: &usize| v > 0)
        .unwrap_or(16);
    // Gate and up for each expert batch: both projections are staged together
    // (each used expert's gate and up slices are contiguous in their own tensors).
    let gate_up_complete =
        tracing::trace_span!("moe_prefill_gate_up").in_scope(|| -> Result<bool, String> {
            for e0 in (0..w.n_expert).step_by(expert_batch) {
                if crate::arch::cancel_requested(cancel) {
                    return Ok(false);
                }
                let e1 = (e0 + expert_batch).min(w.n_expert);
                let active = batch_active(&starts, e0, e1);
                if active.is_empty() {
                    continue;
                }
                let groups = batch_groups(&active, &starts);
                let gate_bases = batch_scale_bases(&active, &banks.gate, gate_scale_tbl.is_some());
                let up_bases = batch_scale_bases(&active, &banks.up, up_scale_tbl.is_some());
                let (stage_t, bases, words) =
                    tracing::trace_span!("moe_gate_up_stage").in_scope(|| {
                        stage_expert_batch(
                            stage,
                            &device,
                            &[(gate_slab, gate_slice.bytes), (up_slab, up_slice.bytes)],
                            e0,
                            e1,
                            &active,
                        )
                    });
                prefill_expert_projection(
                    gate_slice.kind,
                    &stage_t,
                    words,
                    bases[0],
                    gate_slice.bytes,
                    gate_scale_tbl.as_ref(),
                    &gate_bases,
                    &groups,
                    &q8x.0,
                    &q8x.1,
                    &pairs_t,
                    sorted.len(),
                    &gate_out,
                    w.n_ff,
                    ne,
                    m_pairs,
                    0,
                    n_used,
                )?;
                prefill_expert_projection(
                    up_slice.kind,
                    &stage_t,
                    words,
                    bases[1],
                    up_slice.bytes,
                    up_scale_tbl.as_ref(),
                    &up_bases,
                    &groups,
                    &q8x.0,
                    &q8x.1,
                    &pairs_t,
                    sorted.len(),
                    &up_out,
                    w.n_ff,
                    ne,
                    m_pairs,
                    0,
                    n_used,
                )?;
            }
            Ok(true)
        })?;
    if !gate_up_complete {
        return Ok(None);
    }
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }
    let (act, qa, qas) = tracing::trace_span!("moe_prefill_act_q8").in_scope(|| {
        let act = backend::swiglu_into(gate_out, up_out, act, m_pairs * w.n_ff);
        let (qa, qas) = crate::arch::dense::q8_activation_batch(&device, &act, m_pairs * w.n_ff);
        (act, qa, qas)
    });
    let _ = &act;
    let down_complete =
        tracing::trace_span!("moe_prefill_down").in_scope(|| -> Result<bool, String> {
            for e0 in (0..w.n_expert).step_by(expert_batch) {
                if crate::arch::cancel_requested(cancel) {
                    return Ok(false);
                }
                let e1 = (e0 + expert_batch).min(w.n_expert);
                let active = batch_active(&starts, e0, e1);
                if active.is_empty() {
                    continue;
                }
                let groups = batch_groups(&active, &starts);
                let down_bases = batch_scale_bases(&active, &banks.down, down_scale_tbl.is_some());
                let (stage_t, bases, words) =
                    tracing::trace_span!("moe_down_stage").in_scope(|| {
                        stage_expert_batch(
                            stage,
                            &device,
                            &[(down_slab, down_slice.bytes)],
                            e0,
                            e1,
                            &active,
                        )
                    });
                prefill_expert_projection(
                    down_slice.kind,
                    &stage_t,
                    words,
                    bases[0],
                    down_slice.bytes,
                    down_scale_tbl.as_ref(),
                    &down_bases,
                    &groups,
                    &qa,
                    &qas,
                    &pairs_t,
                    sorted.len(),
                    &down_out,
                    ne,
                    w.n_ff,
                    m_pairs,
                    1,
                    n_used,
                )?;
            }
            Ok(true)
        })?;
    if !down_complete {
        return Ok(None);
    }
    if crate::arch::cancel_requested(cancel) {
        return Ok(None);
    }
    if std::env::var("HOSHINO_SYNC_STAGES").is_ok() {
        tracing::trace_span!("moe_expert_sync").in_scope(backend::sync);
    }
    let routed = backend::alloc_f32(&device, n * ne);
    let routed = backend::routed_combine(routed, down_out, weights_t, n, ne, n_used);
    let out = backend::gated_add_batch(routed, shared, glyph, n, ne);
    Ok(Some(out))
}

/// Queues the shared expert and its router head on the device. The two
/// tensors stay there so the caller can fuse them with the routed sum in one
/// readback.
fn shared_expert_launch(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    x_t: &backend::Tensor<1>,
    w: &MoeWeights,
    q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
) -> (backend::Tensor<1>, backend::Tensor<1>) {
    let gate = f32_matvec_q(
        device,
        dense,
        ys,
        &w.shexp_gate,
        x_t,
        q8,
        w.n_ff_shexp,
        w.n_embd,
    );
    let up = f32_matvec_q(
        device,
        dense,
        ys,
        &w.shexp_up,
        x_t,
        q8,
        w.n_ff_shexp,
        w.n_embd,
    );
    let act = backend::swiglu(gate, up);
    let shared = f32_matvec(
        device,
        dense,
        ys,
        &w.shexp_down,
        &act,
        w.n_embd,
        w.n_ff_shexp,
    );
    let glyph = f32_matvec_q(device, dense, ys, &w.router_shexp, x_t, q8, 1, w.n_embd);
    (shared, glyph)
}

fn f32_matvec(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec(device, w, x, ys, out_dim, in_dim)
}

#[allow(clippy::too_many_arguments)]
fn f32_matvec_q(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec_q(device, w, x, q8, ys, out_dim, in_dim)
}

/// One Q8 activation. `n` is a multiple of 32, which every expert width here is.
#[tracing::instrument(skip_all, level = "debug", fields(n))]
fn q8(
    device: &burn::tensor::Device,
    x: &backend::Tensor<1>,
    n: usize,
) -> Result<(backend::Tensor<1>, backend::Tensor<1>), String> {
    if n == 0 || !n.is_multiple_of(32) {
        return Err(format!("a Q8 activation must be a multiple of 32, got {n}"));
    }
    Ok(backend::quantize_q8(
        x.clone(),
        backend::alloc_f32(device, n),
        backend::alloc_f32(device, n / 32),
        n,
    ))
}

/// Device matvec of one packed expert. The spare word is the one a block
/// loader reads past the last byte.
fn packed_matvec(
    device: &burn::tensor::Device,
    bytes: &[u8],
    kind: u32,
    y: &backend::Tensor<1>,
    ys: &backend::Tensor<1>,
    rows: usize,
    cols: usize,
) -> Result<backend::Tensor<1>, String> {
    let w = upload_packed(device, bytes, kind, rows, cols)?;
    Ok(launch_packed(kind, w, y, ys, rows, cols))
}

fn is_trellis(kind: u32) -> bool {
    (10101..=10108).contains(&kind)
}

/// Like [`cached_weight`] but without writing: returns the assigned slot and
/// the mmap slice the caller must queue in the layer's batch (`None` on a hit).
/// The mapped file's page cache is the host-side cache: no heap copy is kept.
pub(crate) fn cached_weight_pending<'a>(
    arena: &mut ExpertArena,
    key: (usize, usize, usize),
    group: &'a crate::experts::ExpertGroup,
    expert: usize,
) -> Result<(u32, usize, Option<&'a [u8]>), String> {
    let slice = group
        .slice(expert)
        .ok_or_else(|| format!("expert {expert} is not in this group"))?;
    if let Some(slot) = arena.peek_slot(key) {
        return Ok((slice.kind, slot, None));
    }
    let bytes = group
        .bytes(expert)
        .ok_or_else(|| format!("expert {expert} is not in this group"))?;
    let slot = arena.insert_pending(key, bytes)?;
    Ok((slice.kind, slot, Some(bytes)))
}

/// The uploaded packed weight and the kind the matvec should launch. Every
/// codec the expert banks use has a device word now, so the packed bytes go
/// to the device as they are read and stay there in the slice cache.
#[tracing::instrument(skip_all, level = "debug", fields(layer, proj, expert), err)]
pub(crate) fn cached_weight(
    arena: &mut ExpertArena,
    layer: usize,
    proj: usize,
    expert: usize,
    group: &crate::experts::ExpertGroup,
) -> Result<(u32, backend::Tensor<1>), String> {
    let key = (layer, proj, expert);
    let slice = group
        .slice(expert)
        .ok_or_else(|| format!("expert {expert} is not in this group"))?;
    let bytes = group
        .bytes(expert)
        .ok_or_else(|| format!("expert {expert} is not in this group"))?;
    tracing::trace_span!("cw_arena").in_scope(|| arena.get(key, slice.kind, bytes))
}

#[tracing::instrument(skip_all, level = "debug", fields(kind, rows, cols))]
fn launch_expert(
    kind: u32,
    w: backend::Tensor<1>,
    scale: Option<&ScaleRef>,
    x: &backend::Tensor<1>,
    ys_f32: &backend::Tensor<1>,
    y: &backend::Tensor<1>,
    ys: &backend::Tensor<1>,
    rows: usize,
    cols: usize,
) -> backend::Tensor<1> {
    if kind == 0 {
        launch_packed(0, w, x, ys_f32, rows, cols)
    } else if let Some(s) = scale {
        let device = w.device();
        backend::matvec_scaled(
            kind,
            w,
            s.tensor.clone(),
            s.len,
            s.base1,
            y.clone(),
            ys.clone(),
            backend::alloc_f32(&device, rows),
            rows,
            cols,
        )
    } else {
        launch_packed(kind, w, y, ys, rows, cols)
    }
}

fn upload_packed(
    device: &burn::tensor::Device,
    bytes: &[u8],
    kind: u32,
    rows: usize,
    cols: usize,
) -> Result<backend::Tensor<1>, String> {
    let rb = row_bytes(kind, cols)
        .ok_or_else(|| format!("kind {kind} cannot pack a {cols}-wide row"))?;
    if bytes.len() < rb * rows {
        return Err(format!(
            "packed matvec has {} bytes for {rows} rows of {rb}",
            bytes.len()
        ));
    }
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(format!(
            "a packed matvec width must be a multiple of 32, got {cols}"
        ));
    }
    let mut padded = bytes[..rb * rows].to_vec();
    padded.extend_from_slice(&[0, 0, 0, 0]);
    Ok(backend::upload_bytes(device, &padded))
}

fn launch_packed(
    kind: u32,
    w: backend::Tensor<1>,
    y: &backend::Tensor<1>,
    ys: &backend::Tensor<1>,
    rows: usize,
    cols: usize,
) -> backend::Tensor<1> {
    let device = w.device();
    backend::matvec(
        kind,
        w,
        y.clone(),
        ys.clone(),
        backend::alloc_f32(&device, rows),
        rows,
        cols,
    )
}

/// The shared expert, gated by the router's second head: `sigmoid(g·x)` scales
/// a dense SwiGLU FFN. Every token takes it, so it is not part of the route.
fn shared_expert(x: &[f32], w: &MoeWeights) -> Vec<f32> {
    let mut gate = vec![0.0f32; w.n_ff_shexp];
    let mut up = vec![0.0f32; w.n_ff_shexp];
    matvec_f32(&w.shexp_gate, x, &mut gate, w.n_ff_shexp, w.n_embd);
    matvec_f32(&w.shexp_up, x, &mut up, w.n_ff_shexp, w.n_embd);
    let mut act = vec![0.0f32; w.n_ff_shexp];
    for i in 0..w.n_ff_shexp {
        let g = gate[i];
        act[i] = g / (1.0 + (-g).exp()) * up[i];
    }
    let mut out = vec![0.0f32; w.n_embd];
    matvec_f32(&w.shexp_down, &act, &mut out, w.n_embd, w.n_ff_shexp);
    let mut glyph = 0.0f32;
    for (a, b) in w.router_shexp.iter().zip(x.iter()) {
        glyph += a * b;
    }
    let s = 1.0 / (1.0 + (-glyph).exp());
    for v in out.iter_mut() {
        *v *= s;
    }
    out
}

/// `out[r] = row r of w · x`, with `w` row-major `[out_dim, in_dim]`.
fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    hoshino_num::simd::matvec_f32(w, x, out, out_dim, in_dim);
}

/// `out[r] = dequant(row r of the packed tensor) · x`.
fn matvec_packed(
    bytes: &[u8],
    kind: u32,
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    hoshino_num::dequant_matvec(kind, bytes, x, out, rows, cols)
}

fn dense(file: &GgufFile, name: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    let mut out = dequant_row(info.kind, &bytes, out_dim * in_dim)?;
    crate::arch::scale::finish(file, name, &mut out, 0)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two slots. The third insert drops the oldest, and a repeat of a
    /// resident key counts as a hit.
    #[test]
    fn a_full_upload_cache_drops_the_oldest_slice() {
        let mut cache = KeyCache::new(2);
        assert!(cache.get((0, 0, 1)).is_none());
        cache.insert((0, 0, 1), 10u32);
        cache.insert((0, 0, 2), 20u32);
        assert_eq!(cache.get((0, 0, 1)), Some(10));
        cache.insert((0, 1, 3), 30u32);
        assert_eq!(cache.len(), 2);
        assert!(cache.get((0, 0, 2)).is_none());
        assert_eq!(cache.get((0, 0, 1)), Some(10));
        assert_eq!(cache.lookups(), 4);
        assert_eq!(cache.hits(), 2);
    }

    #[test]
    fn a_decoded_cache_evicts_by_bytes() {
        let mut cache = DecodedCache::new(4 * 4 * 2);
        assert!(cache.get((0, 0, 1)).is_none());
        cache.insert((0, 0, 1), vec![1.0; 4]);
        cache.insert((0, 0, 2), vec![2.0; 4]);
        assert_eq!(cache.used_bytes(), 32);
        cache.insert((0, 0, 3), vec![3.0; 4]);
        assert_eq!(cache.used_bytes(), 32);
        assert!(cache.get((0, 0, 1)).is_none());
        assert_eq!(cache.get((0, 0, 2)).unwrap()[0], 2.0);
        assert_eq!(cache.get((0, 0, 3)).unwrap()[0], 3.0);
    }

    #[test]
    fn the_route_is_the_eight_largest_renormalized() {
        let mut logits = vec![0.0f32; 256];
        logits[3] = 5.0;
        logits[200] = 4.0;
        logits[7] = 3.0;
        let r = route(&logits, 3).unwrap();
        assert_eq!(r.experts, vec![3, 200, 7]);
        let sum: f32 = r.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights sum to {sum}");
        assert!(r.weights[0] > r.weights[1] && r.weights[1] > r.weights[2]);
    }

    #[test]
    fn a_shifted_logit_vector_routes_the_same_way() {
        // Renormalizing the selected top-k makes the whole softmax a constant
        // factor, so a shifted router decides the same route. The weights are
        // only equal up to the f32 resolution of the shift: adding 100 to a
        // logit of 14 moves it by an ulp of the sum, not of the logit.
        let logits: Vec<f32> = (0..256).map(|i| ((i * 37) % 101) as f32 / 7.0).collect();
        let shifted: Vec<f32> = logits.iter().map(|v| v + 100.0).collect();
        let a = route(&logits, 8).unwrap();
        let b = route(&shifted, 8).unwrap();
        assert_eq!(a.experts, b.experts);
        for (x, y) in a.weights.iter().zip(b.weights.iter()) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    #[test]
    fn a_tie_resolves_by_index_not_by_input_order() {
        let logits = vec![1.0f32; 16];
        let r = route(&logits, 4).unwrap();
        assert_eq!(r.experts, vec![0, 1, 2, 3]);
        assert!(r.weights.iter().all(|w| (w - 0.25).abs() < 1e-6));
    }

    #[test]
    fn a_route_that_cannot_be_filled_is_refused() {
        let err = route(&[0.0, 1.0], 8).unwrap_err();
        assert!(err.contains("cannot fill a top-8"), "{err}");
        assert!(route(&[], 0).is_err());
    }

    #[test]
    fn non_finite_logits_are_refused_rather_than_routing_to_nan() {
        let mut logits = vec![0.0f32; 8];
        logits[2] = f32::INFINITY;
        let err = route(&logits, 4).unwrap_err();
        assert!(err.contains("not finite"), "{err}");
    }

    /// Two U27 rows. The device dot is Q8, so the bound is the same relative
    /// one the codec kernel is already held to, not a bit match.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_expert_matvec_matches_the_host_dot() {
        let kind = hoshino_num::ggml::U27_1;
        let elems = 128usize;
        let rows = 2usize;
        let mut bytes = Vec::new();
        for mark in [0u8, 0xA5] {
            let mut blk = vec![0u8; 80];
            blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(1.0).to_le_bytes());
            blk[4] = mark;
            bytes.extend_from_slice(&blk);
        }
        let x: Vec<f32> = (0..elems).map(|i| i as f32 * 0.01 - 0.3).collect();
        let mut host = vec![0.0f32; rows];
        matvec_packed(&bytes, kind, &x, &mut host, rows, elems).unwrap();

        let device = backend::vulkan_device();
        let uploaded = backend::upload_f32(&device, &x);
        let (q, qs) = q8(&device, &uploaded, elems).unwrap();
        let got = packed_matvec(&device, &bytes, kind, &q, &qs, rows, elems).unwrap();
        let got = backend::read_f32(&got, rows).unwrap();
        for (r, (g, want)) in got.iter().zip(&host).enumerate() {
            let row = dequant_row(kind, &bytes[r * 80..(r + 1) * 80], elems).unwrap();
            let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs.max(1.0),
                "row {r}: device {g} vs host {want}"
            );
        }
    }

    /// The shared expert is dense f32. The device path has to match it, gate
    /// included, or the token's residual drifts before any routed expert.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_shared_expert_matches_the_host() {
        let n = 4usize;
        let ff = 4usize;
        let w = MoeWeights {
            router: vec![0.0; n].into(),
            router_shexp: vec![0.25, -0.5, 0.125, 0.0].into(),
            shexp_gate: (0..ff * n)
                .map(|i| i as f32 * 0.01)
                .collect::<Vec<_>>()
                .into(),
            shexp_up: (0..ff * n)
                .map(|i| 0.02 * i as f32 - 0.1)
                .collect::<Vec<_>>()
                .into(),
            shexp_down: (0..n * ff)
                .map(|i| 0.03 * ((i * 3) % 7) as f32)
                .collect::<Vec<_>>()
                .into(),
            n_embd: n,
            n_ff: ff,
            n_expert: 1,
            n_ff_shexp: ff,
        };
        let x = [0.5f32, -0.25, 0.75, 0.1];
        let host = shared_expert(&x, &w);
        let device = backend::vulkan_device();
        let uploaded = backend::upload_f32(&device, &x);
        let ys = backend::upload_f32(&device, &[0.0]);
        let mut dense = DenseCache::new();
        let (shared, glyph) = shared_expert_launch(&device, &mut dense, &ys, &uploaded, &w, None);
        let shared = backend::read_f32(&shared, n).unwrap();
        let glyph = backend::read_f32(&glyph, 1).unwrap();
        let s = 1.0 / (1.0 + (-glyph[0]).exp());
        for (a, b) in host.iter().zip(&shared) {
            assert!((a - b * s).abs() < 1e-4, "{host:?} vs {shared:?}");
        }
    }

    /// The last add folds the shared-expert gate into the routed sum on the
    /// device; it has to equal the host formula it replaces.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn gated_add_matches_the_host_formula() {
        let device = backend::vulkan_device();
        let routed = vec![0.1f32, -0.4, 0.0, 1.25];
        let shared = vec![0.5f32, 0.25, -0.75, 0.3];
        let glyph = vec![0.7f32];
        let out = backend::gated_add(
            backend::upload_f32(&device, &routed),
            backend::upload_f32(&device, &shared),
            backend::upload_f32(&device, &glyph),
            routed.len(),
        );
        let got = backend::read_f32(&out, routed.len()).unwrap();
        let s = 1.0 / (1.0 + (-glyph[0]).exp());
        for i in 0..routed.len() {
            let want = routed[i] + s * shared[i];
            assert!((got[i] - want).abs() < 1e-6, "{got:?} vs {want}");
        }
    }

    /// The real file: one block's FFN over a token, and the residency the
    /// prefetch buys when the same experts come back.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_routes_and_prefetches_its_experts() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let w = MoeWeights::load(&file, 0, 2048, 512, 256, 512).unwrap();
        let banks = MoeBanks::open(&file, 0).unwrap();
        let x: Vec<f32> = (0..2048)
            .map(|i| ((i * 13) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let out = moe_ffn(&x, &w, &banks, N_USED).unwrap();
        assert_eq!(out.len(), 2048);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "the FFN output has a non-finite entry"
        );
        assert!(
            out.iter().any(|v| v.abs() > 1e-6),
            "the FFN output is all zeros"
        );
        // The route is eight distinct experts, each of the 256 at most once.
        let r = route(&w.logits(&x), N_USED).unwrap();
        let mut seen = r.experts.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), N_USED);
    }

    /// What the prefetch plus the resident pool actually buy: with room for one
    /// step's eight experts in each of the three projections, every step after
    /// the first finds all 24 slices already on the device.
    #[test]
    #[ignore = "needs a Vulkan device and the T-Qwen4 GGUF"]
    fn the_real_file_keeps_a_route_resident() {
        use crate::resident::ExpertCache;
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let w = MoeWeights::load(&file, 0, 2048, 512, 256, 512).unwrap();
        let banks = MoeBanks::open(&file, 0).unwrap();
        let client = hoshino_kernels::probe_client();
        let step = N_USED * 3;
        let mut cache = ExpertCache::new(client, step);

        // 16 tokens over the same layer, the input drifting a little each step
        // the way a real hidden state does.
        let mut routed = 0u64;
        for t in 0..16usize {
            let x: Vec<f32> = (0..2048)
                .map(|i| (((i * 13 + t * 7) % 97) as f32 / 97.0) - 0.5)
                .collect();
            let r = route(&w.logits(&x), N_USED).unwrap();
            banks.prefetch(&r.experts).unwrap();
            for (proj, bank) in [&banks.gate, &banks.up, &banks.down]
                .into_iter()
                .enumerate()
            {
                for &e in &r.experts {
                    cache.get(0, proj, e, bank).unwrap();
                }
            }
            routed += r.experts.len() as u64;
        }

        let rate = cache.hit_rate();
        eprintln!(
            "routed {routed} experts over 16 steps: {} lookups, {} hits, {:.1}% hit rate, {} slices resident",
            cache.lookups(),
            cache.hits(),
            rate * 100.0,
            cache.len()
        );
        // The first step misses everything it touches; a repeat of the same key
        // later in the run hits.
        assert!(cache.lookups() > 0);
        assert!(rate > 0.0, "no routed slice ever stayed resident");
        assert!(cache.len() <= step, "the pool outgrew its budget");
    }
}
