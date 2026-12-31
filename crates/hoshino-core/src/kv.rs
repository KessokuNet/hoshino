//! Paged KV cache shared by the attention arches: KV is stored in fixed-token
//! blocks addressed through a logical-to-physical block table, as in
//! PagedAttention (Kwon et al., arXiv:2309.06180). The block table is a host
//! vec mirrored to the device; the attention kernels read keys and values
//! through it, so blocks never have to be contiguous in VRAM.

use hoshino_kernels::backend;

/// Tokens per KV block. vLLM's default (16): the paper's block-size ablation
/// (§7.2) picks 16 as large enough to use the GPU and small enough to bound
/// internal fragmentation to one block per sequence.
pub const KV_BLOCK_TOKENS: usize = 16;

/// One layer's paged KV: a fixed pool of device slots of `KV_BLOCK_TOKENS`
/// tokens, and the block table mapping logical blocks to slots.
pub struct PagedKv {
    row: usize,
    block_tokens: usize,
    block_elems: usize,
    max_slots: usize,
    tokens: usize,
    /// Logical block -> physical slot. Identity today; the kernel reads this
    /// table so eviction and slot reuse can change the mapping later.
    table: Vec<u32>,
    table_dev: backend::Tensor<1>,
    k_dev: backend::Tensor<1>,
    v_dev: backend::Tensor<1>,
}

impl PagedKv {
    pub fn new(device: &burn::tensor::Device, row: usize, max_slots: usize) -> Self {
        let block_tokens = KV_BLOCK_TOKENS;
        let block_elems = block_tokens * row;
        let max_slots = max_slots.max(1);
        Self {
            row,
            block_tokens,
            block_elems,
            max_slots,
            tokens: 0,
            table: Vec::new(),
            table_dev: backend::upload_u32(device, &[]),
            k_dev: backend::alloc_f32(device, max_slots * block_elems),
            v_dev: backend::alloc_f32(device, max_slots * block_elems),
        }
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Capacity in tokens: `max_slots * block_tokens`.
    pub fn capacity_tokens(&self) -> usize {
        self.max_slots * self.block_tokens
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn k_dev(&self) -> backend::Tensor<1> {
        self.k_dev.clone()
    }

    pub fn v_dev(&self) -> backend::Tensor<1> {
        self.v_dev.clone()
    }

    pub fn table_dev(&self) -> backend::Tensor<1> {
        self.table_dev.clone()
    }

    /// Append the key/value of position `pos` (must be `== tokens`) into the
    /// slot the block table maps its logical block to.
    pub fn push(
        &mut self,
        kn: backend::Tensor<1>,
        v: backend::Tensor<1>,
        pos: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if pos != self.tokens {
            return Err(format!(
                "paged kv: push at {pos}, cache has {} tokens",
                self.tokens
            ));
        }
        let block = pos / self.block_tokens;
        if block >= self.max_slots {
            return Err(format!(
                "paged kv: block {block} past the {}-slot budget ({} tokens)",
                self.max_slots,
                self.max_slots * self.block_tokens
            ));
        }
        if block >= self.table.len() {
            let device = self.k_dev.device();
            for b in self.table.len()..=block {
                self.table.push(b as u32);
            }
            self.table_dev = backend::upload_u32(&device, &self.table);
        }
        let slot = self.table[block] as usize;
        let p = slot * self.block_tokens + (pos % self.block_tokens);
        let (k, v) = backend::kv_store(
            kn,
            v,
            self.k_dev.clone(),
            self.v_dev.clone(),
            p,
            n_kv,
            head_dim,
            self.max_slots * self.block_tokens,
        );
        self.k_dev = k;
        self.v_dev = v;
        self.tokens = pos + 1;
        Ok(())
    }

    /// Append `count` token rows at `pos` in one launch. The block table is
    /// identity, so token `pos` sits at flat offset `pos * row` in the pool
    /// and attention reads it as one contiguous `[tokens, row]` cache.
    pub fn push_chunk(
        &mut self,
        k: backend::Tensor<1>,
        v: backend::Tensor<1>,
        pos: usize,
        count: usize,
    ) -> Result<(), String> {
        if pos != self.tokens {
            return Err(format!(
                "paged kv: chunk at {pos}, cache has {} tokens",
                self.tokens
            ));
        }
        let end = pos + count;
        if end > self.capacity_tokens() {
            return Err(format!(
                "paged kv: chunk ends at {end}, past the {}-slot budget ({} tokens)",
                self.max_slots,
                self.capacity_tokens()
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let last_block = (end - 1) / self.block_tokens;
        if last_block >= self.table.len() {
            let device = self.k_dev.device();
            for b in self.table.len()..=last_block {
                self.table.push(b as u32);
            }
            self.table_dev = backend::upload_u32(&device, &self.table);
        }
        debug_assert!(
            self.table.iter().enumerate().all(|(i, &s)| s == i as u32),
            "push_chunk assumes an identity block table"
        );
        let (k, v) = backend::kv_store_chunk(
            k,
            v,
            self.k_dev.clone(),
            self.v_dev.clone(),
            pos,
            self.row,
            count,
            self.max_slots * self.block_tokens,
        );
        self.k_dev = k;
        self.v_dev = v;
        self.tokens = end;
        Ok(())
    }

    pub fn clear(&mut self) {
        self.tokens = 0;
        self.table.clear();
    }

    /// Logical-order host copy of the first `tokens` tokens (prefix snapshot).
    pub fn flatten(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = self.tokens;
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let used_slots = self.table.iter().copied().max().unwrap_or(0) as usize + 1;
        let read_len = (used_slots * self.block_elems).min(self.max_slots * self.block_elems);
        let k = backend::read_f32_at(&self.k_dev, 0, read_len)?;
        let v = backend::read_f32_at(&self.v_dev, 0, read_len)?;
        let mut out_k = Vec::with_capacity(n * self.row);
        let mut out_v = Vec::with_capacity(n * self.row);
        for t in 0..n {
            let block = t / self.block_tokens;
            let off = t % self.block_tokens;
            let slot = self.table[block] as usize;
            let base = (slot * self.block_tokens + off) * self.row;
            out_k.extend_from_slice(&k[base..base + self.row]);
            out_v.extend_from_slice(&v[base..base + self.row]);
        }
        Ok((out_k, out_v))
    }

    /// Restore logical-order KV (prefix restore) into slots, rebuilding the
    /// block table as blocks fill.
    ///
    /// Only the blocks the prefix covers are staged and uploaded: a 200-token
    /// prefix into a 2048-token pool moves 200 tokens of KV, not the pool.
    pub fn load_flat(&mut self, k: &[f32], v: &[f32]) -> Result<(), String> {
        let tokens = k.len() / self.row;
        if k.len() != tokens * self.row || v.len() != tokens * self.row {
            return Err("paged kv: flat k/v length mismatch".into());
        }
        if tokens > self.capacity_tokens() {
            return Err(format!(
                "paged kv: {tokens} tokens exceed the {} token budget",
                self.capacity_tokens()
            ));
        }
        self.clear();
        if tokens == 0 {
            self.table_dev = backend::upload_u32(&self.k_dev.device(), &[]);
            return Ok(());
        }
        let blocks = tokens.div_ceil(self.block_tokens);
        let elems = blocks * self.block_elems;
        let mut kbuf = vec![0.0f32; elems];
        let mut vbuf = vec![0.0f32; elems];
        for t in 0..tokens {
            let block = t / self.block_tokens;
            if block >= self.table.len() {
                self.table.push(block as u32);
            }
            let off = t % self.block_tokens;
            let base = (block * self.block_tokens + off) * self.row;
            kbuf[base..base + self.row].copy_from_slice(&k[t * self.row..(t + 1) * self.row]);
            vbuf[base..base + self.row].copy_from_slice(&v[t * self.row..(t + 1) * self.row]);
        }
        self.k_dev = backend::write_f32_at(self.k_dev.clone(), 0, &kbuf);
        self.v_dev = backend::write_f32_at(self.v_dev.clone(), 0, &vbuf);
        self.table_dev = backend::upload_u32(&self.k_dev.device(), &self.table);
        self.tokens = tokens;
        Ok(())
    }
}

/// Slots per layer from a total KV VRAM budget: each block holds
/// `block_elems` f32 for K and the same for V. Capped at 4096 slots
/// (65536 tokens/layer) so a huge budget on a tiny test model does not
/// allocate absurd buffers.
pub fn slots_per_layer(budget_bytes: usize, layers: usize, row: usize) -> usize {
    let layers = layers.max(1);
    let per_block = 2 * KV_BLOCK_TOKENS * row * 4;
    (budget_bytes / layers / per_block.max(1)).clamp(1, 4096)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 40 tokens span three blocks of 16; the block table maps them and the
    /// logical-order flatten round-trips.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn paged_kv_spans_blocks_and_flattens() {
        let device = backend::vulkan_device();
        let row = 4usize;
        let head_dim = 4usize;
        let mut kv = PagedKv::new(&device, row, 8);
        let mut want_k = Vec::new();
        let mut want_v = Vec::new();
        for t in 0..40usize {
            let k: Vec<f32> = (0..row).map(|i| (t * row + i) as f32 * 0.01).collect();
            let v: Vec<f32> = (0..row).map(|i| -((t * row + i) as f32) * 0.01).collect();
            want_k.extend_from_slice(&k);
            want_v.extend_from_slice(&v);
            kv.push(
                backend::upload_f32(&device, &k),
                backend::upload_f32(&device, &v),
                t,
                1,
                head_dim,
            )
            .unwrap();
        }
        assert_eq!(kv.tokens(), 40);
        let (k, v) = kv.flatten().unwrap();
        for (i, (a, b)) in k.iter().zip(&want_k).enumerate() {
            assert!((a - b).abs() < 1e-6, "k[{i}]: {a} vs {b}");
        }
        for (i, (a, b)) in v.iter().zip(&want_v).enumerate() {
            assert!((a - b).abs() < 1e-6, "v[{i}]: {a} vs {b}");
        }
        // A restore into a fresh pool must reproduce the same logical KV, and
        // must round-trip a prefix that is shorter than the pool.
        for len in [40usize, 17] {
            let mut restored = PagedKv::new(&device, row, 8);
            restored
                .load_flat(&k[..len * row], &v[..len * row])
                .expect("load_flat");
            assert_eq!(restored.tokens(), len);
            let (rk, rv) = restored.flatten().expect("flatten restored");
            assert_eq!(rk.len(), len * row);
            for (i, (a, b)) in rk.iter().zip(&want_k[..len * row]).enumerate() {
                assert!((a - b).abs() < 1e-6, "restored k[{i}]: {a} vs {b}");
            }
            for (i, (a, b)) in rv.iter().zip(&want_v[..len * row]).enumerate() {
                assert!((a - b).abs() < 1e-6, "restored v[{i}]: {a} vs {b}");
            }
            // Reuse the same pool for a shorter prefix: stale tail slots must
            // not leak into the restored logical order.
            restored.load_flat(&k[..row], &v[..row]).expect("reload");
            let (sk, _) = restored.flatten().expect("flatten reloaded");
            assert_eq!(sk.len(), row);
            for (i, (a, b)) in sk.iter().zip(&want_k[..row]).enumerate() {
                assert!((a - b).abs() < 1e-6, "reloaded k[{i}]: {a} vs {b}");
            }
        }
    }
}
