//! Keeping the routed-expert slices a token needs inside a VRAM budget.
//!
//! A 256-expert model has one expert slice per layer per projection for every
//! expert, and a token reads only the top-k the router picked. Holding all of
//! them on the device means the file size is the VRAM footprint and a 35B model
//! does not fit beside its KV cache; reading a slice from host RAM every layer,
//! however, is a cold PCIe transfer twice per token per layer.
//!
//! So the device holds a fixed number of slots and this keeps the ones the
//! router is about to ask for. It only decides *what* should be resident: the
//! weights are the same bytes wherever they are, so a miss costs a copy, not a
//! different result.
//!
//! `ExpertKey` is `(layer, projection, expert)` so a slot holds exactly one
//! slice, and `next` is the router's own preference order — a token reads its
//! top-k in descending router weight, so a slot handed to an earlier entry will
//! be read first. Slots not named by `next` are the least recently used.

use std::collections::HashMap;

/// One routed-expert matrix: `projection` is the slice's index in the layer's
/// expert group (`gate`, `up`, `down`), `expert` the router's expert id.
pub type ExpertKey = (usize, usize, usize);

/// Which expert slices a decode step should have on the device.
///
/// Generic over the slot value so the same policy serves the device buffers it
/// manages and the tests that check the order it evicts in.
pub struct ExpertPool<V> {
    slots: HashMap<ExpertKey, V>,
    /// Last time each resident key was handed out, for least-recently-used.
    touched: HashMap<ExpertKey, u64>,
    capacity: usize,
    clock: u64,
    /// Keys handed out since the pool was created, and how many of them were
    /// already resident.
    lookups: u64,
    hits: u64,
}

impl<V> ExpertPool<V> {
    /// A pool that holds `capacity` slices at once.
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: HashMap::with_capacity(capacity),
            touched: HashMap::with_capacity(capacity),
            capacity,
            clock: 0,
            lookups: 0,
            hits: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Lookups handed out since the pool was created.
    pub fn lookups(&self) -> u64 {
        self.lookups
    }

    /// Lookups that found the slice already resident.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Share of lookups that found the slice already on the device.
    pub fn hit_rate(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            self.hits as f64 / self.lookups as f64
        }
    }

    /// Whether `key` is resident. Does not count as a lookup: a caller
    /// that is about to upload on a miss has not been served a slice.
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.slots.contains_key(&key)
    }

    /// The slice for `key` if it is resident, marking it most recently used.
    pub fn get(&mut self, key: ExpertKey) -> Option<&V> {
        self.lookups += 1;
        if self.slots.contains_key(&key) {
            self.hits += 1;
            self.clock += 1;
            self.touched.insert(key, self.clock);
            return self.slots.get(&key);
        }
        None
    }

    /// Make room for and record `key`. Returns the keys evicted to do it, which
    /// the caller is expected to drop from its device memory.
    pub fn insert(&mut self, key: ExpertKey, value: V) -> Vec<ExpertKey> {
        self.record(key, value).0
    }

    /// [`insert`](Self::insert), also handing back the slot it just recorded so
    /// the caller can use it without a second lookup.
    pub fn record(&mut self, key: ExpertKey, value: V) -> (Vec<ExpertKey>, &V) {
        let evicted: Vec<ExpertKey> = self
            .evict_for(&[key])
            .into_iter()
            .filter(|k| *k != key)
            .collect();
        for stale in &evicted {
            self.remove(*stale);
        }
        self.clock += 1;
        self.touched.insert(key, self.clock);
        self.slots.insert(key, value);
        let slot = self.slots.get(&key).expect("just recorded");
        (evicted, slot)
    }

    /// The keys that must go if the slices in `wanted` were to be resident:
    /// everything not named by `wanted`, least recently used first. A caller
    /// that is about to read `wanted` in order can call this once and load the
    /// set, instead of paying the eviction decision per slice.
    ///
    pub fn evict_for(&self, wanted: &[ExpertKey]) -> Vec<ExpertKey> {
        let keep: std::collections::HashSet<ExpertKey> = wanted.iter().copied().collect();
        let mut stale: Vec<(u64, ExpertKey)> = self
            .slots
            .keys()
            .filter(|k| !keep.contains(k))
            .map(|k| (self.touched.get(k).copied().unwrap_or(0), *k))
            .collect();
        // A wanted key that is not resident yet takes a slot, and so does
        // one that is resident but that this call is about to re-record:
        // `insert` removes the displaced keys and then adds `wanted`, so a
        // key already here still occupies its slot at the end. Either way
        // every wanted key costs one slot.
        let room = self
            .capacity
            .saturating_sub(wanted.len().min(self.capacity));
        if stale.len() <= room {
            return Vec::new();
        }
        stale.sort_unstable();
        let drop_n = stale.len() - room;
        stale.into_iter().take(drop_n).map(|(_, k)| k).collect()
    }

    /// Eviction order is least recently used. Exposed for the tests and for
    /// tracing what a generation actually thrashed.
    pub fn order(&self) -> Vec<ExpertKey> {
        let mut v: Vec<(u64, ExpertKey)> = self
            .slots
            .keys()
            .map(|k| (self.touched.get(k).copied().unwrap_or(0), *k))
            .collect();
        v.sort_unstable();
        v.into_iter().map(|(_, k)| k).collect()
    }

    pub fn remove(&mut self, key: ExpertKey) -> Option<V> {
        self.touched.remove(&key);
        self.slots.remove(&key)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.touched.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeat_reader_keeps_its_slice() {
        let mut pool = ExpertPool::new(2);
        assert!(pool.insert((0, 0, 1), "a").is_empty());
        assert_eq!(pool.get((0, 0, 1)), Some(&"a"));
        assert_eq!(pool.hit_rate(), 1.0);
    }

    #[test]
    fn the_least_recently_used_slice_goes_first() {
        let mut pool = ExpertPool::new(2);
        pool.insert((0, 0, 1), "a");
        pool.insert((0, 0, 2), "b");
        // Touch 1, so 2 becomes the stalest.
        assert!(pool.get((0, 0, 1)).is_some());
        assert_eq!(pool.evict_for(&[(0, 1, 7)]), vec![(0, 0, 2)]);
    }

    #[test]
    fn a_router_step_evicts_only_what_it_displaces() {
        let mut pool = ExpertPool::new(3);
        for e in 0..3 {
            pool.insert((0, 0, e), e);
        }
        // Top-2 of the next step are already resident: nothing to evict.
        assert!(pool.evict_for(&[(0, 0, 0), (0, 0, 1)]).is_empty());
        // Three new experts need all three slots.
        let gone = pool.evict_for(&[(1, 0, 0), (1, 0, 1), (1, 0, 2)]);
        assert_eq!(gone.len(), 3);
        assert_eq!(pool.len(), 3, "evict_for must not mutate the pool");
    }

    #[test]
    fn inserting_past_capacity_evicts_the_stalest_key() {
        let mut pool = ExpertPool::new(2);
        pool.insert((0, 0, 1), 1);
        pool.insert((0, 0, 2), 2);
        let gone = pool.insert((0, 0, 3), 3);
        assert_eq!(gone, vec![(0, 0, 1)]);
        assert!(pool.get((0, 0, 1)).is_none());
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn a_capacity_below_the_router_keeps_the_last_entries() {
        let mut pool = ExpertPool::new(2);
        pool.insert((0, 0, 9), 9);
        // The router wants more than fits; the pool stays honest about it.
        let gone = pool.evict_for(&[(0, 0, 1), (0, 0, 2), (0, 0, 3)]);
        assert_eq!(gone, vec![(0, 0, 9)]);
    }
}
