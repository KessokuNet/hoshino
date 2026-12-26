//! The routed-expert slices a decode step keeps on the device.
//!
//! [`crate::ExpertPool`] decides which slices stay; this is the part that
//! moves the bytes. A slice is read from its [`crate::experts::ExpertGroup`]
//! (a window of the mapped file, so a repeat read faults nothing) and uploaded
//! once. The next step that wants it finds it already resident.
//!
//! The slot holds the slice's packed bytes and nothing derived from them, so
//! the matvec that reads a resident slice is the same matvec that would have
//! read it straight from the file.

use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use crate::expert::{ExpertKey, ExpertPool};
use crate::experts::{ExpertBank, ExpertSlice};

/// One slice on the device: the handle the matvec binds, and the geometry it
/// needs to bind it.
pub struct ResidentSlice {
    pub handle: Handle,
    pub slice: ExpertSlice,
}

/// A VRAM budget's worth of routed-expert slices.
pub struct ExpertCache {
    pool: ExpertPool<ResidentSlice>,
    client: Client,
}

impl ExpertCache {
    /// `capacity` slices resident at once. `client` is the device they live on.
    pub fn new(client: Client, capacity: usize) -> Self {
        Self {
            pool: ExpertPool::new(capacity),
            client,
        }
    }

    pub fn hit_rate(&self) -> f64 {
        self.pool.hit_rate()
    }

    pub fn lookups(&self) -> u64 {
        self.pool.lookups()
    }

    pub fn hits(&self) -> u64 {
        self.pool.hits()
    }

    pub fn len(&self) -> usize {
        self.pool.len()
    }

    /// The slice for `(layer, projection, expert)`, uploading it when it is
    /// not already resident.
    ///
    /// `bank` is that projection's group. A caller that asks for a slice from
    /// the wrong group gets the wrong bytes back, and the matvec that follows
    /// is where that shows. Prefetch the step's whole top-k on `bank` before
    /// the first call: this reads one expert, and a cold one faults here.
    pub fn get(
        &mut self,
        layer: usize,
        projection: usize,
        expert: usize,
        bank: &ExpertBank,
    ) -> Result<&ResidentSlice, String> {
        let key: ExpertKey = (layer, projection, expert);
        if self.pool.contains(key) {
            return Ok(self.pool.get(key).expect("just found resident"));
        }
        let (group, slice) = bank.locate(expert)?;
        let bytes = &group.bytes(expert).expect("locate found it");
        let handle = self.client.create_from_slice(bytes);
        let (_, slot) = self.pool.record(key, ResidentSlice { handle, slice });
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resident slice is the file's own bytes, and asking twice uploads once.
    #[test]
    #[ignore = "needs a Vulkan device and the T-Qwen4 GGUF"]
    fn a_slice_stays_resident_and_matches_the_file() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let bank = ExpertBank::open(&file, "blk.0.ffn_gate_exps").unwrap();
        let client = hoshino_kernels::probe_client();
        let mut cache = ExpertCache::new(client.clone(), 4);

        let first = cache.get(0, 0, 7, &bank).unwrap().slice;
        let again = cache.get(0, 0, 7, &bank).unwrap();
        assert_eq!(again.slice, first);
        let handle = again.handle.clone();
        // The first call uploaded, the second found it. Only the second is a
        // lookup, and it hit.
        assert_eq!(cache.lookups(), 1);
        assert_eq!(cache.hit_rate(), 1.0, "the second lookup must hit");

        let got = client.read_one(handle).unwrap();
        let got: &[u8] = got.as_ref();
        assert_eq!(got, bank.bytes(7).unwrap());

        // Fill the budget with other experts. Each one is touched again
        // after it lands, so expert 7 is the least recently used of the five
        // and the last insert is what pushes it out.
        for e in 0..4 {
            cache.get(0, 0, e, &bank).unwrap();
            if e < 3 {
                cache.get(0, 0, e, &bank).unwrap();
            }
        }
        let lookups = cache.lookups();
        cache.get(0, 0, 7, &bank).unwrap();
        assert_eq!(
            cache.lookups(),
            lookups,
            "expert 7 was evicted, so finding it again uploads instead of hitting"
        );
    }
}
