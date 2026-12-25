pub const PREFILL_CHUNK: usize = 256;
pub const DEFAULT_BUDGET_BYTES: usize = 7 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferPlan {
    pub weights: usize,
    pub kv_cache: usize,
    pub staging: usize,
    pub activations: usize,
}

impl BufferPlan {
    pub fn total(&self) -> usize {
        self.weights + self.kv_cache + self.staging + self.activations
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AllocationLedger {
    limit: usize,
    used: usize,
    high_water: usize,
}

impl AllocationLedger {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            used: 0,
            high_water: 0,
        }
    }

    pub fn reserve(&mut self, bytes: usize) -> Result<(), String> {
        let next = self.used.saturating_add(bytes);
        if next > self.limit {
            return Err(format!(
                "buffer budget exceeded: required {} bytes, available {} bytes",
                next, self.limit
            ));
        }
        self.used = next;
        self.high_water = self.high_water.max(next);
        Ok(())
    }

    pub fn high_water(&self) -> usize {
        self.high_water
    }
}

pub fn plan_buffers(weights: usize, kv_cache: usize) -> BufferPlan {
    let staging = PREFILL_CHUNK * 2560 * 4 * 4;
    let activations = PREFILL_CHUNK * 9216 * 4 * 2;
    BufferPlan {
        weights,
        kv_cache,
        staging,
        activations,
    }
}

pub fn check_budget(plan: &BufferPlan, limit: usize) -> Result<AllocationLedger, String> {
    let mut ledger = AllocationLedger::new(limit);
    ledger.reserve(plan.total())?;
    Ok(ledger)
}

pub fn plan_within_budget(
    plan: BufferPlan,
    limit: usize,
) -> Result<(BufferPlan, AllocationLedger), String> {
    let ledger = check_budget(&plan, limit)?;
    Ok((plan, ledger))
}
