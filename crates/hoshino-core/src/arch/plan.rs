//! Architectures infr runs and hoshino does not yet.
//!
//! The names are llama.cpp's `general.architecture` strings, the same list as
//! infr's `arch::ALL`. A name here is recognized so a GGUF fails with what it
//! is waiting on, instead of as an unknown architecture. `qwen35`, `lfm3` and
//! `qwen4exp` are absent on purpose: those load and run. A qwen4exp token runs
//! its mix, its gated DeltaNet, its FFN and its attention projections on the
//! device, as do the indexer's query and key. The partial RoPE, the pool
//! scores and the masked dots stay on the host. The head's two packed halves
//! are dotted on the device and gathered on the host. The ternary expert
//! matvec is what the FFN and the head dot.
//! `dory2` also runs, and it is
//! not in infr's set, so it is not a row here either.

/// One GGUF architecture that does not run here yet.
pub struct Planned {
    /// `general.architecture` value.
    pub name: &'static str,
    /// The piece that has to exist before this can leave the stub.
    pub needs: &'static str,
}

impl Planned {
    pub fn unimplemented(&self) -> String {
        format!(
            "{} is planned but not implemented: {}",
            self.name, self.needs
        )
    }
}

/// Infr's set minus the architectures that already generate. `dory2` is not
/// in that set.
pub const PLANNED: &[Planned] = &[
    Planned {
        name: "llama",
        needs: "the plain RMS / interleaved-RoPE / SwiGLU block, which Qwen3.5 and LFM3 both specialize",
    },
    Planned {
        name: "llama4",
        needs: "a sigmoid-gated MoE with a dense shared expert, plus iRoPE (NoPE layers and chunked attention)",
    },
    Planned {
        name: "smollm3",
        needs: "the llama block, with rope skipped on every fixed layer step",
    },
    Planned {
        name: "ernie4_5",
        needs: "the llama block, plus optional q/k/v biases when the tensors are present",
    },
    Planned {
        name: "ernie4_5-moe",
        needs: "ernie4_5 attention and a softmax router with a shared expert on the MoE layers",
    },
    Planned {
        name: "qwen2",
        needs: "the llama block, q/k/v biases, and the rotate-half row permute",
    },
    Planned {
        name: "qwen3",
        needs: "QK-norm and NEOX RoPE on the plain block, without a recurrent mixer",
    },
    Planned {
        name: "qwen3moe",
        needs: "qwen3 attention plus a routed-expert FFN",
    },
    Planned {
        name: "qwen35moe",
        needs: "the qwen35 mixer with a routed expert and a sigmoid-gated shared expert on every layer",
    },
    Planned {
        name: "gemma3",
        needs: "sliding-window attention, dual RoPE, and GeGLU",
    },
    Planned {
        name: "gemma4",
        needs: "per-layer head dims, V-norm, attention softcap, and freq factors",
    },
    Planned {
        name: "gemma-embedding2",
        needs: "the gemma4 block run bidirectionally, as an embedding model rather than a decoder",
    },
    Planned {
        name: "diffusion-gemma",
        needs: "a diffusion loop over a gemma4 backbone with a dual dense-and-MoE FFN",
    },
    Planned {
        name: "bitnet",
        needs: "the llama block, two extra RMSNorms, and ternary weights",
    },
    Planned {
        name: "bitnet-b1.58",
        needs: "the bitnet block under the bitnet-b1.58 metadata prefix, with i2_s weights",
    },
    Planned {
        name: "deepseek",
        needs: "the llama block plus a softmax MoE with an ungated shared expert",
    },
    Planned {
        name: "deepseek2",
        needs: "absorbed multi-head latent attention and group-limited MoE routing",
    },
    Planned {
        name: "deepseek32",
        needs: "deepseek2 plus the lightning indexer that keeps a top-k of keys",
    },
    Planned {
        name: "deepseek4",
        needs: "hyper-connections, compressed attention tiers, and hash-routed MoE; not an increment on deepseek2",
    },
];

/// `Some` when `general.architecture` is a known stub. Running architectures
/// and unknown strings are `None`.
pub fn planned(name: &str) -> Option<&'static Planned> {
    PLANNED.iter().find(|p| p.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// infr's `arch::ALL` at the time this list was taken. A name infr adds
    /// has to be classified here or as a running architecture.
    const INFR_ALL: &[&str] = &[
        "llama",
        "llama4",
        "qwen2",
        "qwen3",
        "qwen3moe",
        "gemma3",
        "gemma4",
        "gemma-embedding2",
        "diffusion-gemma",
        "bitnet",
        "bitnet-b1.58",
        "deepseek",
        "deepseek2",
        "deepseek32",
        "deepseek4",
        "qwen35",
        "qwen35moe",
        "smollm3",
        "ernie4_5",
        "ernie4_5-moe",
        "lfm3",
        "qwen4exp",
    ];

    const RUNNING: &[&str] = &["qwen35", "lfm3", "qwen4exp"];

    #[test]
    fn planned_is_infr_minus_what_runs() {
        let mut names: Vec<&str> = PLANNED.iter().map(|p| p.name).collect();
        names.sort_unstable();
        let mut unique = names.clone();
        unique.dedup();
        assert_eq!(names, unique, "duplicate planned architecture");
        for name in &names {
            assert!(!RUNNING.contains(name), "{name} already runs");
            assert!(INFR_ALL.contains(name), "{name} is not in infr's set");
        }
        for name in INFR_ALL {
            let classified = RUNNING.contains(&name) || names.contains(&name);
            assert!(classified, "{name} is neither running nor planned");
        }
    }
}
