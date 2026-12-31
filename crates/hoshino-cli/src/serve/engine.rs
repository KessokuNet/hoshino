//! The GPU engine as a single-owner task reached over channels.
//!
//! One dedicated thread owns the Vulkan device, the packed weights and the
//! preallocated buffers; HTTP handlers only submit jobs and read token events,
//! so the token path is never touched from async code and a request can be
//! cancelled at a token boundary.
//!
//! One model is resident at a time. A job naming another model swaps it in the
//! thread: the previous architecture is dropped first, so its VRAM is released
//! before the next model's weights are allocated. With `slots` above one the
//! least recently used resident model is evicted instead, which keeps a hot
//! pair of models loaded without the card ever holding more than `slots` sets
//! of weights.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hoshino_core::GenerateOptions;
use hoshino_core::ModelArch;
use hoshino_core::StopReason;
use tokio::sync::mpsc;

/// The model a job runs on.
#[derive(Debug, Clone)]
pub struct ModelTarget {
    pub id: String,
    pub path: PathBuf,
    /// The window this model was opened with.
    pub ctx: usize,
}

/// Progress events for one job.
#[derive(Debug, Clone)]
pub enum TokenEvent {
    /// A sampled token id.
    Token(u32),
    /// The job finished; no more events follow. The report is the same type every
    /// architecture returns, so the HTTP layer reads timings, tokens and
    /// per-token logprobs from one place instead of a copied-out subset.
    Done(hoshino_core::GenReport),
    /// The engine failed; no more events follow.
    Failed(String),
}

/// Router-facing handle: submits jobs or reports the engine as busy.
pub trait GenerationHandle: Send + Sync {
    fn submit(
        &self,
        model: ModelTarget,
        prompt_ids: Vec<u32>,
        options: GenerateOptions,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String>;
}

struct GenerationJob {
    model: ModelTarget,
    prompt_ids: Vec<u32>,
    options: GenerateOptions,
    token_tx: mpsc::UnboundedSender<TokenEvent>,
    cancel: Arc<AtomicBool>,
}

/// The resident engine: one thread, one job at a time, bounded queue.
pub struct Engine {
    tx: mpsc::Sender<GenerationJob>,
}

impl Engine {
    /// Start the engine thread with no model loaded yet; the first job loads
    /// its own. `slots` caps how many models stay resident at once.
    pub fn spawn(queue: usize, slots: usize, cfg: hoshino_core::TrunkConfig) -> Self {
        let slots = slots.max(1);
        let (tx, mut rx) = mpsc::channel::<GenerationJob>(queue.max(1));
        std::thread::Builder::new()
            .name("hoshino-engine".into())
            .spawn(move || {
                let mut resident: VecDeque<(String, Box<dyn ModelArch>)> = VecDeque::new();
                while let Some(mut job) = rx.blocking_recv() {
                    if job.cancel.load(Ordering::Relaxed) {
                        let _ = job.token_tx.send(TokenEvent::Done(
                            hoshino_core::GenReport::cancelled(job.prompt_ids.len()),
                        ));
                        continue;
                    }
                    job.options = job.options.with_cancel(job.cancel.clone());
                    let mut arch = match take_resident(&mut resident, &job.model.id) {
                        Some(arch) => arch,
                        None => {
                            // Validate before dropping anything: a model id that
                            // names something unloadable must not cost a healthy
                            // model its place in VRAM.
                            if let Err(e) = preflight(&job.model) {
                                let _ = job.token_tx.send(TokenEvent::Failed(e));
                                continue;
                            }
                            while resident.len() >= slots {
                                if let Some((id, dropped)) = resident.pop_front() {
                                    tracing::info!(model = %id, "model evicted");
                                    drop(dropped);
                                }
                            }
                            match load(&job.model, &cfg) {
                                Ok(arch) => arch,
                                Err(e) => {
                                    let _ = job.token_tx.send(TokenEvent::Failed(e));
                                    continue;
                                }
                            }
                        }
                    };
                    if job.cancel.load(Ordering::Relaxed) {
                        let _ = job.token_tx.send(TokenEvent::Done(
                            hoshino_core::GenReport::cancelled(job.prompt_ids.len()),
                        ));
                        resident.push_back((job.model.id.clone(), arch));
                        continue;
                    }
                    let cancel = job.cancel.clone();
                    let tx = job.token_tx.clone();
                    let result =
                        arch.generate_stream(&job.prompt_ids, &job.options, true, &mut |tok| {
                            if cancel.load(Ordering::Relaxed) {
                                false
                            } else {
                                let _ = tx.send(TokenEvent::Token(tok));
                                true
                            }
                        });
                    match &result {
                        Ok(rep) => {
                            tracing::info!(
                                arch = job.model.id,
                                phase = "generation",
                                prompt_tokens = rep.prompt_tokens,
                                gen_tokens = rep.gen_tokens(),
                                total_tokens = rep.prompt_tokens + rep.gen_tokens(),
                                prefill_ms = rep.prefill_ms,
                                prefill_tok_s = rep.prefill_tok_s,
                                decode_ms_per_tok = rep.decode_ms_per_tok,
                                decode_tok_s = rep.decode_tok_s,
                                prefix_cached = rep.prefix_cached,
                                stop_reason = ?rep.stop_reason,
                                "request complete"
                            );
                        }
                        Err(e) => {
                            tracing::warn!(arch = job.model.id, error = %e, "request failed");
                        }
                    }
                    let event = match result {
                        Ok(rep) => TokenEvent::Done(rep),
                        Err(e) => TokenEvent::Failed(e),
                    };
                    let _ = job.token_tx.send(event);
                    resident.push_back((job.model.id, arch));
                }
            })
            .expect("spawn engine thread");
        Self { tx }
    }
}

/// Take a resident model out of the deque; a hit is a use, so the caller puts
/// it back at the front of the eviction order.
fn take_resident(
    resident: &mut VecDeque<(String, Box<dyn ModelArch>)>,
    id: &str,
) -> Option<Box<dyn ModelArch>> {
    let pos = resident.iter().position(|(model, _)| model == id)?;
    resident.remove(pos).map(|(_, arch)| arch)
}

/// Whether a model can be loaded, read from its GGUF header alone.
fn preflight(model: &ModelTarget) -> Result<(), String> {
    let gguf = hoshino_gguf::open_gguf(&model.path)?;
    let family = hoshino_gguf::metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
    hoshino_core::preflight(&gguf, family)
}

/// Open a GGUF and build its architecture on the engine thread.
fn load(
    model: &ModelTarget,
    cfg: &hoshino_core::TrunkConfig,
) -> Result<Box<dyn ModelArch>, String> {
    tracing::info_span!("model_load", model = %model.id).in_scope(|| {
        let gguf = hoshino_gguf::open_gguf(&model.path)?;
        let family =
            hoshino_gguf::metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
        let arch = hoshino_core::load_arch(&gguf, family, model.ctx, cfg)?;
        tracing::info!(model = %model.id, ctx = model.ctx, "model resident");
        Ok(arch)
    })
}

impl GenerationHandle for Engine {
    fn submit(
        &self,
        model: ModelTarget,
        prompt_ids: Vec<u32>,
        options: GenerateOptions,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String> {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let job = GenerationJob {
            model,
            prompt_ids,
            options,
            token_tx,
            cancel,
        };
        self.tx
            .try_send(job)
            .map_err(|_| "engine queue is full".to_string())?;
        Ok(token_rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancelled_job_does_not_load_the_model() {
        let engine = Engine::spawn(1, 1, hoshino_core::TrunkConfig::default());
        let cancel = Arc::new(AtomicBool::new(true));
        let mut rx = engine
            .submit(
                ModelTarget {
                    id: "missing".into(),
                    path: PathBuf::from("/nonexistent/model.gguf"),
                    ctx: 16,
                },
                vec![1, 2],
                GenerateOptions::greedy(4),
                cancel,
            )
            .unwrap();
        match rx.recv().await {
            Some(TokenEvent::Done(rep)) => {
                assert_eq!(rep.stop_reason, StopReason::Cancelled);
                assert_eq!(rep.prompt_tokens, 2);
                assert_eq!(rep.gen_tokens(), 0);
            }
            other => panic!("expected cancelled Done, got {other:?}"),
        }
    }
}
