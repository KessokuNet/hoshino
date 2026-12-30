//! The GPU engine as a single-owner task reached over channels.
//!
//! One dedicated thread owns the Vulkan device, the packed weights and the
//! preallocated buffers; HTTP handlers only submit jobs and read token events,
//! so the token path is never touched from async code and a request can be
//! cancelled at a token boundary.
//!
//! One model is resident at a time. A job naming another model swaps it in the
//! thread: the previous architecture is dropped first, so its VRAM is released
//! before the next model's weights are allocated.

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
}

/// Progress events for one job.
#[derive(Debug, Clone)]
pub enum TokenEvent {
    /// A sampled token id.
    Token(u32),
    /// The job finished; no more events follow.
    Done {
        stop: StopReason,
        prompt_tokens: usize,
        gen_tokens: usize,
    },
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
    /// its own. `ctx` is the context window every model is loaded with.
    pub fn spawn(queue: usize, ctx: usize, cfg: hoshino_core::TrunkConfig) -> Self {
        let (tx, mut rx) = mpsc::channel::<GenerationJob>(queue.max(1));
        std::thread::Builder::new()
            .name("hoshino-engine".into())
            .spawn(move || {
                let mut active: Option<(String, Box<dyn ModelArch>)> = None;
                while let Some(mut job) = rx.blocking_recv() {
                    if job.cancel.load(Ordering::Relaxed) {
                        let _ = job.token_tx.send(TokenEvent::Done {
                            stop: StopReason::Cancelled,
                            prompt_tokens: job.prompt_ids.len(),
                            gen_tokens: 0,
                        });
                        continue;
                    }
                    job.options = job.options.with_cancel(job.cancel.clone());
                    let resident = active.as_ref().map(|(id, _)| id.as_str());
                    if resident != Some(job.model.id.as_str()) {
                        // Drop the previous model before opening the next one:
                        // the card has to hold one set of weights, not two.
                        active = None;
                        match load(&job.model, ctx, &cfg) {
                            Ok(arch) => active = Some((job.model.id.clone(), arch)),
                            Err(e) => {
                                let _ = job.token_tx.send(TokenEvent::Failed(e));
                                continue;
                            }
                        }
                    }
                    if job.cancel.load(Ordering::Relaxed) {
                        let _ = job.token_tx.send(TokenEvent::Done {
                            stop: StopReason::Cancelled,
                            prompt_tokens: job.prompt_ids.len(),
                            gen_tokens: 0,
                        });
                        continue;
                    }
                    let Some((_, arch)) = active.as_mut() else {
                        continue;
                    };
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
                                gen_tokens = rep.gen_tokens,
                                total_tokens = rep.prompt_tokens + rep.gen_tokens,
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
                        Ok(rep) => TokenEvent::Done {
                            stop: rep.stop_reason,
                            prompt_tokens: rep.prompt_tokens,
                            gen_tokens: rep.gen_tokens,
                        },
                        Err(e) => TokenEvent::Failed(e),
                    };
                    let _ = job.token_tx.send(event);
                }
            })
            .expect("spawn engine thread");
        Self { tx }
    }
}

/// Open a GGUF and build its architecture on the engine thread.
fn load(
    model: &ModelTarget,
    ctx: usize,
    cfg: &hoshino_core::TrunkConfig,
) -> Result<Box<dyn ModelArch>, String> {
    tracing::info_span!("model_load", model = %model.id).in_scope(|| {
        let gguf = hoshino_gguf::open_gguf(&model.path)?;
        let family =
            hoshino_gguf::metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
        let arch = hoshino_core::load_arch(&gguf, family, ctx, cfg)?;
        tracing::info!(model = %model.id, "model resident");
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
        let engine = Engine::spawn(1, 16, hoshino_core::TrunkConfig::default());
        let cancel = Arc::new(AtomicBool::new(true));
        let mut rx = engine
            .submit(
                ModelTarget {
                    id: "missing".into(),
                    path: PathBuf::from("/nonexistent/model.gguf"),
                },
                vec![1, 2],
                GenerateOptions::greedy(4),
                cancel,
            )
            .unwrap();
        match rx.recv().await {
            Some(TokenEvent::Done {
                stop,
                prompt_tokens,
                gen_tokens,
            }) => {
                assert_eq!(stop, StopReason::Cancelled);
                assert_eq!(prompt_tokens, 2);
                assert_eq!(gen_tokens, 0);
            }
            other => panic!("expected cancelled Done, got {other:?}"),
        }
    }
}
