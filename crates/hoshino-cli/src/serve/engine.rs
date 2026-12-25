//! The GPU engine as a single-owner task reached over channels.
//!
//! One dedicated thread owns the architecture, the Vulkan device, the packed
//! weights and the preallocated buffers for the life of the process; HTTP
//! handlers only submit jobs and read token events, so the token path is never
//! touched from async code and a request can be cancelled at a token boundary.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hoshino_core::GenerateOptions;
use hoshino_core::ModelArch;
use hoshino_core::StopReason;
use tokio::sync::mpsc;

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
        prompt_ids: Vec<u32>,
        options: GenerateOptions,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String>;
}

struct GenerationJob {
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
    /// Move `arch` onto its own thread and start serving jobs.
    pub fn spawn(mut arch: Box<dyn ModelArch>, queue: usize) -> Self {
        let (tx, mut rx) = mpsc::channel::<GenerationJob>(queue.max(1));
        std::thread::Builder::new()
            .name("hoshino-engine".into())
            .spawn(move || {
                while let Some(job) = rx.blocking_recv() {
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

impl GenerationHandle for Engine {
    fn submit(
        &self,
        prompt_ids: Vec<u32>,
        options: GenerateOptions,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String> {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let job = GenerationJob {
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
