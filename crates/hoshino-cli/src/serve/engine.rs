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
use std::sync::Mutex;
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
    /// The window the model may grow to: the flag when one was given, else the
    /// window the GGUF declares. The engine picks the largest size at or below
    /// this that the card can hold and the request needs.
    pub ctx: usize,
}

/// Smallest window the fit ladder will settle on. Below this a request has
/// almost no room to answer, so failing loudly beats running half-alive.
const MIN_CTX: usize = 256;

/// Highest window the automatic choice will try. A model may declare its
/// training length (Qwen3.5 declares 262144) and a failed allocation that size
/// can leave the driver paging, so the ladder starts from what a chat server
/// can actually use and halves from there.
const MAX_AUTO_CTX: usize = 32768;

/// One model currently holding weights on the device.
#[derive(Debug, Clone)]
pub struct Resident {
    pub id: String,
    /// The window it was actually opened with, after fitting.
    pub ctx: usize,
    pub busy: bool,
}

/// The engine's residency list, readable from the HTTP layer.
///
/// The engine thread owns the models; this is only a mirror of what it holds,
/// so `/slots` can report real residents instead of inventing one.
#[derive(Default)]
pub struct Residency {
    inner: Mutex<Vec<Resident>>,
}

impl Residency {
    pub fn list(&self) -> Vec<Resident> {
        self.inner.lock().unwrap().clone()
    }

    /// The window a resident model runs with, `None` when it is not loaded.
    pub fn window(&self, id: &str) -> Option<usize> {
        self.inner
            .lock()
            .unwrap()
            .iter()
            .find(|r| r.id == id)
            .map(|r| r.ctx)
    }

    fn loaded(&self, id: &str, ctx: usize) {
        let mut list = self.inner.lock().unwrap();
        match list.iter_mut().find(|r| r.id == id) {
            Some(r) => {
                r.ctx = ctx;
                r.busy = false;
            }
            None => list.push(Resident {
                id: id.to_string(),
                ctx,
                busy: false,
            }),
        }
    }

    fn busy(&self, id: &str, busy: bool) {
        if let Some(r) = self.inner.lock().unwrap().iter_mut().find(|r| r.id == id) {
            r.busy = busy;
        }
    }

    fn removed(&self, id: &str) {
        self.inner.lock().unwrap().retain(|r| r.id != id);
    }

    /// Windows to try for a model, largest first: the ceiling, then halves of
    /// it, stopping at what the request needs (and never below [`MIN_CTX`]).
    ///
    /// This is the whole of the automatic sizing. The card decides, not an
    /// estimate: a window that does not fit fails to allocate, and the next
    /// halving is tried.
    /// The highest window the engine will try for a model declaring this
    /// length. `/props` reports it for a model that has not loaded yet, so a
    /// client never sizes a request against a training length the card cannot
    /// hold.
    pub fn ceiling(declared: usize) -> usize {
        declared.min(MAX_AUTO_CTX).max(MIN_CTX)
    }

    pub fn ladder(ceiling: usize, needed: usize) -> Vec<usize> {
        let ceiling = Self::ceiling(ceiling);
        let floor = needed.clamp(MIN_CTX, ceiling);
        let mut out = vec![ceiling];
        let mut window = ceiling;
        while window > floor {
            window = (window / 2).max(floor);
            out.push(window);
        }
        out
    }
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
        quiet: bool,
    ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String>;

    /// The window a model is resident with, `None` while it is not loaded.
    fn window(&self, _id: &str) -> Option<usize> {
        None
    }
}

struct GenerationJob {
    model: ModelTarget,
    prompt_ids: Vec<u32>,
    options: GenerateOptions,
    token_tx: mpsc::UnboundedSender<TokenEvent>,
    cancel: Arc<AtomicBool>,
    /// Prompt plus requested tokens: the window has to hold at least this.
    needed: usize,
    /// Whether this job stays out of the progress log.
    quiet: bool,
}

/// The resident engine: one thread, one job at a time, bounded queue.
pub struct Engine {
    tx: mpsc::Sender<GenerationJob>,
    residency: Arc<Residency>,
}

impl Engine {
    /// Start the engine thread with no model loaded yet; the first job loads
    /// its own. `slots` caps how many models stay resident at once.
    pub fn spawn(queue: usize, slots: usize, cfg: hoshino_core::TrunkConfig) -> Self {
        let slots = slots.max(1);
        let residency = Arc::new(Residency::default());
        let published = residency.clone();
        let (tx, mut rx) = mpsc::channel::<GenerationJob>(queue.max(1));
        std::thread::Builder::new()
            .name("hoshino-engine".into())
            .spawn(move || {
                let residency = published;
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
                                    residency.removed(&id);
                                    drop(dropped);
                                }
                            }
                            match load_fitted(&job.model, &cfg, job.needed) {
                                Ok((arch, ctx)) => {
                                    residency.loaded(&job.model.id, ctx);
                                    arch
                                }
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
                    residency.busy(&job.model.id, true);
                    let cancel = job.cancel.clone();
                    let tx = job.token_tx.clone();
                    let result = arch.generate_stream(
                        &job.prompt_ids,
                        &job.options,
                        job.quiet,
                        &mut |tok| {
                            if cancel.load(Ordering::Relaxed) {
                                false
                            } else {
                                let _ = tx.send(TokenEvent::Token(tok));
                                true
                            }
                        },
                    );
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
                    residency.busy(&job.model.id, false);
                    resident.push_back((job.model.id, arch));
                }
            })
            .expect("spawn engine thread");
        Self { tx, residency }
    }

    /// The residency mirror, for `/slots` and `/props`.
    pub fn residency(&self) -> Arc<Residency> {
        self.residency.clone()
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

/// Open a GGUF and build its architecture on the engine thread, at the
/// largest window the card will hold.
///
/// Returns the window that actually loaded. `needed` is what the request has
/// to fit in; the ladder never settles below it, so a window that is too small
/// to hold the prompt fails instead of truncating the conversation.
fn load_fitted(
    model: &ModelTarget,
    cfg: &hoshino_core::TrunkConfig,
    needed: usize,
) -> Result<(Box<dyn ModelArch>, usize), String> {
    let ladder = Residency::ladder(model.ctx, needed);
    let mut last = String::new();
    for (i, &ctx) in ladder.iter().enumerate() {
        match load(model, cfg, ctx) {
            Ok(arch) => {
                if i > 0 {
                    tracing::info!(model = %model.id, ctx, "fitted the window to what the card holds");
                }
                return Ok((arch, ctx));
            }
            Err(e) => {
                tracing::info!(model = %model.id, ctx, error = %e, "window did not fit, halving");
                last = e;
            }
        }
    }
    Err(format!(
        "could not open {} with any window between {} and {} tokens: {last}",
        model.id,
        ladder.last().copied().unwrap_or(0),
        model.ctx
    ))
}

/// Open a GGUF and build its architecture on the engine thread.
fn load(
    model: &ModelTarget,
    cfg: &hoshino_core::TrunkConfig,
    ctx: usize,
) -> Result<Box<dyn ModelArch>, String> {
    tracing::info_span!("model_load", model = %model.id).in_scope(|| {
        let gguf = hoshino_gguf::open_gguf(&model.path)?;
        let family =
            hoshino_gguf::metadata_str(&gguf.metadata, "general.architecture").unwrap_or("");
        let arch = hoshino_core::load_arch(&gguf, family, ctx, cfg)?;
        tracing::info!(model = %model.id, ctx, "model resident");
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
        quiet: bool,
    ) -> Result<mpsc::UnboundedReceiver<TokenEvent>, String> {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let needed = prompt_ids.len() + options.max_tokens;
        let job = GenerationJob {
            model,
            prompt_ids,
            options,
            token_tx,
            cancel,
            needed,
            quiet,
        };
        self.tx
            .try_send(job)
            .map_err(|_| "engine queue is full".to_string())?;
        Ok(token_rx)
    }

    fn window(&self, id: &str) -> Option<usize> {
        self.residency.window(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ladder_starts_at_the_ceiling_and_stops_at_what_is_needed() {
        assert_eq!(
            Residency::ladder(8192, 0),
            vec![8192, 4096, 2048, 1024, 512, 256]
        );
        assert_eq!(Residency::ladder(8192, 3000), vec![8192, 4096, 3000]);
        // A window smaller than the request cannot be fitted at all.
        assert_eq!(Residency::ladder(512, 4096), vec![512]);
        // A ceiling below the minimum is raised to it rather than looping.
        assert_eq!(Residency::ladder(0, 0), vec![MIN_CTX]);
        // A training-length ceiling is not tried: it would ask for a
        // multi-gigabyte allocation before halving.
        assert_eq!(Residency::ladder(262144, 0)[0], MAX_AUTO_CTX);
    }

    #[test]
    fn residency_reports_windows_of_loaded_models_only() {
        let residency = Residency::default();
        assert_eq!(residency.window("a"), None);
        residency.loaded("a", 4096);
        assert_eq!(residency.window("a"), Some(4096));
        residency.busy("a", true);
        assert!(residency.list()[0].busy);
        residency.removed("a");
        assert!(residency.list().is_empty());
    }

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
                false,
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
