//! z0-miner client: receives pool jobs and runs Quantus engines (CPU, CUDA, wgpu) over the low
//! half of the nonce with the high half fixed to the job's z0 commitment.
//!
//! The pool server builds the same sources: keep them free of pool-only dependencies.
//! `crate::proto`, `crate::tls` and `crate::nonce_with_prefix` are all they may use from the
//! crate root.

#[path = "miner/bench.rs"]
pub mod bench;
#[path = "miner/cli.rs"]
pub mod cli;
#[path = "miner/endpoint.rs"]
pub mod endpoint;
#[path = "miner/engines.rs"]
pub mod engines;

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;

use engine_cpu::{EngineRange, EngineStatus, JobIdCancelCheck, MinerEngine};
use pow_core::JobContext;
use primitive_types::U512;
use rand::RngCore;
use tokio::sync::mpsc;

use crate::nonce_with_prefix;
use crate::proto::{self, PoolJob, PoolMessage};

#[derive(Debug)]
struct ActiveJob {
    job_id: u64,
    pre_hash: [u8; 32],
    prefix: [u8; 32],
    share_target: U512,
    connection_epoch: u64,
    valid: AtomicBool,
}

impl ActiveJob {
    fn parse(j: &PoolJob, connection_epoch: u64) -> Option<Self> {
        let share_target = U512::from_big_endian(&proto::hex64(&j.share_target)?);
        if share_target.is_zero() {
            return None;
        }
        Some(Self {
            job_id: j.job_id,
            pre_hash: proto::hex32(&j.pre_hash)?,
            prefix: proto::hex32(&j.nonce_prefix)?,
            share_target,
            connection_epoch,
            valid: AtomicBool::new(true),
        })
    }

    fn same_work(&self, other: &Self) -> bool {
        self.job_id == other.job_id && self.pre_hash == other.pre_hash && self.prefix == other.prefix && self.share_target == other.share_target
    }
}

#[derive(Default)]
pub struct MinerStats {
    pub hashes: AtomicU64,
    pub shares_sent: AtomicU64,
    pub shares_accepted: AtomicU64,
    pub shares_rejected: AtomicU64,
    pub quantus_blocks: AtomicU64,
    pub z0_blocks: AtomicU64,
}

struct Shared {
    job: RwLock<Option<Arc<ActiveJob>>>,
    /// Bumped on every new job; engines cancel when it changes.
    generation: AtomicU64,
    /// Set when Workers is dropped: workers leave.
    stop: AtomicBool,
}

impl Shared {
    fn set_job(&self, job: Option<Arc<ActiveJob>>) {
        let mut active = self.job.write().unwrap();
        // Publish the job and its generation under the same lock so a worker
        // cannot tag an old job with the replacement's generation.
        self.generation.fetch_add(1, Ordering::SeqCst);
        *active = job;
    }
}

/// Repeated pool rejections with the same reason are logged once and then as a running total.
/// One burst can mean thousands of identical warnings (an RTX 4090 run logged 3,630
/// `rate limited` warnings in two bursts), which hides everything else in the log.
struct RejectionLog {
    counts: HashMap<String, u64>,
}

impl RejectionLog {
    fn new() -> Self {
        Self { counts: HashMap::new() }
    }

    /// Record one rejection. Returns the line to log, if any: the first rejection of a
    /// reason, then the 100th, 1000th, and so on, so bursts collapse but a continuing
    /// rejection stays visible at low volume.
    fn observe(&mut self, reason: &str) -> Option<String> {
        const MILESTONES: [u64; 6] = [100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000];
        match self.counts.entry(reason.to_string()) {
            Entry::Vacant(slot) => {
                slot.insert(1);
                Some(format!("share rejected: {reason}; further rejections with this reason are counted, not logged"))
            }
            Entry::Occupied(mut slot) => {
                let count = slot.get_mut();
                *count += 1;
                MILESTONES.contains(count).then(|| format!("share rejected: {reason}; repeated for the {count}-th time on this connection"))
            }
        }
    }

    /// Totals to print when the connection ends; empty if nothing was suppressed.
    fn summary(&self) -> Option<String> {
        let mut parts: Vec<(&String, &u64)> = self.counts.iter().filter(|(_, count)| **count > 1).collect();
        if parts.is_empty() {
            return None;
        }
        parts.sort();
        Some(format!("share rejections on this connection: {}", parts.iter().map(|(reason, count)| format!("\"{reason}\" x{count}")).collect::<Vec<_>>().join(", ")))
    }
}

struct Share {
    job: Arc<ActiveJob>,
    nonce: [u8; 64],
}

/// The worker threads, one per engine handle. They outlive pool connections: GPU engines bind
/// device state to the thread that first used it, and the CUDA engine does not survive that
/// thread exiting (seen on Windows: CUDA_ERROR_NOT_INITIALIZED on the next thread), so a
/// reconnect must reuse the same threads.
pub struct Workers {
    shared: Arc<Shared>,
    shares: mpsc::UnboundedReceiver<Share>,
    connection_epoch: u64,
}

impl Workers {
    pub fn spawn(engines: Vec<Arc<dyn MinerEngine>>, stats: Arc<MinerStats>) -> Self {
        let shared = Arc::new(Shared { job: RwLock::new(None), generation: AtomicU64::new(0), stop: AtomicBool::new(false) });
        let (share_tx, shares) = mpsc::unbounded_channel();
        for engine in engines {
            let (shared, tx, stats) = (shared.clone(), share_tx.clone(), stats.clone());
            std::thread::spawn(move || worker(engine, shared, tx, stats));
        }
        Self { shared, shares, connection_epoch: 0 }
    }

    /// No pool connection: stop searching and forget shares of the old connection's jobs.
    fn idle(&mut self) {
        self.connection_epoch = self.connection_epoch.wrapping_add(1);
        self.shared.set_job(None);
        while self.shares.try_recv().is_ok() {}
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
    }
}

fn worker(engine: Arc<dyn MinerEngine>, shared: Arc<Shared>, shares: mpsc::UnboundedSender<Share>, stats: Arc<MinerStats>) {
    // Nonces per `search_range` call. The engines report their hash count only when a call
    // returns, so the range is searched in slices of about one second: the hashrate display
    // then follows the device instead of jumping between zero and a multiple.
    let mut slice: u64 = 1 << 16;
    loop {
        if shared.stop.load(Ordering::SeqCst) {
            return;
        }
        let (job, generation) = {
            let active = shared.job.read().unwrap();
            (active.clone(), shared.generation.load(Ordering::SeqCst))
        };
        let Some(job) = job else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        let ctx = JobContext { header: job.pre_hash, difficulty: U512::MAX / job.share_target, target: job.share_target };
        let mut low = [0u8; 32];
        rand::rng().fill_bytes(&mut low);
        let mut start = nonce_with_prefix(&job.prefix, &low);
        let end = nonce_with_prefix(&job.prefix, &[0xff; 32]);
        let cancel = JobIdCancelCheck { current_job_id: &shared.generation, my_job_id: generation };
        loop {
            let slice_end = start.saturating_add(U512::from(slice - 1)).min(end);
            let t0 = std::time::Instant::now();
            match engine.search_range(&ctx, EngineRange { start, end: slice_end }, &cancel) {
                EngineStatus::Exhausted { hash_count } if slice_end < end => {
                    stats.hashes.fetch_add(hash_count, Ordering::Relaxed);
                    start = slice_end + U512::one();
                    let secs = t0.elapsed().as_secs_f64();
                    if secs < 0.5 && slice < 1 << 40 {
                        slice *= 2;
                    } else if secs > 2.0 && slice > 1 << 10 {
                        slice /= 2;
                    }
                }
                EngineStatus::Found { candidate, hash_count, .. } => {
                    // The search resumes right after the hit, so only the nonces up to it are
                    // new work (GPU engines count the whole launch).
                    stats.hashes.fetch_add(bench::found_progress(start, candidate.nonce, hash_count), Ordering::Relaxed);
                    // Engines may only vary the low half; never send a nonce off the prefix.
                    if candidate.work[..32] == job.prefix {
                        let _ = shares.send(Share { job: job.clone(), nonce: candidate.work });
                    }
                    if candidate.nonce >= end {
                        break;
                    }
                    start = candidate.nonce + U512::one();
                }
                EngineStatus::Exhausted { hash_count } | EngineStatus::Cancelled { hash_count } => {
                    stats.hashes.fetch_add(hash_count, Ordering::Relaxed);
                    break;
                }
                EngineStatus::DeviceLost { .. } => {
                    log::error!("{} engine lost its device; worker exiting", engine.name());
                    return;
                }
                EngineStatus::Running { .. } => {}
            }
        }
    }
}

/// Connect to the pool and mine until the connection fails (the workers stop with it).
pub async fn run(
    pool: SocketAddr,
    fingerprint: &str,
    token: &str,
    account: &str,
    engines: Vec<Arc<dyn MinerEngine>>,
    stats: Arc<MinerStats>,
) -> anyhow::Result<()> {
    let mut workers = Workers::spawn(engines, stats.clone());
    run_with(&mut workers, pool, fingerprint, token, account, stats).await
}

/// Connect to the pool and mine on existing workers until the connection fails. The workers
/// are left idle and can be used for the next connection.
pub async fn run_with(workers: &mut Workers, pool: SocketAddr, fingerprint: &str, token: &str, account: &str, stats: Arc<MinerStats>) -> anyhow::Result<()> {
    workers.idle();
    let result = session(workers, pool, fingerprint, token, account, stats).await;
    workers.idle();
    result
}

async fn session(workers: &mut Workers, pool: SocketAddr, fingerprint: &str, token: &str, account: &str, stats: Arc<MinerStats>) -> anyhow::Result<()> {
    let conn = crate::tls::connect(pool, fingerprint, proto::ALPN).await?;
    let (mut send, recv) = conn.open_bi().await?;
    proto::write_message(&mut send, &PoolMessage::Hello { token: token.into(), account: account.into() }).await?;
    // Read on a task of its own: a read cancelled by an outgoing share would lose bytes.
    let mut inbox = proto::spawn_reader(recv);
    let shared = workers.shared.clone();
    let share_rx = &mut workers.shares;
    let connection_epoch = workers.connection_epoch;
    // Track identities while workers or queued shares still refer to them. Weak
    // entries avoid retaining every job seen during a long-lived connection.
    let mut jobs: HashMap<u64, Weak<ActiveJob>> = HashMap::new();
    let mut rejections = RejectionLog::new();
    let result = session_loop(&mut inbox, &mut send, &shared, share_rx, connection_epoch, &mut jobs, &mut rejections, stats).await;
    if let Some(summary) = rejections.summary() {
        log::info!("{summary}");
    }
    result
}

#[allow(clippy::too_many_arguments)]
async fn session_loop(
    inbox: &mut tokio::sync::mpsc::Receiver<std::io::Result<PoolMessage>>,
    send: &mut quinn::SendStream,
    shared: &Shared,
    share_rx: &mut mpsc::UnboundedReceiver<Share>,
    connection_epoch: u64,
    jobs: &mut HashMap<u64, Weak<ActiveJob>>,
    rejections: &mut RejectionLog,
    stats: Arc<MinerStats>,
) -> anyhow::Result<()> {
    loop {
        tokio::select! {
            msg = proto::next_message(&mut *inbox) => match msg? {
                PoolMessage::Job(j) => match ActiveJob::parse(&j, connection_epoch) {
                    Some(job) => {
                        log::debug!("job {} prefix {}", job.job_id, &j.nonce_prefix[..16]);
                        let previous = jobs.get(&job.job_id).and_then(Weak::upgrade);
                        let job = match previous {
                            Some(previous) if previous.same_work(&job) => previous,
                            previous => {
                                if let Some(previous) = previous {
                                    previous.valid.store(false, Ordering::SeqCst);
                                }
                                Arc::new(job)
                            }
                        };
                        jobs.retain(|_, job| job.strong_count() != 0);
                        jobs.insert(job.job_id, Arc::downgrade(&job));
                        shared.set_job(Some(job));
                    }
                    None => log::warn!("ignoring malformed job {}", j.job_id),
                },
                PoolMessage::ShareAck { accepted, reason, found, .. } => {
                    if accepted {
                        stats.shares_accepted.fetch_add(1, Ordering::Relaxed);
                    } else {
                        stats.shares_rejected.fetch_add(1, Ordering::Relaxed);
                        if let Some(line) = rejections.observe(reason.as_deref().unwrap_or("")) {
                            log::warn!("{line}");
                        }
                    }
                    for f in found {
                        if f == "quantus" {
                            stats.quantus_blocks.fetch_add(1, Ordering::Relaxed);
                            log::info!("share was a Quantus block");
                        } else {
                            stats.z0_blocks.fetch_add(1, Ordering::Relaxed);
                            log::info!("share was a z0 block ({f})");
                        }
                    }
                }
                other => anyhow::bail!("unexpected message from pool: {other:?}"),
            },
            Some(share) = share_rx.recv() => {
                // Older jobs on this connection can still earn credit. Discard
                // only results from another connection or a reassigned job ID.
                if share.job.connection_epoch != connection_epoch || !share.job.valid.load(Ordering::SeqCst) {
                    continue;
                }
                stats.shares_sent.fetch_add(1, Ordering::Relaxed);
                proto::write_message(&mut *send, &PoolMessage::Share { job_id: share.job.job_id, nonce: hex::encode(share.nonce) }).await?;
            }
        }
    }
}

#[cfg(test)]
#[path = "miner/tests.rs"]
mod tests;
