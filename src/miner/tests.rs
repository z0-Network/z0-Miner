use super::*;
use engine_cpu::{CancelCheck, EngineCandidate, FoundOrigin};
use sha2::{Digest, Sha256};
use std::sync::mpsc as sync;

#[test]
fn rejection_log_collapses_bursts_but_keeps_totals() {
    let mut log = RejectionLog::new();
    assert!(log.observe("rate limited").unwrap().contains("further rejections"));
    for _ in 2..100 {
        assert!(log.observe("rate limited").is_none());
    }
    assert!(log.observe("rate limited").unwrap().contains("100-th"));
    for _ in 101..1000 {
        assert!(log.observe("rate limited").is_none());
    }
    assert!(log.observe("rate limited").unwrap().contains("1000-th"));
    assert!(log.observe("unknown or stale job").is_some());
    let summary = log.summary().unwrap();
    assert!(summary.contains("\"rate limited\" x1000"), "{summary}");
    assert!(!summary.contains("stale"), "a single rejection is not suppressed: {summary}");
}

#[test]
fn rejection_log_without_repeats_has_no_summary() {
    let mut log = RejectionLog::new();
    assert!(log.summary().is_none());
    log.observe("rate limited");
    assert!(log.summary().is_none());
}

// Hold a search across a job change, as can happen when a GPU launch completes
// after cancellation. The test decides exactly when its result reaches the worker.
struct Search {
    header: [u8; 32],
    range: EngineRange,
    reply: sync::SyncSender<EngineStatus>,
}

impl Search {
    fn found(self) -> [u8; 64] {
        let nonce = self.range.start;
        let work = nonce.to_big_endian();
        self.reply
            .send(EngineStatus::Found {
                candidate: EngineCandidate { nonce, work, hash: U512::zero() },
                hash_count: 1,
                origin: FoundOrigin::Unknown,
            })
            .unwrap();
        work
    }
}

struct ControlledEngine(mpsc::UnboundedSender<Search>);

impl MinerEngine for ControlledEngine {
    fn name(&self) -> &'static str {
        "controlled"
    }

    fn prepare_context(&self, header_hash: [u8; 32], difficulty: U512) -> JobContext {
        JobContext::new(header_hash, difficulty)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn search_range(&self, ctx: &JobContext, range: EngineRange, cancel: &dyn CancelCheck) -> EngineStatus {
        if cancel.is_cancelled() {
            return EngineStatus::Cancelled { hash_count: 0 };
        }
        let (reply, result) = sync::sync_channel(1);
        if self.0.send(Search { header: ctx.header, range, reply }).is_err() {
            return EngineStatus::DeviceLost { hash_count: 0 };
        }
        result.recv_timeout(Duration::from_secs(10)).unwrap_or(EngineStatus::DeviceLost { hash_count: 0 })
    }
}

fn pool() -> (quinn::Endpoint, String) {
    let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    let fingerprint = hex::encode(Sha256::digest(cert.cert.der()));
    let id = crate::tls::Identity {
        cert: cert.cert.der().clone(),
        key: rustls::pki_types::PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()),
        fingerprint: fingerprint.clone(),
    };
    (crate::tls::server("127.0.0.1:0".parse().unwrap(), &id, proto::ALPN).unwrap(), fingerprint)
}

async fn accept(pool: &quinn::Endpoint) -> (quinn::Connection, quinn::SendStream, quinn::RecvStream) {
    let conn = pool.accept().await.unwrap().await.unwrap();
    let (send, mut recv) = conn.accept_bi().await.unwrap();
    assert_eq!(proto::read_message(&mut recv).await.unwrap(), PoolMessage::Hello { token: "test".into(), account: "worker".into() });
    (conn, send, recv)
}

fn job(job_id: u64, marker: u8) -> PoolMessage {
    PoolMessage::Job(PoolJob {
        job_id,
        pre_hash: hex::encode([marker; 32]),
        nonce_prefix: hex::encode([marker; 32]),
        share_target: hex::encode([0xff; 64]),
    })
}

async fn replaced_job(reconnect: bool, replacements: Vec<PoolMessage>, forward_old: bool) {
    let (pool, fingerprint) = pool();
    let addr = pool.local_addr().unwrap();
    let (search_tx, mut searches) = mpsc::unbounded_channel();
    let stats = Arc::new(MinerStats::default());
    let mut workers = Workers::spawn(vec![Arc::new(ControlledEngine(search_tx))], stats.clone());
    let shared = workers.shared.clone();
    let client_stats = stats.clone();
    let client = tokio::spawn(async move {
        loop {
            let _ = run_with(&mut workers, addr, &fingerprint, "test", "worker", client_stats.clone()).await;
        }
    });

    // Always stop the client, including when the test reaches its deadline.
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        let (mut conn, mut send, mut recv) = accept(&pool).await;
        proto::write_message(&mut send, &job(7, 1)).await.unwrap();
        let old = searches.recv().await.unwrap();
        assert_eq!(old.header, [1; 32]);

        if reconnect {
            conn.close(0u32.into(), b"test reconnect");
            (conn, send, recv) = accept(&pool).await;
        }
        let mut new_id = 0;
        let mut new_header = [0; 32];
        for replacement in replacements {
            let PoolMessage::Job(j) = &replacement else { panic!("expected a pool job") };
            new_id = j.job_id;
            new_header = proto::hex32(&j.pre_hash).unwrap();
            let generation = shared.generation.load(Ordering::SeqCst);
            proto::write_message(&mut send, &replacement).await.unwrap();
            // Wait for each publication, including identical job announcements.
            while shared.generation.load(Ordering::SeqCst) == generation {
                tokio::task::yield_now().await;
            }
        }
        let old_nonce = old.found();
        let current = searches.recv().await.unwrap();
        assert_eq!(current.header, new_header);
        let nonce = current.found();
        let mut expected = Vec::new();
        if forward_old {
            expected.push(PoolMessage::Share { job_id: 7, nonce: hex::encode(old_nonce) });
        }
        expected.push(PoolMessage::Share { job_id: new_id, nonce: hex::encode(nonce) });
        let mut received = Vec::new();
        for share in &expected {
            let actual = proto::read_message(&mut recv).await.unwrap();
            let matches = actual == *share;
            received.push(actual);
            if !matches {
                break;
            }
        }
        let sent = stats.shares_sent.load(Ordering::Relaxed);
        conn.close(0u32.into(), b"test complete");
        (received, sent, expected)
    })
    .await;
    client.abort();
    let _ = client.await;
    drop(searches);
    pool.close(0u32.into(), b"test complete");
    let (received, sent, expected) = result.expect("local pool test exceeded its deadline");
    assert_eq!(received, expected, "only shares still eligible on this connection should reach the pool");
    assert_eq!(sent, expected.len() as u64, "only transmitted shares must count as sent");
}

#[tokio::test]
async fn sends_late_share_after_job_replacement() {
    replaced_job(false, vec![job(8, 2)], true).await;
}

#[tokio::test]
async fn drops_late_share_when_pool_reuses_job_id() {
    replaced_job(false, vec![job(7, 2)], false).await;
}

#[tokio::test]
async fn drops_late_share_after_reconnect_with_reused_job_id() {
    replaced_job(true, vec![job(7, 2)], false).await;
}

#[tokio::test]
async fn drops_late_share_after_reconnect_with_different_job_id() {
    replaced_job(true, vec![job(8, 2)], false).await;
}

#[tokio::test]
async fn drops_late_share_after_reconnect_with_identical_job() {
    replaced_job(true, vec![job(7, 1)], false).await;
}

#[tokio::test]
async fn sends_late_share_after_identical_job_announcement() {
    replaced_job(false, vec![job(7, 1)], true).await;
}

#[tokio::test]
async fn sends_late_share_after_many_job_replacements() {
    replaced_job(false, (8..136).map(|id| job(id, 2)).collect(), true).await;
}

#[tokio::test]
async fn drops_late_share_when_older_job_id_is_reused() {
    replaced_job(false, vec![job(8, 2), job(7, 3)], false).await;
}

#[tokio::test]
async fn does_not_revive_share_after_job_id_is_reused_twice() {
    replaced_job(false, vec![job(7, 2), job(7, 1)], false).await;
}

#[tokio::test]
async fn drops_late_share_when_header_changes_with_same_prefix() {
    let PoolMessage::Job(mut replacement) = job(7, 1) else { unreachable!() };
    replacement.pre_hash = hex::encode([2; 32]);
    replaced_job(false, vec![PoolMessage::Job(replacement)], false).await;
}

#[tokio::test]
async fn drops_late_share_when_prefix_changes_with_same_header() {
    let PoolMessage::Job(mut replacement) = job(7, 1) else { unreachable!() };
    replacement.nonce_prefix = hex::encode([2; 32]);
    replaced_job(false, vec![PoolMessage::Job(replacement)], false).await;
}

#[tokio::test]
async fn drops_late_share_when_target_changes_with_same_header_and_prefix() {
    let PoolMessage::Job(mut replacement) = job(7, 1) else { unreachable!() };
    replacement.share_target = hex::encode([0x7f; 64]);
    replaced_job(false, vec![PoolMessage::Job(replacement)], false).await;
}
