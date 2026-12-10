//! The `z0-miner` command line: mine on a z0 pool, list devices, benchmark.
//!
//! ```text
//! z0-miner --address <your z01 address> [--rig NAME] [--engine auto]      (mainnet pool, defaults)
//! z0-miner --pool HOST:9933 --pool-cert-sha256 <hex> --token <token> --account <worker-id>.<rig>
//! z0-miner devices [--json]
//! z0-miner benchmark [--engine all] [--duration 10] [--json]
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use engine_cpu::MinerEngine;
use serde::Serialize;

use super::bench::{self, BenchOptions, BenchResult, Mode};
use super::engines::{self, Built, EngineChoice, EngineKind, EngineOptions};
use super::MinerStats;

#[derive(Parser, Debug)]
#[command(name = "z0-miner", version, about = "z0 QPoW miner: Quantus-compatible work with the z0 commitment in the nonce (CPU, NVIDIA CUDA, wgpu for AMD/Intel/Apple/NVIDIA)")]
#[command(args_conflicts_with_subcommands = true)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    mine: MineArgs,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List the devices each engine can mine on (indices for --devices).
    Devices {
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Measure the raw hashrate per engine and device, with and without the z0 nonce prefix.
    Benchmark(BenchArgs),
}

#[derive(Args, Debug, Clone)]
struct EngineArgs {
    /// GPU device indices for the chosen GPU engine, comma separated (see `z0-miner devices`).
    /// Default: every discrete GPU the engine selects by itself.
    #[arg(long, value_delimiter = ',')]
    devices: Option<Vec<usize>>,
    /// CPU worker threads. With `--engine cpu` the default is every logical core; with a GPU
    /// engine CPU workers are added only when this is given.
    #[arg(long)]
    cpu_workers: Option<usize>,
    /// Nonces per GPU launch (default 8388608 for cuda, 4194304 for wgpu).
    #[arg(long, alias = "cuda-batch")]
    gpu_batch: Option<u32>,
    /// wgpu: also use integrated GPUs when a discrete GPU is present.
    #[arg(long)]
    allow_integrated: bool,
    /// Pause between GPU launches in milliseconds (keeps a desktop usable).
    #[arg(long, default_value = "0")]
    gpu_throttle_ms: u64,
}

impl EngineArgs {
    fn options(&self) -> EngineOptions {
        EngineOptions {
            cpu_workers: self.cpu_workers.filter(|n| *n > 0),
            devices: self.devices.clone(),
            gpu_batch: self.gpu_batch,
            allow_integrated: self.allow_integrated,
            throttle_ms: self.gpu_throttle_ms,
        }
    }
}

#[derive(Args, Debug)]
struct MineArgs {
    /// Your z0 payout address. The miner registers it with the pool and mines as
    /// `<worker-id>.<rig>`; the pool pays this address in Z0. Not needed with --account.
    #[arg(long, env = "Z0_ADDRESS")]
    address: Option<String>,
    /// Rig name shown on the pool (with --address).
    #[arg(long, default_value = super::endpoint::DEFAULT_RIG)]
    rig: String,
    /// z0 network: main (default), test or dev. Picks the default pool.
    #[arg(long, default_value = "main")]
    network: super::endpoint::Network,
    /// Pool website: the lane address, certificate pin and token come from its /api/config.
    /// Default: the network's pool (mainnet: https://pool.z0.network).
    #[arg(long)]
    pool_site: Option<String>,
    /// Pool address, host:port (QUIC/UDP). Default: the QPoW lane the pool website lists.
    #[arg(long)]
    pool: Option<String>,
    /// The pool certificate's SHA-256 (hex), as published by the pool.
    #[arg(long, conflicts_with = "pool_cert_sha256_file")]
    pool_cert_sha256: Option<String>,
    /// File with the pool certificate's SHA-256 (the pool's tls/cert-sha256).
    #[arg(long)]
    pool_cert_sha256_file: Option<PathBuf>,
    /// The pool's miner token.
    #[arg(long, env = "Z0_POOL_TOKEN", hide_env_values = true, conflicts_with = "token_file")]
    token: Option<String>,
    /// File with the pool's miner token.
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Worker name credited with this miner's shares, `<worker-id>.<rig>` (from the pool's
    /// registration). Instead of --address.
    #[arg(long, conflicts_with = "address")]
    account: Option<String>,
    /// Engine: cpu, cuda (NVIDIA), wgpu (AMD, Intel, Apple, NVIDIA over Vulkan/DX12/Metal) or
    /// auto (cuda, else wgpu, else cpu). Without it: `--cpu-workers N` alone means CPU only,
    /// otherwise auto.
    #[arg(long)]
    engine: Option<EngineChoice>,
    #[command(flatten)]
    engines: EngineArgs,
    /// Deprecated: same as `--engine cuda` (the value is ignored: one worker per device).
    #[arg(long, default_value = "0", hide = true)]
    cuda_workers: usize,
    /// Seconds to wait before reconnecting after the pool connection drops (0 = exit instead).
    #[arg(long, default_value = "5")]
    reconnect_secs: u64,
}

#[derive(Args, Debug)]
struct BenchArgs {
    /// Engines to measure: all, auto, or a comma separated list of cpu, cuda, wgpu.
    #[arg(long, default_value = "all")]
    engine: String,
    #[command(flatten)]
    engines: EngineArgs,
    /// Seconds measured per device and mode.
    #[arg(long, default_value = "10")]
    duration: f64,
    /// Seconds of unmeasured warm-up per device and mode.
    #[arg(long, default_value = "2")]
    warmup: f64,
    /// Measure only the z0-prefix mode (skip the free-nonce run).
    #[arg(long, conflicts_with = "only_free")]
    only_prefix: bool,
    /// Measure only the free-nonce mode.
    #[arg(long)]
    only_free: bool,
    /// Search with a real share target (one hit per this many hashes) and verify every hit on
    /// the CPU. Default: an unreachable target.
    #[arg(long)]
    share_difficulty: Option<u64>,
    /// Print JSON (one document) instead of the table.
    #[arg(long)]
    json: bool,
    /// Also write the JSON document to this file.
    #[arg(long)]
    output: Option<PathBuf>,
}

type EngineList = (Vec<Built>, Vec<(EngineKind, String)>);

fn engine_list(spec: &str, opts: &EngineOptions) -> anyhow::Result<EngineList> {
    let mut built = Vec::new();
    let mut unavailable = Vec::new();
    let spec = spec.to_ascii_lowercase();
    if spec == "auto" {
        built.push(engines::build_auto(opts));
        return Ok((built, unavailable));
    }
    let kinds: Vec<EngineKind> = if spec == "all" {
        vec![EngineKind::Cpu, EngineKind::Cuda, EngineKind::Wgpu]
    } else {
        spec.split(',')
            .map(|s| match s.trim().parse::<EngineChoice>() {
                Ok(EngineChoice::Only(k)) => Ok(k),
                Ok(EngineChoice::Auto) => Err(anyhow::anyhow!("auto cannot be combined with other engines")),
                Err(e) => Err(anyhow::anyhow!(e)),
            })
            .collect::<anyhow::Result<_>>()?
    };
    for kind in kinds {
        match engines::build(kind, opts) {
            Ok(b) => built.push(b),
            Err(e) => unavailable.push((kind, e.to_string())),
        }
    }
    Ok((built, unavailable))
}

#[derive(Serialize)]
struct PrefixCost {
    engine: EngineKind,
    device_index: usize,
    device: String,
    free_hashrate: f64,
    prefix_hashrate: f64,
    /// prefix / free; 1.0 means the z0 prefix costs nothing.
    ratio: f64,
}

#[derive(Serialize)]
struct BenchReport {
    miner: String,
    os: &'static str,
    arch: &'static str,
    duration_secs: f64,
    share_difficulty: Option<u64>,
    results: Vec<BenchResult>,
    prefix_cost: Vec<PrefixCost>,
    unavailable: Vec<(EngineKind, String)>,
}

fn benchmark(args: BenchArgs) -> anyhow::Result<()> {
    anyhow::ensure!(args.duration > 0.0 && args.duration.is_finite() && args.warmup >= 0.0, "bad --duration or --warmup");
    let (built, unavailable) = engine_list(&args.engine, &args.engines.options())?;
    let modes = match (args.only_free, args.only_prefix) {
        (true, _) => vec![Mode::Free],
        (_, true) => vec![Mode::Prefix],
        _ => vec![Mode::Free, Mode::Prefix],
    };
    let opts = BenchOptions {
        duration: Duration::from_secs_f64(args.duration),
        warmup: Duration::from_secs_f64(args.warmup),
        modes,
        share_difficulty: args.share_difficulty.filter(|d| *d > 0),
    };
    let mut results = Vec::new();
    for b in &built {
        log::info!("benchmarking {} ({} device(s), {} worker(s))", b.kind.as_str(), b.devices.len().max(1), b.workers);
        results.extend(bench::run(b, &opts));
    }
    let mut prefix_cost = Vec::new();
    for free in results.iter().filter(|r| r.mode == Mode::Free) {
        if let Some(p) = results.iter().find(|r| r.mode == Mode::Prefix && r.engine == free.engine && r.device_index == free.device_index) {
            prefix_cost.push(PrefixCost {
                engine: free.engine,
                device_index: free.device_index,
                device: free.device.clone(),
                free_hashrate: free.hashrate,
                prefix_hashrate: p.hashrate,
                ratio: p.hashrate / free.hashrate.max(1e-9),
            });
        }
    }
    let report = BenchReport {
        miner: format!("z0-miner {}", env!("CARGO_PKG_VERSION")),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        duration_secs: args.duration,
        share_difficulty: opts.share_difficulty,
        results,
        prefix_cost,
        unavailable,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(path) = &args.output {
        std::fs::write(path, &json)?;
    }
    if args.json {
        println!("{json}");
        return Ok(());
    }
    println!("{:<6} {:<3} {:<44} {:<7} {:>14} {:>9} {:>7}", "engine", "dev", "device", "mode", "hashrate", "seconds", "shares");
    for r in &report.results {
        let shares = if report.share_difficulty.is_some() { format!("{}/{}", r.shares_valid, r.shares_found) } else { "-".into() };
        let mode = if r.mode == Mode::Free { "free" } else { "prefix" };
        println!("{:<6} {:<3} {:<44} {:<7} {:>14} {:>9.2} {:>7}", r.engine.as_str(), r.device_index, r.device, mode, r.hashrate_text, r.seconds, shares);
    }
    for c in &report.prefix_cost {
        println!("{} device {}: z0 prefix / free nonce = {:.3}", c.engine.as_str(), c.device_index, c.ratio);
    }
    for (kind, why) in &report.unavailable {
        println!("{} not measured: {why}", kind.as_str());
    }
    Ok(())
}

fn devices(json: bool) -> anyhow::Result<()> {
    let report = engines::list_devices();
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("{:<6} {:<5} {:<8} {:<14} {:<8} name", "engine", "index", "backend", "type", "default");
    for d in &report.devices {
        println!("{:<6} {:<5} {:<8} {:<14} {:<8} {}  {}", d.engine.as_str(), d.index, d.backend, d.kind, if d.default { "yes" } else { "no" }, d.name, d.detail);
    }
    for (kind, why) in &report.unavailable {
        println!("{} unavailable: {why}", kind.as_str());
    }
    println!("select with: --engine <engine> --devices <index>[,<index>...]");
    Ok(())
}

fn secret(value: &Option<String>, file: &Option<PathBuf>, what: &str) -> anyhow::Result<String> {
    match (value, file) {
        (Some(v), _) => Ok(v.trim().to_string()),
        (None, Some(f)) => Ok(std::fs::read_to_string(f).map_err(|e| anyhow::anyhow!("{what}: cannot read {}: {e}", f.display()))?.trim().to_string()),
        (None, None) => anyhow::bail!("{what} is required (see --help)"),
    }
}

fn mining_engines(args: &MineArgs) -> anyhow::Result<Vec<Built>> {
    let opts = args.engines.options();
    let choice = match args.engine {
        Some(c) => c,
        None if args.cuda_workers > 0 => EngineChoice::Only(EngineKind::Cuda),
        None if opts.cpu_workers.is_some() => EngineChoice::Only(EngineKind::Cpu),
        None => EngineChoice::Auto,
    };
    let mut built = vec![match choice {
        EngineChoice::Auto => engines::build_auto(&opts),
        EngineChoice::Only(kind) => engines::build(kind, &opts)?,
    }];
    // CPU threads next to a GPU engine only on request.
    if built[0].kind != EngineKind::Cpu {
        if let Some(n) = opts.cpu_workers {
            built.push(engines::build_cpu(n));
        }
    }
    Ok(built)
}

async fn resolve(pool: &str) -> anyhow::Result<SocketAddr> {
    if let Ok(a) = pool.parse() {
        return Ok(a);
    }
    tokio::net::lookup_host(pool).await?.next().ok_or_else(|| anyhow::anyhow!("pool address {pool} did not resolve"))
}

/// Where to mine and as whom: flags first, the rest from the pool's website.
struct Endpoint {
    pool: String,
    fingerprint: String,
    token: String,
    account: String,
    site: Option<String>,
}

fn endpoint(args: &MineArgs) -> anyhow::Result<Endpoint> {
    use super::endpoint as ep;
    let given = |v: &Option<String>, f: &Option<PathBuf>, what: &str| if v.is_some() || f.is_some() { secret(v, f, what).map(Some) } else { Ok(None) };
    let mut fingerprint = given(&args.pool_cert_sha256, &args.pool_cert_sha256_file, "--pool-cert-sha256-file")?;
    let mut token = given(&args.token, &args.token_file, "--token-file")?;
    let mut pool = args.pool.clone();
    let site = args.pool_site.clone().or_else(|| args.network.pool_site());
    if args.account.is_none() && args.address.is_none() {
        anyhow::bail!(
            "give your z0 payout address: z0-miner --address <your {} address>{}\n(or --account <worker-id>.<rig> if you registered on the pool's website)",
            args.network.address_prefix(),
            site.as_deref().map(|s| format!("\nThe pool is {s}; it pays that address in Z0.")).unwrap_or_default()
        );
    }
    if let Some(a) = &args.address {
        ep::check_address(args.network, a)?;
    }
    if pool.is_none() || fingerprint.is_none() || token.is_none() {
        let s = site.as_deref().ok_or_else(|| anyhow::anyhow!("{} has no default pool: give --pool-site, or --pool, --pool-cert-sha256 and --token", args.network.name()))?;
        match ep::fetch_lane(s, "qpow") {
            Ok(lane) => {
                if !lane.network.is_empty() && lane.network != args.network.name() {
                    anyhow::bail!("{s} runs {}, not {} (pass --network)", lane.network, args.network.name());
                }
                pool = pool.or(Some(lane.address()));
                fingerprint = fingerprint.or(lane.cert_sha256);
                token = token.or(lane.token);
            }
            Err(e) => {
                log::warn!("pool website {s}: {e}");
                pool = pool.or_else(|| args.network.fallback_lane("qpow"));
            }
        }
    }
    let fingerprint = fingerprint.ok_or_else(|| anyhow::anyhow!("the pool certificate pin is unknown: pass --pool-cert-sha256 (shown on the pool's start page)"))?;
    let token = token.ok_or_else(|| anyhow::anyhow!("the pool token is unknown: pass --token (shown on the pool's start page)"))?;
    let pool = pool.ok_or_else(|| anyhow::anyhow!("no pool address: pass --pool host:port"))?;
    let account = match (&args.account, &args.address) {
        (Some(a), _) => a.clone(),
        (None, Some(addr)) => {
            let s = site.as_deref().ok_or_else(|| anyhow::anyhow!("registering --address needs the pool website: pass --pool-site"))?;
            ep::username(&ep::register(s, addr)?, &args.rig)
        }
        (None, None) => unreachable!("checked above"),
    };
    Ok(Endpoint { pool, fingerprint, token, account, site })
}

fn mine(args: MineArgs) -> anyhow::Result<()> {
    let Endpoint { pool, fingerprint, token, account, site } = endpoint(&args)?;
    log::info!("{}", super::endpoint::first_run_message(args.network, site.as_deref(), &pool, &account, args.address.as_deref()));
    // Engines start before the async runtime: GPU initialisation blocks.
    let built = mining_engines(&args)?;
    let mut threads: Vec<Arc<dyn MinerEngine>> = Vec::new();
    for b in &built {
        if b.devices.is_empty() {
            log::info!("engine {}: {} worker thread(s)", b.kind.as_str(), b.workers);
        } else {
            log::info!("engine {}: {} (batch {} nonces)", b.kind.as_str(), b.devices.join(", "), b.batch);
        }
        threads.extend((0..b.workers).map(|_| b.engine.clone()));
    }
    anyhow::ensure!(!threads.is_empty(), "no workers");

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let stats = Arc::new(MinerStats::default());
        {
            let stats = stats.clone();
            tokio::spawn(async move {
                let (mut last, mut t) = (0u64, Instant::now());
                let (t0, mut first) = (Instant::now(), None);
                loop {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    let h = stats.hashes.load(Ordering::Relaxed);
                    let rate = (h - last) as f64 / t.elapsed().as_secs_f64();
                    (last, t) = (h, Instant::now());
                    // Average since the first interval with work (skips the connect time).
                    let (h0, since) = *first.get_or_insert((h, Instant::now()));
                    let avg = if h > h0 { (h - h0) as f64 / since.elapsed().as_secs_f64().max(1e-9) } else { rate };
                    log::info!(
                        "{} (avg {}, up {}s) | shares sent {} ok {} bad {} | quantus blocks {} | z0 blocks {}",
                        pow_core::format_hashrate(rate),
                        pow_core::format_hashrate(avg),
                        t0.elapsed().as_secs(),
                        stats.shares_sent.load(Ordering::Relaxed),
                        stats.shares_accepted.load(Ordering::Relaxed),
                        stats.shares_rejected.load(Ordering::Relaxed),
                        stats.quantus_blocks.load(Ordering::Relaxed),
                        stats.z0_blocks.load(Ordering::Relaxed),
                    );
                }
            });
        }
        let mut workers = super::Workers::spawn(threads, stats.clone());
        loop {
            let result = match resolve(&pool).await {
                Ok(addr) => {
                    log::info!("connecting to pool {addr} as {account}");
                    super::run_with(&mut workers, addr, &fingerprint, &token, &account, stats.clone()).await
                }
                Err(e) => Err(e),
            };
            let err = result.err().map(|e| e.to_string()).unwrap_or_else(|| "connection closed".into());
            if args.reconnect_secs == 0 {
                anyhow::bail!("pool connection ended: {err}");
            }
            log::warn!("pool connection ended: {err}; retrying in {}s", args.reconnect_secs);
            tokio::time::sleep(Duration::from_secs(args.reconnect_secs)).await;
        }
    })
}

/// Entry point of the `z0-miner` binary.
pub fn main() -> anyhow::Result<()> {
    // The upstream engines log every search call at info level; keep them to warnings unless
    // RUST_LOG says otherwise.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,cuda_engine=warn,gpu_engine=warn")).init();
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Devices { json }) => devices(json),
        Some(Command::Benchmark(args)) => benchmark(args),
        None => mine(cli.mine),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_and_new_command_lines_parse() {
        // The dev service's command line (before --engine existed).
        let c = Cli::try_parse_from(["z0-miner", "--pool-cert-sha256-file", "c", "--token-file", "t", "--account", "a", "--cpu-workers", "1"]).unwrap();
        assert!(c.command.is_none() && c.mine.engine.is_none() && c.mine.engines.cpu_workers == Some(1));
        let c = Cli::try_parse_from(["z0-miner", "--pool-cert-sha256-file", "c", "--token-file", "t", "--cuda-workers", "1", "--cuda-batch", "4194304"]).unwrap();
        assert_eq!((c.mine.cuda_workers, c.mine.engines.gpu_batch), (1, Some(4194304)));
        let c = Cli::try_parse_from(["z0-miner", "--pool", "pool.example:9933", "--pool-cert-sha256", "ab", "--token", "t", "--engine", "wgpu", "--devices", "0,2"]).unwrap();
        assert_eq!(c.mine.engine, Some(EngineChoice::Only(EngineKind::Wgpu)));
        assert_eq!(c.mine.engines.devices, Some(vec![0, 2]));
        let c = Cli::try_parse_from(["z0-miner", "benchmark", "--engine", "cpu,wgpu", "--duration", "3", "--json"]).unwrap();
        assert!(matches!(c.command, Some(Command::Benchmark(ref b)) if b.json && b.engine == "cpu,wgpu"));
        assert!(matches!(Cli::try_parse_from(["z0-miner", "devices"]).unwrap().command, Some(Command::Devices { json: false })));
        assert!(Cli::try_parse_from(["z0-miner", "--engine", "opencl"]).is_err());
    }

    #[test]
    fn mainnet_defaults_and_first_run() {
        use crate::miner::endpoint::Network;
        // Out of the box: mainnet, the pool website decides the lane.
        let c = Cli::try_parse_from(["z0-miner", "--address", "z01abc"]).unwrap();
        assert_eq!((c.mine.network, c.mine.pool.as_deref(), c.mine.rig.as_str()), (Network::Main, None, "rig1"));
        assert!(Cli::try_parse_from(["z0-miner", "--address", "z01abc", "--account", "w.r"]).is_err());
        // No payout address and no account: a clear message, nothing contacted.
        let c = Cli::try_parse_from(["z0-miner"]).unwrap();
        let e = endpoint(&c.mine).err().unwrap().to_string();
        assert!(e.contains("--address") && e.contains("z01") && e.contains("pool.z0.network"), "{e}");
        // An address of another network is refused before any request.
        let c = Cli::try_parse_from(["z0-miner", "--address", "z0dev1abc"]).unwrap();
        assert!(endpoint(&c.mine).is_err());
        // Everything given: no website needed (the lab and operator command lines).
        let c = Cli::try_parse_from(["z0-miner", "--pool", "127.0.0.1:9933", "--pool-cert-sha256", "ab", "--token", "t", "--account", "w.cpu"]).unwrap();
        let e = endpoint(&c.mine).unwrap();
        assert_eq!((e.pool.as_str(), e.fingerprint.as_str(), e.token.as_str(), e.account.as_str()), ("127.0.0.1:9933", "ab", "t", "w.cpu"));
        // Test network: no public pool yet, so the flags are required.
        let c = Cli::try_parse_from(["z0-miner", "--network", "test", "--account", "w.r"]).unwrap();
        assert!(endpoint(&c.mine).err().unwrap().to_string().contains("no default pool"));
    }
}
