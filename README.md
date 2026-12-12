# z0-Miner

`z0-miner` mines the QPoW family of z0. QPoW is merged mined with Quantus, so one search counts
for both chains. The miner runs the Quantus engines with the z0 block commitment in the upper
half of the nonce, on NVIDIA GPUs (CUDA), AMD, Intel, Apple and NVIDIA GPUs (wgpu), or the CPU.

## Downloads

Each release has a Windows and a Linux archive. They mine on NVIDIA cards through CUDA, on AMD,
Intel and NVIDIA cards through Vulkan, or on the CPU. Check the archive against `SHA256SUMS`.

## Quick start

1. Unpack the archive.
2. Open `mine.bat` (Windows) or `mine.sh` (Linux) in a text editor and put your z0 address
   or pool worker ID (`z0w...`) after `ADDRESS=`.
3. Run it. The miner connects to the z0 pool and the pool pays your address in Z0.

Always start `mine.bat` or `mine.sh`. `z0-miner.exe` started on its own, for example by a
double-click, only shows its help and closes. The pool site has the same steps:
https://pool.z0.network

## Requirements

| Card | Engine | Needs |
|---|---|---|
| NVIDIA | `cuda` | NVIDIA driver 580 or newer. The Windows CUDA build includes NVRTC. On Linux, NVRTC from the CUDA Toolkit 12.x or 13.x |
| NVIDIA, AMD, Intel | `wgpu` | a current driver with Vulkan (Windows or Linux) |
| Apple | `wgpu` | macOS (Metal), build from source |
| none | `cpu` | nothing |

Building needs Rust (stable) and a C toolchain. CUDA is loaded at run time, so the CUDA build
needs no toolkit to compile.

## Build

```
cargo build --release --locked                                       # CPU and wgpu
cargo build --release --locked --no-default-features --features wgpu,cuda   # CPU, wgpu and CUDA
```

Release archives: `scripts/build.sh` and `scripts/build.sh --no-cuda` on Linux,
`scripts\build.ps1` and `scripts\build.ps1 -NoCuda` on Windows. They land in `dist/`.

## Run

List the devices, then mine to your z0 address:

```
z0-miner devices
z0-miner --address <your z01 address>
```

Without other options the miner uses the z0 mainnet pool. It fetches the pool address,
certificate pin and token from the pool website, registers your address and prints the pool,
worker and payout address before it starts. It picks CUDA, then wgpu, then the CPU.

Another pool:

```
z0-miner --address <your z01 address> --pool-site https://pool.example
z0-miner --pool host:7777 --pool-cert-sha256 <fingerprint> --token <token> --account <worker id>.<rig>
```

Solo mining runs a z0 pool next to your own `z0d` and points the miner at it the same way.
Test and dev networks: `--network test` or `--network dev`.

| Option | Meaning |
|---|---|
| `--engine cpu\|cuda\|wgpu\|auto` | engine |
| `--devices 0,1` | GPUs from `z0-miner devices` |
| `--cpu-workers N` | CPU threads |
| `--rig NAME` | rig name shown on the pool |
| `--gpu-throttle-ms N` | pause between GPU launches, keeps a desktop responsive |

Benchmark without a pool:

```
z0-miner benchmark
z0-miner benchmark --engine cuda --duration 30 --json
```

## License

Apache-2.0, see [LICENSE](LICENSE). The Quantus engines in `quantus/` come from
[quantus-miner](https://github.com/Quantus-Network/quantus-miner) under Apache-2.0, see
[NOTICE](NOTICE).

https://z0.network
https://discord.gg/3CmJRzxSU4
