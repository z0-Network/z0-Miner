#!/usr/bin/env bash
# Build the z0-miner release archive for Linux, or Windows cross-built with mingw-w64, into dist/.
#
#   scripts/build.sh             CPU + wgpu + CUDA   z0-miner-<version>-linux-<arch>-cuda.tar.gz
#   scripts/build.sh --no-cuda   CPU + wgpu          z0-miner-<version>-linux-<arch>.tar.gz
#   scripts/build.sh --windows   x86_64-pc-windows-gnu, z0-miner-<version>-windows-x86_64[-cuda].zip
#
# CUDA is loaded at run time, so no CUDA toolkit is needed to build. Windows CUDA archives carry
# NVIDIA NVRTC from NVRTC_DIR (the CUDA toolkit directory), with NVIDIA's EULA.
# Set HEAVY to a wrapper command (for example a memory-capped scope) to run cargo under it.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
features="wgpu,cuda"
suffix="-cuda"
windows=0
for a in "$@"; do
    case "$a" in
        --no-cuda) features="wgpu"; suffix="" ;;
        --windows) windows=1 ;;
        *) echo "build.sh: unknown argument $a" >&2; exit 2 ;;
    esac
done
tdir="${CARGO_TARGET_DIR:-$root/target}"
targs=()
exe=""
os="linux-$(uname -m)"
if [ "$windows" = 1 ]; then
    targs=(--target x86_64-pc-windows-gnu)
    tdir="$tdir/x86_64-pc-windows-gnu"
    exe=".exe"
    os="windows-x86_64"
fi

export CARGO_INCREMENTAL=0
for m in "$HOME=/build" "${CARGO_HOME:-$HOME/.cargo}=/cargo" "${RUSTUP_HOME:-$HOME/.rustup}=/rustup" "$root=/z0-miner"; do
    RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$m"
done
export RUSTFLAGS
${HEAVY:-} cargo build --release --locked --manifest-path "$root/Cargo.toml" \
    --no-default-features --features "$features" "${targs[@]}"

version="$(sed -n "s/^version = \"\(.*\)\"/\1/p" "$root/Cargo.toml" | head -1)"
name="z0-miner-$version-$os$suffix"
out="$root/dist/$name"
rm -rf "$out" && mkdir -p "$out"
cp "$tdir/release/z0-miner$exe" "$out/"
cp "$root/README.md" "$out/README.md"
cp "$root/LICENSE" "$out/LICENSE"
cp "$root/NOTICE" "$out/NOTICE"
if [ "$windows" = 1 ]; then cp "$root/start/mine.bat" "$out/"; else install -m 755 "$root/start/mine.sh" "$out/"; fi
if [ "$windows" = 1 ] && [ -n "$suffix" ]; then
    nv="${NVRTC_DIR:?set NVRTC_DIR to the CUDA toolkit directory with bin/x64/nvrtc64_*.dll}"
    cp "$nv"/bin/x64/nvrtc64_*.dll "$nv"/bin/x64/nvrtc-builtins64_*.dll "$out/"
    cp "$nv/EULA.txt" "$out/NVIDIA-EULA.txt"
fi
if [ "$windows" = 1 ]; then
    archive="$name.zip"
    (cd "$root/dist" && rm -f "$archive" && python3 -c 'import shutil,sys; shutil.make_archive(sys.argv[1], "zip", ".", sys.argv[1])' "$name")
else
    archive="$name.tar.gz"
    tar -C "$root/dist" --sort=name --owner=0 --group=0 --numeric-owner -cf - "$name" | gzip -9n > "$root/dist/$archive"
fi
(cd "$root/dist" && sha256sum "$archive" > "$archive.sha256")
echo "built $root/dist/$archive (features: $features)"
[ "$windows" = 1 ] || "$out/z0-miner" --version
