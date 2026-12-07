#!/bin/bash
# Build the release wheels into dist/: macOS arm64, Linux x86-64 and Linux arm64.
#
# Each wheel carries the Python package and a ready-built mojo-nuts, so `pip install
# pytensor-mojo` needs no Rust. The Linux wheels are cross-compiled from this machine with
# zig as the linker, for glibc 2.34, the oldest glibc the mojo-compiler wheels run on.
#
# Needs: cargo with rustup, and uv (for maturin and zig; nothing is installed globally).
set -euo pipefail
cd "$(dirname "$0")"
MATURIN=(uvx --with ziglang "maturin>=1.9,<2")
LINUX_TARGETS=(x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu)

rustup target add "${LINUX_TARGETS[@]}"
rm -rf dist
"${MATURIN[@]}" build --release -o dist
for target in "${LINUX_TARGETS[@]}"; do
  "${MATURIN[@]}" build --release --zig --target "$target" --compatibility manylinux_2_34 -o dist
done
ls -l dist
