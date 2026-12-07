#!/bin/bash
# Build release wheels into dist/. Each wheel carries the Python package and a ready-built
# mojo-nuts, so `pip install pytensor-mojo` needs no Rust.
#
#   ./build_wheels.sh            all three: macOS arm64, Linux x86-64, Linux arm64 (on a Mac)
#   ./build_wheels.sh <target>   one Rust target, e.g. x86_64-unknown-linux-gnu (CI builds
#                                the three in parallel, each on its own platform)
#
# Linux wheels are linked with zig against glibc 2.34, the oldest glibc the mojo-compiler
# wheels run on, whatever glibc the build machine has. From a Mac that is a cross-compile.
#
# Needs: cargo with rustup, and uv (for maturin and zig; nothing is installed globally).
set -euo pipefail
cd "$(dirname "$0")"
MATURIN=(uvx --with ziglang "maturin>=1.9,<2")

build() {
  case "$1" in
    *-apple-darwin) "${MATURIN[@]}" build --release --target "$1" -o dist ;;
    *-linux-gnu)
      rustup target add "$1"
      "${MATURIN[@]}" build --release --zig --target "$1" --compatibility manylinux_2_34 -o dist ;;
    *) echo "unsupported target: $1" >&2; exit 2 ;;
  esac
}

if [ $# -eq 0 ]; then
  rm -rf dist
  set -- aarch64-apple-darwin x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu
fi
for target in "$@"; do build "$target"; done
ls -l dist
