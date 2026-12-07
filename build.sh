#!/bin/bash
# Build all Mojo extension modules as shared libs (-O3 is the default for mojo build).
set -e
cd "$(dirname "$0")/mojo_src"
for f in *.mojo; do
  m="${f%.mojo}"
  mojo build "$f" --emit shared-lib -o "$m.so" 2>&1 | grep -v "built for newer macOS" || true
  test -f "$m.so"
done
echo "built: $(ls *.so | tr '\n' ' ')"
# C-ABI model libraries for the Rust sampler: mojo_capi/<name>_capi.mojo -> lib<name>.dylib on
# macOS, lib<name>.so on Linux (the suffix of pytensor_mojo._paths.LIB_SUFFIX).
if [ "$(uname -s)" = Darwin ]; then ext=dylib; else ext=so; fi
cd ../mojo_capi
for f in *_capi.mojo; do
  m="${f%_capi.mojo}"
  mojo build "$f" --emit shared-lib -o "lib$m.$ext" 2>&1 | grep -v "built for newer macOS" || true
  test -f "lib$m.$ext"
done
echo "built: $(ls lib*."$ext" | tr '\n' ' ')"
