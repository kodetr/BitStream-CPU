#!/usr/bin/env bash
# BitStream-CPU 100% Standalone Pure-CPU Build & Test Script
# Zero external dependencies outside this BitStream-CPU folder.
# Usage: ./build.sh [--test]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TEST=0

for arg in "$@"; do
  case "$arg" in
    --test) RUN_TEST=1 ;;
    *) echo "Usage: ./build.sh [--test]"; exit 1 ;;
  esac
done

echo "[BitStream-CPU] Configuring standalone pure-CPU build inside $ROOT_DIR/build ..."
cmake -S "$ROOT_DIR" -B "$ROOT_DIR/build" -DCMAKE_BUILD_TYPE=Release

echo "[BitStream-CPU] Building all 6 self-contained static executables into $ROOT_DIR/bin ..."
cmake --build "$ROOT_DIR/build" -j4

echo "[BitStream-CPU] Ready binaries in $ROOT_DIR/bin:"
ls -lh "$ROOT_DIR/bin/"

if [[ "$RUN_TEST" -eq 1 ]]; then
  echo ""
  echo "[BitStream-CPU] Running 6-test end-to-end integration test..."
  "$ROOT_DIR/bin/llama-bitstream-e2e"
fi
