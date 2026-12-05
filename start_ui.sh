#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${1:-8765}"

echo "================================================================"
echo " BitStream-CPU Chat & Live Telemetry Studio (100% Standalone)"
echo " URL: http://127.0.0.1:${PORT}"
echo " Root: ${SCRIPT_DIR}"
echo "================================================================"

exec python3 "${SCRIPT_DIR}/ui/server.py" --port "${PORT}"

