#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOD="$ROOT_DIR/models"
BIN="$ROOT_DIR/bin"
WIKI="$ROOT_DIR/benchmarks/wiki.test.raw"
LOG="$ROOT_DIR/logs"
CSV="$LOG/rev_metrics.csv"
mkdir -p "$MOD" "$LOG"

M14B="$MOD/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
PFX="$MOD/qwen2.5-14b-bs"
B14B="${PFX}.gguf"; BSB="${PFX}.bsbase"; BSR="${PFX}.bsres"

python3 "$ROOT_DIR/scripts/fast_dl.py" \
  "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf" "$M14B" 4

"$BIN/llama-bitstream-qbench" --model "$M14B" --rows 512 --mid 24 --last 47 | tee "$LOG/rev_qbench_14b.txt"
"$BIN/llama-bitstream-split" "$M14B" "$PFX" --lambda 0.15 --iter 4 | tee "$LOG/rev_split_14b.txt"

"$BIN/llama-bitstream-eval" --orig "$M14B" --orig-only --threads 4 --n-predict 16 --repeats 1 \
  --tag qwen14b_orig_mmap --csv "$CSV" | tee "$LOG/rev_14b_orig_mmap.txt"

rm -f "$M14B"

"$BIN/llama-bitstream-eval" --base "$B14B" --bsbase "$BSB" --bsres "$BSR" --skip-orig --threads 4 \
  --pin 32 --n-predict 32 --repeats 3 \
  --pin-sweep 0,16,32 \
  --ppl-file "$WIKI" --ppl-chunks 4 --ppl-len 256 \
  --tag qwen14b_bs --csv "$CSV" | tee "$LOG/rev_14b_bitstream.txt"

rm -f "$B14B" "$BSB" "$BSR"
