#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOD="$ROOT_DIR/models"
BIN="$ROOT_DIR/bin"
WIKI="$ROOT_DIR/benchmarks/wiki.test.raw"
QA="$ROOT_DIR/benchmarks/qa_suite.tsv"
LOG="$ROOT_DIR/logs"
CSV="$LOG/rev_metrics.csv"
mkdir -p "$MOD" "$LOG"

M3B="$MOD/qwen2.5-3b-instruct-q4_k_m.gguf"
PFX="$MOD/qwen2.5-3b-bs"
B3B="${PFX}.gguf"; BSB="${PFX}.bsbase"; BSR="${PFX}.bsres"

python3 "$ROOT_DIR/scripts/fast_dl.py" \
  "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf" "$M3B" 4

"$BIN/llama-bitstream-qbench" --model "$M3B" --rows 512 --mid 18 --last 35 | tee "$LOG/rev_qbench_3b.txt"
"$BIN/llama-bitstream-split" "$M3B" "$PFX" --lambda 0.15 --iter 6 | tee "$LOG/rev_split_3b.txt"

"$BIN/llama-bitstream-eval" --orig "$M3B" --orig-only --threads 4 --n-predict 256 --repeats 5 \
  --ppl-file "$WIKI" --ppl-chunks 32 --ppl-len 256 --qa-file "$QA" \
  --tag qwen3b_orig_mmap --csv "$CSV" | tee "$LOG/rev_3b_orig_mmap.txt"

"$BIN/llama-bitstream-eval" --orig "$M3B" --orig-only --orig-dio --threads 4 --n-predict 256 --repeats 5 \
  --tag qwen3b_orig_dio --csv "$CSV" | tee "$LOG/rev_3b_orig_dio.txt"

"$BIN/llama-bitstream-eval" --base "$B3B" --bsbase "$BSB" --bsres "$BSR" --skip-orig --threads 4 \
  --n-predict 256 --repeats 5 --ablation --num-check \
  --draft-sweep 0,1,2,3,4,5,6,8,10,12,16 \
  --ctx-sweep 512,1024,2048,4096,8192 \
  --pin-sweep 0,18,36 \
  --ppl-file "$WIKI" --ppl-chunks 32 --ppl-len 256 --qa-file "$QA" \
  --tag qwen3b_bs --csv "$CSV" | tee "$LOG/rev_3b_bitstream.txt"

rm -f "$M3B" "$B3B" "$BSB" "$BSR"

for qt in q2_k q3_k_m; do
  F="$MOD/qwen2.5-3b-instruct-${qt}.gguf"
  python3 "$ROOT_DIR/scripts/fast_dl.py" \
    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-${qt}.gguf" "$F" 4
  "$BIN/llama-bitstream-eval" --orig "$F" --orig-only --threads 4 --n-predict 256 --repeats 5 \
    --ppl-file "$WIKI" --ppl-chunks 32 --ppl-len 256 --qa-file "$QA" \
    --tag "qwen3b_${qt}" --csv "$CSV" | tee "$LOG/rev_3b_orig_${qt}.txt"
  rm -f "$F"
done
