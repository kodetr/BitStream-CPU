#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOD="$ROOT_DIR/models"
BIN="$ROOT_DIR/bin"
WIKI="$ROOT_DIR/benchmarks/wiki.test.raw"
QA_7B="$ROOT_DIR/benchmarks/qa_suite_7b.tsv"
LOG="$ROOT_DIR/logs"
CSV="$LOG/rev_metrics.csv"
mkdir -p "$MOD" "$LOG"

M7B="$MOD/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
PFX="$MOD/qwen2.5-7b-bs"
B7B="${PFX}.gguf"; BSB="${PFX}.bsbase"; BSR="${PFX}.bsres"

python3 "$ROOT_DIR/scripts/fast_dl.py" \
  "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf" "$M7B" 4

"$BIN/llama-bitstream-qbench" --model "$M7B" --rows 512 --mid 14 --last 27 | tee "$LOG/rev_qbench_7b.txt"
"$BIN/llama-bitstream-split" "$M7B" "$PFX" --lambda 0.15 --iter 6 | tee "$LOG/rev_split_7b.txt"

"$BIN/llama-bitstream-eval" --orig "$M7B" --orig-only --threads 4 --n-predict 128 --repeats 5 \
  --ppl-file "$WIKI" --ppl-chunks 16 --ppl-len 256 --qa-file "$QA_7B" \
  --tag qwen7b_orig_mmap --csv "$CSV" | tee "$LOG/rev_7b_orig_mmap.txt"

"$BIN/llama-bitstream-eval" --orig "$M7B" --orig-only --orig-dio --threads 4 --n-predict 128 --repeats 5 \
  --tag qwen7b_orig_dio --csv "$CSV" | tee "$LOG/rev_7b_orig_dio.txt"

"$BIN/llama-bitstream-eval" --base "$B7B" --bsbase "$BSB" --bsres "$BSR" --skip-orig --threads 4 \
  --n-predict 128 --repeats 5 --ablation --num-check \
  --draft-sweep 0,1,2,3,4,5,6,8,10,12,16 \
  --ctx-sweep 512,1024,2048,4096 \
  --pin-sweep 0,7,14,21,28 \
  --ppl-file "$WIKI" --ppl-chunks 16 --ppl-len 256 --qa-file "$QA_7B" \
  --tag qwen7b_bs --csv "$CSV" | tee "$LOG/rev_7b_bitstream.txt"

rm -f "$M7B" "$B7B" "$BSB" "$BSR"

for qt in Q2_K Q3_K_M; do
  F="$MOD/Qwen2.5-7B-Instruct-${qt}.gguf"
  python3 "$ROOT_DIR/scripts/fast_dl.py" \
    "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-${qt}.gguf" "$F" 4
  "$BIN/llama-bitstream-eval" --orig "$F" --orig-only --threads 4 --n-predict 128 --repeats 5 \
    --ppl-file "$WIKI" --ppl-chunks 16 --ppl-len 256 --qa-file "$QA_7B" \
    --tag "qwen7b_${qt}" --csv "$CSV" | tee "$LOG/rev_7b_orig_${qt}.txt"
  rm -f "$F"
done
