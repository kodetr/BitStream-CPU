#!/usr/bin/env python3
"""
Deterministic fixed-seed (seed=42) benchmark downloader for BitStream-CPU evaluation.
Downloads authentic public test splits via the Hugging Face Datasets Server API:
  - MMLU (cais/mmlu, config=all, split=test): 50 stratified items
  - ARC-Challenge (allenai/ai2_arc, config=ARC-Challenge, split=test): 50 items
  - GSM8K (openai/gsm8k, config=main, split=test): 20 items
Outputs TSV compatible with llama-bitstream-eval --qa-file:
  MC   \t dataset \t prompt \t gold_letter
  MATH \t dataset \t prompt \t gold_number
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import urllib.parse
import urllib.request

SEED: int = 42
OUT_PATH: str = sys.argv[1] if len(sys.argv) > 1 else "qa_suite.tsv"


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, object]]:
    qs = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "BitStream-CPU-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows_raw = data.get("rows", []) if isinstance(data, dict) else []
    return [r["row"] for r in rows_raw if isinstance(r, dict) and isinstance(r.get("row"), dict)]


def sanitize(s: object) -> str:
    return re.sub(r"[\t\r\n]+", " ", str(s)).strip()


def main() -> None:
    rng = random.Random(SEED)
    lines: list[str] = []

    # 1. MMLU (fetch 300 rows across different offsets for subject diversity, pick 50 with seed=42)
    mmlu_pool: list[dict[str, object]] = []
    for off in (0, 2000, 4500, 7500, 10500):
        try:
            mmlu_pool.extend(fetch_rows("cais/mmlu", "all", "test", off, 60))
        except Exception as e:
            print(f"WARN MMLU off={off}: {e}", file=sys.stderr)
    rng.shuffle(mmlu_pool)
    letters = ["A", "B", "C", "D"]
    mmlu_count = 0
    for row in mmlu_pool:
        choices = row.get("choices")
        ans = row.get("answer")
        if not isinstance(choices, list) or len(choices) != 4 or not isinstance(ans, int) or ans not in (0, 1, 2, 3):
            continue
        q = sanitize(row.get("question", ""))
        subj = sanitize(row.get("subject", "general")).replace("_", " ")
        prompt = (
            f"The following is a multiple choice question about {subj}. "
            f"Question: {q} "
            f"A. {sanitize(choices[0])} "
            f"B. {sanitize(choices[1])} "
            f"C. {sanitize(choices[2])} "
            f"D. {sanitize(choices[3])} "
            f"Answer:"
        )
        lines.append(f"MC\tMMLU\t{prompt}\t{letters[ans]}")
        mmlu_count += 1
        if mmlu_count >= 50:
            break

    # 2. ARC-Challenge (fetch 200 rows, filter 4-choice A-D, sample 50 with seed=42)
    arc_pool: list[dict[str, object]] = []
    for off in (0, 200, 500):
        try:
            arc_pool.extend(fetch_rows("allenai/ai2_arc", "ARC-Challenge", "test", off, 80))
        except Exception as e:
            print(f"WARN ARC off={off}: {e}", file=sys.stderr)
    rng.shuffle(arc_pool)
    arc_count = 0
    num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D"}
    for row in arc_pool:
        ch = row.get("choices")
        if not isinstance(ch, dict):
            continue
        texts = ch.get("text")
        key = str(row.get("answerKey", "")).strip()
        key = num_to_let.get(key, key)
        if not isinstance(texts, list) or len(texts) != 4 or key not in ("A", "B", "C", "D"):
            continue
        q = sanitize(row.get("question", ""))
        prompt = (
            f"Question: {q} "
            f"A. {sanitize(texts[0])} "
            f"B. {sanitize(texts[1])} "
            f"C. {sanitize(texts[2])} "
            f"D. {sanitize(texts[3])} "
            f"Answer:"
        )
        lines.append(f"MC\tARC-Challenge\t{prompt}\t{key}")
        arc_count += 1
        if arc_count >= 50:
            break

    # 3. GSM8K (fetch 100 rows from test, sample 20 with seed=42)
    gsm_pool: list[dict[str, object]] = []
    for off in (0, 200):
        try:
            gsm_pool.extend(fetch_rows("openai/gsm8k", "main", "test", off, 50))
        except Exception as e:
            print(f"WARN GSM8K off={off}: {e}", file=sys.stderr)
    rng.shuffle(gsm_pool)
    gsm_count = 0
    for row in gsm_pool:
        ans_raw = str(row.get("answer", ""))
        m = re.search(r"####\s*([-+]?[0-9,\.]+)", ans_raw)
        if not m:
            continue
        gold = m.group(1).replace(",", "").strip()
        q = sanitize(row.get("question", ""))
        prompt = (
            f"Solve this grade-school math problem step by step and end with the final numeric answer. "
            f"Problem: {q} Solution:"
        )
        lines.append(f"MATH\tGSM8K\t{prompt}\t{gold}")
        gsm_count += 1
        if gsm_count >= 20:
            break

    os.makedirs(os.path.dirname(os.path.abspath(OUT_PATH)), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")

    print(f"Saved {len(lines)} QA items (MMLU={mmlu_count}, ARC-Challenge={arc_count}, GSM8K={gsm_count}) to {OUT_PATH}")

if __name__ == "__main__":
    main()
