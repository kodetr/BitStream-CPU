#!/usr/bin/env python3
"""
Statistical reliability and hypothesis-testing summary for BitStream-CPU rev_metrics.csv.
Computes Mean, SD, Median, Min, Max, 95% t-CI, paired t-test p-value, exact permutation p-value,
and Cohen's d across all 5-repeat groups. Zero external dependencies (pure Python math).
"""
from __future__ import annotations

import csv
import itertools
import math
import os
import statistics
import sys
from collections import defaultdict
from typing import TypedDict

ROOT_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH: str = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT_DIR, "logs", "rev_metrics.csv")

# Two-sided t critical values for 95% CI (alpha=0.05)
T_CRIT_95: dict[int, float] = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


class PairedTestResult(TypedDict):
    n: int
    diff_mean: float
    diff_sd: float
    t: float
    p_t: float
    p_perm: float
    cohen_dz: float


class WelchTestResult(TypedDict):
    n1: int
    n2: int
    m1: float
    m2: float
    t: float
    df: float
    p_t: float
    cohen_d: float


class SummaryStats(TypedDict):
    n: int
    mean: float
    sd: float
    med: float
    min: float
    max: float
    ci95: float


def reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b) for exact Student-t CDF."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def _betacf(a: float, b: float, x: float) -> float:
    maxit = 200
    eps = 3e-12
    fpmin = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h

def t_pvalue_two_sided(t_stat: float, df: float) -> float:
    if df <= 0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return reg_incomplete_beta(0.5 * df, 0.5, x)

def paired_tests(xs: list[float], ys: list[float]) -> PairedTestResult | None:
    n = min(len(xs), len(ys))
    if n < 2:
        return None
    diffs = [xs[i] - ys[i] for i in range(n)]
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    t_val = m / (sd / math.sqrt(n)) if sd > 1e-12 else (float("inf") if abs(m) > 1e-12 else 0.0)
    p_t = 0.0 if math.isinf(t_val) else t_pvalue_two_sided(t_val, n - 1)
    cohen_dz = m / sd if sd > 1e-12 else float("inf")
    # Exact two-sided sign-flip permutation test (2^n permutations)
    obs = abs(m)
    ge = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        pm = abs(sum(s * d for s, d in zip(signs, diffs, strict=True)) / n)
        if pm >= obs - 1e-12:
            ge += 1
    p_perm = ge / total
    return {"n": n, "diff_mean": m, "diff_sd": sd, "t": t_val, "p_t": p_t, "p_perm": p_perm, "cohen_dz": cohen_dz}

def welch_test(xs: list[float], ys: list[float]) -> WelchTestResult | None:
    n1, n2 = len(xs), len(ys)
    if n1 < 2 or n2 < 2:
        return None
    m1, m2 = statistics.mean(xs), statistics.mean(ys)
    v1, v2 = statistics.variance(xs), statistics.variance(ys)
    se = math.sqrt(v1 / n1 + v2 / n2)
    t_val = (m1 - m2) / se if se > 1e-12 else float("inf")
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    df = num / den if den > 1e-18 else (n1 + n2 - 2)
    p_t = 0.0 if math.isinf(t_val) else t_pvalue_two_sided(t_val, df)
    pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    cohen_d = (m1 - m2) / pooled_sd if pooled_sd > 1e-12 else float("inf")
    return {"n1": n1, "n2": n2, "m1": m1, "m2": m2, "t": t_val, "df": df, "p_t": p_t, "cohen_d": cohen_d}

def summarize(vals: list[float]) -> SummaryStats:
    n = len(vals)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    med = statistics.median(vals)
    ci95 = T_CRIT_95.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "med": med, "min": min(vals), "max": max(vals), "ci95": ci95}

def main() -> None:
    if not os.path.isfile(CSV_PATH):
        print(f"Error: CSV file not found: {CSV_PATH}", file=sys.stderr)
        sys.exit(1)

    groups: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with open(CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["tag"], row["mode"])
            groups[key].append(row)

    print("=== Summary of Repeated Experiments (n >= 2) ===")
    print(f"{'Tag':<18} | {'Mode':<14} | {'n':>2} | {'Mean':>7} | {'SD':>6} | {'Med':>7} | {'Min':>7} | {'Max':>7} | {'CI95':>6} | {'P50ms':>6} | {'P95ms':>6} | {'KDisk':>6}")
    print("-" * 124)
    all_tps_map: dict[tuple[str, str], list[float]] = {}
    for (tag, mode), rows in sorted(groups.items()):
        tps = [float(r["tps"]) for r in rows]
        all_tps_map[(tag, mode)] = tps
        if len(rows) < 2:
            continue
        p50 = statistics.mean(float(r["p50_itl_ms"]) for r in rows)
        p95 = statistics.mean(float(r["p95_itl_ms"]) for r in rows)
        kd  = statistics.mean(float(r["kdisk_gb_tok"]) for r in rows)
        s = summarize(tps)
        print(f"{tag:<18} | {mode:<14} | {s['n']:>2} | {s['mean']:>7.3f} | {s['sd']:>6.3f} | {s['med']:>7.3f} | {s['min']:>7.3f} | {s['max']:>7.3f} | {s['ci95']:>6.3f} | {p50:>6.1f} | {p95:>6.1f} | {kd:>6.3f}")

    print("\n=== Statistical Significance Comparisons ===")
    comparisons = [
        ("3B: Spec d=4 vs Verify d=0",    ("qwen3b_bs", "rep_d4"),       ("qwen3b_bs", "rep_d0")),
        ("3B: Adapt d* vs Verify d=0",    ("qwen3b_bs", "rep_adapt"),    ("qwen3b_bs", "rep_d0")),
        ("3B: Adapt d* vs Spec d=4",      ("qwen3b_bs", "rep_adapt"),    ("qwen3b_bs", "rep_d4")),
        ("7B: Spec d=4 vs Orig mmap",     ("qwen7b_bs", "rep_d4"),       ("qwen7b_orig_mmap", "orig_mmap")),
        ("7B: Adapt d* vs Orig mmap",     ("qwen7b_bs", "rep_adapt"),    ("qwen7b_orig_mmap", "orig_mmap")),
        ("7B: Spec d=4 vs Orig DIO",      ("qwen7b_bs", "rep_d4"),       ("qwen7b_orig_dio", "orig_dio")),
        ("7B: Spec d=4 vs Verify d=0",    ("qwen7b_bs", "rep_d4"),       ("qwen7b_bs", "rep_d0")),
        ("7B: Adapt d* vs Verify d=0",    ("qwen7b_bs", "rep_adapt"),    ("qwen7b_bs", "rep_d0")),
        ("14B: Spec d=4 vs Orig mmap",    ("qwen14b_bs", "rep_d4"),      ("qwen14b_orig_mmap", "orig_mmap")),
        ("14B: Adapt d* vs Orig mmap",    ("qwen14b_bs", "rep_adapt"),   ("qwen14b_orig_mmap", "orig_mmap")),
        ("14B: Spec d=4 vs Verify d=0",   ("qwen14b_bs", "rep_d4"),      ("qwen14b_bs", "rep_d0")),
        ("14B: Adapt d* vs Verify d=0",   ("qwen14b_bs", "rep_adapt"),   ("qwen14b_bs", "rep_d0")),
    ]
    for label, k1, k2 in comparisons:
        if k1 not in all_tps_map or k2 not in all_tps_map:
            continue
        x, y = all_tps_map[k1], all_tps_map[k2]
        m1, m2 = statistics.mean(x), statistics.mean(y)
        ratio = m1 / max(1e-9, m2)
        w = welch_test(x, y)
        p = paired_tests(x, y)
        if w is None or p is None:
            print(f"  {label:<32}: {m1:.3f} vs {m2:.3f} ({ratio:.2f}x) | single-run baseline (n1={len(x)}, n2={len(y)})")
            continue
        print(f"  {label:<32}: {w['m1']:.3f} vs {w['m2']:.3f} ({ratio:.2f}x) | Welch t={w['t']:.2f} (df={w['df']:.1f}, p={w['p_t']:.3e}, d={w['cohen_d']:.2f}) | Paired p={p['p_t']:.3e} (perm p={p['p_perm']:.4f})")

if __name__ == "__main__":
    main()
