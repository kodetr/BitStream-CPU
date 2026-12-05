#!/usr/bin/env python3
"""
Publication-quality 300-DPI Times New Roman figures for BitStream-CPU
targeting Inteligencia Artificial (IBERAMIA), strictly plotted from verified
real Apple M1 8 GB pure-CPU experimental logs (3B, 7B, and real 14B).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

if TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.axes import Axes

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.color": "#D9D9D9",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

TEAL      = "#007A78"
DARK_TEAL = "#004D4B"
SLATE     = "#4A5568"
AMBER     = "#C97A00"
CORAL     = "#B83A2D"
NAVY      = "#1F4E79"
LIGHT_BG  = "#F3F8F8"
AMBER_BG  = "#FDF6EC"
GRAY_BG   = "#F4F5F7"

def box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "white",
    ec: str = "#333333",
    lw: float = 1.0,
    fs: float = 7.6,
    bold: bool = False,
    tc: str = "#111111",
) -> None:
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.22)

def arrow(
    ax: Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#333333",
    lw: float = 1.2,
    ls: str = "-",
) -> None:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                                color=color, lw=lw, linestyle=ls))

# ==============================================================================
# FIG 1: Overall Architecture, RAM-NVMe Bit-Plane Partitioning & Self-Spec Flow
# ==============================================================================
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.95))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.3, 5.95, "BitStream-CPU Unified Architecture: RAM-NVMe Bit-Plane Partitioning & Self-Speculative Execution",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color="#111111")

    # Column 1: Offline Streaming Split (x: 0.15 .. 3.05)
    ax.add_patch(FancyBboxPatch((0.15, 0.25), 2.90, 5.35, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=GRAY_BG, edgecolor=SLATE, linewidth=0.95))
    ax.text(1.60, 5.36, "1. Offline Streaming Split", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    box(ax, 0.35, 4.28, 2.50, 0.78, "Pretrained GGUF (3B/7B/14B)\nStream 1 tensor per step\n(Zero full-model load)", fc="white", ec=NAVY, fs=7.5)
    box(ax, 0.35, 3.04, 2.50, 0.96, "BP2+2-K Joint Solver\nmin (1-λ)L_full + λL_base\nG=32, 4-bit sub-scales\nPeak RSS <= 512 MiB", fc="#E8F4F4", ec=TEAL, fs=7.4, bold=True)
    box(ax, 0.35, 2.02, 2.50, 0.72, "Stripped base.gguf\nAttn + Emb + LM Head\n(bitstream.ffn_external)", fc="white", ec=SLATE, fs=7.3)
    box(ax, 0.35, 1.20, 2.50, 0.62, ".bsbase (BSK1, 2.50 bpw)\n2-bit MSB Planes (B0, B1)", fc="#E3F2FD", ec=NAVY, fs=7.3)
    box(ax, 0.35, 0.42, 2.50, 0.62, ".bsres (BSK1, 2.50 bpw)\n2-bit LSB Planes (B2, B3)", fc=AMBER_BG, ec=AMBER, fs=7.3)
    arrow(ax, 1.60, 4.25, 1.60, 4.03)
    arrow(ax, 1.60, 3.01, 1.60, 2.77)

    # Column 2: Host RAM + NVMe SSD (x: 3.55 .. 8.05)
    ax.add_patch(FancyBboxPatch((3.55, 2.75), 4.50, 2.85, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=LIGHT_BG, edgecolor=TEAL, linewidth=1.15))
    ax.text(5.80, 5.36, "2. Host RAM (Deterministic Budget, Zero Swap)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=DARK_TEAL)
    box(ax, 3.75, 4.30, 1.98, 0.78, "Non-FFN Weights\nEmbeddings, Q/K/V/O,\nLM Head, RMSNorm", fc="white", ec=TEAL, fs=7.3)
    box(ax, 5.90, 4.30, 1.95, 0.78, "Single Shared KV Cache\nExact Rollback via\nllama_memory_seq_rm", fc="white", ec=TEAL, fs=7.3)
    box(ax, 3.75, 2.95, 2.58, 1.12, "Pinned 2-Bit Base (.bsbase)\nLayers 0 .. L_pin - 1\nStatic Tiering (0 <= L_pin <= L)\nZERO extra draft-model RAM", fc="#D5ECEB", ec=DARK_TEAL, fs=7.4, bold=True)
    box(ax, 6.52, 2.95, 1.33, 1.12, "Ping-Pong\nI/O Double\nBuffers\n(2 layers)", fc="white", ec=AMBER, fs=7.3)

    ax.add_patch(FancyBboxPatch((3.55, 0.25), 4.50, 2.15, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=AMBER_BG, edgecolor=AMBER, linewidth=1.15))
    ax.text(5.80, 2.16, "3. NVMe SSD Storage (F_NOCACHE Direct I/O)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#8C5300")
    box(ax, 3.75, 1.22, 4.10, 0.70, "Contiguous 64 KiB-Aligned Residual Planes (.bsres)\nStreamed ONCE per verify cycle across (d + 1) tokens", fc="white", ec=AMBER, fs=7.4, bold=True)
    box(ax, 3.75, 0.42, 4.10, 0.62, "Overflow Base Layers L_pin .. L - 1 (when L_pin < L)\nBypasses OS page cache -> zero page-cache thrashing", fc="white", ec=SLATE, fs=7.3)

    # Dashed transfer arrows Col1 -> Col2
    arrow(ax, 2.88, 2.38, 3.72, 4.68, color=SLATE, ls="--", lw=1.0)
    arrow(ax, 2.88, 1.50, 3.72, 3.48, color=NAVY, ls="--", lw=1.0)
    arrow(ax, 2.88, 0.72, 3.72, 1.55, color=AMBER, ls="--", lw=1.0)
    # Async DMA arrow NVMe -> Ping-Pong
    arrow(ax, 7.18, 1.95, 7.18, 2.92, color=AMBER, lw=1.6)
    ax.text(7.28, 2.57, "Async DMA", fontsize=7.0, color="#8C5300", fontweight="bold", va="center")

    # Column 3: Self-Speculative Execution Loop (x: 8.45 .. 12.15)
    ax.add_patch(FancyBboxPatch((8.45, 0.25), 3.70, 5.35, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="white", edgecolor=NAVY, linewidth=1.05))
    ax.text(10.30, 5.36, "4. Single-Context Self-Spec Loop", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    box(ax, 8.65, 4.24, 3.30, 0.84, "Phase A: RAM-Only 2-Bit Draft (d* steps)\nBS_MODE_DRAFT -> NEON LUT on .bsbase\nGenerates d* candidate tokens (0 SSD I/O)", fc="#E3F2FD", ec=NAVY, fs=7.2)
    box(ax, 8.65, 3.16, 3.30, 0.84, "Phase B: Batched 4-Bit Verify (N = d* + 1)\nRollback draft KV -> BS_MODE_VERIFY\nShared-LUT + Async .bsres Overlap", fc="#D5ECEB", ec=TEAL, fs=7.2, bold=True)
    box(ax, 8.65, 2.08, 3.30, 0.84, "Phase C: Rejection Sampling & KV Trim\nGreedy argmax or min(1, p/q) + norm(p-q)+\nTrim rejected tail -> Commit n_acc + 1 tok", fc="white", ec=DARK_TEAL, fs=7.2)
    box(ax, 8.65, 0.45, 3.30, 1.38, "Phase D: Online Controller O(d_max)\nRight-censored MLE α̂, EMA T_draft, T_SSD\nd* = argmax E[N_tok(d, α̂)] / T_cycle(d)\nAdapts d* to domain α & I/O-compute knee", fc=AMBER_BG, ec=AMBER, fs=7.2)

    arrow(ax, 10.30, 4.21, 10.30, 4.03, color=NAVY)
    arrow(ax, 10.30, 3.13, 10.30, 2.95, color=TEAL)
    arrow(ax, 10.30, 2.05, 10.30, 1.86, color=DARK_TEAL)
    arrow(ax, 8.08, 3.55, 8.62, 3.55, color=TEAL, lw=1.5)

    # Feedback arrow OUTSIDE box cleanly on far right
    ax.annotate("", xy=(12.16, 4.66), xytext=(12.16, 1.14),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                                connectionstyle="arc3,rad=0.14", color=CORAL, lw=1.3))
    ax.text(12.48, 2.90, "Next\nd*", fontsize=7.6, color=CORAL, fontweight="bold", ha="center", va="center")

    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.png"))
    plt.close(fig)

# ==============================================================================
# FIG 2: Shared-LUT Pipeline & Intra-Layer Compute-I/O Overlap Timeline
# ==============================================================================
def make_fig2() -> None:
    fig = plt.figure(figsize=(8.6, 5.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.34)

    # Panel (a): Shared-LUT Execution Pipeline
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0, 12.2)
    ax0.set_ylim(0, 2.65)
    ax0.axis("off")
    ax0.set_title("(a) Shared-LUT ARM NEON Execution Pipeline (Zero Redundant Activation LUT Rebuild)", loc="left", pad=4)

    box(ax0, 0.15, 0.72, 2.05, 1.15, "Verify Activations\nMatrix A: (d+1) x K\n(d+1 batch rows)", fc=GRAY_BG, ec=SLATE, fs=7.7)
    box(ax0, 2.65, 0.72, 2.35, 1.15, "Build Shared INT8 LUT\nL(A): g=4 -> 16 sums\nper sub-group (ONCE)\n16-byte NEON regs", fc="#D5ECEB", ec=TEAL, fs=7.6, bold=True)
    box(ax0, 5.50, 1.44, 3.25, 0.92, "RAM Base Path (.bsbase: B0, B1)\nvqtbl1q_s8(L(A), idx) + 4-bit sub-scale\nComputes Y_base while SSD prefetches", fc="#E3F2FD", ec=NAVY, fs=7.4)
    box(ax0, 5.50, 0.18, 3.25, 0.92, "NVMe Residual Path (.bsres: B2, B3)\nReuses SAME L(A) via vqtbl1q_s8\nAccumulates ΔY_res in-place (acc=true)", fc=AMBER_BG, ec=AMBER, fs=7.4)
    box(ax0, 9.25, 0.72, 2.80, 1.15, "Exact 4-Bit FFN Output\nY_full = Y_base + ΔY_res\nmax|N=1 - N=32| = 0.00e+00\nSwiGLU -> Down Proj", fc="#E8F4F4", ec=DARK_TEAL, fs=7.5, bold=True)

    arrow(ax0, 2.23, 1.30, 2.62, 1.30)
    arrow(ax0, 5.03, 1.46, 5.47, 1.88, color=NAVY)
    arrow(ax0, 5.03, 1.12, 5.47, 0.66, color=AMBER)
    arrow(ax0, 8.78, 1.88, 9.22, 1.48, color=NAVY)
    arrow(ax0, 8.78, 0.66, 9.22, 1.10, color=AMBER)

    # Panel (b): Intra-Layer Compute-I/O Overlap Timeline
    ax1 = fig.add_subplot(gs[1])
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 3.55)
    ax1.set_yticks([0.65, 1.65, 2.85])
    ax1.set_yticklabels(["BitStream\nI/O Thread", "BitStream\nCPU (4P)", "Sequential\nNo-Overlap"], fontsize=8.2)
    ax1.set_xlabel("Normalized Intra-Layer Verification Timeline (Batch N = d + 1 Tokens)")
    ax1.set_title("(b) Intra-Layer Compute-I/O Overlap Timeline (Measured 7B Speedup: +65.5% vs. LOO No-Overlap)", loc="left", pad=4)
    ax1.grid(axis="x", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    seq_blocks = [
        (0.0, 2.1, "Read .bsres(l)\n(blocking)", AMBER, "white"),
        (2.1, 0.45, "LUT", SLATE, "white"),
        (2.55, 1.25, "Base(l)", NAVY, "white"),
        (3.80, 1.25, "Res(l)", TEAL, "white"),
        (5.05, 2.1, "Read .bsres(l+1)\n(blocking)", AMBER, "white"),
        (7.15, 0.45, "LUT", SLATE, "white"),
        (7.60, 1.25, "Base(l+1)", NAVY, "white"),
        (8.85, 1.25, "Res(l+1)", TEAL, "white"),
    ]
    for s, w, lbl, col, tc in seq_blocks:
        ax1.barh(2.85, w, left=s, height=0.56, color=col, edgecolor="#222222", lw=0.6)
        ax1.text(s + w/2, 2.85, lbl, ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold")

    cpu_blocks = [
        (0.0, 0.45, "LUT", SLATE, "white"),
        (0.45, 1.25, "Base(l)", NAVY, "white"),
        (1.70, 0.40, "wait", "#E0E0E0", "#333333"),
        (2.10, 1.25, "Res(l)", TEAL, "white"),
        (3.35, 0.45, "LUT", SLATE, "white"),
        (3.80, 1.25, "Base(l+1)", NAVY, "white"),
        (5.05, 1.25, "Res(l+1)", TEAL, "white"),
    ]
    for s, w, lbl, col, tc in cpu_blocks:
        ax1.barh(1.65, w, left=s, height=0.56, color=col, edgecolor="#222222", lw=0.6)
        ax1.text(s + w/2, 1.65, lbl, ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold")

    io_blocks = [
        (0.0, 2.1, "pread .bsres(l)\n-> Buf A", AMBER, "white"),
        (2.1, 2.1, "pread .bsres(l+1)\n-> Buf B", "#D98A1A", "white"),
        (4.2, 2.1, "pread .bsres(l+2)\n-> Buf A", AMBER, "white"),
    ]
    for s, w, lbl, col, tc in io_blocks:
        ax1.barh(0.65, w, left=s, height=0.56, color=col, edgecolor="#222222", lw=0.6)
        ax1.text(s + w/2, 0.65, lbl, ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold")

    # Clean whitespace between y=1.93 and y=2.57 for latency callout!
    ax1.annotate("", xy=(6.35, 2.15), xytext=(10.10, 2.15),
                 arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.4))
    ax1.text(8.22, 2.23, "Latency hidden by overlap (-38% wall time)", ha="center", va="bottom",
             fontsize=7.7, color=CORAL, fontweight="bold")

    fig.savefig(os.path.join(OUT_DIR, "fig2_overlap_pipeline.png"))
    plt.close(fig)

# ==============================================================================
# FIG 3: Real Pretrained Weight Quantization Comparison & Sensitivity (3B/7B/14B)
# ==============================================================================
def make_fig3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.15), gridspec_kw={"width_ratios": [1.45, 1.0, 1.0], "wspace": 0.34})

    ax = axes[0]
    methods = ["Q3_K\n(3.44)", "Greedy\n(4.50)", "Joint\n(4.50)", "Q4_0\n(4.50)", "BP2+2K\n(5.00)", "IQ4_XS\n(4.25)", "Q4_K\n(4.50)"]
    nmse_3b  = [0.023171, 0.015378, 0.010382, 0.008051, 0.007444, 0.006160, 0.005144]
    nmse_7b  = [0.025004, 0.019692, 0.013199, 0.008695, 0.008460, 0.006417, 0.005549]
    nmse_14b = [0.024845, 0.019498, 0.012954, 0.008562, 0.008379, 0.006360, 0.005512]

    x = np.arange(len(methods))
    w = 0.26
    ax.bar(x - w, nmse_3b,  w, label="Qwen2.5-3B",  color="#76B7B2", edgecolor="#222", lw=0.4)
    ax.bar(x,     nmse_7b,  w, label="Qwen2.5-7B",  color=TEAL, edgecolor="#222", lw=0.4)
    ax.bar(x + w, nmse_14b, w, label="Qwen2.5-14B", color=DARK_TEAL, edgecolor="#222", lw=0.4)
    ax.axvspan(3.55, 4.45, color="#D5ECEB", alpha=0.55, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=6.8)
    ax.set_ylabel("Full Weight NMSE (↓)")
    ax.set_title("(a) Real FFN Weights (src=q6_K)")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(frameon=True, fontsize=7.0, loc="upper right")

    ax = axes[1]
    iters = [2, 4, 6, 8, 12]
    c3  = [0.005496, 0.005181, 0.005139, 0.005135, 0.005134]
    c7  = [0.006359, 0.005977, 0.005936, 0.005925, 0.005923]
    c14 = [0.005975, 0.005659, 0.005615, 0.005604, 0.005603]
    ax.plot(iters, c3,  "-o", color="#76B7B2", ms=4.2, lw=1.5, label="3B (blk.18)")
    ax.plot(iters, c14, "-s", color=DARK_TEAL, ms=4.2, lw=1.5, label="14B (blk.24)")
    ax.plot(iters, c7,  "-^", color=AMBER, ms=4.2, lw=1.5, label="7B (blk.14)")
    ax.set_xlabel("Alternating Iterations")
    ax.set_ylabel("Full-4b NMSE (↓)")
    ax.set_title("(b) Monotone Convergence")
    ax.set_xticks(iters)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=7.0, loc="upper right")

    ax = axes[2]
    lams = [0.00, 0.05, 0.15, 0.25, 0.40]
    base_14b = [0.139716, 0.122955, 0.115373, 0.111561, 0.108088]
    full_14b = [0.004810, 0.005055, 0.005604, 0.006297, 0.007620]
    ax2 = ax.twinx()
    l1 = ax.plot(lams, full_14b, "-o", color=TEAL, ms=4.5, lw=1.5, label="Full-4b NMSE")
    l2 = ax2.plot(lams, base_14b, "--s", color=AMBER, ms=4.5, lw=1.5, label="Base-2b NMSE")
    ax.axvline(0.15, color=CORAL, ls=":", lw=1.1)
    ax.text(0.165, 0.00715, "λ=0.15\n(chosen)", fontsize=7.2, color=CORAL, fontweight="bold")
    ax.set_xlabel("Base Weight λ")
    ax.set_ylabel("Full-4b NMSE (↓)", color=TEAL)
    ax2.set_ylabel("Base-2b NMSE (↓)", color=AMBER)
    ax.set_title("(c) λ Trade-off (14B Real)")
    ax.grid(True, alpha=0.5)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=6.8, loc="center right")

    fig.savefig(os.path.join(OUT_DIR, "fig3_quant_sensitivity.png"))
    plt.close(fig)

# ==============================================================================
# FIG 4: Throughput & Decomposed Physical RAM Comparison (3B, 7B, Real 14B)
# ==============================================================================
def make_fig4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    regimes = ["3B\n(In-RAM)", "7B Clean\n(+2.6G Swap)", "7B Tight\n(8 GB RAM)", "14B Real\n(8.4G > 8G)"]
    x = np.arange(len(regimes))
    w = 0.25
    orig_mmap = [25.42, 9.53, 0.77, 0.04]
    bs_d0     = [3.55,  1.58, 1.58, 0.59]
    bs_spec   = [6.49,  2.47, 2.47, 0.91]

    b1 = ax.bar(x - w, orig_mmap, w, label="Orig Q4_K_M mmap", color=SLATE, edgecolor="#222", lw=0.5)
    b2 = ax.bar(x,     bs_d0,     w, label="BitStream Verify (d=0)", color=AMBER, edgecolor="#222", lw=0.5)
    b3 = ax.bar(x + w, bs_spec,   w, label="BitStream Spec (d=4)", color=TEAL, edgecolor="#222", lw=0.5)

    ax.set_yscale("log")
    ax.set_ylim(0.018, 95)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=7.8)
    ax.set_ylabel("Decode Throughput (tok/s, log)")
    ax.set_title("(a) Real Pretrained Throughput by RAM Regime")
    ax.grid(axis="y", which="both", alpha=0.5)
    ax.legend(fontsize=7.2, loc="lower left", framealpha=0.95)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, v * 1.14, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.annotate("3.2× mean\n(4.5× Code)", xy=(2 + w, 3.4), xytext=(2.15, 22.0),
                arrowprops=dict(arrowstyle="->", color=DARK_TEAL, lw=1.1),
                fontsize=7.3, fontweight="bold", color=DARK_TEAL, ha="center")
    ax.annotate("22.7× mean\n(25.3× peak)", xy=(3 + w, 1.35), xytext=(3.0, 12.0),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
                fontsize=7.4, fontweight="bold", color=CORAL, ha="center")

    ax = axes[1]
    labels = ["3B\nOrig", "3B\nL=36", "3B\nL=0", "7B\nOrig", "7B\nL=28", "7B\nL=0", "14B\nOrig", "14B\nL=32", "14B\nL=0"]
    exact_gib = [1980.6/1024, 1258.4/1024, 589.8/1024, 4325.2/1024, 2770.4/1024, 1214.3/1024, 8310.8/1024, 4705.8/1024, 2678.2/1024]
    p_non = [1980.6/1024, 595.8/1024, 549.4/1024, 4325.2/1024, 1167.3/1024, 1092.8/1024, 8310.8/1024, 2680.8/1024, 2425.0/1024]
    p_pin = [0.0, 622.2/1024, 0.0, 0.0, 1481.6/1024, 0.0, 0.0, 1771.8/1024, 0.0]
    p_buf = [0.0, 40.4/1024, 40.4/1024, 0.0, 121.5/1024, 121.5/1024, 0.0, 253.2/1024, 253.2/1024]

    x2 = np.arange(len(labels))
    cols_base = [SLATE, NAVY, NAVY, SLATE, NAVY, NAVY, CORAL, NAVY, NAVY]
    ax.bar(x2, p_non, 0.62, color=cols_base, edgecolor="#222", lw=0.4, label="Orig / Non-FFN+KV")
    ax.bar(x2, p_pin, 0.62, bottom=p_non, color=TEAL, edgecolor="#222", lw=0.4, label="Pinned .bsbase")
    ax.bar(x2, p_buf, 0.62, bottom=np.array(p_non)+np.array(p_pin), color=AMBER, edgecolor="#222", lw=0.4, label="I/O Double-Buf")
    ax.axhline(8.0, color=CORAL, ls="--", lw=1.1, label="8.0 GiB Physical RAM")

    for i, val in enumerate(exact_gib):
        ax.text(i, val + 0.16, f"{val:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0, 9.4)
    ax.set_ylabel("XNU Physical Footprint (GiB)")
    ax.set_title("(b) Decomposed Physical RAM Footprint")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=7.0, loc="upper left")

    fig.savefig(os.path.join(OUT_DIR, "fig4_throughput_memory.png"))
    plt.close(fig)

# ==============================================================================
# FIG 5: Controlled Ablation & LOO + Real Multi-Domain Acceptance Analysis
# ==============================================================================
def make_fig5() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    variants = ["A: Base\n(d=0)", "B: +SLUT\n(d=0)", "C: +Ovlp\n(d=0)", "D: +Spec\n(d=4)", "E: +Adapt\n(d*)", "LOO:\nNo SLUT", "LOO:\nNo Ovlp"]
    v3b = [2.73, 2.73, 3.31, 5.17, 5.89, 5.27, 3.40]
    v7b = [1.20, 1.20, 1.59, 2.45, 2.45, 2.36, 1.48]
    x = np.arange(len(variants))
    w = 0.36
    b1 = ax.bar(x - w/2, v3b, w, label="Qwen2.5-3B", color=TEAL, edgecolor="#222", lw=0.4)
    b2 = ax.bar(x + w/2, v7b, w, label="Qwen2.5-7B", color=NAVY, edgecolor="#222", lw=0.4)
    ax.axvline(4.5, color=CORAL, ls="--", lw=1.0)
    ax.text(5.5, 6.25, "Leave-One-Out", ha="center", fontsize=7.4, color=CORAL, fontweight="bold")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=7.0)
    ax.set_ylim(0, 6.85)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("(a) Controlled Ablation & Leave-One-Out")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=7.3, loc="upper left")

    ax = axes[1]
    doms = ["Prose\n(Systems)", "Code\n(Python)", "Math\n(Reasoning)", "3-Domain\nMean"]
    a3  = [0.787, 0.858, 0.915, 0.854]
    a7  = [0.687, 0.852, 0.775, 0.771]
    a14 = [0.846, 0.704, 0.679, 0.743]
    x2 = np.arange(len(doms))
    w2 = 0.25
    r1 = ax.bar(x2 - w2, a3,  w2, label="Qwen2.5-3B",  color="#76B7B2", edgecolor="#222", lw=0.4)
    r2 = ax.bar(x2,      a7,  w2, label="Qwen2.5-7B",  color=TEAL, edgecolor="#222", lw=0.4)
    r3 = ax.bar(x2 + w2, a14, w2, label="Qwen2.5-14B", color=DARK_TEAL, edgecolor="#222", lw=0.4)
    ax.axhline(0.75, color=AMBER, ls="--", lw=1.1, label="Nominal α = 0.75")
    for bars in (r1, r2, r3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.016, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(x2)
    ax.set_xticklabels(doms, fontsize=7.5)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Empirical Acceptance Rate α (d=4)")
    ax.set_title("(b) Real Pretrained Acceptance Rate (α)")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=7.0, loc="lower right", ncol=2, framealpha=0.95)

    fig.savefig(os.path.join(OUT_DIR, "fig5_ablation_acceptance.png"))
    plt.close(fig)

# ==============================================================================
# FIG 6: Draft-Depth Sensitivity (d=0..16) & Context-Length Scalability
# ==============================================================================
def make_fig6() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25), gridspec_kw={"wspace": 0.32})

    ax = axes[0]
    ds = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16])
    t3 = np.array([3.31, 5.27, 6.19, 5.65, 5.16, 5.23, 4.97, 4.27, 3.70, 3.08, 2.09])
    t7 = np.array([1.57, 2.17, 2.62, 2.50, 2.42, 2.21, 1.90, 1.81, 1.52, 1.24, 0.92])

    def pred_tps(
        d_arr: npt.NDArray[np.floating],
        alpha: float,
        td: float,
        tssd: float,
        c0: float,
        c1: float,
    ) -> npt.NDArray[np.float64]:
        out: list[float] = []
        for d in d_arr:
            etok = 1.0 if d == 0 else (1.0 - alpha**(d+1)) / (1.0 - alpha)
            cyc = d * td + max(tssd, c0 + c1 * (d + 1))
            out.append(float(etok * 1000.0 / cyc))
        return np.array(out, dtype=np.float64)

    d_dense = np.linspace(0, 16, 65)
    p3 = pred_tps(d_dense, 0.778, 50.0, 290.0, 58.0, 62.5)
    p7 = pred_tps(d_dense, 0.692, 118.0, 620.0, 124.0, 147.5)

    ax.plot(ds, t3, "o-", color=TEAL, ms=4.5, lw=1.5, label="3B Empirical")
    ax.plot(d_dense, p3, "--", color=TEAL, lw=1.1, alpha=0.75, label="3B Model Eq.(9)")
    ax.plot(ds, t7, "s-", color=NAVY, ms=4.5, lw=1.5, label="7B Empirical")
    ax.plot(d_dense, p7, "--", color=NAVY, lw=1.1, alpha=0.75, label="7B Model Eq.(9)")

    ax.scatter([3], [5.89], marker="*", s=95, color=CORAL, zorder=6, label="Controller d*")
    ax.scatter([4], [2.45], marker="*", s=95, color=CORAL, zorder=6)
    ax.set_xlabel("Speculative Draft Depth d")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("(a) Draft-Depth Knee & Controller d*")
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 16])
    ax.set_ylim(0.5, 8.2)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=7.0, loc="upper right", ncol=2, framealpha=0.95)

    ax = axes[1]
    ctx3 = [512, 1024, 2048, 4096, 8192]
    tps3 = [5.32, 6.56, 4.00, 3.44, 3.92]
    mem3 = [1290.9/1024, 1308.9/1024, 1348.4/1024, 1420.7/1024, 1564.1/1024]

    ctx7 = [512, 1024, 2048, 4096]
    tps7 = [1.88, 1.85, 2.02, 1.46]
    mem7 = [2803.3/1024, 2833.3/1024, 2889.2/1024, 3001.5/1024]

    ax2 = ax.twinx()
    l1 = ax.plot(ctx3, tps3, "o-", color=TEAL, ms=4.5, lw=1.5, label="3B tok/s")
    l2 = ax.plot(ctx7, tps7, "s-", color=NAVY, ms=4.5, lw=1.5, label="7B tok/s")
    l3 = ax2.plot(ctx3, mem3, "o--", color="#76B7B2", ms=3.8, lw=1.2, label="3B Phys (GiB)")
    l4 = ax2.plot(ctx7, mem7, "s--", color=AMBER, ms=3.8, lw=1.2, label="7B Phys (GiB)")

    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 1024, 2048, 4096, 8192])
    ax.set_xticklabels(["512", "1K", "2K", "4K", "8K"])
    ax.set_xlabel("Context Length n_ctx (tokens)")
    ax.set_ylabel("Decode Throughput (tok/s)", color=DARK_TEAL)
    ax2.set_ylabel("XNU Phys Footprint (GiB)", color=AMBER)
    ax2.set_ylim(0.8, 3.7)
    ax.set_ylim(0, 8.2)
    ax.set_title("(b) Context-Length Scalability (d=4)")
    ax.grid(True, alpha=0.5)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=6.9, loc="upper right", ncol=2, framealpha=0.95)

    fig.savefig(os.path.join(OUT_DIR, "fig6_draft_ctx_scalability.png"))
    plt.close(fig)

# ==============================================================================
# FIG 7: Memory-Throughput Pareto Frontier (L_pin) & XNU Kernel SSD I/O Validation
# ==============================================================================
def make_fig7() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.35), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    m3  = [589.8/1024, 688.6/1024, 1112.0/1024]
    s3  = [1.71, 2.66, 5.06]
    l3  = ["0/36", "18/36", "36/36"]

    m7  = [1214.3/1024, 1637.7/1024, 2065.7/1024, 2489.9/1024, 2793.1/1024]
    s7  = [0.71, 0.88, 1.05, 1.39, 2.12]

    m14 = [2678.2/1024, 3685.6/1024, 4705.8/1024]
    s14 = [0.55, 0.68, 0.72]

    ax.plot(m3,  s3,  "o-", color="#54A24B", ms=5.0, lw=1.6, label="3B BitStream (128/128 exact)")
    ax.plot(m7,  s7,  "s-", color=TEAL,      ms=5.0, lw=1.6, label="7B BitStream (128/128 exact)")
    ax.plot(m14, s14, "^-", color=NAVY,      ms=5.5, lw=1.6, label="14B BitStream (32/32 exact)")

    ax.scatter([4325.2/1024], [0.77], marker="X", s=65, color=AMBER, zorder=6, label="7B Orig mmap (tight RAM)")
    ax.scatter([8310.8/1024], [0.04], marker="X", s=75, color=CORAL, zorder=6, label="14B Orig mmap (8.1 GiB)")

    for mx, sx, lbl in zip(m3, s3, l3, strict=True):
        ax.annotate(lbl, (mx, sx), xytext=(5, 2), textcoords="offset points", fontsize=6.6, color="#2E6B27", fontweight="bold")
    ax.annotate("0/28",  (m7[0], s7[0]),  xytext=(2, -12), textcoords="offset points", fontsize=6.6, color=DARK_TEAL)
    ax.annotate("14/28", (m7[2], s7[2]),  xytext=(-24, 6), textcoords="offset points", fontsize=6.6, color=DARK_TEAL)
    ax.annotate("28/28", (m7[-1], s7[-1]), xytext=(5, -2), textcoords="offset points", fontsize=6.6, color=DARK_TEAL, fontweight="bold")
    ax.annotate("0/48",  (m14[0], s14[0]), xytext=(2, -13), textcoords="offset points", fontsize=6.6, color=NAVY)
    ax.annotate("16/48", (m14[1], s14[1]), xytext=(-12, 7), textcoords="offset points", fontsize=6.6, color=NAVY)
    ax.annotate("32/48", (m14[2], s14[2]), xytext=(4, 5),   textcoords="offset points", fontsize=6.6, color=NAVY, fontweight="bold")

    ax.axvline(8.0, color=CORAL, ls=":", lw=1.0)
    ax.set_xlabel("XNU Physical Memory Footprint (GiB)")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("(a) Memory-Throughput Pareto Frontier (L_pin)")
    ax.set_xlim(0.2, 8.9)
    ax.set_ylim(-0.25, 5.85)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=6.8, loc="upper right", framealpha=0.95)

    ax = axes[1]
    cats = ["3B\nd=0", "3B\nd=4", "3B\nMath*", "7B\nd=0", "7B\nd=4", "7B\nCode*", "14B\nOrig", "14B\nd=0", "14B\nd=4"]
    app_gb  = [0.762, 0.242, 0.152, 1.784, 0.674, 0.407, 8.588, 4.249, 2.330]
    kern_gb = [0.762, 0.242, 0.152, 1.784, 0.674, 0.407, 8.588, 4.249, 2.330]
    x2 = np.arange(len(cats))
    w = 0.38
    ax.bar(x2 - w/2, app_gb,  w, label="App Direct-I/O Read", color=TEAL, edgecolor="#222", lw=0.4)
    ax.bar(x2 + w/2, kern_gb, w, label="XNU Kernel Disk Read", color=AMBER, edgecolor="#222", lw=0.4, hatch="//")
    for i, val in enumerate(kern_gb):
        ax.text(i, val + 0.17, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylim(0, 9.7)
    ax.set_ylabel("Physical SSD Read Volume (GB/tok)")
    ax.set_title("(b) SSD Read Volume & XNU Kernel Validation")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=7.2, loc="upper left")

    fig.savefig(os.path.join(OUT_DIR, "fig7_pareto_ssd_io.png"))
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("Regenerated all 7 polished publication figures (300 DPI, Times New Roman) in", OUT_DIR)
