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
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle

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

def _bw_panel(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    header_h: float = 0.42,
    fs: float = 8.6,
) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor="#000000", linewidth=1.25, zorder=1))
    ax.add_patch(Rectangle((x, y + h - header_h), w, header_h, facecolor="#000000", edgecolor="#000000", linewidth=1.25, zorder=2))
    ax.text(x + w / 2.0, y + h - header_h / 2.0, title, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="#FFFFFF", zorder=3)


def _bw_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    double: bool = False,
    dashed: bool = False,
    title_fs: float = 8.0,
    body_fs: float = 7.4,
    lh_b: float = 0.205,
) -> None:
    ax.add_patch(Rectangle(
        (x, y), w, h,
        facecolor="#FFFFFF",
        edgecolor="#000000",
        linewidth=1.25 if double else 0.95,
        linestyle="--" if dashed else "-",
        zorder=2,
    ))
    if double:
        inset = 0.055
        ax.add_patch(Rectangle(
            (x + inset, y + inset), w - 2.0 * inset, h - 2.0 * inset,
            facecolor="none", edgecolor="#000000", linewidth=0.55, zorder=2,
        ))

    title_lines = title.split("\n")
    body_lines = body.split("\n") if body else []
    n_t = len(title_lines)
    n_b = len(body_lines)
    lh_t = 0.215
    gap = 0.06 if body_lines else 0.0
    total_h = n_t * lh_t + gap + n_b * lh_b
    top_y = y + h / 2.0 + total_h / 2.0

    for i, line in enumerate(title_lines):
        cy = top_y - (i + 0.5) * lh_t
        ax.text(x + w / 2.0, cy, line, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="#000000", zorder=4)

    body_top = top_y - n_t * lh_t - gap
    for j, line in enumerate(body_lines):
        cy = body_top - (j + 0.5) * lh_b
        ax.text(x + w / 2.0, cy, line, ha="center", va="center",
                fontsize=body_fs, fontweight="normal", color="#000000", zorder=4)


def _ortho_arrow(
    ax: Axes,
    pts: list[tuple[float, float]],
    lw: float = 1.05,
    ls: str = "-",
    head_len: float = 0.145,
    head_half_w: float = 0.062,
    zorder: int = 3,
    color: str = "#000000",
) -> None:
    x_prev, y_prev = pts[-2]
    x_end, y_end = pts[-1]
    dx = x_end - x_prev
    dy = y_end - y_prev
    seg_len = float(np.hypot(dx, dy))
    ux = dx / seg_len if seg_len > 0.0 else 0.0
    uy = dy / seg_len if seg_len > 0.0 else 0.0

    base_x = x_end - ux * head_len
    base_y = y_end - uy * head_len
    shaft_pts = [*pts[:-1], (base_x, base_y)]
    xs = [p[0] for p in shaft_pts]
    ys = [p[1] for p in shaft_pts]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls,
            solid_capstyle="butt", solid_joinstyle="miter", zorder=zorder)

    px, py = -uy, ux
    tri = [
        (x_end, y_end),
        (base_x + px * head_half_w, base_y + py * head_half_w),
        (base_x - px * head_half_w, base_y - py * head_half_w),
    ]
    ax.add_patch(Polygon(tri, closed=True, facecolor=color, edgecolor=color,
                         linewidth=0.4, zorder=zorder + 1))


def _styled_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str = "#FFFFFF",
    ec: str = "#222222",
    double: bool = False,
    title_fs: float = 8.2,
    body_fs: float = 7.6,
    lh_t: float = 0.25,
    lh_b: float = 0.24,
) -> None:
    ax.add_patch(Rectangle(
        (x, y), w, h,
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.3 if double else 1.05,
        zorder=2,
    ))
    if double:
        inset_x = 0.068
        inset_y = 0.050
        ax.add_patch(Rectangle(
            (x + inset_x, y + inset_y), w - 2.0 * inset_x, h - 2.0 * inset_y,
            facecolor="none", edgecolor=ec, linewidth=0.55, zorder=2,
        ))

    title_lines = title.split("\n")
    body_lines = body.split("\n") if body else []
    n_t = len(title_lines)
    n_b = len(body_lines)
    gap = 0.07 if body_lines else 0.0
    total_h = n_t * lh_t + gap + n_b * lh_b
    top_y = y + h / 2.0 + total_h / 2.0

    for i, line in enumerate(title_lines):
        cy = top_y - (i + 0.5) * lh_t
        ax.text(x + w / 2.0, cy, line, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="#111111", zorder=4)

    body_top = top_y - n_t * lh_t - gap
    for j, line in enumerate(body_lines):
        cy = body_top - (j + 0.5) * lh_b
        ax.text(x + w / 2.0, cy, line, ha="center", va="center",
                fontsize=body_fs, fontweight="normal", color="#111111", zorder=4)


# ==============================================================================
# FIG 1: Overall Architecture, RAM-NVMe Bit-Plane Partitioning & Self-Spec Flow
# ==============================================================================
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(12.4, 5.90))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0.0, 16.15)
    ax.set_ylim(0.08, 7.14)
    ax.axis("off")

    # Column 1: Offline Streaming Split (x: 0.25 .. 3.90, y: 0.28 .. 6.96)
    _bw_panel(ax, 0.25, 0.28, 3.65, 6.68, "1. Offline Streaming Split")
    _bw_box(
        ax, 0.47, 5.44, 3.21, 0.88,
        "Pretrained GGUF (3B / 7B / 14B)",
        "Stream 1 tensor per step\nZero full-model RAM load",
    )
    _bw_box(
        ax, 0.47, 3.84, 3.21, 1.26,
        "BP2+2-K Joint Solver",
        r"$\min\,(1 - \lambda)\mathcal{L}_{\mathrm{full}} + \lambda\mathcal{L}_{\mathrm{base}}$"
        "\n"
        r"$G = 32$, 4-bit sub-scales"
        "\n"
        r"Working buffer $< 512$ MiB",
        double=True,
        lh_b=0.22,
    )
    _bw_box(
        ax, 0.78, 2.50, 2.90, 0.86,
        "Stripped base.gguf",
        "Attn + Emb + LM Head\n(bitstream.ffn_external)",
    )
    _bw_box(
        ax, 0.78, 1.48, 2.90, 0.82,
        ".bsbase (BSK1, 2.50 bpw)",
        r"2-bit MSB Planes ($B_0, B_1$)",
    )
    _bw_box(
        ax, 0.78, 0.48, 2.90, 0.80,
        ".bsres (BSK1, 2.50 bpw)",
        r"2-bit LSB Planes ($B_2, B_3$)",
    )

    # Column 1 internal arrows + left distribution trunk aligned flush with x=0.47
    _ortho_arrow(ax, [(2.075, 5.44), (2.075, 5.10)])
    ax.plot([2.075, 2.075, 0.47, 0.47], [3.84, 3.58, 3.58, 0.88],
            color="#000000", linewidth=1.05, solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
    _ortho_arrow(ax, [(0.47, 2.93), (0.78, 2.93)], head_len=0.125, head_half_w=0.055)
    _ortho_arrow(ax, [(0.47, 1.89), (0.78, 1.89)], head_len=0.125, head_half_w=0.055)
    _ortho_arrow(ax, [(0.47, 0.88), (0.78, 0.88)], head_len=0.125, head_half_w=0.055)

    # Column 2 Top: Host RAM (x: 4.70 .. 9.85, y: 3.54 .. 6.96)
    _bw_panel(ax, 4.70, 3.54, 5.15, 3.42, "2. Host RAM (Deterministic Budget, Zero Swap)")
    _bw_box(
        ax, 4.92, 5.32, 2.26, 1.00,
        "Non-FFN Weights",
        "Embeddings, Q/K/V/O,\nLM Head, RMSNorm",
    )
    _bw_box(
        ax, 7.37, 5.32, 2.26, 1.00,
        "Single Shared KV Cache",
        "Exact rollback via\nllama_memory_seq_rm",
    )
    _bw_box(
        ax, 4.92, 3.74, 2.86, 1.36,
        "Pinned 2-Bit Base (.bsbase)",
        r"Layers $0 \ldots L_{\mathrm{pin}} - 1$"
        "\n"
        r"Static Tiering ($0 \leq L_{\mathrm{pin}} \leq L$)"
        "\nZero extra draft-model RAM",
        double=True,
        lh_b=0.22,
    )
    _bw_box(
        ax, 7.97, 3.74, 1.66, 1.36,
        "Ping-Pong\nI/O Buffers",
        "Double-buffered\n(2 layers)",
    )

    # Column 2 Bottom: NVMe SSD Storage (x: 4.70 .. 9.85, y: 0.28 .. 2.94)
    _bw_panel(ax, 4.70, 0.28, 5.15, 2.66, "3. NVMe SSD Storage (F_NOCACHE Direct I/O)")
    _bw_box(
        ax, 4.92, 1.50, 4.71, 0.82,
        "Contiguous 64 KiB-Aligned Residual Planes (.bsres)",
        r"Streamed once per verify cycle across $(d^{\!*} + 1)$ tokens",
        double=True,
    )
    _bw_box(
        ax, 4.92, 0.48, 4.71, 0.82,
        r"Overflow Base Layers $L_{\mathrm{pin}} \ldots L - 1$ (when $L_{\mathrm{pin}} < L$)",
        r"Bypasses OS page cache $\rightarrow$ zero page-cache thrashing",
        dashed=True,
    )

    # Gutter 1: Crossing-free orthogonal dashed transfer arrows (Col 1 -> Col 2)
    _ortho_arrow(ax, [(3.68, 2.93), (4.10, 2.93), (4.10, 5.82), (4.92, 5.82)], lw=0.95, ls="--")
    _ortho_arrow(ax, [(3.68, 1.89), (4.30, 1.89), (4.30, 4.42), (4.92, 4.42)], lw=0.95, ls="--")
    _ortho_arrow(ax, [(3.68, 0.88), (4.50, 0.88), (4.50, 1.91), (4.92, 1.91)], lw=0.95, ls="--")

    # Clean vertical Async DMA arrow in dedicated gap (NVMe -> Ping-Pong)
    _ortho_arrow(ax, [(8.80, 2.94), (8.80, 3.74)], lw=1.35)
    ax.text(8.64, 3.24, "Async DMA", ha="right", va="center",
            fontsize=7.6, fontweight="bold", color="#000000", zorder=5)

    # Column 3: Self-Speculative Execution Loop (x: 10.85 .. 15.30, y: 0.28 .. 6.96)
    _bw_panel(ax, 10.85, 0.28, 4.45, 6.68, "4. Single-Context Self-Spec Loop")
    _bw_box(
        ax, 11.07, 5.32, 4.01, 1.00,
        r"Phase A: RAM-Only 2-Bit Draft ($d^{\!*}$ steps)",
        r"BS_MODE_DRAFT $\rightarrow$ NEON LUT on .bsbase"
        "\n"
        r"Generates $d^{\!*}$ candidate tokens (0 SSD I/O)",
    )
    _bw_box(
        ax, 11.07, 3.88, 4.01, 1.08,
        r"Phase B: Batched 4-Bit Verify ($N = d^{\!*} + 1$)",
        r"Rollback draft KV $\rightarrow$ BS_MODE_VERIFY"
        "\nShared-LUT + async .bsres I/O overlap",
        double=True,
    )
    _bw_box(
        ax, 11.07, 2.44, 4.01, 1.04,
        "Phase C: Rejection Sampling & KV Trim",
        r"Greedy argmax or $\min(1, p/q) + \mathrm{norm}(p - q)_+$"
        "\n"
        r"Trim rejected tail $\rightarrow$ commit $n_{\mathrm{acc}} + 1$ tok",
    )
    _bw_box(
        ax, 11.07, 0.48, 4.01, 1.52,
        r"Phase D: Online Controller $\mathcal{O}(d_{\max})$",
        r"Right-censored MLE $\hat{\alpha}$, EMA $T_{\mathrm{draft}}, T_{\mathrm{SSD}}$"
        "\n"
        r"$d^{\!*} = \mathrm{argmax}_{d}\;\mathbb{E}[N_{\mathrm{tok}}(d, \hat{\alpha})] \,/\, T_{\mathrm{cycle}}(d)$"
        "\n"
        r"Adapts $d^{\!*}$ to domain $\alpha$ & I/O-compute knee",
        lh_b=0.255,
    )

    # Gutter 2 (x: 9.85 .. 10.85, width 1.00): Parallel horizontal arrows (Host RAM -> Phase A & Phase B)
    _ortho_arrow(ax, [(9.85, 5.82), (11.07, 5.82)], lw=1.15)
    ax.text(10.35, 5.96, "RAM", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="#000000", zorder=5)
    _ortho_arrow(ax, [(9.85, 4.42), (11.07, 4.42)], lw=1.15)
    ax.text(10.35, 4.56, "Base + Res", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="#000000", zorder=5)

    # Vertical phase transitions inside Column 3
    _ortho_arrow(ax, [(13.075, 5.32), (13.075, 4.96)], lw=1.10)
    _ortho_arrow(ax, [(13.075, 3.88), (13.075, 3.48)], lw=1.10)
    _ortho_arrow(ax, [(13.075, 2.44), (13.075, 2.00)], lw=1.10)

    # Orthogonal feedback loop cleanly outside Column 3 on far right
    _ortho_arrow(ax, [(15.08, 1.24), (15.68, 1.24), (15.68, 5.82), (15.08, 5.82)], lw=1.15)
    ax.text(
        15.68, 3.53, "Next\n" + r"$d^{\!*}$",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#000000",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="none"),
        zorder=5,
    )

    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.png"), facecolor="#FFFFFF")
    plt.close(fig)

# ==============================================================================
# FIG 2: Shared-LUT Pipeline & Intra-Layer Compute-I/O Overlap Timeline
# ==============================================================================
def make_fig2() -> None:
    fig = plt.figure(figsize=(10.2, 5.65))
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.28], hspace=0.34)

    # Panel (a): Shared-LUT Execution Pipeline
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor("#FFFFFF")
    ax0.set_xlim(0.0, 14.10)
    ax0.set_ylim(0.05, 2.85)
    ax0.axis("off")
    ax0.set_title(
        "(a) Shared-LUT ARM NEON Execution Pipeline (Zero Redundant Activation LUT Rebuild)",
        loc="left", pad=6, fontsize=10.0, fontweight="bold", color="#111111",
    )

    _styled_box(
        ax0, 0.10, 0.80, 2.45, 1.30,
        "Verify Activations",
        r"Matrix $A$: $(d + 1) \times K$" + "\n" + r"$(d + 1)$ batch rows",
        fc=GRAY_BG, ec=SLATE,
    )
    _styled_box(
        ax0, 3.05, 0.80, 2.85, 1.30,
        "Build Shared INT8 LUT",
        r"$L(A)$: $g = 4 \rightarrow 16$ sums" + "\nper sub-group (built once)\n16-byte ARM NEON regs",
        fc="#DDF0EF", ec=TEAL, double=True,
    )
    _styled_box(
        ax0, 6.72, 1.62, 3.65, 1.06,
        r"RAM Base Path (.bsbase: $B_0, B_1$)",
        r"$\mathrm{vqtbl1q\_s8}(L(A), \mathrm{idx})$ + 4-bit sub-scale"
        "\n"
        r"Computes $Y_{\mathrm{base}}$ while SSD prefetches",
        fc="#EBF4FC", ec=NAVY,
    )
    _styled_box(
        ax0, 6.72, 0.22, 3.65, 1.06,
        r"NVMe Residual Path (.bsres: $B_2, B_3$)",
        r"Reuses same $L(A)$ via $\mathrm{vqtbl1q\_s8}$"
        "\n"
        r"Accumulates $\Delta Y_{\mathrm{res}}$ in-place ($\mathrm{acc}=\mathrm{true}$)",
        fc=AMBER_BG, ec=AMBER,
    )
    _styled_box(
        ax0, 11.15, 0.80, 2.85, 1.30,
        "Exact 4-Bit FFN Output",
        r"$Y_{\mathrm{full}} = Y_{\mathrm{base}} + \Delta Y_{\mathrm{res}}$"
        "\n"
        r"$\max|N\!=\!1 - N\!=\!32| = 0.00$"
        "\n"
        r"$\mathrm{SwiGLU} \rightarrow \mathrm{Down\ Proj}$",
        fc="#E8F4F4", ec=DARK_TEAL, double=True,
    )

    # Crisp orthogonal arrows in Panel (a)
    _ortho_arrow(ax0, [(2.55, 1.45), (3.05, 1.45)], lw=1.25, head_len=0.14, head_half_w=0.054, color=SLATE)
    # Orthogonal T-fork from Build Shared LUT -> RAM Base & NVMe Residual
    ax0.plot([5.90, 6.32], [1.45, 1.45], color=TEAL, linewidth=1.25,
             solid_capstyle="butt", zorder=3)
    _ortho_arrow(ax0, [(6.32, 1.45), (6.32, 2.15), (6.72, 2.15)],
                 lw=1.25, head_len=0.14, head_half_w=0.054, color=NAVY)
    _ortho_arrow(ax0, [(6.32, 1.45), (6.32, 0.75), (6.72, 0.75)],
                 lw=1.25, head_len=0.14, head_half_w=0.054, color=AMBER)
    # Orthogonal T-merge from RAM Base & NVMe Residual -> Exact 4-Bit FFN Output
    ax0.plot([10.37, 10.75, 10.75], [2.15, 2.15, 1.45], color=NAVY, linewidth=1.25,
             solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
    ax0.plot([10.37, 10.75, 10.75], [0.75, 0.75, 1.45], color=AMBER, linewidth=1.25,
             solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
    _ortho_arrow(ax0, [(10.75, 1.45), (11.15, 1.45)],
                 lw=1.30, head_len=0.14, head_half_w=0.054, color=DARK_TEAL)

    # Panel (b): Intra-Layer Compute-I/O Overlap Timeline
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor("#FFFFFF")
    ax1.set_xlim(0.0, 10.55)
    ax1.set_ylim(0.15, 3.62)
    ax1.set_yticks([0.65, 1.72, 3.00])
    ax1.set_yticklabels(["BitStream\nI/O Thread", "BitStream\nCPU (4P)", "Sequential\nNo-Overlap"], fontsize=8.6)
    ax1.set_xlabel(r"Illustrative Normalized Intra-Layer Timeline (Batch $N = d + 1$ Tokens)", fontsize=9.2)
    ax1.set_title(
        "(b) Intra-Layer Compute-I/O Overlap Timeline (Measured 7B Speedup: +66.1% vs. LOO No-Overlap)",
        loc="left", pad=6, fontsize=10.0, fontweight="bold", color="#111111",
    )
    ax1.grid(axis="x", alpha=0.55, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bar_h = 0.56
    seq_blocks = [
        (0.00, 2.10, r"Read .bsres($\ell$)" + "\n(blocking)", AMBER, "white", 7.3),
        (2.10, 0.45, "LUT", SLATE, "white", 7.0),
        (2.55, 1.25, r"Base($\ell$)", NAVY, "white", 7.5),
        (3.80, 1.25, r"Res($\ell$)", TEAL, "white", 7.5),
        (5.05, 2.10, r"Read .bsres($\ell\!+\!1$)" + "\n(blocking)", AMBER, "white", 7.3),
        (7.15, 0.45, "LUT", SLATE, "white", 7.0),
        (7.60, 1.25, r"Base($\ell\!+\!1$)", NAVY, "white", 7.5),
        (8.85, 1.25, r"Res($\ell\!+\!1$)", TEAL, "white", 7.5),
    ]
    for s, w, lbl, col, tc, fs in seq_blocks:
        ax1.barh(3.00, w, left=s, height=bar_h, color=col, edgecolor="#222222", lw=0.7, zorder=3)
        ax1.text(s + w / 2.0, 3.00, lbl, ha="center", va="center", fontsize=fs,
                 color=tc, fontweight="bold", zorder=4)

    cpu_blocks = [
        (0.00, 0.45, "LUT", SLATE, "white", 7.0),
        (0.45, 1.25, r"Base($\ell$)", NAVY, "white", 7.5),
        (1.70, 0.40, "wait", "#E5E7EB", "#222222", 6.8),
        (2.10, 1.25, r"Res($\ell$)", TEAL, "white", 7.5),
        (3.35, 0.45, "LUT", SLATE, "white", 7.0),
        (3.80, 1.25, r"Base($\ell\!+\!1$)", NAVY, "white", 7.5),
        (5.05, 1.25, r"Res($\ell\!+\!1$)", TEAL, "white", 7.5),
    ]
    for s, w, lbl, col, tc, fs in cpu_blocks:
        ax1.barh(1.72, w, left=s, height=bar_h, color=col, edgecolor="#222222", lw=0.7, zorder=3)
        ax1.text(s + w / 2.0, 1.72, lbl, ha="center", va="center", fontsize=fs,
                 color=tc, fontweight="bold", zorder=4)

    io_blocks = [
        (0.00, 2.10, r"pread .bsres($\ell$)" + "\n" + r"$\rightarrow$ Buf A", AMBER, "white", 7.3),
        (2.10, 2.10, r"pread .bsres($\ell\!+\!1$)" + "\n" + r"$\rightarrow$ Buf B", "#B86E00", "white", 7.3),
        (4.20, 2.10, r"pread .bsres($\ell\!+\!2$)" + "\n" + r"$\rightarrow$ Buf A", AMBER, "white", 7.3),
    ]
    for s, w, lbl, col, tc, fs in io_blocks:
        ax1.barh(0.65, w, left=s, height=bar_h, color=col, edgecolor="#222222", lw=0.7, zorder=3)
        ax1.text(s + w / 2.0, 0.65, lbl, ha="center", va="center", fontsize=fs,
                 color=tc, fontweight="bold", zorder=4)

    # Clean orthogonal handoff arrows from I/O completion -> CPU Res consumption
    _ortho_arrow(ax1, [(2.10, 0.93), (2.10, 1.44)],
                 lw=1.05, ls="--", head_len=0.11, head_half_w=0.055, color=SLATE, zorder=5)
    _ortho_arrow(ax1, [(4.20, 0.93), (4.20, 1.18), (5.05, 1.18), (5.05, 1.44)],
                 lw=1.05, ls="--", head_len=0.11, head_half_w=0.055, color=SLATE, zorder=5)
    ax1.text(5.16, 1.18, "Buf B ready early (0 wait)", ha="left", va="center",
             fontsize=7.0, fontstyle="italic", color=SLATE, zorder=5)

    # Anchored dimension callout between BitStream completion (6.30) and Sequential completion (10.10)
    ax1.plot([6.30, 6.30], [2.00, 2.48], color=CORAL, linestyle=":", linewidth=1.0, zorder=2)
    ax1.plot([10.10, 10.10], [2.26, 2.72], color=CORAL, linestyle=":", linewidth=1.0, zorder=2)
    ax1.annotate(
        "", xy=(6.30, 2.34), xytext=(10.10, 2.34),
        arrowprops=dict(arrowstyle="<|-|>,head_width=0.22,head_length=0.34",
                        color=CORAL, lw=1.35, shrinkA=0, shrinkB=0),
        zorder=5,
    )
    ax1.text(8.20, 2.43, "Illustrative latency hidden by overlap (-37.6%)", ha="center", va="bottom",
             fontsize=8.0, color=CORAL, fontweight="bold", zorder=5)

    fig.savefig(os.path.join(OUT_DIR, "fig2_overlap_pipeline.png"), facecolor="#FFFFFF")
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
# FIG 4: Throughput & Physical RAM Comparison (3B, 7B, Real 14B)
# ==============================================================================
def make_fig4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), gridspec_kw={"wspace": 0.28})

    # Panel (a): Strictly uniform Table 5 Prose multi-repeat means (no cross-table mixing)
    ax = axes[0]
    regimes = ["3B\n(In-RAM)", "7B Clean\n(+2.6G Swap)", "7B Tight\n(8 GB RAM)", "14B Real\n(8.4G > 8G)"]
    x = np.arange(len(regimes))
    w = 0.25
    orig_mmap = [25.42, 9.53, 0.77, 0.0392]
    bs_d0     = [3.55,  1.58, 1.58, 0.59]
    bs_spec   = [5.13,  2.45, 2.45, 0.91]

    b1 = ax.bar(x - w, orig_mmap, w, label="Orig Q4_K_M mmap", color=SLATE, edgecolor="#222", lw=0.5)
    b2 = ax.bar(x,     bs_d0,     w, label="BitStream Verify (d=0)", color=AMBER, edgecolor="#222", lw=0.5)
    b3 = ax.bar(x + w, bs_spec,   w, label="BitStream Spec (d=4)", color=TEAL, edgecolor="#222", lw=0.5)

    ax.set_yscale("log")
    ax.set_ylim(0.018, 95)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=7.8)
    ax.set_ylabel("Decode Throughput (tok/s, log)")
    ax.set_title("(a) Prose Multi-Repeat Throughput by RAM Regime")
    ax.grid(axis="y", which="both", alpha=0.5)
    ax.legend(fontsize=7.1, loc="lower left", framealpha=0.95)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            lbl = f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
            ax.text(bar.get_x() + bar.get_width()/2, v * 1.15, lbl,
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.annotate("3.2× mean\n(4.5× Code, d=3)", xy=(2 + w, 3.3), xytext=(2.05, 23.0),
                arrowprops=dict(arrowstyle="->", color=DARK_TEAL, lw=1.1),
                fontsize=7.1, fontweight="bold", color=DARK_TEAL, ha="center")
    ax.annotate("23.2× mean\n(25.8× peak)", xy=(3 + w, 1.32), xytext=(3.0, 12.5),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
                fontsize=7.3, fontweight="bold", color=CORAL, ha="center")

    # Panel (b): Exact logged XNU PhysFootprint (decode/sweep) vs Eq.(13) Allocated Tensor Budget
    ax = axes[1]
    labels = ["3B\nOrig", "3B\nL=36", "3B\nL=0", "7B\nOrig", "7B\nL=28", "7B\nL=0", "14B\nOrig", "14B\nL=32", "14B\nL=0"]
    # Exact active-decode CSV PhysFootprint (Table 5) & L_pin=0 sweep PhysFootprint (Table 11)
    phys_gib = [
        1911.1/1024, 1304.2/1024, 589.8/1024,
        4260.6/1024, 2877.7/1024, 1214.3/1024,
        8310.8/1024, 4780.4/1024, 2678.2/1024,
    ]
    # Exact logged Non-FFN + Pinned Base + I/O Double-Buf (BitStream configs only)
    alloc_idx = [1, 2, 4, 5, 7, 8]
    alloc_gib = [
        (595.8 + 725.6 + 40.4) / 1024,
        (595.8 + 0.0 + 40.4) / 1024,
        (1167.3 + 1699.7 + 121.5) / 1024,
        (1167.3 + 0.0 + 121.5) / 1024,
        (2680.9 + 2025.0 + 253.2) / 1024,
        (2680.9 + 0.0 + 253.2) / 1024,
    ]

    x2 = np.arange(len(labels))
    bar_cols = [SLATE, TEAL, NAVY, SLATE, TEAL, NAVY, CORAL, TEAL, NAVY]
    ax.bar(x2, phys_gib, 0.62, color=bar_cols, edgecolor="#222", lw=0.5, zorder=2)
    ax.scatter(alloc_idx, alloc_gib, marker="D", s=26, color="#FFFFFF", edgecolor="#111111",
               linewidth=1.0, zorder=5)
    ax.axhline(8.0, color=CORAL, ls="--", lw=1.1, zorder=1)

    for i, val in enumerate(phys_gib):
        offset = 0.22 if i in alloc_idx and alloc_gib[alloc_idx.index(i)] > val else 0.14
        top_y = max(val, alloc_gib[alloc_idx.index(i)]) if i in alloc_idx else val
        ax.text(i, top_y + offset, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0, 9.8)
    ax.set_ylabel("XNU Physical Footprint (GiB)")
    ax.set_title("(b) Decode XNU Physical RAM vs. Allocated Tensors")
    ax.grid(axis="y", alpha=0.5, zorder=0)
    legend_handles = [
        Patch(facecolor=SLATE, edgecolor="#222", lw=0.5, label="Orig mmap (in-RAM)"),
        Patch(facecolor=CORAL, edgecolor="#222", lw=0.5, label="Orig 14B (>8 GiB)"),
        Patch(facecolor=TEAL, edgecolor="#222", lw=0.5, label="BitStream (Pinned)"),
        Patch(facecolor=NAVY, edgecolor="#222", lw=0.5, label="BitStream (L_pin=0)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF",
               markeredgecolor="#111111", markersize=5.0, label="Eq.(13) Tensor Alloc"),
        Line2D([0], [0], color=CORAL, ls="--", lw=1.1, label="8.0 GiB Physical RAM"),
    ]
    ax.legend(handles=legend_handles, fontsize=6.3, loc="upper left", ncol=1, framealpha=0.95)

    fig.savefig(os.path.join(OUT_DIR, "fig4_throughput_memory.png"), facecolor="#FFFFFF")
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

    ax.scatter([4260.6/1024], [0.77], marker="X", s=65, color=AMBER, zorder=6, label="7B Orig mmap (tight, 4.16 GiB)")
    ax.scatter([8310.8/1024], [0.0392], marker="X", s=75, color=CORAL, zorder=6, label="14B Orig mmap (8.12 GiB)")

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
    cats = ["3B\nd=0", "3B\nd=4", "3B\nMath*", "7B\nd=0", "7B\nd=4", "7B\nCode*", "14B\nOrig\n(mmap)", "14B\nd=0", "14B\nd=4"]
    # 14B Orig runs mmap (NOT Direct I/O), so App Direct-I/O Read is 0 / N/A (only XNU Kernel Disk Read applies).
    app_gb  = [0.762, 0.242, 0.152, 1.784, 0.674, 0.407, 0.0,   4.249, 2.330]
    kern_gb = [0.762, 0.242, 0.152, 1.784, 0.674, 0.407, 8.588, 4.249, 2.330]
    x2 = np.arange(len(cats))
    w = 0.38
    dio_idx = [i for i, v in enumerate(app_gb) if v > 0]
    ax.bar([x2[i] - w/2 for i in dio_idx], [app_gb[i] for i in dio_idx], w,
           label="App Direct-I/O Read", color=TEAL, edgecolor="#222", lw=0.4)
    ax.bar([x2[i] + w/2 if app_gb[i] > 0 else x2[i] for i in range(len(cats))], kern_gb, w,
           label="XNU Kernel Disk Read", color=AMBER, edgecolor="#222", lw=0.4, hatch="//")
    for i, val in enumerate(kern_gb):
        ax.text(i, val + 0.17, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=6.7)
    ax.set_ylim(0, 9.8)
    ax.set_ylabel("Physical SSD Read Volume (GB/tok)")
    ax.set_title("(b) SSD Read Volume & XNU Kernel Validation")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=7.1, loc="upper left")
    ax.text(0.02, 0.72, "*3B Math: Adapt d=5; 7B Code: Spec d=5\n14B Orig: mmap (no Direct-I/O bar)",
            transform=ax.transAxes, fontsize=6.3, color="#333333",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor="#CCCCCC", lw=0.5))

    fig.savefig(os.path.join(OUT_DIR, "fig7_pareto_ssd_io.png"), facecolor="#FFFFFF")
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
