# BitStream-CPU

**Self-Speculative Bit-Plane Streaming with Shared-LUT Compute-I/O Overlap for Large-Model Pure-CPU Inference under Tight RAM**

BitStream-CPU is a **100% Pure-CPU inference framework (ARM64 NEON, zero GPU, training-free)** for running large SwiGLU Large Language Models (7B–14B+) on memory-constrained CPU hosts (such as 8 GB RAM laptops) without triggering *OS page-cache thrashing*.

This `BitStream-CPU/` directory is **100% self-contained**: it bundles the minimal pure-CPU `ggml` + `libllama` engine (`engine/`), the full C++17 source code (`src/`), 6 pre-built static executables (`bin/`), a local ChatGPT-style web interface with real-time system telemetry (`ui/` & `start_ui.sh`), a local model workspace (`models/`, populated via the Web UI or CLI), evaluation datasets (`benchmarks/`), reproduction scripts (`scripts/`), 26 verified experiment logs and metrics files (`logs/`), and 7 publication-grade 300-DPI figures (`figures/`). **No external files or paths outside `BitStream-CPU/` are required.**

---

## Table of Contents
1. [Framework Overview & Architecture](#1-framework-overview--architecture)
2. [Verified Evaluation Results (Apple M1 8 GB Pure-CPU)](#2-verified-evaluation-results-apple-m1-8-gb-pure-cpu)
3. [Architectural Comparison against SOTA Frameworks](#3-architectural-comparison-against-sota-frameworks)
4. [When to Use BitStream-CPU](#4-when-to-use-bitstream-cpu)
5. [Usage Guide (Web Studio, CLI, Build, & Reproduction)](#5-usage-guide-web-studio-cli-build--reproduction)
6. [Directory Structure](#6-directory-structure)
7. [Security & Self-Contained Isolation](#7-security--self-contained-isolation)
8. [Experimental Artifacts & Reproducibility](#8-experimental-artifacts--reproducibility)
9. [License & Developer](#9-license--developer)

---

## 1. Framework Overview & Architecture

BitStream-CPU is **not a new LLM**, but a **pure-CPU runtime inference framework** that directly executes standard pretrained SwiGLU GGUF checkpoints (such as `Qwen2.5`, `Llama-3`, and `Mistral`) with no weight retraining and no offline sparsity predictors.

In standard `llama.cpp` `mmap` inference, once model weights exceed available physical RAM, the operating system continuously evicts and reloads weight pages (*page-cache thrashing*), collapsing decode throughput to `0.0392 tok/s` (`25.3 s` median per token for `Qwen2.5-14B` on an 8 GB host). BitStream-CPU eliminates this bottleneck through **four core mechanisms**:

1. **Nested Bit-Plane Splitting (`BP2+2-K`, `5.00 bpw` = `2.50b` Base + `2.50b` Residual)**
   - `llama-bitstream-split` converts any SwiGLU `.gguf` file one tensor at a time inside a bounded `< 512 MiB` working-set buffer (never loading full model weights into RAM), partitioning FFN matrices (`gate`, `up`, `down`) into three files:
     - **`.gguf` (stripped base):** non-FFN tensors (Embeddings, Attention Q/K/V/O, RMSNorm, LM Head) tagged with `bitstream.ffn_external = true`.
     - **`.bsbase` (RAM, 2-bit MSB, `2.50 bpw`):** compact 2-bit base bit-planes pinned in host RAM for fast speculative drafting.
     - **`.bsres` (NVMe SSD, 2-bit LSB, `2.50 bpw`, `64 KiB`-aligned `BSK1` format):** 2-bit refinement bit-planes streamed via cache-bypassing Direct I/O (`F_NOCACHE` on macOS / `O_DIRECT` on Linux) so residual reads never pollute the OS page cache.
2. **Single-Context Self-Speculative Decoding (`BS_MODE_DRAFT` -> `BS_MODE_VERIFY`)**
   - Uses **one `llama_context` and one shared KV cache** (`0` additional RAM for a separate draft model).
   - **Draft Phase:** generates `d` candidate tokens entirely from `.bsbase` in RAM (**0 bytes of SSD reads** when `L_pin = L`).
   - **Verify Phase:** verifies `N = d + 1` tokens in **a single `.bsres` NVMe sweep**, applying exact rejection sampling (greedy or stochastic) and bit-exact KV-cache rollback (`MaxErr = 0.000e+00`), mathematically matching the full 4-bit `BP2+2-K` target distribution.
3. **Shared-LUT ARM64 NEON Compute-I/O Overlap**
   - The INT8 activation lookup table `L(A)` (`g = 4`, `16` precomputed partial sums) is constructed **once** per FFN layer.
   - While CPU compute threads execute the `.bsbase` GEMM using `L(A)` (`vqtbl1q_s8` + `vmlal_s16`), a dedicated background I/O thread prefetches `.bsres` into a ping-pong double buffer via Direct I/O. Once the read completes, CPU threads reuse the identical `L(A)` to accumulate the `.bsres` contribution in-place without rebuilding the lookup table.
4. **Static Layer-Pinned Tiering (`0 <= L_pin <= L`) & Online Adaptive Controller (`d*`)**
   - `--pin L_pin` deterministically caps how many `.bsbase` layers stay resident in RAM (`L_pin = 0` provides extreme minimum-RAM execution with **100% bit-exact tier invariance**).
   - `--adaptive` activates an `O(d_max)` (`< 1 us`) online controller powered by a *right-censored MLE* acceptance estimator to adapt draft depth `d*` across Prose, Code, and Math domains.

![BitStream-CPU Unified Architecture](figures/fig1_architecture.png)

---

## 2. Verified Evaluation Results (Apple M1 8 GB Pure-CPU)

All figures below come directly from verified measurements in [`logs/rev_metrics.csv`](logs/rev_metrics.csv) and [`logs/rev_stats_summary.txt`](logs/rev_stats_summary.txt) on an **Apple M1 (8 cores: 4P+4E, 8.00 GiB Unified RAM, macOS)** built strictly in **100% Pure-CPU mode** (`-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF`, `4` compute threads + `1` I/O thread).

### 2.1 End-to-End Comparison Across Model Scales & Memory Regimes

| Model & Regime | Framework / Configuration | Throughput (`tok/s`) | P50 Latency (`ms`) | XNU Phys RAM (`MiB`) | Kernel SSD (`GB/tok`) | WikiText-2 PPL | MMLU (`50` items) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | **BitStream-CPU (`Spec d=4, L_pin=32`)** | **0.909 ± 0.104** *(peak 1.011)* | **935.9** | **4,780.4** *(4,705.8 sweep)* | **2.330** | **9.3904** | - |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | **BitStream-CPU (`Min-RAM L_pin=0`)** | **0.553** | **1,347.1** | **2,678.2** *(-67.8%)* | 5.140 | 9.3904 | - |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | BitStream-CPU (`Verify d=0, L_pin=32`) | 0.594 ± 0.009 | 1,509.2 | 4,780.3 | 4.249 | 9.3904 | - |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | `llama.cpp` Q4_K_M (`mmap`) | 0.0392 | 25,306.2 | 8,310.8 | 8.588 | - | - |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | **BitStream-CPU (`Code d=3, L_pin=28`)** | **3.44** *(4.5×)* | **242.9** | **2,792.9** | **0.534** | **9.2201** | **60.0%** |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | **BitStream-CPU (`Prose d=4, L_pin=28`)** | **2.45 ± 0.06** *(3.2×)* | **272.4** | **2,877.7** | **0.674** | **9.2201** | **60.0%** |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | **BitStream-CPU (`Min-RAM L_pin=0`)** | **0.71** | 911.9 | **1,214.3** *(-71.5%)* | 3.904 | 9.2201 | 60.0% |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | `llama.cpp` Q4_K_M (`Tight-RAM mmap`) | 0.77 | 1,307.0 *(avg)* | 4,275.1 *(Peak RSS)* | - | 8.7186 | 58.0% |
| **Qwen2.5-7B** (`4.36 GiB`, Clean-RAM) | `llama.cpp` Q4_K_M (`mmap` / `DIO`) | 9.53 / 11.79 | 81.7 / 81.6 | 4,260.6 / 4,550.5 | 0.000 | 8.7186 | 58.0% |
| **Qwen2.5-7B** (`4.36 GiB`, Clean-RAM) | `llama.cpp` Q3_K_M / Q2_K (`mmap`) | 7.01 / 12.13 | 715.7 / 82.0 | 1,767.5 / 545.6 | 0.293 / 0.000 | 9.4283 / 11.4916 | 60.0% / 62.0% |
| **Qwen2.5-3B** (`1.96 GiB`, In-RAM) | **BitStream-CPU (`Adapt d*, L_pin=36`)** | 5.42 ± 0.33 *(3-dom mean 6.49)* | 118.6 | **1,304.2** *(min 589.8)* | 0.261 | **14.1681** | **60.0%** |
| **Qwen2.5-3B** (`1.96 GiB`, In-RAM) | `llama.cpp` Q4_K_M (`mmap`) | 25.42 ± 0.45 | 38.5 | 1,911.1 | 0.000 | 13.4767 | 60.0% |
| **Qwen2.5-3B** (`1.96 GiB`, In-RAM) | `llama.cpp` Q3_K_M / Q2_K (`mmap`) | 24.52 / 26.51 | 40.5 / 37.4 | 850.9 / 329.7 | 0.000 | 14.4899 / 20.9772 | 50.0% / 38.0% |

**Key Highlights:**
- **Qwen2.5-14B Over-RAM (`8.37 GiB > 8.00 GiB` RAM):** BitStream-CPU delivers **`23.2×` mean speedup (`25.8×` peak at `1.011 tok/s`)** over `llama.cpp Q4_K_M mmap` (`0.0392 tok/s`), cuts P50 latency by **`27.0×`** (`935.9 ms` vs. `25,306.2 ms`), reduces active-decode XNU physical RAM by **`-42.5%`** (`4,780.4` vs. `8,310.8 MiB`; down to **`-67.8%`** at `L_pin=0`), and cuts kernel-verified disk reads by **`-72.9%`** (`2.330` vs. `8.588 GB/tok`).
- **Qwen2.5-7B Tight-RAM (`4.36 GiB`):** Under realistic desktop memory pressure (`llama.cpp mmap` throttles to `0.77 tok/s`), BitStream-CPU achieves **`3.2×`** on Prose (`2.45 tok/s`) and **`4.5×`** on Code (`3.44 tok/s`), while reducing active physical RAM by **`-32.5%`** (`2,877.7` vs. `4,260.6 MiB`; down to **`-71.5%`** at `L_pin=0`).
- **Self-Speculative Equivalence & 4-Bit Quality:** `BitStream-CPU Spec (d=4)` achieves **100% identical QA accuracy** to `Full-4b (d=0)` across all evaluated 3B and 7B items (`MMLU 60.0%`, `ARC 72.0%`, `GSM8K 20.0%` on 7B), with `Top-1 = 100.0%`, `MeanKL = 5.64e-4`, and `KV-Rollback MaxErr = 0.000e+00`. On WikiText-2 PPL, `BP2+2-K` consistently outperforms both `Q3_K_M` and `Q2_K` on 3B and 7B while staying within `5.8%` of original `Q4_K_M` (note that `BP2+2-K` requantizes weights into nested 4-bit planes rather than reproducing `Q4_K_M` bit-for-bit).
- **Context & Tiering Scalability:** `Qwen2.5-3B` scales cleanly to `n_ctx = 8192` (`1,564.1 MiB` RAM, `+273.2 MiB`), `Qwen2.5-7B` scales to `n_ctx = 4096` (`3,001.5 MiB` RAM, `+198.2 MiB`), and every tested layer-pinning tier (`L_pin = 0 .. L`) yields `128/128` bit-exact tokens (3B/7B) and `32/32` exact tokens (14B).

![Throughput and Physical Memory Comparison](figures/fig4_throughput_memory.png)

### 2.2 Controlled Progressive & Leave-One-Out Ablation (`Qwen2.5-7B`, `L_pin=28/28`)

| Ablation Variant | Shared-LUT | Overlap | Draft `d` | `alpha` | Throughput (`tok/s`) | P50 Latency (`ms`) | Kernel SSD (`GB/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A: BP2+2-K Only (`d=0`) | No | No | 0 | 0.000 | 1.20 | 798.6 | 1.784 |
| B: +Shared-LUT (`d=0`) | Yes | No | 0 | 0.000 | 1.20 | 797.3 | 1.784 |
| C: +Overlap (`d=0`) | Yes | Yes | 0 | 0.000 | 1.59 | 596.6 | 1.784 |
| D: +Fixed Spec (`d=4`) | Yes | Yes | 4 | 0.687 | **2.45** | **273.8** | **0.674** |
| E: +Adaptive `d*` | Yes | Yes | 4 | 0.690 | **2.45** | 275.2 | 0.688 |
| LOO: No Shared-LUT (`d=4`) | No | Yes | 4 | 0.687 | 2.36 | 273.9 | 0.674 |
| LOO: No Overlap (`d=4`) | Yes | No | 4 | 0.687 | 1.48 | 453.9 | 0.674 |

Component breakdown on `Qwen2.5-7B`: **Self-Speculation (`C -> D`)** yields `+54.0%` throughput and `-62.2%` kernel SSD traffic; **Intra-Layer Compute-I/O Overlap** contributes `+66.1%` at `d=4` (`1.48 -> 2.45 tok/s`; disabling overlap drops throughput by `-39.8%` and inflates P95 latency by `+65.9%`); **Shared-LUT reuse** cuts prefill TTFT by `-3.0%` and boosts `d=4` decode throughput by `+3.8%` (`2.36 -> 2.45 tok/s`).

### 2.3 Integration & Numerical Equivalence Verification (`./bin/llama-bitstream-e2e`)
All **6/6 end-to-end integration tests** ([`logs/rev_e2e_6tests.txt`](logs/rev_e2e_6tests.txt)) pass deterministically:
1. **GGUF Split & BP2+2-K Quantization:** `9.53 MiB` -> `3.53 MiB` base + `0.56 MiB` `.bsbase` + `0.56 MiB` `.bsres` (`64 KiB`-aligned, `Full-4b Cos = 0.99588`).
2. **Kernel Batch Invariance & Self-Speculation:** `max|N=1 - N=32| = 0.00e+00`, `256/256` exact match under adaptive mode.
3. **Small-RAM Tiering Invariance (`L_pin=2/4` & `0/4`):** `256/256` bit-exact match against `L_pin=4/4`.
4. **Stochastic Rejection Sampling (`50k` Monte Carlo):** `TVD(p_spec, p_target) = 0.02591`, `alpha_emp = 0.8362` vs. `alpha_theory = 0.8363`.
5. **KV-Rollback & Repeatability:** `Isolated KV-Rollback MaxErr = 0.000e+00`, `4/4` bit-for-bit repeatable.
6. **End-to-End Logit Fidelity vs. FP32:** `Full-4b cosine = 0.99206`, `Top-1 match = YES`.

---

## 3. Architectural Comparison against SOTA Frameworks

This matrix is strictly verified against the primary publications (2023–2026):

| Framework | Year | Target Hardware | Over-RAM NVMe / Flash | Training-Free | 4-Bit Target Precision | Self-Speculative | Shared-LUT Overlap |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **BitStream-CPU (Ours)** | 2026 | **Pure-CPU (ARM64 NEON)** | **Yes *(RAM + F_NOCACHE)*** | **Yes *(Training-free)*** | **Yes *(BP2+2-K 4-bit)*** | **Yes *(Single-Ctx)*** | **Yes *(Zero rebuild)*** |
| `llama.cpp` (`Q4_K_M mmap`) | 2024 | Pure-CPU / GPU | No *(thrashing)* | Yes | Yes | No | No |
| `llama.cpp` (`Q3_K_M / Q2_K`) | 2024 | Pure-CPU / GPU | No | Yes | No *(2–3 bit)* | No | No |
| T-MAC (EuroSys) | 2025 | Pure-CPU (NEON/AVX) | No *(DRAM only)* | Yes | Yes | No | Tile-level *(no overlap)* |
| BitNet / Bitnet.cpp (ACL) | 2024/25 | Pure-CPU (NEON/AVX) | No | No *(QAT ternary)* | No *(1.58-bit)* | No | Ternary LUT *(no overlap)* |
| SSD-LLaMA | 2026 | CUDA GPU + CPU (MoE) | Yes *(MoE experts)* | Yes | Yes *(4-bit MoE)* | No | No |
| Any-Rate | 2026 | GPU (VRAM + MoE NVMe) | Yes *(MoE O_DIRECT)* | Yes / Calib. | Yes *(half-bit BP)* | No | No |
| LLM in a Flash (ACL) | 2024 | CPU (FP32) / Metal + Flash | Yes *(ReLU neurons)* | No *(ReLU FT + pred.)* | FP16/FP32 *(quant. orthog.)* | No | No |
| PowerInfer / PowerInfer-2 | 2024 | GPU/CPU & Mobile CPU/NPU | Yes *(UFS in -2)* | No *(offline sparse)* | No *(sparse)* | No | No |
| SpecExec (NeurIPS) | 2024 | GPU + Host RAM | No *(RAM offload, GPU)* | Yes | Yes | No *(separate GPU draft)* | No |
| Any-Precision LLM (ICML) | 2024 | GPU (CUDA) | No | Seed PTQ *(SqueezeLLM)* | Yes | No | No |
| QSpec (EMNLP) | 2025 | GPU (CUDA) | No | Yes | Yes | Yes *(W4A4/W4A16)* | No |
| PMPD (ICLR) | 2025 | GPU / NPU | No | Yes | No *(precision decay)* | No *(autoregressive)* | No |
| AdaptiveSD | 2026 | Pure-CPU *(0.8B/2B, RAM)* | No *(no offload)* | Yes | Yes | No *(separate draft)* | No |
| LeanStream (MobiCom) | 2026 | Edge GPU + Flash | Yes *(sparse flash)* | No *(SLH predictor)* | No *(sparsity)* | Partial *(sparse refine)* | No |
| FlexGen (ICML) | 2023 | GPU + CPU + Disk | Yes *(GPU batching)* | Yes | Yes | No | No |

---

## 4. When to Use BitStream-CPU

- **Strongly Recommended (Over-RAM & Tight-RAM):** When model weights exceed or crowd available host RAM (e.g., `Qwen2.5-14B` on an 8 GB host, or `Qwen2.5-7B` alongside a browser/IDE) and you need full 4-bit quality without a discrete GPU.
- **Not Needed for Small In-RAM Models:** When a small checkpoint (`<= 3B`) fits comfortably inside free RAM with zero memory pressure, standard in-RAM `llama.cpp` remains faster because all weights stay resident in DRAM with zero SSD I/O.

---

## 5. Usage Guide (Web Studio, CLI, Build, & Reproduction)

### A. Launch the Local Web Chat Studio (ChatGPT-Style UI + Live CPU/RAM/Timing)
The fastest way to explore BitStream-CPU interactively is via the self-contained local Web Studio:

```sh
cd BitStream-CPU
./start_ui.sh          # Default: http://127.0.0.1:8765 (custom port: ./start_ui.sh 9000)
```

Then open **http://127.0.0.1:8765** in your browser. Key capabilities include:
- **Zero-Download Instant Test (`Built-in Synthetic 4L`):** Run the 6-test hardware verification and local pipeline immediately with 0 MB downloaded.
- **Model Presets & Hugging Face Import (*Local Model Manager*):** Download ready presets (`Qwen2.5-14B`, `Qwen2.5-7B`, `Qwen2.5-3B`, `Qwen2.5-0.5B`, `Llama-3.2-3B`) **or enter any Hugging Face Repository ID** (e.g., `Qwen/Qwen2.5-1.5B-Instruct-GGUF`) to browse `.gguf` files, download with automatic HTTP `Range` resume, and convert directly into `BP2+2-K` inside `models/`.
- **Three Execution Profiles:** Balanced (Recommended), Extreme Min-RAM (`L_pin=0`), and No Speculation (`d=0`), plus fine-grained controls (`d`, `d*`, `L_pin`, `Max token`, `CPU threads`, `Temp`).
- **Live A/B Benchmark (`d=4 vs d=0`):** Compare speculative speedup and SSD I/O savings side-by-side on the same prompt directly on your CPU.
- **Real-Time Telemetry & Comparison Drawer:** Live CPU usage, memory composition (Active/Wired/Compressed/Free), Swap, free disk space, per-run execution metrics, and an interactive benchmark comparison view backed by `logs/rev_metrics.csv`.
- **Persistent Chat History:** Local conversations are automatically saved to `ui/chat_history.json`.

### B. CLI Usage (Headless Terminal)

#### 1. Instant Hardware Verification & Kernel Microbenchmark
```sh
cd BitStream-CPU
./bin/llama-bitstream-e2e                           # 6-test end-to-end suite (~2.6 s, no external model)
./bin/llama-bitstream-bench --exp 12 --threads 4    # ARM64 NEON Shared-LUT vs. ggml microbenchmark
```

#### 2. Download & Split Any SwiGLU `.gguf` Checkpoint into `BP2+2-K` (`< 512 MiB` Working Buffer)
Download a SwiGLU `.gguf` file into `models/` (or place an existing `.gguf` file there), then run `llama-bitstream-split`:
```sh
# Example: Qwen2.5-7B-Instruct Q4_K_M (4.36 GiB)
python3 scripts/fast_dl.py \
  "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf" \
  models/Qwen2.5-7B-Instruct-Q4_K_M.gguf 4

./bin/llama-bitstream-split models/Qwen2.5-7B-Instruct-Q4_K_M.gguf models/qwen2.5-7b-bs --lambda 0.15 --iter 6
# Outputs: qwen2.5-7b-bs.gguf, qwen2.5-7b-bs.bsbase (2-bit RAM), qwen2.5-7b-bs.bsres (2-bit NVMe)
# Note: For Qwen2.5-14B, the evaluation script uses --iter 4.
```

#### 3. Run Inference via CLI
```sh
# Example: Qwen2.5-7B (Tight-RAM, pin all 28 layers)
./bin/llama-bitstream-cli \
  --base models/qwen2.5-7b-bs.gguf \
  --bsbase models/qwen2.5-7b-bs.bsbase \
  --bsres models/qwen2.5-7b-bs.bsres \
  --prompt "Explain how cache-bypassing Direct I/O avoids page-cache thrashing on 8 GB systems." \
  --n-predict 128 --draft 4 --adaptive --pin 28 --threads 4 --temp 0.0 --stream

# For Qwen2.5-14B Over-RAM (48 layers), use --pin 32 (Balanced) or --pin 0 (Min-RAM ~2.68 GiB)
```

### C. Build from Source (macOS / Linux Pure-CPU)
Prerequisites: `CMake >= 3.14`, a `C++17` compiler (Apple Clang / GCC), and `Python >= 3.9` (for the Web UI and statistical scripts; the Web UI requires zero third-party `pip` packages). The Shared-LUT kernel is natively accelerated via **ARM64 NEON** (with a portable scalar fallback on non-ARM64 targets; x86-64 AVX2/AVX-512 SIMD kernels are planned future work).
```sh
cd BitStream-CPU
./build.sh --test      # Static Pure-CPU build into ./build & ./bin + run 6-test E2E suite
```

### D. Reproduce Statistics, Publication Figures, & Full Benchmark Suites
```sh
cd BitStream-CPU
python3 scripts/analyze_stats.py          # Recompute Mean, SD, 95% CI, Welch/paired t-tests, Cohen's d
python3 scripts/build_figures_ia.py       # Regenerate all 7 300-DPI figures in figures/ (requires matplotlib & numpy)

# Full benchmark suites (automatically download & split Hugging Face checkpoints into models/):
bash scripts/run_exp_3b.sh                # Qwen2.5-3B (PPL, QA, sweeps, Q2_K/Q3_K_M)
bash scripts/run_exp_7b.sh                # Qwen2.5-7B (A-E & LOO ablations, QA, sweeps)
bash scripts/run_exp_14b_turbo.sh         # Qwen2.5-14B Over-RAM (3-domain, pin sweep, orig mmap)
```

---

## 6. Directory Structure

```text
BitStream-CPU/
├── CMakeLists.txt             # Standalone static Pure-CPU CMake project (CMake >= 3.14)
├── build.sh                   # Automated Pure-CPU build & 6-test runner into ./build and ./bin
├── start_ui.sh                # One-command Web Chat Studio launcher (http://127.0.0.1:8765)
├── README.md                  # This documentation
├── LICENSE                    # MIT License (Copyright (c) 2026 Tanwir)
├── env_metadata.txt           # Reference hardware/OS/compiler snapshot (Apple M1 / macOS)
├── ui/                        # ChatGPT-style Web Studio (zero external dependencies)
│   ├── server.py              # Python 3 stdlib server (127.0.0.1, CSP, CSRF, resumable DL, HF search)
│   ├── chat_history.json      # Local persistent chat log (created automatically on first use)
│   └── static/                # Pure vanilla HTML/CSS/JS frontend (no external CDN)
├── models/                    # Local BP2+2-K model directory (empty by default; populated via UI/CLI)
├── bin/                       # 6 statically linked Pure-CPU binaries (zero external .dylib deps)
│   ├── llama-bitstream-cli    # Single-prompt / token-streaming CLI inference
│   ├── llama-bitstream-split  # Streaming GGUF -> BP2+2-K splitter (< 512 MiB working buffer)
│   ├── llama-bitstream-eval   # Full evaluator (ablations, PPL, QA, draft/ctx/pin sweeps)
│   ├── llama-bitstream-qbench # Real-weight quantization sensitivity benchmark
│   ├── llama-bitstream-e2e    # 6-test integration suite & 50k Monte Carlo TVD verifier
│   └── llama-bitstream-bench  # ARM64 NEON Shared-LUT vs. ggml kernel microbenchmark
├── src/                       # BitStream-CPU C++17 source code (19 files)
├── engine/                    # Minimal pure-CPU ggml-cpu + libllama core (with ffn_hook)
├── scripts/                   # Statistical analysis, figure builder, resumable DL, QA fetcher, & suites
├── benchmarks/                # wiki.test.raw (WikiText-2) + qa_suite.tsv / qa_suite_7b.tsv
├── logs/                      # 26 files: rev_metrics.csv, rev_stats_summary.txt, & 24 raw .txt logs
└── figures/                   # 7 publication-grade 300-DPI figures (fig1_architecture..fig7_pareto_ssd_io)
```

---

## 7. Security & Self-Contained Isolation

- **Loopback-Only Binding:** The Web Studio binds strictly to `127.0.0.1` (never exposed to `0.0.0.0`).
- **Web Hardening:** Enforces strict `Content-Security-Policy` (no `unsafe-inline` or `unsafe-eval`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `HttpOnly; SameSite=Strict` session cookies, `X-CSRF-Token` validation on all `POST` endpoints, request rate limiting, strict binary and Hugging Face `HTTPS` host allow-lists, repository/filename input sanitization, and `innerHTML`-free DOM rendering.
- **Zero External Dependencies:** All binaries in `bin/` are statically linked against standard OS libraries only, and the Web UI relies exclusively on the Python 3 standard library plus vanilla HTML/CSS/JS.

---

## 8. Experimental Artifacts & Reproducibility

All measured logs and publication figures are included directly in this repository for independent verification:
- [`logs/rev_metrics.csv`](logs/rev_metrics.csv) — complete raw metrics table (`176` measurement rows across 3B, 7B, and 14B on Apple M1 8 GB Pure-CPU).
- [`logs/rev_stats_summary.txt`](logs/rev_stats_summary.txt) — multi-repeat statistical summary (`Mean`, `SD`, `Median`, `Min/Max`, `95% CI`, `Welch/paired t-tests`, `Cohen's d`) generated by [`scripts/analyze_stats.py`](scripts/analyze_stats.py).
- [`logs/rev_e2e_6tests.txt`](logs/rev_e2e_6tests.txt) — deterministic `6/6` integration test and `50k`-draw Monte Carlo TVD verification output.
- [`figures/`](figures/) — 7 publication-grade 300-DPI figures (`fig1_architecture.png` through `fig7_pareto_ssd_io.png`) regenerated directly from `logs/` via [`scripts/build_figures_ia.py`](scripts/build_figures_ia.py).
- [`env_metadata.txt`](env_metadata.txt) — reference hardware, OS, and compiler environment snapshot.

---

## 9. License & Developer

- **Developer:** Tanwir
- **License:** Distributed under the [MIT License](LICENSE) (`Copyright (c) 2026 Tanwir`).
- **Third-Party Attribution:** Built atop upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) and `ggml` components, licensed under the MIT License.

