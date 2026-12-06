# BitStream-CPU

**Self-Speculative Bit-Plane Streaming with Shared-LUT Compute-I/O Overlap for Large-Model Pure-CPU Inference under Tight RAM**

BitStream-CPU adalah framework inferensi **100% Pure-CPU (ARM64 NEON, tanpa GPU dan tanpa training ulang)** untuk menjalankan Large Language Model (LLM) berarsitektur SwiGLU berukuran besar (7B–14B+) pada perangkat CPU dengan kapasitas RAM terbatas (seperti laptop RAM 8 GB) tanpa mengalami *OS page-cache thrashing*.

Seluruh folder `BitStream-CPU/` ini **100% mandiri (self-contained)**: mencakup engine minimal pure-CPU `ggml` + `libllama` (`engine/`), seluruh source code C++17 (`src/`), 6 binary statis siap pakai (`bin/`), antarmuka web lokal ala ChatGPT + monitor telemetri real-time (`ui/` & `start_ui.sh`), direktori penyimpanan model lokal (`models/`, diisi melalui Web UI atau CLI), dataset evaluasi (`benchmarks/`), skrip reproduksi (`scripts/`), 26 berkas log & metrik eksperimen terverifikasi (`logs/`), serta 7 figur publikasi 300-DPI (`figures/`). **Tidak memerlukan file atau jalur di luar folder `BitStream-CPU/`.**

---

## Daftar Isi
1. [Deskripsi Framework & Arsitektur](#1-deskripsi-framework--arsitektur)
2. [Hasil Evaluasi Terverifikasi (Apple M1 8 GB Pure-CPU)](#2-hasil-evaluasi-terverifikasi-apple-m1-8-gb-pure-cpu)
3. [Perbandingan Arsitektur terhadap Framework SOTA](#3-perbandingan-arsitektur-terhadap-framework-sota)
4. [Kapan Menggunakan BitStream-CPU](#4-kapan-menggunakan-bitstream-cpu)
5. [Cara Menggunakan](#5-cara-menggunakan)
6. [Struktur Direktori](#6-struktur-direktori)
7. [Keamanan & Isolasi Mandiri](#7-keamanan--isolasi-mandiri)
8. [Artefak Eksperimen & Reproduksi](#8-artefak-eksperimen--reproduksi)

---

## 1. Deskripsi Framework & Arsitektur

BitStream-CPU **bukan model LLM baru**, melainkan **framework runtime inferensi Pure-CPU** yang dapat langsung memproses model pretrained SwiGLU GGUF standar (seperti keluarga `Qwen2.5`, `Llama-3`, maupun `Mistral`) tanpa melatih ulang bobot atau memerlukan prediktor sparsity offline.

Pada inferensi standar (`llama.cpp` dengan `mmap`), ketika ukuran bobot model melebihi RAM fisik yang tersedia, sistem operasi terus-menerus membuang dan membaca ulang halaman memori (*page-cache thrashing*), sehingga kecepatan runtuh hingga `0.0392 tok/s` (`25.3 detik` median/token pada `Qwen2.5-14B` di RAM 8 GB). BitStream-CPU mengatasi hambatan ini melalui **4 mekanisme inti**:

1. **Nested Bit-Plane Splitting (`BP2+2-K`, `5.00 bpw` = `2.50b Base + 2.50b Residual`)**
   - `llama-bitstream-split` memproses file `.gguf` secara streaming satu tensor per langkah di dalam buffer kerja terbatas `< 512 MiB` (tanpa memuat seluruh bobot model ke RAM) dan memecah bobot FFN (`gate`, `up`, `down`) menjadi:
     - **`.gguf` (base stripped):** layer non-FFN (Embedding, Attention Q/K/V/O, RMSNorm, LM Head) dengan metadata `bitstream.ffn_external = true`.
     - **`.bsbase` (RAM, 2-bit MSB, `2.50 bpw`):** bit-plane dasar berpresisi 2-bit yang ringkas di RAM untuk fase *drafting*.
     - **`.bsres` (NVMe SSD, 2-bit LSB, `2.50 bpw`, `64 KiB` aligned, format `BSK1`):** bit-plane residual 2-bit yang di-stream via Direct I/O (`F_NOCACHE` di macOS / `O_DIRECT` di Linux) agar melewati *OS page cache*.
2. **Single-Context Self-Speculative Decoding (`BS_MODE_DRAFT` -> `BS_MODE_VERIFY`)**
   - Menggunakan **1 `llama_context` & 1 KV cache bersama** (`0` RAM tambahan untuk model draft terpisah).
   - **Fase Draft:** menebak `d` kandidat token sepenuhnya dari `.bsbase` di RAM (**0 byte bacaan SSD** saat `L_pin = L`).
   - **Fase Verify:** memverifikasi `N = d + 1` token sekaligus dalam **1 kali pembacaan `.bsres`** dari NVMe, lalu menjalankan *rejection sampling* (greedy maupun stokastik) dan *exact KV-rollback* (`MaxErr = 0.000e+00`), sehingga distribusi output secara matematis setara dengan model target 4-bit `BP2+2-K` penuh.
3. **Shared-LUT ARM64 NEON Compute-I/O Overlap**
   - Tabel lookup aktivasi INT8 `L(A)` (`g = 4`, `16` nilai parsial) dibangun **sekali** per layer FFN.
   - Saat compute thread CPU menghitung GEMM `.bsbase` memakai `L(A)` (`vqtbl1q_s8` + `vmlal_s16`), thread I/O asinkron melakukan *prefetch* `.bsres` ke *ping-pong double buffer* melalui Direct I/O. Begitu data tiba, CPU langsung memakai ulang `L(A)` yang sama untuk menambahkan kontribusi `.bsres` secara in-place tanpa membangun ulang tabel lookup.
4. **Static Layer-Pinned Tiering (`0 <= L_pin <= L`) & Online Adaptive Controller (`d*`)**
   - Parameter `--pin L_pin` mengontrol secara deterministik berapa banyak layer `.bsbase` yang ditahan di RAM (`L_pin = 0` untuk mode hemat RAM ekstrem dengan invariansi tier `100%` bit-exact).
   - Flag `--adaptive` menjalankan pengendali `O(d_max)` (`< 1 us`) berbasis *right-censored MLE* untuk menyesuaikan kedalaman spekulasi `d*` secara online terhadap profil domain teks (Prosa, Kode, Matematika).

![Arsitektur BitStream-CPU](figures/fig1_architecture.png)

---

## 2. Hasil Evaluasi Terverifikasi (Apple M1 8 GB Pure-CPU)

Seluruh angka di bawah ini merupakan hasil pengukuran nyata dari [`logs/rev_metrics.csv`](logs/rev_metrics.csv) dan [`logs/rev_stats_summary.txt`](logs/rev_stats_summary.txt) pada **Apple M1 (8 Core: 4P+4E, 8.00 GiB Unified RAM, macOS)** dengan kompilasi **100% Pure-CPU** (`-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF`, `4` compute threads + `1` I/O thread).

### 2.1 Perbandingan End-to-End per Skenario Model & RAM

| Model & Regime | Framework / Konfigurasi | Throughput (`tok/s`) | Latensi P50 (`ms`) | RAM Fisik XNU (`MiB`) | Kernel SSD (`GB/tok`) | WikiText-2 PPL | MMLU (`50` item) |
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

**Sorotan Utama:**
- **Qwen2.5-14B Over-RAM (`8.37 GiB > 8.00 GiB` RAM):** BitStream-CPU unggul **`23.2×` rata-rata (`25.8×` puncak `1.011 tok/s`)** terhadap `llama.cpp Q4_K_M mmap` (`0.0392 tok/s`), memangkas latensi P50 **`27.0×`** (`935.9 ms` vs `25,306.2 ms`), menurunkan RAM fisik XNU saat decode aktif **`-42.5%`** (`4,780.4` vs `8,310.8 MiB`; hingga **`-67.8%`** pada `L_pin=0`), dan mengurangi bacaan disk kernel XNU **`-72.9%`** (`2.330` vs `8.588 GB/tok`).
- **Qwen2.5-7B Tight-RAM (`4.36 GiB`):** di bawah tekanan memori desktop realistis (`llama.cpp mmap` melambat ke `0.77 tok/s`), BitStream-CPU mencapai **`3.2×`** pada Prosa (`2.45 tok/s`) dan **`4.5×`** pada Kode (`3.44 tok/s`), sambil memotong RAM fisik aktif **`-32.5%`** (`2,877.7` vs `4,260.6 MiB`; hingga **`-71.5%`** pada `L_pin=0`).
- **Ekuivalensi Self-Speculative & Kualitas 4-bit:** `BitStream-CPU Spec (d=4)` menghasilkan skor yang **100% identik** dengan `Full-4b (d=0)` pada seluruh item QA 3B dan 7B (`MMLU 60.0%`, `ARC 72.0%`, `GSM8K 20.0%` pada 7B), dengan `Top-1 = 100.0%`, `MeanKL = 5.64e-4`, dan `KV-Rollback MaxErr = 0.000e+00`. Pada WikiText-2 PPL, `BP2+2-K` konsisten mengalahkan `Q3_K_M` dan `Q2_K` di 3B maupun 7B serta berada dalam `5.8%` dari `Q4_K_M` asli (karena `BP2+2-K` melakukan rekuantisasi 4-bit bertingkat, bukan bit-identik dengan `Q4_K_M`).
- **Skalabilitas Konteks & Tiering:** `Qwen2.5-3B` stabil hingga `n_ctx = 8192` (`1,564.1 MiB` RAM, `+273.2 MiB`), `Qwen2.5-7B` stabil hingga `n_ctx = 4096` (`3,001.5 MiB` RAM, `+198.2 MiB`), dan seluruh tingkat *layer pinning* (`L_pin = 0 .. L`) menghasilkan `128/128` token bit-exact (3B/7B) dan `32/32` exact (14B).

![Perbandingan Throughput dan Memori](figures/fig4_throughput_memory.png)

### 2.2 Uji Ablasi Terkontrol & Leave-One-Out (`Qwen2.5-7B`, `L_pin=28/28`)

| Varian Ablasi | Shared-LUT | Overlap | Draft `d` | `alpha` | Throughput (`tok/s`) | Latensi P50 (`ms`) | Kernel SSD (`GB/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A: BP2+2-K Only (`d=0`) | Tidak | Tidak | 0 | 0.000 | 1.20 | 798.6 | 1.784 |
| B: +Shared-LUT (`d=0`) | Ya | Tidak | 0 | 0.000 | 1.20 | 797.3 | 1.784 |
| C: +Overlap (`d=0`) | Ya | Ya | 0 | 0.000 | 1.59 | 596.6 | 1.784 |
| D: +Fixed Spec (`d=4`) | Ya | Ya | 4 | 0.687 | **2.45** | **273.8** | **0.674** |
| E: +Adaptive `d*` | Ya | Ya | 4 | 0.690 | **2.45** | 275.2 | 0.688 |
| LOO: No Shared-LUT (`d=4`) | Tidak | Ya | 4 | 0.687 | 2.36 | 273.9 | 0.674 |
| LOO: No Overlap (`d=4`) | Ya | Tidak | 4 | 0.687 | 1.48 | 453.9 | 0.674 |

Kontribusi utama pada `Qwen2.5-7B`: **Self-Speculation (`C -> D`)** menyumbang `+54.0%` throughput dan memotong `Kernel SSD` sebesar `-62.2%`; **Intra-Layer Compute-I/O Overlap** menyumbang `+66.1%` pada `d=4` (`1.48 -> 2.45 tok/s`; menonaktifkan overlap menurunkan throughput `-39.8%` dan menaikkan P95 `+65.9%`); **Shared-LUT** menurunkan TTFT prefill `-3.0%` dan meningkatkan decode `d=4` sebesar `+3.8%` (`2.36 -> 2.45 tok/s`).

### 2.3 Verifikasi Integrasi & Ekuivalensi Numerik (`./bin/llama-bitstream-e2e`)
Seluruh **6/6 pengujian integrasi** ([`logs/rev_e2e_6tests.txt`](logs/rev_e2e_6tests.txt)) lulus secara deterministik:
1. **GGUF Split & BP2+2-K Quantization:** `9.53 MiB` -> `3.53 MiB` base + `0.56 MiB` `.bsbase` + `0.56 MiB` `.bsres` (`64 KiB` aligned, `Full-4b Cos = 0.99588`).
2. **Kernel Batch Invariance & Self-Spec:** `max|N=1 - N=32| = 0.00e+00`, `256/256` exact match pada mode adaptif.
3. **Small-RAM Tiering Invariance (`L_pin=2/4` & `0/4`):** `256/256` bit-exact match terhadap `L_pin=4/4`.
4. **Stochastic Rejection Sampling (`50k` Monte Carlo):** `TVD(p_spec, p_target) = 0.02591`, `alpha_emp = 0.8362` vs `alpha_theory = 0.8363`.
5. **KV-Rollback & Repeatability:** `Isolated KV-Rollback MaxErr = 0.000e+00`, `4/4` bit-for-bit repeatable.
6. **End-to-End Logit Fidelity vs FP32:** `Full-4b cosine = 0.99206`, `Top-1 match = YES`.

---

## 3. Perbandingan Arsitektur terhadap Framework SOTA

Matriks di bawah diselaraskan secara ketat terhadap publikasi asli (2023–2026):

| Framework | Tahun | Hardware Target | Over-RAM NVMe / Flash | Tanpa Retraining | Presisi Target 4-bit | Self-Speculative | Shared-LUT Overlap |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **BitStream-CPU (Ours)** | 2026 | **Pure-CPU (ARM64 NEON)** | **Ya *(RAM + F_NOCACHE)*** | **Ya *(Training-free)*** | **Ya *(BP2+2-K 4-bit)*** | **Ya *(Single-Ctx)*** | **Ya *(Zero rebuild)*** |
| `llama.cpp` (`Q4_K_M mmap`) | 2024 | Pure-CPU / GPU | Tidak *(thrashing)* | Ya | Ya | Tidak | Tidak |
| `llama.cpp` (`Q3_K_M / Q2_K`) | 2024 | Pure-CPU / GPU | Tidak | Ya | Tidak *(2–3 bit)* | Tidak | Tidak |
| T-MAC (EuroSys) | 2025 | Pure-CPU (NEON/AVX) | Tidak *(DRAM only)* | Ya | Ya | Tidak | Tile-level *(tanpa overlap)* |
| BitNet / Bitnet.cpp (ACL) | 2024/25 | Pure-CPU (NEON/AVX) | Tidak | Tidak *(QAT ternary)* | Tidak *(1.58-bit)* | Tidak | Ternary LUT *(tanpa overlap)* |
| SSD-LLaMA | 2026 | CUDA GPU + CPU (MoE) | Ya *(MoE experts)* | Ya | Ya *(4-bit MoE)* | Tidak | Tidak |
| Any-Rate | 2026 | GPU (VRAM + MoE NVMe) | Ya *(MoE O_DIRECT)* | Ya / Kalib. | Ya *(half-bit BP)* | Tidak | Tidak |
| LLM in a Flash (ACL) | 2024 | CPU (FP32) / Metal + Flash | Ya *(ReLU neurons)* | Tidak *(ReLU FT + pred.)* | FP16/FP32 *(quant. ortog.)* | Tidak | Tidak |
| PowerInfer / PowerInfer-2 | 2024 | GPU/CPU & Mobile CPU/NPU | Ya *(UFS pada -2)* | Tidak *(offline sparse)* | Tidak *(sparse)* | Tidak | Tidak |
| SpecExec (NeurIPS) | 2024 | GPU + Host RAM | Tidak *(RAM offload, GPU)* | Ya | Ya | Tidak *(draft GPU terpisah)* | Tidak |
| Any-Precision LLM (ICML) | 2024 | GPU (CUDA) | Tidak | Seed PTQ *(SqueezeLLM)* | Ya | Tidak | Tidak |
| QSpec (EMNLP) | 2025 | GPU (CUDA) | Tidak | Ya | Ya | Ya *(W4A4/W4A16)* | Tidak |
| PMPD (ICLR) | 2025 | GPU / NPU | Tidak | Ya | Tidak *(decay presisi)* | Tidak *(autoregresif)* | Tidak |
| AdaptiveSD | 2026 | Pure-CPU *(0.8B/2B, RAM)* | Tidak *(tanpa offload)* | Ya | Ya | Tidak *(draft terpisah)* | Tidak |
| LeanStream (MobiCom) | 2026 | Edge GPU + Flash | Ya *(sparse flash)* | Tidak *(prediktor SLH)* | Tidak *(sparsity)* | Parsial *(sparse refine)* | Tidak |
| FlexGen (ICML) | 2023 | GPU + CPU + Disk | Ya *(GPU batching)* | Ya | Ya | Tidak | Tidak |

---

## 4. Kapan Menggunakan BitStream-CPU

- **Sangat Disarankan (Over-RAM & Tight-RAM):** saat ukuran model melebihi atau mendekati RAM bebas (misalnya `Qwen2.5-14B` di RAM 8 GB, atau `Qwen2.5-7B` saat laptop juga membuka browser/IDE) dan Anda menginginkan kualitas 4-bit penuh tanpa GPU.
- **Tidak Perlu Streaming (In-RAM Kecil):** jika model kecil (`<= 3B`) muat sepenuhnya di RAM kosong dan tidak ada tekanan memori, `llama.cpp` in-RAM standar tetap lebih cepat karena seluruh bobot sudah berada di RAM tanpa I/O SSD.

---

## 5. Cara Menggunakan

### A. Menjalankan Antarmuka Web Chat (Ala ChatGPT + Live CPU/RAM/Waktu)
Cara tercepat untuk mencoba BitStream-CPU adalah melalui Web Studio lokal:

```sh
cd BitStream-CPU
./start_ui.sh          # Default: http://127.0.0.1:8765 (opsional port: ./start_ui.sh 9000)
```

Lalu buka **http://127.0.0.1:8765** di browser Anda. Fitur yang tersedia:
- **Uji Instan 0 MB (`Built-in Synthetic 4L`):** langsung dapat dijalankan tanpa mengunduh model untuk memverifikasi 6 pengujian hardware & alur kerja lokal.
- **Katalog Preset & *Tambah dari Hugging Face* (`Kelola model lokal`):** pilih preset siap unduh (`Qwen2.5-14B`, `Qwen2.5-7B`, `Qwen2.5-3B`, `Qwen2.5-0.5B`, `Llama-3.2-3B`) **atau masukkan ID repositori Hugging Face** (mis. `Qwen/Qwen2.5-1.5B-Instruct-GGUF`) untuk mencari file `.gguf`, mengunduhnya secara *resumable* (HTTP `Range`), dan otomatis mengonversinya ke format `BP2+2-K` ke dalam `models/`.
- **3 Profil RAM:** `Seimbang (Disarankan)`, `Hemat RAM Ekstrem (L_pin=0)`, dan `Tanpa Spekulasi (d=0)` + kontrol parameter lanjutan (`d`, `d*`, `L_pin`, `Max token`, `CPU thread`, `Temp`).
- **Uji Banding Live (`Uji d=4 vs d=0`):** mengukur langsung speedup & penghematan SSD I/O pada prompt yang sama di CPU Anda.
- **Monitor Real-Time & Perbandingan:** menampilkan grafik live CPU %, komposisi RAM (Active/Wired/Compressed/Tersedia), Swap, ruang disk, telemetri eksekusi terakhir, dan tab Perbandingan dari `logs/rev_metrics.csv`.
- **Riwayat Chat Permanen:** percakapan otomatis tersimpan secara lokal di `ui/chat_history.json`.

### B. Penggunaan CLI (Terminal Tanpa Browser)

#### 1. Verifikasi Hardware Instan & Microbenchmark Kernel
```sh
cd BitStream-CPU
./bin/llama-bitstream-e2e                           # 6-test end-to-end (~2.6 detik, tanpa model eksternal)
./bin/llama-bitstream-bench --exp 12 --threads 4    # ARM64 NEON Shared-LUT vs ggml
```

#### 2. Unduh & Split File `.gguf` SwiGLU ke Format `BP2+2-K` (Buffer Kerja `< 512 MiB`)
Unduh model `.gguf` SwiGLU ke `models/` (atau gunakan file `.gguf` lokal Anda), lalu jalankan `llama-bitstream-split`:
```sh
# Contoh: Qwen2.5-7B-Instruct Q4_K_M (4.36 GiB)
python3 scripts/fast_dl.py \
  "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf" \
  models/Qwen2.5-7B-Instruct-Q4_K_M.gguf 4

./bin/llama-bitstream-split models/Qwen2.5-7B-Instruct-Q4_K_M.gguf models/qwen2.5-7b-bs --lambda 0.15 --iter 6
# Menghasilkan: qwen2.5-7b-bs.gguf, qwen2.5-7b-bs.bsbase (RAM 2b), qwen2.5-7b-bs.bsres (NVMe 2b)
# Catatan: untuk Qwen2.5-14B, skrip eksperimen memakai --iter 4.
```

#### 3. Inferensi / Chat Langsung via CLI
```sh
# Contoh Qwen2.5-7B (Tight-RAM, pin semua 28 layer)
./bin/llama-bitstream-cli \
  --base models/qwen2.5-7b-bs.gguf \
  --bsbase models/qwen2.5-7b-bs.bsbase \
  --bsres models/qwen2.5-7b-bs.bsres \
  --prompt "Explain how cache-bypassing Direct I/O avoids page-cache thrashing on 8 GB systems." \
  --n-predict 128 --draft 4 --adaptive --pin 28 --threads 4 --temp 0.0 --stream

# Untuk Qwen2.5-14B Over-RAM (48 layer), gunakan --pin 32 (Seimbang) atau --pin 0 (Min-RAM ~2.68 GiB)
```

### C. Build Ulang dari Source Code (macOS / Linux Pure-CPU)
Prasyarat: `CMake >= 3.14`, compiler `C++17` (Apple Clang / GCC), dan `Python >= 3.9` (untuk Web UI & skrip statistik; Web UI tanpa paket `pip` eksternal). Kernel Shared-LUT diakselerasi secara native dengan **ARM64 NEON** (dengan fallback skalar pada arsitektur non-ARM64; dukungan SIMD x86-64 AVX2/AVX-512 merupakan pengembangan lanjutan).
```sh
cd BitStream-CPU
./build.sh --test      # Kompilasi statis Pure-CPU ke ./build & ./bin + jalankan 6-test E2E
```

### D. Reproduksi Statistik, Figur, & Suite Benchmark Lengkap
```sh
cd BitStream-CPU
python3 scripts/analyze_stats.py          # Hitung ulang Mean, SD, CI95, Welch/paired t-test, Cohen's d
python3 scripts/build_figures_ia.py       # Buat ulang 7 figur publikasi 300-DPI ke figures/ (butuh matplotlib & numpy)

# Suite eksperimen lengkap (otomatis mengunduh & men-split model Hugging Face ke models/):
bash scripts/run_exp_3b.sh                # Qwen2.5-3B (PPL, QA, sweeps, Q2_K/Q3_K_M)
bash scripts/run_exp_7b.sh                # Qwen2.5-7B (ablasi A-E & LOO, QA, sweeps)
bash scripts/run_exp_14b_turbo.sh         # Qwen2.5-14B Over-RAM (3-domain, pin sweep, orig mmap)
```

---

## 6. Struktur Direktori

```text
BitStream-CPU/
├── CMakeLists.txt             # Proyek CMake statis Pure-CPU mandiri (CMake >= 3.14)
├── build.sh                   # Build & uji 6-test otomatis ke ./build dan ./bin
├── start_ui.sh                # Launcher 1 perintah Web Chat Studio (http://127.0.0.1:8765)
├── README.md                  # Dokumentasi ini
├── env_metadata.txt           # Snapshot hardware/compiler referensi (Apple M1 / macOS)
├── ui/                        # Web Chat Studio ala ChatGPT (zero external dependencies)
│   ├── server.py              # Server Python 3 stdlib (127.0.0.1, CSP, CSRF, resumable DL, HF search)
│   ├── chat_history.json      # Penyimpanan riwayat chat lokal (terbuat otomatis saat dipakai)
│   └── static/                # Frontend pure vanilla HTML/CSS/JS (tanpa CDN)
├── models/                    # Direktori lokal model BP2+2-K (kosong secara default; diisi via UI/CLI)
├── bin/                       # 6 binary statis Pure-CPU siap pakai (tanpa .dylib eksternal)
│   ├── llama-bitstream-cli    # CLI inferensi prompt tunggal / streaming token
│   ├── llama-bitstream-split  # Splitter GGUF -> BP2+2-K (buffer kerja < 512 MiB)
│   ├── llama-bitstream-eval   # Evaluator lengkap (ablasi, PPL, QA, draft/ctx/pin sweep)
│   ├── llama-bitstream-qbench # Benchmark sensitivitas kuantisasi pada bobot pretrained nyata
│   ├── llama-bitstream-e2e    # Suite integrasi 6-test & Monte Carlo TVD
│   └── llama-bitstream-bench  # Microbenchmark kernel ARM64 NEON Shared-LUT vs ggml
├── src/                       # Source code C++17 BitStream-CPU (19 file)
├── engine/                    # Engine minimal pure-CPU ggml-cpu + libllama (dengan ffn_hook)
├── scripts/                   # Skrip analisis, figur, unduh resumable, QA fetcher, & suite eksperimen
├── benchmarks/                # wiki.test.raw (WikiText-2) + qa_suite.tsv / qa_suite_7b.tsv
├── logs/                      # 26 file: rev_metrics.csv, rev_stats_summary.txt, & 24 log mentah .txt
└── figures/                   # 7 figur publikasi 300-DPI (fig1_architecture..fig7_pareto_ssd_io)
```

---

## 7. Keamanan & Isolasi Mandiri

- **Loopback Lokal Only:** Web Studio hanya mengikat alamat `127.0.0.1` (tidak pernah diekspos ke jaringan publik `0.0.0.0`).
- **Hardening Web:** menerapkan header ketat `Content-Security-Policy` (tanpa `unsafe-inline`/`unsafe-eval`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, cookie sesi `HttpOnly; SameSite=Strict`, proteksi `X-CSRF-Token` pada seluruh `POST`, *rate limiting*, *allow-list* binary & domain unduhan Hugging Face (`HTTPS` only), validasi ketat ID repositori/nama berkas, serta konstruksi DOM bebas `innerHTML`.
- **Zero External Dependencies:** binary di `bin/` terhubung statis (hanya library sistem OS standar) dan UI hanya memakai Python 3 stdlib + vanilla HTML/CSS/JS.

---

## 8. Artefak Eksperimen & Reproduksi

Seluruh data pengukuran dan figur publikasi tersedia langsung di dalam repositori ini untuk audit independen:
- [`logs/rev_metrics.csv`](logs/rev_metrics.csv) — dataset metrik mentah lengkap (`176` baris pengukuran 3B, 7B, dan 14B pada Apple M1 8 GB Pure-CPU).
- [`logs/rev_stats_summary.txt`](logs/rev_stats_summary.txt) — rekap statistik multi-repeat (`Mean`, `SD`, `Median`, `Min/Max`, `95% CI`, `Welch/paired t-test`, `Cohen's d`) hasil [`scripts/analyze_stats.py`](scripts/analyze_stats.py).
- [`logs/rev_e2e_6tests.txt`](logs/rev_e2e_6tests.txt) — bukti lulus `6/6` pengujian integrasi dan verifikasi Monte Carlo `50k` TVD.
- [`figures/`](figures/) — 7 figur publikasi 300-DPI (`fig1_architecture.png` hingga `fig7_pareto_ssd_io.png`) yang seluruhnya diregenerasi dari `logs/` melalui [`scripts/build_figures_ia.py`](scripts/build_figures_ia.py).
- [`env_metadata.txt`](env_metadata.txt) — spesifikasi perangkat keras, OS, dan compiler referensi.
