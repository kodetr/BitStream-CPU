# BitStream-CPU

**Self-Speculative Bit-Plane Streaming with Shared-LUT Compute-I/O Overlap for Large-Model Pure-CPU Inference under Tight RAM**

BitStream-CPU adalah framework inferensi **100% Pure-CPU (tanpa GPU dan tanpa training ulang)** untuk menjalankan Large Language Model (LLM) berarsitektur SwiGLU berukuran besar (7B-14B+) pada perangkat CPU dengan kapasitas RAM terbatas (seperti laptop RAM 8 GB) tanpa mengalami *OS page-cache thrashing*.

Seluruh folder `BitStream-CPU/` ini **100% mandiri (self-contained)**: mencakup engine minimal pure-CPU `ggml` + `libllama` (`engine/`), seluruh source code C++17 (`src/`), 6 binary statis siap pakai (`bin/`), antarmuka web ChatGPT lokal + monitor telemetri real-time (`ui/` & `start_ui.sh`), model lokal siap chat (`models/`), dataset evaluasi (`benchmarks/`), skrip reproduksi (`scripts/`), log eksperimen terverifikasi (`logs/`), 7 figur publikasi 300-DPI (`figures/`), dan naskah lengkap (`paper/`). **Tidak memerlukan file atau jalur di luar folder `BitStream-CPU/`.**

---

## Daftar Isi
1. [Deskripsi Framework & Arsitektur](#1-deskripsi-framework--arsitektur)
2. [Hasil Evaluasi Terverifikasi (Apple M1 8 GB Pure-CPU)](#2-hasil-evaluasi-terverifikasi-apple-m1-8-gb-pure-cpu)
3. [Perbandingan Arsitektur terhadap Framework SOTA](#3-perbandingan-arsitektur-terhadap-framework-sota)
4. [Kapan Menggunakan BitStream-CPU](#4-kapan-menggunakan-bitstream-cpu)
5. [Cara Menggunakan (Web Chat UI, CLI, Build, & Reproduksi)](#5-cara-menggunakan)
6. [Struktur Direktori](#6-struktur-direktori)
7. [Keamanan & Isolasi Mandiri](#7-keamanan--isolasi-mandiri)
8. [Dokumen Publikasi & Artefak](#8-dokumen-publikasi--artefak)

---

## 1. Deskripsi Framework & Arsitektur

BitStream-CPU **bukan model LLM baru**, melainkan **mesin/framework runtime inferensi CPU** yang dapat langsung memproses model pretrained SwiGLU GGUF standar (seperti Qwen2.5, Llama-3, Mistral, maupun model fine-tuned seperti `SasakLLM-1.5B-Instruct-v7`) tanpa melatih ulang bobot.

Pada inferensi standar (`llama.cpp` dengan `mmap`), ketika ukuran bobot model melebihi RAM fisik yang tersedia, sistem operasi terus-menerus membuang dan membaca ulang halaman memori (*page-cache thrashing*), sehingga kecepatan runtuh hingga ~`0.04 tok/s` (`>25 detik/token` pada model 14B di RAM 8 GB). BitStream-CPU mengatasi masalah ini melalui **4 mekanisme inti**:

1. **Nested Bit-Plane Splitting (`BP2+2-K`, `5.0 bpw` = `2.5b Base + 2.5b Residual`)**
   - `llama-bitstream-split` memproses file `.gguf` secara streaming satu tensor per langkah (`<515 MiB` peak RAM) dan memecah bobot FFN (`gate`, `up`, `down`) menjadi:
     - **`.gguf` (base stripped):** layer non-FFN (Embedding, Attention Q/K/V/O, RMSNorm, LM Head).
     - **`.bsbase` (RAM, 2-bit MSB):** bit-plane dasar berpresisi 2-bit yang sangat ringan di RAM untuk *drafting*.
     - **`.bsres` (NVMe SSD, 2-bit LSB, 64 KiB aligned):** bit-plane residual 2-bit yang di-stream menggunakan Direct I/O (`F_NOCACHE` / `O_DIRECT`) agar melewati *OS page cache*.
2. **Single-Context Self-Speculative Decoding (`BS_MODE_DRAFT` -> `BS_MODE_VERIFY`)**
   - Menggunakan **1 konteks & 1 KV cache bersama** (0 RAM tambahan untuk model draft terpisah).
   - **Fase Draft:** menebak `d` kandidat token sepenuhnya dari `.bsbase` di RAM (**0 byte bacaan SSD**).
   - **Fase Verify:** memverifikasi `N = d + 1` token sekaligus dalam **1 kali pembacaan `.bsres`** dari NVMe, lalu melakukan *rejection sampling* (greedy maupun stokastik) dan *exact KV-rollback* (`MaxErr = 0.000e+00`) sehingga distribusi output **100% setara model target 4-bit penuh**.
3. **Shared-LUT ARM NEON Compute-I/O Overlap**
   - Tabel lookup aktivasi INT8 `L(A)` dibangun **sekali** per layer FFN.
   - Saat CPU menghitung GEMM `.bsbase` memakai `L(A)`, thread I/O asinkron melakukan *prefetch* `.bsres` ke *ping-pong double buffer* via Direct I/O. Begitu data tiba, CPU langsung memakai ulang `L(A)` yang sama untuk menambahkan kontribusi `.bsres` secara in-place.
4. **Static Layer-Pinned Tiering (`0 <= L_pin <= L`) & Online Adaptive Controller (`d*`)**
   - Parameter `--pin L_pin` mengontrol berapa banyak layer `.bsbase` yang ditahan di RAM (`L_pin=0` untuk mode hemat RAM ekstrem dengan invariansi bit-exact `100%`).
   - Flag `--adaptive` menjalankan pengendali `O(d_max)` berbasis *right-censored MLE* untuk menyesuaikan kedalaman spekulasi `d*` secara online terhadap domain teks (Prosa, Kode, Matematika).

![Arsitektur BitStream-CPU](figures/fig1_architecture.png)

---

## 2. Hasil Evaluasi Terverifikasi (Apple M1 8 GB Pure-CPU)

Seluruh angka di bawah ini merupakan hasil pengukuran nyata dari `logs/rev_metrics.csv` dan `logs/rev_*.txt` pada **Apple M1 (8 Core: 4P+4E, 8.00 GiB Unified RAM, macOS)** dengan kompilasi **Pure-CPU murni** (`-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF`, `4` compute threads + `1` I/O thread).

### 2.1 Perbandingan End-to-End per Skenario Model & RAM

| Model & Regime | Framework / Konfigurasi | Throughput (`tok/s`) | Latensi P50 (`ms`) | RAM Fisik XNU (`MiB`) | Kernel SSD (`GB/tok`) | WikiText-2 PPL | MMLU (50 item) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | **BitStream-CPU (`Spec d=4, L_pin=32`)** | **0.909 ± 0.104** *(peak 1.01)* | **935.9** | **4,780.4** *(4,705.8)* | **2.330** | **9.3904** | - |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | **BitStream-CPU (`Min-RAM L_pin=0`)** | **0.553** | **1,347.1** | **2,678.2** *(-67.8%)* | 5.140 | 9.3904 | - |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | BitStream-CPU (`Verify d=0, L_pin=32`) | 0.594 ± 0.009 | 1,509.2 | 4,780.3 | 4.249 | 9.3904 | - |
| **Qwen2.5-14B** (`8.37 GiB > 8 GB`, Over-RAM) | `llama.cpp` Q4_K_M (`mmap`) | 0.039 | 25,306.2 | 8,310.8 | 8.588 | - | - |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | **BitStream-CPU (`Code d=3, L_pin=28`)** | **3.44** *(4.5x)* | **242.9** | **2,792.9** | **0.534** | **9.2201** | **60.0%** |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | **BitStream-CPU (`Prose d=4, L_pin=28`)** | **2.45 ± 0.06** *(3.2x)* | **272.4** | **2,877.7** | **0.674** | **9.2201** | **60.0%** |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | **BitStream-CPU (`Min-RAM L_pin=0`)** | **0.71** | 911.9 | **1,214.3** *(-71.6%)* | 3.904 | 9.2201 | 60.0% |
| **Qwen2.5-7B** (`4.36 GiB`, Tight-RAM) | `llama.cpp` Q4_K_M (`Tight-RAM mmap`) | 0.77 | 1,307.0 | 4,275.1 *(Peak RSS)* | - | 8.3975 | 58.0% |
| **Qwen2.5-7B** (`4.36 GiB`, Clean-RAM) | `llama.cpp` Q4_K_M (`mmap` / `DIO`) | 9.53 / 11.79 | 81.7 / 81.6 | 4,260.6 / 4,550.5 | 0.000 | 8.7186 | 58.0% |
| **Qwen2.5-7B** (`4.36 GiB`, Clean-RAM) | `llama.cpp` Q3_K_M / Q2_K (`mmap`) | 7.01 / 12.13 | 715.7 / 82.0 | 1,767.5 / 545.6 | 0.293 / 0.000 | 9.4283 / 11.4916 | 60.0% / 62.0% |
| **Qwen2.5-3B** (`1.96 GiB`, In-RAM) | **BitStream-CPU (`Adapt d*, L_pin=36`)** | 5.42 ± 0.33 *(multi 6.49)* | 118.6 | **1,304.3** *(min 589.8)* | 0.261 | **14.1681** | **60.0%** |
| **Qwen2.5-3B** (`1.96 GiB`, In-RAM) | `llama.cpp` Q4_K_M (`mmap`) | 25.42 ± 0.45 | 38.5 | 1,911.1 | 0.000 | 13.4767 | 60.0% |
| **Qwen2.5-3B** (`1.96 GiB`, In-RAM) | `llama.cpp` Q3_K_M / Q2_K (`mmap`) | 24.52 / 26.51 | 40.5 / 37.4 | 850.9 / 329.7 | 0.000 | 14.4899 / 20.9772 | 50.0% / 38.0% |
| **SasakLLM-1.5B-v7** (`1.06 GiB`, Lokal) | **BitStream-CPU (`Adapt d*, L_pin=28`)** | **7.94** | **154.1** | **851.9** | **0.245** | - *(Cos 0.9960)* | - |

**Sorotan Utama:**
- **Qwen2.5-14B Over-RAM (`8.37 GiB > 8.00 GiB` RAM):** BitStream-CPU unggul **`22.7x` rata-rata (`25.3x` puncak `1.01 tok/s`)** terhadap `llama.cpp Q4_K_M mmap` (`0.039 tok/s`), memangkas latensi P50 **`27.0x`** (`935.9 ms` vs `25,306 ms`), menghemat RAM fisik **`-43.4%`** (hingga **`-67.8%`** di `L_pin=0`), dan mengurangi bacaan disk kernel XNU **`-72.9%`** (`2.330` vs `8.588 GB/tok`).
- **Kualitas Lossless 4-bit:** Pada 7B, `BitStream-CPU Full-4b (d=0)` dan `Spec (d=4)` menghasilkan skor identik (`MMLU 60.0%`, `ARC 72.0%`, `GSM8K 20.0%`), `Top-1 = 100.0%`, `MeanKL = 5.64e-4`, `KV-Rollback MaxErr = 0.000e+00`, serta mengalahkan `Q3_K_M` dan `Q2_K` pada WikiText-2 PPL di 3B maupun 7B.
- **Skalabilitas Konteks & Tiering:** Qwen2.5-3B stabil hingga `n_ctx = 8192` (`1,564.1 MiB` RAM), dan seluruh tingkat *layer pinning* (`L_pin=0 .. L`) menghasilkan `128/128` token bit-exact (7B/3B) dan `32/32` exact (14B).

![Perbandingan Throughput dan Memori](figures/fig4_throughput_memory.png)

### 2.2 Uji Ablasi Terkontrol & Leave-One-Out (`Qwen2.5-7B`, `L_pin=28/28`)

| Varian Ablasi | Shared-LUT | Overlap | Draft `d` | `alpha` | Throughput (`tok/s`) | Latensi P50 (`ms`) | Kernel SSD (`GB/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A: BP2+2-K Only (`d=0`) | Tidak | Tidak | 0 | 0.000 | 1.20 | 798.7 | 1.784 |
| B: +Shared-LUT (`d=0`) | Ya | Tidak | 0 | 0.000 | 1.20 | 797.3 | 1.784 |
| C: +Overlap (`d=0`) | Ya | Ya | 0 | 0.000 | 1.59 | 596.6 | 1.784 |
| D: +Fixed Spec (`d=4`) | Ya | Ya | 4 | 0.687 | **2.45** | **273.8** | **0.674** |
| E: +Adaptive `d*` | Ya | Ya | 4 | 0.690 | **2.45** | 275.2 | 0.688 |
| LOO: No Shared-LUT (`d=4`) | Tidak | Ya | 4 | 0.687 | 2.36 | 273.9 | 0.674 |
| LOO: No Overlap (`d=4`) | Ya | Tidak | 4 | 0.687 | 1.48 | 453.9 | 0.674 |

### 2.3 Verifikasi Integrasi & Ekuivalensi Numerik (`./bin/llama-bitstream-e2e`)
Seluruh **6/6 pengujian integrasi** lulus secara deterministik:
1. **GGUF Split & BP2+2-K Quantization:** `9.53 MiB` -> `3.53 MiB` base + `0.56 MiB` `.bsbase` + `0.56 MiB` `.bsres` (64 KiB aligned, `Full-4b Cos = 0.99588`).
2. **Kernel Batch Invariance & Self-Spec:** `max|N=1 - N=32| = 0.00e+00`, `256/256` exact match pada mode adaptif.
3. **Small-RAM Tiering Invariance (`L_pin=2/4` & `0/4`):** `256/256` bit-exact match terhadap `L_pin=4/4`.
4. **Stochastic Rejection Sampling (`50k` Monte Carlo):** `TVD(p_spec, p_target) = 0.02591`, `alpha_emp = 0.8362` vs `alpha_theory = 0.8363`.
5. **KV-Rollback & Repeatability:** `Isolated KV-Rollback MaxErr = 0.000e+00`, `4/4` bit-for-bit repeatable.
6. **End-to-End Logit Fidelity vs FP32:** `Full-4b cosine = 0.99206`, `Top-1 match = YES`.

---

## 3. Perbandingan Arsitektur terhadap Framework SOTA

| Framework | Tahun | Hardware Target | Over-RAM NVMe | Tanpa Retraining | Akurasi 4-bit Exact | Self-Speculative | Shared-LUT Overlap |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **BitStream-CPU (Ours)** | 2026 | **Pure-CPU (ARM/x86)** | **Ya** | **Ya** | **Ya** | **Ya** | **Ya** |
| `llama.cpp` (Q4_K_M mmap) | 2024 | Pure-CPU / GPU | Tidak *(thrashing)* | Ya | Ya | Tidak | Tidak |
| `llama.cpp` (Q3_K_M / Q2_K) | 2024 | Pure-CPU / GPU | Tidak | Ya | Tidak | Tidak | Tidak |
| T-MAC (EuroSys) | 2025 | Pure-CPU | Tidak | Ya | Ya | Tidak | Tidak |
| BitNet.cpp | 2024 | Pure-CPU | Tidak | Tidak | Tidak | Tidak | Tidak |
| SSD-LLaMA | 2026 | Pure-CPU + NVMe | Ya | Ya | Ya | Tidak | Tidak |
| LLM in a Flash | 2024 | CPU/GPU + Flash | Ya | Tidak *(ReLU)* | Tidak | Tidak | Tidak |
| PowerInfer-2 (SOSP) | 2025 | Mobile NPU/CPU + UFS | Ya | Tidak | Tidak | Tidak | Tidak |
| SpecExec (NeurIPS) | 2024 | GPU + Host RAM | Tidak | Ya | Ya | Tidak *(draft luar)* | Tidak |
| Any-Precision LLM (ICML) | 2024 | GPU (CUDA) | Tidak | Ya | Ya | Tidak | Tidak |
| QSpec | 2024 | GPU (CUDA) | Tidak | Ya | Ya | Ya | Tidak |
| AdaptiveSD / LeanStream | 2025 | GPU + PCIe/NVMe | Ya | Ya | Ya | Tidak | Tidak |
| FlexGen (ICML) | 2023 | GPU + CPU + Disk | Ya | Ya | Ya | Tidak | Tidak |

---

## 4. Kapan Menggunakan BitStream-CPU

- **Sangat Disarankan (Over-RAM & Tight-RAM):** saat ukuran model melebihi atau mendekati RAM bebas (misalnya `Qwen2.5-14B` di RAM 8 GB, atau `Qwen2.5-7B` saat laptop juga membuka browser/IDE) dan Anda menginginkan akurasi 4-bit penuh tanpa GPU.
- **Tidak Perlu Streaming (In-RAM Kecil):** jika model kecil (`<=3B`) muat sepenuhnya di RAM kosong dan tidak ada tekanan memori, `llama.cpp` in-RAM standar tetap lebih cepat karena seluruh bobot sudah berada di RAM tanpa I/O SSD.

---

## 5. Cara Menggunakan

### A. Menjalankan Antarmuka Web Chat (Ala ChatGPT + Live CPU/RAM/Waktu)
Cara tercepat untuk langsung menggunakan BitStream-CPU adalah melalui Web Studio lokal:

```sh
cd BitStream-CPU
./start_ui.sh          # Default: http://127.0.0.1:8765 (opsional port: ./start_ui.sh 9000)
```

Lalu buka **http://127.0.0.1:8765** di browser Anda. Fitur yang langsung tersedia:
- **Pemilih Model di Kotak Input:** pilih `SasakLLM-1.5B-Instruct-v7` (sudah terpasang siap chat di `models/`), `Qwen2.5-14B`, `Qwen2.5-7B`, `Qwen2.5-3B`, `Qwen2.5-0.5B`, `Llama-3.2-3B`, atau `Built-in Synthetic 4L`.
- **Unduh & Split Otomatis (Resumable):** model yang belum ada di `models/` dapat diunduh dengan *auto-resume* (20 percobaan ulang HTTP `Range`) dan langsung di-split ke BP2+2-K dalam 1 klik.
- **3 Profil Penerapan:** `Seimbang (Disarankan)`, `Hemat RAM Ekstrem (L_pin=0)`, dan `Tanpa Spekulasi (d=0)` + pengaturan lanjutan (`d`, `d*`, `L_pin`, `Max Token`, `Threads`, `Temp`).
- **Uji Banding Live (`Uji d=4 vs d=0`):** mengukur langsung speedup & penghematan SSD I/O pada prompt yang sama di CPU Anda.
- **Monitor Real-Time & Perbandingan:** menampilkan grafik live CPU %, RAM (Active/Wired/Compressed/Free), Swap, waktu inferensi, dan tab perbandingan benchmark dari `logs/rev_metrics.csv`.
- **Riwayat Chat Permanen:** seluruh percakapan otomatis tersimpan di `ui/chat_history.json` (tetap ada saat halaman di-refresh).

### B. Penggunaan CLI (Terminal Tanpa Browser)

#### 1. Jalankan Verifikasi Hardware Instan & Microbenchmark Kernel
```sh
cd BitStream-CPU
./bin/llama-bitstream-e2e                           # 6-test end-to-end (~2.6 detik)
./bin/llama-bitstream-bench --exp 12 --threads 4    # ARM NEON Shared-LUT vs ggml
```

#### 2. Chat / Inferensi Langsung dengan Model Lokal (`SasakLLM-1.5B-Instruct-v7`)
```sh
./bin/llama-bitstream-cli \
  --base models/sasakllm-1.5b-v7-bs.gguf \
  --bsbase models/sasakllm-1.5b-v7-bs.bsbase \
  --bsres models/sasakllm-1.5b-v7-bs.bsres \
  --prompt "Tabeq pelinggih, berembe carane ngucapang salam waktu semeng leq basa Sasak?" \
  --n-predict 96 --draft 4 --adaptive --pin 28 --threads 4 --temp 0.0
```

#### 3. Memecah (Split) File `.gguf` SwiGLU Baru (`<515 MiB` Peak RAM)
Salin file `.gguf` standar (misal `Qwen2.5-7B-Instruct-Q4_K_M.gguf`) ke `BitStream-CPU/models/`, lalu jalankan:
```sh
./bin/llama-bitstream-split models/your-model-q4_k_m.gguf models/your-model-bs --lambda 0.15 --iter 6
# Menghasilkan: your-model-bs.gguf, your-model-bs.bsbase (RAM 2b), your-model-bs.bsres (NVMe 2b)
```

### C. Build Ulang dari Source Code (macOS / Linux Pure-CPU)
Prasyarat: `CMake >= 3.16`, compiler `C++17` (Apple Clang / GCC), dan `Python >= 3.9` (untuk Web UI & skrip statistik; tanpa paket pip eksternal untuk UI).
```sh
cd BitStream-CPU
./build.sh --test      # Kompilasi statis Pure-CPU ke ./build & ./bin + jalankan 6-test E2E
```

### D. Reproduksi Statistik, Figur, & Suite Benchmark Lengkap
```sh
cd BitStream-CPU
python3 scripts/analyze_stats.py          # Hitung ulang Mean, SD, CI95, Welch/paired t-test, Cohen's d
python3 scripts/build_figures_ia.py       # Buat ulang 7 figur publikasi 300-DPI ke figures/
bash scripts/run_exp_3b.sh                # Suite lengkap Qwen2.5-3B (PPL, QA, sweeps, Q2/Q3)
bash scripts/run_exp_7b.sh                # Suite lengkap Qwen2.5-7B (ablasi, LOO, QA, sweeps)
bash scripts/run_exp_14b_turbo.sh         # Suite real pretrained Qwen2.5-14B (Over-RAM)
```

---

## 6. Struktur Direktori

```text
BitStream-CPU/
├── CMakeLists.txt             # Proyek CMake statis Pure-CPU mandiri
├── build.sh                   # Build & uji 6-test otomatis ke ./build dan ./bin
├── start_ui.sh                # Launcher 1 perintah Web Chat Studio (http://127.0.0.1:8765)
├── README.md                  # Dokumentasi ini
├── env_metadata.txt           # Snapshot hardware/compiler referensi (Apple M1 / macOS)
├── ui/                        # Web Chat Studio ala ChatGPT (zero external dependencies)
│   ├── server.py              # Server Python 3 stdlib (127.0.0.1, CSP, CSRF, resumable DL)
│   ├── chat_history.json      # Penyimpanan riwayat chat lokal (terbuat otomatis saat dipakai)
│   └── static/                # Frontend pure vanilla HTML/CSS/JS (tanpa CDN)
├── models/                    # Penyimpanan lokal model BP2+2-K (termasuk sasakllm-1.5b-v7-bs)
├── bin/                       # 6 binary statis Pure-CPU siap pakai (tanpa .dylib eksternal)
│   ├── llama-bitstream-cli    # CLI inferensi prompt tunggal / interaktif
│   ├── llama-bitstream-split  # Splitter GGUF -> BP2+2-K (<515 MiB peak RAM)
│   ├── llama-bitstream-eval   # Evaluator lengkap (ablasi, PPL, QA, draft/ctx/pin sweep)
│   ├── llama-bitstream-qbench # Benchmark sensitivitas kuantisasi pada bobot pretrained nyata
│   ├── llama-bitstream-e2e    # Suite integrasi 6-test & Monte Carlo TVD
│   └── llama-bitstream-bench  # Microbenchmark kernel ARM NEON Shared-LUT vs ggml
├── src/                       # Source code C++17 BitStream-CPU (19 file)
├── engine/                    # Engine minimal pure-CPU ggml-cpu + libllama (dengan ffn_hook)
├── scripts/                   # Skrip analisis, figur, unduh resumable, & suite eksperimen
├── benchmarks/                # wiki.test.raw (WikiText-2) + qa_suite.tsv / qa_suite_7b.tsv
├── logs/                      # Seluruh log mentah 3B/7B/14B, rev_metrics.csv, rev_stats_summary.txt
├── figures/                   # 7 figur publikasi 300-DPI Times New Roman (fig1..fig7)
└── paper/                     # Naskah final Inteligencia Artificial (.docx, .md) & laporan audit
```

---

## 7. Keamanan & Isolasi Mandiri

- **Loopback Lokal Only:** Web Studio hanya mengikat alamat `127.0.0.1` (tidak pernah diekspos ke jaringan publik `0.0.0.0`).
- **Hardening Web:** menerapkan header ketat `Content-Security-Policy` (tanpa `unsafe-inline`/`unsafe-eval`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, cookie sesi `HttpOnly; SameSite=Strict`, proteksi `X-CSRF-Token` pada seluruh `POST`, *rate limiting*, *allow-list* binary & domain unduhan Hugging Face (`HTTPS` only), serta konstruksi DOM bebas `innerHTML`.
- **Zero External Dependencies:** binary di `bin/` terhubung statis (hanya library sistem OS standar) dan UI hanya memakai Python 3 stdlib + vanilla HTML/CSS/JS.

---

## 8. Dokumen Publikasi & Artefak

Seluruh artefak naskah ilmiah tersimpan di `paper/`:
- `paper/BitStream_CPU_Inteligencia_Artificial.docx` — naskah final siap submit berbasis template *Inteligencia Artificial* (IBERAMIA), lengkap dengan 13 persamaan native OMML, 7 figur 300-DPI, dan 40 referensi ber-DOI aktif.
- `paper/bitstream_cpu_manuscript.md` — sumber naskah Markdown lengkap.
- `paper/revision_and_audit_report.md` — laporan revisi 19 poin dan audit 3 reviewer independen.
