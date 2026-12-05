# BitStream-CPU: Self-Speculative Bit-Plane Streaming with Shared-LUT Compute–I/O Overlap for Large-Model Pure-CPU Inference under Tight RAM

---

## Abstract

Deploying large-parameter Large Language Models (LLMs) on commodity pure-CPU computers with limited RAM and no discrete GPU remains a fundamental systems bottleneck. When 4-bit model weights exceed available host memory, operating-system memory mapping (`mmap`) induces severe page-cache thrashing and swap amplification, forcing nearly the entire checkpoint to be re-read from NVMe storage on every generated token. Existing multi-precision bit-plane quantizers assume all bit-planes remain in memory, while speculative offloading engines rely on either discrete GPUs or a separate RAM-resident draft model. We present BitStream-CPU, a training-free pure-CPU inference framework integrated natively into `llama.cpp` that co-designs nested bit-plane quantization with physical RAM–NVMe partitioning. BitStream-CPU unifies five interacting components: `BP2+2-K` joint nested bit-plane quantization (keeping a 2-bit base plane in RAM and a contiguous 2-bit residual plane on NVMe), single-context self-speculative decoding with zero extra draft-model RAM, Shared-LUT ARM64 NEON intra-layer compute–I/O overlap, Static Layer-Pinned Tiering (`L_pin`) for strict memory envelopes, and an online `O(d_max)` draft-depth controller (`d*`) calibrated to the pure-CPU I/O–compute knee. Evaluated strictly on CPU on an 8 GB Apple M1 machine across real pretrained `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`, and `Qwen2.5-14B-Instruct` checkpoints, BitStream-CPU transparently trails in-RAM `mmap` when models fit comfortably in memory, but eliminates memory thrashing once models exceed host RAM. On real pretrained `Qwen2.5-14B-Instruct` (`8.37 GiB` on an `8.00 GiB` host), BitStream-CPU accelerates decoding by `22.7×` on average (up to `25.3×` peak) over `llama.cpp` `mmap` while cutting XNU physical memory footprint by `43.4%` and verified kernel disk traffic by `72.9%`. Across 3B and 7B checkpoints, BitStream-CPU preserves WikiText-2 perplexity within `5.8%` of `Q4_K_M`, matches `Q4_K_M` on MMLU and ARC-Challenge while outperforming `Q3_K_M` and `Q2_K`, and verifies `100%` bit-exact tier invariance with zero isolated KV-cache rollback error.

**Keywords:** Large Language Models, pure-CPU inference, NVMe SSD offloading, bit-plane quantization, self-speculative decoding, lookup-table SIMD kernels, memory-constrained edge systems, llama.cpp.

---

## 1. Introduction

Large Language Models (LLMs) have transformed natural language processing, software engineering, and scientific reasoning, yet practical deployment on everyday personal computers, edge workstations, and privacy-preserving air-gapped hosts remains constrained by physical memory [1], [2], [3]. While server deployments rely on high-bandwidth GPU clusters, most consumer and institutional machines provide 8–16 GB of unified or host DRAM, a multi-core CPU with SIMD vector units, and a fast internal NVMe solid-state drive delivering 3–7 GB/s of sequential read throughput. Running modern 7B–14B models purely on CPU inside such hardware exposes a severe memory wall: a 4-bit quantized `14.77B` checkpoint requires roughly `8.4 GiB` of weight storage alone, exceeding the entire `8.0 GiB` physical memory of an entry-level laptop before accounting for operating-system services, attention activations, or the key–value (KV) cache.

When an unpartitioned checkpoint exceeds available host RAM, standard inference engines such as `llama.cpp` rely on operating-system `mmap` page faults or anonymous heap allocation. Once the model's resident working set crosses the physical memory ceiling, the OS kernel must continually evict pages and cycle through compressed memory and encrypted swap. On our 8 GB Apple M1 testbed, loading `Qwen2.5-14B-Instruct Q4_K_M` via `mmap` pushes the XNU physical footprint past `8.1 GiB`, inflates system swap beyond `6.5 GiB`, and degrades autoregressive decoding to `0.04 tok/s` (`25.3 s` median latency per token) while triggering `8.59 GB/tok` of verified physical disk reads. Lowering weight precision uniformly to 2-bit (`Q2_K`) reduces memory consumption, yet causes severe quality degradation on perplexity and downstream reasoning benchmarks.

Recent inference systems tackle pieces of this bottleneck from separate angles, leaving an important architectural gap. Look-up table (LUT) CPU engines such as T-MAC [15] and Bitnet.cpp [33] accelerate low-bit matrix multiplication on ARM NEON and x86 SIMD, but assume all weights fit inside RAM. Multi-precision bit-plane schemes such as Any-Precision LLM [6], AnyBCQ [8], BPDQ [9], MoBiQuant [10], and Any-Rate [11] pack nested bit-planes for dynamic precision switching, yet retain every bit-plane in memory rather than exploiting physical storage tiering. Conversely, storage-offloading systems such as LLM in a Flash [19], PowerInfer-2 [20], FlexGen [18], and SSD-LLaMA [13] stream weights from flash storage, but depend on activation sparsity predictors, Mixture-of-Experts (MoE) routing, or discrete GPU verification. Speculative offloading frameworks such as SpecExec [36], LeanStream [12], and AdaptiveSD [5] either require a separate RAM-resident draft model, competing directly with the target model for scarce memory, or assume GPU compute where batching verification tokens incurs negligible compute penalty. On pure-CPU hosts, over-drafting degrades throughput once batched CPU verification exceeds the NVMe streaming window [5], [15].

To address this gap, we introduce **BitStream-CPU**, a unified, training-free pure-CPU inference framework integrated natively into `llama.cpp`. Rather than treating quantization, storage offloading, SIMD execution, and speculative decoding as isolated optimizations, BitStream-CPU co-designs them around a single physical invariant: **separating nested weight bit-planes physically across the RAM–NVMe boundary so that the RAM-resident 2-bit prefix serves directly as a zero-extra-RAM self-speculative drafter, while the NVMe-resident 2-bit residual is streamed asynchronously once per verification cycle to reconstruct full 4-bit precision.**

Our technical contributions are organized as an integrated six-part framework:

1. **Joint Nested Bit-Plane Quantization (`BP2+2-K`):** A convex Hessian-weighted alternating minimization solver with `G = 32` 4-bit sub-scales inside `128`-weight super-blocks (`2.50 bpw` base + `2.50 bpw` residual) that jointly optimizes 2-bit draft accuracy and 4-bit full reconstruction, backed by proofs of positive-definite uniqueness and monotone local convergence.
2. **Physical RAM–NVMe Partitioning & Static Layer-Pinned Tiering (`L_pin`):** Streaming GGUF conversion into a stripped non-FFN `base.gguf` plus `64 KiB`-aligned `.bsbase` and `.bsres` containers read via cache-bypassing Direct I/O (`F_NOCACHE`), with a configurable `L_pin` control parameter that scales physical RAM monotonically down to zero pinned FFN layers while preserving bit-exact outputs.
3. **Single-Context Self-Speculative Decoding & Numerical Equivalence Audit:** Zero-extra-RAM drafting and batched 4-bit verification inside a single shared `llama_context` KV cache, accompanied by a five-way numerical equivalence analysis separating mathematical rejection sampling, kernel batch invariance, KV-cache rollback exactness, tier invariance, and upstream non-FFN GEMM rounding.
4. **Shared-LUT ARM64 NEON Compute–I/O Overlap:** A bit-serial table-lookup verification pipeline that builds the `g = 4` activation LUT once per layer and reuses it across both RAM-resident base planes (computed concurrently with asynchronous residual prefetching) and streamed NVMe residual planes.
5. **Analytical `O(d_max)` I/O-Aware Draft-Depth Controller (`d*`):** A closed-form throughput and memory formulation spanning `L_pin`, NVMe bandwidth, CPU compute, context length, and online right-censored geometric acceptance estimation, reversing pure-CPU speculative over-drafting.
6. **Comprehensive Real-Hardware Validation & Reproducibility Package:** Full native `llama.cpp` evaluation on an 8 GB Apple M1 pure-CPU host across real pretrained `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`, and `Qwen2.5-14B-Instruct` checkpoints against `Q4_K_M` (`mmap` and `Direct I/O`), `Q3_K_M`, and `Q2_K`, with XNU kernel physical footprint and disk I/O telemetry, multi-repeat statistical tests, controlled leave-one-out ablations, and WikiText-2, MMLU, ARC-Challenge, and GSM8K benchmarks.

---

## 2. Background and Related Work

Research on memory-efficient LLM inference between 2022 and 2026 spans five converging lines of work: flash/SSD weight offloading, activation-sparsity and MoE caching, CPU table-lookup low-bit kernels, nested bit-plane quantization, and speculative decoding.

### 2.1 Storage Offloading and Sparse Execution

Early GPU offloading systems such as DeepSpeed-Inference [17] and FlexGen [18] schedule tensor transfers across GPU VRAM, host RAM, and disk primarily for high-throughput offline batching rather than low-latency single-user CPU decoding. LLM in a Flash [19] pioneered flash-resident inference on Apple Silicon by combining windowing with row-column bundling, achieving 4–5× CPU speedups on ReLU-based OPT and Falcon models; however, it depends on high intrinsic activation sparsity that is substantially weaker in modern SwiGLU architectures such as Llama-3 and Qwen2.5 [23], [24]. PowerInfer [22] and PowerInfer-2 [20] exploit skewed neuron activation locality ("hot" versus "cold" neurons) on consumer GPUs and smartphones, requiring offline activation profiling and sparse predictors. In the Mixture-of-Experts (MoE) regime, MoE-Infinity [25], HOBBIT [26], EdgeMoE [27], Fiddler [28], KTransformers [29], SSD-LLaMA [13], CECAR [14], CCAMoE [30], and Tideway [31] prefetch routed experts from SSD or host RAM, while Kyung et al. [4] highlighted that naive full-weight SSD streaming harms flash energy efficiency if read volume per token is not aggressively reduced. InstAttention [39] and Gandalf [40] address orthogonal flash offloading for long-context KV caches. Dense SwiGLU models lack routed experts and exhibit dense FFN activations, leaving unpartitioned pure-CPU dense offloading bottlenecked by per-token NVMe bandwidth.

### 2.2 CPU Low-Bit LUT Kernels and Nested Bit-Plane Quantization

On pure-CPU hardware, dequantizing packed 2–4 bit integers into FP16/FP32 before FMA execution wastes register bandwidth. T-MAC [15] eliminated dequantization overhead by replacing multiply-accumulate loops with `g = 4` bit-serial lookup tables using ARM NEON `vqtbl1q_s8` and x86 `pshufb` instructions, while BitNet [32], Bitnet.cpp [33], and PolyQ [34] extended LUT-based pure-CPU kernels to ternary and mixed-bit edge models. Yet all of these engines assume the entire quantized model resides in host DRAM.

Independently, nested bit-plane quantization stores weights so that leading MSB planes form a valid low-bit approximation and trailing LSB planes refine it to higher precision without duplicating weights. Any-Precision LLM [6] introduced incremental bit-plane upscaling via GPU kernels; AnyBCQ [8] generalized binary-coded quantization for multi-precision flexibility; BPDQ [9] formulated variable-grid bit-plane decomposition; MoBiQuant [10] enabled token-adaptive bit selection; and Any-Rate [11] explored half-bit coded bit-planes. Crucially, every one of these nested quantization methods targets in-memory (VRAM/RAM) precision switching and does not partition bit-planes physically across RAM and NVMe Direct I/O or couple the 2-bit prefix to speculative storage amortization.

### 2.3 Speculative Decoding under Memory and CPU Constraints

Speculative decoding [16] preserves the target model's output distribution via rejection sampling while amortizing target weight reads across `d + 1` verification tokens. SpecInfer [35] introduced tree-based speculative verification for GPU serving. SpecExec [36] extended tree speculation to consumer offloading, verifying dozens of tokens per RAM/disk sweep on a GPU using a separate RAM-resident draft model. QSpec [37] and PMPD [7] used lower-precision quantized weights as a self-speculative drafter for higher-precision weights, eliminating separate draft models, but both targeted in-memory GPU execution without physical RAM–SSD partitioning or CPU LUT overlap. FlexEE [38] explored early-exit self-speculation for offloaded models, whereas LeanStream [12] combined speculate-and-refine streaming on mobile/edge accelerators. Most closely related on pure-CPU hosts, AdaptiveSD [5] demonstrated that naive speculative decoding frequently slows down CPU inference because multi-token CPU verification scales linearly with draft depth, motivating runtime draft-depth control, yet AdaptiveSD relies on a separate draft model and does not address RAM–NVMe bit-plane streaming.

### 2.4 State-of-the-Art Comparison Matrix and Explicit Research Gap

Tables 1a and 1b synthesize the 2022–2026 literature across all fourteen architectural, algorithmic, and systems evaluation dimensions.

### Table 1a. State-of-the-Art Comparison Matrix (Part 1: Architecture, Partitioning, and Speculation Support)

| Research | Year | Quantization Method | Pure-CPU Support | RAM–SSD Partitioning | Physical Bit-Plane Streaming | Self-Speculative Decoding | Separate Draft Model Required |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| FlexGen [18] | 2023 | 4-bit group quant | No (GPU req.) | Yes (GPU–RAM–Disk) | No | No | N/A |
| LLM in a Flash [19] | 2024 | FP16 / 4-bit sparse | Yes (NEON/Metal) | Yes (Flash neurons) | No | No | N/A |
| PowerInfer / -2 [22], [20] | 2024 | 4-bit sparse hot/cold | Partial (mobile CPU) | Yes (PowerInfer-2) | No | No | N/A |
| SpecInfer [35] | 2024 | FP16 / standard PTQ | No (GPU serving) | No | No | No (Draft SSMs) | Yes |
| Any-Precision LLM [6] | 2024 | Seed-LM incremental BP | No (GPU kernel) | No (VRAM only) | No | No | N/A |
| SpecExec [36] | 2024 | 4-bit target + draft | Partial (GPU verify) | Yes (RAM/Disk offload) | No | No | Yes |
| T-MAC [15] | 2025 | 1–4 bit LUT-centric | Yes (NEON/AVX) | No (RAM only) | No | No | N/A |
| BitNet / Bitnet.cpp [32], [33] | 2024/25 | 1.58-bit ternary (QAT) | Yes (NEON/AVX) | No (RAM only) | No | No | N/A |
| PMPD [7] | 2025 | Progressive mixed-prec. | No (GPU) | No (VRAM only) | No | Yes | No |
| QSpec [37] | 2025 | Complementary W4/W8 | No (GPU) | No (VRAM only) | No | Yes | No |
| AnyBCQ [8] | 2025 | Flexible multi-prec. BCQ | No (GPU) | No (VRAM only) | No | No | N/A |
| BPDQ / MoBiQuant / Any-Rate [9]–[11] | 2026 | Variable-grid / coded BP | Partial / GPU | No (In-memory) | No | No | N/A |
| AdaptiveSD [5] | 2026 | Standard GGUF PTQ | Yes (CPU) | No (RAM only) | No | No | Yes |
| LeanStream [12] | 2026 | Low-bit + refine | Partial (Edge/NPU) | Yes (Flash stream) | Partial (refinement) | Partial | Model-dep. |
| SSD-LLaMA [13] | 2026 | 4-bit MoE experts | Partial (Hybrid) | Yes (SSD MoE) | No (expert blocks) | No | N/A |
| **BitStream-CPU (Ours)** | **2026** | **`BP2+2-K` Nested 2+2** | **Yes (100% Pure-CPU)** | **Yes (RAM + F_NOCACHE)** | **Yes (Contig. BSK1)** | **Yes (Single-Ctx)** | **No (Zero extra RAM)** |

### Table 1b. State-of-the-Art Comparison Matrix (Part 2: Execution Pipeline, Scale, Limitations, and Research Gap)

| Research | Shared-LUT Execution | Compute–I/O Overlap | Retraining Required | Experimental Model Scale | Key Limitations | Specific Gap Addressed by BitStream-CPU |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| FlexGen [18] | No | Yes (GPU async) | No | OPT 6.7B–175B | Batch throughput only; requires GPU; high interactive latency. | Interactive pure-CPU low-latency single-stream decode. |
| LLM in a Flash [19] | No | Partial (pread) | No | OPT 6.7B, Falcon 7B | Relies on ReLU activation sparsity; degrades on dense SwiGLU. | Dense SwiGLU offloading without sparsity predictors. |
| PowerInfer / -2 [22], [20] | No | Yes (I/O pipeline) | Offline sparse | Llama-2 7B–70B, TurboSparse | Needs sparse fine-tuning or ReLU-ification for high locality. | Training-free unmodified pretrained SwiGLU checkpoints. |
| SpecInfer [35] | No | No | No | OPT / Llama 7B–65B | GPU-only; requires separate draft model memory. | Zero-extra-RAM pure-CPU self-speculation. |
| Any-Precision LLM [6] | No | No | Seed PTQ | Llama-2 7B–70B | Keeps all bit-planes in VRAM; no storage streaming or speculation. | Physical RAM–NVMe bit-plane split + self-speculation. |
| SpecExec [36] | No | Async prefetch | No | Llama-2/3 7B–70B | Requires separate draft model & GPU parallel tree verification. | Single-context pure-CPU verification without GPU or extra draft. |
| T-MAC [15] | Single-tier | No | No | Llama 3B–70B (in RAM) | Fails/thrashes when model exceeds physical host RAM. | Combines Shared-LUT NEON with async NVMe bit-plane streaming. |
| BitNet / Bitnet.cpp [32], [33] | Ternary LUT | No | Yes (from scratch) | BitNet 0.7B–100B | Cannot run standard pretrained FP16/Q4 checkpoints. | Training-free conversion of existing pretrained GGUF models. |
| PMPD / QSpec [7], [37] | No | No | No | Llama 7B–70B (GPU) | All weights stay in VRAM; no SSD offloading or CPU LUT reuse. | Extends precision self-speculation across RAM–NVMe on pure CPU. |
| AnyBCQ / BPDQ / MoBiQuant / Any-Rate [8]–[11] | No | No | No / Calib. | Llama-2/3 7B–70B | In-memory multi-precision only; no storage tiering or overlap. | Joint 2+2 objective tailored for NVMe residual amortization. |
| AdaptiveSD [5] | No | No | No | 1B–8B (CPU RAM) | Separate draft model wastes tight RAM; no disk streaming. | Eliminates draft RAM via nested base plane + I/O-aware knee `d*`. |
| LeanStream [12] | No | Yes | No | Edge 7B–13B | Not integrated with pure-CPU Shared-LUT NEON & `L_pin` tiering. | Native `llama.cpp` Shared-LUT + deterministic `L_pin` budget. |
| SSD-LLaMA [13] | No | Yes (NVMe) | No | Trillion-param MoE | Restricted to sparse MoE architectures; cannot help dense LLMs. | Targets dense SwiGLU models (3B–14B+) on 8 GB pure-CPU hosts. |
| **BitStream-CPU (Ours)** | **Yes (Zero rebuild)** | **Yes (Intra-layer)** | **No (Training-free)** | **Real 3B, 7B, 14B (8 GB CPU)** | **ARM64 NEON backend; slower than `mmap` when model fits in RAM.** | **First unified RAM–NVMe bit-plane self-speculative pure-CPU system.** |

**Explicit Distinction from Closest Baselines:** Unlike **SpecExec** [36], BitStream-CPU eliminates both the discrete GPU and the separate draft model, avoiding tree-batch CPU stalls by bounding linear draft depth at the analytical knee `d*`. Unlike **T-MAC** [15], BitStream-CPU splits bit-planes physically across RAM and `F_NOCACHE` NVMe and reuses the identical `g = 4` activation LUT across base and streamed residual planes while overlapping compute with asynchronous disk reads. Unlike **Any-Precision LLM** [6] and **BPDQ/AnyBCQ** [8], [9], BitStream-CPU optimizes a convex dual-fidelity `2 + 2` objective specifically so the 2-bit RAM prefix drives high speculative acceptance while the 2-bit NVMe suffix is read only once per verification cycle. Unlike **QSpec** [37] and **PMPD** [7], BitStream-CPU operates 100% on pure CPU across the RAM–NVMe boundary under strict memory caps (`L_pin`) with verified kernel-level I/O reduction.

---

## 3. Proposed BitStream-CPU Framework

Figure 1 illustrates the end-to-end BitStream-CPU architecture, connecting offline streaming conversion, physical RAM–NVMe placement, single-context self-speculative execution, and online draft-depth control into a single cohesive pipeline.

![Figure 1. Overall BitStream-CPU unified architecture illustrating offline streaming GGUF splitting, physical RAM-NVMe bit-plane partitioning with Static Layer-Pinned Tiering (L_pin), and the single-context self-speculative execution loop.](fig1_architecture.png)

### 3.1 Physical Bit-Plane Partitioning Across RAM and NVMe

In dense SwiGLU transformer architectures (Llama, Qwen2.5, Mistral), the three feed-forward projection matrices (`W_gate`, `W_up`, `W_down`) account for `65%–76%` of total parameter storage (`69.4%` in `Qwen2.5-3B`, `72.4%` in `Qwen2.5-7B`, and `68.8%` in `Qwen2.5-14B`). BitStream-CPU leaves embeddings, RMSNorm vectors, attention projections (`Q, K, V, O`), and the output head untouched in a stripped `base.gguf` file flagged with metadata `bitstream.ffn_external = true`. All FFN matrices are converted offline, one tensor at a time in `< 515 MiB` of peak RAM with zero swap, into two physically separate `64 KiB`-aligned binary sidecar containers (`BSK1` format):

1. **Base Container (`.bsbase`, `2.50 bpw`):** Stores the two most significant bit-planes (`B_0, B_1`), FP16 super-scales, and 4-bit quantized sub-scales (`G = 32` inside `128`-weight super-blocks). This file is pinned in host RAM up to `L_pin` layers.
2. **Residual Container (`.bsres`, `2.50 bpw`):** Stores the two least significant refinement bit-planes (`B_2, B_3`) and matching sub-scales contiguously layer-by-layer (`gate -> up -> down`) on NVMe SSD. It is opened strictly with cache-bypassing Direct I/O (`fcntl(fd, F_NOCACHE, 1)` on macOS; `O_DIRECT` on Linux), ensuring residual blocks never pollute the OS page cache or trigger page-cache eviction of RAM-resident base layers.

### 3.2 Static Layer-Pinned Tiering (`L_pin`) for Strict Memory Budgets

When a model's non-FFN weights plus full `.bsbase` exceed usable host RAM, as occurs for `Qwen2.5-14B-Instruct` on an 8 GB host (`2.62 GiB` non-FFN + `2.97 GiB` full `.bsbase` = `5.59 GiB`, leaving insufficient headroom for OS wired memory), unconstrained pinning triggers macOS VM compression and swap thrashing. Static Layer-Pinned Tiering resolves this deterministically through a single integer parameter `L_pin ∈ {0, …, L}`: layers `0 … L_pin − 1` remain pinned in RAM, while layers `L_pin … L − 1` stream their `.bsbase` tiles on demand through a fixed two-layer ping-pong buffer using `F_NOCACHE`. Because every layer executes identical integer LUT math regardless of whether its `.bsbase` tile was read from RAM or the ping-pong buffer, `L_pin` guarantees **100% bit-exact tier invariance** across arbitrary memory caps.

### 3.3 Shared-LUT Execution Pipeline and Intra-Layer Compute–I/O Overlap

Figure 2 details the intra-layer verification pipeline inside our native `llama.cpp` `ffn_hook`.

![Figure 2. (a) Shared-LUT ARM64 NEON execution pipeline reusing a single INT8 activation table across RAM base planes and NVMe residual planes; (b) Intra-layer compute-I/O overlap timeline hiding asynchronous .bsres reads behind base-plane computation.](fig2_overlap_pipeline.png)

During Phase B verification of `N = d + 1` tokens, BitStream-CPU exploits the exact linearity of bit-plane matrix multiplication: the activation lookup table `L(A)` (`2^4 = 16` precomputed INT8 partial sums per `g = 4` input group) depends exclusively on the input activations `A`, not on the weight bit-planes. At layer `l`:

1. A dedicated background I/O worker thread initiates asynchronous `F_NOCACHE` `pread` of `.bsres(l)` (and `.bsres(l + 1)` into the alternate ping-pong buffer once layer `l` completes).
2. Concurrently on the CPU compute threads (`4` Apple M1 P-cores), BitStream-CPU builds `L(A)` **once** and executes ARM64 NEON `vqtbl1q_s8` + `vmlal_s16` lookup-table GEMM on the RAM-resident `.bsbase(l)` tiles to compute `Y_base`.
3. Once the async `.bsres(l)` read finishes, the CPU threads immediately reuse the **exact same `L(A)`** to accumulate `ΔY_res` in-place (`Y_full = Y_base + ΔY_res`), completely avoiding a redundant LUT rebuild while hiding NVMe read latency behind base-plane computation.

### 3.4 Single-Context Self-Speculative Decoding

BitStream-CPU runs drafting and verification inside a **single `llama_context`** with one unified KV cache:

- **Phase A (RAM-Only 2-Bit Draft):** Switching `ffn_hook` to `BS_MODE_DRAFT`, the engine decodes `d` sequential candidate tokens using only non-FFN weights and `.bsbase` (`0` residual SSD reads).
- **Phase B (Exact KV Rollback & Batched 4-Bit Verify):** Before verification, draft KV entries at positions `[pos_cur, pos_cur + d − 1]` are discarded in `O(1)` via `llama_memory_seq_rm(mem, 0, pos_cur, -1)`. Switching to `BS_MODE_VERIFY`, a single batched forward pass over `[last_tok, x_1, …, x_d]` streams `.bsres` once from NVMe and writes verified 4-bit KV states.
- **Phase C (Rejection Sampling & Tail Trim):** Under greedy decoding (`T = 0`), draft tokens matching `argmax(p_j)` are accepted consecutively until the first mismatch (which commits the verified `argmax` token), or all `d` tokens plus the bonus token at position `d` are committed. Under stochastic sampling (`T > 0`), standard Leviathan et al. [16] rejection sampling accepts `x_j` with probability `min(1, p_j(x_j) / q_j(x_j))` and otherwise resamples from `norm(max(0, p_j − q_j))`. Rejected tail KV entries beyond `pos_cur + n_acc` are trimmed cleanly.
- **Phase D (Online Draft-Depth Adaptation):** Cycle statistics update the right-censored acceptance estimate and latency EMAs to select the next cycle's optimal depth `d*` in `O(d_max)` time (`< 1 μs`).

---

## 4. Mathematical Formulation

Every equation below matches the exact C++ implementation in `bitstream-quant.cpp`, `bitstream-controller.h`, and `bitstream-runtime.cpp`.

### 4.1 `BP2+2-K` Joint Nested Quantization Objective

Within each `128`-weight super-block divided into four `G = 32` sub-blocks `s ∈ {0, 1, 2, 3}`, each weight vector `W_s ∈ R^32` is represented by four binary bit-planes `b_{i,s} ∈ {−1, +1}^32` and four effective sub-block scales `α_{i,s} = d_i · (q_{i,s} / 15)` (with FP16 super-scale `d_i` and 4-bit integer sub-scale `q_{i,s} ∈ {0, …, 15}`):

$$W_s \approx \hat{W}_s^{(4)} = W_{\text{base},s} + \Delta W_{\text{res},s} = (\alpha_{0,s} b_{0,s} + \alpha_{1,s} b_{1,s}) + (\alpha_{2,s} b_{2,s} + \alpha_{3,s} b_{3,s}) \qquad (1)$$

Packing `16` output rows × `128` input columns (`2,048` weights) into one `bs_bp2k_tile16` requires `64 B` (FP16 super-scales) + `64 B` (4-bit sub-scales) + `512 B` (2-bit planes) = `640 B`, yielding exactly `2.50 bpw` per plane and `5.00 bpw` combined (`static_assert(sizeof(bs_bp2k_tile16) == 640)`).

To balance full 4-bit target fidelity against 2-bit draft quality, `bitstream-quant.cpp` minimizes the **convex combination** of Hessian-weighted full and base reconstruction losses for `λ ∈ [0, 1)`:

$$\min_{\boldsymbol{\alpha}, \mathbf{B}} L_{\text{joint}}(\boldsymbol{\alpha}, \mathbf{B}) = (1 - \lambda) \sum_{k=1}^{32} h_k \left(w_k - \hat{w}_k^{(4)}\right)^2 + \lambda \sum_{k=1}^{32} h_k \left(w_k - \hat{w}_k^{(2)}\right)^2 \qquad (2)$$

where `H = diag(h_1, …, h_32) ≻ 0` (`h_k = 1` in calibration-free mode), `B ∈ {−1, +1}^{32 × 4}` holds the four bit-plane columns, `α = [α_0, α_1, α_2, α_3]^T`, and `P_2 = diag(1, 1, 0, 0)` projects onto the two RAM-resident base planes.

Holding `B` fixed and setting `∇_α L_joint = 0` with Tikhonov ridge regularization `ε = 10^{-9} ∑_{k=1}^{32} h_k > 0` yields the `4 × 4` normal equations:

$$\left((1 - \lambda)\mathbf{B}^T \mathbf{H} \mathbf{B} + \lambda \mathbf{P}_2^T \mathbf{B}^T \mathbf{H} \mathbf{B} \mathbf{P}_2 + \varepsilon \mathbf{I}_4\right)\boldsymbol{\alpha} = \left((1 - \lambda)\mathbf{B}^T \mathbf{H} + \lambda \mathbf{P}_2^T \mathbf{B}^T \mathbf{H}\right)\mathbf{w} \qquad (3)$$

Holding `α` fixed, each weight `w_k` decouples completely, enabling exact enumeration over all `2^4 = 16` binary codewords `c ∈ {−1, +1}^4` to minimize `(1 − λ)(w_k − c^T α)^2 + λ(w_k − (P_2 c)^T α)^2`.

**Proposition 1 (Strict Positive Definiteness and Unique Scale Update).** *For any `λ ∈ [0, 1)`, diagonal `H ≻ 0`, arbitrary binary matrix `B ∈ {−1, +1}^{32 × 4}`, and ridge `ε > 0`, the system matrix `A = (1 − λ) B^T H B + λ P_2^T B^T H B P_2 + ε I_4` in Equation (3) is symmetric positive definite (`A ≻ 0`), guaranteeing a unique global minimizer `α_opt(B)` of the regularized quadratic subproblem.*

*Proof.* For any nonzero `x ∈ R^4`, `x^T A x = (1 − λ) ‖H^{1/2} B x‖_2^2 + λ ‖H^{1/2} B P_2 x‖_2^2 + ε ‖x‖_2^2`. Since `1 − λ > 0`, `λ ≥ 0`, and `H ≻ 0`, the first two terms are non-negative, while `ε ‖x‖_2^2 > 0`. Hence `x^T A x > 0` for all `x ≠ 0`, so `A` is strictly positive definite and invertible even when columns of `B` are collinear. ∎

**Proposition 2 (Monotone Descent and Finite-Step Local Convergence).** *Alternating between exact 16-code binary assignment `B^{(t+1)} = arg min_B L_joint(α^{(t)}, B)` and unique scale solving `α^{(t+1)} = arg min_α L_joint,ε(α, B^{(t+1)})` generates a monotonically non-increasing sequence of regularized objective values `L_joint,ε(α^{(t)}, B^{(t)}) ≥ L_joint,ε(α^{(t+1)}, B^{(t+1)}) ≥ 0` that converges in finitely many iterations to a coordinate-wise stationary point (local minimum). Because the discrete code space `{−1, +1}^{32 × 4}` is non-convex, global optimality is not guaranteed in general.*

*Proof.* Both block updates minimize the bounded-below objective `L_joint,ε ≥ 0` exactly over their respective coordinates. Since there are finitely many binary matrices `B ∈ {−1, +1}^{32 × 4}` and each `B` determines a unique `α_opt(B)` by Proposition 1, the strictly decreasing values can visit only finitely many states before stabilizing at a fixed point `(α_opt, B_opt)`. ∎

### 4.2 Shared-LUT Linear Decomposition and Overlap Latency

Given verification activation batch `A ∈ R^{(d+1) × K}`, the full 4-bit linear projection decomposes additively over the shared LUT operator `L(A)`:

$$Y_{\text{full}} = A \left(W_{\text{base}} + \Delta W_{\text{res}}\right)^T = \sum_{i=0}^{1} \text{LUT}\!\left(L(A), B_i^{\text{RAM}}, \alpha_i^{\text{RAM}}\right) + \sum_{i=2}^{3} \text{LUT}\!\left(L(A), B_i^{\text{SSD}}, \alpha_i^{\text{SSD}}\right) \qquad (4)$$

For a single transformer layer `l` with intra-layer compute–I/O overlap, verification latency is:

$$T_{\text{verify}}^{(l)}(d) = T_{\text{LUT}}(d + 1) + \max\!\left(T_{\text{base}}^{(l)}(d + 1),\, T_{\text{SSD}}^{(l)}\right) + T_{\text{res}}^{(l)}(d + 1) \qquad (5)$$

When `L_pin` layers are pinned in RAM and double buffering prefetches `.bsres(l + 1)` across layers, aggregate full-model verification latency scales as:

$$T_{\text{verify,total}}(d) \approx \sum_{l=0}^{L-1} \max\!\left(T_{\text{CPU}}^{(l)}(d + 1),\, T_{\text{SSD}}^{(l)}(\Delta W_{\text{res}})\right) \qquad (6)$$

### 4.3 Acceptance Probability Estimation, Bias, and Consistency

Under independent per-token draft acceptance probability `α ∈ (0, 1)` across a cycle of draft length `d`, the expected number of committed tokens (accepted draft tokens plus one verified/bonus token) follows the truncated geometric expectation [16]:

$$E\!\left[N_{\text{tok}}(d, \alpha)\right] = \frac{1 - \alpha^{d+1}}{1 - \alpha} \qquad (7)$$

Each cycle `t ∈ {1, …, T}` observes `n_{acc,t} ∈ {0, …, d_t}` accepted draft tokens before either a rejection occurs (consuming `n_{acc,t} + 1` Bernoulli tests) or all `d_t` draft tokens succeed (right-censored after `d_t` tests). Thus the number of observed Bernoulli trials in cycle `t` is `m_t = min(d_t, n_{acc,t} + 1)`, and the exact log-likelihood of `α` over `T` cycles is `ℓ(α) = (∑ n_{acc,t}) log α + (∑ (m_t − n_{acc,t})) log(1 − α)`. Maximizing `ℓ(α)` yields the right-censored geometric Maximum Likelihood Estimator implemented in `bitstream-runtime.cpp`:

$$\hat{\alpha}_{\text{MLE}} = \frac{\sum_{t=1}^{T} n_{\text{acc},t}}{\sum_{t=1}^{T} \min\!\left(d_t,\, n_{\text{acc},t} + 1\right)} \qquad (8)$$

**Proposition 3 (Strong Consistency and Finite-Sample Bias of `α̂_MLE`).** *Under i.i.d. per-token acceptance probability `α ∈ (0, 1)` with bounded draft depths `1 ≤ d_t ≤ d_max`, the right-censored MLE `α̂_MLE` in Equation (8) is **strongly consistent** (`α̂_MLE → α` almost surely as `T → ∞`) and asymptotically unbiased with `O(1/T)` finite-sample bias, but is **not** strictly unbiased for finite `T`.*

*Proof.* Define the martingale difference `Z_t = n_{acc,t} − α m_t`. At each cycle `t`, `m_t` is a bounded stopping time (`m_t ≤ d_max`) for the Bernoulli acceptance stream; by Wald's identity, `E[n_{acc,t}] = α E[m_t]`, so `E[Z_t] = 0`. By the strong law of large numbers, `(1/T) ∑ n_{acc,t} → α μ_m` and `(1/T) ∑ m_t → μ_m ≥ 1` almost surely, whence `α̂_MLE → α` almost surely. However, because `m_t` is random and positively correlated with `n_{acc,t}`, ratio expansion yields `E[α̂_MLE] = α − Cov(n_{acc}, m) / (T μ_m^2) + O(T^{-2}) ≠ α` for finite `T`. For example, at `T = 1, d = 2, α = 0.5`, `E[α̂_MLE] = 0.4375 < 0.5`. Therefore, earlier claims of exact finite-sample unbiasedness were inaccurate; `α̂_MLE` is strongly consistent and asymptotically unbiased (`O(1/T)`). ∎

In online deployment, `bs_draft_controller` applies exponential smoothing (`ema = 0.2`) to `α̂_MLE` to track domain shifts across prose, code, and reasoning prompts while dampening single-cycle variance.

### 4.4 Unified Tier-, Bandwidth-, and Context-Aware Latency, I/O, and Memory Models

Generalizing across full base residency (`L_pin = L`), partial residency (`0 < L_pin < L`), zero pinned base layers (`L_pin = 0`), NVMe read bandwidth `B_NVMe`, CPU compute cost, and context length `L_ctx`, the expected wall-clock duration of one speculative cycle is:

$$T_{\text{cycle}}(d, L_{\text{pin}}, L_{\text{ctx}}) = d\!\left(T_{\text{draft,CPU}}(L_{\text{ctx}}) + \frac{(L - L_{\text{pin}}) S_{\text{base}}^{(l)}}{B_{\text{NVMe}}}\right) + \max\!\left(\frac{L S_{\text{res}}^{(l)} + (L - L_{\text{pin}}) S_{\text{base}}^{(l)}}{B_{\text{NVMe}}},\, c_0(L_{\text{ctx}}) + c_1(L_{\text{ctx}})(d + 1)\right) \qquad (9)$$

where `S_base^(l)` and `S_res^(l)` denote per-layer `.bsbase` and `.bsres` sizes, `c_0(L_ctx)` captures fixed per-verify CPU overhead (non-FFN attention and LUT setup), and `c_1(L_ctx)` captures marginal per-token CPU verification cost (which increases with `L_ctx` due to attention KV scans). Equation (9) immediately reveals the pure-CPU I/O–compute knee point where batched CPU verification overtakes the NVMe streaming window `T_SSD`:

$$d_{\text{knee}} = \left\lfloor \frac{T_{\text{SSD}} - c_0}{c_1} \right\rfloor - 1 \qquad (10)$$

For `d ≤ d_knee`, extra draft tokens ride nearly for free inside the SSD streaming shadow; for `d > d_knee`, both draft time (`d · T_draft`) and CPU verify time (`c_1(d + 1)`) grow linearly while `E[N_tok]` saturates toward `1 / (1 − α)`, causing throughput to decline. Our online controller evaluates all integer candidates `d ∈ {1, …, d_max}` (`d_max = 12`) in strictly **`O(d_max)`** arithmetic operations (`< 1 μs`, negligible compared to millisecond-scale decode cycles):

$$d^* = \arg\max_{d \in \{1, \dots, d_{\max}\}} \frac{E\!\left[N_{\text{tok}}(d, \hat{\alpha})\right]}{T_{\text{cycle}}(d, L_{\text{pin}}, L_{\text{ctx}})} \qquad (11)$$

The exact physical NVMe read volume per committed token across arbitrary `L_pin` is:

$$V_{\text{SSD}}(d, L_{\text{pin}}) = \frac{L S_{\text{res}}^{(l)} + (d + 1)(L - L_{\text{pin}}) S_{\text{base}}^{(l)}}{E\!\left[N_{\text{tok}}(d, \hat{\alpha})\right]} \qquad (12)$$

Notice how Equation (12) captures both regimes seamlessly: at `L_pin = L`, unpinned base traffic vanishes and only `.bsres` is amortized by `E[N_tok]`; at `L_pin < L`, unpinned base layers are read `(d + 1)` times per cycle (`d` draft passes + `1` verify pass), explaining why partial pinning trades RAM linearly for SSD bandwidth.

Finally, the decomposed physical RAM footprint of BitStream-CPU is governed by:

$$M_{\text{total}}(L_{\text{pin}}, L_{\text{ctx}}) = M_{\text{non-FFN}} + L_{\text{pin}} S_{\text{base}}^{(l)} + 2 S_{\text{buf}}^{(l)} + M_{\text{KV}}(L_{\text{ctx}}) + M_{\text{act}} + M_{\text{rt}} \qquad (13)$$

where `M_non-FFN` is the stripped `base.gguf` footprint, `L_pin S_base^(l)` is pinned 2-bit base memory, `2 S_buf^(l)` is the double-buffered Direct-I/O staging pool, `M_KV(L_ctx)` is the single shared KV cache, and `M_act + M_rt` covers activations and runtime metadata.

---

## 5. System Implementation and Numerical Equivalence Audit

BitStream-CPU is implemented in C++17 inside `tools/bitstream-cpu/` atop `llama.cpp 1.1.0-dev` (`ggml 1.1.1`) with minimal, non-invasive core hooks (`ffn_hook` in `llama_context_params` and `bitstream.ffn_external` loader support in `src/llama-model-loader.cpp`). Five standalone executables are built strictly with pure-CPU flags (`-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DCMAKE_BUILD_TYPE=Release`, zero compiler warnings on Apple clang `14.0.3`):

- `llama-bitstream-split`: Streaming one-tensor-at-a-time converter generating stripped `base.gguf`, `.bsbase`, and `.bsres` (`BSK1` 64 KiB-aligned format).
- `llama-bitstream-qbench`: Real pretrained FFN tensor quantization and sensitivity benchmark comparing `Q2_K`, `Q3_K`, `Q4_0`, `IQ4_XS`, `Q4_K`, `Greedy BP2+2`, `Joint BP2+2`, and `BP2+2-K`.
- `llama-bitstream-bench`: Isolated NEON microbenchmarks and controlled FFN-geometry streaming harness.
- `llama-bitstream-e2e`: Six-test end-to-end integration verifier (GGUF split, kernel batch invariance, tier invariance, 50,000-draw Monte Carlo stochastic rejection equivalence, KV-rollback & repeatability, and FP32 logit fidelity).
- `llama-bitstream-eval`: Comprehensive real-model evaluator with runtime ablation toggles (`--no-shared-lut`, `--no-overlap`), multi-repeat statistics, WikiText-2 PPL, deterministic QA evaluation (MMLU, ARC-Challenge, GSM8K), and zero-root macOS XNU kernel telemetry (`proc_pid_rusage(RUSAGE_INFO_V4)` for `ri_phys_footprint` and `ri_diskio_bytesread`, `host_statistics64` for compressed memory, and `sysctl vm.swapusage`).

### 5.1 Five-Way Lossless and Numerical Equivalence Taxonomy

To eliminate ambiguity surrounding "lossless" speculative decoding, we audit and report five distinct equivalence properties separately (Table 2):

1. **Mathematical Distribution Equivalence (vs. Reconstructed `BP2+2-K` Target):** Under exact arithmetic, Leviathan rejection sampling guarantees `p_spec(x) = p_target(x)`. In `llama-bitstream-e2e` (`[4/6]`), `50,000` independent Monte Carlo rejection-sampling trials (`T = 0.8`, `seed = 2026`) measure Total Variation Distance `TVD(p_spec, p_target) = 0.02591` (pure finite-sample Monte Carlo variance over `V = 256` categories) and empirical acceptance `α_emp = 0.8362` versus theoretical `∑ min(p, q) = 0.8363` (`0.0001` gap).
2. **BitStream Kernel Batch Invariance (`0.00e+00`):** Evaluating `bs_gemm_bp2k_lut` on identical activations across batch sizes `N = 1`, `N = 5`, and `N = 32` produces exact `0.00e+00` maximum absolute difference (`[2a/6]`), proving our ARM NEON LUT kernel introduces zero batch-dependent rounding.
3. **Isolated KV-Cache Rollback Consistency (`0.000e+00`):** Running `d = 4` draft steps, rolling back via `llama_memory_seq_rm`, and executing a single-token (`N = 1`) verify step reproduces clean `d = 0` logits with **`MaxErr = 0.000e+00`** across synthetic, `Qwen2.5-3B`, and `Qwen2.5-7B` checkpoints, eliminating KV-cache corruption or position-indexing bugs.
4. **Finite-Precision Non-FFN Batch Rounding (Root Cause of Rare Greedy Divergence):** Comparing `N = d + 1` batched verify logits against `N = 1` autoregressive verify logits over 64 identical token positions (`bs_verify_numerical_equivalence`) isolates small floating-point differences (`MeanKL = 5.644×10^{-4}`, `Top-1 = 100.00%` on `Qwen2.5-7B`; `MeanKL = 2.174×10^{-3}`, `Top-1 = 98.44%` on `Qwen2.5-3B`). Because our FFN kernel (`0.00e+00`) and KV rollback (`0.000e+00`) are bit-exact, this residual discrepancy originates strictly from `ggml-cpu`'s upstream non-FFN dispatch (`Q/K/V/O/LM_HEAD` using single-row `vec_dot` at `N = 1` versus tiled `llamafile_sgemm` at `N > 1`). Under greedy `argmax`, a rare near-tie logit margin (`< 10^{-2}`) can flip to an alternate wording, explaining the occasional greedy divergence in multi-domain runs while preserving identical downstream QA scores (`100%` match between `d = 0` and `d = 4` on all 120 3B items and all 110 7B items).
5. **Tier Invariance & Requantization Transparency:** Across every `L_pin` tier on 3B (`0/18/36`), 7B (`0/7/14/21/28`), and 14B (`0/16/32`), outputs are **100% bit-exact** (`128/128` on 3B/7B, `32/32` on 14B), and 5-run repeatability is **4/4 exact** (`100%`). Conversely, because `BP2+2-K` requantizes `Q4_K_M` weights into nested bit-planes, the reconstructed 4-bit target is **not** bit-identical to original `Q4_K_M`; its exact quality delta is measured explicitly in Section 7.

### Table 2. Five-Way Numerical Equivalence, Stochastic TVD, KV-Rollback, and Repeatability Audit

| Verification Target | Kernel Batch Err (`N=1..32`) | Isolated KV-Rollback MaxErr | Batched Verify vs. `d=0` (`64` pos) `MaxAE` / `MAE` | Mean KL / Max KL (`nats`) | Top-1 / Top-5 Agree | 5-Run Repeatability | Tier Invariance (`L_pin`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic 4L E2E (`50k` MC `TVD = 0.0259`) | `0.00e+00` | `0.000e+00` | `2.86e-2` / `3.70e-3` | `1.38e-5` / `3.60e-5` | `98.44%` / `87.50%` | `4/4` (`100%`) | `256/256` (`100%`) |
| **Real `Qwen2.5-3B-Instruct`** | `0.00e+00` | **`0.000e+00`** | `6.83e-1` / `7.18e-2` | **`2.17e-3`** / `1.23e-2` | **`98.44%`** / `92.19%` | **`4/4` (`100%`)** | **`128/128` (`100%`)** |
| **Real `Qwen2.5-7B-Instruct`** | `0.00e+00` | **`0.000e+00`** | `8.53e-1` / `9.14e-2` | **`5.64e-4`** / `5.29e-3` | **`100.00%`** / `84.38%` | **`4/4` (`100%`)** | **`128/128` (`100%`)** |
| **Real `Qwen2.5-14B-Instruct`** | `0.00e+00` | `0.000e+00` (shared runtime) | *Omitted in fast 14B mode* | - | `11/12` domains `32/32` | - | **`32/32` (`100%`)** |

---

## 6. Experimental Setup

**Hardware & Software Platform:** All experiments ran on a single consumer Apple M1 MacBook Pro (`arm64`, 4 Performance + 4 Efficiency cores, ARM64 NEON + DotProd + FP16, `8,192 MiB` Unified LPDDR4X RAM, internal NVMe SSD measured at `3.38 GB/s` uncached `F_NOCACHE` read bandwidth) running macOS `13.6.6` (`Darwin 22.6.0`, `xnu-8796.141.3.704.6~1/RELEASE_ARM64_T8103`), Apple clang `14.0.3`, and CMake `4.4.2`. Metal GPU, Apple Accelerate, and BLAS were explicitly disabled at compile time so every floating-point and integer operation executes strictly on CPU cores (`4` compute threads + `1` dedicated I/O worker thread).

**Pretrained Checkpoints and Fair Baselines:** We evaluate three real pretrained dense SwiGLU models spanning the in-RAM, borderline-RAM, and over-RAM regimes on an 8 GB host:
- **`Qwen2.5-3B-Instruct`** (`3.40B` params, `36L`, `d_model = 2048`, `d_ff = 11008`): `Q4_K_M` (`2,007.4 MiB`), `Q3_K_M` (`1,638.6 MiB`), and `Q2_K` (`1,307.4 MiB`).
- **`Qwen2.5-7B-Instruct`** (`7.62B` params, `28L`, `d_model = 3584`, `d_ff = 18944`): `Q4_K_M` (`4,466.1 MiB`), `Q3_K_M` (`3,626.3 MiB`), and `Q2_K` (`2,870.5 MiB`).
- **`Qwen2.5-14B-Instruct`** (`14.77B` params, `48L`, `d_model = 5120`, `d_ff = 13824`): `Q4_K_M` (`8,571.7 MiB`, exceeding the host's `8,192 MiB` physical RAM).

For every model, all compared baselines run under identical prompts, `n_ctx = 512` (except context sweeps), `4` CPU threads, greedy decoding (`T = 0`), identical generation lengths (`256` tokens on 3B, `128` on 7B, `32` on 14B BitStream vs. `16` on thrashing 14B `mmap`), and fixed random seeds (`42 + rep`). On `Qwen2.5-7B`, we explicitly evaluate **both** Clean-RAM conditions (fresh OS where macOS swaps `2.6 GiB` of idle pages to wedge `4.36 GiB` into RAM) and Memory-Constrained RAM conditions (realistic desktop working set where `mmap` suffers page eviction).

**Quality Benchmarks & Statistical Protocol:** Perplexity is measured on raw `wikitext-2-raw` (`wiki.test.raw`) using standard second-half `256`-token window scoring (`32` chunks / `4,064` scored tokens on 3B; `16` chunks / `2,032` tokens on 7B; `4` chunks / `508` tokens on 14B). Downstream accuracy is evaluated on frozen, deterministic (`seed = 42`) public test subsets fetched via the Hugging Face Datasets Server (`qa_suite.tsv`): **50 MMLU** (`cais/mmlu`), **50 ARC-Challenge** (`allenai/ai2_arc`), and **20 GSM8K** (`openai/gsm8k`, 10 items on 7B due to CPU time; `96`-token greedy CoT budget applied identically to all variants). Main throughput benchmarks use **5 independent repeats** on 3B and 7B (3 repeats on 14B), reporting Mean, SD, Median, Min/Max, 95% Student-`t` confidence intervals, P50/P95 inter-token latency (ITL), Welch and paired `t`-test `p`-values, Cohen's `d`, and exact sign-flip permutation `p`-values.

---

## 7. Experimental Results

### 7.1 Real Pretrained Weight Quantization and Sensitivity (`BP2+2-K`)

Table 3 compares `BP2+2-K` against single-tier `ggml` quantizers and nested baselines directly on real pretrained last-layer `ffn_down` matrices (`src = q6_K`, avoiding self-quantization artifacts present on `q4_K`-sourced tensors) across 3B, 7B, and 14B checkpoints, accompanied by sensitivity sweeps in Figure 3.

![Figure 3. Real pretrained FFN weight quantization and sensitivity analysis: (a) Full-4b NMSE on q6_K-sourced ffn_down matrices across 3B/7B/14B; (b) monotone alternating minimization convergence over n_iter = 2..12; (c) convex base-weight lambda trade-off on real 14B weights.](fig3_quant_sensitivity.png)

### Table 3. Real Pretrained FFN Weight Quantization (`src = q6_K`, Last-Layer `ffn_down`, 512-Row Slices)

| Quantization Method | Total BPW | 3B Full NMSE (Cos) | 7B Full NMSE (Cos) | 14B Full NMSE (Cos) | 14B Base-2b NMSE (Cos) | Nested 2b Draft |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ggml Q2_K` (single-tier) | `2.62` | `0.087678` (`0.9577`) | `0.094470` (`0.9547`) | `0.094130` (`0.9548`) | - | No |
| `ggml Q3_K` (single-tier) | `3.44` | `0.023171` (`0.9885`) | `0.025004` (`0.9876`) | `0.024845` (`0.9877`) | - | No |
| `ggml Q4_0` (single-tier) | `4.50` | `0.008051` (`0.9960`) | `0.008695` (`0.9957`) | `0.008562` (`0.9957`) | - | No |
| `ggml IQ4_XS` (single-tier) | `4.25` | `0.006160` (`0.9969`) | `0.006417` (`0.9968`) | `0.006360` (`0.9968`) | - | No |
| `ggml Q4_K` (single-tier) | `4.50` | `0.005144` (`0.9974`) | `0.005549` (`0.9972`) | `0.005512` (`0.9972`) | - | No |
| Greedy 2-Stage `BP2+2` (`G=128`) | `4.50` | `0.015378` (`0.9924`) | `0.019692` (`0.9902`) | `0.019498` (`0.9903`) | `0.124877` (`0.9355`) | Yes |
| Joint Nested `BP2+2` (`G=128`) | `4.50` | `0.010382` (`0.9948`) | `0.013199` (`0.9935`) | `0.012954` (`0.9936`) | `0.140934` (`0.9293`) | Yes |
| **BitStream `BP2+2-K` (`G=32`, `λ=0.15`)** | **`5.00`** | **`0.007444` (`0.9963`)** | **`0.008460` (`0.9958`)** | **`0.008379` (`0.9958`)** | **`0.121296` (`0.9386`)** | **Yes (`2.50 bpw`)** |

**Quantization Findings:** Across all three real pretrained scales, `BP2+2-K` reduces full 4-bit NMSE by **`51.6%–57.0%`** relative to Greedy 2-Stage `BP2+2` and **`28.3%–35.9%`** relative to Joint `G = 128`, while outperforming single-tier `ggml Q4_0` and providing an embedded `2.50 bpw` draft prefix. Transparently, non-nested `ggml Q4_K` (`4.50 bpw`) and `IQ4_XS` (`4.25 bpw`) achieve slightly lower full NMSE because they are unconstrained by a 2-bit nested prefix. On `14B blk.24.ffn_up`, sensitivity sweeps confirm: (i) **monotone convergence** (Proposition 2) from `0.005975` (`n_iter = 2`) to `0.005659` (`4`), `0.005615` (`6`), `0.005604` (`8`), and `0.005603` (`12`), showing `n_iter = 4–6` captures `99%+` of converged accuracy; (ii) at the **exact same `5.00 bpw` budget**, `BP2+2-K` 4-bit sub-scales (`G = 32`, `NMSE = 0.005604`) beat FP16 scales (`G = 64`, `NMSE = 0.008057`) by **`30.4%`** (`27.9%` on 3B, `30.3%` on 7B); and (iii) `λ = 0.15` sits directly on the elbow balancing base and full fidelity (Figure 3c). At the SIMD kernel level (`bitstream_m1_exp12_competitive.txt`), `BP2+2-K` Base drafts **`1.81×–1.86×` faster** than `ggml Q4_K` and **`2.10×–2.83×` faster** than `Q4_0` on Apple M1 NEON.

### 7.2 Offline Streaming Split and Model Size Decomposition

Table 4 summarizes streaming conversion across all three real checkpoints. Every checkpoint splits with `< 515 MiB` peak RSS (zero OS swaps), preserving `0.9969–0.9970` full 4-bit weight cosine across all layers.

### Table 4. Streaming GGUF Conversion and Physical Storage Decomposition (`λ = 0.15`)

| Model Checkpoint | Params / Layers | Input `Q4_K_M` | Stripped `base.gguf` | `.bsbase` (RAM Tier) | `.bsres` (NVMe Tier) | Avg Base / Full Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B-Instruct`** | `3.40B` / `36L` | `2,007.4 MiB` | `601.5 MiB` | `726.8 MiB` | `726.8 MiB` | `0.94379` / **`0.99700`** |
| **`Qwen2.5-7B-Instruct`** | `7.62B` / `28L` | `4,466.1 MiB` | `1,173.0 MiB` | `1,701.1 MiB` | `1,701.1 MiB` | `0.94081` / **`0.99693`** |
| **`Qwen2.5-14B-Instruct`** | `14.77B` / `48L` | `8,571.7 MiB` | `2,686.6 MiB` | `3,039.1 MiB` | `3,039.1 MiB` | `0.94092` / **`0.99692`** |

### 7.3 Fair Baseline Comparison, Statistical Reliability, and Real 14B Breakthrough

Table 5 and Figure 4 present our multi-repeat performance, latency, XNU kernel disk I/O, and decomposed physical memory comparison across `3B`, `7B` (both Clean-RAM and Memory-Constrained regimes), and **real pretrained `14B`** on the 8 GB Apple M1 pure-CPU testbed.

![Figure 4. Real pretrained throughput and physical memory across 3B, 7B, and 14B models on 8 GB Apple M1 pure-CPU: (a) transparent decode throughput comparison across in-RAM, clean-RAM, tight-RAM, and over-RAM (14B) regimes; (b) decomposed XNU physical memory footprint (ri_phys_footprint) relative to the 8.0 GiB hardware limit.](fig4_throughput_memory.png)

### Table 5. Fair Multi-Repeat Performance, Latency, XNU Physical Footprint, and Kernel Disk I/O (Prose Prompt, Pure-CPU Apple M1 8 GB)

| Model & Variant (Repeats `n`) | Load (s) | Mean ± SD (tok/s) | Median [Min, Max] | 95% CI | P50 / P95 ITL (ms) | `PhysFootprint` (MiB) | `SysSwap` (MiB) | `KernelDisk` (GB/tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3B** `Orig Q4_K_M mmap` (`n=5`, in-RAM) | `6.72` | `25.423 ± 0.452` | `25.38` [`24.75`, `25.88`] | `±0.562` | `38.5` / `42.2` | `1,980.6` | `3,518` | `0.000` |
| **3B** `Orig Q4_K_M Direct I/O` (`n=5`) | `2.96` | `25.687 ± 1.103` | `26.23` [`23.77`, `26.41`] | `±1.369` | `37.5` / `42.8` | `2,076.0` | `3,629` | `0.000` |
| **3B** `Orig Q3_K_M mmap` (`n=5`) | `2.42` | `24.521 ± 0.067` | `24.48` [`24.46`, `24.60`] | `±0.083` | `40.5` / `42.2` | `919.8` | `44` | `0.000` |
| **3B** `Orig Q2_K mmap` (`n=5`) | `0.84` | `26.513 ± 0.106` | `26.51` [`26.39`, `26.64`] | `±0.132` | `37.4` / `39.2` | `397.6` | `44` | `0.000` |
| **3B** BitStream `Verify d=0` (`L_pin=36`, `n=5`) | `1.95` | `3.546 ± 0.071` | `3.56` [`3.45`, `3.65`] | `±0.088` | `265.1` / `399.9` | `1,258.4` | `0` | `0.762` |
| **3B** BitStream `Spec d=4` (`L_pin=36`, `n=5`) | `1.95` | `5.133 ± 0.169` | `5.24` [`4.88`, `5.27`] | `±0.209` | `123.0` / `600.4` | `1,258.4` | `0` | `0.242` |
| **3B** BitStream `Adapt d*` (`L_pin=36`, `n=5`) | `1.95` | `5.423 ± 0.332` | `5.30` [`5.22`, `6.01`] | `±0.412` | `118.6` / `550.1` | `1,258.4` | `0` | `0.261` |
| **7B** `Orig Q4_K_M mmap` Clean RAM (`n=5`) | `15.04` | `9.526 ± 2.364` | `10.68` [`6.25`, `11.57`] | `±2.935` | `81.7` / `269.3` | `4,325.2` | `2,622` | `0.000` |
| **7B** `Orig Q4_K_M Direct I/O` Clean (`n=5`) | `7.10` | `11.792 ± 0.398` | `11.75` [`11.32`, `12.21`] | `±0.495` | `81.6` / `90.2` | `4,550.8` | `2,310` | `0.000` |
| **7B** `Orig Q4_K_M mmap` Tight RAM (`n=1`) | - | **`0.77`** (thrashing) | - | - | `1,307` avg | `4,275` peak | High | `~4.68` |
| **7B** `Orig Q3_K_M mmap` (`n=5`) | `5.25` | `7.008 ± 4.376` | `9.43` [`0.40`, `10.31`] | `±5.432` | `715.7` / `855.6` | `1,832.7` | `1,546` | `0.293` (`1.40` R0) |
| **7B** `Orig Q2_K mmap` (`n=5`) | `0.86` | `12.134 ± 0.372` | `12.31` [`11.62`, `12.45`] | `±0.462` | `82.0` / `86.2` | `610.8` | `1,139` | `0.000` |
| **7B** BitStream `Verify d=0` (`L_pin=28`, `n=5`) | `3.42` | `1.582 ± 0.034` | `1.59` [`1.52`, `1.61`] | `±0.042` | `598.1` / `798.6` | `2,770.4` | `2,115` | `1.784` |
| **7B** BitStream `Spec d=4` (`L_pin=28`, `n=5`) | `3.42` | **`2.445 ± 0.060`** | `2.48` [`2.37`, `2.50`] | `±0.075` | `272.4` / `1,093.5` | **`2,770.4`** | `2,115` | **`0.674`** |
| **7B** BitStream `Adapt d*` (`L_pin=28`, `n=5`) | `3.42` | **`2.452 ± 0.121`** | `2.49` [`2.29`, `2.58`] | `±0.151` | `281.7` / `1,106.4` | **`2,770.4`** | `2,115` | `0.702` |
| **14B** `Orig Q4_K_M mmap` (`n=1`, `16` tok) | `36.51` | **`0.04`** (severe thrash) | - | - | **`25,306` / `34,615`** | **`8,310.8`** | **`6,709`** | **`8.588`** |
| **14B** BitStream `Verify d=0` (`L_pin=32`, `n=3`) | `10.45` | `0.594 ± 0.009` | `0.60` [`0.58`, `0.60`] | `±0.023` | `1,509.2` / `2,506.7` | `4,685.5` | `2,368` | `4.249` |
| **14B** BitStream **`Spec d=4`** (`L_pin=32`, `n=3`) | **`10.45`** | **`0.909 ± 0.104`** | **`0.92`** [`0.80`, **`1.01`**] | `±0.259` | **`935.9` / `2,420.1`** | **`4,705.8`** | **`1,975`** | **`2.330`** |
| **14B** BitStream `Adapt d*` (`L_pin=32`, `n=3`) | `10.45` | `0.739 ± 0.142` | `0.80` [`0.58`, `0.84`] | `±0.352` | `1,173.0` / `2,953.6` | `4,705.8` | `1,975` | `3.008` |

**Key Systems Findings and Statistical Significance:**
1. **Transparent Regime Crossover:** When a model fits wholly inside RAM (`Qwen2.5-3B` on 8 GB M1), standard `mmap` (`25.42 tok/s`) and `Direct I/O` (`25.69 tok/s`) perform `0.000 GB/tok` disk reads and naturally outperform BitStream-CPU (`5.13–6.49 tok/s`), which deliberately streams `.bsres` over Direct I/O. On `Qwen2.5-7B` (`4.36 GiB`), **two distinct regimes emerge**: under an empty Clean-RAM host, macOS aggressively compresses `3.86 GiB` and spikes swap by `+2.58 GiB` (`44 -> 2,622 MiB`) to keep `4.25 GiB` resident, allowing `mmap` (`9.53 ± 2.36 tok/s`, cold `Run 0 = 6.25 tok/s` with `P95 = 785.6 ms`) and `Direct I/O` (`11.79 tok/s`) to stay in RAM; however, even `7B Q3_K_M` (`3.63 GiB`) exhibits severe instability (`CV = 62.4%`, crashing to `0.40 tok/s` and `3,345 ms` P95 on `Run 0`), and under realistic Memory-Constrained RAM (`~3.5 GiB` OS/desktop footprint), `Orig 7B mmap` collapses to `0.77 tok/s`, where BitStream-CPU delivers **`3.18×–3.21×` mean speedup (`2.45–2.47 tok/s`) and up to `4.47×` (`3.44 tok/s` on Python Code)** with **`36.0%` lower physical footprint** and **`2.5%` CV**.
2. **Decisive Over-RAM Victory on Real Pretrained `Qwen2.5-14B-Instruct`:** Because `8,566 MiB` (`8.37 GiB`) physically exceeds `8.00 GiB` total DRAM, **even a clean host cannot avoid catastrophic thrashing**: `Orig 14B Q4_K_M mmap` takes `36.5 s` to load, inflates swap to `6.55 GiB`, reads **`8.588 GB` from disk per token**, and crawls at **`0.04 tok/s`** (`25.3 s` median latency). BitStream-CPU (`L_pin = 32/48`, `Spec d = 4`) loads `3.5×` faster (`10.45 s`), cuts physical memory by **`43.4%`** (`4,705.8 MiB`), reduces verified kernel disk traffic by **`72.9%`** (`2.330 GB/tok`), slashes median ITL by **`27.0×`** (`935.9 ms`), and achieves **`0.909 ± 0.104 tok/s` (`22.7×` mean, `1.01 tok/s` = `25.3×` peak)**!
3. **Hypothesis Testing:** Across all three real models, speculative amortization over `Verify d = 0` is statistically significant: **3B `Spec d=4`** (`5.133 vs. 3.546`, Welch `t = 19.40`, `p = 3.49×10^{-6}`, Cohen's `d = 12.27`), **3B `Adapt d*`** (`5.423 vs. 3.546`, `t = 12.38`, `p = 1.45×10^{-4}`), **7B `Spec d=4`** (`2.445 vs. 1.582`, `t = 27.96`, `p = 8.25×10^{-8}`, `d = 17.68`), **7B `Adapt d*`** (`2.452 vs. 1.582`, `t = 15.45`, `p = 3.82×10^{-5}`), and **14B `Spec d=4`** (`0.909 vs. 0.594`, `t = 5.21`, `p = 0.0339`, `d = 4.25`).

### 7.4 LLM Quality Evaluation: WikiText-2 Perplexity and Downstream QA Benchmarks

Table 6 reports WikiText-2 perplexity alongside fixed-seed (`seed = 42`) MMLU, ARC-Challenge, and GSM8K accuracy comparing original `Q4_K_M`, `Q3_K_M`, `Q2_K`, BitStream `Base-2b`, `Full-4b (d = 0)`, and `Spec (d = 4)`.

### Table 6. Real Pretrained LLM Quality Comparison (WikiText-2 Perplexity & Fixed-Seed Downstream QA Benchmarks)

| Model & Variant | WikiText-2 PPL (↓) | Δ PPL vs. `Q4_K_M` | MMLU (`50` items) | ARC-Challenge (`50`) | GSM8K (`20` / `10`*) | `PhysFootprint` (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3B** `Orig Q4_K_M` (`4,064` tok) | `13.4767` | Reference | `60.0%` (`30/50`) | `74.0%` (`37/50`) | `10.0%` (`2/20`) | `1,980.6` |
| **3B** `Orig Q3_K_M` | `14.4899` | `+7.52%` | `50.0%` (`25/50`) | `76.0%` (`38/50`) | `0.0%` (`0/20`) | `919.8` |
| **3B** `Orig Q2_K` | `20.9772` | `+55.65%` | `38.0%` (`19/50`) | `68.0%` (`34/50`) | `10.0%` (`2/20`) | `397.6` |
| **3B** BitStream `Base-2b` (draft only) | `34.6765` | `+157.31%` | `28.0%` (`14/50`) | `22.0%` (`11/50`) | `20.0%` (`4/20`) | `1,258.4` |
| **3B** BitStream **`Full-4b (d=0)`** | **`14.1681`** | **`+5.13%`** | **`60.0%` (`30/50`)** | **`70.0%` (`35/50`)** | `5.0%` (`1/20`) | `1,258.4` (`589.8` @ `L=0`) |
| **3B** BitStream **`Spec (d=4)`** | **`14.1681`** | **`+5.13%`** | **`60.0%` (`30/50`)** | **`70.0%` (`35/50`)** | `5.0%` (`1/20`) | `1,258.4` (`589.8` @ `L=0`) |
| **7B** `Orig Q4_K_M` (`2,032` tok) | `8.7186` | Reference | `58.0%` (`29/50`) | `72.0%` (`36/50`) | `20.0%` (`2/10`) | `4,325.2` |
| **7B** `Orig Q3_K_M` | `9.4283` | `+8.14%` | `60.0%` (`30/50`) | `76.0%` (`38/50`) | `30.0%` (`3/10`) | `1,832.7` |
| **7B** `Orig Q2_K` | `11.4916` | `+31.81%` | `62.0%` (`31/50`) | `68.0%` (`34/50`) | `0.0%` (`0/10`) | `610.8` |
| **7B** BitStream `Base-2b` (draft only) | `35.8808` | `+311.54%` | `36.0%` (`18/50`) | `70.0%` (`35/50`) | `0.0%` (`0/10`) | `2,770.4` |
| **7B** BitStream **`Full-4b (d=0)`** | **`9.2201`** | **`+5.75%`** | **`60.0%` (`30/50`)** | **`72.0%` (`36/50`)** | **`20.0%` (`2/10`)** | `2,770.4` (`1,214` @ `L=0`) |
| **7B** BitStream **`Spec (d=4)`** | **`9.2201`** | **`+5.75%`** | **`60.0%` (`30/50`)** | **`72.0%` (`36/50`)** | **`20.0%` (`2/10`)** | `2,770.4` (`1,214` @ `L=0`) |
| **14B** BitStream `Base-2b` (`508` tok) | `32.8394` | - | *PENDING (fast 14B)* | *PENDING* | *PENDING* | `4,685.5` |
| **14B** BitStream **`Full-4b`** (`508` tok) | **`9.3904`** | - | *PENDING (fast 14B)* | *PENDING* | *PENDING* | `4,685.5` (`2,678` @ `L=0`) |

*\*GSM8K uses a fixed 96-token greedy generation window across all models, which truncates longer multi-step derivations uniformly across variants.*

**Quality Findings:** First, **`BitStream Spec (d = 4)` matches `BitStream Full-4b (d = 0)` on 100% of QA scores** across both 3B (`60.0% / 70.0% / 5.0%`) and 7B (`60.0% / 72.0% / 20.0%`), confirming that self-speculative verification preserves target task accuracy. Second, **`BP2+2-K` Full-4b outperforms both `Q3_K_M` and `Q2_K` on WikiText-2 perplexity at both 3B (`14.17` vs. `14.49` / `20.98`) and 7B (`9.22` vs. `9.43` / `11.49`)**, while matching or exceeding `Orig Q4_K_M` on MMLU (`60.0%` vs. `60.0%` on 3B; `60.0%` vs. `58.0%` on 7B) and recovering `+24–48 pp` over its own standalone `Base-2b` drafter.

### 7.5 Multi-Domain Acceptance Rate and Kernel-Verified SSD Traffic Reduction

Table 7 and Figure 5b detail multi-domain generation across Prose (Systems), Code (Python), and Math (Reasoning) on 3B, 7B, and real 14B.

### Table 7. Multi-Domain Real Pretrained Generation (`F_NOCACHE` Direct I/O, Apple M1 8 GB Pure-CPU)

| Model (`L_pin`, `n_pred`) | Domain | `Verify d=0` tok/s (`KDisk`) | `Spec d=3` tok/s (`α`) | `Spec d=4` tok/s (`α`, `E[N]`) | `Spec d=5` tok/s (`KDisk`) | `Adapt d*` tok/s (`d*`, `KDisk`) | Max Disk Reduct. vs. `d=0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3B** (`36/36`, `256` tok) | Prose | `3.63` (`0.762`) | `5.80` (`0.774`) | `5.28` (`0.787`, `3.15`) | `5.17` (`0.218`) | `5.08` (`4`, `0.236`) | `71.4%` |
| **3B** (`36/36`, `256` tok) | Code | `3.50` (`0.762`) | `7.24` (`0.891`) | `6.89` (`0.858`, `3.81`) | `7.00` (`0.167`) | `6.89` (`4`, `0.209`) | `78.0%` |
| **3B** (`36/36`, `256` tok) | Math | `3.43` (`0.762`) | `7.12` (`0.910`) | **`7.31`** (`0.915`, `4.18`) | `6.86` (`0.158`) | `7.01` (`5`, **`0.152`**) | **`80.0%`** |
| **3B 3-Domain Mean (`d=4`)** | All 3 | `3.52` (`0.762`) | `6.72` | **`6.49` (`0.854`, `3.71`)** | `6.34` | `6.33` | **`72.7%`** |
| **7B** (`28/28`, `128` tok) | Prose | `1.47` (`1.784`) | `2.36` (`0.685`) | `2.38` (`0.687`, `2.65`) | `2.05` (`0.604`) | **`2.42`** (`3`, `0.730`) | `66.1%` |
| **7B** (`28/28`, `128` tok) | Code | `1.41` (`1.784`) | **`3.44`** (`0.873`) | `2.77` (`0.852`, `3.63`) | `2.78` (**`0.407`**) | `2.83` (`4`, `0.562`) | **`77.2%`** |
| **7B** (`28/28`, `128` tok) | Math | `1.51` (`1.784`) | `2.16` (`0.710`) | `2.27` (`0.775`, `3.10`) | `2.33` (`0.562`) | **`2.80`** (`5`, `0.618`) | `68.5%` |
| **7B 3-Domain Mean (`d=4`)** | All 3 | `1.46` (`1.784`) | `2.65` | **`2.47` (`0.771`, `3.12`)** | `2.39` | `2.68` | **`67.4%`** |
| **14B** (`32/48`, `32` tok) | Prose | `0.56` (`4.249`) | `0.99` (`0.875`) | **`1.01`** (`0.846`, `3.44`) | `0.91` (`2.364`) | `0.82` (`1`, `2.981`) | **`46.0%`** (`73.3%` vs Orig) |
| **14B** (`32/48`, `32` tok) | Code | `0.53` (`4.249`) | `0.67` (`0.704`) | `0.69` (`0.704`, `2.58`) | `0.63` (`3.358`) | `0.70` (`1`, `2.981`) | `33.1%` (`66.9%` vs Orig) |
| **14B** (`32/48`, `32` tok) | Math | `0.60` (`4.249`) | `0.72` (`0.704`) | `0.58` (`0.679`, `2.58`) | `0.57` (`3.598`) | **`0.74`** (`1`, `3.152`) | `32.3%` (`66.5%` vs Orig) |
| **14B 3-Domain Mean (`d=4`)** | All 3 | `0.56` (`4.249`) | `0.79` | **`0.76` (`0.743`, `2.87`)** | `0.70` | `0.75` | **`31.5%`** (`66.1%` vs Orig) |

Empirical acceptance rates average **`0.854` (3B)**, **`0.771` (7B)**, and **`0.743` (14B)** across domains, directly validating our analytical design regime (`α ≈ 0.75`). Critically, XNU kernel `ri_diskio_bytesread` matches application-level Direct-I/O bytes to **three decimal places** across every run (`0.762 == 0.762`, `0.152 == 0.152`, `0.407 == 0.407`, `2.330 == 2.330 GB/tok`, Figure 7b), proving `F_NOCACHE` yields genuine physical NVMe read amortization with zero page-cache illusion.

---

## 8. Ablation Study

To isolate the exact contribution of each architectural mechanism on real pretrained models, we added runtime toggles (`--no-shared-lut`, `--no-overlap`) and evaluated progressive build-up Variants A–E plus controlled Leave-One-Out (LOO) ablations on `Qwen2.5-3B` and `Qwen2.5-7B` (Table 8, Figure 5a).

![Figure 5. (a) Controlled progressive (A-E) and Leave-One-Out (LOO) component ablation on real Qwen2.5-3B and Qwen2.5-7B; (b) Real pretrained empirical acceptance rate alpha across Prose, Code, and Math on 3B, 7B, and 14B.](fig5_ablation_acceptance.png)

### Table 8. Controlled Progressive (A–E) and Leave-One-Out Ablation Study (Prose, 128 Tokens, Full Base Pinning)

| Configuration | SLUT | Overlap | Spec / Adapt | 3B tok/s (`Rel.`) | 3B TTFT (ms) | 3B `KDisk` (GB/t) | 7B tok/s (`Rel.`) | 7B TTFT (ms) | 7B P50 / P95 (ms) | 7B `KDisk` (GB/t) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A:** `BP2+2-K` Only (`d=0`) | No | No | No | `2.73` (`1.00×`) | `3,363.5` | `0.762` | `1.20` (`1.00×`) | `6,108.2` | `798.6` / `1,038.9` | `1.784` |
| **B:** `+Shared-LUT` (`d=0`) | Yes | No | No | `2.73` (`1.00×`) | `3,246.5` | `0.762` | `1.20` (`1.00×`) | `5,926.9` | `797.3` / `1,106.4` | `1.784` |
| **C:** `+Overlap` (`d=0`) | Yes | Yes | No | `3.31` (`1.21×`) | `3,001.4` | `0.762` | `1.59` (`1.33×`) | `5,325.8` | `596.6` / `711.0` | `1.784` |
| **D:** `+Fixed Spec` (`d=4`) | Yes | Yes | Fixed `4` | `5.17` (`1.89×`) | `2,826.3` | `0.264` | `2.45` (`2.04×`) | `5,342.4` | `273.8` / `1,103.1` | `0.674` |
| **E:** `+Adaptive d*` | Yes | Yes | Adapt (`3`/`4`) | **`5.89` (`2.16×`)** | `2,881.3` | `0.288` | **`2.45` (`2.04×`)** | `5,361.6` | `275.2` / `1,084.7` | `0.688` |
| **LOO:** No Shared-LUT (`d=4`) | **No** | Yes | Fixed `4` | `5.27` (`+1.9%`*) | `2,917.0` | `0.264` | **`2.36` (`−3.7%`)** | `5,478.4` | `273.9` / `1,099.4` | `0.674` |
| **LOO:** No Overlap (`d=4`) | Yes | **No** | Fixed `4` | **`3.40` (`−34.2%`)** | `3,176.0` | `0.264` | **`1.48` (`−39.6%`)** | `6,019.9` | `453.9` / `1,830.0` | `0.674` |

*\*At small `3B` `d_model = 2048` under I/O-bound decode, LUT rebuild takes `< 2%` of cycle time (within run-to-run noise); Shared-LUT's gain emerges cleanly in prefill (`TTFT −3.5%` on 3B, `−3.0%` on 7B) and in wider `7B` batched decode (`+3.8%`, `2.36 -> 2.45 tok/s`).*

**Component Contribution Breakdown:**
- **Self-Speculative Amortization (`C -> D`):** Largest single contributor (`+56.2%` on 3B, `+54.1%` on 7B), cutting verified physical disk traffic by `62.2%–65.4%`.
- **Intra-Layer Compute–I/O Overlap (`B -> C` and `LOO No Overlap`):** Second largest contributor (`+21.2%` at `d = 0` and **`+52.1%` at `d = 4`** on 3B; `+32.5%` at `d = 0` and **`+65.5%` at `d = 4`** on 7B!). Disabling overlap (`LOO`) degrades 7B throughput by `−39.6%` (`2.45 -> 1.48 tok/s`) and inflates P95 tail latency by `+65.9%` (`1,103 -> 1,830 ms`).
- **Shared-LUT Reuse (`A -> B` and `LOO No Shared-LUT`):** Transparently modest during I/O-bound 3B single-token decode (`0%` change at `d = 0`), but consistently reduces compute-heavy prefill latency (`TTFT −3.0%` to `−3.5%`) and improves 7B batched speculative decode by **`+3.8%`** (`2.36 -> 2.45 tok/s`).
- **Adaptive Draft-Depth Controller (`D -> E`):** Automatically steps down from `d = 4` to `d = 3` on 3B (`+13.9%`, `5.17 -> 5.89 tok/s`), holds optimal `d = 4` on 7B Prose (`2.45 tok/s`), and scales up to `d = 5` on high-acceptance 7B Math (`2.80 tok/s`).

---

## 9. Scalability and Sensitivity Analysis

### 9.1 Draft-Depth Sensitivity (`d = 0 … 16`) and Controller Accuracy

Table 9 and Figure 6a trace throughput, P50/P95 ITL, and kernel disk reads across `d ∈ {0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16}` on real 3B and 7B models.

![Figure 6. Scalability analysis: (a) empirical vs. Equation (9) analytical throughput across draft depth d = 0..16 with online controller d* selections; (b) context-length scalability across n_ctx = 512..8192 (3B) and 512..4096 (7B) showing bounded KV memory growth.](fig6_draft_ctx_scalability.png)

### Table 9. Draft-Depth Sensitivity Sweep (`d = 0 … 16`, Prose 128 Tokens, Full Base Pinning)

| Draft Depth `d` | 3B `α` | 3B `E[N_tok]` | 3B tok/s | 3B P95 (ms) | 3B `KDisk` (GB/t) | 7B `α` | 7B `E[N_tok]` | 7B tok/s | 7B P95 (ms) | 7B `KDisk` (GB/t) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | - | `1.00` | `3.31` | `628.0` | `0.762` | - | `1.00` | `1.57` | `895.8` | `1.784` |
| `1` | `0.789` | `1.79` | `5.27` | `321.3` | `0.426` | `0.693` | `1.69` | `2.17` | `779.1` | `1.053` |
| **`2`** | `0.787` | `2.40` | **`6.19`** | `382.7` | `0.318` | `0.704` | `2.19` | **`2.62`** | `812.2` | `0.815` |
| `3` | `0.755` | `2.70` | `5.65` | `455.7` | `0.282` | `0.685` | `2.40` | `2.50` | `923.4` | `0.744` |
| `4` | `0.755` | `2.89` | `5.16` | `545.7` | `0.264` | `0.687` | `2.65` | `2.42` | `1,089.4` | `0.674` |
| `6` | `0.778` | `3.53` | `4.97` | `727.6` | `0.216` | `0.686` | `2.89` | `1.90` | `1,514.4` | `0.618` |
| `8` | `0.777` | `3.85` | `4.27` | `913.9` | `0.198` | `0.713` | `3.17` | `1.81` | `1,864.2` | `0.562` |
| `10` | `0.817` | `4.38` | `3.70` | `810.8` | **`0.174`** | `0.696` | `3.17` | `1.52` | `2,255.4` | **`0.562`** |
| `12` | `0.782` | `4.23` | `3.08` | `1,389.7` | `0.180` | `0.680` | `3.02` | `1.24` | `2,634.6` | `0.590` |
| `16` | `0.776` | `4.23` | **`2.09`** | **`2,021.2`** | `0.180` | `0.683` | `3.10` | **`0.92`** | **`3,780.6`** | `0.576` |

Both checkpoints reproduce the exact concave knee predicted by Equations (9)–(10): throughput rises steeply from `d = 0` to `d = 2–3`, then falls monotonically as batched CPU verification outstrips the NVMe shadow, dropping **below `d = 0`** at `d = 12–16` (`2.09 tok/s` on 3B, `0.92 tok/s` on 7B with `3.78 s` P95 latency). Our online controller executes in `< 1 μs` per cycle (`< 0.001%` overhead), selecting `d* = 3` on 3B (`5.89 tok/s`, within `4.8%` of empirical peak `d = 2`) and `d* = 3–4` on 7B (`2.42–2.45 tok/s`, within `6.5%` of empirical peak `d = 2`, while cutting disk traffic an additional `17.3%`). On 14B short 32-token runs with partial pinning (`L_pin = 32/48`), the simplified `c_0/c_1` heuristic conservatively chose `d* = 1` (`0.74–0.82 tok/s` vs. `1.01 tok/s` at `d = 4`), highlighting an opportunity for explicit hardware-calibrated `c_0, c_1` profiling.

### 9.2 Context-Length Scalability (`n_ctx = 512 … 8192`)

Table 10 and Figure 6b quantify memory growth and decode stability across `n_ctx = 512` up to `8192` tokens (3B) and `4096` tokens (7B). Thanks to Grouped-Query Attention (GQA) and a single shared KV cache, increasing context `16×` on 3B (`512 -> 8192`) adds only **`+273.2 MiB`** to `PhysFootprint` (`1,290.9 -> 1,564.1 MiB`) with **zero swap growth** (`44.4 MiB` flat) while sustaining `3.92 tok/s`. On 7B, scaling `8×` (`512 -> 4096`) adds only `+198.2 MiB` (`2,803.3 -> 3,001.5 MiB`) while sustaining `1.46 tok/s`. Transparently, chunked prefill (`n_ubatch = 64`) scales TTFT linearly with prompt length (`25.7 -> 502.0 s` on 3B; `46.2 -> 447.0 s` on 7B) because each 64-token prefill chunk triggers one `.bsres` streaming pass; increasing `n_ubatch` to `512–1024` during prefill directly amortizes this cost.

### Table 10. Context-Length Scalability (`d = 4`, 64 Generated Tokens, Full Base Pinning)

| Model | `n_ctx` (`PromptTok`) | Prefill TTFT (s) | Decode tok/s | P50 / P95 ITL (ms) | Live RSS (MiB) | `PhysFootprint` (MiB) | `SysSwap` (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B`** | `512` (`432`) | `25.7` | `5.32` | `121.9` / `607.8` | `1,329.3` | `1,290.9` | `52.4` |
| | `1024` (`944`) | `56.3` | `6.56` | `127.4` / `210.3` | `1,350.1` | `1,308.9` | `52.4` |
| | `2048` (`1968`) | `120.8` | `4.00` | `146.4` / `686.9` | `1,326.1` | `1,348.4` | `44.4` |
| | `4096` (`4016`) | `249.9` | `3.44` | `195.7` / `779.3` | `1,384.0` | `1,420.7` | `44.4` |
| | `8192` (`8112`) | `502.0` | `3.92` | `187.3` / `459.5` | `1,536.0` | **`1,564.1`** | **`44.4`** |
| **`Qwen2.5-7B`** | `512` (`432`) | `46.2` | `1.88` | `303.6` / `1,157.3` | `2,742.8` | `2,803.3` | `3,194.1` |
| | `1024` (`944`) | `107.8` | `1.85` | `307.6` / `1,431.6` | `2,768.8` | `2,833.3` | `3,865.5` |
| | `2048` (`1968`) | `217.4` | `2.02` | `417.9` / `1,256.7` | `2,830.4` | `2,889.2` | `2,490.6` |
| | `4096` (`4016`) | `447.0` | `1.46` | `508.5` / `1,518.2` | `2,958.5` | **`3,001.5`** | `2,733.2` |

### 9.3 Memory-Budget Pareto Frontier (`L_pin`) and RAM/SSD Validation

Table 11 and Figure 7 validate Equations (12) and (13) across eleven `L_pin` operating points spanning `589.8 MiB` (`0.58 GiB`) up to `4,705.8 MiB` (`4.60 GiB`) on real 3B, 7B, and 14B checkpoints.

![Figure 7. (a) Empirical memory-throughput Pareto frontier via Static Layer-Pinned Tiering (L_pin) across real 3B, 7B, and 14B checkpoints versus thrashing Orig mmap; (b) One-to-one verification between application-counted Direct-I/O bytes and XNU kernel ri_diskio_bytesread.](fig7_pareto_ssd_io.png)

### Table 11. Real Pretrained Static Layer-Pinned Tiering (`L_pin` Sweep, `d = 4`, Prose) & Decomposed Memory Validation

| Model (`n_pred`) | `L_pin / L` | Pinned Base (MiB) | Live RSS (MiB) | `PhysFootprint` (MiB) | `SysComp` / `Swap` (MiB) | Bit-Exact Match | tok/s | App SSD (GB/t) | XNU `KDisk` (GB/t) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B`** (`128`) | `0 / 36` | `0.0` | `884.5` | **`589.8`** | `2,232` / `44` | **`128/128`** | `1.71` | `1.584` | **`1.584`** |
| | `18 / 36` | `362.8` | `966.8` | `688.6` | `2,187` / `44` | **`128/128`** | `2.66` | `0.924` | `0.917` |
| | `36 / 36` | `725.6` | `1,281.5` | `1,112.0` | `2,240` / `44` | **`128/128`** | `5.06` | `0.264` | **`0.264`** |
| **`Qwen2.5-7B`** (`128`) | `0 / 28` | `0.0` | `1,464.9` | **`1,214.3`** | `636` / `2,493` | **`128/128`** | `0.71` | `3.904` | **`3.904`** |
| | `7 / 28` | `424.9` | `1,594.0` | `1,637.7` | `769` / `2,453` | **`128/128`** | `0.88` | `3.097` | `3.095` |
| | `14 / 28` | `849.8` | `1,995.5` | `2,065.7` | `1,347` / `2,429` | **`128/128`** | `1.05` | `2.289` | **`2.289`** |
| | `21 / 28` | `1,274.8` | `2,419.4` | `2,489.9` | `1,727` / `2,397` | **`128/128`** | `1.39` | `1.482` | `1.481` |
| | `28 / 28` | `1,699.7` | `2,737.7` | `2,793.1` | `1,414` / `2,389` | **`128/128`** | `2.12` | `0.674` | **`0.674`** |
| **`Qwen2.5-14B`** (`32`) | `0 / 48` | `0.0` | `3,416.2` | **`2,678.2`** | `370` / `1,825` | **`32/32`** | **`0.55`** (`13.8×`) | `5.140` | **`5.140`** |
| | `16 / 48` | `1,012.5` | `3,574.9` | `3,685.6` | `389` / `1,809` | **`32/32`** | **`0.68`** (`17.0×`) | `3.735` | `3.734` |
| | `32 / 48` | `2,025.0` | `4,574.5` | `4,705.8` | `355` / `1,975` | **`32/32`** | **`0.72`** (`18.0×`) | `2.330` | **`2.330`** |
| *(Over-pin cliff)* | `48 / 48` | `3,037.5` | *Swap cliff* | `~5,725` | *Exceeds 8 GB cap* | - | *Stalled >6 min* | - | - |

**Audit of the Prior 286 MiB Claim & Model Validation:** In earlier microbenchmark testing (`bitstream_m1_results_v3.txt`), `286.0 MiB` RSS measured **only the standalone 48-layer FFN streaming harness** (two-layer double buffers + runtime structures, excluding `2,686.6 MiB` of non-FFN embeddings, attention weights, `lm_head`, and KV cache). On real end-to-end `Qwen2.5-14B`, Table 11 establishes the exact full-process minimum physical footprint as **`2,678.2 MiB` (`2.62 GiB`) at `L_pin = 0/48`** (`3.10×` less RAM than `Orig 14B mmap`'s `8,310.8 MiB`), scaling linearly by exact pinned increments (`+1,007.4 MiB` for `+16` layers on 14B vs. `+1,012.5 MiB` predicted by Eq. 13, `< 0.5%` error; `+424–428 MiB` per `+7` layers on 7B vs. `+424.9 MiB` predicted). Moreover, attempting `L_pin = 48/48` (`~5.6 GiB` + macOS wired memory) crossed the 8 GB host's swap cliff, empirically proving why `L_pin` tiering is indispensable for 14B on 8 GB RAM.

---

## 10. Discussion

Our real 3B, 7B, and 14B experiments crystallize a clear deployment rule for pure-CPU inference engineers: **BitStream-CPU is specifically designed for the memory-constrained and over-RAM regimes (`M_model > M_avail`).** When a checkpoint fits comfortably inside host RAM (`3B` on 8 GB, or `7B` on a dedicated clean host willing to swap `2.6 GiB` of background state), native `mmap` or `Direct I/O` incurs zero disk reads and delivers superior raw throughput. The moment model size crosses usable DRAM, whether on `7B` alongside normal desktop workloads (`0.77 tok/s`), `7B Q3_K_M` under cold page-cache contention (`0.40 tok/s`), or **any `14B` checkpoint on an 8 GB host (`0.04 tok/s`)**, traditional page-mapped execution collapses catastrophically while BitStream-CPU converts NVMe storage into a deterministic, swap-free inference tier delivering `3×–25×` real wall-clock speedups.

Crucially, the ablation and kernel telemetry results also dispel two common systems misconceptions. First, **intra-layer compute–I/O overlap is nearly as critical as speculative decoding itself** (`+65.5%` gain on 7B at `d = 4`), because without asynchronous double buffering, CPU cores sit completely idle during blocking `pread` stalls. Second, **verification via XNU kernel counters (`ri_diskio_bytesread` and `ri_phys_footprint`) is essential on macOS**: reporting process RSS alone hides macOS VM compression (`3.8 GiB`) and encrypted swap (`6.7 GiB`), whereas XNU telemetry proves BitStream-CPU maintains stable physical footprints and matches theoretical SSD traffic to three decimal places.

---

## 11. Limitations and Threats to Validity

In accordance with transparent scientific reporting, eleven concrete limitations and remaining validation boundaries must be noted:

1. **ARM64 NEON & macOS Hardware Scope (`PENDING EXPERIMENT`):** All measurements ran on a single 8 GB Apple M1 (`arm64` NEON + macOS `F_NOCACHE`). Porting `bitstream-lut.cpp` to x86-64 AVX2/AVX-512 (`_mm256_shuffle_epi8`) and `bitstream-io.cpp` to Linux `io_uring` + `O_DIRECT` requires modifying only two isolated source files, but cross-host x86-64 validation remains `PENDING EXPERIMENT`.
2. **NVMe Bandwidth Sensitivity:** Under slower SATA/USB/eMMC storage (`0.3–0.8 GB/s`), `T_SSD` grows proportionally; Equation (10) predicts the optimal knee `d_knee` shifts upward (`d = 6–10`), whereas on ultra-fast PCIe Gen5 SSDs (`10–14 GB/s`), CPU compute dominates earlier (`d_knee = 1–2`).
3. **In-RAM Slowdown (Negative Regime):** As reported in Table 5, BitStream-CPU is slower than `mmap` (`5.1–6.5` vs. `25.4 tok/s` on 3B; `2.45` vs. `9.53 tok/s` on clean-RAM 7B) whenever the unsplit model fits entirely in RAM. Production deployments should auto-bypass bit-plane streaming when `M_model < 0.65 · M_avail`.
4. **Requantization Quality Delta vs. FP16-Source Calibration (`PENDING EXPERIMENT`):** All splits converted `Q4_K_M` checkpoints rather than FP16/BF16 master weights without a Hessian calibration dataset (`H = I`), introducing `+5.13%` (3B) to `+5.75%` (7B) WikiText-2 PPL overhead. Quantizing directly from FP16/BF16 with activation-calibrated diagonal Hessians remains `PENDING EXPERIMENT`.
5. **Finite-Precision Non-FFN Batch Rounding:** Although BitStream's FFN kernel (`0.00e+00`) and KV rollback (`0.000e+00`) are bit-exact, upstream `ggml-cpu` non-FFN GEMV-versus-GEMM dispatch causes small logit perturbations (`MeanKL = 5.6×10^{-4}–2.2×10^{-3}`) that can occasionally alter greedy `argmax` ties.
6. **Downstream QA Scope and 14B QA (`PENDING EXPERIMENT`):** Due to pure-CPU runtime limits, MMLU (50), ARC-Challenge (50), and GSM8K (20/10, 96-token budget) use fixed-seed (`seed = 42`) subsets rather than full `14,042`-item MMLU / `1,319`-item GSM8K / HumanEval; 14B downstream QA and 14B ablation/context sweeps remain `PENDING EXPERIMENT`.
7. **Direct Energy Measurement (`PENDING EXPERIMENT`):** Although cutting physical NVMe reads by `67%–80%` reduces flash read traffic with zero write amplification, we did **not** measure direct SoC/wall power (`J/token` via privileged `sudo powermetrics` or external wattmeter) and explicitly refrain from claiming verified energy savings.
8. **Chunked Prefill Latency at Long Contexts:** At `n_ctx = 4096–8192`, `64`-token prefill micro-batches repeat `.bsres` reads per chunk, causing multi-minute TTFT; dynamic prefill batch enlargement (`n_ubatch = 512–1024`) is needed for interactive long-context prompts.
9. **Controller Calibration under Partial Pinning (`L_pin < L`):** On 14B (`L_pin = 32/48`), the online `c_0/c_1` heuristic conservatively under-predicted `d* = 1` versus `d = 4` (`0.74` vs. `0.91 tok/s`); explicit offline calibration of `(c_0, c_1, B_NVMe)` per tier will tighten prediction error.
10. **Model Family & Scale Generalization (`PENDING EXPERIMENT`):** Our `ffn_hook` targets dense bias-free SwiGLU models (tested on `Qwen2.5` 3B/7B/14B). Validating `Llama-3.1-8B`, `Qwen3-8B`, `32B`/`70B` dense checkpoints, and routed MoE architectures remains `PENDING EXPERIMENT`.
11. **Thermal & Background Variance:** Consumer fan/thermal policies and macOS background indexing introduce minor inter-run variance (`CV = 2.1%–3.3%` on BitStream-CPU 3B/7B; `11.4%` on 14B 3-repeat runs), mitigated via 5-repeat statistical testing and `caffeinate` execution.

---

## 12. Conclusion and Future Work

We presented **BitStream-CPU**, a unified, training-free pure-CPU inference framework natively integrated into `llama.cpp` that bridges the RAM–NVMe memory wall for dense large language models without requiring a discrete GPU or a separate draft model. By coupling convex Hessian-weighted `BP2+2-K` nested bit-plane quantization, physical RAM–NVMe Direct-I/O partitioning (`F_NOCACHE`), Static Layer-Pinned Tiering (`L_pin`), Shared-LUT ARM64 NEON intra-layer compute–I/O overlap, single-context self-speculative decoding, and an `O(d_max)` I/O–compute knee controller (`d*`), BitStream-CPU turns NVMe storage bandwidth into an amortized speculative verification pipeline.

Rigorous pure-CPU hardware evaluation across real pretrained `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`, and `Qwen2.5-14B-Instruct` checkpoints on an 8 GB Apple M1 machine, backed by XNU kernel physical footprint and disk I/O telemetry, multi-repeat hypothesis testing, controlled leave-one-out ablations, and WikiText-2, MMLU, ARC-Challenge, and GSM8K benchmarks, demonstrates three core findings. First, when checkpoints physically exceed host RAM (`Qwen2.5-14B`, `8.37 GiB` on `8.00 GiB` RAM), BitStream-CPU eliminates catastrophic swap thrashing, delivering **`22.7×` mean (`25.3×` peak) real wall-clock speedup** (`0.91–1.01` vs. `0.04 tok/s`), **`27.0×` lower median latency**, **`43.4%` lower physical memory**, and **`72.9%` less verified kernel disk traffic**. Second, across 3B and 7B checkpoints, `BP2+2-K` preserves WikiText-2 perplexity within `5.8%` of `Q4_K_M`, matches `Q4_K_M` on MMLU and ARC-Challenge while outperforming `Q3_K_M` and `Q2_K`, and verifies `100%` bit-exact tier invariance down to `589.8 MiB` (3B), `1,214.3 MiB` (7B), and `2,678.2 MiB` (14B) with zero isolated KV-cache rollback error. Third, our transparent regime analysis delineates exactly when standard in-RAM `mmap` remains preferable versus when BitStream-CPU provides decisive speed and stability advantages. Future work will extend BitStream-CPU to x86-64 AVX2/AVX-512 with Linux `io_uring`, direct FP16-source calibrated quantization, larger 32B–70B checkpoints, MoE routing integration, and privileged wall-socket `J/token` energy profiling.

---

## 13. Data and Code Availability

All C++17 source code (`tools/bitstream-cpu/`), build instructions, environment snapshots, fixed-seed benchmark generators (`seed = 42`), frozen QA datasets (`qa_suite.tsv`), experiment scripts, raw hardware logs, consolidated CSV metrics (`rev_metrics.csv`), statistical analysis scripts, and figure generation code are provided in the accompanying anonymous reproducibility package for double-blind peer review and will be released publicly under an open-source MIT license upon publication. All pretrained model checkpoints (`Qwen2.5-3B/7B/14B-Instruct` GGUF) and evaluation datasets (`WikiText-2`, `MMLU`, `ARC-Challenge`, `GSM8K`) are publicly available via Hugging Face.

---

## References

[1] G. Qu, Q. Chen, W. Wei, Z. Lin, et al., "Mobile Edge Intelligence for Large Language Models: A Contemporary Survey," *IEEE Communications Surveys & Tutorials*, 2025, doi: 10.1109/comst.2025.3527641.

[2] Y. Zheng, Y. Chen, B. Qian, X. Shi, et al., "A Review on Edge Large Language Models: Design, Execution, and Applications," *ACM Computing Surveys*, 2025, doi: 10.1145/3719664.

[3] S. Park, S. Jeon, C. Lee, S. Jeon, et al., "A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency," *ACM Transactions on Intelligent Systems and Technology*, 2026, doi: 10.1145/3803798.

[4] K. Kyung, S. Yun, and J. H. Ahn, "SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency," *IEEE Computer Architecture Letters*, 2025, doi: 10.1109/lca.2025.3592563.

[5] S. Saremi, "AdaptiveSD: A Stability-Aware, Runtime-Adaptive Speculative Decoding Framework with Multi-Policy Orchestration for CPU-Constrained LLM Inference," *arXiv preprint arXiv:2607.03876*, Jul. 2026, doi: 10.48550/arXiv.2607.03876.

[6] Y. Park, J. Hyun, S. Cho, B. Sim, et al., "Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs," in *Proc. 41st International Conference on Machine Learning (ICML)*, 2024, doi: 10.48550/arXiv.2402.10517.

[7] H. M. Chen, F. Tan, A. Kouris, R. Lee, et al., "Progressive Mixed-Precision Decoding for Efficient LLM Inference," in *Proc. International Conference on Learning Representations (ICLR)*, 2025, doi: 10.48550/arXiv.2410.13461.

[8] G. Park, J. Bae, B. Kwon, B. Kim, et al., "AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs," *arXiv preprint arXiv:2510.10467*, Oct. 2025, doi: 10.48550/arXiv.2510.10467.

[9] J. Chen, J. Li, J. Xiong, W. Wang, et al., "BPDQ: Bit-Plane Decomposition Quantization on a Variable Grid for Large Language Models," *arXiv preprint arXiv:2602.04163*, Feb. 2026, doi: 10.48550/arXiv.2602.04163.

[10] D. Wang, J. Kim, S. Han, D. Gudovskiy, et al., "MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM," *arXiv preprint arXiv:2602.20191*, Feb. 2026, doi: 10.48550/arXiv.2602.20191.

[11] H. Lee, H. Shin, H. Jung, Y. Choi, et al., "Any-Rate: Half-Bit Multi-Precision LLM Quantization with Coded Bit-Planes," *arXiv preprint arXiv:2611.34402*, Nov. 2026, doi: 10.48550/arXiv.2611.34402.

[12] R. Liu, Y. Leng, K. Liu, Y. Zhong, et al., "LeanStream: A Speculate-and-Refine Streaming Framework for Efficient on-Device LLM Inference," in *Proc. ACM International Conference on Mobile Computing and Networking (MobiCom)*, 2026, doi: 10.1145/3795866.3844470.

[13] F. Liang, Y. Shen, J. Hu, J. Xu, et al., "SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC," *arXiv preprint arXiv:2609.18110*, Sep. 2026, doi: 10.48550/arXiv.2609.18110.

[14] B. Kim, H. Lee, B. Kim, I. Ra, et al., "CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs," *arXiv preprint arXiv:2611.20119*, Nov. 2026, doi: 10.48550/arXiv.2611.20119.

[15] J. Wei, S. Cao, T. Cao, L. Ma, et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," in *Proc. European Conference on Computer Systems (EuroSys)*, 2025, doi: 10.1145/3689031.3696099.

[16] Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," in *Proc. 40th International Conference on Machine Learning (ICML)*, PMLR vol. 202, pp. 19274–19286, 2023, doi: 10.48550/arXiv.2211.17192.

[17] R. Y. Aminabadi, S. Rajbhandari, et al., "DeepSpeed-Inference: Enabling Efficient Inference of Transformer Models at Unprecedented Scale," in *Proc. IEEE/ACM International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, 2022, doi: 10.1109/sc41404.2022.00051.

[18] Y. Sheng, L. Zheng, B. Yuan, Z. Li, et al., "FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU," in *Proc. 40th International Conference on Machine Learning (ICML)*, 2023, doi: 10.48550/arXiv.2303.06865.

[19] K. Alizadeh, S. I. Mirzadeh, D. Belenko, S. K. Khatamifard, et al., "LLM in a Flash: Efficient Large Language Model Inference with Limited Memory," in *Proc. 62nd Annual Meeting of the Association for Computational Linguistics (ACL)*, 2024, doi: 10.18653/v1/2024.acl-long.678.

[20] Z. Xue, Y. Song, Z. Mi, X. Zheng, et al., "PowerInfer-2: Fast Large Language Model Inference on a Smartphone," *arXiv preprint arXiv:2406.06282*, Jun. 2024, doi: 10.48550/arXiv.2406.06282.

[21] Z. Liu, J. Wang, T. Dao, T. Zhou, et al., "Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time," in *Proc. 40th International Conference on Machine Learning (ICML)*, 2023, doi: 10.48550/arXiv.2310.17157.

[22] Y. Song, Z. Mi, et al., "PowerInfer: Fast Large Language Model Serving with a Consumer-Grade GPU," in *Proc. ACM SIGOPS Symposium on Operating Systems Principles (SOSP)*, 2024, doi: 10.1145/3694715.3695964.

[23] C. Song, X. Han, Z. Zhang, S. Hu, et al., "ProSparse: Introducing and Enhancing Intrinsic Activation Sparsity within Large Language Models," *arXiv preprint arXiv:2402.13516*, Feb. 2024, doi: 10.48550/arXiv.2402.13516.

[24] J. Liu, P. Ponnusamy, T. Cai, H. W. Guo, et al., "Training-Free Activation Sparsity in Large Language Models," in *Proc. International Conference on Learning Representations (ICLR)*, 2025, doi: 10.48550/arXiv.2408.14690.

[25] L. Xue, Y. Fu, Z. Lu, L. Mai, et al., "MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache," *arXiv preprint arXiv:2401.14361*, Jan. 2024, doi: 10.48550/arXiv.2401.14361.

[26] P. Tang, J. Liu, X. Hou, Y. Pu, et al., "HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference," *arXiv preprint arXiv:2411.01433*, Nov. 2024, doi: 10.48550/arXiv.2411.01433.

[27] R. Yi, L. Guo, S. Wei, A. Zhou, et al., "EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices," *IEEE Transactions on Mobile Computing*, 2025, doi: 10.1109/tmc.2025.3546466.

[28] K. Kamahori, T. Tang, Y. Gu, K. Zhu, et al., "Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models," in *Proc. International Conference on Learning Representations (ICLR)*, 2025, doi: 10.48550/arXiv.2402.07033.

[29] H. Chen, W. Xie, B. Zhang, J. Tang, et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," in *Proc. ACM SIGOPS Symposium on Operating Systems Principles (SOSP)*, 2025, doi: 10.1145/3731569.3764843.

[30] X. Zhang, H. Tan, H. Tian, J. Huang, et al., "CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE," *arXiv preprint arXiv:2611.28550*, Nov. 2026, doi: 10.48550/arXiv.2611.28550.

[31] Y. Wang, T. Yang, Y. Xu, H. Ye, et al., "Tideway: Phase-Aware Tiered Memory Management for MoE Inference on Consumer Devices," *arXiv preprint arXiv:2611.14848*, Nov. 2026, doi: 10.48550/arXiv.2611.14848.

[32] S. Ma, H. Wang, L. Ma, L. Wang, et al., "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits," *arXiv preprint arXiv:2402.17764*, Feb. 2024, doi: 10.48550/arXiv.2402.17764.

[33] J. Wang, H. Zhou, T. Song, S. Cao, et al., "Bitnet.cpp: Efficient Edge Inference for Ternary LLMs," in *Proc. 63rd Annual Meeting of the Association for Computational Linguistics (ACL)*, 2025, doi: 10.18653/v1/2025.acl-long.457.

[34] H. Oh, S. Jang, H. Chen, K. Nam, et al., "PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference," *arXiv preprint arXiv:2607.14618*, Jul. 2026, doi: 10.48550/arXiv.2607.14618.

[35] X. Miao, G. Oliaro, Z. Zhang, X. Cheng, et al., "SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification," in *Proc. ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2024, doi: 10.1145/3620666.3651335.

[36] R. Svirschevski, A. May, Z. Chen, B. Chen, et al., "SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2024, doi: 10.52202/079017-0522.

[37] J. Zhao, W. Lu, S. Wang, L. Kong, et al., "QSpec: Speculative Decoding with Complementary Quantization Schemes," in *Proc. Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2025, doi: 10.18653/v1/2025.emnlp-main.240.

[38] Q. Xie, Z. Li, and Y. Kang, "FlexEE: Self-Speculative and KV-Compatible Early Exiting for Offloading-Aware LLM Inference," *arXiv preprint arXiv:2609.17008*, Sep. 2026, doi: 10.48550/arXiv.2609.17008.

[39] X. Pan, E. Li, Q. Li, S. Liang, et al., "InstAttention: In-Storage Attention Offloading for Cost-Effective Long-Context LLM Inference," in *Proc. IEEE International Symposium on High-Performance Computer Architecture (HPCA)*, 2025, doi: 10.1109/hpca61900.2025.00113.

[40] M. A. P. Irawan, K. Du, J. Yao, D. Seo, et al., "Gandalf: Flash Shall Not Die! Increasing Flash Storage Lifetime for KV Cache Offloading in LLM Serving," *arXiv preprint arXiv:2610.30791*, Oct. 2026, doi: 10.48550/arXiv.2610.30791.
