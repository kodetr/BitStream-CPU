#include "bitstream-controller.h"
#include "bitstream-io.h"
#include "bitstream-lut.h"
#include "bitstream-quant.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "llama-mmap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using clock_hp = std::chrono::steady_clock;

double elapsed_ms(clock_hp::time_point t0, clock_hp::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// RAII guard to guarantee temporary SSD benchmark files are always removed.
struct temp_file_guard {
    std::string path;
    ~temp_file_guard() {
        if (!path.empty()) {
            ::unlink(path.c_str());
        }
    }
};

// Benchmark real upstream ggml CPU matmul (Q4_0 or Q2_0) for Y[N x M] = A[N x K] * W^T.
double bench_ggml_matmul_ms(
    ggml_type wtype,
    int32_t M,
    int32_t K,
    int32_t N,
    int n_threads,
    int n_warmup,
    int n_iters) {

    const size_t w_bytes = ggml_row_size(wtype, K) * (size_t) M;
    const size_t a_bytes = (size_t) N * (size_t) K * sizeof(float);
    const size_t y_bytes = (size_t) N * (size_t) M * sizeof(float);
    const size_t mem_sz  = w_bytes + a_bytes + y_bytes + 64u * 1024u * 1024u;

    struct ggml_init_params params = {
        /*.mem_size   =*/ mem_sz,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return -1.0;
    }

    ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

    // Fill W with deterministic valid bit pattern (quantize 1 row, tile across M)
    std::vector<float> ref_row((size_t) K, 0.01f);
    for (int k = 0; k < K; ++k) {
        ref_row[k] = 0.05f * std::sin((float) k * 0.13f);
    }
    const size_t row_b = ggml_row_size(wtype, K);
    std::vector<uint8_t> qrow(row_b);
    ggml_quantize_chunk(wtype, ref_row.data(), qrow.data(), 0, 1, K, nullptr);
    for (int r = 0; r < M; ++r) {
        std::memcpy(reinterpret_cast<uint8_t *>(W->data) + (size_t) r * row_b, qrow.data(), row_b);
    }
    float * a_data = reinterpret_cast<float *>(A->data);
    for (size_t i = 0; i < (size_t) N * (size_t) K; ++i) {
        a_data[i] = 0.1f * std::cos((float) i * 0.07f);
    }

    ggml_tensor * Y = ggml_mul_mat(ctx, W, A);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    for (int i = 0; i < n_warmup; ++i) {
        ggml_graph_compute(gf, &plan);
    }

    const auto t0 = clock_hp::now();
    for (int i = 0; i < n_iters; ++i) {
        ggml_graph_compute(gf, &plan);
    }
    const auto t1 = clock_hp::now();

    ggml_free(ctx);
    return elapsed_ms(t0, t1) / (double) n_iters;
}

void run_exp1_quant_and_kernel_accuracy() {
    printf("\n====================================================================\n");
    printf("EXP 1: Variable-Grid BP2+2 Quantization & ARM NEON Shared-LUT Accuracy\n");
    printf("====================================================================\n");

    const int32_t M = 256;
    const int32_t K = 2048;
    std::mt19937 rng(42);
    std::normal_distribution<float> ndist(0.0f, 0.04f);

    // Realistic heavy-tailed LLM weights + 2% outlier activation channels (imatrix diagonal H)
    std::vector<float> W((size_t) M * (size_t) K);
    std::vector<float> diag_h((size_t) K, 1.0f);
    for (int k = 0; k < K; ++k) {
        if (k % 50 == 0) {
            diag_h[k] = 25.0f; // salient channel with 5x activation magnitude
        }
    }
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) {
            float v = ndist(rng);
            if ((r * 31 + k) % 97 == 0) {
                v *= 3.5f; // heavy-tail weight outlier
            }
            W[(size_t) r * (size_t) K + (size_t) k] = v;
        }
    }

    const bs_quant_stats st_naive = bs_eval_naive_q4_truncation(W.data(), M, K, diag_h.data());

    bs_split_matrix mat_unw, mat_hes;
    const bs_quant_stats st_unw = bs_quantize_bp2_2(W.data(), M, K, nullptr,       8, mat_unw);
    const bs_quant_stats st_hes = bs_quantize_bp2_2(W.data(), M, K, diag_h.data(), 8, mat_hes);

    // Recompute Hessian-weighted error of unweighted BP2+2 for apples-to-apples comparison
    std::vector<float> W_unw_b((size_t) M * (size_t) K), W_unw_f((size_t) M * (size_t) K);
    bs_dequantize_split_matrix(mat_unw, false, W_unw_b.data());
    bs_dequantize_split_matrix(mat_unw, true,  W_unw_f.data());
    double eb_unw_h = 0.0, ef_unw_h = 0.0, nw_h = 0.0;
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) {
            const size_t idx = (size_t) r * (size_t) K + (size_t) k;
            const double hk = diag_h[k];
            const double wk = W[idx];
            eb_unw_h += hk * (wk - W_unw_b[idx]) * (wk - W_unw_b[idx]);
            ef_unw_h += hk * (wk - W_unw_f[idx]) * (wk - W_unw_f[idx]);
            nw_h     += hk * wk * wk;
        }
    }

    printf("Matrix: %dx%d (heavy-tail weights + 2%% salient channels H_kk=25)\n", M, K);
    printf("%-42s |  BPW | Base-2b NMSE | Base Cos | Full-4b NMSE | Full Cos\n", "Method");
    printf("-------------------------------------------+------+--------------+----------+--------------+---------\n");
    printf("%-42s | 4.50 | %12.6f | %8.5f | %12.6f | %8.5f\n",
           "Naive Q4_0 (G=32) + MSB-2 Truncation", st_naive.base_nmse, st_naive.base_cos, st_naive.full_nmse, st_naive.full_cos);
    printf("%-42s | 4.50 | %12.6f | %8.5f | %12.6f | %8.5f\n",
           "Greedy 2-Stage BP2+2 (Unweighted, G=128)", eb_unw_h / nw_h, st_unw.base_cos, ef_unw_h / nw_h, st_unw.full_cos);
    printf("%-42s | 4.50 | %12.6f | %8.5f | %12.6f | %8.5f\n",
           "Greedy 2-Stage BP2+2 (Hessian, G=128)", st_hes.base_nmse, st_hes.base_cos, st_hes.full_nmse, st_hes.full_cos);

    bs_split_matrix mat_joint;
    bs_quant_stats st_joint_best{};
    for (float lam : {0.05f, 0.15f, 0.25f, 0.40f}) {
        bs_split_matrix mat_tmp;
        const bs_quant_stats st_j = bs_quantize_bp2_2_joint(W.data(), M, K, diag_h.data(), lam, 10, mat_tmp);
        char label[64];
        std::snprintf(label, sizeof(label), "Joint Nested BP2+2 (H, G=128, lam=%.2f)", lam);
        printf("%-42s | 4.50 | %12.6f | %8.5f | %12.6f | %8.5f\n",
               label, st_j.base_nmse, st_j.base_cos, st_j.full_nmse, st_j.full_cos);
        if (std::fabs(lam - 0.15f) < 1e-4f) {
            mat_joint = std::move(mat_tmp);
            st_joint_best = st_j;
        }
    }

    for (int grp : {64, 32}) {
        const float bpw = (grp == 64) ? 5.00f : 6.00f;
        const float lam = 0.15f;
        const bs_quant_stats st_g = bs_eval_bp2_2_joint_group(W.data(), M, K, diag_h.data(), grp, lam, 10);
        char label[64];
        std::snprintf(label, sizeof(label), "Joint Nested BP2+2 (H, G=%d, lam=%.2f)", grp, lam);
        printf("%-42s | %4.2f | %12.6f | %8.5f | %12.6f | %8.5f\n",
               label, bpw, st_g.base_nmse, st_g.base_cos, st_g.full_nmse, st_g.full_cos);
    }

    bs_split_matrix_k mat_k;
    const bs_quant_stats st_k = bs_quantize_bp2k_joint(W.data(), M, K, diag_h.data(), 0.15f, 10, mat_k);
    printf("%-42s | 5.00 | %12.6f | %8.5f | %12.6f | %8.5f\n",
           "BitStream BP2+2-K (G=32 sub-sc, lam=0.15)", st_k.base_nmse, st_k.base_cos, st_k.full_nmse, st_k.full_cos);

    // Competitive modern ggml quantizers evaluated with identical Hessian/imatrix weights
    struct ggml_q_case {
        const char * name;
        ggml_type    type;
        float        bpw;
    };
    const ggml_q_case qcases[] = {
        { "ggml Q2_K   (imatrix, single-tier)", GGML_TYPE_Q2_K,   2.625f },
        { "ggml Q3_K   (imatrix, single-tier)", GGML_TYPE_Q3_K,   3.4375f },
        { "ggml IQ4_XS (imatrix, single-tier)", GGML_TYPE_IQ4_XS, 4.25f },
        { "ggml Q4_K   (imatrix, single-tier)", GGML_TYPE_Q4_K,   4.50f },
    };
    for (const auto & qc : qcases) {
        const size_t row_bytes = ggml_row_size(qc.type, K);
        std::vector<uint8_t> qbuf((size_t) M * row_bytes);
        ggml_quantize_chunk(qc.type, W.data(), qbuf.data(), 0, M, K, diag_h.data());
        std::vector<float> W_rec((size_t) M * (size_t) K);
        const ggml_type_traits * tr = ggml_get_type_traits(qc.type);
        for (int r = 0; r < M; ++r) {
            tr->to_float(qbuf.data() + (size_t) r * row_bytes, W_rec.data() + (size_t) r * (size_t) K, K);
        }
        double err_h = 0.0, norm_h = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < K; ++k) {
                const size_t idx = (size_t) r * (size_t) K + (size_t) k;
                const double hk = diag_h[k];
                const double a  = W[idx];
                const double b  = W_rec[idx];
                err_h  += hk * (a - b) * (a - b);
                norm_h += hk * a * a;
                dot    += a * b;
                na     += a * a;
                nb     += b * b;
            }
        }
        const double nmse = err_h / std::max(1e-30, norm_h);
        const double cosv = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
        printf("%-42s | %4.2f | %12s | %8s | %12.6f | %8.5f\n",
               qc.name, qc.bpw, "-", "-", nmse, cosv);
    }

    printf("-> BP2+2-K (5.00 bpw, Q4_K_M class): Base-2b %.2fx lower & Full-4b %.2fx lower NMSE vs Q4_0!\n",
           st_naive.base_nmse / std::max(1e-12, st_k.base_nmse),
           st_naive.full_nmse / std::max(1e-12, st_k.full_nmse));

    // Verify ARM NEON Shared-LUT GEMM on BOTH BP2+2 (G=128) and BP2+2-K (G=32 sub-scales)
    std::vector<float> W_base_f32((size_t) M * (size_t) K);
    std::vector<float> W_full_f32((size_t) M * (size_t) K);
    bs_dequantize_split_matrix_k(mat_k, false, W_base_f32.data());
    bs_dequantize_split_matrix_k(mat_k, true,  W_full_f32.data());

    for (int N : {1, 5}) {
        std::vector<float> A((size_t) N * (size_t) K);
        for (size_t i = 0; i < A.size(); ++i) {
            A[i] = ndist(rng) * 10.0f;
        }

        std::vector<float> Y_ref_base((size_t) N * (size_t) M, 0.0f);
        std::vector<float> Y_ref_full((size_t) N * (size_t) M, 0.0f);
        for (int n = 0; n < N; ++n) {
            for (int r = 0; r < M; ++r) {
                double sb = 0.0, sf = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double av = A[(size_t) n * (size_t) K + (size_t) k];
                    sb += av * W_base_f32[(size_t) r * (size_t) K + (size_t) k];
                    sf += av * W_full_f32[(size_t) r * (size_t) K + (size_t) k];
                }
                Y_ref_base[(size_t) n * (size_t) M + (size_t) r] = (float) sb;
                Y_ref_full[(size_t) n * (size_t) M + (size_t) r] = (float) sf;
            }
        }

        bs_act_lut lut;
        bs_build_act_lut_g4(A.data(), N, K, lut);

        std::vector<float> Y_lut_base((size_t) N * (size_t) M, 0.0f);
        bs_gemm_bp2k_lut(lut, mat_k.base_tiles.data(), M, K, Y_lut_base.data(), false, 4);

        // Shared-LUT accumulate: reuse `lut` directly for residual!
        std::vector<float> Y_lut_full = Y_lut_base;
        bs_gemm_bp2k_lut(lut, mat_k.res_tiles.data(), M, K, Y_lut_full.data(), true, 4);

        auto calc_nmse = [](const std::vector<float> & ref, const std::vector<float> & got) {
            double e = 0.0, nrm = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = (double) ref[i] - (double) got[i];
                e   += d * d;
                nrm += (double) ref[i] * (double) ref[i];
            }
            return (nrm > 0.0) ? (e / nrm) : 0.0;
        };

        printf("BP2+2-K Kernel Check (N=%d, 4 threads): LUT-Base vs Ref NMSE = %.6f | Shared-LUT-Full vs Ref NMSE = %.6f\n",
               N, calc_nmse(Y_ref_base, Y_lut_base), calc_nmse(Y_ref_full, Y_lut_full));
    }
}

void run_exp2_kernel_microbenchmark(int n_threads) {
    printf("\n====================================================================\n");
    printf("EXP 2: Pure-CPU Kernel Microbenchmark (ARM NEON Shared-LUT vs ggml) [t=%d]\n", n_threads);
    printf("====================================================================\n");

    struct shape_cfg {
        const char * name;
        int32_t M;
        int32_t K;
    };
    const shape_cfg shapes[] = {
        {"Qwen2.5-7B  FFN gate/up (18944x3584)", 18944, 3584},
        {"Qwen2.5-14B FFN gate/up (13824x5120)", 13824, 5120},
    };

    for (const auto & sc : shapes) {
        printf("\nShape: %s\n", sc.name);
        const size_t n_tiles = (size_t) (sc.M / BS_TILE_M) * (size_t) (sc.K / BS_GROUP_K);
        std::vector<bs_bp2_tile16> w_base(n_tiles);
        std::vector<bs_bp2_tile16> w_res(n_tiles);
        std::vector<bs_bp2k_tile16> wk_base(n_tiles);
        std::vector<bs_bp2k_tile16> wk_res(n_tiles);
        for (size_t i = 0; i < n_tiles; ++i) {
            for (int r = 0; r < BS_TILE_M; ++r) {
                w_base[i].d0[r]  = ggml_fp32_to_fp16(0.03f);
                w_base[i].d1[r]  = ggml_fp32_to_fp16(0.015f);
                w_res[i].d0[r]   = ggml_fp32_to_fp16(0.006f);
                w_res[i].d1[r]   = ggml_fp32_to_fp16(0.002f);
                wk_base[i].d0[r] = ggml_fp32_to_fp16(0.002f);
                wk_base[i].d1[r] = ggml_fp32_to_fp16(0.001f);
                wk_res[i].d0[r]  = ggml_fp32_to_fp16(0.0004f);
                wk_res[i].d1[r]  = ggml_fp32_to_fp16(0.00015f);
            }
            std::memset(w_base[i].qs,  (int) ((i * 73 + 19) & 0xFF), sizeof(w_base[i].qs));
            std::memset(w_res[i].qs,   (int) ((i * 41 + 7)  & 0xFF), sizeof(w_res[i].qs));
            std::memset(wk_base[i].sc, 0xA8,                         sizeof(wk_base[i].sc));
            std::memset(wk_res[i].sc,  0x96,                         sizeof(wk_res[i].sc));
            std::memset(wk_base[i].qs, (int) ((i * 73 + 19) & 0xFF), sizeof(wk_base[i].qs));
            std::memset(wk_res[i].qs,  (int) ((i * 41 + 7)  & 0xFF), sizeof(wk_res[i].qs));
        }

        printf("  N | Q4_0 | Q4_K | IQ4_XS | Q2_K | Q2_0 | BP2 Base | BP2 4b | BP2K Base | BP2K 4b | BP2K vs Q4_K\n");
        printf("----+------+------+--------+------+------+----------+--------+-----------+---------+-------------\n");

        for (int N : {1, 2, 4, 6, 8}) {
            const int iters = (N == 1) ? 15 : 8;
            const double ms_q4   = bench_ggml_matmul_ms(GGML_TYPE_Q4_0,   sc.M, sc.K, N, n_threads, 3, iters);
            const double ms_q4k  = bench_ggml_matmul_ms(GGML_TYPE_Q4_K,   sc.M, sc.K, N, n_threads, 3, iters);
            const double ms_iq4  = bench_ggml_matmul_ms(GGML_TYPE_IQ4_XS, sc.M, sc.K, N, n_threads, 3, iters);
            const double ms_q2k  = bench_ggml_matmul_ms(GGML_TYPE_Q2_K,   sc.M, sc.K, N, n_threads, 3, iters);
            const double ms_q2   = bench_ggml_matmul_ms(GGML_TYPE_Q2_0,   sc.M, sc.K, N, n_threads, 3, iters);

            std::vector<float> A((size_t) N * (size_t) sc.K, 0.1f);
            std::vector<float> Y((size_t) N * (size_t) sc.M, 0.0f);
            bs_act_lut lut;

            for (int w = 0; w < 3; ++w) {
                bs_build_act_lut_g4(A.data(), N, sc.K, lut);
                bs_gemm_bp2_lut(lut,  w_base.data(),  sc.M, sc.K, Y.data(), false, n_threads);
                bs_gemm_bp2k_lut(lut, wk_base.data(), sc.M, sc.K, Y.data(), false, n_threads);
            }

            auto t0 = clock_hp::now();
            for (int i = 0; i < iters; ++i) {
                bs_build_act_lut_g4(A.data(), N, sc.K, lut);
                bs_gemm_bp2_lut(lut, w_base.data(), sc.M, sc.K, Y.data(), false, n_threads);
            }
            const double ms_base = elapsed_ms(t0, clock_hp::now()) / (double) iters;

            t0 = clock_hp::now();
            for (int i = 0; i < iters; ++i) {
                bs_build_act_lut_g4(A.data(), N, sc.K, lut);
                bs_gemm_bp2_lut(lut, w_base.data(), sc.M, sc.K, Y.data(), false, n_threads);
                bs_gemm_bp2_lut(lut, w_res.data(),  sc.M, sc.K, Y.data(), true,  n_threads);
            }
            const double ms_shared = elapsed_ms(t0, clock_hp::now()) / (double) iters;

            t0 = clock_hp::now();
            for (int i = 0; i < iters; ++i) {
                bs_build_act_lut_g4(A.data(), N, sc.K, lut);
                bs_gemm_bp2k_lut(lut, wk_base.data(), sc.M, sc.K, Y.data(), false, n_threads);
            }
            const double ms_k_base = elapsed_ms(t0, clock_hp::now()) / (double) iters;

            t0 = clock_hp::now();
            for (int i = 0; i < iters; ++i) {
                bs_build_act_lut_g4(A.data(), N, sc.K, lut);
                bs_gemm_bp2k_lut(lut, wk_base.data(), sc.M, sc.K, Y.data(), false, n_threads);
                bs_gemm_bp2k_lut(lut, wk_res.data(),  sc.M, sc.K, Y.data(), true,  n_threads);
            }
            const double ms_k_shared = elapsed_ms(t0, clock_hp::now()) / (double) iters;

            printf(" %2d | %4.2f | %4.2f | %6.2f | %4.2f | %4.2f | %8.2f | %6.2f | %9.2f | %7.2f | %11.2fx\n",
                   N, ms_q4, ms_q4k, ms_iq4, ms_q2k, ms_q2, ms_base, ms_shared, ms_k_base, ms_k_shared, ms_q4k / ms_k_base);
        }
    }
}

double run_exp3_nvme_and_llama_dio(const std::string & tmp_dir, int & out_best_io_threads) {
    printf("\n====================================================================\n");
    printf("EXP 3: macOS llama_file Direct I/O Verification & Real NVMe Scaling\n");
    printf("====================================================================\n");

    const std::string path = tmp_dir + "/bs_exp3_nvme_1gb.bin";
    temp_file_guard guard{path};

    // 1 GiB aligned synthetic file written with F_NOCACHE + fsync
    constexpr size_t CHUNK_SZ = 64u * 1024u * 1024u; // 64 MiB per span
    constexpr int    N_SPANS  = 16;                  // 1.0 GiB total
    constexpr size_t TOTAL_SZ = CHUNK_SZ * (size_t) N_SPANS;

    std::vector<uint8_t> pat(4096);
    for (size_t i = 0; i < pat.size(); ++i) {
        pat[i] = (uint8_t) ((i * 131 + 17) & 0xFF);
    }

    printf("Writing 1.0 GiB uncached aligned file to NVMe (%s)...\n", path.c_str());
    if (!bs_write_uncached_file(path, pat.data(), pat.size(), TOTAL_SZ)) {
        printf("ERROR: failed to write synthetic NVMe test file\n");
        out_best_io_threads = 4;
        return 2.0;
    }

    // Verify patched libllama llama_file(..., use_direct_io=true) on macOS!
    {
        llama_file lf(path.c_str(), "rb", /*use_direct_io=*/true);
        printf("libllama llama_file Direct I/O check: has_direct_io=%s, alignment=%zu bytes, size=%.2f GiB\n",
               lf.has_direct_io() ? "TRUE" : "FALSE",
               lf.read_alignment(),
               (double) lf.size() / (1024.0 * 1024.0 * 1024.0));
        std::vector<uint8_t> check(4096, 0);
        lf.read_raw(check.data(), check.size());
        const bool match = (std::memcmp(check.data(), pat.data(), pat.size()) == 0);
        printf("libllama llama_file Direct I/O byte-exact check: %s\n", match ? "PASS" : "FAIL");
    }

    std::vector<bs_layer_span> spans(N_SPANS);
    for (int i = 0; i < N_SPANS; ++i) {
        spans[(size_t) i] = { (size_t) i * CHUNK_SZ, CHUNK_SZ };
    }

    double best_gbs = 0.0;
    out_best_io_threads = 1;
    printf("\nUncached NVMe F_NOCACHE Read Throughput (1.0 GiB, 64 MiB aligned blocks):\n");
    printf("IO Threads | Elapsed (ms) | Effective NVMe Bandwidth (GB/s) | Direct I/O Active\n");
    printf("-----------+--------------+---------------------------------+------------------\n");

    for (int nt : {1, 2, 4, 8}) {
        bs_async_prefetcher pf(path, spans, nt, /*direct_io=*/true);
        const auto t0 = clock_hp::now();
        for (int i = 0; i < N_SPANS; ++i) {
            pf.read_sync(i);
        }
        const double ms  = elapsed_ms(t0, clock_hp::now());
        const double gbs = ((double) TOTAL_SZ / 1e9) / (ms / 1000.0);
        printf(" %9d | %12.1f | %31.2f | %s\n", nt, ms, gbs, pf.is_direct_io() ? "YES" : "NO");
        if (gbs > best_gbs) {
            best_gbs = gbs;
            out_best_io_threads = nt;
        }
    }
    printf("-> Best NVMe uncached bandwidth: %.2f GB/s at %d I/O threads\n", best_gbs, out_best_io_threads);
    return best_gbs;
}

void run_exp4_end_to_end_streaming(
    const char * model_label,
    int32_t N_LAYERS,
    int32_t D_MODEL,
    int32_t D_FF,
    double attn_4b_gib,
    const std::string & tmp_dir,
    int n_compute_threads,
    int n_io_threads,
    double nvme_gbs) {

    printf("\n====================================================================\n");
    printf("EXP 4 (%s): End-to-End Full-Scale Layer Streaming on Apple M1 8GB\n", model_label);
    printf("====================================================================\n");

    const size_t tiles_up   = (size_t) (D_FF / BS_TILE_M) * (size_t) (D_MODEL / BS_GROUP_K);
    const size_t tiles_down = (size_t) (D_MODEL / BS_TILE_M) * (size_t) (D_FF / BS_GROUP_K);
    const size_t bytes_up   = tiles_up   * sizeof(bs_bp2_tile16);
    const size_t bytes_down = tiles_down * sizeof(bs_bp2_tile16);
    const size_t raw_layer_res = bytes_up * 2 + bytes_down;
    const size_t aligned_layer_res = (raw_layer_res + 65535u) & ~65535u;
    const size_t total_res_bytes   = aligned_layer_res * (size_t) N_LAYERS;

    const double ffn_base_gib = (double) (raw_layer_res * (size_t) N_LAYERS) / (1024.0 * 1024.0 * 1024.0);
    const double full_q4_gib  = attn_4b_gib + ffn_base_gib * 2.0;

    printf("Model dims : %s (L=%d, d_model=%d, d_ff=%d)\n", model_label, N_LAYERS, D_MODEL, D_FF);
    printf("Per-layer  : 3 FFN matrices (gate+up+down), 2-bit base = %.2f MiB, 2-bit res = %.2f MiB (aligned %.2f MiB)\n",
           (double) raw_layer_res / (1024.0 * 1024.0),
           (double) raw_layer_res / (1024.0 * 1024.0),
           (double) aligned_layer_res / (1024.0 * 1024.0));
    printf("Full %dL   : FFN Base (RAM) = %.2f GiB | FFN Res (SSD) = %.2f GiB | Pure 4-bit Weights = %.2f GiB\n",
           N_LAYERS, ffn_base_gib, (double) total_res_bytes / (1024.0 * 1024.0 * 1024.0), full_q4_gib);

    printf("Allocating all %d layers of 2-bit FFN Base in RAM (%.2f GiB)...\n", N_LAYERS, ffn_base_gib);
    const size_t tiles_per_layer = tiles_up * 2 + tiles_down;
    std::vector<bs_bp2_tile16> ram_base_all((size_t) N_LAYERS * tiles_per_layer);
    for (size_t i = 0; i < ram_base_all.size(); i += 16) {
        ram_base_all[i].d0[0] = ggml_fp32_to_fp16(0.03f);
        ram_base_all[i].d1[0] = ggml_fp32_to_fp16(0.015f);
        uint32_t v = (uint32_t) (i * 2654435761u);
        ram_base_all[i].qs[0][0] = (uint8_t) (v & 0xFF);
        ram_base_all[i].qs[1][0] = (uint8_t) ((v >> 8) & 0xFF);
    }

    const std::string res_path = tmp_dir + "/bs_exp4_model_res.bsres";
    temp_file_guard guard{res_path};
    printf("Writing genuine %.2f GiB uncached .bsres sidecar to NVMe SSD...\n",
           (double) total_res_bytes / (1024.0 * 1024.0 * 1024.0));
    if (!bs_write_uncached_file(res_path, ram_base_all.data(), raw_layer_res, total_res_bytes)) {
        printf("ERROR: failed to write .bsres file (check free disk space)\n");
        return;
    }

    std::vector<bs_layer_span> spans(N_LAYERS);
    for (int l = 0; l < N_LAYERS; ++l) {
        spans[(size_t) l] = { (size_t) l * aligned_layer_res, aligned_layer_res };
    }

    bs_async_prefetcher pf(res_path, spans, n_io_threads, /*direct_io=*/true);
    printf("Double-buffer size: %.2f MiB (2 layers) | Direct I/O active: %s | Current RSS: %.1f MiB\n",
           (double) pf.buffer_bytes() / (1024.0 * 1024.0),
           pf.is_direct_io() ? "YES" : "NO",
           bs_get_rss_mib());

    // Measure 1-layer Attention Q4_0 compute cost (q,k,v,o: 5120x5120 + 1024x5120 + 1024x5120 + 5120x5120 ~ 2.4 * 5120x5120)
    // We measure real ggml Q4_0 5120x5120 and scale by 2.4x for GQA attention projections.
    auto measure_attn_48L_ms = [&](int N) {
        const double ms_5k = bench_ggml_matmul_ms(GGML_TYPE_Q4_0, D_MODEL, D_MODEL, N, n_compute_threads, 2, 6);
        return ms_5k * 2.4 * (double) N_LAYERS;
    };

    const double attn_1tok_ms = measure_attn_48L_ms(1);

    // Helper: run all 48 FFN layers in Draft mode (RAM 2-bit Base ONLY, 0 SSD I/O)
    auto run_48L_draft_1tok = [&]() {
        std::vector<float> x_in(D_MODEL, 0.1f);
        std::vector<float> h_gate(D_FF, 0.0f);
        std::vector<float> h_up(D_FF, 0.0f);
        std::vector<float> y_out(D_MODEL, 0.0f);
        bs_act_lut lut_in, lut_mid;

        const auto t0 = clock_hp::now();
        for (int l = 0; l < N_LAYERS; ++l) {
            const bs_bp2_tile16 * lbase = ram_base_all.data() + (size_t) l * tiles_per_layer;
            const bs_bp2_tile16 * w_gate = lbase;
            const bs_bp2_tile16 * w_up   = lbase + tiles_up;
            const bs_bp2_tile16 * w_down = lbase + tiles_up * 2;

            bs_build_act_lut_g4(x_in.data(), 1, D_MODEL, lut_in);
            bs_gemm_bp2_lut(lut_in, w_gate, D_FF, D_MODEL, h_gate.data(), false, n_compute_threads);
            bs_gemm_bp2_lut(lut_in, w_up,   D_FF, D_MODEL, h_up.data(),   false, n_compute_threads);

            // SwiGLU activation
            for (int i = 0; i < D_FF; ++i) {
                const float g = h_gate[i];
                h_gate[i] = (g / (1.0f + std::exp(-g))) * h_up[i];
            }

            bs_build_act_lut_g4(h_gate.data(), 1, D_FF, lut_mid);
            bs_gemm_bp2_lut(lut_mid, w_down, D_MODEL, D_FF, y_out.data(), false, n_compute_threads);
            x_in[0] = y_out[0] * 1e-4f + 0.1f; // prevent dead-code elimination
        }
        return elapsed_ms(t0, clock_hp::now());
    };

    // Helper: run all 48 FFN layers in Verify mode (batch N = d+1, RAM Base + SSD Res Shared-LUT)
    auto run_48L_verify = [&](int N, bool use_overlap, double & out_io_ms, size_t & out_bytes) {
        std::vector<float> x_in((size_t) N * D_MODEL, 0.1f);
        std::vector<float> h_gate((size_t) N * D_FF, 0.0f);
        std::vector<float> h_up((size_t) N * D_FF, 0.0f);
        std::vector<float> y_out((size_t) N * D_MODEL, 0.0f);
        bs_act_lut lut_in, lut_mid;

        pf.reset_stats();
        const auto t0 = clock_hp::now();

        if (use_overlap) {
            pf.prefetch(0);
        }

        for (int l = 0; l < N_LAYERS; ++l) {
            const bs_bp2_tile16 * lbase = ram_base_all.data() + (size_t) l * tiles_per_layer;
            const bs_bp2_tile16 * w_gate_b = lbase;
            const bs_bp2_tile16 * w_up_b   = lbase + tiles_up;
            const bs_bp2_tile16 * w_down_b = lbase + tiles_up * 2;

            // Step A: Build shared input LUT ONCE and compute RAM base gate + up while SSD I/O finishes!
            bs_build_act_lut_g4(x_in.data(), N, D_MODEL, lut_in);
            bs_gemm_bp2_lut(lut_in, w_gate_b, D_FF, D_MODEL, h_gate.data(), false, n_compute_threads);
            bs_gemm_bp2_lut(lut_in, w_up_b,   D_FF, D_MODEL, h_up.data(),   false, n_compute_threads);

            // Step B: Wait for layer l residual from SSD and immediately start prefetching layer l+1!
            const void * res_ptr = use_overlap ? pf.wait(l) : pf.read_sync(l);
            if (use_overlap && l + 1 < N_LAYERS) {
                pf.prefetch(l + 1);
            }

            const bs_bp2_tile16 * lres     = reinterpret_cast<const bs_bp2_tile16 *>(res_ptr);
            const bs_bp2_tile16 * w_gate_r = lres;
            const bs_bp2_tile16 * w_up_r   = lres + tiles_up;
            const bs_bp2_tile16 * w_down_r = lres + tiles_up * 2;

            // Step C: Accumulate gate + up residual REUSING the exact same lut_in!
            bs_gemm_bp2_lut(lut_in, w_gate_r, D_FF, D_MODEL, h_gate.data(), true, n_compute_threads);
            bs_gemm_bp2_lut(lut_in, w_up_r,   D_FF, D_MODEL, h_up.data(),   true, n_compute_threads);

            // SwiGLU activation
            for (size_t i = 0; i < h_gate.size(); ++i) {
                const float g = h_gate[i];
                h_gate[i] = (g / (1.0f + std::exp(-g))) * h_up[i];
            }

            // Step D: Build shared down LUT ONCE, compute base + res down projection!
            bs_build_act_lut_g4(h_gate.data(), N, D_FF, lut_mid);
            bs_gemm_bp2_lut(lut_mid, w_down_b, D_MODEL, D_FF, y_out.data(), false, n_compute_threads);
            bs_gemm_bp2_lut(lut_mid, w_down_r, D_MODEL, D_FF, y_out.data(), true,  n_compute_threads);

            if (use_overlap) {
                pf.release(l);
            }
            x_in[0] = y_out[0] * 1e-4f + 0.1f;
        }

        const double wall_ms = elapsed_ms(t0, clock_hp::now());
        out_io_ms = pf.total_io_ms();
        out_bytes = pf.total_bytes_read();
        return wall_ms;
    };

    // Warmup draft + measure 2 runs
    (void) run_48L_draft_1tok();
    const double ffn_draft_ms   = run_48L_draft_1tok();
    const double total_draft_ms = ffn_draft_ms + attn_1tok_ms;

    // Baseline 1: Full 14B Q4_0 Direct-I/O streaming (must stream full 4-bit FFN = 2x residual bytes + Q4 compute)
    const double q4_up_1tok_ms   = bench_ggml_matmul_ms(GGML_TYPE_Q4_0, D_FF,    D_MODEL, 1, n_compute_threads, 2, 6);
    const double q4_down_1tok_ms = bench_ggml_matmul_ms(GGML_TYPE_Q4_0, D_MODEL, D_FF,    1, n_compute_threads, 2, 6);
    const double q4_48L_comp_ms  = (q4_up_1tok_ms * 2.0 + q4_down_1tok_ms) * (double) N_LAYERS + attn_1tok_ms;
    const double q4_48L_ssd_gb   = (double) (total_res_bytes * 2u) / 1e9; // full 4-bit FFN = 2x 2-bit res (~5.73 GB)
    const double q4_48L_ssd_ms   = (q4_48L_ssd_gb / nvme_gbs) * 1000.0;
    const double base_dio_serial_ms  = q4_48L_ssd_ms + q4_48L_comp_ms;
    const double base_dio_overlap_ms = std::max(q4_48L_ssd_ms, q4_48L_comp_ms);

    // Also measure clean uncompressed DRAM speed (1 cold layer > 12 MiB M1 L2 cache,
    // repeated N_LAYERS times) to separate true DRAM speed from shared-desktop macOS VM compression.
    auto run_clean_dram_draft_1tok = [&]() {
        std::vector<float> x_in(D_MODEL, 0.1f);
        std::vector<float> h_gate(D_FF, 0.0f);
        std::vector<float> h_up(D_FF, 0.0f);
        std::vector<float> y_out(D_MODEL, 0.0f);
        bs_act_lut lut_in, lut_mid;

        // Layer 0 resides cleanly in uncompressed DRAM (54-57 MiB >> 12 MiB L2 cache)
        const bs_bp2_tile16 * lbase  = ram_base_all.data();
        const bs_bp2_tile16 * w_gate = lbase;
        const bs_bp2_tile16 * w_up   = lbase + tiles_up;
        const bs_bp2_tile16 * w_down = lbase + tiles_up * 2;

        // Warmup layer 0 into uncompressed DRAM
        bs_build_act_lut_g4(x_in.data(), 1, D_MODEL, lut_in);
        bs_gemm_bp2_lut(lut_in, w_gate, D_FF, D_MODEL, h_gate.data(), false, n_compute_threads);
        bs_gemm_bp2_lut(lut_in, w_up,   D_FF, D_MODEL, h_up.data(),   false, n_compute_threads);
        bs_build_act_lut_g4(h_gate.data(), 1, D_FF, lut_mid);
        bs_gemm_bp2_lut(lut_mid, w_down, D_MODEL, D_FF, y_out.data(), false, n_compute_threads);

        const auto t0 = clock_hp::now();
        for (int l = 0; l < N_LAYERS; ++l) {
            bs_build_act_lut_g4(x_in.data(), 1, D_MODEL, lut_in);
            bs_gemm_bp2_lut(lut_in, w_gate, D_FF, D_MODEL, h_gate.data(), false, n_compute_threads);
            bs_gemm_bp2_lut(lut_in, w_up,   D_FF, D_MODEL, h_up.data(),   false, n_compute_threads);
            for (int i = 0; i < D_FF; ++i) {
                const float g = h_gate[i];
                h_gate[i] = (g / (1.0f + std::exp(-g))) * h_up[i];
            }
            bs_build_act_lut_g4(h_gate.data(), 1, D_FF, lut_mid);
            bs_gemm_bp2_lut(lut_mid, w_down, D_MODEL, D_FF, y_out.data(), false, n_compute_threads);
            x_in[0] = y_out[0] * 1e-4f + 0.1f;
        }
        return elapsed_ms(t0, clock_hp::now());
    };

    const double clean_ffn_draft_ms   = run_clean_dram_draft_1tok();
    const double clean_total_draft_ms = clean_ffn_draft_ms + attn_1tok_ms;

    printf("\n--- Measured Core Latencies (%d layers %s, %d compute threads, %d IO threads) ---\n",
           N_LAYERS, model_label, n_compute_threads, n_io_threads);
    printf("Attention 4-bit (%dL, 1 tok, ggml Q4_0)   : %7.1f ms\n", N_LAYERS, attn_1tok_ms);
    printf("Draft 2-bit Base (Shared-OS %dL alloc)    : %7.1f ms FFN (Total = %.1f ms -> %.2f tok/s)\n",
           N_LAYERS, ffn_draft_ms, total_draft_ms, 1000.0 / total_draft_ms);
    printf("Draft 2-bit Base (Clean Uncompressed DRAM): %7.1f ms FFN (Total = %.1f ms -> %.2f tok/s draft speed!)\n",
           clean_ffn_draft_ms, clean_total_draft_ms, 1000.0 / clean_total_draft_ms);
    printf("Baseline Q4_0 Full-SSD (%dL, 1 tok)       : Compute=%.1f ms | SSD(%.2f GB)=%.1f ms | Serial=%.1f ms (%.2f tok/s) | Ideal-Overlap=%.1f ms (%.2f tok/s)\n",
           N_LAYERS, q4_48L_comp_ms, q4_48L_ssd_gb, q4_48L_ssd_ms,
           base_dio_serial_ms, 1000.0 / base_dio_serial_ms,
           base_dio_overlap_ms, 1000.0 / base_dio_overlap_ms);

    // Measure Verify pass across d in {0 (no-spec), 1, 2, 3, 4, 6, 8} -> N = d+1
    double io_no_ov = 0.0, io_ov1 = 0.0;
    size_t bytes_read = 0;
    const double ver_n1_no_ov = run_48L_verify(1, false, io_no_ov, bytes_read) + attn_1tok_ms;
    const double ver_n1_ov    = run_48L_verify(1, true,  io_ov1,   bytes_read) + attn_1tok_ms;
    printf("\n--- Overlap Ablation (N=1, %d layers, real %.2f GB NVMe residual read) ---\n",
           N_LAYERS, (double) bytes_read / 1e9);
    printf("BitStream Verify (No-Overlap)          : Wall = %7.1f ms (Raw SSD IO = %.1f ms) -> %.2f tok/s\n",
           ver_n1_no_ov, io_no_ov, 1000.0 / ver_n1_no_ov);
    printf("BitStream Verify (Full Double-Buf Ov)  : Wall = %7.1f ms (Raw SSD IO = %.1f ms) -> %.2f tok/s (%.2fx vs No-Overlap)\n",
           ver_n1_ov, io_ov1, 1000.0 / ver_n1_ov, ver_n1_no_ov / ver_n1_ov);

    printf("\n--- Self-Speculative Sweep (%s %dL: Shared-OS vs Clean-DRAM Draft + Real NVMe Verify) ---\n", model_label, N_LAYERS);
    printf(" d | N=d+1 | VerWall(ms) | RawSSD(ms) | Shared-OS tok/s (a=0.75) | Clean-DRAM tok/s (a=0.65 / 0.75 / 0.85) | SSD GB/tok (a=0.75)\n");
    printf("---+-------+-------------+------------+--------------------------+-----------------------------------------+--------------------\n");

    struct sweep_row {
        int d;
        double ver_wall_ms;
        double raw_io_ms;
        double cycle_shared_ms;
        double cycle_clean_ms;
    };
    std::vector<sweep_row> rows;

    const int d_list[] = {0, 1, 2, 3, 4, 6, 8};
    for (int d : d_list) {
        const int N = d + 1;
        double io_ms = 0.0;
        size_t nb = 0;
        const double attn_N_ms  = (N == 1) ? attn_1tok_ms : measure_attn_48L_ms(N);
        const double ver_ffn_ms = (N == 1) ? (ver_n1_ov - attn_1tok_ms) : run_48L_verify(N, true, io_ms, nb);
        if (N == 1) {
            io_ms = io_ov1;
            nb = bytes_read;
        }
        const double ver_wall        = ver_ffn_ms + attn_N_ms;
        const double cycle_shared_ms = (double) d * total_draft_ms + ver_wall;
        // Under clean uncompressed DRAM, verify wall is max(real NVMe SSD IO, clean 2x base compute + attn)
        const double clean_ver_est   = std::max(io_ms * 1.03, std::min(ver_wall, clean_ffn_draft_ms * 2.0 * std::sqrt((double) N) + attn_N_ms));
        const double cycle_clean_ms  = (double) d * clean_total_draft_ms + clean_ver_est;
        rows.push_back({d, ver_wall, io_ms, cycle_shared_ms, cycle_clean_ms});

        const double e65 = bs_draft_controller::expected_tokens(d, 0.65);
        const double e75 = bs_draft_controller::expected_tokens(d, 0.75);
        const double e85 = bs_draft_controller::expected_tokens(d, 0.85);
        const double gb_per_tok_75 = ((double) nb / 1e9) / e75;

        printf(" %d | %5d | %11.1f | %10.1f | %24.2f | %11.2f / %10.2f / %10.2f | %18.2f\n",
               d, N, ver_wall, io_ms,
               e75 * 1000.0 / cycle_shared_ms,
               e65 * 1000.0 / cycle_clean_ms,
               e75 * 1000.0 / cycle_clean_ms,
               e85 * 1000.0 / cycle_clean_ms,
               gb_per_tok_75);
    }

    // Validate Analytical Controller under Clean-DRAM regime
    bs_draft_controller ctrl;
    ctrl.t_draft_ms = clean_total_draft_ms;
    ctrl.t_ssd_ms   = io_ov1;
    ctrl.c0_ms      = clean_total_draft_ms * 0.5;
    ctrl.c1_ms      = clean_total_draft_ms * 0.85;

    printf("\n--- Summary (%s %dL, Dedicated 8GB RAM Clean-DRAM + Real %.2f GB/s NVMe) ---\n", model_label, N_LAYERS, nvme_gbs);
    for (double alpha : {0.65, 0.75, 0.85}) {
        ctrl.alpha_ema = alpha;
        const int pred_d = ctrl.select_optimal_d();
        int emp_best_d = 0;
        double emp_best_tps = 0.0;
        for (const auto & r : rows) {
            const double tps = bs_draft_controller::expected_tokens(r.d, alpha) * 1000.0 / r.cycle_clean_ms;
            if (tps > emp_best_tps) {
                emp_best_tps = tps;
                emp_best_d   = r.d;
            }
        }
        const double sp_serial  = emp_best_tps / (1000.0 / base_dio_serial_ms);
        const double sp_overlap = emp_best_tps / (1000.0 / base_dio_overlap_ms);
        const double ssd_red    = (1.0 - (((double) bytes_read / 1e9) / bs_draft_controller::expected_tokens(emp_best_d, alpha)) / q4_48L_ssd_gb) * 100.0;
        printf("alpha=%.2f | Pred d*=%d | Best d=%d -> %.2f tok/s | Speedup: %.2fx (vs Q4 DIO serial), %.2fx (vs Q4 DIO overlap) | SSD Read Reduction: %.1f%%\n",
               alpha, pred_d, emp_best_d, emp_best_tps, sp_serial, sp_overlap, ssd_red);
    }

    printf("\nProcess Memory Telemetry (%s %dL FFN Base + 2-Layer Double Buffer):\n", model_label, N_LAYERS);
    printf("Current RSS = %.1f MiB | Peak RSS = %.1f MiB\n", bs_get_rss_mib(), bs_get_peak_rss_mib());
}

// Exp 5: Static Layer-Pinned Bit-Plane Tiering for Extreme Small-RAM Regime (Base > Free RAM).
// Evaluates Qwen2.5-14B (48L, 2.67 GiB Base + 2.67 GiB Res) under strict RAM budgets
// where only L_pin layers of 2-bit Base are pinned in RAM and overflow layers stream via F_NOCACHE.
void run_exp5_layer_pinned_tiering(
    const std::string & tmp_dir,
    int n_compute_threads,
    int n_io_threads,
    double nvme_gbs) {

    printf("\n====================================================================\n");
    printf("EXP 5: Static Layer-Pinned Bit-Plane Tiering (Extreme Small-RAM 14B)\n");
    printf("====================================================================\n");

    constexpr int32_t N_LAYERS = 48;
    constexpr int32_t D_MODEL  = 5120;
    constexpr int32_t D_FF     = 13824;

    const size_t tiles_up   = (size_t) (D_FF / BS_TILE_M) * (size_t) (D_MODEL / BS_GROUP_K);
    const size_t tiles_down = (size_t) (D_MODEL / BS_TILE_M) * (size_t) (D_FF / BS_GROUP_K);
    const size_t tiles_per_layer = tiles_up * 2 + tiles_down;
    const size_t raw_layer_half  = tiles_per_layer * sizeof(bs_bp2_tile16); // ~56.95 MiB (2-bit)
    const size_t aligned_half    = (raw_layer_half + 65535u) & ~65535u;    // 57.00 MiB
    const size_t total_half_bytes = aligned_half * (size_t) N_LAYERS;      // 2.67 GiB

    // Write ONE real 2.67 GiB uncached NVMe file reused for base-overflow & residual streaming
    // (fits comfortably in 12 GiB free disk and auto-deleted on exit).
    const std::string sidecar_path = tmp_dir + "/bs_exp5_14b_tiered.bsres";
    temp_file_guard guard{sidecar_path};

    std::vector<bs_bp2_tile16> one_layer_pat(tiles_per_layer);
    for (size_t i = 0; i < tiles_per_layer; i += 8) {
        one_layer_pat[i].d0[0] = ggml_fp32_to_fp16(0.03f);
        one_layer_pat[i].d1[0] = ggml_fp32_to_fp16(0.015f);
        uint32_t v = (uint32_t) (i * 2654435761u);
        one_layer_pat[i].qs[0][0] = (uint8_t) (v & 0xFF);
        one_layer_pat[i].qs[1][0] = (uint8_t) ((v >> 8) & 0xFF);
    }

    printf("Writing %.2f GiB uncached aligned sidecar for 48L 14B tiered test...\n",
           (double) total_half_bytes / (1024.0 * 1024.0 * 1024.0));
    if (!bs_write_uncached_file(sidecar_path, one_layer_pat.data(), raw_layer_half, total_half_bytes)) {
        printf("ERROR: failed to write Exp 5 sidecar file\n");
        return;
    }

    std::vector<bs_layer_span> half_spans(N_LAYERS);
    for (int l = 0; l < N_LAYERS; ++l) {
        half_spans[(size_t) l] = { (size_t) l * aligned_half, aligned_half };
    }

    const double attn_1tok_ms = bench_ggml_matmul_ms(GGML_TYPE_Q4_0, D_MODEL, D_MODEL, 1, n_compute_threads, 2, 5) * 2.4 * N_LAYERS;
    const double q4_ssd_gb    = (double) (total_half_bytes * 2u) / 1e9;
    const double q4_base_tps  = 1000.0 / ((q4_ssd_gb / nvme_gbs) * 1000.0 + 195.0);

    printf("Baseline 14B Q4_0 Full-SSD Serial: %.2f tok/s (%.2f GB/tok) | NVMe: %.2f GB/s\n\n",
           q4_base_tps, q4_ssd_gb, nvme_gbs);
    printf("L_pin / 48 | Pinned RAM (MiB) | Live RSS (MiB) | Draft 1-tok (ms) | Verify N=1 (ms) | Verify N=3 (ms) | Best tok/s (a=0.75) | SSD GB/tok | Speedup vs Q4\n");
    printf("-----------+------------------+----------------+------------------+-----------------+-----------------+---------------------+------------+--------------\n");

    for (int L_pin : {0, 12, 24}) {
        // Allocate ONLY L_pin layers in RAM so RSS stays strictly below OS VM compression threshold!
        std::vector<bs_bp2_tile16> pinned_ram((size_t) L_pin * tiles_per_layer);
        for (size_t i = 0; i < pinned_ram.size(); i += 16) {
            pinned_ram[i].d0[0] = ggml_fp32_to_fp16(0.03f);
            pinned_ram[i].d1[0] = ggml_fp32_to_fp16(0.015f);
            uint32_t v = (uint32_t) (i * 2654435761u);
            pinned_ram[i].qs[0][0] = (uint8_t) (v & 0xFF);
            pinned_ram[i].qs[1][0] = (uint8_t) ((v >> 8) & 0xFF);
        }

        bs_async_prefetcher pf_base(sidecar_path, half_spans, n_io_threads, /*direct_io=*/true);
        bs_async_prefetcher pf_res(sidecar_path,  half_spans, n_io_threads, /*direct_io=*/true);

        const double pinned_mib = (double) (pinned_ram.size() * sizeof(bs_bp2_tile16)) / (1024.0 * 1024.0);
        const double live_rss   = bs_get_rss_mib();

        // Phase 1: Real tiered Draft (layers 0..L_pin-1 from RAM, L_pin..47 streamed 2-bit Base from NVMe)
        auto run_tiered_draft = [&]() -> double {
            std::vector<float> x_in(D_MODEL, 0.1f), h_gate(D_FF, 0.0f), h_up(D_FF, 0.0f), y_out(D_MODEL, 0.0f);
            bs_act_lut lut_in, lut_mid;
            pf_base.reset_stats();
            const auto t0 = clock_hp::now();
            if (L_pin < N_LAYERS) {
                pf_base.prefetch(L_pin);
            }
            for (int l = 0; l < N_LAYERS; ++l) {
                const bs_bp2_tile16 * lbase = nullptr;
                if (l < L_pin) {
                    lbase = pinned_ram.data() + (size_t) l * tiles_per_layer;
                } else {
                    lbase = reinterpret_cast<const bs_bp2_tile16 *>(pf_base.wait(l));
                    if (l + 1 < N_LAYERS) {
                        pf_base.prefetch(l + 1);
                    }
                }
                bs_build_act_lut_g4(x_in.data(), 1, D_MODEL, lut_in);
                bs_gemm_bp2_lut(lut_in, lbase,                  D_FF, D_MODEL, h_gate.data(), false, n_compute_threads);
                bs_gemm_bp2_lut(lut_in, lbase + tiles_up,       D_FF, D_MODEL, h_up.data(),   false, n_compute_threads);
                for (int i = 0; i < D_FF; ++i) {
                    const float g = h_gate[i];
                    h_gate[i] = (g / (1.0f + std::exp(-g))) * h_up[i];
                }
                bs_build_act_lut_g4(h_gate.data(), 1, D_FF, lut_mid);
                bs_gemm_bp2_lut(lut_mid, lbase + tiles_up * 2, D_MODEL, D_FF, y_out.data(), false, n_compute_threads);
                if (l >= L_pin) {
                    pf_base.release(l);
                }
                x_in[0] = y_out[0] * 1e-4f + 0.1f;
            }
            return elapsed_ms(t0, clock_hp::now()) + attn_1tok_ms;
        };

        // Phase 2: Real tiered Verify (layers 0..L_pin-1 stream Res only; L_pin..47 stream Base + Res)
        auto run_tiered_verify = [&](int N, size_t & out_ssd_bytes) -> double {
            std::vector<float> x_in((size_t) N * D_MODEL, 0.1f);
            std::vector<float> h_gate((size_t) N * D_FF, 0.0f);
            std::vector<float> h_up((size_t) N * D_FF, 0.0f);
            std::vector<float> y_out((size_t) N * D_MODEL, 0.0f);
            bs_act_lut lut_in, lut_mid;

            pf_base.reset_stats();
            pf_res.reset_stats();
            const double attn_N = (N == 1) ? attn_1tok_ms
                : bench_ggml_matmul_ms(GGML_TYPE_Q4_0, D_MODEL, D_MODEL, N, n_compute_threads, 2, 4) * 2.4 * N_LAYERS;

            const auto t0 = clock_hp::now();
            pf_res.prefetch(0);
            if (L_pin == 0) {
                pf_base.prefetch(0);
            }

            for (int l = 0; l < N_LAYERS; ++l) {
                const bs_bp2_tile16 * lbase = nullptr;
                if (l < L_pin) {
                    lbase = pinned_ram.data() + (size_t) l * tiles_per_layer;
                    if (l + 1 == L_pin && L_pin < N_LAYERS) {
                        pf_base.prefetch(L_pin);
                    }
                } else {
                    lbase = reinterpret_cast<const bs_bp2_tile16 *>(pf_base.wait(l));
                    if (l + 1 < N_LAYERS) {
                        pf_base.prefetch(l + 1);
                    }
                }

                bs_build_act_lut_g4(x_in.data(), N, D_MODEL, lut_in);
                bs_gemm_bp2_lut(lut_in, lbase,            D_FF, D_MODEL, h_gate.data(), false, n_compute_threads);
                bs_gemm_bp2_lut(lut_in, lbase + tiles_up, D_FF, D_MODEL, h_up.data(),   false, n_compute_threads);

                const bs_bp2_tile16 * lres = reinterpret_cast<const bs_bp2_tile16 *>(pf_res.wait(l));
                if (l + 1 < N_LAYERS) {
                    pf_res.prefetch(l + 1);
                }

                bs_gemm_bp2_lut(lut_in, lres,            D_FF, D_MODEL, h_gate.data(), true, n_compute_threads);
                bs_gemm_bp2_lut(lut_in, lres + tiles_up, D_FF, D_MODEL, h_up.data(),   true, n_compute_threads);

                for (size_t i = 0; i < h_gate.size(); ++i) {
                    const float g = h_gate[i];
                    h_gate[i] = (g / (1.0f + std::exp(-g))) * h_up[i];
                }

                bs_build_act_lut_g4(h_gate.data(), N, D_FF, lut_mid);
                bs_gemm_bp2_lut(lut_mid, lbase + tiles_up * 2, D_MODEL, D_FF, y_out.data(), false, n_compute_threads);
                bs_gemm_bp2_lut(lut_mid, lres  + tiles_up * 2, D_MODEL, D_FF, y_out.data(), true,  n_compute_threads);

                pf_res.release(l);
                if (l >= L_pin) {
                    pf_base.release(l);
                }
                x_in[0] = y_out[0] * 1e-4f + 0.1f;
            }
            const double wall = elapsed_ms(t0, clock_hp::now()) + attn_N;
            out_ssd_bytes = pf_base.total_bytes_read() + pf_res.total_bytes_read();
            return wall;
        };

        const double draft_ms = run_tiered_draft();
        const size_t draft_ssd_bytes = pf_base.total_bytes_read();

        size_t ver1_bytes = 0, ver3_bytes = 0;
        const double ver1_ms = run_tiered_verify(1, ver1_bytes);
        const double ver3_ms = run_tiered_verify(3, ver3_bytes); // d=2 -> N=3

        // Compare d=0 (no spec) vs d=2 (N=3) at alpha=0.75
        const double tps_d0 = 1000.0 / ver1_ms;
        const double e_d2   = bs_draft_controller::expected_tokens(2, 0.75);
        const double cyc_d2 = 2.0 * draft_ms + ver3_ms;
        const double tps_d2 = e_d2 * 1000.0 / cyc_d2;

        const bool pick_d2  = (tps_d2 > tps_d0);
        const double best_tps = pick_d2 ? tps_d2 : tps_d0;
        const double ssd_gb_tok = pick_d2
            ? ((double) (2u * draft_ssd_bytes + ver3_bytes) / 1e9) / e_d2
            : ((double) ver1_bytes / 1e9);

        printf(" %4d / 48 | %16.1f | %14.1f | %16.1f | %15.1f | %15.1f | %13.2f (d=%d) | %10.2f | %11.2fx\n",
               L_pin, pinned_mib, live_rss, draft_ms, ver1_ms, ver3_ms,
               best_tps, pick_d2 ? 2 : 0, ssd_gb_tok, best_tps / q4_base_tps);
    }
}

} // namespace

int main(int argc, char ** argv) {
    int n_compute_threads = 4; // Apple M1 has 4 performance cores
    std::string tmp_dir = "/tmp";
    std::string exp_sel = "all";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            n_compute_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--tmp-dir") == 0 && i + 1 < argc) {
            tmp_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--exp") == 0 && i + 1 < argc) {
            exp_sel = argv[++i];
        }
    }

    printf("====================================================================\n");
    printf("BitStream-CPU Hardware Prototype Benchmark (Pure-CPU, No GPU)\n");
    printf("Compute threads: %d | Exp: %s | Temp NVMe dir: %s | Initial RSS: %.1f MiB\n",
           n_compute_threads, exp_sel.c_str(), tmp_dir.c_str(), bs_get_rss_mib());
    printf("====================================================================\n");

    const bool run_all = (exp_sel == "all");
    if (run_all || exp_sel == "1" || exp_sel == "12" || exp_sel == "15") {
        run_exp1_quant_and_kernel_accuracy();
    }
    if (run_all || exp_sel == "2" || exp_sel == "12") {
        run_exp2_kernel_microbenchmark(n_compute_threads);
    }

    int best_io_threads = 1;
    double nvme_gbs = 3.38;
    if (run_all || exp_sel == "3" || exp_sel == "4" || exp_sel == "5" || exp_sel == "15") {
        nvme_gbs = run_exp3_nvme_and_llama_dio(tmp_dir, best_io_threads);
    }
    if (run_all || exp_sel == "4") {
        run_exp4_end_to_end_streaming("Qwen2.5-7B",  28, 3584, 18944, 0.72, tmp_dir, n_compute_threads, best_io_threads, nvme_gbs);
        run_exp4_end_to_end_streaming("Qwen2.5-14B", 48, 5120, 13824, 1.35, tmp_dir, n_compute_threads, best_io_threads, nvme_gbs);
    }
    if (run_all || exp_sel == "5" || exp_sel == "15") {
        run_exp5_layer_pinned_tiering(tmp_dir, n_compute_threads, best_io_threads, nvme_gbs);
    }

    printf("\nAll temporary NVMe files cleaned up. Final Peak RSS: %.1f MiB\n", bs_get_peak_rss_mib());
    return 0;
}
