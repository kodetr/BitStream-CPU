#include "bitstream-io.h"
#include "bitstream-quant.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

bool pread_all(int fd, void * dst, size_t len, uint64_t offset) {
    char * out = reinterpret_cast<char *>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, out + done, len - done, (off_t) (offset + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

struct metrics_t {
    double nmse = 0.0;
    double cos  = 0.0;
    double mae  = 0.0;
};

metrics_t compute_metrics(const float * ref, const float * rec, size_t n) {
    double err2 = 0.0, ref2 = 0.0, rec2 = 0.0, dot = 0.0, abs_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = (double) ref[i];
        const double q = (double) rec[i];
        const double d = w - q;
        err2    += d * d;
        ref2    += w * w;
        rec2    += q * q;
        dot     += w * q;
        abs_sum += std::fabs(d);
    }
    metrics_t m;
    m.nmse = (ref2 > 1e-18) ? (err2 / ref2) : 0.0;
    m.cos  = (ref2 > 1e-18 && rec2 > 1e-18) ? (dot / std::sqrt(ref2 * rec2)) : 0.0;
    m.mae  = (n > 0) ? (abs_sum / (double) n) : 0.0;
    return m;
}

metrics_t eval_ggml_type(ggml_type tp, const float * W, int32_t M, int32_t K, double & out_bpw, double & out_ms) {
    const ggml_type_traits * tr = ggml_get_type_traits(tp);
    const size_t row_bytes = ggml_row_size(tp, K);
    std::vector<uint8_t> qbuf((size_t) M * row_bytes);
    std::vector<float>   rec((size_t) M * (size_t) K);

    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t r = 0; r < M; ++r) {
        ggml_quantize_chunk(tp, W + (size_t) r * (size_t) K, qbuf.data() + (size_t) r * row_bytes, 0, 1, K, nullptr);
    }
    const auto t1 = std::chrono::steady_clock::now();
    out_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_bpw = (double) row_bytes * 8.0 / (double) K;

    for (int32_t r = 0; r < M; ++r) {
        tr->to_float(qbuf.data() + (size_t) r * row_bytes, rec.data() + (size_t) r * (size_t) K, K);
    }
    return compute_metrics(W, rec.data(), (size_t) M * (size_t) K);
}

bool load_real_tensor_slice(
    const std::string & gguf_path,
    const std::string & tensor_name,
    int32_t max_rows,
    std::vector<float> & out_W,
    int32_t & out_M,
    int32_t & out_K,
    std::string & out_orig_type) {

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp = { true, &ctx_meta };
    gguf_context * ctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!ctx || !ctx_meta) {
        if (ctx) gguf_free(ctx);
        if (ctx_meta) ggml_free(ctx_meta);
        return false;
    }
    const int64_t tid = gguf_find_tensor(ctx, tensor_name.c_str());
    if (tid < 0) {
        gguf_free(ctx);
        ggml_free(ctx_meta);
        return false;
    }
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    const ggml_type tp = gguf_get_tensor_type(ctx, tid);
    out_orig_type = ggml_type_name(tp);
    const int32_t K = (int32_t) ne[0];
    const int32_t M_full = (int32_t) ne[1];
    const int32_t M = (max_rows > 0) ? (std::min(M_full, max_rows) & ~15) : (M_full & ~15);
    const size_t row_bytes = ggml_row_size(tp, K);
    const uint64_t off = (uint64_t) gguf_get_data_offset(ctx) + (uint64_t) gguf_get_tensor_offset(ctx, tid);

    int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        gguf_free(ctx);
        ggml_free(ctx_meta);
        return false;
    }
    std::vector<uint8_t> raw((size_t) M * row_bytes);
    const bool ok = pread_all(fd, raw.data(), raw.size(), off);
    ::close(fd);
    gguf_free(ctx);
    ggml_free(ctx_meta);
    if (!ok) return false;

    out_W.resize((size_t) M * (size_t) K);
    if (tp == GGML_TYPE_F32) {
        std::memcpy(out_W.data(), raw.data(), out_W.size() * sizeof(float));
    } else {
        const ggml_type_traits * tr = ggml_get_type_traits(tp);
        if (!tr || !tr->to_float) return false;
        for (int32_t r = 0; r < M; ++r) {
            tr->to_float(raw.data() + (size_t) r * row_bytes, out_W.data() + (size_t) r * (size_t) K, K);
        }
    }
    out_M = M;
    out_K = K;
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string gguf_path;
    int32_t max_rows = 512;
    int32_t mid_layer = 14;
    int32_t last_layer = 27;

    for (int i = 1; i < argc; ++i) {
        if      (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) gguf_path = argv[++i];
        else if (std::strcmp(argv[i], "--rows")  == 0 && i + 1 < argc) max_rows  = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mid")   == 0 && i + 1 < argc) mid_layer = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--last")  == 0 && i + 1 < argc) last_layer = std::atoi(argv[++i]);
    }
    if (gguf_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <pretrained.gguf> [--rows 512] [--mid 14] [--last 27]\n", argv[0]);
        return 1;
    }

    std::printf("==================================================================================\n");
    std::printf("BitStream-CPU Real Pretrained Weight Quantization & Sensitivity Benchmark\n");
    std::printf("Source GGUF: %s | Slice Rows: %d\n", gguf_path.c_str(), max_rows);
    std::printf("==================================================================================\n");

    const std::string tensors[3] = {
        "blk.0.ffn_gate.weight",
        "blk." + std::to_string(mid_layer) + ".ffn_up.weight",
        "blk." + std::to_string(last_layer) + ".ffn_down.weight",
    };

    std::vector<float> mid_W;
    int32_t mid_M = 0, mid_K = 0;

    for (int ti = 0; ti < 3; ++ti) {
        std::vector<float> W;
        int32_t M = 0, K = 0;
        std::string orig_tp;
        if (!load_real_tensor_slice(gguf_path, tensors[ti], max_rows, W, M, K, orig_tp)) {
            std::printf("SKIP %s (not found)\n", tensors[ti].c_str());
            continue;
        }
        if (ti == 1) {
            mid_W = W; mid_M = M; mid_K = K;
        }
        const size_t N_el = (size_t) M * (size_t) K;
        std::printf("\n--- Real Tensor: %s [%dx%d, src=%s] ---\n", tensors[ti].c_str(), M, K, orig_tp.c_str());
        std::printf("%-34s |  BPW | Base NMSE | Base Cos | Base MAE | Full NMSE | Full Cos | Full MAE | Time(ms)\n", "Method");
        std::printf("-----------------------------------+------+-----------+----------+----------+-----------+----------+----------+---------\n");

        // 1. Upstream ggml single-tier quantizers
        const struct { const char * name; ggml_type tp; } ggmls[] = {
            { "ggml Q2_K   (single-tier)", GGML_TYPE_Q2_K },
            { "ggml Q3_K   (single-tier)", GGML_TYPE_Q3_K },
            { "ggml Q4_0   (single-tier)", GGML_TYPE_Q4_0 },
            { "ggml IQ4_XS (single-tier)", GGML_TYPE_IQ4_XS },
            { "ggml Q4_K   (single-tier)", GGML_TYPE_Q4_K },
        };
        for (const auto & g : ggmls) {
            double bpw = 0.0, ms = 0.0;
            const metrics_t m = eval_ggml_type(g.tp, W.data(), M, K, bpw, ms);
            std::printf("%-34s | %4.2f | %9s | %8s | %8s | %9.6f | %8.5f | %8.6f | %8.1f\n",
                        g.name, bpw, "-", "-", "-", m.nmse, m.cos, m.mae, ms);
        }

        // 2. Greedy 2-Stage BP2+2 (G=128, 4.50 bpw)
        {
            bs_split_matrix sm;
            const auto t0 = std::chrono::steady_clock::now();
            bs_quantize_bp2_2(W.data(), M, K, nullptr, 8, sm);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::vector<float> rec_b(N_el), rec_f(N_el);
            bs_dequantize_split_matrix(sm, false, rec_b.data());
            bs_dequantize_split_matrix(sm, true,  rec_f.data());
            const metrics_t mb = compute_metrics(W.data(), rec_b.data(), N_el);
            const metrics_t mf = compute_metrics(W.data(), rec_f.data(), N_el);
            std::printf("%-34s | 4.50 | %9.6f | %8.5f | %8.6f | %9.6f | %8.5f | %8.6f | %8.1f\n",
                        "Greedy 2-Stage BP2+2 (G=128)", mb.nmse, mb.cos, mb.mae, mf.nmse, mf.cos, mf.mae, ms);
        }

        // 3. Joint Nested BP2+2 (G=128, lam=0.15, 4.50 bpw)
        {
            bs_split_matrix sm;
            const auto t0 = std::chrono::steady_clock::now();
            bs_quantize_bp2_2_joint(W.data(), M, K, nullptr, 0.15f, 8, sm);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::vector<float> rec_b(N_el), rec_f(N_el);
            bs_dequantize_split_matrix(sm, false, rec_b.data());
            bs_dequantize_split_matrix(sm, true,  rec_f.data());
            const metrics_t mb = compute_metrics(W.data(), rec_b.data(), N_el);
            const metrics_t mf = compute_metrics(W.data(), rec_f.data(), N_el);
            std::printf("%-34s | 4.50 | %9.6f | %8.5f | %8.6f | %9.6f | %8.5f | %8.6f | %8.1f\n",
                        "Joint Nested BP2+2 (G=128,l=0.15)", mb.nmse, mb.cos, mb.mae, mf.nmse, mf.cos, mf.mae, ms);
        }

        // 4. BitStream BP2+2-K (G=32 4-bit sub-scales, lam=0.15, 5.00 bpw)
        {
            bs_split_matrix_k mk;
            const auto t0 = std::chrono::steady_clock::now();
            bs_quantize_bp2k_joint(W.data(), M, K, nullptr, 0.15f, 8, mk);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::vector<float> rec_b(N_el), rec_f(N_el);
            bs_dequantize_split_matrix_k(mk, false, rec_b.data());
            bs_dequantize_split_matrix_k(mk, true,  rec_f.data());
            const metrics_t mb = compute_metrics(W.data(), rec_b.data(), N_el);
            const metrics_t mf = compute_metrics(W.data(), rec_f.data(), N_el);
            std::printf("%-34s | 5.00 | %9.6f | %8.5f | %8.6f | %9.6f | %8.5f | %8.6f | %8.1f\n",
                        "BitStream BP2+2-K (G=32,l=0.15)", mb.nmse, mb.cos, mb.mae, mf.nmse, mf.cos, mf.mae, ms);
        }
    }

    // Sensitivity analysis on real middle-layer FFN tensor
    if (!mid_W.empty()) {
        const size_t N_el = (size_t) mid_M * (size_t) mid_K;
        std::printf("\n=== Sensitivity Analysis on Real %s [%dx%d] ===\n", tensors[1].c_str(), mid_M, mid_K);

        std::printf("\n(a) Lambda Trade-off (BP2+2-K, G=32, iter=8):\n");
        std::printf("  lambda | Base NMSE | Base Cos | Full NMSE | Full Cos | Full MAE | Time(ms)\n");
        for (float lam : { 0.00f, 0.05f, 0.15f, 0.25f, 0.40f }) {
            bs_split_matrix_k mk;
            const auto t0 = std::chrono::steady_clock::now();
            bs_quantize_bp2k_joint(mid_W.data(), mid_M, mid_K, nullptr, lam, 8, mk);
            const auto t1 = std::chrono::steady_clock::now();
            std::vector<float> rec_b(N_el), rec_f(N_el);
            bs_dequantize_split_matrix_k(mk, false, rec_b.data());
            bs_dequantize_split_matrix_k(mk, true,  rec_f.data());
            const metrics_t mb = compute_metrics(mid_W.data(), rec_b.data(), N_el);
            const metrics_t mf = compute_metrics(mid_W.data(), rec_f.data(), N_el);
            std::printf("   %5.2f | %9.6f | %8.5f | %9.6f | %8.5f | %8.6f | %8.1f\n",
                        lam, mb.nmse, mb.cos, mf.nmse, mf.cos, mf.mae,
                        std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        std::printf("\n(b) Alternating Minimization Iterations (BP2+2-K, G=32, lambda=0.15):\n");
        std::printf("  n_iter | Base NMSE | Base Cos | Full NMSE | Full Cos | Time(ms)\n");
        for (int it : { 2, 4, 6, 8, 12 }) {
            bs_split_matrix_k mk;
            const auto t0 = std::chrono::steady_clock::now();
            const bs_quant_stats st = bs_quantize_bp2k_joint(mid_W.data(), mid_M, mid_K, nullptr, 0.15f, it, mk);
            const auto t1 = std::chrono::steady_clock::now();
            std::printf("  %6d | %9.6f | %8.5f | %9.6f | %8.5f | %8.1f\n",
                        it, st.base_nmse, st.base_cos, st.full_nmse, st.full_cos,
                        std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        std::printf("\n(c) Group Size & Sub-Scale Precision (lambda=0.15, iter=8):\n");
        std::printf("  Config                      |  BPW | Base NMSE | Base Cos | Full NMSE | Full Cos\n");
        for (int G : { 128, 64, 32 }) {
            const bs_quant_stats st = bs_eval_bp2_2_joint_group(mid_W.data(), mid_M, mid_K, nullptr, G, 0.15f, 8);
            const double bpw = 4.0 + 4.0 * 16.0 / (double) G;
            std::printf("  FP16 scales (G=%3d)         | %4.2f | %9.6f | %8.5f | %9.6f | %8.5f\n",
                        G, bpw, st.base_nmse, st.base_cos, st.full_nmse, st.full_cos);
        }
        {
            bs_split_matrix_k mk;
            const bs_quant_stats st = bs_quantize_bp2k_joint(mid_W.data(), mid_M, mid_K, nullptr, 0.15f, 8, mk);
            std::printf("  BP2+2-K 4-bit sub-sc (G=32) | 5.00 | %9.6f | %8.5f | %9.6f | %8.5f\n",
                        st.base_nmse, st.base_cos, st.full_nmse, st.full_cos);
        }
    }

    std::printf("\nPeak RSS: %.1f MiB | Phys Footprint: %.1f MiB\n",
                bs_get_peak_rss_mib(), bs_get_phys_footprint_mib());
    return 0;
}

