#pragma once

#include "bitstream-controller.h"
#include "bitstream-format.h"
#include "bitstream-io.h"
#include "bitstream-lut.h"
#include "bitstream-quant.h"

#include "ggml.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

enum bs_exec_mode {
    BS_MODE_DRAFT  = 0, // RAM-only 2-bit base planes (fast draft)
    BS_MODE_VERIFY = 1, // Full 4-bit (base + async NVMe Direct I/O residual + shared LUT)
};

struct bs_runtime_config {
    std::string bsbase_path;
    std::string bsres_path;
    int         n_threads      = 4;    // compute threads for Shared-LUT NEON GEMM
    int         n_io_threads   = 1;    // pread threads (1 saturates contiguous NVMe on M1)
    int         n_pin_layers   = -1;   // -1 = pin all base layers in RAM; 0..n_layer = static tiering L_pin
    bool        direct_io      = true;
    bool        use_shared_lut = true; // false = rebuild activation LUT before residual (ablation)
    bool        use_overlap    = true; // false = synchronous read_sync instead of async double-buffer (ablation)
};

struct bs_runtime_stats {
    uint64_t draft_ffn_calls  = 0;
    uint64_t verify_ffn_calls = 0;
    double   draft_ffn_ms     = 0.0;
    double   verify_ffn_ms    = 0.0;
    size_t   ssd_res_bytes    = 0;
    size_t   ssd_base_bytes   = 0;
};

// Runtime bridging llama.cpp build_ffn() hook with BitStream-CPU BP2+2-K bit-plane streaming.
class bs_runtime {
public:
    bs_runtime() = default;

    bool init(const bs_runtime_config & cfg, std::string & err_msg);

    void set_mode(bs_exec_mode mode) { mode_ = mode; }
    bs_exec_mode mode() const { return mode_; }
    void set_use_shared_lut(bool v) { use_shared_lut_ = v; }
    void set_use_overlap(bool v)    { use_overlap_    = v; }
    bool use_shared_lut() const { return use_shared_lut_; }
    bool use_overlap()    const { return use_overlap_; }
    bool is_direct_io()   const { return pf_res_ ? pf_res_->is_direct_io() : false; }

    int32_t n_layer() const { return hdr_.n_layer; }
    int32_t d_model() const { return hdr_.d_model; }
    int32_t d_ff()    const { return hdr_.d_ff; }
    int32_t l_pin()   const { return l_pin_; }

    size_t pinned_ram_bytes() const;
    size_t io_buffer_bytes()  const;

    bs_runtime_stats get_stats() const;
    void reset_stats();

    // Hook registered in llama_context_params::ffn_hook (user_data = this).
    static void ffn_hook(
        struct ggml_tensor * dst,
        const struct ggml_tensor * inp,
        int32_t il,
        void * user_data);

private:
    void execute_layer(struct ggml_tensor * dst, const struct ggml_tensor * inp, int32_t il);

    bs_sidecar_header hdr_{};
    bs_exec_mode      mode_           = BS_MODE_VERIFY;
    int               n_threads_      = 4;
    int32_t           l_pin_          = 0;
    bool              use_shared_lut_ = true;
    bool              use_overlap_    = true;

    // Static layer-pinned RAM storage for layers 0 .. l_pin_ - 1
    std::vector<std::vector<bs_bp2k_tile16>> pinned_base_;

    // Async Direct I/O double-buffer stream for residual planes (all layers)
    std::unique_ptr<bs_async_prefetcher> pf_res_;
    // Optional async Direct I/O stream for overflow base planes (layers l_pin_ .. n_layer - 1)
    std::unique_ptr<bs_async_prefetcher> pf_base_;

    // Reusable per-forward scratch buffers and shared activation LUTs
    bs_act_lut         lut_up_;
    bs_act_lut         lut_down_;
    std::vector<float> gate_buf_;
    std::vector<float> up_buf_;

    uint64_t draft_calls_  = 0;
    uint64_t verify_calls_ = 0;
    double   draft_ms_     = 0.0;
    double   verify_ms_    = 0.0;
};

using bs_token_cb = bool (*)(llama_token tok, void * user_data);

struct bs_generate_params {
    int32_t     n_predict     = 32;
    int32_t     draft_len     = 4;     // 0 = direct verify baseline (no speculation)
    float       temp          = 0.0f;  // <= 0 = greedy argmax, > 0 = Leviathan stochastic rejection sampling
    bool        adaptive_d    = false; // enable online bs_draft_controller
    uint32_t    seed          = 42u;
    bs_token_cb on_token      = nullptr;
    void *      on_token_data = nullptr;
};

struct bs_generate_result {
    std::vector<llama_token> tokens;
    int32_t  n_cycles          = 0;
    int32_t  n_drafted_total   = 0;
    int32_t  n_tested_total    = 0;
    int32_t  n_accepted_total  = 0;
    int32_t  final_draft_len   = 0;
    double   acceptance_rate   = 0.0; // MLE per-token alpha = n_accepted / n_tested
    double   tokens_per_verify = 0.0;
    double   prefill_ms              = 0.0;
    double   decode_ms               = 0.0;
    double   p50_itl_ms              = 0.0;
    double   p95_itl_ms              = 0.0;
    size_t   ssd_bytes_decode        = 0;
    uint64_t kernel_disk_bytes_decode = 0;
};

struct bs_num_equiv_result {
    int32_t n_positions    = 0;
    double  max_abs_err    = 0.0;
    double  mean_abs_err   = 0.0;
    double  mean_kl_div    = 0.0;
    double  max_kl_div     = 0.0;
    double  top1_agree_pct = 0.0;
    double  top5_agree_pct = 0.0;
    double  kv_rollback_max_err = 0.0; // logit diff after draft+rollback+verify vs clean d=0
};

// Quantitative numerical & KV-cache consistency audit between d=0 single-token verify
// and batched verify (N = d + 1) after draft + KV-cache rollback on identical token sequence.
bool bs_verify_numerical_equivalence(
    struct llama_context * ctx,
    bs_runtime & rt,
    const std::vector<llama_token> & prompt,
    const std::vector<llama_token> & seq_tokens,
    int32_t draft_len,
    bs_num_equiv_result & out,
    std::string & err_msg);

// Run exact lossless self-speculative decoding on a single llama_context with shared KV cache.
// Guarantees token-for-token equivalence (greedy) or exact target distribution (temp > 0) vs BS_MODE_VERIFY.
bool bs_self_speculative_generate(
    struct llama_context * ctx,
    bs_runtime & rt,
    const std::vector<llama_token> & prompt,
    const bs_generate_params & params,
    bs_generate_result & out,
    std::string & err_msg);

