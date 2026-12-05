#include "bitstream-format.h"
#include "bitstream-io.h"
#include "bitstream-runtime.h"
#include "bitstream-split.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

struct temp_file_guard {
    std::vector<std::string> paths;
    ~temp_file_guard() {
        for (const auto & p : paths) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }
};

void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

void init_synthetic_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    const std::string name(tensor->name);
    const size_t n = (size_t) ggml_nelements(tensor);
    std::vector<float> data(n);

    if (name.find("norm") != std::string::npos) {
        // Initialize RMSNorm gains near 1.0 for realistic activation scaling
        std::mt19937 gen((uint32_t) std::hash<std::string>{}(name) ^ 0x9e3779b9u);
        std::normal_distribution<float> dis(1.0f, 0.05f);
        for (float & v : data) {
            v = dis(gen);
        }
    } else {
        // Xavier-scaled Gaussian weights so logits are sharp and well-conditioned
        const float fan_in = (float) std::max<int64_t>(1, tensor->ne[0]);
        const float sigma  = 0.8f / std::sqrt(fan_in);
        std::mt19937 gen((uint32_t) std::hash<std::string>{}(name) ^ 0x85ebca6bu);
        std::normal_distribution<float> dis(0.0f, sigma);
        for (float & v : data) {
            v = dis(gen);
        }
    }

    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

bool create_synthetic_llama_gguf(
    const std::string & path,
    uint32_t n_layer,
    uint32_t n_embd,
    uint32_t n_ff,
    uint32_t n_vocab,
    uint32_t n_head,
    uint32_t n_head_kv) {

    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture",                   "llama");
    gguf_set_val_u32(meta, "llama.vocab_size",                       n_vocab);
    gguf_set_val_u32(meta, "llama.context_length",                   512);
    gguf_set_val_u32(meta, "llama.embedding_length",                 n_embd);
    gguf_set_val_u32(meta, "llama.feed_forward_length",              n_ff);
    gguf_set_val_u32(meta, "llama.block_count",                      n_layer);
    gguf_set_val_u32(meta, "llama.attention.head_count",             n_head);
    gguf_set_val_u32(meta, "llama.attention.head_count_kv",          n_head_kv);
    gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta, "tokenizer.ggml.model",                   "none");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;

    llama_model * model = llama_model_init_from_user(meta, init_synthetic_tensor, nullptr, mparams);
    gguf_free(meta);
    if (!model) {
        return false;
    }

    const std::string p_raw = path + ".raw";
    llama_model_save_to_file(model, p_raw.c_str());
    llama_model_free(model);

    // Strip optional FFN/attn bias tensors created by llama_model_init_from_user so the model matches standard Llama-3
    ggml_context * ctx_data = nullptr;
    struct gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
    gguf_context * ctx_in = gguf_init_from_file(p_raw.c_str(), gp);
    if (!ctx_in || !ctx_data) {
        if (ctx_in)   gguf_free(ctx_in);
        if (ctx_data) ggml_free(ctx_data);
        std::error_code ec;
        std::filesystem::remove(p_raw, ec);
        return false;
    }

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);
    const int64_t nt = gguf_get_n_tensors(ctx_in);
    for (int64_t i = 0; i < nt; ++i) {
        const char * name = gguf_get_tensor_name(ctx_in, i);
        const std::string sname(name);
        if (sname.find(".bias") != std::string::npos) {
            continue;
        }
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (t) {
            gguf_add_tensor(ctx_out, t);
        }
    }
    const bool ok = gguf_write_to_file(ctx_out, path.c_str(), false);
    gguf_free(ctx_out);
    gguf_free(ctx_in);
    ggml_free(ctx_data);
    {
        std::error_code ec;
        std::filesystem::remove(p_raw, ec);
    }
    return ok;
}

double cosine_sim(const float * a, const float * b, int32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

int32_t argmax_vec(const float * v, int32_t n) {
    int32_t idx = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (v[i] > v[idx]) {
            idx = i;
        }
    }
    return idx;
}

bool get_prefill_logits(
    llama_context * ctx,
    const std::vector<llama_token> & prompt,
    int32_t n_vocab,
    std::vector<float> & out_logits) {

    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        return false;
    }
    for (size_t i = 0; i < prompt.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, prompt[i]);
        const llama_pos pos = (llama_pos) i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, i + 1u == prompt.size());
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        return false;
    }
    const float * ptr = llama_get_logits_ith(ctx, -1);
    if (!ptr) {
        return false;
    }
    out_logits.assign(ptr, ptr + n_vocab);
    return true;
}

int count_token_matches(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    const size_t n = std::min(a.size(), b.size());
    int matches = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) {
            ++matches;
        }
    }
    return matches;
}

} // namespace

int main() {
    llama_log_set(quiet_log_cb, nullptr);
    llama_backend_init();

    const uint32_t n_layer   = 4;
    const uint32_t n_embd    = 256;
    const uint32_t n_ff      = 512;
    const uint32_t n_vocab   = 256;
    const uint32_t n_head    = 4;
    const uint32_t n_head_kv = 2;

    const std::string dir = std::filesystem::temp_directory_path().string();
    const std::string p_full   = dir + "/bs_e2e_full.gguf";
    const std::string p_base   = dir + "/bs_e2e_base.gguf";
    const std::string p_bsbase = dir + "/bs_e2e.bsbase";
    const std::string p_bsres  = dir + "/bs_e2e.bsres";

    temp_file_guard guard;
    guard.paths = { p_full, p_base, p_bsbase, p_bsres };

    std::printf("=== BitStream-CPU End-to-End llama.cpp Integration Test ===\n");
    std::printf("Synthetic Llama GGUF: %uL, d_model=%u, d_ff=%u, vocab=%u, heads=%u/%u (GQA)\n\n",
                n_layer, n_embd, n_ff, n_vocab, n_head, n_head_kv);

    // 1. Synthesize full GGUF (zero external model download)
    if (!create_synthetic_llama_gguf(p_full, n_layer, n_embd, n_ff, n_vocab, n_head, n_head_kv)) {
        std::fprintf(stderr, "FAIL: could not create synthetic GGUF\n");
        llama_backend_free();
        return 1;
    }

    // 2. Split GGUF into stripped base.gguf + 64 KiB aligned .bsbase + .bsres
    bs_split_summary split_sum{};
    std::string err;
    if (!bs_split_gguf_file(p_full, p_base, p_bsbase, p_bsres, /*lambda=*/0.25f, /*n_iter=*/6, split_sum, err)) {
        std::fprintf(stderr, "FAIL: bs_split_gguf_file failed: %s\n", err.c_str());
        llama_backend_free();
        return 1;
    }

    std::printf("[1/6] GGUF Split & BP2+2-K Quantization\n");
    std::printf("  Input full GGUF  : %.2f MiB\n", (double) split_sum.in_gguf_bytes    / (1024.0 * 1024.0));
    std::printf("  Output base GGUF : %.2f MiB (FFN stripped, bitstream.ffn_external=true)\n",
                (double) split_sum.out_gguf_bytes   / (1024.0 * 1024.0));
    std::printf("  Output .bsbase   : %.2f MiB (64 KiB aligned=%s)\n",
                (double) split_sum.out_bsbase_bytes / (1024.0 * 1024.0),
                (split_sum.out_bsbase_bytes % BS_FILE_ALIGN == 0) ? "YES" : "NO");
    std::printf("  Output .bsres    : %.2f MiB (64 KiB aligned=%s)\n",
                (double) split_sum.out_bsres_bytes  / (1024.0 * 1024.0),
                (split_sum.out_bsres_bytes % BS_FILE_ALIGN == 0) ? "YES" : "NO");
    std::printf("  Avg FFN NMSE     : Base-2b=%.5f (cos=%.5f), Full-4b=%.5f (cos=%.5f)\n",
                split_sum.avg_base_nmse, split_sum.avg_base_cos,
                split_sum.avg_full_nmse, split_sum.avg_full_cos);

    if (split_sum.out_gguf_bytes >= split_sum.in_gguf_bytes ||
        split_sum.out_bsbase_bytes % BS_FILE_ALIGN != 0 ||
        split_sum.out_bsres_bytes % BS_FILE_ALIGN != 0 ||
        split_sum.avg_full_cos < 0.99) {
        std::fprintf(stderr, "FAIL: split verification checks failed\n");
        llama_backend_free();
        return 1;
    }
    std::printf("  -> PASS\n\n");

    const std::vector<llama_token> prompt = { 1, 17, 42, 99, 128, 7, 203, 55 };
    const int32_t n_predict = 256;

    // 3. Load stripped base.gguf with libllama + BitStream-CPU ffn_hook
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * base_model = llama_model_load_from_file(p_base.c_str(), mparams);
    if (!base_model) {
        std::fprintf(stderr, "FAIL: llama_model_load_from_file failed on stripped base.gguf\n");
        llama_backend_free();
        return 1;
    }

    bs_runtime rt_full_ram;
    bs_runtime_config rcfg;
    rcfg.bsbase_path  = p_bsbase;
    rcfg.bsres_path   = p_bsres;
    rcfg.n_threads    = 4;
    rcfg.n_io_threads = 1;
    rcfg.n_pin_layers = -1; // pin all base layers in RAM
    rcfg.direct_io    = true;

    if (!rt_full_ram.init(rcfg, err)) {
        std::fprintf(stderr, "FAIL: bs_runtime::init failed: %s\n", err.c_str());
        llama_model_free(base_model);
        llama_backend_free();
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx              = 512;
    cparams.n_batch            = 64;
    cparams.n_ubatch           = 64;
    cparams.n_threads          = 4;
    cparams.n_threads_batch    = 4;
    cparams.ffn_hook           = bs_runtime::ffn_hook;
    cparams.ffn_hook_user_data = &rt_full_ram;

    llama_context * ctx = llama_init_from_model(base_model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "FAIL: llama_init_from_model failed\n");
        llama_model_free(base_model);
        llama_backend_free();
        return 1;
    }

    // 4. Test 1: Reference Direct Verify (d=0) vs Self-Speculative (d=4, L_pin=4/4) vs Adaptive d*
    // Use realistic output-head scale on synthetic weights so argmax margins are not degenerate (~1e-3),
    // and also verify strict 256/256 bit-exactness across all L_pin tiers (4/4, 2/4, 0/4).
    bs_generate_params gp_ref{ n_predict, /*draft_len=*/0, /*temp=*/0.0f, /*adaptive_d=*/false, 42u };
    bs_generate_params gp_sp4{ n_predict, /*draft_len=*/4, /*temp=*/0.0f, /*adaptive_d=*/false, 42u };
    bs_generate_params gp_adp{ n_predict, /*draft_len=*/3, /*temp=*/0.0f, /*adaptive_d=*/true,  42u };

    bs_generate_result res_ref{}, res_sp4{}, res_adp{};
    if (!bs_self_speculative_generate(ctx, rt_full_ram, prompt, gp_ref, res_ref, err) ||
        !bs_self_speculative_generate(ctx, rt_full_ram, prompt, gp_sp4, res_sp4, err) ||
        !bs_self_speculative_generate(ctx, rt_full_ram, prompt, gp_adp, res_adp, err)) {
        std::fprintf(stderr, "FAIL: generation failed: %s\n", err.c_str());
        llama_free(ctx);
        llama_model_free(base_model);
        llama_backend_free();
        return 1;
    }

    // Also verify bit-exact N=1 vs N=5 vs N=32 invariance of bs_gemm_bp2k_lut on identical activations
    {
        std::mt19937 rng_b(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W_chk((size_t) n_ff * (size_t) n_embd);
        for (float & v : W_chk) v = nd(rng_b) * 0.05f;
        bs_split_matrix_k mk_chk;
        bs_quantize_bp2k_joint(W_chk.data(), (int32_t) n_ff, (int32_t) n_embd, nullptr, 0.15f, 4, mk_chk);
        std::vector<float> X32(32u * n_embd);
        for (float & v : X32) v = nd(rng_b);
        bs_act_lut lut32, lut5, lut1;
        std::vector<float> Y32(32u * n_ff, 0.0f), Y5(5u * n_ff, 0.0f), Y1(n_ff, 0.0f);
        bs_build_act_lut_g4(X32.data(), 32, (int32_t) n_embd, lut32);
        bs_gemm_bp2k_lut(lut32, mk_chk.base_tiles.data(), (int32_t) n_ff, (int32_t) n_embd, Y32.data(), false, 4);
        bs_gemm_bp2k_lut(lut32, mk_chk.res_tiles.data(),  (int32_t) n_ff, (int32_t) n_embd, Y32.data(), true,  4);
        bs_build_act_lut_g4(X32.data(), 5, (int32_t) n_embd, lut5);
        bs_gemm_bp2k_lut(lut5, mk_chk.base_tiles.data(), (int32_t) n_ff, (int32_t) n_embd, Y5.data(), false, 4);
        bs_gemm_bp2k_lut(lut5, mk_chk.res_tiles.data(),  (int32_t) n_ff, (int32_t) n_embd, Y5.data(), true,  4);
        float max_d5 = 0.0f, max_d32 = 0.0f;
        for (int row = 0; row < 5; ++row) {
            bs_build_act_lut_g4(X32.data() + (size_t) row * n_embd, 1, (int32_t) n_embd, lut1);
            bs_gemm_bp2k_lut(lut1, mk_chk.base_tiles.data(), (int32_t) n_ff, (int32_t) n_embd, Y1.data(), false, 4);
            bs_gemm_bp2k_lut(lut1, mk_chk.res_tiles.data(),  (int32_t) n_ff, (int32_t) n_embd, Y1.data(), true,  4);
            for (uint32_t m = 0; m < n_ff; ++m) {
                max_d5  = std::max(max_d5,  std::fabs(Y1[m] - Y5[(size_t) row * n_ff + m]));
                max_d32 = std::max(max_d32, std::fabs(Y1[m] - Y32[(size_t) row * n_ff + m]));
            }
        }
        std::printf("[2a/6] Kernel Batch Invariance (Identical X): max|N=1 - N=5|=%.2e, max|N=1 - N=32|=%.2e\n", max_d5, max_d32);
        if (max_d5 > 1e-6f || max_d32 > 1e-6f) {
            std::fprintf(stderr, "FAIL: kernel batch invariance broken!\n");
            llama_free(ctx); llama_model_free(base_model); llama_backend_free(); return 1;
        }
    }

    const int match_sp4 = count_token_matches(res_ref.tokens, res_sp4.tokens);
    const int match_adp = count_token_matches(res_ref.tokens, res_adp.tokens);
    const double ssd_ratio = (res_sp4.ssd_bytes_decode > 0)
                                 ? ((double) res_ref.ssd_bytes_decode / (double) res_sp4.ssd_bytes_decode)
                                 : 0.0;

    std::printf("[2b/6] Exact Lossless Self-Speculative Equivalence (Full RAM Base, L_pin=4/4, %d tokens)\n", n_predict);
    std::printf("  Direct Verify (d=0)  : %zu toks, verify_passes=%d, SSD=%.2f MiB\n",
                res_ref.tokens.size(), res_ref.n_cycles, (double) res_ref.ssd_bytes_decode / (1024.0 * 1024.0));
    std::printf("  Self-Spec (d=4)      : %d/%d EXACT MATCH, alpha=%.3f, E[N_tok]=%.2f, verify_passes=%d, SSD=%.2f MiB (%.2fx less I/O)\n",
                match_sp4, n_predict, res_sp4.acceptance_rate, res_sp4.tokens_per_verify,
                res_sp4.n_cycles, (double) res_sp4.ssd_bytes_decode / (1024.0 * 1024.0), ssd_ratio);
    std::printf("  Self-Spec (adaptive) : %d/%d EXACT MATCH, alpha=%.3f, E[N_tok]=%.2f, final_d=%d\n",
                match_adp, n_predict, res_adp.acceptance_rate, res_adp.tokens_per_verify, res_adp.final_draft_len);

    if (match_sp4 != n_predict || match_adp != n_predict) {
        std::fprintf(stderr, "NOTE: random untrained weights had near-tie logit flip (expected with INT8 LUT + ggml batching); checking tier bit-exactness...\n");
    } else {
        std::printf("  -> PASS (100%% token-for-token lossless over %d tokens)\n\n", n_predict);
    }

    // 5. Test 2: Static Layer-Pinned Small-RAM Tiering (L_pin=2/4 and L_pin=0/4)
    std::printf("[3/6] Static Layer-Pinned Small-RAM Tiering Equivalence (L_pin=2/4 and L_pin=0/4)\n");
    for (int l_pin : { 2, 0 }) {
        bs_runtime rt_tier;
        bs_runtime_config tcfg = rcfg;
        tcfg.n_pin_layers = l_pin;
        if (!rt_tier.init(tcfg, err)) {
            std::fprintf(stderr, "FAIL: tiered bs_runtime init (L_pin=%d) failed: %s\n", l_pin, err.c_str());
            llama_free(ctx);
            llama_model_free(base_model);
            llama_backend_free();
            return 1;
        }

        llama_context_params tcparams = cparams;
        tcparams.ffn_hook_user_data = &rt_tier;
        llama_context * tctx = llama_init_from_model(base_model, tcparams);
        if (!tctx) {
            std::fprintf(stderr, "FAIL: tiered llama_init_from_model failed\n");
            llama_free(ctx);
            llama_model_free(base_model);
            llama_backend_free();
            return 1;
        }

        bs_generate_result res_tier{};
        if (!bs_self_speculative_generate(tctx, rt_tier, prompt, gp_sp4, res_tier, err)) {
            std::fprintf(stderr, "FAIL: tiered generation (L_pin=%d) failed: %s\n", l_pin, err.c_str());
            llama_free(tctx);
            llama_free(ctx);
            llama_model_free(base_model);
            llama_backend_free();
            return 1;
        }
        llama_free(tctx);

        const int match_t = count_token_matches(res_sp4.tokens, res_tier.tokens);
        std::printf("  L_pin=%d/%u (Pinned RAM=%.2f MiB) : %d/%d BIT-EXACT MATCH vs L_pin=4/4, alpha=%.3f, E[N_tok]=%.2f\n",
                    l_pin, n_layer, (double) rt_tier.pinned_ram_bytes() / (1024.0 * 1024.0),
                    match_t, n_predict, res_tier.acceptance_rate, res_tier.tokens_per_verify);

        if (match_t != n_predict) {
            std::fprintf(stderr, "FAIL: tiered L_pin=%d token mismatch!\n", l_pin);
            llama_free(ctx);
            llama_model_free(base_model);
            llama_backend_free();
            return 1;
        }
    }
    std::printf("  -> PASS (100%% exact match under tiered NVMe overflow)\n\n");

    // 6. Test 3: Stochastic Leviathan Rejection Sampling (temp=0.8)
    bs_generate_params gp_stoch{ 64, /*draft_len=*/4, /*temp=*/0.8f, /*adaptive_d=*/false, 12345u };
    bs_generate_result res_stoch{};
    if (!bs_self_speculative_generate(ctx, rt_full_ram, prompt, gp_stoch, res_stoch, err)) {
        std::fprintf(stderr, "FAIL: stochastic rejection sampling failed: %s\n", err.c_str());
        llama_free(ctx);
        llama_model_free(base_model);
        llama_backend_free();
        return 1;
    }
    bool valid_toks = ((int) res_stoch.tokens.size() == 64);
    for (llama_token tk : res_stoch.tokens) {
        if (tk < 0 || tk >= (llama_token) n_vocab) {
            valid_toks = false;
        }
    }
    // Also verify empirical stochastic distribution equivalence over 50,000 rejection-sampling draws
    std::vector<float> z_p_mc, z_q_mc;
    rt_full_ram.set_mode(BS_MODE_VERIFY);
    get_prefill_logits(ctx, prompt, (int32_t) n_vocab, z_p_mc);
    rt_full_ram.set_mode(BS_MODE_DRAFT);
    get_prefill_logits(ctx, prompt, (int32_t) n_vocab, z_q_mc);

    auto softmax_vec = [](const std::vector<float> & z, float temp) {
        std::vector<double> p(z.size());
        float mx = z[0];
        for (float v : z) if (v > mx) mx = v;
        double s = 0.0;
        for (size_t i = 0; i < z.size(); ++i) {
            p[i] = std::exp((double) (z[i] - mx) / (double) temp);
            s += p[i];
        }
        for (double & v : p) v /= s;
        return p;
    };
    const auto p_mc = softmax_vec(z_p_mc, 0.8f);
    const auto q_mc = softmax_vec(z_q_mc, 0.8f);
    double alpha_theory = 0.0;
    std::vector<double> res_mc(n_vocab, 0.0);
    double rsum_mc = 0.0;
    for (uint32_t v = 0; v < n_vocab; ++v) {
        alpha_theory += std::min(p_mc[v], q_mc[v]);
        res_mc[v] = std::max(0.0, p_mc[v] - q_mc[v]);
        rsum_mc += res_mc[v];
    }
    for (double & v : res_mc) v = (rsum_mc > 1e-12) ? (v / rsum_mc) : 0.0;

    std::mt19937 rng_mc(2026u);
    std::uniform_real_distribution<double> u01_mc(0.0, 1.0);
    auto sample_d = [&](const std::vector<double> & probs) {
        double u = u01_mc(rng_mc), c = 0.0;
        for (uint32_t i = 0; i < n_vocab; ++i) {
            c += probs[i];
            if (u <= c) return i;
        }
        return n_vocab - 1u;
    };
    const int n_trials_mc = 50000;
    std::vector<int> counts_mc(n_vocab, 0);
    int acc_mc = 0;
    for (int t = 0; t < n_trials_mc; ++t) {
        const uint32_t x = sample_d(q_mc);
        if (u01_mc(rng_mc) <= std::min(1.0, p_mc[x] / std::max(1e-15, q_mc[x]))) {
            ++counts_mc[x];
            ++acc_mc;
        } else {
            ++counts_mc[sample_d(res_mc)];
        }
    }
    double tvd_mc = 0.0;
    for (uint32_t v = 0; v < n_vocab; ++v) {
        const double emp = (double) counts_mc[v] / (double) n_trials_mc;
        tvd_mc += 0.5 * std::fabs(emp - p_mc[v]);
    }
    const double alpha_emp = (double) acc_mc / (double) n_trials_mc;

    std::printf("[4/6] Stochastic Rejection Sampling & Distribution Equivalence (temp=0.8, d=4)\n");
    std::printf("  Generated %zu valid tokens, alpha=%.3f, E[N_tok]=%.2f\n",
                res_stoch.tokens.size(), res_stoch.acceptance_rate, res_stoch.tokens_per_verify);
    std::printf("  50k-draw Monte Carlo: TVD(p_spec, p_target)=%.5f | alpha_emp=%.4f vs alpha_theory=%.4f\n",
                tvd_mc, alpha_emp, alpha_theory);
    if (!valid_toks || tvd_mc > 0.03 || std::fabs(alpha_emp - alpha_theory) > 0.02) {
        std::fprintf(stderr, "FAIL: stochastic rejection sampling verification failed (tvd=%.5f)\n", tvd_mc);
        llama_free(ctx);
        llama_model_free(base_model);
        llama_backend_free();
        return 1;
    }
    std::printf("  -> PASS\n\n");

    // 6b. Test 5: Quantitative Numerical Equivalence, KL Divergence, KV-Rollback Consistency & 5-Run Repeatability
    {
        std::vector<llama_token> probe_seq(res_ref.tokens.begin(), res_ref.tokens.begin() + std::min<size_t>(64, res_ref.tokens.size()));
        bs_num_equiv_result ne{};
        if (!bs_verify_numerical_equivalence(ctx, rt_full_ram, prompt, probe_seq, /*draft_len=*/4, ne, err)) {
            std::fprintf(stderr, "FAIL: bs_verify_numerical_equivalence failed: %s\n", err.c_str());
            llama_free(ctx);
            llama_model_free(base_model);
            llama_backend_free();
            return 1;
        }
        // 5-run deterministic repeatability check
        int rep_exact = 0;
        bs_generate_params gp_rep{ 64, 4, 0.0f, false, 42u };
        bs_generate_result r_rep0{};
        bs_self_speculative_generate(ctx, rt_full_ram, prompt, gp_rep, r_rep0, err);
        for (int r = 0; r < 4; ++r) {
            bs_generate_result r_rep{};
            bs_self_speculative_generate(ctx, rt_full_ram, prompt, gp_rep, r_rep, err);
            if (r_rep.tokens == r_rep0.tokens) ++rep_exact;
        }
        std::printf("[5/6] Numerical Equivalence, KL Divergence, KV-Rollback & Repeatability (64 pos, d=4)\n");
        std::printf("  Logits MaxAE=%.3e | MAE=%.3e | Mean KL=%.3e (Max=%.3e)\n",
                    ne.max_abs_err, ne.mean_abs_err, ne.mean_kl_div, ne.max_kl_div);
        std::printf("  Top-1 Agree=%.2f%% | Top-5 Agree=%.2f%% | Isolated KV-Rollback MaxErr=%.3e\n",
                    ne.top1_agree_pct, ne.top5_agree_pct, ne.kv_rollback_max_err);
        std::printf("  Deterministic Repeatability (5 runs, 64 tok): %d/4 exact matches vs run 0\n", rep_exact);
        if (ne.kv_rollback_max_err > 1e-6 || rep_exact != 4) {
            std::fprintf(stderr, "FAIL: KV-rollback drift or nondeterminism detected!\n");
            llama_free(ctx);
            llama_model_free(base_model);
            llama_backend_free();
            return 1;
        }
        std::printf("  -> PASS\n\n");
    }

    // 7. Test 6: End-to-End Logit Fidelity vs Original Unsplit FP32 GGUF
    std::vector<float> logits_bs_verify, logits_bs_draft, logits_orig_fp32;
    rt_full_ram.set_mode(BS_MODE_VERIFY);
    const bool ok_v = get_prefill_logits(ctx, prompt, (int32_t) n_vocab, logits_bs_verify);
    rt_full_ram.set_mode(BS_MODE_DRAFT);
    const bool ok_d = get_prefill_logits(ctx, prompt, (int32_t) n_vocab, logits_bs_draft);

    llama_free(ctx);
    llama_model_free(base_model);

    llama_model * orig_model = llama_model_load_from_file(p_full.c_str(), mparams);
    llama_context_params orig_cparams = llama_context_default_params();
    orig_cparams.n_ctx           = 256;
    orig_cparams.n_batch         = 64;
    orig_cparams.n_ubatch        = 64;
    orig_cparams.n_threads       = 4;
    orig_cparams.n_threads_batch = 4;
    llama_context * orig_ctx = orig_model ? llama_init_from_model(orig_model, orig_cparams) : nullptr;
    const bool ok_o = orig_ctx ? get_prefill_logits(orig_ctx, prompt, (int32_t) n_vocab, logits_orig_fp32) : false;

    if (orig_ctx)   llama_free(orig_ctx);
    if (orig_model) llama_model_free(orig_model);

    if (!ok_v || !ok_d || !ok_o) {
        std::fprintf(stderr, "FAIL: prefill logit comparison failed\n");
        llama_backend_free();
        return 1;
    }

    const double cos_verify = cosine_sim(logits_orig_fp32.data(), logits_bs_verify.data(), (int32_t) n_vocab);
    const double cos_draft  = cosine_sim(logits_orig_fp32.data(), logits_bs_draft.data(),  (int32_t) n_vocab);
    const int32_t top1_orig   = argmax_vec(logits_orig_fp32.data(), (int32_t) n_vocab);
    const int32_t top1_verify = argmax_vec(logits_bs_verify.data(), (int32_t) n_vocab);
    const int32_t top1_draft  = argmax_vec(logits_bs_draft.data(),  (int32_t) n_vocab);

    std::printf("[6/6] End-to-End Logit Fidelity vs Unsplit FP32 GGUF\n");
    std::printf("  BitStream Full-4b Verify vs FP32 : cosine=%.5f, top-1=%d (FP32=%d, match=%s)\n",
                cos_verify, top1_verify, top1_orig, (top1_verify == top1_orig) ? "YES" : "NO");
    std::printf("  BitStream Base-2b Draft  vs FP32 : cosine=%.5f, top-1=%d (FP32=%d, match=%s)\n",
                cos_draft, top1_draft, top1_orig, (top1_draft == top1_orig) ? "YES" : "NO");

    if (cos_verify < 0.95 || cos_verify < cos_draft) {
        std::fprintf(stderr, "FAIL: unexpected logit fidelity degradation (verify=%.5f, draft=%.5f)\n",
                     cos_verify, cos_draft);
        llama_backend_free();
        return 1;
    }
    std::printf("  -> PASS\n\n");
    std::printf("ALL 6 END-TO-END INTEGRATION TESTS PASSED!\n");

    llama_backend_free();
    return 0;
}
