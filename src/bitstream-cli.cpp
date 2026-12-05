#include "bitstream-io.h"
#include "bitstream-runtime.h"

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_bos) {
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, add_bos, true);
    if (n < 0) n = -n;
    std::vector<llama_token> out((size_t) n);
    int32_t got = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), n, add_bos, true);
    if (got < 0) got = 0;
    out.resize((size_t) got);
    return out;
}

std::string detokenize_all(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    char buf[256];
    for (llama_token tk : toks) {
        int32_t n = llama_token_to_piece(vocab, tk, buf, (int32_t) sizeof(buf), 0, true);
        if (n > 0) {
            out.append(buf, (size_t) n);
        }
    }
    return out;
}

bool stream_token_cb(llama_token tok, void * user_data) {
    const llama_vocab * vocab = reinterpret_cast<const llama_vocab *>(user_data);
    if (llama_vocab_is_eog(vocab, tok)) {
        return false;
    }
    char buf[256];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, (int32_t) sizeof(buf), 0, false);
    if (n > 0) {
        std::fwrite(buf, 1, (size_t) n, stdout);
        std::fflush(stdout);
    }
    return true;
}

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --base <m.gguf> --bsbase <m.bsbase> --bsres <m.bsres> --prompt \"...\" [options]\n"
        "Options:\n"
        "  --n-predict N     Number of tokens to generate (default: 128)\n"
        "  --n-ctx N         Context length (default: 1024)\n"
        "  --draft D         Speculative draft depth (0 = direct verify, default: 4)\n"
        "  --adaptive        Enable online O(d_max) adaptive draft-depth controller (d*)\n"
        "  --pin L           Pinned 2-bit base layers in RAM (-1 = all, 0 = min RAM, default: -1)\n"
        "  --temp T          Sampling temperature (0.0 = greedy, default: 0.0)\n"
        "  --threads N       CPU compute threads (default: 4)\n"
        "  --seed S          Random seed (default: 42)\n"
        "  --stream          Flush each token live to stdout and stop on EOG\n"
        "  --no-dio          Disable F_NOCACHE/O_DIRECT (testing only)\n",
        prog);
}

} // namespace

int main(int argc, char ** argv) {
    std::string base_gguf, bsbase_path, bsres_path, prompt;
    int32_t n_predict = 128;
    int32_t n_ctx     = 1024;
    int32_t draft_len = 4;
    int32_t n_pin     = -1;
    int32_t n_threads = 4;
    uint32_t seed     = 42u;
    float temp        = 0.0f;
    bool adaptive     = false;
    bool direct_io    = true;
    bool stream_out   = false;

    for (int i = 1; i < argc; ++i) {
        if      (std::strcmp(argv[i], "--base")      == 0 && i + 1 < argc) base_gguf   = argv[++i];
        else if (std::strcmp(argv[i], "--bsbase")    == 0 && i + 1 < argc) bsbase_path = argv[++i];
        else if (std::strcmp(argv[i], "--bsres")     == 0 && i + 1 < argc) bsres_path  = argv[++i];
        else if (std::strcmp(argv[i], "--prompt")    == 0 && i + 1 < argc) prompt      = argv[++i];
        else if (std::strcmp(argv[i], "--n-predict") == 0 && i + 1 < argc) n_predict   = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--n-ctx")     == 0 && i + 1 < argc) n_ctx       = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--draft")     == 0 && i + 1 < argc) draft_len   = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--pin")       == 0 && i + 1 < argc) n_pin       = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--threads")   == 0 && i + 1 < argc) n_threads   = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed")      == 0 && i + 1 < argc) seed        = (uint32_t) std::strtoul(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--temp")      == 0 && i + 1 < argc) temp        = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--adaptive")  == 0)                 adaptive    = true;
        else if (std::strcmp(argv[i], "--stream")    == 0)                 stream_out  = true;
        else if (std::strcmp(argv[i], "--no-dio")    == 0)                 direct_io   = false;
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (base_gguf.empty() || bsbase_path.empty() || bsres_path.empty() || prompt.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    llama_log_set(quiet_log_cb, nullptr);
    llama_backend_init();

    bs_runtime rt;
    bs_runtime_config rcfg;
    rcfg.bsbase_path  = bsbase_path;
    rcfg.bsres_path   = bsres_path;
    rcfg.n_threads    = n_threads;
    rcfg.n_io_threads = 1;
    rcfg.n_pin_layers = n_pin;
    rcfg.direct_io    = direct_io;

    std::string err;
    if (!rt.init(rcfg, err)) {
        std::fprintf(stderr, "ERROR: bs_runtime::init failed: %s\n", err.c_str());
        llama_backend_free();
        return 1;
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(base_gguf.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load stripped base GGUF: %s\n", base_gguf.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const auto ptoks = tokenize_text(vocab, prompt, true);

    const int32_t needed_ctx = (int32_t) ptoks.size() + n_predict + 32;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = std::max(n_ctx, needed_ctx);
    cp.n_batch            = 128;
    cp.n_ubatch           = 128;
    cp.n_threads          = n_threads;
    cp.n_threads_batch    = n_threads;
    cp.ffn_hook           = bs_runtime::ffn_hook;
    cp.ffn_hook_user_data = &rt;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    bs_generate_params gp{ n_predict, draft_len, temp, adaptive, seed, nullptr, nullptr };
    if (stream_out) {
        gp.on_token      = stream_token_cb;
        gp.on_token_data = const_cast<llama_vocab *>(vocab);
    }
    bs_generate_result res{};
    if (!bs_self_speculative_generate(ctx, rt, ptoks, gp, res, err)) {
        std::fprintf(stderr, "ERROR: generation failed: %s\n", err.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (!stream_out) {
        std::printf("%s\n\n", detokenize_all(vocab, res.tokens).c_str());
    } else {
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }
    const double tps = (double) (res.tokens.size() > 1 ? res.tokens.size() - 1u : 1u) * 1000.0 / std::max(0.1, res.decode_ms);
    const double kdisk = (double) res.kernel_disk_bytes_decode / (1e9 * (double) std::max<size_t>(1u, res.tokens.size() - 1u));
    std::fprintf(stderr,
        "[BitStream-CPU] %zu tokens | %.2f tok/s | TTFT=%.1f ms | P50=%.1f ms | alpha=%.3f | E[N_tok]=%.2f | d_final=%d | L_pin=%d/%d | Phys=%.1f MiB | KDisk=%.3f GB/tok\n",
        res.tokens.size(), tps, res.prefill_ms, res.p50_itl_ms, res.acceptance_rate,
        res.tokens_per_verify, res.final_draft_len, rt.l_pin(), rt.n_layer(),
        bs_get_phys_footprint_mib(), kdisk);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

