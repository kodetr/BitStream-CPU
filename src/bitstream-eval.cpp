#include "bitstream-format.h"
#include "bitstream-io.h"
#include "bitstream-runtime.h"

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*ud*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_bos) {
    int32_t cap = (int32_t) text.size() + 16;
    std::vector<llama_token> toks((size_t) cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), cap, add_bos, true);
    if (n < 0) {
        toks.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), -n, add_bos, true);
    }
    toks.resize((size_t) std::max(0, n));
    return toks;
}

std::string detokenize_all(const llama_vocab * vocab, const std::vector<llama_token> & toks, size_t max_toks) {
    std::string out;
    const size_t n = std::min(toks.size(), max_toks);
    char buf[256];
    for (size_t i = 0; i < n; ++i) {
        const int32_t len = llama_token_to_piece(vocab, toks[i], buf, sizeof(buf), 0, false);
        if (len > 0) {
            out.append(buf, (size_t) std::min<int32_t>(len, (int32_t) sizeof(buf)));
        }
    }
    return out;
}

std::string sanitize_preview(std::string s) {
    for (char & c : s) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    return s;
}

int count_matches(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    const size_t n = std::min(a.size(), b.size());
    int m = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) ++m;
    }
    return m;
}

int first_mismatch(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return (int) i;
    }
    return -1;
}

struct stat_summary {
    double mean = 0.0, sd = 0.0, median = 0.0, vmin = 0.0, vmax = 0.0, ci95 = 0.0;
};

stat_summary compute_stats(std::vector<double> v) {
    stat_summary s{};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.vmin = v.front();
    s.vmax = v.back();
    s.median = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / (double) n;
    if (n > 1) {
        double sq = 0.0;
        for (double x : v) sq += (x - s.mean) * (x - s.mean);
        s.sd = std::sqrt(sq / (double) (n - 1));
        // Student-t 95% critical values for small df = n-1
        const double tcrit = (n == 2) ? 12.706 : (n == 3) ? 4.303 : (n == 4) ? 3.182 : (n == 5) ? 2.776 : 1.960;
        s.ci95 = tcrit * s.sd / std::sqrt((double) n);
    }
    return s;
}

double eval_perplexity(
    llama_context * ctx,
    const std::vector<llama_token> & tokens,
    int32_t chunk_len,
    int32_t max_chunks,
    int32_t & out_n_scored) {

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    const int32_t avail_chunks = (int32_t) tokens.size() / chunk_len;
    const int32_t n_chunks = (max_chunks <= 0) ? avail_chunks : std::min(max_chunks, avail_chunks);

    double nll_sum = 0.0;
    int64_t n_scored = 0;

    for (int32_t c = 0; c < n_chunks; ++c) {
        llama_memory_seq_rm(mem, 0, -1, -1);
        const int32_t base = c * chunk_len;
        const int32_t sub_sz = 64;
        for (int32_t off = 0; off < chunk_len; off += sub_sz) {
            const int32_t cnt = std::min(sub_sz, chunk_len - off);
            llama_batch_ext_clear(batch);
            for (int32_t i = 0; i < cnt; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[(size_t) (base + off + i)]);
                const llama_pos pos = off + i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                llama_batch_ext_free(batch);
                return -1.0;
            }
            for (int32_t i = 0; i < cnt; ++i) {
                const int32_t pos_in_chunk = off + i;
                if (pos_in_chunk + 1 >= chunk_len || pos_in_chunk < chunk_len / 2) {
                    continue;
                }
                const llama_token target = tokens[(size_t) (base + pos_in_chunk + 1)];
                const float * logits = llama_get_logits_ith(ctx, i);
                float max_l = logits[0];
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (logits[v] > max_l) max_l = logits[v];
                }
                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    sum_exp += std::exp((double) (logits[v] - max_l));
                }
                const double log_prob = (double) (logits[target] - max_l) - std::log(sum_exp);
                nll_sum -= log_prob;
                ++n_scored;
            }
        }
    }

    llama_batch_ext_free(batch);
    out_n_scored = (int32_t) n_scored;
    return (n_scored > 0) ? std::exp(nll_sum / (double) n_scored) : -1.0;
}

struct orig_run_res {
    std::vector<llama_token> tokens;
    double   ttft_ms = 0.0;
    double   decode_ms = 0.0;
    double   p50_itl_ms = 0.0;
    double   p95_itl_ms = 0.0;
    uint64_t kdisk_bytes = 0;
};

bool eval_orig_greedy(
    llama_context * ctx,
    const std::vector<llama_token> & prompt,
    int32_t n_predict,
    orig_run_res & out) {

    out = orig_run_res{};
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, -1, -1);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const auto t_pre0 = std::chrono::steady_clock::now();
    // Chunked prefill so prompts > n_ubatch work seamlessly at n_ctx up to 8192
    const int32_t sub_sz = 64;
    for (size_t off = 0; off < prompt.size(); off += (size_t) sub_sz) {
        const size_t cnt = std::min<size_t>((size_t) sub_sz, prompt.size() - off);
        llama_batch_ext_clear(batch);
        for (size_t i = 0; i < cnt; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, prompt[off + i]);
            const llama_pos pos = (llama_pos) (off + i);
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, i + 1u == cnt);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    out.ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    auto argmax = [n_vocab](const float * l) -> llama_token {
        int32_t best = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (l[v] > l[best]) best = v;
        }
        return best;
    };

    llama_token cur = argmax(llama_get_logits_ith(ctx, -1));
    out.tokens.push_back(cur);

    const uint64_t kd0 = bs_get_kernel_disk_read_bytes();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> itls;
    itls.reserve((size_t) n_predict);
    llama_pos pos_cur = (llama_pos) prompt.size();
    for (int32_t s = 1; s < n_predict; ++s) {
        const auto ts0 = std::chrono::steady_clock::now();
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, cur);
        llama_batch_ext_set_pos(batch, idx, &pos_cur);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        cur = argmax(llama_get_logits_ith(ctx, 0));
        out.tokens.push_back(cur);
        ++pos_cur;
        const auto ts1 = std::chrono::steady_clock::now();
        itls.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t kd1 = bs_get_kernel_disk_read_bytes();
    out.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.kdisk_bytes = (kd1 >= kd0) ? (kd1 - kd0) : 0u;
    if (!itls.empty()) {
        std::sort(itls.begin(), itls.end());
        out.p50_itl_ms = itls[itls.size() / 2u];
        out.p95_itl_ms = itls[std::min(itls.size() - 1u, (size_t) (0.95 * (double) itls.size()))];
    }
    llama_batch_ext_free(batch);
    return true;
}

// Reproducible Multiple-Choice (MMLU / ARC-Challenge) & Arithmetic (GSM8K) Evaluator
// TSV formats:
//   MC   \t dataset \t prompt \t gold_letter(A/B/C/D)
//   MATH \t dataset \t prompt \t gold_number
struct qa_item {
    std::string kind;
    std::string dataset;
    std::string prompt;
    std::string gold;
};

std::vector<qa_item> load_qa_tsv(const std::string & path) {
    std::vector<qa_item> items;
    std::ifstream ifs(path);
    std::string ln;
    while (std::getline(ifs, ln)) {
        if (ln.empty() || ln[0] == '#') continue;
        std::vector<std::string> f;
        std::stringstream ss(ln);
        std::string cell;
        while (std::getline(ss, cell, '\t')) f.push_back(cell);
        if (f.size() >= 4) {
            // Unescape literal \n in prompt
            std::string p;
            for (size_t i = 0; i < f[2].size(); ++i) {
                if (f[2][i] == '\\' && i + 1 < f[2].size() && f[2][i + 1] == 'n') {
                    p.push_back('\n');
                    ++i;
                } else {
                    p.push_back(f[2][i]);
                }
            }
            items.push_back({ f[0], f[1], p, f[3] });
        }
    }
    return items;
}

std::string extract_last_number(const std::string & s) {
    std::string last;
    std::string cur;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if ((c >= '0' && c <= '9') || (c == '.' && !cur.empty()) || (c == ',' && !cur.empty())) {
            if (c != ',') cur.push_back(c);
        } else {
            if (!cur.empty()) {
                while (!cur.empty() && cur.back() == '.') cur.pop_back();
                if (!cur.empty()) last = cur;
                cur.clear();
            }
        }
    }
    if (!cur.empty()) {
        while (!cur.empty() && cur.back() == '.') cur.pop_back();
        if (!cur.empty()) last = cur;
    }
    return last;
}

void eval_qa_suite(
    const char * label,
    llama_context * ctx,
    bs_runtime * rt, // nullptr for original unsplit model
    int32_t spec_d,  // -1 = single-pass (orig/base/verify), >=0 = bs_self_speculative_generate for MATH
    const std::vector<qa_item> & items) {

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    const char * letters[4] = { " A", " B", " C", " D" };
    const char * letters_nosp[4] = { "A", "B", "C", "D" };
    llama_token tok_choice[4];
    for (int k = 0; k < 4; ++k) {
        auto t1 = tokenize_text(vocab, letters[k], false);
        auto t2 = tokenize_text(vocab, letters_nosp[k], false);
        tok_choice[k] = !t1.empty() ? t1.back() : (!t2.empty() ? t2.back() : 0);
    }

    int mmlu_ok = 0, mmlu_tot = 0;
    int arc_ok  = 0, arc_tot  = 0;
    int gsm_ok  = 0, gsm_tot  = 0;

    for (const auto & q : items) {
        const auto ptoks = tokenize_text(vocab, q.prompt, true);
        if (q.kind == "MC") {
            llama_memory_seq_rm(mem, 0, -1, -1);
            const int32_t sub_sz = 64;
            for (size_t off = 0; off < ptoks.size(); off += (size_t) sub_sz) {
                const size_t cnt = std::min<size_t>((size_t) sub_sz, ptoks.size() - off);
                llama_batch_ext_clear(batch);
                for (size_t i = 0; i < cnt; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(batch, 0, ptoks[off + i]);
                    const llama_pos pos = (llama_pos) (off + i);
                    llama_batch_ext_set_pos(batch, idx, &pos);
                    llama_batch_ext_set_output_logits(batch, idx, i + 1u == cnt);
                }
                llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            int best_k = 0;
            float best_l = logits[tok_choice[0]];
            for (int k = 1; k < 4; ++k) {
                if (logits[tok_choice[k]] > best_l) {
                    best_l = logits[tok_choice[k]];
                    best_k = k;
                }
            }
            const char pred = (char) ('A' + best_k);
            const bool hit = (!q.gold.empty() && q.gold[0] == pred);
            if (q.dataset == "MMLU") { ++mmlu_tot; if (hit) ++mmlu_ok; }
            else                     { ++arc_tot;  if (hit) ++arc_ok;  }
        } else if (q.kind == "MATH") {
            std::vector<llama_token> gen;
            if (rt && spec_d >= 0) {
                bs_generate_params gp{ 96, spec_d, 0.0f, false, 42u };
                bs_generate_result r{};
                std::string err;
                bs_self_speculative_generate(ctx, *rt, ptoks, gp, r, err);
                gen = r.tokens;
            } else {
                orig_run_res r{};
                eval_orig_greedy(ctx, ptoks, 96, r);
                gen = r.tokens;
            }
            const std::string ans_txt = detokenize_all(vocab, gen, gen.size());
            const std::string pred_num = extract_last_number(ans_txt);
            const bool hit = (!pred_num.empty() && pred_num == q.gold);
            ++gsm_tot;
            if (hit) ++gsm_ok;
        }
    }

    llama_batch_ext_free(batch);
    std::printf("  [QA %-24s]", label);
    if (mmlu_tot > 0) std::printf(" MMLU=%d/%d (%.1f%%)", mmlu_ok, mmlu_tot, 100.0 * mmlu_ok / mmlu_tot);
    if (arc_tot  > 0) std::printf(" | ARC=%d/%d (%.1f%%)", arc_ok, arc_tot, 100.0 * arc_ok / arc_tot);
    if (gsm_tot  > 0) std::printf(" | GSM8K=%d/%d (%.1f%%)", gsm_ok, gsm_tot, 100.0 * gsm_ok / gsm_tot);
    std::printf("\n");
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string orig_gguf;
    std::string base_gguf;
    std::string bsbase_path;
    std::string bsres_path;
    std::string ppl_file;
    std::string qa_file;
    std::string pin_sweep_str;
    std::string draft_sweep_str;
    std::string ctx_sweep_str;
    std::string csv_path;
    std::string tag = "run";
    int n_threads   = 4;
    int n_io        = 1;
    int n_pin       = -1;
    int n_predict   = 128;
    int n_ctx_arg   = 0;
    int ppl_chunks  = 12;
    int ppl_len     = 256;
    int repeats     = 1;
    bool skip_orig  = false;
    bool orig_only  = false;
    bool orig_dio   = false;
    bool do_ablation = false;
    bool do_num_check = false;
    bool skip_domains = false;
    bool use_shared_lut = true;
    bool use_overlap = true;
    bool use_dio = true;
    bool qa_spec_only = false;

    for (int i = 1; i < argc; ++i) {
        if      (std::strcmp(argv[i], "--orig")          == 0 && i + 1 < argc) orig_gguf       = argv[++i];
        else if (std::strcmp(argv[i], "--base")          == 0 && i + 1 < argc) base_gguf       = argv[++i];
        else if (std::strcmp(argv[i], "--bsbase")        == 0 && i + 1 < argc) bsbase_path     = argv[++i];
        else if (std::strcmp(argv[i], "--bsres")         == 0 && i + 1 < argc) bsres_path      = argv[++i];
        else if (std::strcmp(argv[i], "--ppl-file")      == 0 && i + 1 < argc) ppl_file        = argv[++i];
        else if (std::strcmp(argv[i], "--qa-file")       == 0 && i + 1 < argc) qa_file         = argv[++i];
        else if (std::strcmp(argv[i], "--ppl-chunks")    == 0 && i + 1 < argc) ppl_chunks      = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ppl-len")       == 0 && i + 1 < argc) ppl_len         = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--n-predict")     == 0 && i + 1 < argc) n_predict       = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--n-ctx")         == 0 && i + 1 < argc) n_ctx_arg       = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--threads")       == 0 && i + 1 < argc) n_threads       = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--pin")           == 0 && i + 1 < argc) n_pin           = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--repeats")       == 0 && i + 1 < argc) repeats         = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--pin-sweep")     == 0 && i + 1 < argc) pin_sweep_str   = argv[++i];
        else if (std::strcmp(argv[i], "--draft-sweep")   == 0 && i + 1 < argc) draft_sweep_str = argv[++i];
        else if (std::strcmp(argv[i], "--ctx-sweep")     == 0 && i + 1 < argc) ctx_sweep_str   = argv[++i];
        else if (std::strcmp(argv[i], "--csv")           == 0 && i + 1 < argc) csv_path        = argv[++i];
        else if (std::strcmp(argv[i], "--tag")           == 0 && i + 1 < argc) tag             = argv[++i];
        else if (std::strcmp(argv[i], "--skip-orig")     == 0)                 skip_orig       = true;
        else if (std::strcmp(argv[i], "--orig-only")     == 0)                 orig_only       = true;
        else if (std::strcmp(argv[i], "--orig-dio")      == 0)                 orig_dio        = true;
        else if (std::strcmp(argv[i], "--ablation")      == 0)                 do_ablation     = true;
        else if (std::strcmp(argv[i], "--num-check")     == 0)                 do_num_check    = true;
        else if (std::strcmp(argv[i], "--skip-domains")  == 0)                 skip_domains    = true;
        else if (std::strcmp(argv[i], "--no-shared-lut") == 0)                 use_shared_lut  = false;
        else if (std::strcmp(argv[i], "--no-overlap")    == 0)                 use_overlap     = false;
        else if (std::strcmp(argv[i], "--no-dio")        == 0)                 use_dio         = false;
        else if (std::strcmp(argv[i], "--qa-spec-only")  == 0)                 qa_spec_only    = true;
    }

    if (!orig_only && (base_gguf.empty() || bsbase_path.empty() || bsres_path.empty())) {
        std::fprintf(stderr, "Usage: %s --base <b.gguf> --bsbase <m.bsbase> --bsres <m.bsres> [--orig <o.gguf>] [--orig-only] [--orig-dio] [--n-predict 256] [--n-ctx 512] [--repeats 5] [--ablation] [--num-check] [--draft-sweep 0,1,2,3,4,5,6,8,10,12,16] [--ctx-sweep 512,1024,2048,4096,8192] [--pin-sweep 0,14,28] [--ppl-file wiki.raw] [--qa-file qa.tsv] [--csv out.csv]\n", argv[0]);
        return 1;
    }

    llama_log_set(quiet_log_cb, nullptr);
    llama_backend_init();

    struct domain_prompt { const char * name; const char * text; };
    const domain_prompt domains[] = {
        {
            "Prose (Systems)",
            "Explain in detail how modern CPU cache hierarchies (L1, L2, L3) and NVMe solid-state drives interact when running large neural networks under tight RAM constraints. Cover temporal locality, direct I/O, and double buffering:\n\n"
        },
        {
            "Code (Python)",
            "Write a clean, well-documented Python implementation of a thread-safe LRU cache with O(1) get and put operations using a doubly linked list and a hash map, followed by unit tests:\n\n```python\n"
        },
        {
            "Math (Reasoning)",
            "Solve step by step: A server streams 48 neural network layers from an NVMe drive at 3.38 GB/s. Each layer is 57 MB. If speculative decoding accepts tokens with probability 0.75 using draft length 4, compute the expected number of committed tokens per cycle and the effective SSD bytes read per token.\n\nSolution:\n"
        },
    };

    std::string ppl_text;
    if (!ppl_file.empty()) {
        std::ifstream ifs(ppl_file);
        std::stringstream ss;
        ss << ifs.rdbuf();
        ppl_text = ss.str();
    }
    const auto qa_items = qa_file.empty() ? std::vector<qa_item>{} : load_qa_tsv(qa_file);

    std::ofstream csv_ofs;
    if (!csv_path.empty()) {
        bool exists = std::ifstream(csv_path).good();
        csv_ofs.open(csv_path, std::ios::app);
        if (!exists && csv_ofs) {
            csv_ofs << "tag,mode,n_ctx,n_predict,d,l_pin,tps,ttft_ms,p50_itl_ms,p95_itl_ms,alpha,etok,ssd_gb_tok,kdisk_gb_tok,rss_mib,phys_mib,peak_rss_mib\n";
        }
    }
    auto log_csv = [&](const std::string & mode, int nctx, int np, int d, int lp, double tps, double ttft,
                       double p50, double p95, double alpha, double etok, double ssd, double kdisk) {
        if (!csv_ofs) return;
        csv_ofs << tag << "," << mode << "," << nctx << "," << np << "," << d << "," << lp << ","
                << tps << "," << ttft << "," << p50 << "," << p95 << "," << alpha << "," << etok << ","
                << ssd << "," << kdisk << "," << bs_get_rss_mib() << "," << bs_get_phys_footprint_mib() << ","
                << bs_get_peak_rss_mib() << "\n";
        csv_ofs.flush();
    };

    const int32_t eff_n_ctx = (n_ctx_arg > 0) ? n_ctx_arg : std::max(512, n_predict + 256);
    const auto smem0 = bs_get_sys_mem_info();
    std::printf("==================================================================================\n");
    std::printf("BitStream-CPU Comprehensive Hardware Evaluation (Pure-CPU, No GPU)\n");
    std::printf("Tag: %s | Threads: %d | n_ctx: %d | n_predict: %d | L_pin: %d | Repeats: %d\n",
                tag.c_str(), n_threads, eff_n_ctx, n_predict, n_pin, repeats);
    std::printf("Initial RSS: %.1f MiB | PhysFootprint: %.1f MiB | SysCompressed: %.1f MiB | SysSwap: %.1f MiB\n",
                bs_get_rss_mib(), bs_get_phys_footprint_mib(), smem0.compressed_mib, smem0.swap_used_mib);
    std::printf("==================================================================================\n");

    // 1. Original Unsplit Model Baseline (mmap or Direct I/O)
    double orig_ppl = -1.0;
    int32_t orig_ppl_scored = 0;
    if (!skip_orig && !orig_gguf.empty()) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode    = orig_dio ? LLAMA_LOAD_MODE_DIRECT_IO : LLAMA_LOAD_MODE_MMAP;

        const auto tl0 = std::chrono::steady_clock::now();
        llama_model * om = llama_model_load_from_file(orig_gguf.c_str(), mp);
        const auto tl1 = std::chrono::steady_clock::now();
        if (!om) {
            std::fprintf(stderr, "ERROR: failed to load orig model %s\n", orig_gguf.c_str());
            llama_backend_free();
            return 1;
        }
        const double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = eff_n_ctx;
        cp.n_batch         = 128;
        cp.n_ubatch        = 128;
        cp.n_threads       = n_threads;
        cp.n_threads_batch = n_threads;
        llama_context * oc = llama_init_from_model(om, cp);
        const llama_vocab * ov = llama_model_get_vocab(om);

        const auto smem_ld = bs_get_sys_mem_info();
        std::printf("\n[Baseline: Original Pretrained GGUF (%s, mode=%s)]\n",
                    orig_gguf.c_str(), orig_dio ? "DIRECT_IO" : "MMAP");
        std::printf("  Load Time: %.1f ms | Params: %.2fB | Model Size: %.1f MiB\n",
                    load_ms, (double) llama_model_n_params(om) / 1e9, (double) llama_model_size(om) / (1024.0 * 1024.0));
        std::printf("  Loaded RSS: %.1f MiB | PhysFootprint: %.1f MiB | SysCompressed: %.1f MiB | SysSwap: %.1f MiB\n",
                    bs_get_rss_mib(), bs_get_phys_footprint_mib(), smem_ld.compressed_mib, smem_ld.swap_used_mib);

        const auto p0 = tokenize_text(ov, domains[0].text, true);
        std::vector<double> tps_runs, ttft_runs, p50_runs, p95_runs, kdisk_runs;
        for (int rep = 0; rep < repeats; ++rep) {
            orig_run_res r{};
            if (eval_orig_greedy(oc, p0, n_predict, r)) {
                const double tps = (double) (r.tokens.size() - 1u) * 1000.0 / std::max(0.1, r.decode_ms);
                const double kd  = (double) r.kdisk_bytes / (1e9 * (double) (r.tokens.size() - 1u));
                tps_runs.push_back(tps);
                ttft_runs.push_back(r.ttft_ms);
                p50_runs.push_back(r.p50_itl_ms);
                p95_runs.push_back(r.p95_itl_ms);
                kdisk_runs.push_back(kd);
                log_csv(orig_dio ? "orig_dio" : "orig_mmap", eff_n_ctx, n_predict, 0, -1, tps, r.ttft_ms, r.p50_itl_ms, r.p95_itl_ms, 0.0, 1.0, kd, kd);
                if (rep == 0) {
                    std::printf("  Run 0 (%d tok): %.2f tok/s | TTFT=%.1f ms | ITL P50=%.1f ms, P95=%.1f ms | KernelDisk=%.3f GB/tok\n",
                                n_predict - 1, tps, r.ttft_ms, r.p50_itl_ms, r.p95_itl_ms, kd);
                    std::printf("  Preview: %.110s...\n", sanitize_preview(detokenize_all(ov, r.tokens, 32)).c_str());
                }
            }
        }
        if (repeats > 1 && !tps_runs.empty()) {
            const auto st = compute_stats(tps_runs);
            const auto st_ttft = compute_stats(ttft_runs);
            const auto st_p50  = compute_stats(p50_runs);
            const auto st_p95  = compute_stats(p95_runs);
            const auto st_kd   = compute_stats(kdisk_runs);
            std::printf("  Stats (%d runs): tok/s mean=%.3f sd=%.3f median=%.3f [%.3f, %.3f] CI95=+/-%.3f | TTFT=%.1f ms | P50=%.1f ms | P95=%.1f ms | KernelDisk=%.3f GB/tok\n",
                        repeats, st.mean, st.sd, st.median, st.vmin, st.vmax, st.ci95,
                        st_ttft.mean, st_p50.mean, st_p95.mean, st_kd.mean);
        }

        if (!ppl_text.empty()) {
            const auto ptoks = tokenize_text(ov, ppl_text, true);
            orig_ppl = eval_perplexity(oc, ptoks, ppl_len, ppl_chunks, orig_ppl_scored);
            std::printf("  WikiText-2 PPL (chunks=%d x %d, %d scored toks): %.4f\n",
                        ppl_chunks, ppl_len, orig_ppl_scored, orig_ppl);
        }

        if (!qa_items.empty()) {
            eval_qa_suite(orig_dio ? "Orig DIO" : "Orig MMAP", oc, nullptr, -1, qa_items);
        }

        const auto smem_end = bs_get_sys_mem_info();
        std::printf("  Original Peak RSS: %.1f MiB | Live RSS: %.1f MiB | PhysFootprint: %.1f MiB | SysCompressed: %.1f MiB | SysSwap: %.1f MiB\n",
                    bs_get_peak_rss_mib(), bs_get_rss_mib(), bs_get_phys_footprint_mib(),
                    smem_end.compressed_mib, smem_end.swap_used_mib);
        llama_free(oc);
        llama_model_free(om);
        if (orig_only) {
            llama_backend_free();
            return 0;
        }
    }

    // 2. Load BitStream-CPU Split Model
    bs_runtime rt;
    bs_runtime_config rcfg;
    rcfg.bsbase_path    = bsbase_path;
    rcfg.bsres_path     = bsres_path;
    rcfg.n_threads      = n_threads;
    rcfg.n_io_threads   = n_io;
    rcfg.n_pin_layers   = n_pin;
    rcfg.direct_io      = use_dio;
    rcfg.use_shared_lut = use_shared_lut;
    rcfg.use_overlap    = use_overlap;

    std::string err;
    const auto tl0 = std::chrono::steady_clock::now();
    if (!rt.init(rcfg, err)) {
        std::fprintf(stderr, "ERROR: bs_runtime::init failed: %s\n", err.c_str());
        llama_backend_free();
        return 1;
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * bm = llama_model_load_from_file(base_gguf.c_str(), mp);
    const auto tl1 = std::chrono::steady_clock::now();
    if (!bm) {
        std::fprintf(stderr, "ERROR: failed to load stripped base GGUF %s\n", base_gguf.c_str());
        llama_backend_free();
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = eff_n_ctx;
    cp.n_batch            = 128;
    cp.n_ubatch           = 128;
    cp.n_threads          = n_threads;
    cp.n_threads_batch    = n_threads;
    cp.ffn_hook           = bs_runtime::ffn_hook;
    cp.ffn_hook_user_data = &rt;

    llama_context * bc = llama_init_from_model(bm, cp);
    const llama_vocab * bv = llama_model_get_vocab(bm);
    const auto smem_bs = bs_get_sys_mem_info();

    std::printf("\n[BitStream-CPU Loaded: %dL, d_model=%d, d_ff=%d, L_pin=%d/%d, DIO=%s, SLUT=%s, Overlap=%s]\n",
                rt.n_layer(), rt.d_model(), rt.d_ff(), rt.l_pin(), rt.n_layer(),
                rt.is_direct_io() ? "ON" : "OFF",
                rt.use_shared_lut() ? "ON" : "OFF",
                rt.use_overlap() ? "ON" : "OFF");
    std::printf("  Load Time: %.1f ms | Non-FFN Size: %.1f MiB | Pinned Base: %.1f MiB | IO Double-Buf: %.1f MiB\n",
                load_ms, (double) llama_model_size(bm) / (1024.0 * 1024.0),
                (double) rt.pinned_ram_bytes() / (1024.0 * 1024.0),
                (double) rt.io_buffer_bytes()  / (1024.0 * 1024.0));
    std::printf("  Live RSS: %.1f MiB | PhysFootprint: %.1f MiB | SysCompressed: %.1f MiB | SysSwap: %.1f MiB\n",
                bs_get_rss_mib(), bs_get_phys_footprint_mib(), smem_bs.compressed_mib, smem_bs.swap_used_mib);

    // 3. WikiText-2 Perplexity
    if (!ppl_text.empty() && ppl_chunks != 0) {
        const auto ptoks = tokenize_text(bv, ppl_text, true);
        int32_t sc_v = 0, sc_d = 0;
        rt.set_mode(BS_MODE_VERIFY);
        const double ppl_v = eval_perplexity(bc, ptoks, ppl_len, ppl_chunks, sc_v);
        rt.set_mode(BS_MODE_DRAFT);
        const double ppl_d = eval_perplexity(bc, ptoks, ppl_len, ppl_chunks, sc_d);

        std::printf("\n--- WikiText-2 Perplexity Comparison (chunks=%d x %d, %d scored tokens) ---\n",
                    ppl_chunks, ppl_len, sc_v);
        if (orig_ppl > 0.0) std::printf("  Original Unsplit Q4_K_M   : PPL = %.4f\n", orig_ppl);
        std::printf("  BitStream BP2+2-K Full-4b : PPL = %.4f", ppl_v);
        if (orig_ppl > 0.0) std::printf(" (delta = %+.4f, %+.2f%%)", ppl_v - orig_ppl, (ppl_v - orig_ppl) * 100.0 / orig_ppl);
        std::printf("\n  BitStream BP2+2-K Base-2b : PPL = %.4f (draft-only)\n", ppl_d);
    }

    // 4. QA Benchmark Suite (MMLU / ARC / GSM8K)
    if (!qa_items.empty()) {
        std::printf("\n--- Reproducible LLM Quality Benchmark Suite (%zu items) ---\n", qa_items.size());
        if (!qa_spec_only) {
            rt.set_mode(BS_MODE_DRAFT);
            eval_qa_suite("BitStream Base-2b", bc, nullptr, -1, qa_items);
            rt.set_mode(BS_MODE_VERIFY);
            eval_qa_suite("BitStream Full-4b (d=0)", bc, &rt, 0, qa_items);
        }
        rt.set_mode(BS_MODE_VERIFY);
        eval_qa_suite("BitStream Spec (d=4)", bc, &rt, 4, qa_items);
    }

    // 5. Numerical Equivalence, KL Divergence, KV-Rollback Consistency & 5-Run Repeatability
    if (do_num_check) {
        std::printf("\n--- Numerical Equivalence, KL Divergence, KV-Rollback & 5-Run Repeatability ---\n");
        const auto p0 = tokenize_text(bv, domains[0].text, true);
        bs_generate_params gp0{ 64, 0, 0.0f, false, 42u };
        bs_generate_result r0{};
        bs_self_speculative_generate(bc, rt, p0, gp0, r0, err);

        bs_num_equiv_result ne{};
        if (bs_verify_numerical_equivalence(bc, rt, p0, r0.tokens, 4, ne, err)) {
            std::printf("  Batched Verify (d=4) vs d=0 (%d pos): MaxAE=%.3e | MAE=%.3e | MeanKL=%.3e | MaxKL=%.3e | Top1=%.2f%% | Top5=%.2f%%\n",
                        ne.n_positions, ne.max_abs_err, ne.mean_abs_err, ne.mean_kl_div, ne.max_kl_div,
                        ne.top1_agree_pct, ne.top5_agree_pct);
            std::printf("  Isolated KV-Rollback Consistency (N=1 after draft+rollback vs clean N=1): MaxErr=%.3e\n",
                        ne.kv_rollback_max_err);
        }
        bs_generate_params gp_rep{ 64, 4, 0.0f, false, 42u };
        bs_generate_result rep0{};
        bs_self_speculative_generate(bc, rt, p0, gp_rep, rep0, err);
        int exact_reps = 0;
        for (int r = 0; r < 4; ++r) {
            bs_generate_result repi{};
            bs_self_speculative_generate(bc, rt, p0, gp_rep, repi, err);
            if (repi.tokens == rep0.tokens) ++exact_reps;
        }
        std::printf("  Deterministic Repeatability (5 runs, 64 tok, d=4): %d/4 exact bit-for-bit matches\n", exact_reps);
    }

    // 6. Controlled Component Ablation Matrix + Leave-One-Out (Prose)
    if (do_ablation) {
        const int32_t np_ab = std::min(128, n_predict);
        const auto p0 = tokenize_text(bv, domains[0].text, true);
        std::printf("\n--- Controlled Component Ablation & Leave-One-Out (Prose, %d tok, L_pin=%d/%d) ---\n",
                    np_ab, rt.l_pin(), rt.n_layer());
        std::printf("%-28s | SLUT | Ovrlp |   d |  alpha |  tok/s | TTFT(ms) | P50/P95(ms) | SSD GB/t | KDisk GB/t\n", "Variant");
        std::printf("-----------------------------+------+-------+-----+--------+--------+----------+-------------+----------+-----------\n");
        struct ab_cfg { const char * name; bool slut; bool ovl; int d; bool adp; };
        const ab_cfg cfgs[] = {
            { "A: BP2+2-K Only (d=0)",     false, false, 0, false },
            { "B: +Shared-LUT (d=0)",      true,  false, 0, false },
            { "C: +Overlap (d=0)",         true,  true,  0, false },
            { "D: +Fixed Spec (d=4)",      true,  true,  4, false },
            { "E: +Adaptive d*",           true,  true,  4, true  },
            { "LOO: No Shared-LUT (d=4)",  false, true,  4, false },
            { "LOO: No Overlap (d=4)",     true,  false, 4, false },
        };
        for (const auto & c : cfgs) {
            rt.set_use_shared_lut(c.slut);
            rt.set_use_overlap(c.ovl);
            bs_generate_params gp{ np_ab, c.d, 0.0f, c.adp, 42u };
            bs_generate_result r{};
            bs_self_speculative_generate(bc, rt, p0, gp, r, err);
            const double tps = (double) (r.tokens.size() - 1u) * 1000.0 / std::max(0.1, r.decode_ms);
            const double gb  = (double) r.ssd_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
            const double kd  = (double) r.kernel_disk_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
            std::printf("%-28s |  %-3s |  %-3s  | %3d | %6.3f | %6.2f | %8.1f | %5.1f/%5.1f | %8.3f | %10.3f\n",
                        c.name, c.slut ? "YES" : "NO", c.ovl ? "YES" : "NO",
                        c.adp ? r.final_draft_len : c.d, r.acceptance_rate, tps, r.prefill_ms,
                        r.p50_itl_ms, r.p95_itl_ms, gb, kd);
            log_csv(c.name, eff_n_ctx, np_ab, c.adp ? r.final_draft_len : c.d, rt.l_pin(), tps, r.prefill_ms,
                    r.p50_itl_ms, r.p95_itl_ms, r.acceptance_rate, r.tokens_per_verify, gb, kd);
        }
        rt.set_use_shared_lut(use_shared_lut);
        rt.set_use_overlap(use_overlap);
    }

    // 7. Draft-Depth Sensitivity Sweep (e.g. 0,1,2,3,4,5,6,8,10,12,16)
    if (!draft_sweep_str.empty()) {
        const int32_t np_ds = std::min(128, n_predict);
        const auto p0 = tokenize_text(bv, domains[0].text, true);
        std::printf("\n--- Draft-Depth Sensitivity Sweep (Prose, %d tok, L_pin=%d/%d) ---\n",
                    np_ds, rt.l_pin(), rt.n_layer());
        std::printf("  d |  alpha | E[Ntok] |  tok/s | P50/P95(ms) | SSD GB/tok | KDisk GB/tok\n");
        std::stringstream ss(draft_sweep_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const int d_val = std::atoi(item.c_str());
            bs_generate_params gp{ np_ds, d_val, 0.0f, false, 42u };
            bs_generate_result r{};
            bs_self_speculative_generate(bc, rt, p0, gp, r, err);
            const double tps = (double) (r.tokens.size() - 1u) * 1000.0 / std::max(0.1, r.decode_ms);
            const double gb  = (double) r.ssd_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
            const double kd  = (double) r.kernel_disk_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
            std::printf("%3d | %6.3f | %7.2f | %6.2f | %5.1f/%5.1f | %10.3f | %12.3f\n",
                        d_val, r.acceptance_rate, r.tokens_per_verify, tps, r.p50_itl_ms, r.p95_itl_ms, gb, kd);
            log_csv("draft_sweep", eff_n_ctx, np_ds, d_val, rt.l_pin(), tps, r.prefill_ms,
                    r.p50_itl_ms, r.p95_itl_ms, r.acceptance_rate, r.tokens_per_verify, gb, kd);
        }
    }

    // 8. 5-Repeat Statistical Reliability on Prose (d=0 & d=4 & Adapt)
    if (repeats > 1) {
        const auto p0 = tokenize_text(bv, domains[0].text, true);
        std::printf("\n--- Statistical Reliability (%d Repeats, Prose, %d tok, L_pin=%d/%d) ---\n",
                    repeats, n_predict, rt.l_pin(), rt.n_layer());
        for (int cfg_d : { 0, 4, -1 }) {
            const bool adp = (cfg_d < 0);
            std::vector<double> vtps, vttft, vp50, vp95, valpha, vssd, vkd;
            for (int rep = 0; rep < repeats; ++rep) {
                bs_generate_params gp{ n_predict, adp ? 4 : cfg_d, 0.0f, adp, (uint32_t) (42 + rep) };
                bs_generate_result r{};
                bs_self_speculative_generate(bc, rt, p0, gp, r, err);
                const double tps = (double) (r.tokens.size() - 1u) * 1000.0 / std::max(0.1, r.decode_ms);
                const double gb  = (double) r.ssd_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
                const double kd  = (double) r.kernel_disk_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
                vtps.push_back(tps); vttft.push_back(r.prefill_ms); vp50.push_back(r.p50_itl_ms);
                vp95.push_back(r.p95_itl_ms); valpha.push_back(r.acceptance_rate); vssd.push_back(gb); vkd.push_back(kd);
                log_csv(adp ? "rep_adapt" : (cfg_d == 0 ? "rep_d0" : "rep_d4"), eff_n_ctx, n_predict,
                        adp ? r.final_draft_len : cfg_d, rt.l_pin(), tps, r.prefill_ms, r.p50_itl_ms, r.p95_itl_ms,
                        r.acceptance_rate, r.tokens_per_verify, gb, kd);
            }
            const auto s = compute_stats(vtps);
            const auto st_ttft = compute_stats(vttft);
            const auto st_p50  = compute_stats(vp50);
            const auto st_p95  = compute_stats(vp95);
            const auto st_a    = compute_stats(valpha);
            const auto st_ssd  = compute_stats(vssd);
            const auto st_kd   = compute_stats(vkd);
            const char * ml = adp ? "Adapt" : (cfg_d == 0 ? "Verify d=0" : "Spec d=4");
            std::printf("  %-10s: tok/s mean=%.3f sd=%.3f med=%.3f [%.3f, %.3f] CI95=+/-%.3f | alpha=%.3f | TTFT=%.1f ms | P50=%.1f P95=%.1f ms | SSD=%.3f KDisk=%.3f GB/t\n",
                        ml, s.mean, s.sd, s.median, s.vmin, s.vmax, s.ci95, st_a.mean,
                        st_ttft.mean, st_p50.mean, st_p95.mean, st_ssd.mean, st_kd.mean);
        }
    }

    // 9. Multi-Domain Real Pretrained Generation
    if (!skip_domains) {
        std::printf("\n--- Multi-Domain Real Pretrained Generation (n_predict=%d, DIO=%s) ---\n",
                    n_predict, rt.is_direct_io() ? "ON" : "OFF");
        std::printf("%-16s | %-10s | Match/%3d | 1stDiff |  alpha | E[Ntok] |  tok/s | P50/P95 | SSD GB/t | KDisk GB/t | Reduct\n",
                    "Domain", "Mode", n_predict);
        std::printf("-----------------+------------+-----------+---------+--------+---------+--------+---------+----------+------------+-------\n");

        double sum_alpha_d4 = 0.0, sum_etok_d4 = 0.0, sum_tps_d4 = 0.0, sum_tps_d0 = 0.0;
        int n_dom = 0;

        for (const auto & dom : domains) {
            const auto ptoks = tokenize_text(bv, dom.text, true);
            bs_generate_params gp0{ n_predict, 0, 0.0f, false, 42u };
            bs_generate_result r0{};
            if (!bs_self_speculative_generate(bc, rt, ptoks, gp0, r0, err)) {
                std::fprintf(stderr, "ERROR (d=0): %s\n", err.c_str());
                return 1;
            }
            const double tps0 = (double) (r0.tokens.size() - 1u) * 1000.0 / std::max(0.1, r0.decode_ms);
            const double gb0  = (double) r0.ssd_bytes_decode / (1e9 * (double) (r0.tokens.size() - 1u));
            const double kd0  = (double) r0.kernel_disk_bytes_decode / (1e9 * (double) (r0.tokens.size() - 1u));
            std::printf("%-16s | %-10s | %4d/%4d | %7d | %6s | %7.2f | %6.2f | %3.0f/%3.0f | %8.3f | %10.3f |   0.0%%\n",
                        dom.name, "Verify d=0", n_predict, n_predict, -1, "-", 1.00, tps0,
                        r0.p50_itl_ms, r0.p95_itl_ms, gb0, kd0);

            for (int d_cfg : { 3, 4, 5, -1 }) {
                const bool adp = (d_cfg < 0);
                bs_generate_params gp{ n_predict, adp ? 4 : d_cfg, 0.0f, adp, 42u };
                bs_generate_result r{};
                if (!bs_self_speculative_generate(bc, rt, ptoks, gp, r, err)) {
                    std::fprintf(stderr, "ERROR (d=%d): %s\n", d_cfg, err.c_str());
                    return 1;
                }
                const int m  = count_matches(r0.tokens, r.tokens);
                const int fm = first_mismatch(r0.tokens, r.tokens);
                const double tps = (double) (r.tokens.size() - 1u) * 1000.0 / std::max(0.1, r.decode_ms);
                const double gb  = (double) r.ssd_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
                const double kd  = (double) r.kernel_disk_bytes_decode / (1e9 * (double) (r.tokens.size() - 1u));
                const double red = (gb0 > 1e-9) ? (1.0 - gb / gb0) * 100.0 : 0.0;
                char mlabel[16];
                if (adp) std::snprintf(mlabel, sizeof(mlabel), "Adapt d=%d", r.final_draft_len);
                else     std::snprintf(mlabel, sizeof(mlabel), "Spec  d=%d", d_cfg);
                std::printf("%-16s | %-10s | %4d/%4d | %7d | %6.3f | %7.2f | %6.2f | %3.0f/%3.0f | %8.3f | %10.3f | %5.1f%%\n",
                            dom.name, mlabel, m, n_predict, fm, r.acceptance_rate, r.tokens_per_verify, tps,
                            r.p50_itl_ms, r.p95_itl_ms, gb, kd, red);
                log_csv(std::string(dom.name) + "_" + mlabel, eff_n_ctx, n_predict,
                        adp ? r.final_draft_len : d_cfg, rt.l_pin(), tps, r.prefill_ms,
                        r.p50_itl_ms, r.p95_itl_ms, r.acceptance_rate, r.tokens_per_verify, gb, kd);

                if (d_cfg == 4) {
                    sum_alpha_d4 += r.acceptance_rate;
                    sum_etok_d4  += r.tokens_per_verify;
                    sum_tps_d4   += tps;
                    sum_tps_d0   += tps0;
                    ++n_dom;
                }
            }
        }
        if (n_dom > 0) {
            std::printf("\nSummary (Mean across %d domains, d=4, %d tokens): alpha=%.3f | E[N_tok]=%.2f | tok/s=%.2f (%.2fx vs d=0 %.2f tok/s) | Peak RSS=%.1f MiB | Phys=%.1f MiB\n",
                        n_dom, n_predict, sum_alpha_d4 / n_dom, sum_etok_d4 / n_dom,
                        sum_tps_d4 / n_dom, sum_tps_d4 / std::max(1e-6, sum_tps_d0),
                        sum_tps_d0 / n_dom, bs_get_peak_rss_mib(), bs_get_phys_footprint_mib());
        }
    }

    // 10. Context-Length Scalability Sweep (512, 1024, 2048, 4096, 8192)
    if (!ctx_sweep_str.empty()) {
        std::printf("\n--- Context-Length Scalability Sweep (d=4, 64 generated tokens) ---\n");
        std::printf("  n_ctx | PromptTok | TTFT(ms) |  tok/s | P50/P95(ms) | LiveRSS | PhysFoot | SysComp | SysSwap\n");
        const auto base_toks = ppl_text.empty() ? tokenize_text(bv, domains[0].text, true) : tokenize_text(bv, ppl_text, true);
        llama_free(bc);
        bc = nullptr;
        std::stringstream ss(ctx_sweep_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const int32_t c_len = std::atoi(item.c_str());
            const int32_t np_c  = 64;
            const int32_t p_len = std::max(64, std::min<int32_t>(c_len - np_c - 16, (int32_t) base_toks.size()));
            std::vector<llama_token> c_prompt(base_toks.begin(), base_toks.begin() + p_len);
            llama_context_params ccp = cp;
            ccp.n_ctx = c_len;
            llama_context * cctx = llama_init_from_model(bm, ccp);
            if (!cctx) continue;

            // Chunked prefill inside BS_MODE_VERIFY, then run 64 tokens speculative
            llama_memory_t cmem = llama_get_memory(cctx);
            llama_memory_seq_rm(cmem, 0, -1, -1);
            llama_batch_ext * cb = llama_batch_ext_init(cctx);
            rt.set_mode(BS_MODE_VERIFY);
            const auto tp0 = std::chrono::steady_clock::now();
            for (int32_t off = 0; off < p_len - 1; off += 64) {
                const int32_t cnt = std::min(64, (p_len - 1) - off);
                llama_batch_ext_clear(cb);
                for (int32_t i = 0; i < cnt; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(cb, 0, c_prompt[(size_t) (off + i)]);
                    const llama_pos pos = off + i;
                    llama_batch_ext_set_pos(cb, idx, &pos);
                    llama_batch_ext_set_output_logits(cb, idx, i + 1 == cnt);
                }
                llama_process(cctx, LLAMA_PROCESS_TYPE_DECODE, cb);
            }
            const auto tp1 = std::chrono::steady_clock::now();
            const double prefill_chunk_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            llama_batch_ext_free(cb);

            // Measure 64 decode tokens directly from pos = p_len - 1 using small 1-tok tail prompt?
            // Simpler & exact: run full bs_self_speculative_generate on c_prompt if <= n_batch,
            // or measure single-pass verify + 15 cycles of d=4 directly here.
            // Better: run chunked prefill then decode loop on exact KV state!
            const llama_vocab * cv = llama_model_get_vocab(bm);
            const int32_t n_vocab = llama_vocab_n_tokens(cv);
            llama_batch_ext * db = llama_batch_ext_init(cctx);
            llama_pos pos_cur = p_len - 1;
            llama_token last_tok = c_prompt.back();
            // Decode final prompt token to get initial logits
            llama_batch_ext_clear(db);
            int32_t idx0 = llama_batch_ext_add_token(db, 0, last_tok);
            llama_batch_ext_set_pos(db, idx0, &pos_cur);
            llama_batch_ext_set_output_logits(db, idx0, true);
            llama_process(cctx, LLAMA_PROCESS_TYPE_DECODE, db);
            const float * z0 = llama_get_logits_ith(cctx, 0);
            int32_t best0 = 0;
            for (int32_t v = 1; v < n_vocab; ++v) if (z0[v] > z0[best0]) best0 = v;
            last_tok = best0;
            pos_cur += 1;

            const auto td0 = std::chrono::steady_clock::now();
            int32_t gen_cnt = 1;
            std::vector<double> itls;
            while (gen_cnt < np_c) {
                const auto tc0 = std::chrono::steady_clock::now();
                const int32_t d_cur = std::min(4, np_c - gen_cnt - 1);
                if (d_cur <= 0) {
                    rt.set_mode(BS_MODE_VERIFY);
                    llama_batch_ext_clear(db);
                    int32_t ix = llama_batch_ext_add_token(db, 0, last_tok);
                    llama_batch_ext_set_pos(db, ix, &pos_cur);
                    llama_batch_ext_set_output_logits(db, ix, true);
                    llama_process(cctx, LLAMA_PROCESS_TYPE_DECODE, db);
                    const float * z = llama_get_logits_ith(cctx, 0);
                    int32_t b = 0; for (int32_t v = 1; v < n_vocab; ++v) if (z[v] > z[b]) b = v;
                    last_tok = b; pos_cur += 1; gen_cnt += 1;
                    itls.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count());
                    continue;
                }
                rt.set_mode(BS_MODE_DRAFT);
                std::vector<llama_token> dt((size_t) d_cur);
                llama_token ct = last_tok;
                for (int32_t j = 0; j < d_cur; ++j) {
                    llama_batch_ext_clear(db);
                    int32_t ix = llama_batch_ext_add_token(db, 0, ct);
                    llama_pos p = pos_cur + j;
                    llama_batch_ext_set_pos(db, ix, &p);
                    llama_batch_ext_set_output_logits(db, ix, true);
                    llama_process(cctx, LLAMA_PROCESS_TYPE_DECODE, db);
                    const float * z = llama_get_logits_ith(cctx, 0);
                    int32_t b = 0; for (int32_t v = 1; v < n_vocab; ++v) if (z[v] > z[b]) b = v;
                    ct = b; dt[(size_t) j] = b;
                }
                llama_memory_seq_rm(cmem, 0, pos_cur, -1);
                rt.set_mode(BS_MODE_VERIFY);
                llama_batch_ext_clear(db);
                for (int32_t j = 0; j <= d_cur; ++j) {
                    llama_token tk = (j == 0) ? last_tok : dt[(size_t) (j - 1)];
                    int32_t ix = llama_batch_ext_add_token(db, 0, tk);
                    llama_pos p = pos_cur + j;
                    llama_batch_ext_set_pos(db, ix, &p);
                    llama_batch_ext_set_output_logits(db, ix, true);
                }
                llama_process(cctx, LLAMA_PROCESS_TYPE_DECODE, db);
                int32_t n_acc = 0; bool rej = false; llama_token nxt = 0;
                for (int32_t j = 0; j < d_cur; ++j) {
                    const float * z = llama_get_logits_ith(cctx, j);
                    int32_t b = 0; for (int32_t v = 1; v < n_vocab; ++v) if (z[v] > z[b]) b = v;
                    if (dt[(size_t) j] == b) ++n_acc;
                    else { nxt = b; rej = true; break; }
                }
                if (!rej) {
                    const float * z = llama_get_logits_ith(cctx, d_cur);
                    int32_t b = 0; for (int32_t v = 1; v < n_vocab; ++v) if (z[v] > z[b]) b = v;
                    nxt = b;
                } else {
                    llama_memory_seq_rm(cmem, 0, pos_cur + n_acc + 1, -1);
                }
                last_tok = nxt; pos_cur += n_acc + 1; gen_cnt += n_acc + 1;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() / (double) (n_acc + 1);
                for (int32_t c = 0; c < n_acc + 1; ++c) itls.push_back(ms);
            }
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            const double tps = (double) (gen_cnt - 1) * 1000.0 / std::max(0.1, dec_ms);
            std::sort(itls.begin(), itls.end());
            const double p50 = itls.empty() ? 0.0 : itls[itls.size() / 2u];
            const double p95 = itls.empty() ? 0.0 : itls[std::min(itls.size() - 1u, (size_t) (0.95 * (double) itls.size()))];
            const auto sm = bs_get_sys_mem_info();
            std::printf("%7d | %9d | %8.1f | %6.2f | %5.1f/%5.1f | %7.1f | %8.1f | %7.1f | %7.1f\n",
                        c_len, p_len, prefill_chunk_ms, tps, p50, p95,
                        bs_get_rss_mib(), bs_get_phys_footprint_mib(), sm.compressed_mib, sm.swap_used_mib);
            log_csv("ctx_sweep", c_len, np_c, 4, rt.l_pin(), tps, prefill_chunk_ms, p50, p95, 0.0, 0.0, 0.0, 0.0);
            llama_batch_ext_free(db);
            llama_free(cctx);
        }
    }

    // 11. Extreme-RAM Static Layer-Pinned Tiering Sweep (isolated RSS & PhysFootprint per tier)
    if (!pin_sweep_str.empty()) {
        const auto p0 = tokenize_text(bv, domains[0].text, true);
        const int32_t np_tier = std::min(128, n_predict);

        bs_generate_params gp_ref_t{ np_tier, 4, 0.0f, false, 42u };
        bs_generate_result r_full{};
        if (!bc) {
            bc = llama_init_from_model(bm, cp);
        }
        bs_self_speculative_generate(bc, rt, p0, gp_ref_t, r_full, err);

        llama_free(bc);
        bc = nullptr;
        rt = bs_runtime{};

        std::printf("\n--- Real Pretrained Extreme-RAM Static Layer-Pinned Tiering Sweep (d=4, Prose %d tok) ---\n", np_tier);
        std::stringstream ss(pin_sweep_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const int lp = std::atoi(item.c_str());
            bs_runtime rt_t;
            bs_runtime_config tc = rcfg;
            tc.n_pin_layers = lp;
            if (!rt_t.init(tc, err)) {
                std::fprintf(stderr, "Tier L_pin=%d init failed: %s\n", lp, err.c_str());
                continue;
            }
            llama_context_params tcp = cp;
            tcp.ffn_hook_user_data = &rt_t;
            llama_context * tc_ctx = llama_init_from_model(bm, tcp);
            bs_generate_result rt_res{};
            bs_self_speculative_generate(tc_ctx, rt_t, p0, gp_ref_t, rt_res, err);
            const int m = count_matches(r_full.tokens, rt_res.tokens);
            const double tps = (double) (rt_res.tokens.size() - 1u) * 1000.0 / std::max(0.1, rt_res.decode_ms);
            const double gb  = (double) rt_res.ssd_bytes_decode / (1e9 * (double) (rt_res.tokens.size() - 1u));
            const double kd  = (double) rt_res.kernel_disk_bytes_decode / (1e9 * (double) (rt_res.tokens.size() - 1u));
            const auto sm = bs_get_sys_mem_info();
            std::printf("  L_pin=%2d/%d | Pinned=%.1f MiB | LiveRSS=%.1f MiB | Phys=%.1f MiB | Comp=%.1f | Swap=%.1f | Match=%d/%d | alpha=%.3f | %.2f tok/s | SSD=%.3f KDisk=%.3f GB/t\n",
                        lp, rt_t.n_layer(), (double) rt_t.pinned_ram_bytes() / (1024.0 * 1024.0),
                        bs_get_rss_mib(), bs_get_phys_footprint_mib(), sm.compressed_mib, sm.swap_used_mib,
                        m, np_tier, rt_res.acceptance_rate, tps, gb, kd);
            log_csv("pin_sweep", eff_n_ctx, np_tier, 4, lp, tps, rt_res.prefill_ms,
                    rt_res.p50_itl_ms, rt_res.p95_itl_ms, rt_res.acceptance_rate, rt_res.tokens_per_verify, gb, kd);
            llama_free(tc_ctx);
        }
    }

    if (bc) llama_free(bc);
    llama_model_free(bm);
    llama_backend_free();
    return 0;
}
