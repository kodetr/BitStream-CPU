#include "bitstream-runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>

namespace {

bool read_header(const std::string & path, bs_sidecar_header & out_hdr, std::string & err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "failed to open sidecar file: " + path;
        return false;
    }
    ifs.read(reinterpret_cast<char *>(&out_hdr), sizeof(out_hdr));
    if (!ifs.good()) {
        err = "failed to read header from: " + path;
        return false;
    }
    if (out_hdr.magic != BS_MAGIC_BSK1 || out_hdr.version != BS_FORMAT_VER || out_hdr.tile_kind != BS_TILE_BP2K) {
        err = "invalid or unsupported BSK1 header in: " + path;
        return false;
    }
    return true;
}

llama_token sample_argmax(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id  = i;
        }
    }
    return best_id;
}

void compute_softmax(const float * logits, int32_t n_vocab, float temp, std::vector<float> & probs) {
    probs.resize((size_t) n_vocab);
    float max_l = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
        }
    }
    const float inv_t = 1.0f / std::max(1e-6f, temp);
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = std::exp((logits[i] - max_l) * inv_t);
        probs[(size_t) i] = v;
        sum += (double) v;
    }
    const float inv_sum = (sum > 0.0) ? (float) (1.0 / sum) : (1.0f / (float) n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        probs[(size_t) i] *= inv_sum;
    }
}

llama_token sample_categorical(const std::vector<float> & probs, std::mt19937 & rng) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const float r = uni(rng);
    float cdf = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (r <= cdf) {
            return (llama_token) i;
        }
    }
    return (llama_token) (probs.size() - 1u);
}

int32_t decode_tokens(
    llama_context * ctx,
    llama_batch_ext * batch,
    const llama_token * toks,
    int32_t n_toks,
    llama_pos pos_start,
    bool logits_all) {

    const int32_t max_chunk = std::max<int32_t>(1, std::min<int32_t>((int32_t) llama_n_ubatch(ctx), 64));
    for (int32_t off = 0; off < n_toks; off += max_chunk) {
        const int32_t chunk_n = std::min<int32_t>(max_chunk, n_toks - off);
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < chunk_n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/0, toks[off + i]);
            if (idx < 0) {
                return -1;
            }
            const llama_pos pos = pos_start + off + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            const bool need_logits = logits_all || (i == chunk_n - 1);
            llama_batch_ext_set_output_logits(batch, idx, need_logits);
        }
        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

} // namespace

bool bs_runtime::init(const bs_runtime_config & cfg, std::string & err_msg) {
    bs_sidecar_header h_base{};
    bs_sidecar_header h_res{};
    if (!read_header(cfg.bsbase_path, h_base, err_msg)) {
        return false;
    }
    if (!read_header(cfg.bsres_path, h_res, err_msg)) {
        return false;
    }
    if (h_base.half_kind != BS_HALF_BASE || h_res.half_kind != BS_HALF_RES) {
        err_msg = "sidecar half_kind mismatch (expected BS_HALF_BASE and BS_HALF_RES)";
        return false;
    }
    if (h_base.n_layer != h_res.n_layer || h_base.d_model != h_res.d_model ||
        h_base.d_ff != h_res.d_ff || h_base.layer_raw_bytes != h_res.layer_raw_bytes ||
        h_base.layer_aligned_bytes != h_res.layer_aligned_bytes) {
        err_msg = "mismatched geometry between .bsbase and .bsres";
        return false;
    }

    hdr_            = h_base;
    n_threads_      = std::max(1, cfg.n_threads);
    l_pin_          = (cfg.n_pin_layers < 0) ? hdr_.n_layer : std::clamp(cfg.n_pin_layers, 0, hdr_.n_layer);
    use_shared_lut_ = cfg.use_shared_lut;
    use_overlap_    = cfg.use_overlap;

    const size_t tiles_per_layer = (size_t) (hdr_.tiles_up * 2u + hdr_.tiles_down);
    if (tiles_per_layer * sizeof(bs_bp2k_tile16) != hdr_.layer_raw_bytes) {
        err_msg = "corrupted tile count in sidecar header";
        return false;
    }

    // Load pinned base layers 0 .. l_pin_ - 1 into RAM
    pinned_base_.clear();
    pinned_base_.resize((size_t) l_pin_);
    if (l_pin_ > 0) {
        std::ifstream ifs(cfg.bsbase_path, std::ios::binary);
        if (!ifs) {
            err_msg = "failed to reopen .bsbase for pinned load";
            return false;
        }
        for (int32_t l = 0; l < l_pin_; ++l) {
            pinned_base_[(size_t) l].resize(tiles_per_layer);
            const uint64_t off = hdr_.data_offset + (uint64_t) l * hdr_.layer_aligned_bytes;
            ifs.seekg((std::streamoff) off, std::ios::beg);
            ifs.read(reinterpret_cast<char *>(pinned_base_[(size_t) l].data()), (std::streamsize) hdr_.layer_raw_bytes);
            if (!ifs.good()) {
                err_msg = "failed to read pinned base layer " + std::to_string(l);
                return false;
            }
        }
    }

    // Build layer spans for async Direct I/O prefetchers
    std::vector<bs_layer_span> spans((size_t) hdr_.n_layer);
    for (int32_t l = 0; l < hdr_.n_layer; ++l) {
        spans[(size_t) l].offset = (size_t) (hdr_.data_offset + (uint64_t) l * hdr_.layer_aligned_bytes);
        spans[(size_t) l].size   = (size_t) hdr_.layer_aligned_bytes;
    }

    try {
        pf_res_ = std::make_unique<bs_async_prefetcher>(cfg.bsres_path, spans, cfg.n_io_threads, cfg.direct_io);
        if (l_pin_ < hdr_.n_layer) {
            pf_base_ = std::make_unique<bs_async_prefetcher>(cfg.bsbase_path, spans, cfg.n_io_threads, cfg.direct_io);
        } else {
            pf_base_.reset();
        }
    } catch (const std::exception & e) {
        err_msg = e.what();
        return false;
    }

    reset_stats();
    return true;
}

size_t bs_runtime::pinned_ram_bytes() const {
    return (size_t) l_pin_ * (size_t) hdr_.layer_raw_bytes;
}

size_t bs_runtime::io_buffer_bytes() const {
    size_t total = pf_res_ ? pf_res_->buffer_bytes() : 0u;
    if (pf_base_) {
        total += pf_base_->buffer_bytes();
    }
    return total;
}

bs_runtime_stats bs_runtime::get_stats() const {
    bs_runtime_stats s;
    s.draft_ffn_calls  = draft_calls_;
    s.verify_ffn_calls = verify_calls_;
    s.draft_ffn_ms     = draft_ms_;
    s.verify_ffn_ms    = verify_ms_;
    s.ssd_res_bytes    = pf_res_  ? pf_res_->total_bytes_read()  : 0u;
    s.ssd_base_bytes   = pf_base_ ? pf_base_->total_bytes_read() : 0u;
    return s;
}

void bs_runtime::reset_stats() {
    draft_calls_  = 0;
    verify_calls_ = 0;
    draft_ms_     = 0.0;
    verify_ms_    = 0.0;
    if (pf_res_)  pf_res_->reset_stats();
    if (pf_base_) pf_base_->reset_stats();
}

void bs_runtime::ffn_hook(
    struct ggml_tensor * dst,
    const struct ggml_tensor * inp,
    int32_t il,
    void * user_data) {
    auto * rt = reinterpret_cast<bs_runtime *>(user_data);
    rt->execute_layer(dst, inp, il);
}

void bs_runtime::execute_layer(struct ggml_tensor * dst, const struct ggml_tensor * inp, int32_t il) {
    GGML_ASSERT(inp->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(inp->ne[0] == hdr_.d_model && dst->ne[0] == hdr_.d_model);
    GGML_ASSERT(inp->ne[1] == dst->ne[1] && inp->ne[2] == 1 && inp->ne[3] == 1);
    GGML_ASSERT(il >= 0 && il < hdr_.n_layer);

    const auto t0 = std::chrono::steady_clock::now();

    const int32_t N       = (int32_t) inp->ne[1];
    const int32_t d_model = hdr_.d_model;
    const int32_t d_ff    = hdr_.d_ff;
    const size_t  t_up    = (size_t) hdr_.tiles_up;
    const bool    verify  = (mode_ == BS_MODE_VERIFY);

    // Kick off initial async prefetches at layer boundaries (only when overlap enabled)
    if (use_overlap_) {
        if (il == 0) {
            if (verify && pf_res_) {
                pf_res_->prefetch(0);
            }
            if (l_pin_ == 0 && pf_base_) {
                pf_base_->prefetch(0);
            }
        }
        if (l_pin_ > 0 && l_pin_ < hdr_.n_layer && il == l_pin_ - 1 && pf_base_) {
            // Overlap first overflow base layer I/O with last pinned layer compute
            pf_base_->prefetch(l_pin_);
        }
    }

    // Acquire base tiles (RAM-pinned or NVMe overflow)
    const bs_bp2k_tile16 * base_pack = nullptr;
    if (il < l_pin_) {
        base_pack = pinned_base_[(size_t) il].data();
    } else if (use_overlap_) {
        base_pack = reinterpret_cast<const bs_bp2k_tile16 *>(pf_base_->wait(il));
        if (il + 1 < hdr_.n_layer) {
            pf_base_->prefetch(il + 1);
        }
    } else {
        base_pack = reinterpret_cast<const bs_bp2k_tile16 *>(pf_base_->read_sync(il));
    }

    const bs_bp2k_tile16 * base_gate = base_pack;
    const bs_bp2k_tile16 * base_up   = base_pack + t_up;
    const bs_bp2k_tile16 * base_down = base_pack + 2u * t_up;

    const float * X = reinterpret_cast<const float *>(inp->data);
    float *       Y = reinterpret_cast<float *>(dst->data);

    const size_t hidden_elems = (size_t) N * (size_t) d_ff;
    if (gate_buf_.size() < hidden_elems) {
        gate_buf_.resize(hidden_elems);
        up_buf_.resize(hidden_elems);
    }

    // 1. Build activation LUT for gate + up
    bs_build_act_lut_g4(X, N, d_model, lut_up_);

    // 2. Base gate & up projections
    bs_gemm_bp2k_lut(lut_up_, base_gate, d_ff, d_model, gate_buf_.data(), /*accumulate=*/false, n_threads_);
    bs_gemm_bp2k_lut(lut_up_, base_up,   d_ff, d_model, up_buf_.data(),   /*accumulate=*/false, n_threads_);

    // 3. In verify mode, acquire residual tiles and fold residual (reusing or rebuilding lut_up_)
    const bs_bp2k_tile16 * res_pack = nullptr;
    if (verify) {
        if (use_overlap_) {
            res_pack = reinterpret_cast<const bs_bp2k_tile16 *>(pf_res_->wait(il));
            if (il + 1 < hdr_.n_layer) {
                pf_res_->prefetch(il + 1);
            }
        } else {
            res_pack = reinterpret_cast<const bs_bp2k_tile16 *>(pf_res_->read_sync(il));
        }
        if (!use_shared_lut_) {
            bs_build_act_lut_g4(X, N, d_model, lut_up_);
        }
        const bs_bp2k_tile16 * res_gate = res_pack;
        const bs_bp2k_tile16 * res_up   = res_pack + t_up;
        bs_gemm_bp2k_lut(lut_up_, res_gate, d_ff, d_model, gate_buf_.data(), /*accumulate=*/true, n_threads_);
        bs_gemm_bp2k_lut(lut_up_, res_up,   d_ff, d_model, up_buf_.data(),   /*accumulate=*/true, n_threads_);
    }

    // 4. SwiGLU activation: silu(gate) * up
    for (size_t i = 0; i < hidden_elems; ++i) {
        const float g = gate_buf_[i];
        gate_buf_[i] = (g / (1.0f + std::exp(-g))) * up_buf_[i];
    }

    // 5. Build activation LUT for down projection
    bs_build_act_lut_g4(gate_buf_.data(), N, d_ff, lut_down_);

    // 6. Base down projection
    bs_gemm_bp2k_lut(lut_down_, base_down, d_model, d_ff, Y, /*accumulate=*/false, n_threads_);

    // 7. Fold residual down projection (reusing or rebuilding lut_down_), then release double-buffer slots
    if (verify) {
        if (!use_shared_lut_) {
            bs_build_act_lut_g4(gate_buf_.data(), N, d_ff, lut_down_);
        }
        const bs_bp2k_tile16 * res_down = res_pack + 2u * t_up;
        bs_gemm_bp2k_lut(lut_down_, res_down, d_model, d_ff, Y, /*accumulate=*/true, n_threads_);
        if (use_overlap_) {
            pf_res_->release(il);
        }
    }
    if (il >= l_pin_ && use_overlap_) {
        pf_base_->release(il);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (verify) {
        ++verify_calls_;
        verify_ms_ += ms;
    } else {
        ++draft_calls_;
        draft_ms_ += ms;
    }
}

bool bs_self_speculative_generate(
    struct llama_context * ctx,
    bs_runtime & rt,
    const std::vector<llama_token> & prompt,
    const bs_generate_params & params,
    bs_generate_result & out,
    std::string & err_msg) {

    out = bs_generate_result{};
    if (!ctx || prompt.empty() || params.n_predict <= 0) {
        err_msg = "invalid arguments to bs_self_speculative_generate";
        return false;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    // Reset KV cache for sequence 0
    llama_memory_seq_rm(mem, 0, -1, -1);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        err_msg = "llama_batch_ext_init failed";
        return false;
    }

    std::mt19937 rng(params.seed);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    const bool greedy = (params.temp <= 0.0f);

    std::vector<float> p_probs;
    std::vector<float> res_probs;

    // 1. Prompt prefill under BS_MODE_VERIFY so prompt KV cache is exact 4-bit
    rt.set_mode(BS_MODE_VERIFY);
    const auto t_pre0 = std::chrono::steady_clock::now();
    if (decode_tokens(ctx, batch, prompt.data(), (int32_t) prompt.size(), /*pos_start=*/0, /*logits_all=*/false) != 0) {
        llama_batch_ext_free(batch);
        err_msg = "prompt prefill decode failed";
        return false;
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    out.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    const float * init_logits = llama_get_logits_ith(ctx, -1);
    if (!init_logits) {
        llama_batch_ext_free(batch);
        err_msg = "failed to fetch prompt logits";
        return false;
    }

    bool stop_requested = false;
    auto emit_token = [&](llama_token tok) {
        out.tokens.push_back(tok);
        if (params.on_token && !params.on_token(tok, params.on_token_data)) {
            stop_requested = true;
        }
    };

    llama_token last_tok = 0;
    if (greedy) {
        last_tok = sample_argmax(init_logits, n_vocab);
    } else {
        compute_softmax(init_logits, n_vocab, params.temp, p_probs);
        last_tok = sample_categorical(p_probs, rng);
    }
    emit_token(last_tok);

    llama_pos pos_cur = (llama_pos) prompt.size();
    int32_t d_active = std::max(0, params.draft_len);

    bs_draft_controller ctrl;
    ctrl.d_max = std::max(1, std::min(12, (int) llama_n_ubatch(ctx) - 1));

    const auto st_before = rt.get_stats();
    const uint64_t kdisk_before = bs_get_kernel_disk_read_bytes();
    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<double> itl_samples;
    itl_samples.reserve((size_t) params.n_predict);

    std::vector<llama_token> draft_toks;
    std::vector<std::vector<float>> q_probs;
    std::vector<llama_token> verify_toks;

    while (!stop_requested && (int32_t) out.tokens.size() < params.n_predict) {
        const auto t_cyc0 = std::chrono::steady_clock::now();
        const int32_t remaining = params.n_predict - (int32_t) out.tokens.size();
        const int32_t d_cur = (d_active > 0) ? std::min(d_active, remaining - 1) : 0;

        if (d_cur <= 0) {
            // Direct single-token verify step (either draft_len==0 or final remaining token)
            rt.set_mode(BS_MODE_VERIFY);
            if (decode_tokens(ctx, batch, &last_tok, 1, pos_cur, /*logits_all=*/true) != 0) {
                llama_batch_ext_free(batch);
                err_msg = "single-token verify decode failed";
                return false;
            }
            const float * logits = llama_get_logits_ith(ctx, 0);
            if (greedy) {
                last_tok = sample_argmax(logits, n_vocab);
            } else {
                compute_softmax(logits, n_vocab, params.temp, p_probs);
                last_tok = sample_categorical(p_probs, rng);
            }
            emit_token(last_tok);
            pos_cur += 1;
            ++out.n_cycles;
            const auto t_cyc1 = std::chrono::steady_clock::now();
            itl_samples.push_back(std::chrono::duration<double, std::milli>(t_cyc1 - t_cyc0).count());
            continue;
        }

        // Phase A: RAM-only 2-bit Draft for d_cur steps
        rt.set_mode(BS_MODE_DRAFT);
        draft_toks.resize((size_t) d_cur);
        if (!greedy) {
            q_probs.resize((size_t) d_cur);
        }

        const auto td0 = std::chrono::steady_clock::now();
        llama_token cur_tok = last_tok;
        for (int32_t j = 0; j < d_cur; ++j) {
            if (decode_tokens(ctx, batch, &cur_tok, 1, pos_cur + j, /*logits_all=*/true) != 0) {
                llama_batch_ext_free(batch);
                err_msg = "draft decode failed";
                return false;
            }
            const float * d_logits = llama_get_logits_ith(ctx, 0);
            if (greedy) {
                cur_tok = sample_argmax(d_logits, n_vocab);
            } else {
                compute_softmax(d_logits, n_vocab, params.temp, q_probs[(size_t) j]);
                cur_tok = sample_categorical(q_probs[(size_t) j], rng);
            }
            draft_toks[(size_t) j] = cur_tok;
        }
        const auto td1 = std::chrono::steady_clock::now();
        const double draft_step_ms = std::chrono::duration<double, std::milli>(td1 - td0).count() / (double) d_cur;

        // Roll back draft KV entries so verify writes exact 4-bit KV states from pos_cur
        if (!llama_memory_seq_rm(mem, 0, pos_cur, -1)) {
            llama_batch_ext_free(batch);
            err_msg = "KV cache rollback failed";
            return false;
        }

        // Phase B: Single batched Full 4-bit Verify for [last_tok, draft_toks[0..d_cur-1]]
        rt.set_mode(BS_MODE_VERIFY);
        verify_toks.resize((size_t) d_cur + 1u);
        verify_toks[0] = last_tok;
        for (int32_t j = 0; j < d_cur; ++j) {
            verify_toks[(size_t) j + 1u] = draft_toks[(size_t) j];
        }

        const auto tv0 = std::chrono::steady_clock::now();
        if (decode_tokens(ctx, batch, verify_toks.data(), d_cur + 1, pos_cur, /*logits_all=*/true) != 0) {
            llama_batch_ext_free(batch);
            err_msg = "batched verify decode failed";
            return false;
        }
        const auto tv1 = std::chrono::steady_clock::now();
        const double verify_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        // Phase C: Exact Lossless Rejection Sampling
        int32_t n_acc = 0;
        bool rejected = false;
        llama_token next_tok = 0;

        for (int32_t j = 0; j < d_cur; ++j) {
            const float * p_logits = llama_get_logits_ith(ctx, j);
            if (greedy) {
                const llama_token target_tok = sample_argmax(p_logits, n_vocab);
                if (draft_toks[(size_t) j] == target_tok) {
                    emit_token(draft_toks[(size_t) j]);
                    ++n_acc;
                    if (stop_requested) {
                        break;
                    }
                } else {
                    next_tok = target_tok;
                    rejected = true;
                    break;
                }
            } else {
                compute_softmax(p_logits, n_vocab, params.temp, p_probs);
                const llama_token x = draft_toks[(size_t) j];
                const float p_x = p_probs[(size_t) x];
                const float q_x = std::max(1e-12f, q_probs[(size_t) j][(size_t) x]);
                if (uni01(rng) <= std::min(1.0f, p_x / q_x)) {
                    emit_token(x);
                    ++n_acc;
                    if (stop_requested) {
                        break;
                    }
                } else {
                    res_probs.resize((size_t) n_vocab);
                    double rsum = 0.0;
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        const float diff = std::max(0.0f, p_probs[(size_t) v] - q_probs[(size_t) j][(size_t) v]);
                        res_probs[(size_t) v] = diff;
                        rsum += (double) diff;
                    }
                    if (rsum > 1e-12) {
                        const float inv = (float) (1.0 / rsum);
                        for (int32_t v = 0; v < n_vocab; ++v) {
                            res_probs[(size_t) v] *= inv;
                        }
                        next_tok = sample_categorical(res_probs, rng);
                    } else {
                        next_tok = sample_categorical(p_probs, rng);
                    }
                    rejected = true;
                    break;
                }
            }
        }

        int32_t committed_cycle = n_acc;
        if (!stop_requested) {
            if (!rejected) {
                // All d_cur draft tokens accepted: sample bonus token from position d_cur
                const float * bonus_logits = llama_get_logits_ith(ctx, d_cur);
                if (greedy) {
                    next_tok = sample_argmax(bonus_logits, n_vocab);
                } else {
                    compute_softmax(bonus_logits, n_vocab, params.temp, p_probs);
                    next_tok = sample_categorical(p_probs, rng);
                }
            } else {
                // Trim rejected KV tail; positions [pos_cur .. pos_cur + n_acc] are verified exact
                if (!llama_memory_seq_rm(mem, 0, pos_cur + n_acc + 1, -1)) {
                    llama_batch_ext_free(batch);
                    err_msg = "KV cache tail trim failed";
                    return false;
                }
            }

            emit_token(next_tok);
            last_tok = next_tok;
            committed_cycle = n_acc + 1;
        }
        pos_cur += committed_cycle;

        const int32_t n_tested_cycle = n_acc + (rejected ? 1 : 0);
        out.n_drafted_total  += d_cur;
        out.n_tested_total   += n_tested_cycle;
        out.n_accepted_total += n_acc;
        ++out.n_cycles;

        const auto t_cyc1 = std::chrono::steady_clock::now();
        const int32_t denom = std::max<int32_t>(1, committed_cycle);
        const double per_tok_ms = std::chrono::duration<double, std::milli>(t_cyc1 - t_cyc0).count() / (double) denom;
        for (int32_t c = 0; c < denom; ++c) {
            itl_samples.push_back(per_tok_ms);
        }

        if (params.adaptive_d) {
            // Cumulative right-censored geometric MLE of per-token acceptance probability alpha
            const double obs_alpha = (out.n_tested_total > 0)
                                         ? ((double) out.n_accepted_total / (double) out.n_tested_total)
                                         : 0.5;
            if (out.n_cycles == 1) {
                ctrl.alpha_ema  = std::clamp(obs_alpha, 0.05, 0.99);
                ctrl.t_draft_ms = std::max(0.1, draft_step_ms);
                ctrl.t_ssd_ms   = std::max(0.1, verify_ms);
                ctrl.c0_ms      = 0.20 * ctrl.t_ssd_ms;
                ctrl.c1_ms      = 1.25 * ctrl.t_draft_ms;
            } else {
                ctrl.update_online(obs_alpha, draft_step_ms, verify_ms);
                ctrl.c0_ms = 0.20 * ctrl.t_ssd_ms;
                ctrl.c1_ms = 1.25 * ctrl.t_draft_ms;
            }
            d_active = ctrl.select_optimal_d();
        }
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    const auto st_after = rt.get_stats();
    const uint64_t kdisk_after = bs_get_kernel_disk_read_bytes();

    out.decode_ms         = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    if (!itl_samples.empty()) {
        std::sort(itl_samples.begin(), itl_samples.end());
        out.p50_itl_ms = itl_samples[itl_samples.size() / 2u];
        const size_t idx95 = std::min(itl_samples.size() - 1u, (size_t) (0.95 * (double) itl_samples.size()));
        out.p95_itl_ms = itl_samples[idx95];
    }
    out.final_draft_len   = d_active;
    out.acceptance_rate   = (out.n_tested_total > 0)
                                ? ((double) out.n_accepted_total / (double) out.n_tested_total)
                                : 0.0;
    out.tokens_per_verify = (out.n_cycles > 0)
                                ? ((double) (out.tokens.size() - 1u) / (double) out.n_cycles)
                                : 1.0;
    out.ssd_bytes_decode  = (st_after.ssd_res_bytes - st_before.ssd_res_bytes) +
                            (st_after.ssd_base_bytes - st_before.ssd_base_bytes);
    out.kernel_disk_bytes_decode = (kdisk_after >= kdisk_before) ? (kdisk_after - kdisk_before) : 0u;

    llama_batch_ext_free(batch);
    return true;
}

bool bs_verify_numerical_equivalence(
    struct llama_context * ctx,
    bs_runtime & rt,
    const std::vector<llama_token> & prompt,
    const std::vector<llama_token> & seq_tokens,
    int32_t draft_len,
    bs_num_equiv_result & out,
    std::string & err_msg) {

    out = bs_num_equiv_result{};
    if (!ctx || prompt.empty() || seq_tokens.empty() || draft_len <= 0) {
        err_msg = "invalid arguments to bs_verify_numerical_equivalence";
        return false;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        err_msg = "llama_batch_ext_init failed";
        return false;
    }

    const int32_t n_pos = (int32_t) seq_tokens.size();
    std::vector<std::vector<float>> ref_logits((size_t) n_pos, std::vector<float>((size_t) n_vocab));

    // Pass 1: Clean single-token autoregressive verify (N = 1)
    llama_memory_seq_rm(mem, 0, -1, -1);
    rt.set_mode(BS_MODE_VERIFY);
    if (decode_tokens(ctx, batch, prompt.data(), (int32_t) prompt.size(), 0, false) != 0) {
        llama_batch_ext_free(batch);
        err_msg = "prefill failed in numerical check";
        return false;
    }
    llama_pos pos = (llama_pos) prompt.size();
    for (int32_t i = 0; i < n_pos; ++i) {
        if (decode_tokens(ctx, batch, &seq_tokens[(size_t) i], 1, pos + i, true) != 0) {
            llama_batch_ext_free(batch);
            err_msg = "d=0 decode failed in numerical check";
            return false;
        }
        std::memcpy(ref_logits[(size_t) i].data(), llama_get_logits_ith(ctx, 0), (size_t) n_vocab * sizeof(float));
    }

    // Pass 2: Simulate draft -> KV rollback -> batched verify (N = draft_len + 1) on identical tokens
    llama_memory_seq_rm(mem, 0, -1, -1);
    rt.set_mode(BS_MODE_VERIFY);
    if (decode_tokens(ctx, batch, prompt.data(), (int32_t) prompt.size(), 0, false) != 0) {
        llama_batch_ext_free(batch);
        err_msg = "prefill 2 failed in numerical check";
        return false;
    }

    double sum_abs_err = 0.0;
    uint64_t total_elems = 0;
    double sum_kl = 0.0;
    int32_t top1_hits = 0;
    int32_t top5_hits = 0;
    int32_t evaluated = 0;

    std::vector<float> p_ref, p_bat;
    std::vector<int32_t> idx_ref((size_t) n_vocab), idx_bat((size_t) n_vocab);

    for (int32_t off = 0; off < n_pos; ) {
        const int32_t blk = std::min(draft_len + 1, n_pos - off);

        // Run draft steps on dummy/same tokens and roll back KV to verify rollback leaves zero residue
        if (blk > 1) {
            rt.set_mode(BS_MODE_DRAFT);
            for (int32_t j = 0; j < blk - 1; ++j) {
                decode_tokens(ctx, batch, &seq_tokens[(size_t) (off + j)], 1, pos + off + j, true);
            }
            if (!llama_memory_seq_rm(mem, 0, pos + off, -1)) {
                llama_batch_ext_free(batch);
                err_msg = "KV rollback failed in numerical check";
                return false;
            }
        }

        // Batched full 4-bit verify
        rt.set_mode(BS_MODE_VERIFY);
        if (decode_tokens(ctx, batch, seq_tokens.data() + off, blk, pos + off, true) != 0) {
            llama_batch_ext_free(batch);
            err_msg = "batched verify failed in numerical check";
            return false;
        }

        for (int32_t j = 0; j < blk; ++j) {
            const float * z_ref = ref_logits[(size_t) (off + j)].data();
            const float * z_bat = llama_get_logits_ith(ctx, j);

            double pos_max_err = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const double e = std::fabs((double) z_ref[v] - (double) z_bat[v]);
                if (e > pos_max_err) pos_max_err = e;
                sum_abs_err += e;
            }
            if (pos_max_err > out.max_abs_err) out.max_abs_err = pos_max_err;
            total_elems += (uint64_t) n_vocab;

            compute_softmax(z_ref, n_vocab, 1.0f, p_ref);
            compute_softmax(z_bat, n_vocab, 1.0f, p_bat);
            double kl = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (p_ref[(size_t) v] > 1e-12f) {
                    const double qv = std::max(1e-12, (double) p_bat[(size_t) v]);
                    kl += (double) p_ref[(size_t) v] * std::log((double) p_ref[(size_t) v] / qv);
                }
            }
            if (kl < 0.0) kl = 0.0;
            sum_kl += kl;
            if (kl > out.max_kl_div) out.max_kl_div = kl;

            // Top-1 and Top-5 agreement
            const int32_t t1_ref = sample_argmax(z_ref, n_vocab);
            const int32_t t1_bat = sample_argmax(z_bat, n_vocab);
            if (t1_ref == t1_bat) ++top1_hits;

            // Find top-5 of ref and bat
            auto get_top5 = [n_vocab](const float * z) {
                std::vector<int32_t> top;
                top.reserve(5);
                for (int k = 0; k < std::min(5, n_vocab); ++k) {
                    int32_t best = -1;
                    float bv = -1e30f;
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        bool used = false;
                        for (int32_t u : top) if (u == v) { used = true; break; }
                        if (!used && z[v] > bv) { bv = z[v]; best = v; }
                    }
                    if (best >= 0) top.push_back(best);
                }
                return top;
            };
            const auto t5_ref = get_top5(z_ref);
            const auto t5_bat = get_top5(z_bat);
            int overlap = 0;
            for (int32_t a : t5_ref) {
                for (int32_t b : t5_bat) {
                    if (a == b) { ++overlap; break; }
                }
            }
            if (overlap == (int) t5_ref.size()) ++top5_hits;
            ++evaluated;
        }
        off += blk;
    }

    // Pass 3: Isolated KV-rollback consistency check (single-token verify after draft+rollback vs clean d=0)
    // Both use N=1 so vec_dot path is identical; any nonzero diff would expose a KV-rollback bug!
    llama_memory_seq_rm(mem, 0, -1, -1);
    rt.set_mode(BS_MODE_VERIFY);
    decode_tokens(ctx, batch, prompt.data(), (int32_t) prompt.size(), 0, false);
    rt.set_mode(BS_MODE_DRAFT);
    for (int32_t j = 0; j < std::min(draft_len, n_pos); ++j) {
        decode_tokens(ctx, batch, &seq_tokens[(size_t) j], 1, pos + j, true);
    }
    llama_memory_seq_rm(mem, 0, pos, -1);
    rt.set_mode(BS_MODE_VERIFY);
    decode_tokens(ctx, batch, &seq_tokens[0], 1, pos, true);
    const float * z_rb = llama_get_logits_ith(ctx, 0);
    double rb_max = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double e = std::fabs((double) ref_logits[0][(size_t) v] - (double) z_rb[v]);
        if (e > rb_max) rb_max = e;
    }

    out.n_positions         = evaluated;
    out.mean_abs_err        = (total_elems > 0) ? (sum_abs_err / (double) total_elems) : 0.0;
    out.mean_kl_div         = (evaluated > 0)   ? (sum_kl / (double) evaluated)        : 0.0;
    out.top1_agree_pct      = (evaluated > 0)   ? (100.0 * (double) top1_hits / (double) evaluated) : 0.0;
    out.top5_agree_pct      = (evaluated > 0)   ? (100.0 * (double) top5_hits / (double) evaluated) : 0.0;
    out.kv_rollback_max_err = rb_max;

    llama_batch_ext_free(batch);
    return true;
}

