#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct bs_split_summary {
    int32_t n_layer          = 0;
    int32_t d_model          = 0;
    int32_t d_ff             = 0;
    double  avg_base_nmse    = 0.0;
    double  avg_full_nmse    = 0.0;
    double  avg_base_cos     = 0.0;
    double  avg_full_cos     = 0.0;
    size_t  in_gguf_bytes    = 0;
    size_t  out_gguf_bytes   = 0;
    size_t  out_bsbase_bytes = 0;
    size_t  out_bsres_bytes  = 0;
};

// Split a standard GGUF model into:
//   1. out_base_gguf : metadata + non-FFN weights (embeddings, attn, norms, lm_head) with bitstream.ffn_external=true
//   2. out_bsbase    : 64 KiB aligned BP2+2-K 2.50-bpw FFN base planes (for RAM)
//   3. out_bsres     : 64 KiB aligned BP2+2-K 2.50-bpw FFN residual planes (for NVMe Direct I/O)
bool bs_split_gguf_file(
    const std::string & in_gguf,
    const std::string & out_base_gguf,
    const std::string & out_bsbase,
    const std::string & out_bsres,
    float lambda_base,
    int n_iter,
    bs_split_summary & summary,
    std::string & err_msg);

