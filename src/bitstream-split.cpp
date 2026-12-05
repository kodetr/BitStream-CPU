#include "bitstream-split.h"

#include "bitstream-format.h"
#include "bitstream-quant.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

bool parse_ffn_weight_name(const std::string & name, int & out_layer, int & out_kind) {
    if (name.rfind("blk.", 0) != 0) {
        return false;
    }
    const size_t dot2 = name.find('.', 4);
    if (dot2 == std::string::npos) {
        return false;
    }
    const std::string num_str = name.substr(4, dot2 - 4);
    if (num_str.empty()) {
        return false;
    }
    for (char c : num_str) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    const std::string rest = name.substr(dot2 + 1);
    if (rest == "ffn_gate.weight") {
        out_kind = 0;
    } else if (rest == "ffn_up.weight") {
        out_kind = 1;
    } else if (rest == "ffn_down.weight") {
        out_kind = 2;
    } else {
        return false;
    }
    out_layer = std::stoi(num_str);
    return true;
}

bool pread_all(int fd, void * dst, size_t len, uint64_t offset) {
    char * out = reinterpret_cast<char *>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, out + done, len - done, (off_t) (offset + done));
        if (r <= 0) {
            return false;
        }
        done += (size_t) r;
    }
    return true;
}

bool dequantize_raw_to_f32(ggml_type type, int64_t ne0, int64_t ne1, const uint8_t * src, std::vector<float> & out) {
    out.resize((size_t) ne0 * (size_t) ne1);
    if (type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, out.size() * sizeof(float));
        return true;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(type, ne0);
    for (int64_t r = 0; r < ne1; ++r) {
        tr->to_float(src + (size_t) r * row_bytes, out.data() + (size_t) r * (size_t) ne0, ne0);
    }
    return true;
}

bool write_padded_block(std::ofstream & os, const void * data, size_t raw_bytes, size_t aligned_bytes) {
    os.write(reinterpret_cast<const char *>(data), (std::streamsize) raw_bytes);
    if (aligned_bytes > raw_bytes) {
        std::vector<char> pad(aligned_bytes - raw_bytes, 0);
        os.write(pad.data(), (std::streamsize) pad.size());
    }
    return os.good();
}

struct tensor_copy_ref {
    int64_t in_id  = -1;
    int64_t out_id = -1;
    size_t  nbytes = 0;
};

} // namespace

bool bs_split_gguf_file(
    const std::string & in_gguf,
    const std::string & out_base_gguf,
    const std::string & out_bsbase,
    const std::string & out_bsres,
    float lambda_base,
    int n_iter,
    bs_split_summary & summary,
    std::string & err_msg) {

    summary = bs_split_summary{};

    // Open metadata only (no_alloc = true) so peak RAM stays under ~300 MiB even for 7B/14B models
    ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &ctx_meta,
    };
    gguf_context * ctx_in = gguf_init_from_file(in_gguf.c_str(), gparams);
    if (!ctx_in || !ctx_meta) {
        err_msg = "failed to open input GGUF: " + in_gguf;
        if (ctx_in)   gguf_free(ctx_in);
        if (ctx_meta) ggml_free(ctx_meta);
        return false;
    }

    int in_fd = ::open(in_gguf.c_str(), O_RDONLY);
    if (in_fd < 0) {
        err_msg = "failed to open input GGUF fd: " + in_gguf;
        gguf_free(ctx_in);
        ggml_free(ctx_meta);
        return false;
    }
#if defined(__APPLE__)
    ::fcntl(in_fd, F_NOCACHE, 1);
#endif

    {
        std::ifstream ifs(in_gguf, std::ios::binary | std::ios::ate);
        if (ifs) {
            summary.in_gguf_bytes = (size_t) ifs.tellg();
        }
    }

    const int64_t n_tensors   = gguf_get_n_tensors(ctx_in);
    const size_t  in_data_off = gguf_get_data_offset(ctx_in);
    std::map<int, int64_t[3]> ffn_tids;
    std::vector<tensor_copy_ref> keep_tensors;

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);
    gguf_set_val_bool(ctx_out, "bitstream.ffn_external", true);
    gguf_set_val_str(ctx_out,  "bitstream.format",       "BP2+2-K");

    auto cleanup = [&]() {
        if (in_fd >= 0) ::close(in_fd);
        if (ctx_out)    gguf_free(ctx_out);
        if (ctx_in)     gguf_free(ctx_in);
        if (ctx_meta)   ggml_free(ctx_meta);
    };

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_in, i);
        ggml_tensor * t   = ggml_get_tensor(ctx_meta, name);
        if (!t) {
            continue;
        }
        int layer = -1, kind = -1;
        if (parse_ffn_weight_name(name, layer, kind)) {
            if (ffn_tids.find(layer) == ffn_tids.end()) {
                ffn_tids[layer][0] = -1;
                ffn_tids[layer][1] = -1;
                ffn_tids[layer][2] = -1;
            }
            ffn_tids[layer][kind] = i;
        } else if (std::string(name).find(".ffn_gate.bias") != std::string::npos ||
                   std::string(name).find(".ffn_up.bias")   != std::string::npos ||
                   std::string(name).find(".ffn_down.bias") != std::string::npos) {
            err_msg = std::string("FFN bias tensor not supported by BitStream-CPU: ") + name;
            cleanup();
            return false;
        } else {
            const int64_t out_id = gguf_get_n_tensors(ctx_out);
            gguf_add_tensor(ctx_out, t);
            keep_tensors.push_back({ i, out_id, gguf_get_tensor_size(ctx_in, i) });
        }
    }

    if (ffn_tids.empty()) {
        err_msg = "no dense SwiGLU FFN tensors (blk.L.ffn_{gate,up,down}.weight) found in GGUF";
        cleanup();
        return false;
    }

    const int n_layer = (int) ffn_tids.size();
    const int64_t tid0_gate = ffn_tids[0][0];
    const int64_t tid0_up   = ffn_tids[0][1];
    const int64_t tid0_down = ffn_tids[0][2];
    if (tid0_gate < 0 || tid0_up < 0 || tid0_down < 0) {
        err_msg = "layer 0 is missing one of ffn_gate/ffn_up/ffn_down";
        cleanup();
        return false;
    }

    const int64_t * ne_gate = gguf_get_tensor_ne(ctx_in, tid0_gate);
    const int32_t d_model   = (int32_t) ne_gate[0];
    const int32_t d_ff      = (int32_t) ne_gate[1];
    if ((d_model % BS_GROUP_K) != 0 || (d_ff % BS_GROUP_K) != 0 ||
        (d_model % BS_TILE_M)  != 0 || (d_ff % BS_TILE_M)  != 0) {
        err_msg = "d_model and d_ff must be multiples of 128 for BP2+2-K";
        cleanup();
        return false;
    }

    const uint64_t tiles_up            = (uint64_t) (d_ff / BS_TILE_M)    * (uint64_t) (d_model / BS_GROUP_K);
    const uint64_t tiles_down          = (uint64_t) (d_model / BS_TILE_M) * (uint64_t) (d_ff / BS_GROUP_K);
    const uint64_t raw_layer_bytes     = (tiles_up * 2u + tiles_down) * sizeof(bs_bp2k_tile16);
    const uint64_t aligned_layer_bytes = align_up_sz((size_t) raw_layer_bytes, BS_FILE_ALIGN);

    // 1. Stream-write stripped Base GGUF (metadata header + direct chunked copy of non-FFN tensors)
    if (!gguf_write_to_file(ctx_out, out_base_gguf.c_str(), /*only_meta=*/true)) {
        err_msg = "failed to write output base GGUF header: " + out_base_gguf;
        cleanup();
        return false;
    }
    {
        std::ofstream ofs_gguf(out_base_gguf, std::ios::binary | std::ios::app);
        if (!ofs_gguf) {
            err_msg = "failed to reopen output base GGUF for tensor streaming";
            cleanup();
            return false;
        }
        const size_t align = gguf_get_alignment(ctx_out);
        constexpr size_t CHUNK = 4u * 1024u * 1024u;
        std::vector<uint8_t> io_buf(CHUNK);
        std::vector<char>    zeros(align, 0);

        for (const auto & ref : keep_tensors) {
            const uint64_t src_off = (uint64_t) in_data_off + (uint64_t) gguf_get_tensor_offset(ctx_in, ref.in_id);
            size_t rem = ref.nbytes;
            uint64_t cur_off = src_off;
            while (rem > 0) {
                const size_t n = std::min(CHUNK, rem);
                if (!pread_all(in_fd, io_buf.data(), n, cur_off)) {
                    err_msg = "pread failed while copying non-FFN tensor";
                    cleanup();
                    return false;
                }
                ofs_gguf.write(reinterpret_cast<const char *>(io_buf.data()), (std::streamsize) n);
                rem     -= n;
                cur_off += n;
            }
            const size_t padded = align_up_sz(ref.nbytes, align);
            if (padded > ref.nbytes) {
                ofs_gguf.write(zeros.data(), (std::streamsize) (padded - ref.nbytes));
            }
            if (!ofs_gguf.good()) {
                err_msg = "write error while streaming base GGUF";
                cleanup();
                return false;
            }
        }
        ofs_gguf.close();
    }

    // 2. Write aligned headers for .bsbase and .bsres, then quantize FFN layer-by-layer
    bs_sidecar_header hdr{};
    hdr.magic               = BS_MAGIC_BSK1;
    hdr.version             = BS_FORMAT_VER;
    hdr.tile_kind           = BS_TILE_BP2K;
    hdr.n_layer             = n_layer;
    hdr.d_model             = d_model;
    hdr.d_ff                = d_ff;
    hdr.lambda_x1000        = (int32_t) (lambda_base * 1000.0f + 0.5f);
    hdr.layer_raw_bytes     = raw_layer_bytes;
    hdr.layer_aligned_bytes = aligned_layer_bytes;
    hdr.tiles_up            = tiles_up;
    hdr.tiles_down          = tiles_down;
    hdr.data_offset         = BS_FILE_ALIGN;

    std::ofstream ofs_base(out_bsbase, std::ios::binary | std::ios::trunc);
    std::ofstream ofs_res(out_bsres,   std::ios::binary | std::ios::trunc);
    if (!ofs_base || !ofs_res) {
        err_msg = "failed to open sidecar output files";
        cleanup();
        return false;
    }

    hdr.half_kind = BS_HALF_BASE;
    write_padded_block(ofs_base, &hdr, sizeof(hdr), BS_FILE_ALIGN);
    hdr.half_kind = BS_HALF_RES;
    write_padded_block(ofs_res,  &hdr, sizeof(hdr), BS_FILE_ALIGN);

    std::vector<uint8_t> raw_buf;
    std::vector<float>   f32_buf;
    std::vector<bs_bp2k_tile16> layer_base_pack((size_t) (tiles_up * 2u + tiles_down));
    std::vector<bs_bp2k_tile16> layer_res_pack((size_t) (tiles_up * 2u + tiles_down));

    double sum_base_nmse = 0.0, sum_full_nmse = 0.0;
    double sum_base_cos  = 0.0, sum_full_cos  = 0.0;
    int n_mats = 0;

    for (int l = 0; l < n_layer; ++l) {
        auto it = ffn_tids.find(l);
        if (it == ffn_tids.end() || it->second[0] < 0 || it->second[1] < 0 || it->second[2] < 0) {
            err_msg = "missing FFN tensor at layer " + std::to_string(l);
            cleanup();
            return false;
        }

        const size_t offsets[3] = { 0, (size_t) tiles_up, (size_t) (tiles_up * 2u) };
        for (int kind = 0; kind < 3; ++kind) {
            const int64_t tid = it->second[kind];
            const size_t nbytes = gguf_get_tensor_size(ctx_in, tid);
            const uint64_t off  = (uint64_t) in_data_off + (uint64_t) gguf_get_tensor_offset(ctx_in, tid);
            const ggml_type tp  = gguf_get_tensor_type(ctx_in, tid);
            const int64_t * ne  = gguf_get_tensor_ne(ctx_in, tid);

            raw_buf.resize(nbytes);
            if (!pread_all(in_fd, raw_buf.data(), nbytes, off)) {
                err_msg = "pread failed for FFN tensor at layer " + std::to_string(l);
                cleanup();
                return false;
            }
            if (!dequantize_raw_to_f32(tp, ne[0], ne[1], raw_buf.data(), f32_buf)) {
                err_msg = std::string("unsupported tensor quant type for ") + gguf_get_tensor_name(ctx_in, tid);
                cleanup();
                return false;
            }

            const int32_t K = (int32_t) ne[0];
            const int32_t M = (int32_t) ne[1];

            bs_split_matrix_k mk;
            const bs_quant_stats st = bs_quantize_bp2k_joint(f32_buf.data(), M, K, nullptr, lambda_base, n_iter, mk);
            sum_base_nmse += st.base_nmse;
            sum_full_nmse += st.full_nmse;
            sum_base_cos  += st.base_cos;
            sum_full_cos  += st.full_cos;
            ++n_mats;

            std::memcpy(layer_base_pack.data() + offsets[kind], mk.base_tiles.data(), mk.base_bytes());
            std::memcpy(layer_res_pack.data()  + offsets[kind], mk.res_tiles.data(),  mk.res_bytes());
        }

        if (!write_padded_block(ofs_base, layer_base_pack.data(), (size_t) raw_layer_bytes, (size_t) aligned_layer_bytes) ||
            !write_padded_block(ofs_res,  layer_res_pack.data(),  (size_t) raw_layer_bytes, (size_t) aligned_layer_bytes)) {
            err_msg = "write error while writing sidecar layer " + std::to_string(l);
            cleanup();
            return false;
        }
    }

    ofs_base.close();
    ofs_res.close();

    summary.n_layer       = n_layer;
    summary.d_model       = d_model;
    summary.d_ff          = d_ff;
    summary.avg_base_nmse = (n_mats > 0) ? (sum_base_nmse / n_mats) : 0.0;
    summary.avg_full_nmse = (n_mats > 0) ? (sum_full_nmse / n_mats) : 0.0;
    summary.avg_base_cos  = (n_mats > 0) ? (sum_base_cos  / n_mats) : 0.0;
    summary.avg_full_cos  = (n_mats > 0) ? (sum_full_cos  / n_mats) : 0.0;

    auto file_sz = [](const std::string & p) -> size_t {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        return f ? (size_t) f.tellg() : 0u;
    };
    summary.out_gguf_bytes   = file_sz(out_base_gguf);
    summary.out_bsbase_bytes = file_sz(out_bsbase);
    summary.out_bsres_bytes  = file_sz(out_bsres);

    cleanup();
    return true;
}
