#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Tile constants for BitStream-CPU 2+2 bit-plane layout (M_tm = 16, K_group = 128, g = 4)
constexpr int BS_TILE_M    = 16;
constexpr int BS_GROUP_K   = 128;
constexpr int BS_LUT_G     = 4;
constexpr int BS_LUT_SIZE  = 16; // 2^g entries per sub-group

// Packed 2-bit plane tile for 16 output rows x 128 input columns.
// 64 bytes FP16 scales + 512 bytes packed 4-bit LUT indices = 576 bytes (2.25 bits/weight).
struct alignas(64) bs_bp2_tile16 {
    ggml_fp16_t d0[BS_TILE_M];
    ggml_fp16_t d1[BS_TILE_M];
    // For each plane p in {0, 1}, 16 pairs of g=4 sub-groups x 16 rows = 256 bytes.
    // Low nibble = sub-group 2*jg, high nibble = sub-group 2*jg + 1.
    uint8_t qs[2][16 * BS_TILE_M];
};

static_assert(sizeof(bs_bp2_tile16) == 576, "bs_bp2_tile16 must be exactly 576 bytes (2.25 bpw)");

// K-quant super-block 2-bit tile: 16 rows x 128 cols split into 4 sub-blocks of G=32 weights.
// Uses 2 FP16 super-scales + 4-bit quantized sub-scales per plane per 32-weight sub-block:
// 64 B (FP16 super-scales) + 64 B (4-bit sub-scales) + 512 B (bits) = 640 B (2.50 bpw; 5.00 bpw full).
struct alignas(64) bs_bp2k_tile16 {
    ggml_fp16_t d0[BS_TILE_M];
    ggml_fp16_t d1[BS_TILE_M];
    // For each plane p in {0, 1} and sub-block pair (0,1) or (2,3), 16 bytes (one per row):
    // low nibble = even sub-block scale [0..15], high nibble = odd sub-block scale [0..15].
    uint8_t sc[2][2][BS_TILE_M];
    uint8_t qs[2][16 * BS_TILE_M];
};

static_assert(sizeof(bs_bp2k_tile16) == 640, "bs_bp2k_tile16 must be exactly 640 bytes (2.50 bpw)");

struct bs_split_matrix_k {
    int32_t M = 0;
    int32_t K = 0;
    std::vector<bs_bp2k_tile16> base_tiles;
    std::vector<bs_bp2k_tile16> res_tiles;

    size_t base_bytes() const { return base_tiles.size() * sizeof(bs_bp2k_tile16); }
    size_t res_bytes()  const { return res_tiles.size()  * sizeof(bs_bp2k_tile16); }
};

// Split 4-bit weight matrix: base 2-bit (RAM) + residual 2-bit (SSD).
struct bs_split_matrix {
    int32_t M = 0; // output rows (multiple of 16)
    int32_t K = 0; // input cols  (multiple of 128)
    std::vector<bs_bp2_tile16> base_tiles; // RAM-resident MSB planes (B0, B1)
    std::vector<bs_bp2_tile16> res_tiles;  // SSD-resident LSB planes (B2, B3)

    size_t n_tiles() const {
        return (size_t) (M / BS_TILE_M) * (size_t) (K / BS_GROUP_K);
    }

    size_t base_bytes() const {
        return base_tiles.size() * sizeof(bs_bp2_tile16);
    }

    size_t res_bytes() const {
        return res_tiles.size() * sizeof(bs_bp2_tile16);
    }
};

struct bs_quant_stats {
    double base_nmse = 0.0;
    double full_nmse = 0.0;
    double base_cos  = 0.0;
    double full_cos  = 0.0;
};

// Quantize FP32 matrix W[M x K] into hierarchical 2-bit base + 2-bit residual using
// 2-stage alternating minimization (variable-grid BCQ). Optional diagonal Hessian h[K].
bs_quant_stats bs_quantize_bp2_2(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    int n_iter,
    bs_split_matrix & out);

// Joint Nested 4-Plane BCQ optimizing:
//   lambda * ||(W - W_base) H^{1/2}||^2 + (1 - lambda) * ||(W - (W_base + W_res)) H^{1/2}||^2
// via exact 16-code search and 4x4 Hessian-weighted normal equations per 128-weight group.
bs_quant_stats bs_quantize_bp2_2_joint(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    float lambda_base,
    int n_iter,
    bs_split_matrix & out);

// Evaluate Joint Nested 4-Plane BCQ at arbitrary group size G (e.g., 128, 64, 32) for ablation.
bs_quant_stats bs_eval_bp2_2_joint_group(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    int group_size,
    float lambda_base,
    int n_iter);

// Baseline: naive Q4_0 uniform quantization and naive drop-2-LSB truncation for ablation.
bs_quant_stats bs_eval_naive_q4_truncation(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h);

// Dequantize one tile (base only or base+res) to FP32 for correctness checks.
void bs_dequantize_split_matrix(
    const bs_split_matrix & mat,
    bool include_residual,
    float * out_W);

// Quantize FP32 matrix into K-quant sub-block BP2+2-K format (G=32, 2.50+2.50 = 5.00 bpw).
bs_quant_stats bs_quantize_bp2k_joint(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    float lambda_base,
    int n_iter,
    bs_split_matrix_k & out);

void bs_dequantize_split_matrix_k(
    const bs_split_matrix_k & mat,
    bool include_residual,
    float * out_W);

