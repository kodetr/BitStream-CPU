#pragma once

#include "bitstream-quant.h"

#include <cstdint>
#include <vector>

// Precomputed INT8 activation LUT for one batch of N tokens and K input features.
// Built once per activation batch and reused for both RAM base planes and SSD residual planes.
struct bs_act_lut {
    int32_t N = 0; // batch size (1 for draft, d+1 for verify)
    int32_t K = 0; // multiple of 128
    // Layout: [token n][k_block tk][sub_group 0..31][entry 0..15]
    std::vector<int8_t> table;
    // Scale per (token n, k_block tk)
    std::vector<float> scales;

    void resize(int32_t n_tokens, int32_t k_dim) {
        N = n_tokens;
        K = k_dim;
        const size_t n_blocks = (size_t) N * (size_t) (K / BS_GROUP_K);
        table.resize(n_blocks * 32u * BS_LUT_SIZE);
        scales.resize(n_blocks);
    }
};

// Build shared INT8 activation LUT (mirror-symmetric g=4) for A[N x K].
void bs_build_act_lut_g4(const float * A, int32_t N, int32_t K, bs_act_lut & out_lut);

// Compute Y[N x M] = A[N x K] * W_bp2^T using prebuilt shared activation LUT.
// When accumulate == false, overwrites Y; when accumulate == true, adds into Y
// (used to fold SSD residual planes onto RAM base output without rebuilding LUT).
void bs_gemm_bp2_lut(
    const bs_act_lut & lut,
    const bs_bp2_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int n_threads);

// K-quant sub-block (G=32, 2.50 bpw) Shared-LUT GEMM reusing the exact same bs_act_lut.
void bs_gemm_bp2k_lut(
    const bs_act_lut & lut,
    const bs_bp2k_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int n_threads);

