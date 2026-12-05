#include "bitstream-quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {

// Solve 2-bit variable-grid BCQ for one 128-element group via multi-start alternating minimization.
void fit_bp2_group(
    const float * w,
    const float * h,
    int n_iter,
    float & out_a0,
    float & out_a1,
    uint8_t out_b0[BS_GROUP_K],
    uint8_t out_b1[BS_GROUP_K]) {

    double sum_hw = 0.0;
    double sum_h  = 0.0;
    double amax   = 0.0;
    for (int k = 0; k < BS_GROUP_K; ++k) {
        const double hk = h ? (double) h[k] : 1.0;
        const double aw = std::fabs((double) w[k]);
        sum_hw += hk * aw;
        sum_h  += hk;
        if (aw > amax) {
            amax = aw;
        }
    }

    const double mean_abs = (sum_h > 0.0) ? (sum_hw / sum_h) : 0.0;
    if (mean_abs < 1e-12) {
        out_a0 = 0.0f;
        out_a1 = 0.0f;
        std::memset(out_b0, 0, BS_GROUP_K);
        std::memset(out_b1, 0, BS_GROUP_K);
        return;
    }

    // Multi-start seeds: Gaussian-optimal, heavy-tail outlier-aware, and wide-range
    const double init_pairs[3][2] = {
        { mean_abs * 1.15, mean_abs * 0.45 },
        { amax * 0.55,     amax * 0.25     },
        { amax * 0.45,     mean_abs * 0.80 },
    };

    double best_obj = 1e300;
    double best_a0 = 0.0, best_a1 = 0.0;
    uint8_t cur_b0[BS_GROUP_K], cur_b1[BS_GROUP_K];

    for (int s = 0; s < 3; ++s) {
        double a0 = init_pairs[s][0];
        double a1 = init_pairs[s][1];

        for (int it = 0; it < n_iter; ++it) {
            const double lv[4] = {
                -a0 - a1,
                -a0 + a1,
                 a0 - a1,
                 a0 + a1,
            };

            double g00 = 0.0, g01 = 0.0, g11 = 0.0;
            double c0  = 0.0, c1  = 0.0;

            for (int k = 0; k < BS_GROUP_K; ++k) {
                const double wk = (double) w[k];
                int best = 0;
                double best_err = std::fabs(wk - lv[0]);
                for (int m = 1; m < 4; ++m) {
                    const double err = std::fabs(wk - lv[m]);
                    if (err < best_err) {
                        best_err = err;
                        best = m;
                    }
                }
                const uint8_t b0 = (uint8_t) ((best >> 1) & 1);
                const uint8_t b1 = (uint8_t) (best & 1);
                cur_b0[k] = b0;
                cur_b1[k] = b1;

                const double s0 = b0 ? 1.0 : -1.0;
                const double s1 = b1 ? 1.0 : -1.0;
                const double hk = h ? (double) h[k] : 1.0;

                g00 += hk;
                g11 += hk;
                g01 += hk * (s0 * s1);
                c0  += hk * s0 * wk;
                c1  += hk * s1 * wk;
            }

            const double det = g00 * g11 - g01 * g01;
            if (std::fabs(det) > 1e-12 * g00 * g11) {
                a0 = ( g11 * c0 - g01 * c1) / det;
                a1 = (-g01 * c0 + g00 * c1) / det;
            } else {
                a0 = (g00 > 0.0) ? (c0 / g00) : 0.0;
                a1 = 0.0;
            }

            if (a0 < 0.0) {
                a0 = -a0;
                for (int k = 0; k < BS_GROUP_K; ++k) {
                    cur_b0[k] ^= 1;
                }
            }
            if (a1 < 0.0) {
                a1 = -a1;
                for (int k = 0; k < BS_GROUP_K; ++k) {
                    cur_b1[k] ^= 1;
                }
            }
            if (a1 > a0) {
                std::swap(a0, a1);
                for (int k = 0; k < BS_GROUP_K; ++k) {
                    std::swap(cur_b0[k], cur_b1[k]);
                }
            }
        }

        double obj = 0.0;
        for (int k = 0; k < BS_GROUP_K; ++k) {
            const double hk = h ? (double) h[k] : 1.0;
            const double rec = a0 * (cur_b0[k] ? 1.0 : -1.0) + a1 * (cur_b1[k] ? 1.0 : -1.0);
            const double diff = (double) w[k] - rec;
            obj += hk * diff * diff;
        }
        if (obj < best_obj) {
            best_obj = obj;
            best_a0  = a0;
            best_a1  = a1;
            std::memcpy(out_b0, cur_b0, BS_GROUP_K);
            std::memcpy(out_b1, cur_b1, BS_GROUP_K);
        }
    }

    out_a0 = (float) best_a0;
    out_a1 = (float) best_a1;
}

// Solve 4x4 symmetric linear system A * x = b using Gaussian elimination with partial pivoting.
bool solve_4x4(double A[4][4], double b[4], double x[4]) {
    double M[4][5];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            M[i][j] = A[i][j];
        }
        M[i][4] = b[i];
    }

    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double max_v = std::fabs(M[col][col]);
        for (int row = col + 1; row < 4; ++row) {
            const double v = std::fabs(M[row][col]);
            if (v > max_v) {
                max_v = v;
                piv = row;
            }
        }
        if (max_v < 1e-14) {
            return false;
        }
        if (piv != col) {
            for (int j = col; j < 5; ++j) {
                std::swap(M[col][j], M[piv][j]);
            }
        }
        const double inv_piv = 1.0 / M[col][col];
        for (int row = col + 1; row < 4; ++row) {
            const double factor = M[row][col] * inv_piv;
            for (int j = col; j < 5; ++j) {
                M[row][j] -= factor * M[col][j];
            }
        }
    }

    for (int i = 3; i >= 0; --i) {
        double s = M[i][4];
        for (int j = i + 1; j < 4; ++j) {
            s -= M[i][j] * x[j];
        }
        x[i] = s / M[i][i];
    }
    return true;
}

// Joint Nested 4-Plane BCQ solver for one group of length G (up to 128).
// Minimizes lambda * ||(w - w_base)*sqrt(h)||^2 + (1-lambda) * ||(w - w_full)*sqrt(h)||^2.
void fit_bp4_joint_group(
    const float * w,
    const float * h,
    int G,
    double lambda,
    int n_iter,
    float out_a[4],
    uint8_t out_b[4][BS_GROUP_K]) {

    double sum_hw = 0.0;
    double sum_h  = 0.0;
    double amax   = 0.0;
    for (int k = 0; k < G; ++k) {
        const double hk = h ? (double) h[k] : 1.0;
        const double aw = std::fabs((double) w[k]);
        sum_hw += hk * aw;
        sum_h  += hk;
        if (aw > amax) {
            amax = aw;
        }
    }

    const double mean_abs = (sum_h > 0.0) ? (sum_hw / sum_h) : 0.0;
    if (mean_abs < 1e-12) {
        for (int p = 0; p < 4; ++p) {
            out_a[p] = 0.0f;
            std::memset(out_b[p], 0, (size_t) G);
        }
        return;
    }

    // Multi-start initializations: binary-power uniform, heavy-tail geometric, and wide outlier-aware
    const double seeds[4][4] = {
        { amax * 0.50,     amax * 0.25,     amax * 0.125,    amax * 0.0625   },
        { mean_abs * 1.15, mean_abs * 0.55, mean_abs * 0.26, mean_abs * 0.12 },
        { amax * 0.45,     amax * 0.20,     mean_abs * 0.35, mean_abs * 0.15 },
        { mean_abs * 1.40, amax * 0.28,     mean_abs * 0.30, mean_abs * 0.10 },
    };

    const double w_base_coeff = std::clamp(lambda, 0.0, 1.0);
    const double w_full_coeff = 1.0 - w_base_coeff;
    const double ridge = 1e-9 * sum_h;

    double best_obj = 1e300;
    double best_a[4] = {0.0, 0.0, 0.0, 0.0};
    uint8_t cur_b[4][BS_GROUP_K];

    for (int s = 0; s < 4; ++s) {
        double a[4] = { seeds[s][0], seeds[s][1], seeds[s][2], seeds[s][3] };

        for (int it = 0; it < n_iter; ++it) {
            // Precompute all 16 base & full levels
            double lv_base[16];
            double lv_full[16];
            for (int m = 0; m < 16; ++m) {
                const double s0 = ((m >> 3) & 1) ? 1.0 : -1.0;
                const double s1 = ((m >> 2) & 1) ? 1.0 : -1.0;
                const double s2 = ((m >> 1) & 1) ? 1.0 : -1.0;
                const double s3 = ((m >> 0) & 1) ? 1.0 : -1.0;
                lv_base[m] = a[0] * s0 + a[1] * s1;
                lv_full[m] = lv_base[m] + a[2] * s2 + a[3] * s3;
            }

            double A_mat[4][4] = {};
            double rhs[4] = {};

            for (int k = 0; k < G; ++k) {
                const double wk = (double) w[k];
                int best_m = 0;
                double best_cost = 1e300;
                for (int m = 0; m < 16; ++m) {
                    const double db = wk - lv_base[m];
                    const double df = wk - lv_full[m];
                    const double cost = w_base_coeff * (db * db) + w_full_coeff * (df * df);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_m = m;
                    }
                }

                const uint8_t b0 = (uint8_t) ((best_m >> 3) & 1);
                const uint8_t b1 = (uint8_t) ((best_m >> 2) & 1);
                const uint8_t b2 = (uint8_t) ((best_m >> 1) & 1);
                const uint8_t b3 = (uint8_t) ((best_m >> 0) & 1);
                cur_b[0][k] = b0;
                cur_b[1][k] = b1;
                cur_b[2][k] = b2;
                cur_b[3][k] = b3;

                const double sv[4] = {
                    b0 ? 1.0 : -1.0,
                    b1 ? 1.0 : -1.0,
                    b2 ? 1.0 : -1.0,
                    b3 ? 1.0 : -1.0,
                };
                const double hk = h ? (double) h[k] : 1.0;
                const double hk_full = hk * w_full_coeff;
                const double hk_base = hk * w_base_coeff;

                for (int i = 0; i < 4; ++i) {
                    rhs[i] += hk_full * sv[i] * wk;
                    for (int j = 0; j < 4; ++j) {
                        A_mat[i][j] += hk_full * sv[i] * sv[j];
                    }
                }
                for (int i = 0; i < 2; ++i) {
                    rhs[i] += hk_base * sv[i] * wk;
                    for (int j = 0; j < 2; ++j) {
                        A_mat[i][j] += hk_base * sv[i] * sv[j];
                    }
                }
            }

            for (int i = 0; i < 4; ++i) {
                A_mat[i][i] += ridge;
            }

            double new_a[4] = { a[0], a[1], a[2], a[3] };
            if (solve_4x4(A_mat, rhs, new_a)) {
                for (int i = 0; i < 4; ++i) {
                    a[i] = new_a[i];
                }
            }

            // Canonical sign flips so a[i] >= 0
            for (int p = 0; p < 4; ++p) {
                if (a[p] < 0.0) {
                    a[p] = -a[p];
                    for (int k = 0; k < G; ++k) {
                        cur_b[p][k] ^= 1;
                    }
                }
            }
            // Keep base ordered (a0 >= a1) and residual ordered (a2 >= a3)
            if (a[1] > a[0]) {
                std::swap(a[0], a[1]);
                for (int k = 0; k < G; ++k) {
                    std::swap(cur_b[0][k], cur_b[1][k]);
                }
            }
            if (a[3] > a[2]) {
                std::swap(a[2], a[3]);
                for (int k = 0; k < G; ++k) {
                    std::swap(cur_b[2][k], cur_b[3][k]);
                }
            }
        }

        // Evaluate exact objective using FP16-rounded scales
        double qa[4];
        for (int p = 0; p < 4; ++p) {
            qa[p] = (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) a[p]));
        }

        double obj = 0.0;
        for (int k = 0; k < G; ++k) {
            const double hk = h ? (double) h[k] : 1.0;
            const double wk = (double) w[k];
            const double wb = qa[0] * (cur_b[0][k] ? 1.0 : -1.0)
                            + qa[1] * (cur_b[1][k] ? 1.0 : -1.0);
            const double wf = wb
                            + qa[2] * (cur_b[2][k] ? 1.0 : -1.0)
                            + qa[3] * (cur_b[3][k] ? 1.0 : -1.0);
            obj += hk * (w_base_coeff * (wk - wb) * (wk - wb) + w_full_coeff * (wk - wf) * (wk - wf));
        }

        if (obj < best_obj) {
            best_obj = obj;
            for (int p = 0; p < 4; ++p) {
                best_a[p] = a[p];
                std::memcpy(out_b[p], cur_b[p], (size_t) G);
            }
        }
    }

    for (int p = 0; p < 4; ++p) {
        out_a[p] = (float) best_a[p];
    }
}

void pack_row_bits_into_tile(
    bs_bp2_tile16 & tile,
    int r,
    float a0,
    float a1,
    const uint8_t b0[BS_GROUP_K],
    const uint8_t b1[BS_GROUP_K]) {

    tile.d0[r] = ggml_fp32_to_fp16(a0);
    tile.d1[r] = ggml_fp32_to_fp16(a1);

    for (int jg = 0; jg < 16; ++jg) {
        const int col0 = jg * 8;
        const int col1 = col0 + 4;

        uint8_t nib0_p0 = (uint8_t) ((b0[col0 + 0] << 0) | (b0[col0 + 1] << 1) | (b0[col0 + 2] << 2) | (b0[col0 + 3] << 3));
        uint8_t nib1_p0 = (uint8_t) ((b0[col1 + 0] << 0) | (b0[col1 + 1] << 1) | (b0[col1 + 2] << 2) | (b0[col1 + 3] << 3));
        tile.qs[0][jg * BS_TILE_M + r] = (uint8_t) (nib0_p0 | (nib1_p0 << 4));

        uint8_t nib0_p1 = (uint8_t) ((b1[col0 + 0] << 0) | (b1[col0 + 1] << 1) | (b1[col0 + 2] << 2) | (b1[col0 + 3] << 3));
        uint8_t nib1_p1 = (uint8_t) ((b1[col1 + 0] << 0) | (b1[col1 + 1] << 1) | (b1[col1 + 2] << 2) | (b1[col1 + 3] << 3));
        tile.qs[1][jg * BS_TILE_M + r] = (uint8_t) (nib0_p1 | (nib1_p1 << 4));
    }
}

} // namespace

bs_quant_stats bs_quantize_bp2_2(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    int n_iter,
    bs_split_matrix & out) {

    out.M = M;
    out.K = K;
    const int n_tiles_m = M / BS_TILE_M;
    const int n_tiles_k = K / BS_GROUP_K;
    const size_t total_tiles = (size_t) n_tiles_m * (size_t) n_tiles_k;

    out.base_tiles.assign(total_tiles, bs_bp2_tile16{});
    out.res_tiles.assign(total_tiles, bs_bp2_tile16{});

    double err_base = 0.0, err_full = 0.0, norm_w = 0.0;
    double dot_base = 0.0, norm_base = 0.0;
    double dot_full = 0.0, norm_full = 0.0;

    uint8_t b0[BS_GROUP_K], b1[BS_GROUP_K];
    uint8_t b2[BS_GROUP_K], b3[BS_GROUP_K];
    float residual[BS_GROUP_K];

    for (int tm = 0; tm < n_tiles_m; ++tm) {
        for (int tk = 0; tk < n_tiles_k; ++tk) {
            const size_t tidx = (size_t) tm * (size_t) n_tiles_k + (size_t) tk;
            bs_bp2_tile16 & t_base = out.base_tiles[tidx];
            bs_bp2_tile16 & t_res  = out.res_tiles[tidx];
            const float * h_blk = diag_h ? (diag_h + tk * BS_GROUP_K) : nullptr;

            for (int r = 0; r < BS_TILE_M; ++r) {
                const int row = tm * BS_TILE_M + r;
                const float * w_blk = W + (size_t) row * (size_t) K + tk * BS_GROUP_K;

                // Stage 1: fit 2-bit base planes (RAM)
                float a0 = 0.0f, a1 = 0.0f;
                fit_bp2_group(w_blk, h_blk, n_iter, a0, a1, b0, b1);
                pack_row_bits_into_tile(t_base, r, a0, a1, b0, b1);

                // Compute residual using FP16-rounded base scales
                const float qa0 = ggml_fp16_to_fp32(t_base.d0[r]);
                const float qa1 = ggml_fp16_to_fp32(t_base.d1[r]);
                for (int k = 0; k < BS_GROUP_K; ++k) {
                    const float wb = qa0 * (b0[k] ? 1.0f : -1.0f) + qa1 * (b1[k] ? 1.0f : -1.0f);
                    residual[k] = w_blk[k] - wb;
                }

                // Stage 2: fit 2-bit residual planes (SSD)
                float a2 = 0.0f, a3 = 0.0f;
                fit_bp2_group(residual, h_blk, n_iter, a2, a3, b2, b3);
                pack_row_bits_into_tile(t_res, r, a2, a3, b2, b3);

                const float qa2 = ggml_fp16_to_fp32(t_res.d0[r]);
                const float qa3 = ggml_fp16_to_fp32(t_res.d1[r]);

                for (int k = 0; k < BS_GROUP_K; ++k) {
                    const double hk = h_blk ? (double) h_blk[k] : 1.0;
                    const double wk = (double) w_blk[k];
                    const double wb = (double) (qa0 * (b0[k] ? 1.0f : -1.0f) + qa1 * (b1[k] ? 1.0f : -1.0f));
                    const double wf = wb + (double) (qa2 * (b2[k] ? 1.0f : -1.0f) + qa3 * (b3[k] ? 1.0f : -1.0f));

                    err_base  += hk * (wk - wb) * (wk - wb);
                    err_full  += hk * (wk - wf) * (wk - wf);
                    norm_w    += hk * wk * wk;
                    dot_base  += hk * wk * wb;
                    norm_base += hk * wb * wb;
                    dot_full  += hk * wk * wf;
                    norm_full += hk * wf * wf;
                }
            }
        }
    }

    bs_quant_stats st{};
    st.base_nmse = (norm_w > 0.0) ? (err_base / norm_w) : 0.0;
    st.full_nmse = (norm_w > 0.0) ? (err_full / norm_w) : 0.0;
    st.base_cos  = (norm_w > 0.0 && norm_base > 0.0) ? (dot_base / std::sqrt(norm_w * norm_base)) : 0.0;
    st.full_cos  = (norm_w > 0.0 && norm_full > 0.0) ? (dot_full / std::sqrt(norm_w * norm_full)) : 0.0;
    return st;
}

bs_quant_stats bs_quantize_bp2_2_joint(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    float lambda_base,
    int n_iter,
    bs_split_matrix & out) {

    out.M = M;
    out.K = K;
    const int n_tiles_m = M / BS_TILE_M;
    const int n_tiles_k = K / BS_GROUP_K;
    const size_t total_tiles = (size_t) n_tiles_m * (size_t) n_tiles_k;

    out.base_tiles.assign(total_tiles, bs_bp2_tile16{});
    out.res_tiles.assign(total_tiles, bs_bp2_tile16{});

    double err_base = 0.0, err_full = 0.0, norm_w = 0.0;
    double dot_base = 0.0, norm_base = 0.0;
    double dot_full = 0.0, norm_full = 0.0;

    float a[4];
    uint8_t b[4][BS_GROUP_K];

    for (int tm = 0; tm < n_tiles_m; ++tm) {
        for (int tk = 0; tk < n_tiles_k; ++tk) {
            const size_t tidx = (size_t) tm * (size_t) n_tiles_k + (size_t) tk;
            bs_bp2_tile16 & t_base = out.base_tiles[tidx];
            bs_bp2_tile16 & t_res  = out.res_tiles[tidx];
            const float * h_blk = diag_h ? (diag_h + tk * BS_GROUP_K) : nullptr;

            for (int r = 0; r < BS_TILE_M; ++r) {
                const int row = tm * BS_TILE_M + r;
                const float * w_blk = W + (size_t) row * (size_t) K + tk * BS_GROUP_K;

                fit_bp4_joint_group(w_blk, h_blk, BS_GROUP_K, (double) lambda_base, n_iter, a, b);
                pack_row_bits_into_tile(t_base, r, a[0], a[1], b[0], b[1]);
                pack_row_bits_into_tile(t_res,  r, a[2], a[3], b[2], b[3]);

                const float qa0 = ggml_fp16_to_fp32(t_base.d0[r]);
                const float qa1 = ggml_fp16_to_fp32(t_base.d1[r]);
                const float qa2 = ggml_fp16_to_fp32(t_res.d0[r]);
                const float qa3 = ggml_fp16_to_fp32(t_res.d1[r]);

                for (int k = 0; k < BS_GROUP_K; ++k) {
                    const double hk = h_blk ? (double) h_blk[k] : 1.0;
                    const double wk = (double) w_blk[k];
                    const double wb = (double) (qa0 * (b[0][k] ? 1.0f : -1.0f) + qa1 * (b[1][k] ? 1.0f : -1.0f));
                    const double wf = wb + (double) (qa2 * (b[2][k] ? 1.0f : -1.0f) + qa3 * (b[3][k] ? 1.0f : -1.0f));

                    err_base  += hk * (wk - wb) * (wk - wb);
                    err_full  += hk * (wk - wf) * (wk - wf);
                    norm_w    += hk * wk * wk;
                    dot_base  += hk * wk * wb;
                    norm_base += hk * wb * wb;
                    dot_full  += hk * wk * wf;
                    norm_full += hk * wf * wf;
                }
            }
        }
    }

    bs_quant_stats st{};
    st.base_nmse = (norm_w > 0.0) ? (err_base / norm_w) : 0.0;
    st.full_nmse = (norm_w > 0.0) ? (err_full / norm_w) : 0.0;
    st.base_cos  = (norm_w > 0.0 && norm_base > 0.0) ? (dot_base / std::sqrt(norm_w * norm_base)) : 0.0;
    st.full_cos  = (norm_w > 0.0 && norm_full > 0.0) ? (dot_full / std::sqrt(norm_w * norm_full)) : 0.0;
    return st;
}

bs_quant_stats bs_eval_bp2_2_joint_group(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    int group_size,
    float lambda_base,
    int n_iter) {

    const int G = std::min(BS_GROUP_K, std::max(16, group_size));
    double err_base = 0.0, err_full = 0.0, norm_w = 0.0;
    double dot_base = 0.0, norm_base = 0.0;
    double dot_full = 0.0, norm_full = 0.0;

    float a[4];
    uint8_t b[4][BS_GROUP_K];

    for (int row = 0; row < M; ++row) {
        const float * w_row = W + (size_t) row * (size_t) K;
        for (int off = 0; off < K; off += G) {
            const float * w_blk = w_row + off;
            const float * h_blk = diag_h ? (diag_h + off) : nullptr;
            fit_bp4_joint_group(w_blk, h_blk, G, (double) lambda_base, n_iter, a, b);

            const float qa0 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(a[0]));
            const float qa1 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(a[1]));
            const float qa2 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(a[2]));
            const float qa3 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(a[3]));

            for (int k = 0; k < G; ++k) {
                const double hk = h_blk ? (double) h_blk[k] : 1.0;
                const double wk = (double) w_blk[k];
                const double wb = (double) (qa0 * (b[0][k] ? 1.0f : -1.0f) + qa1 * (b[1][k] ? 1.0f : -1.0f));
                const double wf = wb + (double) (qa2 * (b[2][k] ? 1.0f : -1.0f) + qa3 * (b[3][k] ? 1.0f : -1.0f));

                err_base  += hk * (wk - wb) * (wk - wb);
                err_full  += hk * (wk - wf) * (wk - wf);
                norm_w    += hk * wk * wk;
                dot_base  += hk * wk * wb;
                norm_base += hk * wb * wb;
                dot_full  += hk * wk * wf;
                norm_full += hk * wf * wf;
            }
        }
    }

    bs_quant_stats st{};
    st.base_nmse = (norm_w > 0.0) ? (err_base / norm_w) : 0.0;
    st.full_nmse = (norm_w > 0.0) ? (err_full / norm_w) : 0.0;
    st.base_cos  = (norm_w > 0.0 && norm_base > 0.0) ? (dot_base / std::sqrt(norm_w * norm_base)) : 0.0;
    st.full_cos  = (norm_w > 0.0 && norm_full > 0.0) ? (dot_full / std::sqrt(norm_w * norm_full)) : 0.0;
    return st;
}

bs_quant_stats bs_eval_naive_q4_truncation(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h) {

    constexpr int qk = 32; // Q4_0 block size
    double err_base = 0.0, err_full = 0.0, norm_w = 0.0;
    double dot_base = 0.0, norm_base = 0.0;
    double dot_full = 0.0, norm_full = 0.0;

    for (int row = 0; row < M; ++row) {
        const float * w_row = W + (size_t) row * (size_t) K;
        for (int b = 0; b < K; b += qk) {
            float amax = 0.0f;
            float maxv = 0.0f;
            for (int k = 0; k < qk; ++k) {
                const float v = w_row[b + k];
                if (std::fabs(v) > amax) {
                    amax = std::fabs(v);
                    maxv = v;
                }
            }
            const float d  = maxv / -8.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

            for (int k = 0; k < qk; ++k) {
                const double hk = diag_h ? (double) diag_h[b + k] : 1.0;
                const double wk = (double) w_row[b + k];

                // Q4_0 unsigned 4-bit code in [0..15]
                int q4 = (int) std::floor(w_row[b + k] * id + 8.5f);
                q4 = std::min(15, std::max(0, q4));
                const double wf = (double) ((q4 - 8) * d);

                // Naive MSB-2 truncation: keep top 2 bits, center at mid-bin (+1.5)
                const int q2_msb = (q4 >> 2) & 3;
                const double wb = (double) (((q2_msb * 4 + 1.5f) - 8.0f) * d);

                err_base  += hk * (wk - wb) * (wk - wb);
                err_full  += hk * (wk - wf) * (wk - wf);
                norm_w    += hk * wk * wk;
                dot_base  += hk * wk * wb;
                norm_base += hk * wb * wb;
                dot_full  += hk * wk * wf;
                norm_full += hk * wf * wf;
            }
        }
    }

    bs_quant_stats st{};
    st.base_nmse = (norm_w > 0.0) ? (err_base / norm_w) : 0.0;
    st.full_nmse = (norm_w > 0.0) ? (err_full / norm_w) : 0.0;
    st.base_cos  = (norm_w > 0.0 && norm_base > 0.0) ? (dot_base / std::sqrt(norm_w * norm_base)) : 0.0;
    st.full_cos  = (norm_w > 0.0 && norm_full > 0.0) ? (dot_full / std::sqrt(norm_w * norm_full)) : 0.0;
    return st;
}

void bs_dequantize_split_matrix(
    const bs_split_matrix & mat,
    bool include_residual,
    float * out_W) {

    const int n_tiles_m = mat.M / BS_TILE_M;
    const int n_tiles_k = mat.K / BS_GROUP_K;

    for (int tm = 0; tm < n_tiles_m; ++tm) {
        for (int tk = 0; tk < n_tiles_k; ++tk) {
            const size_t tidx = (size_t) tm * (size_t) n_tiles_k + (size_t) tk;
            const bs_bp2_tile16 & tb = mat.base_tiles[tidx];
            const bs_bp2_tile16 & tr = mat.res_tiles[tidx];

            for (int r = 0; r < BS_TILE_M; ++r) {
                const int row = tm * BS_TILE_M + r;
                float * dst = out_W + (size_t) row * (size_t) mat.K + tk * BS_GROUP_K;

                const float d0 = ggml_fp16_to_fp32(tb.d0[r]);
                const float d1 = ggml_fp16_to_fp32(tb.d1[r]);
                const float d2 = include_residual ? ggml_fp16_to_fp32(tr.d0[r]) : 0.0f;
                const float d3 = include_residual ? ggml_fp16_to_fp32(tr.d1[r]) : 0.0f;

                for (int jg = 0; jg < 16; ++jg) {
                    const uint8_t b0_byte = tb.qs[0][jg * BS_TILE_M + r];
                    const uint8_t b1_byte = tb.qs[1][jg * BS_TILE_M + r];
                    const uint8_t b2_byte = include_residual ? tr.qs[0][jg * BS_TILE_M + r] : 0;
                    const uint8_t b3_byte = include_residual ? tr.qs[1][jg * BS_TILE_M + r] : 0;

                    for (int sub = 0; sub < 2; ++sub) {
                        const int shift = sub * 4;
                        const uint8_t n0 = (b0_byte >> shift) & 0x0F;
                        const uint8_t n1 = (b1_byte >> shift) & 0x0F;
                        const uint8_t n2 = (b2_byte >> shift) & 0x0F;
                        const uint8_t n3 = (b3_byte >> shift) & 0x0F;

                        for (int bit = 0; bit < 4; ++bit) {
                            float val = d0 * (((n0 >> bit) & 1) ? 1.0f : -1.0f)
                                      + d1 * (((n1 >> bit) & 1) ? 1.0f : -1.0f);
                            if (include_residual) {
                                val += d2 * (((n2 >> bit) & 1) ? 1.0f : -1.0f)
                                     + d3 * (((n3 >> bit) & 1) ? 1.0f : -1.0f);
                            }
                            dst[jg * 8 + sub * 4 + bit] = val;
                        }
                    }
                }
            }
        }
    }
}

bs_quant_stats bs_quantize_bp2k_joint(
    const float * W,
    int32_t M,
    int32_t K,
    const float * diag_h,
    float lambda_base,
    int n_iter,
    bs_split_matrix_k & out) {

    constexpr int SUB_G = 32; // 4 sub-blocks of 32 weights per 128-weight super-block
    out.M = M;
    out.K = K;
    const int n_tiles_m = M / BS_TILE_M;
    const int n_tiles_k = K / BS_GROUP_K;
    const size_t total_tiles = (size_t) n_tiles_m * (size_t) n_tiles_k;

    out.base_tiles.assign(total_tiles, bs_bp2k_tile16{});
    out.res_tiles.assign(total_tiles, bs_bp2k_tile16{});

    struct th_acc {
        double err_base = 0.0, err_full = 0.0, norm_w = 0.0;
        double dot_base = 0.0, norm_base = 0.0;
        double dot_full = 0.0, norm_full = 0.0;
    };

    const int n_threads = std::max(1, std::min(4, n_tiles_m));
    std::vector<th_acc> accs((size_t) n_threads);

    auto worker = [&](int tid) {
        const int chunk = (n_tiles_m + n_threads - 1) / n_threads;
        const int tm0   = tid * chunk;
        const int tm1   = std::min(n_tiles_m, tm0 + chunk);
        if (tm0 >= tm1) {
            return;
        }
        th_acc & a = accs[(size_t) tid];
        float a_sub[4][4];
        uint8_t b_full[4][BS_GROUP_K];
        uint8_t b_sub[4][BS_GROUP_K];

        for (int tm = tm0; tm < tm1; ++tm) {
            for (int tk = 0; tk < n_tiles_k; ++tk) {
                const size_t tidx = (size_t) tm * (size_t) n_tiles_k + (size_t) tk;
                bs_bp2k_tile16 & tb = out.base_tiles[tidx];
                bs_bp2k_tile16 & tr = out.res_tiles[tidx];

                for (int r = 0; r < BS_TILE_M; ++r) {
                    const int row = tm * BS_TILE_M + r;
                    const float * w_blk = W + (size_t) row * (size_t) K + tk * BS_GROUP_K;
                    const float * h_blk = diag_h ? (diag_h + tk * BS_GROUP_K) : nullptr;

                    float max_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int sb = 0; sb < 4; ++sb) {
                        fit_bp4_joint_group(w_blk + sb * SUB_G, h_blk ? (h_blk + sb * SUB_G) : nullptr,
                                            SUB_G, (double) lambda_base, n_iter, a_sub[sb], b_sub);
                        for (int p = 0; p < 4; ++p) {
                            if (a_sub[sb][p] > max_a[p]) {
                                max_a[p] = a_sub[sb][p];
                            }
                            std::memcpy(&b_full[p][sb * SUB_G], b_sub[p], SUB_G);
                        }
                    }

                    tb.d0[r] = ggml_fp32_to_fp16(max_a[0] / 15.0f);
                    tb.d1[r] = ggml_fp32_to_fp16(max_a[1] / 15.0f);
                    tr.d0[r] = ggml_fp32_to_fp16(max_a[2] / 15.0f);
                    tr.d1[r] = ggml_fp32_to_fp16(max_a[3] / 15.0f);

                    const float qd[4] = {
                        ggml_fp16_to_fp32(tb.d0[r]),
                        ggml_fp16_to_fp32(tb.d1[r]),
                        ggml_fp16_to_fp32(tr.d0[r]),
                        ggml_fp16_to_fp32(tr.d1[r]),
                    };

                    uint8_t qsc[4][4];
                    for (int p = 0; p < 4; ++p) {
                        for (int sb = 0; sb < 4; ++sb) {
                            int s = (qd[p] > 1e-12f) ? (int) std::lrintf(a_sub[sb][p] / qd[p]) : 0;
                            qsc[p][sb] = (uint8_t) std::min(15, std::max(0, s));
                        }
                    }

                    tb.sc[0][0][r] = (uint8_t) (qsc[0][0] | (qsc[0][1] << 4));
                    tb.sc[0][1][r] = (uint8_t) (qsc[0][2] | (qsc[0][3] << 4));
                    tb.sc[1][0][r] = (uint8_t) (qsc[1][0] | (qsc[1][1] << 4));
                    tb.sc[1][1][r] = (uint8_t) (qsc[1][2] | (qsc[1][3] << 4));

                    tr.sc[0][0][r] = (uint8_t) (qsc[2][0] | (qsc[2][1] << 4));
                    tr.sc[0][1][r] = (uint8_t) (qsc[2][2] | (qsc[2][3] << 4));
                    tr.sc[1][0][r] = (uint8_t) (qsc[3][0] | (qsc[3][1] << 4));
                    tr.sc[1][1][r] = (uint8_t) (qsc[3][2] | (qsc[3][3] << 4));

                    for (int jg = 0; jg < 16; ++jg) {
                        const int col0 = jg * 8;
                        const int col1 = col0 + 4;
                        auto pack_pair = [&](const uint8_t * bp) -> uint8_t {
                            uint8_t n0 = (uint8_t) ((bp[col0 + 0] << 0) | (bp[col0 + 1] << 1) | (bp[col0 + 2] << 2) | (bp[col0 + 3] << 3));
                            uint8_t n1 = (uint8_t) ((bp[col1 + 0] << 0) | (bp[col1 + 1] << 1) | (bp[col1 + 2] << 2) | (bp[col1 + 3] << 3));
                            return (uint8_t) (n0 | (n1 << 4));
                        };
                        tb.qs[0][jg * BS_TILE_M + r] = pack_pair(b_full[0]);
                        tb.qs[1][jg * BS_TILE_M + r] = pack_pair(b_full[1]);
                        tr.qs[0][jg * BS_TILE_M + r] = pack_pair(b_full[2]);
                        tr.qs[1][jg * BS_TILE_M + r] = pack_pair(b_full[3]);
                    }

                    for (int sb = 0; sb < 4; ++sb) {
                        const double s0 = (double) qd[0] * (double) qsc[0][sb];
                        const double s1 = (double) qd[1] * (double) qsc[1][sb];
                        const double s2 = (double) qd[2] * (double) qsc[2][sb];
                        const double s3 = (double) qd[3] * (double) qsc[3][sb];
                        for (int i = 0; i < SUB_G; ++i) {
                            const int k = sb * SUB_G + i;
                            const double hk = h_blk ? (double) h_blk[k] : 1.0;
                            const double wk = (double) w_blk[k];
                            const double wb = s0 * (b_full[0][k] ? 1.0 : -1.0)
                                            + s1 * (b_full[1][k] ? 1.0 : -1.0);
                            const double wf = wb
                                            + s2 * (b_full[2][k] ? 1.0 : -1.0)
                                            + s3 * (b_full[3][k] ? 1.0 : -1.0);
                            a.err_base  += hk * (wk - wb) * (wk - wb);
                            a.err_full  += hk * (wk - wf) * (wk - wf);
                            a.norm_w    += hk * wk * wk;
                            a.dot_base  += hk * wk * wb;
                            a.norm_base += hk * wb * wb;
                            a.dot_full  += hk * wk * wf;
                            a.norm_full += hk * wf * wf;
                        }
                    }
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        ths.reserve((size_t) (n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            ths.emplace_back(worker, t);
        }
        worker(0);
        for (auto & th : ths) {
            th.join();
        }
    }

    double err_base = 0.0, err_full = 0.0, norm_w = 0.0;
    double dot_base = 0.0, norm_base = 0.0;
    double dot_full = 0.0, norm_full = 0.0;
    for (const auto & a : accs) {
        err_base  += a.err_base;
        err_full  += a.err_full;
        norm_w    += a.norm_w;
        dot_base  += a.dot_base;
        norm_base += a.norm_base;
        dot_full  += a.dot_full;
        norm_full += a.norm_full;
    }

    bs_quant_stats st{};
    st.base_nmse = (norm_w > 0.0) ? (err_base / norm_w) : 0.0;
    st.full_nmse = (norm_w > 0.0) ? (err_full / norm_w) : 0.0;
    st.base_cos  = (norm_w > 0.0 && norm_base > 0.0) ? (dot_base / std::sqrt(norm_w * norm_base)) : 0.0;
    st.full_cos  = (norm_w > 0.0 && norm_full > 0.0) ? (dot_full / std::sqrt(norm_w * norm_full)) : 0.0;
    return st;
}

void bs_dequantize_split_matrix_k(
    const bs_split_matrix_k & mat,
    bool include_residual,
    float * out_W) {

    const int n_tiles_m = mat.M / BS_TILE_M;
    const int n_tiles_k = mat.K / BS_GROUP_K;

    for (int tm = 0; tm < n_tiles_m; ++tm) {
        for (int tk = 0; tk < n_tiles_k; ++tk) {
            const size_t tidx = (size_t) tm * (size_t) n_tiles_k + (size_t) tk;
            const bs_bp2k_tile16 & tb = mat.base_tiles[tidx];
            const bs_bp2k_tile16 & tr = mat.res_tiles[tidx];

            for (int r = 0; r < BS_TILE_M; ++r) {
                const int row = tm * BS_TILE_M + r;
                float * dst = out_W + (size_t) row * (size_t) mat.K + tk * BS_GROUP_K;

                const float d0 = ggml_fp16_to_fp32(tb.d0[r]);
                const float d1 = ggml_fp16_to_fp32(tb.d1[r]);
                const float d2 = include_residual ? ggml_fp16_to_fp32(tr.d0[r]) : 0.0f;
                const float d3 = include_residual ? ggml_fp16_to_fp32(tr.d1[r]) : 0.0f;

                for (int sb = 0; sb < 4; ++sb) {
                    const int shift_sc = (sb & 1) * 4;
                    const float s0 = d0 * (float) ((tb.sc[0][sb >> 1][r] >> shift_sc) & 0x0F);
                    const float s1 = d1 * (float) ((tb.sc[1][sb >> 1][r] >> shift_sc) & 0x0F);
                    const float s2 = include_residual ? d2 * (float) ((tr.sc[0][sb >> 1][r] >> shift_sc) & 0x0F) : 0.0f;
                    const float s3 = include_residual ? d3 * (float) ((tr.sc[1][sb >> 1][r] >> shift_sc) & 0x0F) : 0.0f;

                    for (int jg_rel = 0; jg_rel < 4; ++jg_rel) {
                        const int jg = sb * 4 + jg_rel;
                        const uint8_t b0_byte = tb.qs[0][jg * BS_TILE_M + r];
                        const uint8_t b1_byte = tb.qs[1][jg * BS_TILE_M + r];
                        const uint8_t b2_byte = include_residual ? tr.qs[0][jg * BS_TILE_M + r] : 0;
                        const uint8_t b3_byte = include_residual ? tr.qs[1][jg * BS_TILE_M + r] : 0;

                        for (int sub = 0; sub < 2; ++sub) {
                            const int shift = sub * 4;
                            const uint8_t n0 = (b0_byte >> shift) & 0x0F;
                            const uint8_t n1 = (b1_byte >> shift) & 0x0F;
                            const uint8_t n2 = (b2_byte >> shift) & 0x0F;
                            const uint8_t n3 = (b3_byte >> shift) & 0x0F;

                            for (int bit = 0; bit < 4; ++bit) {
                                float val = s0 * (((n0 >> bit) & 1) ? 1.0f : -1.0f)
                                          + s1 * (((n1 >> bit) & 1) ? 1.0f : -1.0f);
                                if (include_residual) {
                                    val += s2 * (((n2 >> bit) & 1) ? 1.0f : -1.0f)
                                         + s3 * (((n3 >> bit) & 1) ? 1.0f : -1.0f);
                                }
                                dst[jg * 8 + sub * 4 + bit] = val;
                            }
                        }
                    }
                }
            }
        }
    }
}

