#include "bitstream-lut.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

void bs_build_act_lut_g4(const float * A, int32_t N, int32_t K, bs_act_lut & out_lut) {
    out_lut.resize(N, K);
    const int n_kb = K / BS_GROUP_K;

    for (int n = 0; n < N; ++n) {
        const float * a_row = A + (size_t) n * (size_t) K;
        for (int tk = 0; tk < n_kb; ++tk) {
            const float * a_blk = a_row + tk * BS_GROUP_K;

            float max_sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float s = std::fabs(a_blk[4 * j + 0])
                              + std::fabs(a_blk[4 * j + 1])
                              + std::fabs(a_blk[4 * j + 2])
                              + std::fabs(a_blk[4 * j + 3]);
                if (s > max_sum) {
                    max_sum = s;
                }
            }

            const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
            const float scale = (max_sum > 0.0f) ? (max_sum / 127.0f) : 0.0f;
            const float inv_s = (max_sum > 0.0f) ? (127.0f / max_sum) : 0.0f;
            out_lut.scales[blk_idx] = scale;

            int8_t * dst_blk = out_lut.table.data() + blk_idx * 32u * BS_LUT_SIZE;

            for (int j = 0; j < 32; ++j) {
                const float v0 = a_blk[4 * j + 0] * inv_s;
                const float v1 = a_blk[4 * j + 1] * inv_s;
                const float v2 = a_blk[4 * j + 2] * inv_s;
                const float v3 = a_blk[4 * j + 3] * inv_s;

                int8_t * dst = dst_blk + j * BS_LUT_SIZE;

                // Mirror consolidation: compute entries 0..7, negate for 15..8
                const float p0 = -v0 - v1 - v2 - v3;
                const float p1 =  v0 - v1 - v2 - v3;
                const float p2 = -v0 + v1 - v2 - v3;
                const float p3 =  v0 + v1 - v2 - v3;
                const float p4 = -v0 - v1 + v2 - v3;
                const float p5 =  v0 - v1 + v2 - v3;
                const float p6 = -v0 + v1 + v2 - v3;
                const float p7 =  v0 + v1 + v2 - v3;

                auto clamp_i8 = [](float x) -> int8_t {
                    int iv = (int) std::lrintf(x);
                    if (iv > 127)  iv = 127;
                    if (iv < -127) iv = -127;
                    return (int8_t) iv;
                };

                const int8_t q0 = clamp_i8(p0);
                const int8_t q1 = clamp_i8(p1);
                const int8_t q2 = clamp_i8(p2);
                const int8_t q3 = clamp_i8(p3);
                const int8_t q4 = clamp_i8(p4);
                const int8_t q5 = clamp_i8(p5);
                const int8_t q6 = clamp_i8(p6);
                const int8_t q7 = clamp_i8(p7);

                dst[0]  = q0;  dst[15] = (int8_t) (-q0);
                dst[1]  = q1;  dst[14] = (int8_t) (-q1);
                dst[2]  = q2;  dst[13] = (int8_t) (-q2);
                dst[3]  = q3;  dst[12] = (int8_t) (-q3);
                dst[4]  = q4;  dst[11] = (int8_t) (-q4);
                dst[5]  = q5;  dst[10] = (int8_t) (-q5);
                dst[6]  = q6;  dst[9]  = (int8_t) (-q6);
                dst[7]  = q7;  dst[8]  = (int8_t) (-q7);
            }
        }
    }
}

namespace {

#if defined(__ARM_NEON)

inline void fp16x16_to_f32x4(const ggml_fp16_t * src, float32x4_t out[4]) {
    const float16x8_t h0 = vld1q_f16(reinterpret_cast<const __fp16 *>(src));
    const float16x8_t h1 = vld1q_f16(reinterpret_cast<const __fp16 *>(src + 8));
    out[0] = vcvt_f32_f16(vget_low_f16(h0));
    out[1] = vcvt_f32_f16(vget_high_f16(h0));
    out[2] = vcvt_f32_f16(vget_low_f16(h1));
    out[3] = vcvt_f32_f16(vget_high_f16(h1));
}

inline void accum_s16x16_scaled(
    int16x8_t acc_lo,
    int16x8_t acc_hi,
    const float32x4_t d[4],
    float s_act,
    float32x4_t y[4]) {

    const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(acc_lo)));
    const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(acc_lo)));
    const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(acc_hi)));
    const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(acc_hi)));

    const float32x4_t sv = vdupq_n_f32(s_act);
    y[0] = vfmaq_f32(y[0], f0, vmulq_f32(d[0], sv));
    y[1] = vfmaq_f32(y[1], f1, vmulq_f32(d[1], sv));
    y[2] = vfmaq_f32(y[2], f2, vmulq_f32(d[2], sv));
    y[3] = vfmaq_f32(y[3], f3, vmulq_f32(d[3], sv));
}

// Compute a range of 16-row tiles [tm_begin, tm_end) for all N tokens,
// reading each weight tile once across all N tokens to amortize weight bandwidth.
void gemm_bp2_lut_worker_neon(
    const bs_act_lut & lut,
    const bs_bp2_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int tm_begin,
    int tm_end) {

    const int N    = lut.N;
    const int n_kb = K / BS_GROUP_K;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

    constexpr int MAX_STACK_N = 16;
    float32x4_t y_buf[MAX_STACK_N][4];
    std::vector<float32x4_t> y_heap;
    if (N > MAX_STACK_N) {
        y_heap.resize((size_t) N * 4u);
    }
    auto y_ptr = [&](int n) -> float32x4_t * {
        return (N <= MAX_STACK_N) ? y_buf[n] : (y_heap.data() + (size_t) n * 4u);
    };

    for (int tm = tm_begin; tm < tm_end; ++tm) {
        const int row0 = tm * BS_TILE_M;
        for (int n = 0; n < N; ++n) {
            float32x4_t * yn = y_ptr(n);
            if (accumulate) {
                const float * src = Y + (size_t) n * (size_t) M + row0;
                yn[0] = vld1q_f32(src + 0);
                yn[1] = vld1q_f32(src + 4);
                yn[2] = vld1q_f32(src + 8);
                yn[3] = vld1q_f32(src + 12);
            } else {
                yn[0] = vdupq_n_f32(0.0f);
                yn[1] = vdupq_n_f32(0.0f);
                yn[2] = vdupq_n_f32(0.0f);
                yn[3] = vdupq_n_f32(0.0f);
            }
        }

        const bs_bp2_tile16 * row_tiles = tiles + (size_t) tm * (size_t) n_kb;

        for (int tk = 0; tk < n_kb; ++tk) {
            const bs_bp2_tile16 & tile = row_tiles[tk];

            float32x4_t d0[4], d1[4];
            fp16x16_to_f32x4(tile.d0, d0);
            fp16x16_to_f32x4(tile.d1, d1);

            if (N == 1) {
                // Fast single-token decode path (draft phase)
                const size_t blk_idx = (size_t) tk;
                const int8_t * lut_blk = lut.table.data() + blk_idx * 32u * BS_LUT_SIZE;
                const float s_act = lut.scales[blk_idx];

                int16x8_t a0_lo = vdupq_n_s16(0), a0_hi = vdupq_n_s16(0);
                int16x8_t a1_lo = vdupq_n_s16(0), a1_hi = vdupq_n_s16(0);

                const uint8_t * q0 = tile.qs[0];
                const uint8_t * q1 = tile.qs[1];

                for (int jg = 0; jg < 16; ++jg) {
                    const int8x16_t l0 = vld1q_s8(lut_blk + (2 * jg)     * 16);
                    const int8x16_t l1 = vld1q_s8(lut_blk + (2 * jg + 1) * 16);

                    const uint8x16_t p0 = vld1q_u8(q0 + jg * 16);
                    const int8x16_t r00 = vqtbl1q_s8(l0, vandq_u8(p0, mask_lo));
                    const int8x16_t r01 = vqtbl1q_s8(l1, vshrq_n_u8(p0, 4));
                    a0_lo = vaddw_s8(a0_lo, vget_low_s8(r00));
                    a0_hi = vaddw_s8(a0_hi, vget_high_s8(r00));
                    a0_lo = vaddw_s8(a0_lo, vget_low_s8(r01));
                    a0_hi = vaddw_s8(a0_hi, vget_high_s8(r01));

                    const uint8x16_t p1 = vld1q_u8(q1 + jg * 16);
                    const int8x16_t r10 = vqtbl1q_s8(l0, vandq_u8(p1, mask_lo));
                    const int8x16_t r11 = vqtbl1q_s8(l1, vshrq_n_u8(p1, 4));
                    a1_lo = vaddw_s8(a1_lo, vget_low_s8(r10));
                    a1_hi = vaddw_s8(a1_hi, vget_high_s8(r10));
                    a1_lo = vaddw_s8(a1_lo, vget_low_s8(r11));
                    a1_hi = vaddw_s8(a1_hi, vget_high_s8(r11));
                }

                float32x4_t * y0 = y_ptr(0);
                accum_s16x16_scaled(a0_lo, a0_hi, d0, s_act, y0);
                accum_s16x16_scaled(a1_lo, a1_hi, d1, s_act, y0);
            } else {
                // Multi-token verify path: read each weight byte once across all N tokens
                int16x8_t a0_lo[MAX_STACK_N], a0_hi[MAX_STACK_N];
                int16x8_t a1_lo[MAX_STACK_N], a1_hi[MAX_STACK_N];
                std::vector<int16x8_t> a_heap;
                if (N > MAX_STACK_N) {
                    a_heap.assign((size_t) N * 4u, vdupq_n_s16(0));
                } else {
                    for (int n = 0; n < N; ++n) {
                        a0_lo[n] = vdupq_n_s16(0);
                        a0_hi[n] = vdupq_n_s16(0);
                        a1_lo[n] = vdupq_n_s16(0);
                        a1_hi[n] = vdupq_n_s16(0);
                    }
                }

                const uint8_t * q0 = tile.qs[0];
                const uint8_t * q1 = tile.qs[1];

                for (int jg = 0; jg < 16; ++jg) {
                    const uint8x16_t p0  = vld1q_u8(q0 + jg * 16);
                    const uint8x16_t i00 = vandq_u8(p0, mask_lo);
                    const uint8x16_t i01 = vshrq_n_u8(p0, 4);

                    const uint8x16_t p1  = vld1q_u8(q1 + jg * 16);
                    const uint8x16_t i10 = vandq_u8(p1, mask_lo);
                    const uint8x16_t i11 = vshrq_n_u8(p1, 4);

                    for (int n = 0; n < N; ++n) {
                        const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
                        const int8_t * lut_blk = lut.table.data() + blk_idx * 32u * BS_LUT_SIZE;
                        const int8x16_t l0 = vld1q_s8(lut_blk + (2 * jg)     * 16);
                        const int8x16_t l1 = vld1q_s8(lut_blk + (2 * jg + 1) * 16);

                        const int8x16_t r00 = vqtbl1q_s8(l0, i00);
                        const int8x16_t r01 = vqtbl1q_s8(l1, i01);
                        const int8x16_t r10 = vqtbl1q_s8(l0, i10);
                        const int8x16_t r11 = vqtbl1q_s8(l1, i11);

                        if (N <= MAX_STACK_N) {
                            a0_lo[n] = vaddw_s8(a0_lo[n], vget_low_s8(r00));
                            a0_hi[n] = vaddw_s8(a0_hi[n], vget_high_s8(r00));
                            a0_lo[n] = vaddw_s8(a0_lo[n], vget_low_s8(r01));
                            a0_hi[n] = vaddw_s8(a0_hi[n], vget_high_s8(r01));

                            a1_lo[n] = vaddw_s8(a1_lo[n], vget_low_s8(r10));
                            a1_hi[n] = vaddw_s8(a1_hi[n], vget_high_s8(r10));
                            a1_lo[n] = vaddw_s8(a1_lo[n], vget_low_s8(r11));
                            a1_hi[n] = vaddw_s8(a1_hi[n], vget_high_s8(r11));
                        } else {
                            int16x8_t * ah = &a_heap[(size_t) n * 4u];
                            ah[0] = vaddw_s8(ah[0], vget_low_s8(r00));
                            ah[1] = vaddw_s8(ah[1], vget_high_s8(r00));
                            ah[0] = vaddw_s8(ah[0], vget_low_s8(r01));
                            ah[1] = vaddw_s8(ah[1], vget_high_s8(r01));
                            ah[2] = vaddw_s8(ah[2], vget_low_s8(r10));
                            ah[3] = vaddw_s8(ah[3], vget_high_s8(r10));
                            ah[2] = vaddw_s8(ah[2], vget_low_s8(r11));
                            ah[3] = vaddw_s8(ah[3], vget_high_s8(r11));
                        }
                    }
                }

                for (int n = 0; n < N; ++n) {
                    const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
                    const float s_act = lut.scales[blk_idx];
                    float32x4_t * yn = y_ptr(n);
                    if (N <= MAX_STACK_N) {
                        accum_s16x16_scaled(a0_lo[n], a0_hi[n], d0, s_act, yn);
                        accum_s16x16_scaled(a1_lo[n], a1_hi[n], d1, s_act, yn);
                    } else {
                        const int16x8_t * ah = &a_heap[(size_t) n * 4u];
                        accum_s16x16_scaled(ah[0], ah[1], d0, s_act, yn);
                        accum_s16x16_scaled(ah[2], ah[3], d1, s_act, yn);
                    }
                }
            }
        }

        for (int n = 0; n < N; ++n) {
            float * dst = Y + (size_t) n * (size_t) M + row0;
            const float32x4_t * yn = y_ptr(n);
            vst1q_f32(dst + 0,  yn[0]);
            vst1q_f32(dst + 4,  yn[1]);
            vst1q_f32(dst + 8,  yn[2]);
            vst1q_f32(dst + 12, yn[3]);
        }
    }
}

#else

void gemm_bp2_lut_worker_scalar(
    const bs_act_lut & lut,
    const bs_bp2_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int tm_begin,
    int tm_end) {

    const int N    = lut.N;
    const int n_kb = K / BS_GROUP_K;

    for (int tm = tm_begin; tm < tm_end; ++tm) {
        const int row0 = tm * BS_TILE_M;
        for (int n = 0; n < N; ++n) {
            if (!accumulate) {
                std::memset(Y + (size_t) n * (size_t) M + row0, 0, BS_TILE_M * sizeof(float));
            }
        }
        const bs_bp2_tile16 * row_tiles = tiles + (size_t) tm * (size_t) n_kb;
        for (int tk = 0; tk < n_kb; ++tk) {
            const bs_bp2_tile16 & tile = row_tiles[tk];
            for (int n = 0; n < N; ++n) {
                const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
                const int8_t * lut_blk = lut.table.data() + blk_idx * 32u * BS_LUT_SIZE;
                const float s_act = lut.scales[blk_idx];
                float * dst = Y + (size_t) n * (size_t) M + row0;

                for (int r = 0; r < BS_TILE_M; ++r) {
                    int32_t s0 = 0, s1 = 0;
                    for (int jg = 0; jg < 16; ++jg) {
                        const uint8_t p0 = tile.qs[0][jg * BS_TILE_M + r];
                        const uint8_t p1 = tile.qs[1][jg * BS_TILE_M + r];
                        s0 += lut_blk[(2 * jg)     * 16 + (p0 & 0x0F)];
                        s0 += lut_blk[(2 * jg + 1) * 16 + (p0 >> 4)];
                        s1 += lut_blk[(2 * jg)     * 16 + (p1 & 0x0F)];
                        s1 += lut_blk[(2 * jg + 1) * 16 + (p1 >> 4)];
                    }
                    dst[r] += (ggml_fp16_to_fp32(tile.d0[r]) * (float) s0
                             + ggml_fp16_to_fp32(tile.d1[r]) * (float) s1) * s_act;
                }
            }
        }
    }
}

#endif

// Persistent threadpool avoiding per-matmul std::thread creation overhead.
class bs_compute_pool {
public:
    static bs_compute_pool & instance() {
        static bs_compute_pool pool;
        return pool;
    }

    void run(int n_threads, int n_tiles_m, const std::function<void(int, int)> & fn) {
        const int threads = std::max(1, std::min(n_threads, n_tiles_m));
        if (threads == 1) {
            fn(0, n_tiles_m);
            return;
        }

        ensure_workers(threads - 1);

        const int chunk = (n_tiles_m + threads - 1) / threads;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            task_fn_      = &fn;
            n_tiles_      = n_tiles_m;
            chunk_        = chunk;
            n_active_th_  = threads;
            ++gen_;
        }
        cv_work_.notify_all();

        // Main thread runs slice 0
        fn(0, std::min(n_tiles_m, chunk));

        // Wait for worker slices 1..threads-1
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&]() { return done_count_ >= threads - 1; });
        done_count_ = 0;
        task_fn_ = nullptr;
    }

    ~bs_compute_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

private:
    void ensure_workers(int needed) {
        if ((int) workers_.size() >= needed) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        while ((int) workers_.size() < needed) {
            const int tid = (int) workers_.size() + 1;
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            const std::function<void(int, int)> * fn = nullptr;
            int tm0 = 0, tm1 = 0;
            bool participate = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) {
                    return;
                }
                my_gen = gen_;
                if (tid < n_active_th_ && task_fn_) {
                    participate = true;
                    fn  = task_fn_;
                    tm0 = tid * chunk_;
                    tm1 = std::min(n_tiles_, tm0 + chunk_);
                }
            }
            if (participate) {
                if (tm0 < tm1) {
                    (*fn)(tm0, tm1);
                }
                std::lock_guard<std::mutex> lk(mtx_);
                ++done_count_;
                if (done_count_ >= n_active_th_ - 1) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex               mtx_;
    std::condition_variable  cv_work_;
    std::condition_variable  cv_done_;
    uint64_t                 gen_         = 0;
    int                      done_count_  = 0;
    int                      n_tiles_     = 0;
    int                      chunk_       = 0;
    int                      n_active_th_ = 1;
    bool                     stop_        = false;
    const std::function<void(int, int)> * task_fn_ = nullptr;
};

} // namespace

#if defined(__ARM_NEON)
namespace {

inline void accum_s32x16_scaled(
    const int32x4_t sum[4],
    const float32x4_t d[4],
    float s_act,
    float32x4_t y[4]) {

    const float32x4_t sv = vdupq_n_f32(s_act);
    y[0] = vfmaq_f32(y[0], vcvtq_f32_s32(sum[0]), vmulq_f32(d[0], sv));
    y[1] = vfmaq_f32(y[1], vcvtq_f32_s32(sum[1]), vmulq_f32(d[1], sv));
    y[2] = vfmaq_f32(y[2], vcvtq_f32_s32(sum[2]), vmulq_f32(d[2], sv));
    y[3] = vfmaq_f32(y[3], vcvtq_f32_s32(sum[3]), vmulq_f32(d[3], sv));
}

inline void mac_subblock_s16_to_s32(
    int16x8_t a_lo,
    int16x8_t a_hi,
    uint8x16_t sc_u8,
    int32x4_t sum[4]) {

    const int16x8_t sc_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(sc_u8)));
    const int16x8_t sc_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(sc_u8)));
    sum[0] = vmlal_s16(sum[0], vget_low_s16(a_lo),  vget_low_s16(sc_lo));
    sum[1] = vmlal_s16(sum[1], vget_high_s16(a_lo), vget_high_s16(sc_lo));
    sum[2] = vmlal_s16(sum[2], vget_low_s16(a_hi),  vget_low_s16(sc_hi));
    sum[3] = vmlal_s16(sum[3], vget_high_s16(a_hi), vget_high_s16(sc_hi));
}

void gemm_bp2k_lut_worker_neon(
    const bs_act_lut & lut,
    const bs_bp2k_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int tm_begin,
    int tm_end) {

    const int N    = lut.N;
    const int n_kb = K / BS_GROUP_K;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

    constexpr int MAX_STACK_N = 16;
    float32x4_t y_buf[MAX_STACK_N][4];
    std::vector<float32x4_t> y_heap;
    if (N > MAX_STACK_N) {
        y_heap.resize((size_t) N * 4u);
    }
    auto y_ptr = [&](int n) -> float32x4_t * {
        return (N <= MAX_STACK_N) ? y_buf[n] : (y_heap.data() + (size_t) n * 4u);
    };

    for (int tm = tm_begin; tm < tm_end; ++tm) {
        const int row0 = tm * BS_TILE_M;
        for (int n = 0; n < N; ++n) {
            float32x4_t * yn = y_ptr(n);
            if (accumulate) {
                const float * src = Y + (size_t) n * (size_t) M + row0;
                yn[0] = vld1q_f32(src + 0);
                yn[1] = vld1q_f32(src + 4);
                yn[2] = vld1q_f32(src + 8);
                yn[3] = vld1q_f32(src + 12);
            } else {
                yn[0] = vdupq_n_f32(0.0f);
                yn[1] = vdupq_n_f32(0.0f);
                yn[2] = vdupq_n_f32(0.0f);
                yn[3] = vdupq_n_f32(0.0f);
            }
        }

        const bs_bp2k_tile16 * row_tiles = tiles + (size_t) tm * (size_t) n_kb;

        for (int tk = 0; tk < n_kb; ++tk) {
            const bs_bp2k_tile16 & tile = row_tiles[tk];

            float32x4_t d0[4], d1[4];
            fp16x16_to_f32x4(tile.d0, d0);
            fp16x16_to_f32x4(tile.d1, d1);

            const uint8x16_t sc0_01 = vld1q_u8(tile.sc[0][0]);
            const uint8x16_t sc0_23 = vld1q_u8(tile.sc[0][1]);
            const uint8x16_t sc1_01 = vld1q_u8(tile.sc[1][0]);
            const uint8x16_t sc1_23 = vld1q_u8(tile.sc[1][1]);

            const uint8x16_t sc0_sb[4] = {
                vandq_u8(sc0_01, mask_lo), vshrq_n_u8(sc0_01, 4),
                vandq_u8(sc0_23, mask_lo), vshrq_n_u8(sc0_23, 4),
            };
            const uint8x16_t sc1_sb[4] = {
                vandq_u8(sc1_01, mask_lo), vshrq_n_u8(sc1_01, 4),
                vandq_u8(sc1_23, mask_lo), vshrq_n_u8(sc1_23, 4),
            };

            const uint8_t * q0 = tile.qs[0];
            const uint8_t * q1 = tile.qs[1];

            if (N == 1) {
                const int8_t * lut_blk = lut.table.data() + (size_t) tk * 32u * BS_LUT_SIZE;
                const float s_act = lut.scales[(size_t) tk];

                int32x4_t s0[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                int32x4_t s1[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

                for (int sb = 0; sb < 4; ++sb) {
                    int16x8_t a0_lo = vdupq_n_s16(0), a0_hi = vdupq_n_s16(0);
                    int16x8_t a1_lo = vdupq_n_s16(0), a1_hi = vdupq_n_s16(0);

                    for (int jg = sb * 4; jg < sb * 4 + 4; ++jg) {
                        const int8x16_t l0 = vld1q_s8(lut_blk + (2 * jg)     * 16);
                        const int8x16_t l1 = vld1q_s8(lut_blk + (2 * jg + 1) * 16);

                        const uint8x16_t p0 = vld1q_u8(q0 + jg * 16);
                        const int8x16_t r00 = vqtbl1q_s8(l0, vandq_u8(p0, mask_lo));
                        const int8x16_t r01 = vqtbl1q_s8(l1, vshrq_n_u8(p0, 4));
                        a0_lo = vaddw_s8(a0_lo, vget_low_s8(r00));
                        a0_hi = vaddw_s8(a0_hi, vget_high_s8(r00));
                        a0_lo = vaddw_s8(a0_lo, vget_low_s8(r01));
                        a0_hi = vaddw_s8(a0_hi, vget_high_s8(r01));

                        const uint8x16_t p1 = vld1q_u8(q1 + jg * 16);
                        const int8x16_t r10 = vqtbl1q_s8(l0, vandq_u8(p1, mask_lo));
                        const int8x16_t r11 = vqtbl1q_s8(l1, vshrq_n_u8(p1, 4));
                        a1_lo = vaddw_s8(a1_lo, vget_low_s8(r10));
                        a1_hi = vaddw_s8(a1_hi, vget_high_s8(r10));
                        a1_lo = vaddw_s8(a1_lo, vget_low_s8(r11));
                        a1_hi = vaddw_s8(a1_hi, vget_high_s8(r11));
                    }

                    mac_subblock_s16_to_s32(a0_lo, a0_hi, sc0_sb[sb], s0);
                    mac_subblock_s16_to_s32(a1_lo, a1_hi, sc1_sb[sb], s1);
                }

                float32x4_t * y0 = y_ptr(0);
                accum_s32x16_scaled(s0, d0, s_act, y0);
                accum_s32x16_scaled(s1, d1, s_act, y0);
            } else {
                int32x4_t s0[MAX_STACK_N][4];
                int32x4_t s1[MAX_STACK_N][4];
                std::vector<int32x4_t> s_heap;
                if (N > MAX_STACK_N) {
                    s_heap.assign((size_t) N * 8u, vdupq_n_s32(0));
                } else {
                    for (int n = 0; n < N; ++n) {
                        for (int q = 0; q < 4; ++q) {
                            s0[n][q] = vdupq_n_s32(0);
                            s1[n][q] = vdupq_n_s32(0);
                        }
                    }
                }

                for (int sb = 0; sb < 4; ++sb) {
                    int16x8_t a0_lo[MAX_STACK_N], a0_hi[MAX_STACK_N];
                    int16x8_t a1_lo[MAX_STACK_N], a1_hi[MAX_STACK_N];
                    std::vector<int16x8_t> a_heap;
                    if (N > MAX_STACK_N) {
                        a_heap.assign((size_t) N * 4u, vdupq_n_s16(0));
                    } else {
                        for (int n = 0; n < N; ++n) {
                            a0_lo[n] = vdupq_n_s16(0); a0_hi[n] = vdupq_n_s16(0);
                            a1_lo[n] = vdupq_n_s16(0); a1_hi[n] = vdupq_n_s16(0);
                        }
                    }

                    for (int jg = sb * 4; jg < sb * 4 + 4; ++jg) {
                        const uint8x16_t p0  = vld1q_u8(q0 + jg * 16);
                        const uint8x16_t i00 = vandq_u8(p0, mask_lo);
                        const uint8x16_t i01 = vshrq_n_u8(p0, 4);

                        const uint8x16_t p1  = vld1q_u8(q1 + jg * 16);
                        const uint8x16_t i10 = vandq_u8(p1, mask_lo);
                        const uint8x16_t i11 = vshrq_n_u8(p1, 4);

                        for (int n = 0; n < N; ++n) {
                            const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
                            const int8_t * lut_blk = lut.table.data() + blk_idx * 32u * BS_LUT_SIZE;
                            const int8x16_t l0 = vld1q_s8(lut_blk + (2 * jg)     * 16);
                            const int8x16_t l1 = vld1q_s8(lut_blk + (2 * jg + 1) * 16);

                            const int8x16_t r00 = vqtbl1q_s8(l0, i00);
                            const int8x16_t r01 = vqtbl1q_s8(l1, i01);
                            const int8x16_t r10 = vqtbl1q_s8(l0, i10);
                            const int8x16_t r11 = vqtbl1q_s8(l1, i11);

                            if (N <= MAX_STACK_N) {
                                a0_lo[n] = vaddw_s8(a0_lo[n], vget_low_s8(r00));
                                a0_hi[n] = vaddw_s8(a0_hi[n], vget_high_s8(r00));
                                a0_lo[n] = vaddw_s8(a0_lo[n], vget_low_s8(r01));
                                a0_hi[n] = vaddw_s8(a0_hi[n], vget_high_s8(r01));
                                a1_lo[n] = vaddw_s8(a1_lo[n], vget_low_s8(r10));
                                a1_hi[n] = vaddw_s8(a1_hi[n], vget_high_s8(r10));
                                a1_lo[n] = vaddw_s8(a1_lo[n], vget_low_s8(r11));
                                a1_hi[n] = vaddw_s8(a1_hi[n], vget_high_s8(r11));
                            } else {
                                int16x8_t * ah = &a_heap[(size_t) n * 4u];
                                ah[0] = vaddw_s8(ah[0], vget_low_s8(r00));
                                ah[1] = vaddw_s8(ah[1], vget_high_s8(r00));
                                ah[0] = vaddw_s8(ah[0], vget_low_s8(r01));
                                ah[1] = vaddw_s8(ah[1], vget_high_s8(r01));
                                ah[2] = vaddw_s8(ah[2], vget_low_s8(r10));
                                ah[3] = vaddw_s8(ah[3], vget_high_s8(r10));
                                ah[2] = vaddw_s8(ah[2], vget_low_s8(r11));
                                ah[3] = vaddw_s8(ah[3], vget_high_s8(r11));
                            }
                        }
                    }

                    for (int n = 0; n < N; ++n) {
                        if (N <= MAX_STACK_N) {
                            mac_subblock_s16_to_s32(a0_lo[n], a0_hi[n], sc0_sb[sb], s0[n]);
                            mac_subblock_s16_to_s32(a1_lo[n], a1_hi[n], sc1_sb[sb], s1[n]);
                        } else {
                            const int16x8_t * ah = &a_heap[(size_t) n * 4u];
                            mac_subblock_s16_to_s32(ah[0], ah[1], sc0_sb[sb], &s_heap[(size_t) n * 8u]);
                            mac_subblock_s16_to_s32(ah[2], ah[3], sc1_sb[sb], &s_heap[(size_t) n * 8u + 4u]);
                        }
                    }
                }

                for (int n = 0; n < N; ++n) {
                    const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
                    const float s_act = lut.scales[blk_idx];
                    float32x4_t * yn = y_ptr(n);
                    if (N <= MAX_STACK_N) {
                        accum_s32x16_scaled(s0[n], d0, s_act, yn);
                        accum_s32x16_scaled(s1[n], d1, s_act, yn);
                    } else {
                        accum_s32x16_scaled(&s_heap[(size_t) n * 8u],      d0, s_act, yn);
                        accum_s32x16_scaled(&s_heap[(size_t) n * 8u + 4u], d1, s_act, yn);
                    }
                }
            }
        }

        for (int n = 0; n < N; ++n) {
            float * dst = Y + (size_t) n * (size_t) M + row0;
            const float32x4_t * yn = y_ptr(n);
            vst1q_f32(dst + 0,  yn[0]);
            vst1q_f32(dst + 4,  yn[1]);
            vst1q_f32(dst + 8,  yn[2]);
            vst1q_f32(dst + 12, yn[3]);
        }
    }
}

} // namespace
#else
namespace {
void gemm_bp2k_lut_worker_scalar(
    const bs_act_lut & lut,
    const bs_bp2k_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int tm_begin,
    int tm_end) {

    const int N    = lut.N;
    const int n_kb = K / BS_GROUP_K;
    for (int tm = tm_begin; tm < tm_end; ++tm) {
        const int row0 = tm * BS_TILE_M;
        for (int n = 0; n < N; ++n) {
            if (!accumulate) {
                std::memset(Y + (size_t) n * (size_t) M + row0, 0, BS_TILE_M * sizeof(float));
            }
        }
        const bs_bp2k_tile16 * row_tiles = tiles + (size_t) tm * (size_t) n_kb;
        for (int tk = 0; tk < n_kb; ++tk) {
            const bs_bp2k_tile16 & tile = row_tiles[tk];
            for (int n = 0; n < N; ++n) {
                const size_t blk_idx = (size_t) n * (size_t) n_kb + (size_t) tk;
                const int8_t * lut_blk = lut.table.data() + blk_idx * 32u * BS_LUT_SIZE;
                const float s_act = lut.scales[blk_idx];
                float * dst = Y + (size_t) n * (size_t) M + row0;

                for (int r = 0; r < BS_TILE_M; ++r) {
                    int32_t sum0 = 0, sum1 = 0;
                    for (int sb = 0; sb < 4; ++sb) {
                        const int shift_sc = (sb & 1) * 4;
                        const int32_t sc0 = (tile.sc[0][sb >> 1][r] >> shift_sc) & 0x0F;
                        const int32_t sc1 = (tile.sc[1][sb >> 1][r] >> shift_sc) & 0x0F;
                        int32_t a0 = 0, a1 = 0;
                        for (int jg = sb * 4; jg < sb * 4 + 4; ++jg) {
                            const uint8_t p0 = tile.qs[0][jg * BS_TILE_M + r];
                            const uint8_t p1 = tile.qs[1][jg * BS_TILE_M + r];
                            a0 += lut_blk[(2 * jg)     * 16 + (p0 & 0x0F)];
                            a0 += lut_blk[(2 * jg + 1) * 16 + (p0 >> 4)];
                            a1 += lut_blk[(2 * jg)     * 16 + (p1 & 0x0F)];
                            a1 += lut_blk[(2 * jg + 1) * 16 + (p1 >> 4)];
                        }
                        sum0 += a0 * sc0;
                        sum1 += a1 * sc1;
                    }
                    dst[r] += (ggml_fp16_to_fp32(tile.d0[r]) * (float) sum0
                             + ggml_fp16_to_fp32(tile.d1[r]) * (float) sum1) * s_act;
                }
            }
        }
    }
}
} // namespace
#endif

void bs_gemm_bp2_lut(
    const bs_act_lut & lut,
    const bs_bp2_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int n_threads) {

    const int n_tiles_m = M / BS_TILE_M;
    bs_compute_pool::instance().run(n_threads, n_tiles_m, [&](int tm0, int tm1) {
#if defined(__ARM_NEON)
        gemm_bp2_lut_worker_neon(lut, tiles, M, K, Y, accumulate, tm0, tm1);
#else
        gemm_bp2_lut_worker_scalar(lut, tiles, M, K, Y, accumulate, tm0, tm1);
#endif
    });
}

void bs_gemm_bp2k_lut(
    const bs_act_lut & lut,
    const bs_bp2k_tile16 * tiles,
    int32_t M,
    int32_t K,
    float * Y,
    bool accumulate,
    int n_threads) {

    const int n_tiles_m = M / BS_TILE_M;
    bs_compute_pool::instance().run(n_threads, n_tiles_m, [&](int tm0, int tm1) {
#if defined(__ARM_NEON)
        gemm_bp2k_lut_worker_neon(lut, tiles, M, K, Y, accumulate, tm0, tm1);
#else
        gemm_bp2k_lut_worker_scalar(lut, tiles, M, K, Y, accumulate, tm0, tm1);
#endif
    });
}

