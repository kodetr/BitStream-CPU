#pragma once

#include <algorithm>
#include <cmath>

// Analytical Pure-CPU I/O-Compute Balanced Draft Depth Controller (d*).
// Selects draft length d maximizing expected committed tokens per second:
//   E[N_tok(d, alpha)] / (d * T_draft + max(T_ssd, c0 + c1 * (d + 1)))
struct bs_draft_controller {
    double alpha_ema  = 0.75; // acceptance rate EMA
    double t_draft_ms = 50.0; // RAM 2-bit draft latency per token (ms)
    double t_ssd_ms   = 500.0;// full residual SSD streaming latency (ms)
    double c0_ms      = 30.0; // fixed per-verify CPU overhead (ms)
    double c1_ms      = 60.0; // marginal per-token CPU verify latency (ms)
    int    d_max      = 12;

    static double expected_tokens(int d, double alpha) {
        if (alpha >= 0.9999) {
            return (double) (d + 1);
        }
        if (alpha <= 0.0001) {
            return 1.0;
        }
        return (1.0 - std::pow(alpha, d + 1)) / (1.0 - alpha);
    }

    double predict_cycle_ms(int d) const {
        const double verify_cpu = c0_ms + c1_ms * (double) (d + 1);
        return (double) d * t_draft_ms + std::max(t_ssd_ms, verify_cpu);
    }

    double predict_tps(int d) const {
        const double etok = expected_tokens(d, alpha_ema);
        const double ms   = predict_cycle_ms(d);
        return (ms > 0.0) ? (etok * 1000.0 / ms) : 0.0;
    }

    int select_optimal_d() const {
        int best_d = 1;
        double best_tps = predict_tps(1);
        for (int d = 2; d <= d_max; ++d) {
            const double tps = predict_tps(d);
            if (tps > best_tps) {
                best_tps = tps;
                best_d   = d;
            }
        }
        return best_d;
    }

    int knee_point_d() const {
        if (c1_ms <= 1e-6 || t_ssd_ms <= c0_ms) {
            return 1;
        }
        const int dk = (int) std::floor((t_ssd_ms - c0_ms) / c1_ms) - 1;
        return std::max(1, std::min(d_max, dk));
    }

    void update_online(double obs_alpha, double obs_t_draft_ms, double obs_t_ssd_ms, double ema = 0.2) {
        alpha_ema  = (1.0 - ema) * alpha_ema  + ema * std::clamp(obs_alpha, 0.01, 0.99);
        t_draft_ms = (1.0 - ema) * t_draft_ms + ema * std::max(0.1, obs_t_draft_ms);
        t_ssd_ms   = (1.0 - ema) * t_ssd_ms   + ema * std::max(0.1, obs_t_ssd_ms);
    }
};

