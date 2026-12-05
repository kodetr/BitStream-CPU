#include "bitstream-split.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.gguf> <output_prefix> [--lambda 0.15] [--iter 10]\n", argv[0]);
        fprintf(stderr, "Produces: <output_prefix>.gguf, <output_prefix>.bsbase, <output_prefix>.bsres\n");
        return 1;
    }

    const std::string in_gguf = argv[1];
    const std::string prefix  = argv[2];
    float lambda_base = 0.15f;
    int   n_iter      = 10;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lambda") == 0 && i + 1 < argc) {
            lambda_base = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--iter") == 0 && i + 1 < argc) {
            n_iter = std::atoi(argv[++i]);
        }
    }

    const std::string out_gguf   = prefix + ".gguf";
    const std::string out_bsbase = prefix + ".bsbase";
    const std::string out_bsres  = prefix + ".bsres";

    bs_split_summary s{};
    std::string err;
    printf("Splitting %s -> (%s, %s, %s) with BP2+2-K (lambda=%.2f, iter=%d)...\n",
           in_gguf.c_str(), out_gguf.c_str(), out_bsbase.c_str(), out_bsres.c_str(), lambda_base, n_iter);

    if (!bs_split_gguf_file(in_gguf, out_gguf, out_bsbase, out_bsres, lambda_base, n_iter, s, err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    printf("Done! Layers=%d, d_model=%d, d_ff=%d\n", s.n_layer, s.d_model, s.d_ff);
    printf("  Avg Base-2b NMSE = %.6f (Cos %.5f)\n", s.avg_base_nmse, s.avg_base_cos);
    printf("  Avg Full-4b NMSE = %.6f (Cos %.5f)\n", s.avg_full_nmse, s.avg_full_cos);
    printf("  Sizes: input=%.2f MiB -> base.gguf=%.2f MiB, .bsbase=%.2f MiB (RAM), .bsres=%.2f MiB (SSD)\n",
           (double) s.in_gguf_bytes    / (1024.0 * 1024.0),
           (double) s.out_gguf_bytes   / (1024.0 * 1024.0),
           (double) s.out_bsbase_bytes / (1024.0 * 1024.0),
           (double) s.out_bsres_bytes  / (1024.0 * 1024.0));
    return 0;
}

