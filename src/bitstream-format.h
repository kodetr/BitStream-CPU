#pragma once

#include <cstddef>
#include <cstdint>

// Binary container format for BitStream-CPU external FFN bit-planes (.bsbase / .bsres).
// All layer payloads are contiguous (gate, up, down) and 64 KiB aligned for Direct I/O.
constexpr uint32_t BS_MAGIC_BSK1 = 0x314B5342u; // "BSK1" little-endian
constexpr uint32_t BS_FORMAT_VER = 1u;
constexpr size_t   BS_FILE_ALIGN = 65536u;      // 64 KiB alignment

enum bs_tile_kind : uint32_t {
    BS_TILE_BP2K = 1u, // bs_bp2k_tile16 (G=32 sub-scales, 640 B/tile, 2.50 bpw per half)
};

enum bs_half_kind : uint32_t {
    BS_HALF_BASE = 0u, // RAM-resident MSB base planes (B0, B1)
    BS_HALF_RES  = 1u, // SSD-resident LSB residual planes (B2, B3)
};

struct bs_sidecar_header {
    uint32_t magic;
    uint32_t version;
    uint32_t tile_kind;
    uint32_t half_kind;
    int32_t  n_layer;
    int32_t  d_model;
    int32_t  d_ff;
    int32_t  lambda_x1000;
    uint64_t layer_raw_bytes;     // exact bytes of (gate + up + down) tiles per layer
    uint64_t layer_aligned_bytes; // 64 KiB aligned stride per layer
    uint64_t tiles_up;            // tile count of gate (and up): (d_ff/16) * (d_model/128)
    uint64_t tiles_down;          // tile count of down:          (d_model/16) * (d_ff/128)
    uint64_t data_offset;         // byte offset of layer 0 payload (64 KiB aligned)
};

static_assert(sizeof(bs_sidecar_header) <= BS_FILE_ALIGN, "header must fit inside first 64 KiB block");

