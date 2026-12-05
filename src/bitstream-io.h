#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct bs_layer_span {
    size_t offset = 0; // 64 KiB aligned offset in .bsres sidecar
    size_t size   = 0; // aligned byte length of layer residual (gate + up + down)
};

// Cross-platform uncached Direct I/O async double-buffer prefetcher.
// Uses F_NOCACHE + parallel pread on macOS, O_DIRECT + parallel pread on Linux.
class bs_async_prefetcher {
public:
    bs_async_prefetcher(const std::string & path,
                        const std::vector<bs_layer_span> & spans,
                        int n_io_threads = 4,
                        bool direct_io = true);
    ~bs_async_prefetcher();

    bs_async_prefetcher(const bs_async_prefetcher &) = delete;
    bs_async_prefetcher & operator=(const bs_async_prefetcher &) = delete;

    // Submit async prefetch for layer_idx into double-buffer slot (layer_idx & 1).
    void prefetch(int layer_idx);

    // Block until layer_idx is loaded and return aligned pointer to its residual bytes.
    const void * wait(int layer_idx);

    // Release double-buffer slot after CPU finishes consuming layer_idx.
    void release(int layer_idx);

    // Synchronous read helper (for no-overlap ablation).
    const void * read_sync(int layer_idx);

    size_t total_bytes_read() const { return total_bytes_.load(std::memory_order_relaxed); }
    double total_io_ms() const      { return total_io_us_.load(std::memory_order_relaxed) / 1000.0; }
    size_t buffer_bytes() const     { return slot_bytes_ * 2; }
    bool   is_direct_io() const     { return direct_io_active_; }

    void reset_stats() {
        total_bytes_.store(0, std::memory_order_relaxed);
        total_io_us_.store(0, std::memory_order_relaxed);
    }

private:
    enum class slot_state { EMPTY, LOADING, READY };

    struct slot_t {
        void *     buf   = nullptr;
        int        layer = -1;
        slot_state state = slot_state::EMPTY;
    };

    void worker_loop();
    void read_span_into(const bs_layer_span & sp, void * dst);

    int                        fd_ = -1;
    bool                       direct_io_active_ = false;
    int                        n_io_threads_ = 1;
    size_t                     slot_bytes_ = 0;
    std::vector<bs_layer_span> spans_;

    slot_t                     slots_[2];
    std::mutex                 mtx_;
    std::condition_variable    cv_worker_;
    std::condition_variable    cv_main_;
    int                        pending_layer_ = -1;
    bool                       stop_ = false;
    std::thread                worker_;

    std::atomic<size_t>        total_bytes_{0};
    std::atomic<uint64_t>      total_io_us_{0};
};

// Write a synthetic aligned file bypassing OS page cache (F_NOCACHE on macOS)
// so subsequent reads measure genuine NVMe bandwidth.
bool bs_write_uncached_file(const std::string & path,
                            const void * pattern_buf,
                            size_t pattern_bytes,
                            size_t total_bytes);

// Current and peak process resident memory (RSS) in MiB.
double bs_get_rss_mib();
double bs_get_peak_rss_mib();

// OS-kernel physical footprint (includes macOS compressed pages) and actual kernel disk bytes read.
double   bs_get_phys_footprint_mib();
uint64_t bs_get_kernel_disk_read_bytes();

struct bs_sys_mem_info {
    double compressed_mib = 0.0;
    double swap_used_mib  = 0.0;
};
bs_sys_mem_info bs_get_sys_mem_info();

