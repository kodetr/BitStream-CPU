#include "bitstream-io.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace {

constexpr size_t BS_IO_ALIGN = 65536; // 64 KiB alignment for NVMe DMA

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

void pread_exact(int fd, void * dst, size_t len, size_t offset) {
    char * out = reinterpret_cast<char *>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t r = ::pread(fd, out + done, len - done, (off_t) (offset + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            std::memset(out + done, 0, len - done);
            break;
        }
        done += (size_t) r;
    }
}

} // namespace

bs_async_prefetcher::bs_async_prefetcher(
    const std::string & path,
    const std::vector<bs_layer_span> & spans,
    int n_io_threads,
    bool direct_io)
    : n_io_threads_(std::max(1, n_io_threads)), spans_(spans) {

    int flags = O_RDONLY;
#ifdef __linux__
    if (direct_io) {
        flags |= O_DIRECT;
    }
#endif
    fd_ = ::open(path.c_str(), flags);
    if (fd_ < 0 && direct_io) {
        // Fallback to buffered fd if filesystem rejects O_DIRECT
        fd_ = ::open(path.c_str(), O_RDONLY);
    } else if (fd_ >= 0 && direct_io) {
#ifdef __linux__
        direct_io_active_ = true;
#elif defined(__APPLE__)
        if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
            direct_io_active_ = true;
        }
#endif
    }

    if (fd_ < 0) {
        throw std::runtime_error(std::string("failed to open ") + path + ": " + std::strerror(errno));
    }

    size_t max_sz = 0;
    for (const auto & sp : spans_) {
        max_sz = std::max(max_sz, sp.size);
    }
    slot_bytes_ = align_up(std::max<size_t>(max_sz, BS_IO_ALIGN), BS_IO_ALIGN);

    for (int s = 0; s < 2; ++s) {
        if (posix_memalign(&slots_[s].buf, BS_IO_ALIGN, slot_bytes_) != 0 || !slots_[s].buf) {
            throw std::runtime_error("posix_memalign failed for double buffer");
        }
        std::memset(slots_[s].buf, 0, slot_bytes_);
    }

    worker_ = std::thread(&bs_async_prefetcher::worker_loop, this);
}

bs_async_prefetcher::~bs_async_prefetcher() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
    }
    cv_worker_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    for (int s = 0; s < 2; ++s) {
        std::free(slots_[s].buf);
        slots_[s].buf = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void bs_async_prefetcher::read_span_into(const bs_layer_span & sp, void * dst) {
    const auto t0 = std::chrono::steady_clock::now();

    if (n_io_threads_ == 1 || sp.size < 2 * BS_IO_ALIGN) {
        pread_exact(fd_, dst, sp.size, sp.offset);
    } else {
        // Split aligned chunk across parallel pread threads to saturate NVMe queue depth
        const int n_th = std::min(n_io_threads_, (int) (sp.size / BS_IO_ALIGN));
        const size_t raw_chunk = sp.size / (size_t) n_th;
        const size_t chunk = std::max(BS_IO_ALIGN, align_up(raw_chunk, BS_IO_ALIGN));

        std::vector<std::thread> io_pool;
        io_pool.reserve((size_t) n_th);
        for (int t = 0; t < n_th; ++t) {
            const size_t rel = (size_t) t * chunk;
            if (rel >= sp.size) {
                break;
            }
            const size_t len = std::min(chunk, sp.size - rel);
            io_pool.emplace_back(pread_exact, fd_, reinterpret_cast<char *>(dst) + rel, len, sp.offset + rel);
        }
        for (auto & th : io_pool) {
            th.join();
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    total_bytes_.fetch_add(sp.size, std::memory_order_relaxed);
    total_io_us_.fetch_add(us, std::memory_order_relaxed);
}

void bs_async_prefetcher::worker_loop() {
    while (true) {
        int layer = -1;
        int s = 0;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_worker_.wait(lk, [&]() { return stop_ || pending_layer_ >= 0; });
            if (stop_) {
                return;
            }
            layer = pending_layer_;
            pending_layer_ = -1;
            s = layer & 1;
            slots_[s].layer = layer;
            slots_[s].state = slot_state::LOADING;
        }

        read_span_into(spans_[(size_t) layer], slots_[s].buf);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            slots_[s].state = slot_state::READY;
        }
        cv_main_.notify_all();
    }
}

void bs_async_prefetcher::prefetch(int layer_idx) {
    if (layer_idx < 0 || layer_idx >= (int) spans_.size()) {
        return;
    }
    const int s = layer_idx & 1;
    std::unique_lock<std::mutex> lk(mtx_);
    // Discard any unconsumed READY slots at the start of a new forward pass
    if (layer_idx == 0) {
        cv_main_.wait(lk, [&]() {
            return pending_layer_ < 0 &&
                   slots_[0].state != slot_state::LOADING &&
                   slots_[1].state != slot_state::LOADING;
        });
        slots_[0].state = slot_state::EMPTY;
        slots_[0].layer = -1;
        slots_[1].state = slot_state::EMPTY;
        slots_[1].layer = -1;
    } else {
        cv_main_.wait(lk, [&]() {
            return pending_layer_ < 0 && slots_[s].state == slot_state::EMPTY;
        });
    }
    pending_layer_ = layer_idx;
    cv_worker_.notify_one();
}

const void * bs_async_prefetcher::wait(int layer_idx) {
    const int s = layer_idx & 1;
    std::unique_lock<std::mutex> lk(mtx_);
    cv_main_.wait(lk, [&]() {
        return slots_[s].layer == layer_idx && slots_[s].state == slot_state::READY;
    });
    return slots_[s].buf;
}

void bs_async_prefetcher::release(int layer_idx) {
    const int s = layer_idx & 1;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (slots_[s].layer == layer_idx) {
            slots_[s].state = slot_state::EMPTY;
            slots_[s].layer = -1;
        }
    }
    cv_main_.notify_all();
}

const void * bs_async_prefetcher::read_sync(int layer_idx) {
    const int s = layer_idx & 1;
    read_span_into(spans_[(size_t) layer_idx], slots_[s].buf);
    return slots_[s].buf;
}

bool bs_write_uncached_file(
    const std::string & path,
    const void * pattern_buf,
    size_t pattern_bytes,
    size_t total_bytes) {

    int wfd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (wfd < 0) {
        return false;
    }
#if defined(__APPLE__)
    // Prevent written pages from populating macOS buffer cache
    ::fcntl(wfd, F_NOCACHE, 1);
#endif

    // Stage into a 16 MiB aligned write buffer for fast sequential writes
    constexpr size_t CHUNK = 16u * 1024u * 1024u;
    void * stage = nullptr;
    if (posix_memalign(&stage, BS_IO_ALIGN, CHUNK) != 0 || !stage) {
        ::close(wfd);
        return false;
    }

    // Tile pattern_buf into stage
    char * dst = reinterpret_cast<char *>(stage);
    for (size_t off = 0; off < CHUNK; ) {
        const size_t n = std::min(pattern_bytes, CHUNK - off);
        std::memcpy(dst + off, pattern_buf, n);
        off += n;
    }

    size_t written = 0;
    bool ok = true;
    while (written < total_bytes) {
        const size_t n = std::min(CHUNK, total_bytes - written);
        size_t sub = 0;
        while (sub < n) {
            ssize_t r = ::write(wfd, dst + sub, n - sub);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                ok = false;
                break;
            }
            sub += (size_t) r;
        }
        if (!ok) {
            break;
        }
        written += n;
    }

    if (ok) {
        ::fsync(wfd);
    }
    std::free(stage);
    ::close(wfd);
    return ok;
}

double bs_get_rss_mib() {
#if defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t) &info, &count) == KERN_SUCCESS) {
        return (double) info.resident_size / (1024.0 * 1024.0);
    }
#endif
    return bs_get_peak_rss_mib();
}

double bs_get_peak_rss_mib() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
        // ru_maxrss is in bytes on macOS
        return (double) ru.ru_maxrss / (1024.0 * 1024.0);
#else
        // ru_maxrss is in KiB on Linux
        return (double) ru.ru_maxrss / 1024.0;
#endif
    }
    return 0.0;
}

double bs_get_phys_footprint_mib() {
#if defined(__APPLE__)
    struct rusage_info_v4 ri{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *) &ri) == 0) {
        return (double) ri.ri_phys_footprint / (1024.0 * 1024.0);
    }
#endif
    return bs_get_rss_mib();
}

uint64_t bs_get_kernel_disk_read_bytes() {
#if defined(__APPLE__)
    struct rusage_info_v4 ri{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *) &ri) == 0) {
        return ri.ri_diskio_bytesread;
    }
#endif
    return 0u;
}

bs_sys_mem_info bs_get_sys_mem_info() {
    bs_sys_mem_info out{};
#if defined(__APPLE__)
    vm_size_t page_sz = 4096;
    host_page_size(mach_host_self(), &page_sz);
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) == KERN_SUCCESS) {
        out.compressed_mib = (double) vm.compressor_page_count * (double) page_sz / (1024.0 * 1024.0);
    }
    struct xsw_usage xsw{};
    size_t sz = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &sz, nullptr, 0) == 0) {
        out.swap_used_mib = (double) xsw.xsu_used / (1024.0 * 1024.0);
    }
#endif
    return out;
}

