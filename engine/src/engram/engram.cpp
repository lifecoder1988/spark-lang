#include "spark/engram.hpp"
#include "spark/log.hpp"
#include "spark/spkw_abi.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace spark {

namespace {

// Exact FP8 E4M3FN -> FP32 decode table (256 entries, C++11 thread-safe static init)
const float* fp8_e4m3_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            int sign = (i >> 7) & 1;
            int exp  = (i >> 3) & 0xF;
            int man  = i & 0x7;
            float v = 0.0f;
            if (exp == 0) {
                v = std::ldexp(static_cast<float>(man), -9);
            } else if (exp == 15 && man == 7) {
                v = 0.0f;  // NaN -> safe 0
            } else {
                v = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
            }
            t[i] = sign ? -v : v;
        }
        return t;
    }();
    return lut.data();
}

inline float ue8m0_to_f32(uint8_t u) {
    if (u == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline ssize_t pread_retry(int fd, void* dst, size_t len, off_t off, bool is_direct = false) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t r = ::pread(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
        // On O_DIRECT, a short read means EOF (or misaligned remainder) — retrying at an
        // unaligned offset/pointer/len always fails with EINVAL, so return bytes read immediately!
        if (is_direct && ((done & 4095u) != 0u)) break;
    }
    return static_cast<ssize_t>(done);
}

bool open_spke_fd_and_header(const std::string& spke_path, int& fd, bool& use_direct, SpkeHeader& hdr) {
    use_direct = false;
#if defined(__linux__) && defined(O_DIRECT)
    fd = ::open(spke_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        use_direct = true;
    } else
#endif
    {
        fd = ::open(spke_path.c_str(), O_RDONLY);
    }
    if (fd < 0) {
        throw std::runtime_error("Failed to open Engram .spke file: " + spke_path);
    }
#if defined(POSIX_FADV_RANDOM)
    if (!use_direct) {
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
#endif
    if (use_direct) {
        alignas(4096) uint8_t hbuf[4096];
        ssize_t r = pread_retry(fd, hbuf, sizeof(hbuf), 0, true);
        if (r >= static_cast<ssize_t>(sizeof(hdr))) {
            std::memcpy(&hdr, hbuf, sizeof(hdr));
            return true;
        }
        // Fall back to buffered I/O for tiny files (e.g., < 4 KiB unit-test fixtures) or unsupported FS
        ::close(fd);
        use_direct = false;
        fd = ::open(spke_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
#if defined(POSIX_FADV_RANDOM)
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    }
    return pread_retry(fd, &hdr, sizeof(hdr), 0) == static_cast<ssize_t>(sizeof(hdr));
}

}  // namespace

EngramTableNVMe::~EngramTableNVMe() {
    close();
}

void EngramTableNVMe::open(const std::string& spke_path, size_t max_cache_rows) {
    close();
    SpkeHeader hdr{};
    if (!open_spke_fd_and_header(spke_path, fd_, use_direct_, hdr)) {
        close();
        throw std::runtime_error("Failed to read .spke header: " + spke_path);
    }
    if (std::memcmp(hdr.magic, SPKE_MAGIC, 8) != 0 || hdr.version != 1) {
        close();
        throw std::runtime_error("Invalid .spke header: " + spke_path);
    }
    if (hdr.head_dim == 0 || hdr.block_size == 0 || (hdr.head_dim % hdr.block_size) != 0 ||
        hdr.row_stride < hdr.head_dim + (hdr.head_dim / hdr.block_size)) {
        close();
        throw std::runtime_error("Corrupt .spke dimensions/stride in: " + spke_path);
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
        close();
        throw std::runtime_error("fstat failed on .spke: " + spke_path);
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    if (hdr.num_embeddings > 0 &&
        (hdr.num_embeddings > (std::numeric_limits<uint64_t>::max() / hdr.row_stride) ||
         hdr.data_offset > fsz ||
         hdr.num_embeddings * hdr.row_stride > fsz - hdr.data_offset)) {
        close();
        throw std::runtime_error("Truncated .spke file (size mismatch): " + spke_path);
    }
    num_embeddings_ = hdr.num_embeddings;
    head_dim_ = hdr.head_dim;
    block_size_ = hdr.block_size;
    row_stride_ = hdr.row_stride;
    data_offset_ = hdr.data_offset;
    direct_limit_ = fsz & ~4095ULL;
    buffered_bytes_since_fadvise_.store(0, std::memory_order_relaxed);
    io_errors_.store(0, std::memory_order_relaxed);
    if (use_direct_ && row_stride_ > 4096) {
        ::close(fd_);
        use_direct_ = false;
        direct_limit_ = 0;
        fd_ = ::open(spke_path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to reopen Engram .spke file: " + spke_path);
#if defined(POSIX_FADV_RANDOM)
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
    } else if (use_direct_ && (fsz % 4096ULL) != 0ULL) {
        tail_fd_ = ::open(spke_path.c_str(), O_RDONLY);
        if (tail_fd_ < 0) {
            ::close(fd_);
            use_direct_ = false;
            direct_limit_ = 0;
            fd_ = ::open(spke_path.c_str(), O_RDONLY);
            if (fd_ < 0) throw std::runtime_error("Failed to reopen Engram .spke file: " + spke_path);
#if defined(POSIX_FADV_RANDOM)
            ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
        } else {
#if defined(POSIX_FADV_RANDOM)
            ::posix_fadvise(tail_fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
            SPARK_LOG_INFO("Engram .spke O_DIRECT enabled with buffered tail-page fallback ("
                           << (fsz - direct_limit_) << " B tail) for " << spke_path);
        }
    }
    if (!use_direct_ && num_embeddings_ > 1000000ULL) {
        std::cerr << "[spark-engram] WARNING: O_DIRECT unavailable for " << spke_path
                  << "; using buffered pread with periodic POSIX_FADV_DONTNEED\n";
    }
    max_cache_rows_ = max_cache_rows;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        ring_cursor_ = 0;
        cache_index_.clear();
        cache_index_.reserve(std::min<size_t>(max_cache_rows_, 65536));
        cache_slab_.assign(max_cache_rows_ * row_stride_, 0);
        cache_keys_.assign(max_cache_rows_, -1);
        cache_ref_.assign(max_cache_rows_, 0);
    }
    start_pool((num_embeddings_ > 4096) ? kFullPoolWorkers : kFastPoolWorkers);
}

void EngramTableNVMe::start_pool(size_t n_workers) {
    stop_pool();
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = false;
        pool_gen_fast_ = 0;
        pool_gen_big_ = 0;
        pool_pending_ = 0;
        job_ids_ = nullptr;
        job_order_ = nullptr;
        job_raw_ = nullptr;
        job_ok_ = nullptr;
        job_bf16_out_ = nullptr;
        job_count_ = 0;
    }
    workers_.reserve(n_workers);
    for (size_t wi = 0; wi < n_workers; ++wi) {
        const bool is_fast = (wi < kFastPoolWorkers);
        workers_.emplace_back([this, wi, is_fast]() {
            uint64_t my_gen = 0;
            alignas(4096) uint8_t dbuf[8192];
            auto& my_cv = is_fast ? pool_cv_fast_ : pool_cv_big_;
            auto& my_gen_ref = is_fast ? pool_gen_fast_ : pool_gen_big_;
            for (;;) {
                const int64_t* ids = nullptr;
                const uint32_t* order = nullptr;
                uint8_t* raw = nullptr;
                uint8_t* ok_arr = nullptr;
                uint16_t* bf16_out = nullptr;
                size_t cnt = 0;
                size_t active = 1;
                {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    my_cv.wait(lk, [&]() { return pool_stop_ || my_gen_ref != my_gen; });
                    if (pool_stop_) return;
                    my_gen = my_gen_ref;
                    ids = job_ids_;
                    order = job_order_;
                    raw = job_raw_;
                    ok_arr = job_ok_;
                    bf16_out = job_bf16_out_;
                    cnt = job_count_;
                    active = pool_active_;
                }
                if (bf16_out != nullptr) {
                    const float* lut = fp8_e4m3_lut();
                    const uint32_t n_blocks = head_dim_ / block_size_;
                    const size_t chunk = (cnt + active - 1) / active;
                    const size_t r0 = std::min(cnt, wi * chunk);
                    const size_t r1 = std::min(cnt, r0 + chunk);
                    for (size_t r = r0; r < r1; ++r) {
                        const uint8_t* w = raw + r * row_stride_;
                        const uint8_t* s = w + head_dim_;
                        uint16_t* dst = bf16_out + r * head_dim_;
                        for (uint32_t b = 0; b < n_blocks; ++b) {
                            const float sc = ue8m0_to_f32(s[b]);
                            const uint32_t base = b * block_size_;
                            for (uint32_t j = 0; j < block_size_; ++j) {
                                const float v = lut[w[base + j]] * sc;
                                uint32_t u;
                                std::memcpy(&u, &v, 4);
                                dst[base + j] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                            }
                        }
                    }
                } else {
                    for (size_t i = wi; i < cnt; i += active) {
                        const size_t pos = order ? static_cast<size_t>(order[i]) : i;
                        bool row_ok = pread_row_into(ids[pos], raw + pos * row_stride_, dbuf);
                        if (ok_arr) ok_arr[pos] = row_ok ? 1 : 0;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (pool_pending_ > 0 && --pool_pending_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void EngramTableNVMe::stop_pool() {
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = true;
        pool_pending_ = 0;
        job_ids_ = nullptr;
        job_order_ = nullptr;
        job_raw_ = nullptr;
        job_ok_ = nullptr;
        job_bf16_out_ = nullptr;
        job_count_ = 0;
    }
    pool_cv_fast_.notify_all();
    pool_cv_big_.notify_all();
    pool_done_cv_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
}

void EngramTableNVMe::close() {
    stop_pool();
    if (fd_ >= 0) {
#if defined(POSIX_FADV_DONTNEED)
        if (!use_direct_) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd_);
        fd_ = -1;
    }
    if (tail_fd_ >= 0) {
#if defined(POSIX_FADV_DONTNEED)
        ::posix_fadvise(tail_fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(tail_fd_);
        tail_fd_ = -1;
    }
    use_direct_ = false;
    direct_limit_ = 0;
    std::lock_guard<std::mutex> lk(cache_mu_);
    max_cache_rows_ = 0;
    cache_index_.clear();
    cache_slab_.clear();
    cache_keys_.clear();
    cache_ref_.clear();
    ring_cursor_ = 0;
}

bool EngramTableNVMe::pread_row_into(int64_t idx, uint8_t* dst, uint8_t* aligned_dbuf) {
    if (idx < 0 || static_cast<uint64_t>(idx) >= num_embeddings_ || fd_ < 0) {
        std::memset(dst, 0, row_stride_);
        return false;
    }
    const uint64_t off = data_offset_ + static_cast<uint64_t>(idx) * row_stride_;
    auto note_buffered_read = [&](int bfd) {
        if (bfd < 0) return;
        const uint64_t est_pages_bytes = std::max<uint64_t>(4096ULL, row_stride_);
        uint64_t prev = buffered_bytes_since_fadvise_.fetch_add(est_pages_bytes, std::memory_order_relaxed);
        if (prev + est_pages_bytes >= (64ULL * 1024 * 1024)) {
            buffered_bytes_since_fadvise_.store(0, std::memory_order_relaxed);
#if defined(POSIX_FADV_DONTNEED)
            ::posix_fadvise(bfd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
    };

    if (use_direct_) {
        const uint64_t aoff = off & ~4095ULL;
        const size_t in = static_cast<size_t>(off - aoff);
        const size_t len = (in + row_stride_ <= 4096) ? 4096 : 8192;
        if (aoff + len <= direct_limit_) {
            ssize_t n = pread_retry(fd_, aligned_dbuf, len, static_cast<off_t>(aoff), true);
            if (n >= static_cast<ssize_t>(in + row_stride_)) {
                std::memcpy(dst, aligned_dbuf + in, row_stride_);
                return true;
            }
            std::memset(dst, 0, row_stride_);
            uint64_t ec = io_errors_.fetch_add(1, std::memory_order_relaxed) + 1;
            if (ec <= 5 || (ec & (ec - 1)) == 0) {
                SPARK_LOG_WARN("Engram O_DIRECT pread failed (row=" << idx << ", ret=" << n
                               << ", errno=" << errno << ", total_errors=" << ec << ")");
            }
            return false;
        }
        if (tail_fd_ >= 0) {
            ssize_t n = pread_retry(tail_fd_, dst, row_stride_, static_cast<off_t>(off), false);
            note_buffered_read(tail_fd_);
            if (n == static_cast<ssize_t>(row_stride_)) {
                return true;
            }
            std::memset(dst, 0, row_stride_);
            uint64_t ec = io_errors_.fetch_add(1, std::memory_order_relaxed) + 1;
            if (ec <= 5 || (ec & (ec - 1)) == 0) {
                SPARK_LOG_WARN("Engram tail-page buffered pread failed (row=" << idx << ", ret=" << n
                               << ", errno=" << errno << ", total_errors=" << ec << ")");
            }
            return false;
        }
        std::memset(dst, 0, row_stride_);
        return false;
    }

    ssize_t n = pread_retry(fd_, dst, row_stride_, static_cast<off_t>(off), false);
    note_buffered_read(fd_);
    if (n == static_cast<ssize_t>(row_stride_)) {
        return true;
    }
    std::memset(dst, 0, row_stride_);
    uint64_t ec = io_errors_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (ec <= 5 || (ec & (ec - 1)) == 0) {
        SPARK_LOG_WARN("Engram buffered pread failed (row=" << idx << ", ret=" << n
                       << ", errno=" << errno << ", total_errors=" << ec << ")");
    }
    return false;
}

void EngramTableNVMe::fetch_misses_parallel(const std::vector<int64_t>& miss_ids,
                                            std::vector<uint8_t>& miss_raw,
                                            std::vector<uint8_t>& ok_mask,
                                            bool already_sorted) {
    size_t n = miss_ids.size();
    miss_raw.resize(n * row_stride_);
    ok_mask.assign(n, 0);
    if (n == 0) return;
    bool use_serial = (n < 2);
    if (!use_serial) {
        std::lock_guard<std::mutex> dlk(dispatch_mu_);
        if (workers_.empty()) {
            use_serial = true;
        } else {
            std::vector<uint32_t> order;
            if (n > 256 && !already_sorted) {
                order.resize(n);
                for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return miss_ids[a] < miss_ids[b]; });
            }
            const bool use_big = (n > 96 && workers_.size() > kFastPoolWorkers);
            std::unique_lock<std::mutex> lk(pool_mu_);
            if (pool_stop_ || workers_.empty()) {
                use_serial = true;
            } else {
                job_ids_ = miss_ids.data();
                job_order_ = order.empty() ? nullptr : order.data();
                job_raw_ = miss_raw.data();
                job_ok_ = ok_mask.data();
                job_bf16_out_ = nullptr;
                job_count_ = n;
                pool_active_ = use_big ? workers_.size() : std::min(kFastPoolWorkers, workers_.size());
                pool_pending_ = pool_active_;
                ++pool_gen_fast_;
                if (use_big) ++pool_gen_big_;
                pool_cv_fast_.notify_all();
                if (use_big) pool_cv_big_.notify_all();
                pool_done_cv_.wait(lk, [&]() { return pool_pending_ == 0 || pool_stop_; });
                job_ids_ = nullptr;
                job_order_ = nullptr;
                job_raw_ = nullptr;
                job_ok_ = nullptr;
                job_count_ = 0;
            }
        }
    }
    if (use_serial) {
        alignas(4096) uint8_t dbuf[8192];
        for (size_t i = 0; i < n; ++i) {
            ok_mask[i] = pread_row_into(miss_ids[i], miss_raw.data() + i * row_stride_, dbuf) ? 1 : 0;
        }
    }
}

void EngramTableNVMe::lookup_raw_batch(const int64_t* indices, size_t n_rows, std::vector<uint8_t>& out_raw) {
    out_raw.resize(n_rows * row_stride_);
    if (n_rows == 0) return;
    std::vector<int64_t> uniq_miss_ids;
    std::vector<size_t> miss_pos;
    std::vector<uint32_t> miss_uniq_idx;
    bool sorted_misses = false;
    if (n_rows >= 512) {
        std::vector<std::pair<int64_t, uint32_t>> raw_misses;
        raw_misses.reserve(n_rows);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (size_t r = 0; r < n_rows; ++r) {
                const int64_t key = indices[r];
                auto it = cache_index_.find(key);
                if (it != cache_index_.end()) {
                    const uint32_t slot = it->second;
                    if (slot < cache_ref_.size()) cache_ref_[slot] = 1;
                    std::memcpy(out_raw.data() + r * row_stride_,
                                cache_slab_.data() + static_cast<size_t>(slot) * row_stride_, row_stride_);
                } else {
                    raw_misses.emplace_back(key, static_cast<uint32_t>(r));
                }
            }
        }
        if (raw_misses.empty()) return;
        std::sort(raw_misses.begin(), raw_misses.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        uniq_miss_ids.reserve(raw_misses.size());
        miss_pos.resize(raw_misses.size());
        miss_uniq_idx.resize(raw_misses.size());
        for (size_t i = 0; i < raw_misses.size(); ++i) {
            if (i == 0 || raw_misses[i].first != raw_misses[i - 1].first) {
                uniq_miss_ids.push_back(raw_misses[i].first);
            }
            miss_pos[i] = raw_misses[i].second;
            miss_uniq_idx[i] = static_cast<uint32_t>(uniq_miss_ids.size() - 1);
        }
        sorted_misses = true;
    } else {
        uniq_miss_ids.reserve(n_rows);
        miss_pos.reserve(n_rows);
        miss_uniq_idx.reserve(n_rows);
        std::unordered_map<int64_t, uint32_t> seen_miss;
        seen_miss.reserve(n_rows);
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (size_t r = 0; r < n_rows; ++r) {
            int64_t key = indices[r];
            auto it = cache_index_.find(key);
            if (it != cache_index_.end()) {
                uint32_t slot = it->second;
                if (slot < cache_ref_.size()) cache_ref_[slot] = 1;
                std::memcpy(out_raw.data() + r * row_stride_,
                            cache_slab_.data() + static_cast<size_t>(slot) * row_stride_, row_stride_);
            } else {
                auto [sit, inserted] = seen_miss.emplace(key, static_cast<uint32_t>(uniq_miss_ids.size()));
                if (inserted) uniq_miss_ids.push_back(key);
                miss_pos.push_back(r);
                miss_uniq_idx.push_back(sit->second);
            }
        }
    }
    if (uniq_miss_ids.empty()) return;
    std::vector<uint8_t> miss_raw;
    std::vector<uint8_t> ok_mask;
    fetch_misses_parallel(uniq_miss_ids, miss_raw, ok_mask, sorted_misses);
    for (size_t i = 0; i < miss_pos.size(); ++i) {
        std::memcpy(out_raw.data() + miss_pos[i] * row_stride_,
                    miss_raw.data() + static_cast<size_t>(miss_uniq_idx[i]) * row_stride_,
                    row_stride_);
    }
    if (max_cache_rows_ > 0) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (size_t i = 0; i < uniq_miss_ids.size(); ++i) {
            if (!ok_mask[i]) continue;  // Never poison cache with failed/short/out-of-range reads!
            int64_t key = uniq_miss_ids[i];
            if (key < 0 || static_cast<uint64_t>(key) >= num_embeddings_) continue;
            if (cache_index_.find(key) == cache_index_.end()) {
                // Clock (Second-Chance LRU): skip hot entries once before evicting.
                while (cache_keys_[ring_cursor_] >= 0 && cache_ref_[ring_cursor_] != 0) {
                    cache_ref_[ring_cursor_] = 0;
                    ring_cursor_ = (ring_cursor_ + 1) % max_cache_rows_;
                }
                uint32_t slot = static_cast<uint32_t>(ring_cursor_);
                int64_t old_key = cache_keys_[slot];
                if (old_key >= 0) cache_index_.erase(old_key);
                cache_keys_[slot] = key;
                cache_ref_[slot] = 1;
                std::memcpy(cache_slab_.data() + static_cast<size_t>(slot) * row_stride_,
                            miss_raw.data() + i * row_stride_, row_stride_);
                cache_index_.emplace(key, slot);
                ring_cursor_ = (ring_cursor_ + 1) % max_cache_rows_;
            }
        }
    }
}

void EngramTableNVMe::lookup_f32(const int64_t* indices, size_t n_rows, float* out_f32) {
    const float* lut = fp8_e4m3_lut();
    const uint32_t n_blocks = head_dim_ / block_size_;
    std::vector<uint8_t> raw;
    lookup_raw_batch(indices, n_rows, raw);
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* w = raw.data() + r * row_stride_;
        const uint8_t* s = w + head_dim_;
        float* dst = out_f32 + r * head_dim_;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            float sc = ue8m0_to_f32(s[b]);
            const uint32_t base = b * block_size_;
            for (uint32_t j = 0; j < block_size_; ++j) {
                dst[base + j] = lut[w[base + j]] * sc;
            }
        }
    }
}

void EngramTableNVMe::dequant_raw_to_bf16_batch(const uint8_t* raw, size_t n_rows, uint16_t* out_bf16) {
    if (n_rows == 0) return;
    const float* lut = fp8_e4m3_lut();
    if (n_rows >= 2048) {
        std::lock_guard<std::mutex> dlk(dispatch_mu_);
        std::unique_lock<std::mutex> lk(pool_mu_);
        if (!pool_stop_ && !workers_.empty()) {
            job_ids_ = nullptr;
            job_order_ = nullptr;
            job_raw_ = const_cast<uint8_t*>(raw);
            job_ok_ = nullptr;
            job_bf16_out_ = out_bf16;
            job_count_ = n_rows;
            pool_active_ = std::min(kFastPoolWorkers, workers_.size());
            pool_pending_ = pool_active_;
            ++pool_gen_fast_;
            pool_cv_fast_.notify_all();
            pool_done_cv_.wait(lk, [&]() { return pool_pending_ == 0 || pool_stop_; });
            job_raw_ = nullptr;
            job_bf16_out_ = nullptr;
            job_count_ = 0;
            return;
        }
    }
    const uint32_t n_blocks = head_dim_ / block_size_;
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* w = raw + r * row_stride_;
        const uint8_t* s = w + head_dim_;
        uint16_t* dst = out_bf16 + r * head_dim_;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            float sc = ue8m0_to_f32(s[b]);
            const uint32_t base = b * block_size_;
            for (uint32_t j = 0; j < block_size_; ++j) {
                float v = lut[w[base + j]] * sc;
                uint32_t u;
                std::memcpy(&u, &v, 4);
                dst[base + j] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
        }
    }
}

void EngramTableNVMe::lookup_bf16(const int64_t* indices, size_t n_rows, uint16_t* out_bf16) {
    std::vector<uint8_t> raw;
    lookup_raw_batch(indices, n_rows, raw);
    dequant_raw_to_bf16_batch(raw.data(), n_rows, out_bf16);
}

bool EngramHasher::is_prime(int64_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    if (n % 3 == 0) return n == 3;
    for (int64_t i = 5; i * i <= n; i += 6) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
    }
    return true;
}

int64_t EngramHasher::next_prime(int64_t start, const std::unordered_map<int64_t, bool>& seen) {
    int64_t c = start + 1;
    while (!is_prime(c) || seen.find(c) != seen.end()) ++c;
    return c;
}

void EngramHasher::init(const ModelConfig& cfg,
                        std::vector<int32_t> compressed_token_map,
                        std::vector<std::vector<int64_t>> multipliers) {
    max_ngram_size_ = cfg.engram_max_ngram_size;
    n_heads_ = cfg.engram_n_heads;
    layer_ids_ = cfg.engram_layer_ids;
    token_map_ = std::move(compressed_token_map);
    pad_id_ = (cfg.engram_pad_token_id >= 0 &&
               cfg.engram_pad_token_id < static_cast<int>(token_map_.size()))
                  ? token_map_[cfg.engram_pad_token_id]
                  : cfg.engram_pad_token_id;
    multipliers_ = std::move(multipliers);

    // Exact prime sequence matching official inference/engram.py EngramLayout.from_args
    primes_.clear();
    offsets_.clear();
    std::unordered_map<int64_t, bool> seen;
    for (size_t li = 0; li < layer_ids_.size(); ++li) {
        std::vector<std::vector<int64_t>> per_ngram;
        std::vector<int64_t> flat_primes;
        for (int ng = 0; ng < max_ngram_size_ - 1; ++ng) {
            std::vector<int64_t> sizes;
            int64_t cur = cfg.engram_vocab_size - 1;
            for (int h = 0; h < n_heads_; ++h) {
                cur = next_prime(cur, seen);
                seen[cur] = true;
                sizes.push_back(cur);
                flat_primes.push_back(cur);
            }
            per_ngram.push_back(std::move(sizes));
        }
        primes_.push_back(std::move(per_ngram));

        std::vector<int64_t> offs(flat_primes.size(), 0);
        int64_t acc = 0;
        for (size_t c = 0; c < flat_primes.size(); ++c) {
            offs[c] = acc;
            acc += flat_primes[c];
        }
        offsets_.push_back(std::move(offs));
    }
}

bool EngramHasher::load_meta_bin(const ModelConfig& cfg, const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    auto read_all = [&](void* dst, size_t n) -> bool {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::read(fd, p + done, n - done);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    };
#pragma pack(push, 1)
    struct MetaHdr { char magic[8]; uint32_t vocab_size; uint32_t n_layers; uint32_t max_ngram; uint32_t comp_vocab; } hdr{};
#pragma pack(pop)
    static_assert(sizeof(MetaHdr) == 24, "SPKM0001 header must be 24 bytes");
    bool ok = read_all(&hdr, sizeof(hdr)) &&
              std::memcmp(hdr.magic, "SPKM0001", 8) == 0 &&
              hdr.vocab_size == static_cast<uint32_t>(cfg.vocab_size) &&
              hdr.n_layers == static_cast<uint32_t>(cfg.engram_layer_ids.size()) &&
              hdr.max_ngram == static_cast<uint32_t>(cfg.engram_max_ngram_size) &&
              (cfg.engram_compressed_vocab_size <= 0 ||
               hdr.comp_vocab == static_cast<uint32_t>(cfg.engram_compressed_vocab_size));
    std::vector<int32_t> tmap;
    std::vector<int64_t> mflat;
    if (ok) {
        tmap.resize(hdr.vocab_size);
        mflat.resize(static_cast<size_t>(hdr.n_layers) * hdr.max_ngram);
        ok = read_all(tmap.data(), tmap.size() * sizeof(int32_t)) &&
             read_all(mflat.data(), mflat.size() * sizeof(int64_t));
    }
    ::close(fd);
    if (!ok) return false;
    std::vector<std::vector<int64_t>> mults(hdr.n_layers, std::vector<int64_t>(hdr.max_ngram));
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        for (uint32_t j = 0; j < hdr.max_ngram; ++j) {
            mults[l][j] = mflat[static_cast<size_t>(l) * hdr.max_ngram + j];
        }
    }
    init(cfg, std::move(tmap), std::move(mults));
    return true;
}

void EngramHasher::init_default(const ModelConfig& cfg) {
    std::vector<int32_t> tmap(cfg.vocab_size);
    for (int i = 0; i < cfg.vocab_size; ++i) {
        tmap[i] = (cfg.engram_compressed_vocab_size > 0) ? (i % cfg.engram_compressed_vocab_size) : i;
    }
    std::vector<std::vector<int64_t>> mults;
    for (int lid : cfg.engram_layer_ids) {
        std::vector<int64_t> row(cfg.engram_max_ngram_size);
        uint64_t state = 10007ULL * static_cast<uint64_t>(lid) + 1ULL;
        for (int j = 0; j < cfg.engram_max_ngram_size; ++j) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            int64_t bound = std::max<int64_t>(1, (INT64_MAX / std::max(1, cfg.engram_compressed_vocab_size)) / 2);
            row[j] = static_cast<int64_t>(state % static_cast<uint64_t>(bound)) * 2 + 1;
        }
        mults.push_back(std::move(row));
    }
    init(cfg, std::move(tmap), std::move(mults));
}

void EngramHasher::compute_hashes(int engram_layer_idx,
                                  const std::vector<int32_t>& token_history,
                                  int start_pos,
                                  int seqlen,
                                  std::vector<int64_t>& out_hash_ids,
                                  const std::vector<uint8_t>* image_mask_history) const {
    if (engram_layer_idx < 0 || engram_layer_idx >= static_cast<int>(multipliers_.size())) {
        throw std::out_of_range("EngramHasher::compute_hashes invalid engram_layer_idx");
    }
    const int ncols = n_hash_cols();
    out_hash_ids.resize(static_cast<size_t>(seqlen) * ncols);
    const auto& mult = multipliers_[engram_layer_idx];
    const auto& layer_primes = primes_[engram_layer_idx];
    const auto& layer_offs = offsets_[engram_layer_idx];

    for (int s = 0; s < seqlen; ++s) {
        int pos = start_pos + s;
        int64_t rolling = 0;
        int col = 0;
        bool blocked = false;
        for (int shift = 0; shift < max_ngram_size_; ++shift) {
            int32_t tok = pad_id_;
            if (!blocked && pos >= shift && (pos - shift) < static_cast<int>(token_history.size())) {
                int p_idx = pos - shift;
                bool is_img = (image_mask_history != nullptr &&
                               p_idx < static_cast<int>(image_mask_history->size()) &&
                               (*image_mask_history)[p_idx] != 0);
                int32_t raw_id = token_history[p_idx];
                if (is_img || raw_id < 0 || raw_id >= static_cast<int32_t>(token_map_.size())) {
                    blocked = true;
                } else {
                    tok = token_map_[raw_id];
                }
            } else {
                blocked = true;
            }
            uint64_t prod_u = static_cast<uint64_t>(static_cast<int64_t>(tok)) *
                              static_cast<uint64_t>(mult[shift]);
            int64_t prod = static_cast<int64_t>(prod_u);
            if (shift == 0) {
                rolling = prod;
            } else {
                rolling ^= prod;
                for (int h = 0; h < n_heads_; ++h) {
                    int64_t p = layer_primes[shift - 1][h];
                    int64_t rem = rolling % p;
                    if (rem < 0) rem += p;  // Python % semantics for negative int64 XOR results
                    out_hash_ids[static_cast<size_t>(s) * ncols + col] = rem + layer_offs[col];
                    ++col;
                }
            }
        }
    }
}

}  // namespace spark
