#include "engram_uring.hpp"
#include "spark/engram.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

namespace spark {

namespace {

constexpr size_t kUringSlotBytes = 8192;

inline uint64_t compute_barrett_recip(uint64_t p) noexcept {
    if (p <= 1ULL) return 0ULL;
    return static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / p);
}

inline int64_t fast_py_mod_i64(int64_t rolling, int64_t p, uint64_t recip) noexcept {
    const uint64_t pu = static_cast<uint64_t>(p);
    auto umod = [pu, recip](uint64_t x) noexcept -> uint64_t {
        const uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * recip) >> 64);
        uint64_t r = x - q * pu;
        if (r >= pu) r -= pu;
        if (r >= pu) r -= pu;
        return r;
    };
    if (rolling >= 0) {
        return static_cast<int64_t>(umod(static_cast<uint64_t>(rolling)));
    }
    const uint64_t ax = 0ULL - static_cast<uint64_t>(rolling);
    const uint64_t ar = umod(ax);
    return (ar == 0ULL) ? 0LL : static_cast<int64_t>(pu - ar);
}

}  // namespace

EngramIoUring::~EngramIoUring() {
    close();
}

void EngramIoUring::close() {
#if defined(__linux__)
    if (registered_bufs_ && ring_fd_ >= 0) {
        ::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        registered_bufs_ = false;
    }
    if (sqes_ && sqes_ != MAP_FAILED) ::munmap(sqes_, sqes_sz_);
    if (cq_ring_ && cq_ring_ != MAP_FAILED && cq_ring_ != sq_ring_) ::munmap(cq_ring_, cq_ring_sz_);
    if (sq_ring_ && sq_ring_ != MAP_FAILED) ::munmap(sq_ring_, sq_ring_sz_);
    if (ring_fd_ >= 0) ::close(ring_fd_);
#endif
    if (bounce_slab_) {
        std::free(bounce_slab_);
        bounce_slab_ = nullptr;
    }
    ring_fd_ = -1;
    file_fd_ = -1;
    use_direct_ = false;
    registered_bufs_ = false;
    qdepth_ = 0;
    sq_ring_ = cq_ring_ = sqes_ = cqes_ = nullptr;
    sq_ring_sz_ = cq_ring_sz_ = sqes_sz_ = 0;
    sq_head_ = sq_tail_ = sq_mask_ = sq_array_ = cq_head_ = cq_tail_ = cq_mask_ = nullptr;
}

bool EngramIoUring::open(int fd,
                         bool use_direct,
                         uint64_t direct_limit,
                         uint64_t data_offset,
                         uint32_t row_stride,
                         uint64_t num_embeddings,
                         uint32_t queue_depth) {
    close();
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    if (fd < 0 || row_stride == 0 || row_stride > 4096 || queue_depth == 0) return false;
    io_uring_params params{};
    long rfd = ::syscall(__NR_io_uring_setup, queue_depth, &params);
    if (rfd < 0) return false;

    ring_fd_ = static_cast<int>(rfd);
    file_fd_ = fd;
    use_direct_ = use_direct;
    direct_limit_ = direct_limit;
    data_offset_ = data_offset;
    row_stride_ = row_stride;
    num_embeddings_ = num_embeddings;
    qdepth_ = std::min(queue_depth, params.sq_entries);

    sq_ring_sz_ = params.sq_off.array + static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
    cq_ring_sz_ = params.cq_off.cqes + static_cast<size_t>(params.cq_entries) * sizeof(io_uring_cqe);
    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        size_t max_sz = std::max(sq_ring_sz_, cq_ring_sz_);
        sq_ring_sz_ = cq_ring_sz_ = max_sz;
    }
    sq_ring_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                      ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ring_ == MAP_FAILED) { sq_ring_ = nullptr; close(); return false; }
    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        cq_ring_ = sq_ring_;
    } else {
        cq_ring_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          ring_fd_, IORING_OFF_CQ_RING);
        if (cq_ring_ == MAP_FAILED) { cq_ring_ = nullptr; close(); return false; }
    }
    sqes_sz_ = static_cast<size_t>(params.sq_entries) * sizeof(io_uring_sqe);
    sqes_ = ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   ring_fd_, IORING_OFF_SQES);
    if (sqes_ == MAP_FAILED) { sqes_ = nullptr; close(); return false; }

    auto* sqb = static_cast<uint8_t*>(sq_ring_);
    auto* cqb = static_cast<uint8_t*>(cq_ring_);
    sq_head_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.head);
    sq_tail_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.tail);
    sq_mask_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<uint32_t*>(sqb + params.sq_off.array);
    cq_head_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.head);
    cq_tail_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.tail);
    cq_mask_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.ring_mask);
    cqes_     = cqb + params.cq_off.cqes;

    void* raw_slab = nullptr;
    if (::posix_memalign(&raw_slab, 4096, static_cast<size_t>(qdepth_) * kUringSlotBytes) != 0 || !raw_slab) {
        close();
        return false;
    }
    bounce_slab_ = static_cast<uint8_t*>(raw_slab);
    std::memset(bounce_slab_, 0, static_cast<size_t>(qdepth_) * kUringSlotBytes);

    std::vector<iovec> iovs(qdepth_);
    for (uint32_t i = 0; i < qdepth_; ++i) {
        iovs[i].iov_base = bounce_slab_ + static_cast<size_t>(i) * kUringSlotBytes;
        iovs[i].iov_len = kUringSlotBytes;
    }
    if (::syscall(__NR_io_uring_register, ring_fd_, IORING_REGISTER_BUFFERS, iovs.data(), qdepth_) == 0) {
        registered_bufs_ = true;
    }
    return true;
#else
    (void)fd; (void)use_direct; (void)direct_limit; (void)data_offset;
    (void)row_stride; (void)num_embeddings; (void)queue_depth;
    return false;
#endif
}

bool EngramIoUring::fetch_batch(const int64_t* ids,
                                const uint32_t* order,
                                size_t n,
                                uint8_t* raw_out,
                                uint8_t* ok_out) {
#if defined(__linux__) && defined(__NR_io_uring_enter)
    if (ring_fd_ < 0 || qdepth_ == 0 || n == 0) return false;
    if (use_direct_) {
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = order ? static_cast<size_t>(order[i]) : i;
            const int64_t idx = ids[pos];
            if (idx < 0 || static_cast<uint64_t>(idx) >= num_embeddings_) continue;
            const uint64_t off = data_offset_ + static_cast<uint64_t>(idx) * row_stride_;
            const uint64_t aoff = off & ~4095ULL;
            const size_t in = static_cast<size_t>(off - aoff);
            const size_t len = (in + row_stride_ <= 4096) ? 4096 : 8192;
            if (aoff + len > direct_limit_) return false;  // Let caller handle tail page
        }
    }

    auto* sqe_arr = static_cast<io_uring_sqe*>(sqes_);
    auto* cqe_arr = static_cast<io_uring_cqe*>(cqes_);
    const uint32_t smask = *sq_mask_;
    const uint32_t cmask = *cq_mask_;

    std::vector<size_t> slot_pos(qdepth_, 0);
    std::vector<size_t> slot_in(qdepth_, 0);

    size_t cursor = 0;
    while (cursor < n) {
        uint32_t submitted = 0;
        uint32_t tail = *sq_tail_;
        while (cursor < n && submitted < qdepth_) {
            const size_t pos = order ? static_cast<size_t>(order[cursor]) : cursor;
            ++cursor;
            const int64_t idx = ids[pos];
            if (idx < 0 || static_cast<uint64_t>(idx) >= num_embeddings_) {
                std::memset(raw_out + pos * row_stride_, 0, row_stride_);
                if (ok_out) ok_out[pos] = 0;
                continue;
            }
            const uint64_t off = data_offset_ + static_cast<uint64_t>(idx) * row_stride_;
            const uint64_t read_off = use_direct_ ? (off & ~4095ULL) : off;
            const size_t in = use_direct_ ? static_cast<size_t>(off - read_off) : 0u;
            const uint32_t read_len = use_direct_
                                          ? ((in + row_stride_ <= 4096) ? 4096u : 8192u)
                                          : row_stride_;
            const uint32_t slot = submitted;
            slot_pos[slot] = pos;
            slot_in[slot] = in;

            const uint32_t sq_idx = tail & smask;
            io_uring_sqe& sqe = sqe_arr[sq_idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = registered_bufs_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe.fd = file_fd_;
            sqe.off = read_off;
            sqe.addr = reinterpret_cast<uintptr_t>(bounce_slab_ + static_cast<size_t>(slot) * kUringSlotBytes);
            sqe.len = read_len;
            sqe.buf_index = registered_bufs_ ? static_cast<uint16_t>(slot) : 0u;
            sqe.user_data = static_cast<uint64_t>(slot);
            sq_array_[sq_idx] = sq_idx;
            ++tail;
            ++submitted;
        }
        if (submitted == 0) continue;

        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
        uint32_t to_submit = submitted;
        uint32_t reaped = 0;
        while (reaped < submitted) {
            const uint32_t need = submitted - reaped;
            long ret = ::syscall(__NR_io_uring_enter, ring_fd_, to_submit, need,
                                 IORING_ENTER_GETEVENTS, nullptr, 0);
            if (ret < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            to_submit = (static_cast<uint32_t>(ret) >= to_submit) ? 0u : (to_submit - static_cast<uint32_t>(ret));
            uint32_t chead = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (chead != ctail) {
                const io_uring_cqe& cqe = cqe_arr[chead & cmask];
                const uint32_t slot = static_cast<uint32_t>(cqe.user_data);
                const size_t pos = slot_pos[slot];
                const size_t in = slot_in[slot];
                if (cqe.res >= static_cast<int32_t>(in + row_stride_)) {
                    std::memcpy(raw_out + pos * row_stride_,
                                bounce_slab_ + static_cast<size_t>(slot) * kUringSlotBytes + in,
                                row_stride_);
                    if (ok_out) ok_out[pos] = 1;
                } else {
                    std::memset(raw_out + pos * row_stride_, 0, row_stride_);
                    if (ok_out) ok_out[pos] = 0;
                }
                ++chead;
                ++reaped;
            }
            __atomic_store_n(cq_head_, chead, __ATOMIC_RELEASE);
        }
    }
    return true;
#else
    (void)ids; (void)order; (void)n; (void)raw_out; (void)ok_out;
    return false;
#endif
}

// ============================================================================
// EngramHasher (128-bit Barrett fast modulo + sharded column hashing)
// ============================================================================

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

    primes_.clear();
    prime_recips_.clear();
    offsets_.clear();
    std::unordered_map<int64_t, bool> seen;
    for (size_t li = 0; li < layer_ids_.size(); ++li) {
        std::vector<std::vector<int64_t>> per_ngram;
        std::vector<std::vector<uint64_t>> per_recip;
        std::vector<int64_t> flat_primes;
        for (int ng = 0; ng < max_ngram_size_ - 1; ++ng) {
            std::vector<int64_t> sizes;
            std::vector<uint64_t> recips;
            int64_t cur = cfg.engram_vocab_size - 1;
            for (int h = 0; h < n_heads_; ++h) {
                cur = next_prime(cur, seen);
                seen[cur] = true;
                sizes.push_back(cur);
                recips.push_back(compute_barrett_recip(static_cast<uint64_t>(cur)));
                flat_primes.push_back(cur);
            }
            per_ngram.push_back(std::move(sizes));
            per_recip.push_back(std::move(recips));
        }
        primes_.push_back(std::move(per_ngram));
        prime_recips_.push_back(std::move(per_recip));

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

void EngramHasher::compute_hashes_sharded(int engram_layer_idx,
                                          const std::vector<int32_t>& token_history,
                                          int start_pos,
                                          int seqlen,
                                          int col_start,
                                          int local_cols,
                                          std::vector<int64_t>& out_hash_ids,
                                          const std::vector<uint8_t>* image_mask_history) const {
    if (engram_layer_idx < 0 || engram_layer_idx >= static_cast<int>(multipliers_.size())) {
        throw std::out_of_range("EngramHasher::compute_hashes invalid engram_layer_idx");
    }
    const int ncols = n_hash_cols();
    if (col_start < 0 || local_cols < 0 || col_start + local_cols > ncols) {
        throw std::out_of_range("EngramHasher::compute_hashes_sharded invalid column range");
    }
    const int col_end = col_start + local_cols;
    out_hash_ids.resize(static_cast<size_t>(seqlen) * static_cast<size_t>(local_cols));
    if (seqlen == 0 || local_cols == 0) return;

    const auto& mult = multipliers_[engram_layer_idx];
    const auto& layer_primes = primes_[engram_layer_idx];
    const auto& layer_recips = prime_recips_[engram_layer_idx];
    const auto& layer_offs = offsets_[engram_layer_idx];
    const int max_shift_needed = 1 + ((col_end - 1) / n_heads_);

    for (int s = 0; s < seqlen; ++s) {
        const int pos = start_pos + s;
        int64_t rolling = 0;
        bool blocked = false;
        int64_t* row_out = out_hash_ids.data() + static_cast<size_t>(s) * static_cast<size_t>(local_cols);
        for (int shift = 0; shift <= max_shift_needed; ++shift) {
            int32_t tok = pad_id_;
            if (!blocked && pos >= shift && (pos - shift) < static_cast<int>(token_history.size())) {
                const int p_idx = pos - shift;
                const bool is_img = (image_mask_history != nullptr &&
                                     p_idx < static_cast<int>(image_mask_history->size()) &&
                                     (*image_mask_history)[p_idx] != 0);
                const int32_t raw_id = token_history[p_idx];
                if (is_img || raw_id < 0 || raw_id >= static_cast<int32_t>(token_map_.size())) {
                    blocked = true;
                } else {
                    tok = token_map_[raw_id];
                }
            } else {
                blocked = true;
            }
            const uint64_t prod_u = static_cast<uint64_t>(static_cast<int64_t>(tok)) *
                                    static_cast<uint64_t>(mult[shift]);
            const int64_t prod = static_cast<int64_t>(prod_u);
            if (shift == 0) {
                rolling = prod;
            } else {
                rolling ^= prod;
                const int base_col = (shift - 1) * n_heads_;
                const int h0 = std::max(0, col_start - base_col);
                const int h1 = std::min(n_heads_, col_end - base_col);
                for (int h = h0; h < h1; ++h) {
                    const int col = base_col + h;
                    const int64_t p = layer_primes[shift - 1][h];
                    const int64_t rem = fast_py_mod_i64(rolling, p, layer_recips[shift - 1][h]);
                    row_out[col - col_start] = rem + layer_offs[col];
                }
            }
        }
    }
}

void EngramHasher::compute_hashes(int engram_layer_idx,
                                  const std::vector<int32_t>& token_history,
                                  int start_pos,
                                  int seqlen,
                                  std::vector<int64_t>& out_hash_ids,
                                  const std::vector<uint8_t>* image_mask_history) const {
    compute_hashes_sharded(engram_layer_idx, token_history, start_pos, seqlen,
                           0, n_hash_cols(), out_hash_ids, image_mask_history);
}

}  // namespace spark
