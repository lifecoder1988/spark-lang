#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "spark/config.hpp"

namespace spark {

class EngramIoUring;

// Exact C++ port of DeepSeek-V4.1-Flash-1214 EngramLayout & NgramHashState.
// Keeps the 189 GiB Engram FP8 tables strictly on NVMe (.spke v1) with a bounded LRU row cache.
class EngramTableNVMe {
public:
    EngramTableNVMe() = default;
    ~EngramTableNVMe();

    EngramTableNVMe(const EngramTableNVMe&) = delete;
    EngramTableNVMe& operator=(const EngramTableNVMe&) = delete;

    void open(const std::string& spke_path, size_t max_cache_rows = 262144);
    void close();

    bool is_open() const { return fd_ >= 0; }
    bool is_mxfp8() const {
        return block_size_ == 32 && head_dim_ > 0 && (head_dim_ % 32) == 0 &&
               row_stride_ >= head_dim_ + (head_dim_ / 32);
    }
    uint64_t num_embeddings() const { return num_embeddings_; }
    uint32_t head_dim() const { return head_dim_; }
    uint64_t io_error_count() const { return io_errors_.load(std::memory_order_relaxed); }

    // Fetch `n_rows` dequantized FP32 rows (each length head_dim_) for `indices[0..n_rows-1]`.
    void lookup_f32(const int64_t* indices, size_t n_rows, float* out_f32);

    // Direct FP8 -> BF16 batch lookup (eliminates intermediate FP32 buffer & conversion pass).
    void lookup_bf16(const int64_t* indices, size_t n_rows, uint16_t* out_bf16);

    // Zero-dequant raw MXFP8 lookup: splits cached 264B rows directly into contiguous (E4M3, UE8M0).
    void lookup_raw_mxfp8(const int64_t* indices, size_t n_rows, uint8_t* out_fp8, uint8_t* out_sc);

private:
    struct UringDeleter { void operator()(EngramIoUring* p) const noexcept; };
    void ht_init(size_t max_rows);
    bool ht_find(int64_t key, uint32_t& out_slot) const noexcept;
    void ht_insert(int64_t key, uint32_t slot) noexcept;
    void ht_erase(int64_t key) noexcept;
    void start_pool(size_t n_workers);
    void stop_pool();
    bool pread_row_into(int64_t idx, uint8_t* dst, uint8_t* aligned_dbuf);
    void fetch_misses_parallel(const std::vector<int64_t>& miss_ids,
                               std::vector<uint8_t>& miss_raw,
                               std::vector<uint8_t>& ok_mask,
                               bool already_sorted = false);
    void lookup_raw_batch(const int64_t* indices, size_t n_rows, std::vector<uint8_t>& out_raw);
    void dequant_raw_to_bf16_batch(const uint8_t* raw, size_t n_rows, uint16_t* out_bf16);

    int fd_ = -1;
    int tail_fd_ = -1;
    bool use_direct_ = false;
    uint64_t direct_limit_ = 0;
    uint64_t num_embeddings_ = 0;
    uint32_t head_dim_ = 256;
    uint32_t block_size_ = 32;
    uint32_t row_stride_ = 264;
    uint64_t data_offset_ = 4096;
    std::atomic<uint64_t> buffered_bytes_since_fadvise_{0};
    std::atomic<uint64_t> io_errors_{0};

    // Flat contiguous Clock (Second-Chance LRU) cache slab with open-addressed power-of-2 hash table
    // (zero per-node malloc, backward-shift deletion).
    size_t max_cache_rows_ = 262144;
    size_t ring_cursor_ = 0;
    std::mutex cache_mu_;
    std::vector<uint8_t> cache_slab_;
    std::vector<int64_t> cache_keys_;
    std::vector<uint8_t> cache_ref_;
    std::vector<int64_t> ht_keys_;
    std::vector<uint32_t> ht_vals_;
    size_t ht_mask_ = 0;
    std::unique_ptr<EngramIoUring, UringDeleter> uring_;

    // Two-tier persistent worker pool for concurrent NVMe pread() (zero per-step std::thread spawn!):
    // - Small batches (<= 96 misses, Decode/Verify): wakes 48 fast workers so M=6 (6*8=48 misses) completes
    //   in ONE single NVMe wave (fully hidden behind Layer 0!).
    // - Large batches (> 96 misses, Prefill): wakes all 128 workers (~526K 4KB random IOPS!).
    static constexpr size_t kFastPoolWorkers = 48;
    static constexpr size_t kFullPoolWorkers = 128;
    std::mutex dispatch_mu_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_fast_;
    std::condition_variable pool_cv_big_;
    std::condition_variable pool_done_cv_;
    std::vector<std::thread> workers_;
    bool pool_stop_ = false;
    uint64_t pool_gen_fast_ = 0;
    uint64_t pool_gen_big_ = 0;
    size_t pool_active_ = 0;
    size_t pool_pending_ = 0;
    const int64_t* job_ids_ = nullptr;
    const uint32_t* job_order_ = nullptr;
    uint8_t* job_raw_ = nullptr;
    uint8_t* job_ok_ = nullptr;
    uint16_t* job_bf16_out_ = nullptr;
    size_t job_count_ = 0;
};

class EngramHasher {
public:
    EngramHasher() = default;

    // Initialize from ModelConfig + compressed token map (token_id -> compressed_id)
    // and exact hash multipliers (matching numpy PCG64 seed=10007*layer_id or loaded from manifest).
    void init(const ModelConfig& cfg,
              std::vector<int32_t> compressed_token_map,
              std::vector<std::vector<int64_t>> multipliers);

    // Load official compressed token map + PCG64 multipliers (SPKM0001 binary generated from engram.py).
    bool load_meta_bin(const ModelConfig& cfg, const std::string& path);

    // Build default synthetic map (identity mod compressed_vocab_size) for unit tests.
    void init_default(const ModelConfig& cfg);

    // Compute exact primes matching official engram.py: find_next_prime starting at engram_vocab_size - 1.
    static bool is_prime(int64_t n);
    static int64_t next_prime(int64_t start, const std::unordered_map<int64_t, bool>& seen);

    int n_layers() const { return static_cast<int>(layer_ids_.size()); }
    int n_hash_cols() const { return (max_ngram_size_ - 1) * n_heads_; }

    // Compute hash_ids [seqlen, n_hash_cols] for a given engram_layer_idx and token history.
    // Optional `image_mask_history`: when non-null and non-zero at a position, that position is treated as a
    // masked boundary (pad_id_) so image tokens take no part in n-grams (matching official engram.py).
    void compute_hashes(int engram_layer_idx,
                        const std::vector<int32_t>& token_history,
                        int start_pos,
                        int seqlen,
                        std::vector<int64_t>& out_hash_ids,
                        const std::vector<uint8_t>* image_mask_history = nullptr) const;

    // Sharded column-range hash computation (skips non-local columns on multi-rank clusters).
    void compute_hashes_sharded(int engram_layer_idx,
                                const std::vector<int32_t>& token_history,
                                int start_pos,
                                int seqlen,
                                int col_start,
                                int local_cols,
                                std::vector<int64_t>& out_hash_ids,
                                const std::vector<uint8_t>* image_mask_history = nullptr) const;

private:
    int max_ngram_size_ = 4;
    int n_heads_ = 8;
    int32_t pad_id_ = 2;
    std::vector<int> layer_ids_;
    std::vector<int32_t> token_map_;
    // primes_[layer][ngram_idx][head] and 128-bit Barrett reciprocals
    std::vector<std::vector<std::vector<int64_t>>> primes_;
    std::vector<std::vector<std::vector<uint64_t>>> prime_recips_;
    // offsets_[layer][col]
    std::vector<std::vector<int64_t>> offsets_;
    // multipliers_[layer][lookback]
    std::vector<std::vector<int64_t>> multipliers_;
};

}  // namespace spark
