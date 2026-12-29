#pragma once

#include <cstddef>
#include <cstdint>

namespace spark {

// Raw Linux io_uring batch NVMe reader (zero external liburing dependency, pure CPU, zero CUDA).
// Falls back cleanly (open() returns false) on non-Linux hosts or kernels restricting io_uring.
class EngramIoUring {
public:
    EngramIoUring() = default;
    ~EngramIoUring();

    EngramIoUring(const EngramIoUring&) = delete;
    EngramIoUring& operator=(const EngramIoUring&) = delete;

    bool open(int fd,
              bool use_direct,
              uint64_t direct_limit,
              uint64_t data_offset,
              uint32_t row_stride,
              uint64_t num_embeddings,
              uint32_t queue_depth = 128);
    void close();
    bool is_open() const noexcept { return ring_fd_ >= 0; }

    // Fetch up to `n` rows in batched io_uring waves (1 syscall per wave of up to queue_depth reads).
    // Returns false if any row requires buffered tail-page fallback or io_uring submission failed.
    bool fetch_batch(const int64_t* ids,
                     const uint32_t* order,
                     size_t n,
                     uint8_t* raw_out,
                     uint8_t* ok_out);

private:
    int ring_fd_ = -1;
    int file_fd_ = -1;
    bool use_direct_ = false;
    bool registered_bufs_ = false;
    uint64_t direct_limit_ = 0;
    uint64_t data_offset_ = 4096;
    uint32_t row_stride_ = 264;
    uint64_t num_embeddings_ = 0;
    uint32_t qdepth_ = 0;

    void* sq_ring_ = nullptr;
    size_t sq_ring_sz_ = 0;
    void* cq_ring_ = nullptr;
    size_t cq_ring_sz_ = 0;
    void* sqes_ = nullptr;
    size_t sqes_sz_ = 0;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_mask_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_mask_ = nullptr;
    void* cqes_ = nullptr;

    uint8_t* bounce_slab_ = nullptr;  // qdepth_ * 8192 bytes, 4096-byte aligned
};

}  // namespace spark
