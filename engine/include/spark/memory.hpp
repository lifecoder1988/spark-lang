#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace spark {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error at ") + file + ":" + std::to_string(line) +
            " (" + expr + "): " + cudaGetErrorString(err));
    }
}

#define SPARK_CUDA_CHECK(expr) ::spark::cuda_check((expr), #expr, __FILE__, __LINE__)
#ifndef SPARK_KERNEL_CHECK
#define SPARK_KERNEL_CHECK() SPARK_CUDA_CHECK(::cudaGetLastError())
#endif

// Unified / Device RAII buffer optimized for NVIDIA GB10 unified memory.
// Supports both cudaMalloc (fast device-local pages) and cudaMallocManaged (zero-copy CPU/GPU).
class GpuBuffer {
public:
    GpuBuffer() = default;
    explicit GpuBuffer(size_t bytes, bool managed = false) { allocate(bytes, managed); }
    ~GpuBuffer() { release(); }

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    GpuBuffer(GpuBuffer&& other) noexcept
        : ptr_(other.ptr_),
          bytes_(other.bytes_),
          requested_bytes_(other.requested_bytes_),
          managed_(other.managed_) {
        other.ptr_ = nullptr;
        other.bytes_ = 0;
        other.requested_bytes_ = 0;
        other.managed_ = false;
    }

    GpuBuffer& operator=(GpuBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            bytes_ = other.bytes_;
            requested_bytes_ = other.requested_bytes_;
            managed_ = other.managed_;
            other.ptr_ = nullptr;
            other.bytes_ = 0;
            other.requested_bytes_ = 0;
            other.managed_ = false;
        }
        return *this;
    }

    void allocate(size_t bytes, bool managed = false) {
        release();
        if (bytes == 0) return;
        if (bytes > SIZE_MAX - 255ULL) {
            throw std::overflow_error("GpuBuffer::allocate byte size overflow");
        }
        // Align up to 256 bytes for vectorized 128-bit CUDA loads
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        void* tmp = nullptr;
        if (managed) {
            SPARK_CUDA_CHECK(cudaMallocManaged(&tmp, aligned));
        } else {
            SPARK_CUDA_CHECK(cudaMalloc(&tmp, aligned));
        }
        ptr_ = tmp;
        bytes_ = aligned;
        requested_bytes_ = bytes;
        managed_ = managed;
    }

    void zero(cudaStream_t stream = nullptr) {
        if (ptr_ && bytes_) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
        }
    }

    void release() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            bytes_ = 0;
            requested_bytes_ = 0;
            managed_ = false;
        }
    }

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    template <typename T> T* as() { return static_cast<T*>(ptr_); }
    template <typename T> const T* as() const { return static_cast<const T*>(ptr_); }
    // Physical 256B-aligned allocation capacity (NEVER pass directly to host<->device cudaMemcpy!).
    size_t bytes() const { return bytes_; }
    size_t aligned_capacity_bytes() const { return bytes_; }
    // Exact unaligned byte count requested at allocate() time (safe for host<->device cudaMemcpy).
    size_t requested_bytes() const { return requested_bytes_; }
    bool managed() const { return managed_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    size_t requested_bytes_ = 0;
    bool managed_ = false;
};

// Linear bump-allocator scratchpad arena for zero-malloc per-step activations.
class ScratchArena {
public:
    explicit ScratchArena(size_t capacity_bytes = 0) {
        if (capacity_bytes > 0) reserve(capacity_bytes);
    }

    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;
    ScratchArena(ScratchArena&& other) noexcept
        : buf_(std::move(other.buf_)), offset_(other.offset_) {
        other.offset_ = 0;
    }
    ScratchArena& operator=(ScratchArena&& other) noexcept {
        if (this != &other) {
            buf_ = std::move(other.buf_);
            offset_ = other.offset_;
            other.offset_ = 0;
        }
        return *this;
    }

    void reserve(size_t capacity_bytes) {
        buf_.allocate(capacity_bytes, false);
        offset_ = 0;
    }

    void reset() { offset_ = 0; }
    size_t mark() const { return offset_; }
    void restore(size_t m) {
        if (m > buf_.bytes()) {
            throw std::out_of_range("ScratchArena::restore mark exceeds capacity");
        }
        offset_ = m;
    }

    template <typename T>
    T* alloc(size_t count) {
        if (count > SIZE_MAX / sizeof(T)) {
            throw std::overflow_error("ScratchArena::alloc count overflow");
        }
        size_t need = count * sizeof(T);
        if (offset_ > SIZE_MAX - 255ULL) {
            throw std::overflow_error("ScratchArena::alloc offset overflow");
        }
        size_t aligned_off = (offset_ + 255ULL) & ~255ULL;
        if (aligned_off > buf_.bytes() || need > buf_.bytes() - aligned_off) {
            throw std::runtime_error("ScratchArena OOM: requested " + std::to_string(need) + " bytes");
        }
        T* out = reinterpret_cast<T*>(static_cast<uint8_t*>(buf_.data()) + aligned_off);
        offset_ = aligned_off + need;
        return out;
    }

    size_t used() const { return offset_; }
    size_t capacity() const { return buf_.bytes(); }

private:
    GpuBuffer buf_;
    size_t offset_ = 0;
};

}  // namespace spark
