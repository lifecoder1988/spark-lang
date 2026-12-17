#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "spark/config.hpp"

namespace spark {

// Unified multi-rank collective communicator supporting N = 1, 2, 3 DGX Sparks.
// Production backend: native libibverbs ConnectX-7 RoCE v2 RDMA (pre-registered MRs).
// Dev/Fallback backend: TCP Socket ring/mesh AllReduce.
class Communicator {
public:
    virtual ~Communicator() = default;

    virtual int rank() const = 0;
    virtual int world_size() const = 0;
    virtual std::string backend_name() const = 0;

    // In-place FP32 sum AllReduce on device or unified pointer.
    virtual void all_reduce_sum_f32(float* buf, size_t count, cudaStream_t stream) = 0;

    // In-place FP32 sum AllReduce directly on host memory (zero CUDA context required).
    virtual void all_reduce_sum_f32_host(float* buf, size_t count) = 0;

    // In-place BF16 sum AllReduce (accumulated in FP32 to avoid precision loss).
    virtual void all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream) = 0;

    // AllGather FP32 slices: sendbuf [local_count] -> recvbuf [world_size * local_count] (or variable counts).
    virtual void all_gather_f32(const float* sendbuf, float* recvbuf, size_t local_count, cudaStream_t stream) = 0;

    // AllGather tiny host-memory slices (e.g. 8-byte GPU argmax pairs via RDMA inline, zero CUDA sync).
    virtual void all_gather_bytes_host(const void* sendbuf, void* recvbuf, size_t local_bytes) = 0;

    // Broadcast int32 tokens from root rank 0 to all ranks.
    virtual void broadcast_i32(int32_t* buf, size_t count, int root, cudaStream_t stream) = 0;

    // Broadcast control-plane bytes on host memory from root rank to all ranks.
    // Uses OS poll() with zero CPU spin and no idle timeout; throws on peer disconnect/error.
    virtual void broadcast_ctrl_bytes_host(void* buf, size_t bytes, int root) = 0;

    virtual void barrier() = 0;
};

std::unique_ptr<Communicator> create_communicator(const TopologyConfig& topo);

// Cross-rank verification via Communicator::all_gather_bytes_host; throws on any rank hash mismatch.
void verify_cluster_consistency(Communicator& comm, uint64_t config_hash);

}  // namespace spark
