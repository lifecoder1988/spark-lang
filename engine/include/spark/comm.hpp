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

    using AsyncCommHandle = uint64_t;

    // Enqueue asynchronous in-place BF16 sum AllReduce ordered after prior work on `compute_stream`.
    // Default implementation executes synchronously on `compute_stream` and returns 0.
    virtual AsyncCommHandle all_reduce_sum_bf16_async(uint16_t* buf, size_t count, cudaStream_t compute_stream) {
        all_reduce_sum_bf16(buf, count, compute_stream);
        return 0;
    }

    // Order subsequent work on `compute_stream` after completion of `handle` (no-op when handle == 0).
    virtual void wait_all_reduce_async(AsyncCommHandle handle, cudaStream_t compute_stream) {
        (void)handle;
        (void)compute_stream;
    }

    // True when AllReduce uses non-blocking NVLink-C2C GPU-doorbell ring pipelining directly on `stream`.
    virtual bool has_c2c_pipelined_allreduce() const noexcept { return false; }

    // True when small/decode AllReduces can be captured directly inside a CUDA Graph via relative C2C seqs.
    virtual bool has_c2c_graph_capture() const noexcept { return false; }
    virtual uint64_t begin_c2c_graph_capture(cudaStream_t stream) { (void)stream; return 0; }
    virtual size_t end_c2c_graph_capture(uint64_t plan_id) { (void)plan_id; return 0; }
    virtual void prepare_c2c_graph_replay(uint64_t plan_id, cudaStream_t stream) { (void)plan_id; (void)stream; }
    virtual void destroy_c2c_graph_plan(uint64_t plan_id) noexcept { (void)plan_id; }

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
