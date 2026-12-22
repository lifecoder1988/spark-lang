#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace spark {
namespace kernels {

// Lightweight elementwise CUDA kernels (zero spkw_format / runtime_config dependencies).
// Shared by comm (zero-copy mapped RDMA receive buffers) and full kernels.
void launch_add_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    size_t n,
    cudaStream_t stream);

void launch_add_f32_inplace(
    float* dst,
    const float* src,
    size_t n,
    cudaStream_t stream);

// Deterministic rank-ordered 3-way GPU reduction for 3-node triangle RoCE v2 AllReduce.
// `p0` is the lower-rank peer receive buffer, `p1` is the higher-rank peer receive buffer,
// `dst_rank_pos` is this rank's position in {0, 1, 2} so all 3 ranks sum in identical order
// ((rank0 + rank1) + rank2) in FP32 for 100% bit-exact BF16/FP32 collectives!
void launch_add3_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* p0,
    const __nv_bfloat16* p1,
    size_t n,
    int dst_rank_pos,
    cudaStream_t stream);

void launch_add3_f32_inplace(
    float* dst,
    const float* p0,
    const float* p1,
    size_t n,
    int dst_rank_pos,
    cudaStream_t stream);

// Single-CTA NVLink-C2C GPU -> mapped-pinned RDMA staging copy + system-scope release doorbell.
void launch_stage_and_signal_sys(
    const void* src0,
    void* dst0,
    size_t b0,
    const void* src1,
    void* dst1,
    size_t b1,
    uint64_t* doorbell_dev,
    uint64_t seq,
    cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
