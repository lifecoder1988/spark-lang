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

// NVLink-C2C GPU -> mapped-pinned RDMA staging copy + system-scope release doorbell.
// Uses multi-CTA staging (`<= 32` CTAs + `blk_cnt_dev` system-scope barrier) when `(b0 + b1) > 64 KiB`.
void launch_stage_and_signal_sys(
    const void* src0,
    void* dst0,
    size_t b0,
    const void* src1,
    void* dst1,
    size_t b1,
    uint64_t* doorbell_dev,
    uint64_t seq,
    cudaStream_t stream,
    uint32_t* blk_cnt_dev = nullptr);

// Asynchronous NVLink-C2C GPU-side system-scope acquire wait (`ld.acquire.sys.global.u64`) + deterministic
// 2-node / 3-node reduction. Exits cleanly without hanging if `rx_seq_dev` reaches `UINT64_MAX` or `*abort_dev != 0`.
void launch_c2c_wait_and_add_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    size_t n,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream);

void launch_c2c_wait_and_add_f32_inplace(
    float* dst,
    const float* src,
    size_t n,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream);

void launch_c2c_wait_and_add3_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* p0,
    const __nv_bfloat16* p1,
    size_t n,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream);

void launch_c2c_wait_and_add3_f32_inplace(
    float* dst,
    const float* p0,
    const float* p1,
    size_t n,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
