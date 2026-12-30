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

// Lightweight 1-CTA 1-warp GPU-side C2C acquire wait (`ld.acquire.sys.global.u64`) + PDL trigger.
// Frees 47/48 GB10 SMs while waiting for RDMA completion; exits cleanly on abort (`rx_seq == UINT64_MAX`).
void launch_c2c_wait_doorbell(
    const uint64_t* rx_seq_dev,
    uint64_t target_seq,
    cudaStream_t stream);

// Single-launch dual-rail BF16/FP32 reductions chained via PDL after launch_c2c_wait_doorbell.
// Handles rail 0 (`c0` elems) + optional rail 1 (`c1` elems) in 1 kernel launch and skips cleanly on abort.
void launch_c2c_add2_dual_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* rx0,
    size_t c0,
    const __nv_bfloat16* rx1,
    size_t c1,
    const uint64_t* rx_seq_dev,
    cudaStream_t stream);

void launch_c2c_add2_dual_f32_inplace(
    float* dst,
    const float* rx0,
    size_t c0,
    const float* rx1,
    size_t c1,
    const uint64_t* rx_seq_dev,
    cudaStream_t stream);

void launch_c2c_add3_dual_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* lo0,
    const __nv_bfloat16* hi0,
    size_t c0,
    const __nv_bfloat16* lo1,
    const __nv_bfloat16* hi1,
    size_t c1,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    cudaStream_t stream);

void launch_c2c_add3_dual_f32_inplace(
    float* dst,
    const float* lo0,
    const float* hi0,
    size_t c0,
    const float* lo1,
    const float* hi1,
    size_t c1,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    cudaStream_t stream);

// Single-launch 2-shard scatter copy for 3-node 1-hop RSAG AllGather phase (PDL-chained after wait doorbell).
void launch_c2c_copy2_bytes(
    void* dst0,
    const void* src0,
    size_t b0,
    void* dst1,
    const void* src1,
    size_t b1,
    const uint64_t* rx_seq_dev,
    cudaStream_t stream);

// Graph-capturable C2C RDMA primitives: update GPU-resident base_seq in-order on stream before cudaGraphLaunch,
// then captured stage/wait kernels compute target_seq = (*base_seq_dev) + rel_offset on GPU.
void launch_set_u64_device(
    uint64_t* dst_dev,
    uint64_t val,
    cudaStream_t stream);

void launch_stage_and_signal_sys_rel(
    const void* src0,
    void* dst0,
    size_t b0,
    const void* src1,
    void* dst1,
    size_t b1,
    uint64_t* doorbell_dev,
    const uint64_t* base_seq_dev,
    uint64_t rel_offset,
    cudaStream_t stream,
    uint32_t* blk_cnt_dev = nullptr);

void launch_c2c_wait_doorbell_rel(
    const uint64_t* rx_seq_dev,
    const uint64_t* base_seq_dev,
    uint64_t rel_offset,
    cudaStream_t stream);

// Wave 11C: Fused single-launch C2C doorbell wait + deterministic BF16 2/3-rank dual-rail reduction.
// Eliminates 80 standalone wait_doorbell launches/step on Decode (<= 256 KiB) with PDL chaining.
void launch_c2c_wait_add2_dual_bf16_rel(
    __nv_bfloat16* dst,
    const __nv_bfloat16* rx0,
    size_t c0,
    const __nv_bfloat16* rx1,
    size_t c1,
    const uint64_t* rx_seq_dev,
    const uint64_t* base_seq_dev,
    uint64_t rel_offset,
    cudaStream_t stream);

void launch_c2c_wait_add3_dual_bf16_rel(
    __nv_bfloat16* dst,
    const __nv_bfloat16* lo0,
    const __nv_bfloat16* hi0,
    size_t c0,
    const __nv_bfloat16* lo1,
    const __nv_bfloat16* hi1,
    size_t c1,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    const uint64_t* base_seq_dev,
    uint64_t rel_offset,
    cudaStream_t stream);

void launch_c2c_wait_add2_dual_bf16_abs(
    __nv_bfloat16* dst,
    const __nv_bfloat16* rx0,
    size_t c0,
    const __nv_bfloat16* rx1,
    size_t c1,
    const uint64_t* rx_seq_dev,
    uint64_t target_seq,
    cudaStream_t stream);

void launch_c2c_wait_add3_dual_bf16_abs(
    __nv_bfloat16* dst,
    const __nv_bfloat16* lo0,
    const __nv_bfloat16* hi0,
    size_t c0,
    const __nv_bfloat16* lo1,
    const __nv_bfloat16* hi1,
    size_t c1,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    uint64_t target_seq,
    cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
