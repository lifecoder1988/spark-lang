#pragma once

// Minimal GPU elementwise vector-add kernels (zero spkw_format / runtime_config / PDL dependencies).
// Shared cleanly by both spark_comm (RDMA GPU reduction) and spark_kernels.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace spark {
namespace kernels {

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

}  // namespace kernels
}  // namespace spark
