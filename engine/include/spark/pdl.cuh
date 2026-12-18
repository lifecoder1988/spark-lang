#pragma once

#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"
#include <cuda_runtime.h>

namespace spark {
namespace kernels {

// Blackwell sm_121a / Hopper sm_90+ Programmatic Dependent Launch (PDL) helper
// (adopted from vLLM & SGLang MoE decode pipelines).
// Controlled centrally via RuntimeConfig::disable_pdl (SPARK_DISABLE_PDL).
inline bool pdl_enabled() {
    return RuntimeConfig::pdl_enabled_fast();
}

#ifndef SPARK_KERNEL_CHECK
#define SPARK_KERNEL_CHECK() SPARK_CUDA_CHECK(::cudaGetLastError())
#endif

template <typename KernelFn, typename... Args>
inline void launch_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args) {
    if (!pdl_enabled()) {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        SPARK_KERNEL_CHECK();
        return;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    SPARK_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

__device__ __forceinline__ void pdl_wait_producer() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger_next() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace kernels
}  // namespace spark
