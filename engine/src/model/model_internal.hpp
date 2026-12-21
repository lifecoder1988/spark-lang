#pragma once

#include "spark/kernels.cuh"
#include "spark/model.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <vector>

namespace spark {

namespace detail {

void set_argmax_cancel_state(bool cancel_all, const std::vector<uint8_t>* cancel_rows) noexcept;
void get_argmax_cancel_state(bool& out_all, const std::vector<uint8_t>*& out_rows) noexcept;

struct ArgmaxCancelGuard {
    bool prev_all = false;
    const std::vector<uint8_t>* prev_rows = nullptr;
    explicit ArgmaxCancelGuard(bool all, const std::vector<uint8_t>* rows = nullptr) {
        get_argmax_cancel_state(prev_all, prev_rows);
        set_argmax_cancel_state(all, rows);
    }
    ~ArgmaxCancelGuard() {
        set_argmax_cancel_state(prev_all, prev_rows);
    }
};

struct PrefetchFutureGuard {
    std::future<void>& drv;
    ~PrefetchFutureGuard() {
        if (drv.valid()) drv.wait();
    }
};

struct CaptureAbortGuard {
    cudaStream_t stream;
    bool& done;
    ~CaptureAbortGuard() {
        if (!done) {
            cudaGraph_t tmp = nullptr;
            cudaStreamEndCapture(stream, &tmp);
            if (tmp) cudaGraphDestroy(tmp);
        }
    }
};

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline const __nv_bfloat16* as_bf16_weight(const MappedTensor& t) noexcept {
    return t.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(t.data) : nullptr;
}

inline const float* as_f32_weight(const MappedTensor& t) noexcept {
    return t.dtype == TensorDType::FP32 ? static_cast<const float*>(t.data) : nullptr;
}

inline void launch_rmsnorm_tensor(const __nv_bfloat16* x,
                                  const MappedTensor& nw,
                                  __nv_bfloat16* out,
                                  int rows,
                                  int dim,
                                  float eps,
                                  cudaStream_t stream) {
    kernels::launch_rmsnorm(x, as_bf16_weight(nw), as_f32_weight(nw), out, rows, dim, eps, stream);
}

inline void launch_hc_pre_rmsnorm_tensor(const __nv_bfloat16* h_stream,
                                         const float* pre_mix,
                                         const MappedTensor& nw,
                                         __nv_bfloat16* out,
                                         int rows,
                                         int dim,
                                         int hc,
                                         float eps,
                                         cudaStream_t stream) {
    kernels::launch_hc_pre_rmsnorm(
        h_stream, pre_mix, as_bf16_weight(nw), as_f32_weight(nw), out, rows, dim, hc, eps, stream);
}

inline void record_profile_span(bool enabled,
                                cudaStream_t stream,
                                double& acc,
                                std::chrono::steady_clock::time_point& t_prev) {
    if (!enabled) return;
    cudaStreamSynchronize(stream);
    const auto now = std::chrono::steady_clock::now();
    acc += std::chrono::duration<double, std::milli>(now - t_prev).count();
    t_prev = now;
}

template <typename BodyFn>
inline void run_or_capture_graph(cudaGraphExec_t& gexec,
                                 uint8_t& warmed,
                                 cudaStream_t stream,
                                 BodyFn&& body) {
    if (gexec != nullptr) {
        SPARK_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
        return;
    }
    if (!warmed) {
        warmed = 1;
        body();
        return;
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    SPARK_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    bool captured = false;
    CaptureAbortGuard cap_guard{stream, captured};
    body();
    SPARK_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    captured = true;
    SPARK_CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));
    SPARK_CUDA_CHECK(cudaGraphDestroy(graph));
    SPARK_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
}

}  // namespace detail

}  // namespace spark
