#pragma once

#include "spark/kernels.cuh"
#include "spark/model.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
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

inline void wait_c2c_doorbell_u64(const uint64_t* host_seq,
                                  uint64_t target_seq,
                                  cudaStream_t stream) {
    uint32_t spins = 0;
    while (__atomic_load_n(host_seq, __ATOMIC_ACQUIRE) < target_seq) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
        if (++spins >= 4194304u) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            break;
        }
    }
}

inline float init_adaptive_dspark_thresh(float base_thresh, float temp) noexcept {
    if (base_thresh < 0.0f) return -1.0f;
    const float t_adj = 0.10f * std::min(1.0f, std::max(0.0f, temp));
    return std::clamp(base_thresh + t_adj, 0.15f, 0.96f);
}

inline void update_adaptive_dspark_thresh(float& ema_accept_rate,
                                          float& eff_conf_thresh,
                                          int accepted,
                                          int drafted) noexcept {
    if (eff_conf_thresh < 0.0f || drafted <= 0) return;
    const float step_acc = static_cast<float>(accepted) / static_cast<float>(drafted);
    ema_accept_rate = 0.70f * ema_accept_rate + 0.30f * step_acc;
    if (ema_accept_rate > 0.75f) {
        eff_conf_thresh = std::max(0.15f, eff_conf_thresh - 0.05f);
    } else if (ema_accept_rate < 0.35f) {
        eff_conf_thresh = std::min(0.95f, eff_conf_thresh + 0.07f);
    }
}

}  // namespace detail

struct DeepSeekV41Model::EngramPrefetchWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<void()>> tasks;
    bool stop = false;
    std::thread th;

    EngramPrefetchWorker() {
        th = std::thread([this]() {
            while (true) {
                std::packaged_task<void()> task;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this]() { return stop || !tasks.empty(); });
                    if (stop && tasks.empty()) return;
                    task = std::move(tasks.front());
                    tasks.pop_front();
                }
                task();
            }
        });
    }

    ~EngramPrefetchWorker() {
        shutdown();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stop) return;
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};

struct DeepSeekV41Model::GenerateCtx {
    int prompt_len = 0;
    int eff_max_new = 0;
    int prefix_hint_len = 0;
    uint64_t rng = 42ULL;
    bool has_images = false;
    bool use_spec = false;
    bool is_greedy = false;
    bool use_gpu_greedy = false;
    bool use_gpu_topk = false;
    int eff_gpu_topk = 0;
    bool use_radix = false;
    bool use_copy_drafter = false;
    bool use_tree_dspark = false;
    int block_toks = 4;
    size_t mh_stride = 0;
    bool has_last_mh = false;
    int matched_len = 0;
    bool prefill_cancelled = false;
    bool cancelled_any = false;
    int cur_pos = 0;
    int32_t next_tok = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int skipped_steps = 0;
    int total_copy_drafted = 0;
    int total_copy_accepted = 0;
    int copy_cooldown = 0;
    double conf_sum = 0.0;
    int conf_cnt = 0;
    float ema_accept_rate = 0.65f;
    float eff_conf_thresh = 0.60f;
    std::vector<float> logits;
    std::vector<int32_t> greedy_ids;
    std::vector<kernels::TopKPair> topk_pairs;
    std::vector<int32_t> output;

    void init_for_request(int plen, const ModelConfig& cfg, const GenerationParams& params,
                          bool constrained, bool lossless_moe, bool model_use_radix,
                          bool has_dspark, const RadixPrefixCache* radix_cache, bool has_imgs) {
        prompt_len = plen;
        eff_max_new = std::min(params.max_new_tokens, std::max(1, cfg.runtime_max_seq_len - plen + 1));
        prefix_hint_len = params.prefix_hint_len;
        rng = params.seed ? params.seed : 42ULL;
        has_images = has_imgs;
        use_spec = (!constrained && params.enable_dspark && has_dspark);
        is_greedy = (params.temperature <= 0.0f);
        use_gpu_greedy = (is_greedy && !constrained);
        use_gpu_topk = (!is_greedy && !constrained && params.top_k >= 1 && params.top_k <= kMaxGpuSampleTopK);
        eff_gpu_topk = use_gpu_topk ? std::min(cfg.vocab_size, params.top_k) : 0;
        const auto& rcfg = RuntimeConfig::global();
        use_radix = (!has_images && lossless_moe && model_use_radix && params.enable_radix_cache && radix_cache != nullptr);
        use_copy_drafter = (is_greedy && !constrained &&
                            (params.enable_copy_drafter || rcfg.copy_drafter || rcfg.suffix_decoding));
        use_tree_dspark = (is_greedy && !constrained && !has_images &&
                           (params.enable_tree_dspark || rcfg.tree_dspark));
        block_toks = radix_cache ? radix_cache->block_tokens() : 4;
        mh_stride = static_cast<size_t>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
        eff_conf_thresh = detail::init_adaptive_dspark_thresh(params.dspark_conf_threshold, params.temperature);
    }
};

}  // namespace spark
