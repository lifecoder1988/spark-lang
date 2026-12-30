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
bool last_argmax_saw_cancel() noexcept;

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

inline void launch_rmsnorm_rope_fp8_tensor(const __nv_bfloat16* x,
                                           const MappedTensor& nw,
                                           const float* cos_tbl,
                                           const float* sin_tbl,
                                           const int32_t* pos_dev,
                                           __nv_bfloat16* out,
                                           int rows,
                                           int dim,
                                           int rope_dim,
                                           float eps,
                                           bool quant_fp8,
                                           cudaStream_t stream,
                                           int max_rope_pos) {
    kernels::launch_rmsnorm_rope_fp8_inplace(
        x, as_bf16_weight(nw), as_f32_weight(nw), cos_tbl, sin_tbl, pos_dev,
        out, rows, dim, rope_dim, eps, quant_fp8, stream, max_rope_pos);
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

inline int compute_prefill_step_end(int ppos, int seg_end, int max_prefill_chunk) {
    const int rem_seg = seg_end - ppos;
    const int n_rem = (rem_seg + max_prefill_chunk - 1) / max_prefill_chunk;
    const bool balance = (n_rem > 1 && max_prefill_chunk >= 1024 && !RuntimeConfig::prefill_chunk_explicit_fast());
    const int target = balance ? std::min(max_prefill_chunk, (((rem_seg + n_rem - 1) / n_rem) + 127) & ~127)
                               : max_prefill_chunk;
    return std::min(seg_end, ppos + std::max(1, target));
}

inline bool can_skip_nonfinal_decoder_layers(const ModelConfig& cfg,
                                             int step_end,
                                             int seg_end,
                                             int max_prefill_chunk,
                                             int block_pad) {
    if (RuntimeConfig::disable_pyramid_prefill_fast() || cfg.sliding_window <= 0 || step_end >= seg_end) {
        return false;
    }
    int last_full = -1;
    for (int id : cfg.kv_source_layer_ids) {
        if (id >= 0 && id < cfg.num_hidden_layers) last_full = std::max(last_full, id);
    }
    for (int id : cfg.engram_layer_ids) {
        if (id >= 0 && id < cfg.num_hidden_layers) last_full = std::max(last_full, id);
    }
    if (cfg.candidate_source_layer_id >= 0 && cfg.candidate_source_layer_id < cfg.num_hidden_layers) {
        last_full = std::max(last_full, cfg.candidate_source_layer_id);
    }
    if (last_full < 0 || last_full >= cfg.num_hidden_layers - 1) return false;
    int tail_chunk_len = seg_end - step_end;
    int sim_pos = step_end;
    while (sim_pos < seg_end) {
        int nxt = compute_prefill_step_end(sim_pos, seg_end, max_prefill_chunk);
        tail_chunk_len = nxt - sim_pos;
        sim_pos = nxt;
    }
    const int tail_keep = cfg.sliding_window + std::max(4, block_pad);
    const int64_t cone_first_dec = static_cast<int64_t>(tail_keep) +
                                   static_cast<int64_t>(cfg.num_hidden_layers - 2 - last_full) *
                                   static_cast<int64_t>(std::max(1, cfg.sliding_window - 1));
    return static_cast<int64_t>(tail_chunk_len) > cone_first_dec;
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
    const float t_adj = 0.04f * std::min(1.0f, std::max(0.0f, temp));
    return std::clamp(base_thresh + t_adj, 0.15f, 0.96f);
}

inline void update_adaptive_dspark_thresh(float& ema_accept_rate,
                                          float& eff_conf_thresh,
                                          int accepted,
                                          int drafted) noexcept {
    if (eff_conf_thresh < 0.0f || drafted <= 0) return;
    const float step_acc = static_cast<float>(accepted) / static_cast<float>(drafted);
    ema_accept_rate = 0.70f * ema_accept_rate + 0.30f * step_acc;
    if (ema_accept_rate > 0.55f) {
        eff_conf_thresh = std::max(0.20f, eff_conf_thresh - 0.05f);
    } else if (ema_accept_rate < 0.30f) {
        eff_conf_thresh = std::min(0.95f, eff_conf_thresh + 0.06f);
    }
}

inline size_t cand_mask_row_bytes(int comp_len, int block_size) noexcept {
    if (comp_len <= 0) return 0;
    if (block_size <= 0) return static_cast<size_t>(comp_len);
    const size_t nblk = (static_cast<size_t>(comp_len) + static_cast<size_t>(block_size) - 1u) /
                        static_cast<size_t>(block_size);
    return ((nblk + 31u) / 32u) * sizeof(uint32_t);
}

inline int super_graph_comp_stride(int comp_len) noexcept {
    if (comp_len <= 0) return 0;
    return std::max(2048, ((comp_len + 2047) / 2048) * 2048);
}

inline int initial_comp_kv_slots(int rope_len, int ratio, int dspark_block_size) noexcept {
    const int eff_ratio = std::max(1, ratio);
    const int pad = std::max(32, dspark_block_size + 8);
    const int init_seq = std::min(std::max(1, rope_len), 32768 + pad);
    return std::max(1, (init_seq + eff_ratio - 1) / eff_ratio);
}

inline bool use_mxf4_index_k(const ModelConfig& cfg) noexcept {
    return cfg.index_head_dim == 128;
}

inline size_t index_k_row_bytes(const ModelConfig& cfg) noexcept {
    return use_mxf4_index_k(cfg)
               ? static_cast<size_t>(kernels::kIndexMxf4RowBytes)
               : static_cast<size_t>(cfg.index_head_dim) * sizeof(__nv_bfloat16);
}

inline bool ensure_comp_kv_capacity(LayerKVCache& kc, const ModelConfig& cfg, int ratio, int rope_len,
                                    bool has_idx_wk, int base_g, int new_groups, cudaStream_t stream,
                                    const char* caller) {
    const int eff_ratio = std::max(1, ratio);
    const int max_slots = std::max(1, (std::max(1, rope_len) + eff_ratio - 1) / eff_ratio);
    if (base_g < 0 || new_groups < 0 || base_g > max_slots || new_groups > max_slots - base_g) {
        throw std::out_of_range(std::string("CSA2 compressed KV cache capacity exceeded in ") + caller);
    }
    const size_t need = static_cast<size_t>(base_g) + static_cast<size_t>(new_groups);
    const size_t fp4_rb = static_cast<size_t>(cfg.head_dim / 2);
    const size_t sc_rb = static_cast<size_t>(cfg.head_dim / 16);
    const size_t idx_rb = index_k_row_bytes(cfg);
    size_t cur = (fp4_rb > 0 && sc_rb > 0)
                     ? std::min(kc.comp_kv_fp4.requested_bytes() / fp4_rb,
                                kc.comp_kv_scale.requested_bytes() / sc_rb)
                     : 0;
    if (has_idx_wk && idx_rb > 0) cur = std::min(cur, kc.index_k.requested_bytes() / idx_rb);
    if (need <= cur) return false;

    const size_t target = std::min(static_cast<size_t>(max_slots),
                                   std::max(need, std::max<size_t>(1, cur) * 2u));
    GpuBuffer new_fp4(target * fp4_rb);
    GpuBuffer new_sc(target * sc_rb);
    GpuBuffer new_idx;
    if (idx_rb > 0) new_idx.allocate(target * idx_rb);
    if (base_g > 0) {
        const size_t bg = static_cast<size_t>(base_g);
        if (kc.comp_kv_fp4.requested_bytes() >= bg * fp4_rb) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(new_fp4.data(), kc.comp_kv_fp4.data(),
                                             bg * fp4_rb, cudaMemcpyDeviceToDevice, stream));
        }
        if (kc.comp_kv_scale.requested_bytes() >= bg * sc_rb) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(new_sc.data(), kc.comp_kv_scale.data(),
                                             bg * sc_rb, cudaMemcpyDeviceToDevice, stream));
        }
        if (idx_rb > 0 && kc.index_k.requested_bytes() >= bg * idx_rb) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(new_idx.data(), kc.index_k.data(),
                                             bg * idx_rb, cudaMemcpyDeviceToDevice, stream));
        }
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    kc.comp_kv_fp4 = std::move(new_fp4);
    kc.comp_kv_scale = std::move(new_sc);
    if (idx_rb > 0) kc.index_k = std::move(new_idx);
    return true;
}

inline bool shrink_oversized_kv_buffers(std::vector<LayerKVCache>& kv_caches, GpuBuffer& shared_cand_mask,
                                        const ModelConfig& cfg, int rope_len) {
    bool shrunk = false;
    const int pad = std::max(32, cfg.dspark_block_size + 8);
    const size_t fp4_rb = static_cast<size_t>(cfg.head_dim / 2);
    for (int l : cfg.kv_source_layer_ids) {
        if (l < 0 || l >= static_cast<int>(kv_caches.size()) || fp4_rb == 0) continue;
        const int eff_ratio = std::max(1, cfg.compress_ratio(l));
        const int init_slots = initial_comp_kv_slots(rope_len, eff_ratio, cfg.dspark_block_size);
        const int keep_slots = std::max(init_slots, (131072 + pad + eff_ratio - 1) / eff_ratio);
        auto& kc = kv_caches[static_cast<size_t>(l)];
        if (kc.comp_kv_fp4.requested_bytes() / fp4_rb > static_cast<size_t>(keep_slots)) {
            kc.comp_kv_fp4.allocate(static_cast<size_t>(init_slots) * fp4_rb);
            kc.comp_kv_scale.allocate(static_cast<size_t>(init_slots) * (cfg.head_dim / 16));
            kc.index_k.allocate(static_cast<size_t>(init_slots) * index_k_row_bytes(cfg));
            shrunk = true;
        }
    }
    if (shared_cand_mask.requested_bytes() > (64ULL << 20)) shared_cand_mask.release();
    return shrunk;
}

inline void project_indexer_qw(const ModelConfig& cfg, const MappedTensor& idx_wqb, const MappedTensor& idx_wp,
                               const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                               const float* cos_tbl, const float* sin_tbl, const int32_t* pos_dev,
                               __nv_bfloat16* idx_q, __nv_bfloat16* idx_w, int rows, int n_idx_local_h,
                               int rope_len, cudaStream_t stream,
                               const uint8_t* qr_fp8 = nullptr, const uint8_t* qr_sc = nullptr,
                               bool skip_fp4_inplace = false) {
    if (!kernels::launch_linear_mxfp8_prequant(qr_fp8, qr_sc, idx_wqb, idx_q, rows,
                                               n_idx_local_h * cfg.index_head_dim, cfg.q_lora_rank, false, stream)) {
        kernels::launch_linear(qr_norm, idx_wqb, idx_q, rows, n_idx_local_h * cfg.index_head_dim, cfg.q_lora_rank, false, stream);
    }
    kernels::launch_apply_rope_tail(idx_q, cos_tbl, sin_tbl, pos_dev, rows, n_idx_local_h,
                                    cfg.index_head_dim, cfg.qk_rope_head_dim, false, stream, rope_len);
    if (!skip_fp4_inplace) {
        kernels::launch_act_quant_fp4_inplace(idx_q, rows * n_idx_local_h, cfg.index_head_dim, 32, false, stream);
    }
    kernels::launch_linear(x_norm, idx_wp, idx_w, rows, n_idx_local_h, cfg.hidden_size, false, stream);
}

inline void project_indexer_k(const ModelConfig& cfg, const MappedTensor& idx_wk, const MappedTensor& ikn,
                              const __nv_bfloat16* lat_norm, const int32_t* gpos_dev, const float* cos_tbl,
                              const float* sin_tbl, __nv_bfloat16* idx_k_raw, __nv_bfloat16* idx_k_norm,
                              void* idx_k_dst, int groups, int rope_len, cudaStream_t stream) {
    kernels::launch_linear(lat_norm, idx_wk, idx_k_raw, groups, cfg.index_head_dim, cfg.head_dim, false, stream);
    launch_rmsnorm_tensor(idx_k_raw, ikn, idx_k_norm, groups, cfg.index_head_dim, cfg.rms_norm_eps, stream);
    kernels::launch_apply_rope_tail(idx_k_norm, cos_tbl, sin_tbl, gpos_dev, groups, 1,
                                    cfg.index_head_dim, cfg.qk_rope_head_dim, false, stream, rope_len);
    if (use_mxf4_index_k(cfg)) {
        kernels::launch_pack_mxfp4_index_128(idx_k_norm, static_cast<uint8_t*>(idx_k_dst), groups, stream);
    } else {
        kernels::launch_act_quant_fp4_inplace(idx_k_norm, groups, cfg.index_head_dim, 32, false, stream);
        if (idx_k_dst != idx_k_norm) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(idx_k_dst, idx_k_norm,
                                             static_cast<size_t>(groups) * cfg.index_head_dim * sizeof(__nv_bfloat16),
                                             cudaMemcpyDeviceToDevice, stream));
        }
    }
}

bool prepare_multimodal_radix_keys(const std::vector<int32_t>& prompt_tokens,
                                   const std::vector<ImageInput>* images,
                                   std::vector<int32_t>& out_radix_tokens,
                                   std::vector<RadixImageSpanKey>& out_span_keys);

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

struct DeepSeekV41Model::DSparkDraftWorkspace {
    int B = 0;
    int D = 0;
    int hc = 0;
    int win = 0;
    int v_start = 0;
    int v_count = 0;
    int local_v = 0;
    int hs = 0;
    int valid_w = 0;
    int total_k = 0;
    bool all_mtp_seg_ok = false;
    bool can_graph = false;
    bool use_fused_mtp_post = false;

    __nv_bfloat16* mx_norm = nullptr;
    __nv_bfloat16* emb0_dev = nullptr;
    __nv_bfloat16* h_d = nullptr;
    float* pre_d = nullptr;
    int32_t* mpos_dev = nullptr;
    int32_t* dpos_dev = nullptr;
    int32_t* d_idxs_dev = nullptr;
    float* attn_pre = nullptr;
    float* attn_post = nullptr;
    float* attn_comb = nullptr;
    float* ffn_pre = nullptr;
    float* ffn_post = nullptr;
    float* ffn_comb = nullptr;
    __nv_bfloat16* x_col = nullptr;
    __nv_bfloat16* x_norm = nullptr;
    __nv_bfloat16* sub_out = nullptr;
    __nv_bfloat16* h_next = nullptr;
    float* y_acc_f32 = nullptr;
    __nv_bfloat16* kv_cat = nullptr;
    __nv_bfloat16* qr = nullptr;
    __nv_bfloat16* qrn = nullptr;
    __nv_bfloat16* q = nullptr;
    __nv_bfloat16* dkv = nullptr;
    __nv_bfloat16* dkvn = nullptr;
    __nv_bfloat16* ao = nullptr;
    __nv_bfloat16* wom = nullptr;
    bool deferred_embed = false;
    bool emb_sharded = false;
};

struct DeepSeekV41Model::GenerateCtx {
    int prompt_len = 0;
    int eff_max_new = 0;
    int prefix_hint_len = 0;
    uint64_t rng = 42ULL;
    uint64_t draft_rng = 0x9E3779B97F4A7C15ULL;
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
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    std::vector<int32_t> radix_tokens;
    std::vector<RadixImageSpanKey> image_span_keys;
    int pending_radix_pre_len = 0;
    int pending_radix_snap_len = 0;
    int last_cap_rows = 0;
    bool final_radix_has_mtp = false;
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
    std::vector<SparseTokenDist> draft_dists;
    std::vector<int32_t> output;

    void init_for_request(int plen, const ModelConfig& cfg, const GenerationParams& params,
                          bool constrained, bool lossless_moe, bool model_use_radix,
                          bool has_dspark, const RadixPrefixCache* radix_cache, bool has_imgs) {
        prompt_len = plen;
        eff_max_new = std::min(params.max_new_tokens, std::max(1, cfg.runtime_max_seq_len - plen + 1));
        prefix_hint_len = params.prefix_hint_len;
        rng = params.seed ? params.seed : 42ULL;
        draft_rng = (rng ^ 0x9E3779B97F4A7C15ULL) ? (rng ^ 0x9E3779B97F4A7C15ULL) : 0xD1B54A32D192ED03ULL;
        has_images = has_imgs;
        use_spec = (!constrained && params.enable_dspark && has_dspark);
        is_greedy = (params.temperature <= 0.0f);
        use_gpu_greedy = (is_greedy && !constrained);
        use_gpu_topk = (!is_greedy && !constrained && params.top_k >= 1 && params.top_k <= kMaxGpuSampleTopK);
        eff_gpu_topk = use_gpu_topk ? std::min(cfg.vocab_size, params.top_k) : 0;
        const auto& rcfg = RuntimeConfig::global();
        use_radix = (lossless_moe && model_use_radix && params.enable_radix_cache && radix_cache != nullptr);
        use_copy_drafter = (!constrained &&
                            (params.enable_copy_drafter || rcfg.copy_drafter || rcfg.suffix_decoding));
        use_tree_dspark = ((is_greedy || use_gpu_topk) && !constrained && !has_images &&
                           (params.enable_tree_dspark || rcfg.tree_dspark));
        block_toks = radix_cache ? radix_cache->block_tokens() : 4;
        mh_stride = static_cast<size_t>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
        eff_conf_thresh = detail::init_adaptive_dspark_thresh(params.dspark_conf_threshold, params.temperature);
    }
};

struct DeepSeekV41Model::BatchActiveSlot {
    int req_idx = 0;
    int slot_idx = 0;
    GenerationParams params;
    int prompt_len = 0;
    int cached_prompt_tokens = 0;
    int cur_pos = 0;
    int32_t next_tok = 0;
    bool use_spec = false;
    bool use_copy_drafter = false;
    bool used_copy_step = false;
    int copy_cooldown = 0;
    uint64_t rng = 42ULL;
    float ema_accept_rate = 0.65f;
    float eff_conf_thresh = 0.60f;
    int total_drafted = 0;
    int total_accepted = 0;
    int total_copy_drafted = 0;
    int total_copy_accepted = 0;
    int skipped_steps = 0;
    double conf_sum = 0.0;
    int conf_cnt = 0;
    double prefill_ms = 0.0;
    std::chrono::steady_clock::time_point t_prefill_start;
    std::chrono::steady_clock::time_point t_prefill_done;
    std::vector<int32_t> output;
    std::vector<int32_t> drafts;
    std::vector<CompressorCheckpoint> comp_ckpts;
    int slice_off = 0;
    int logit_off = -1;
    bool is_prefilling = false;
    int prefill_pos = 0;
    int prefill_chunk_len = 0;
    int prefill_matched_len = 0;
    bool prefill_use_radix = false;
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    int pending_radix_pre_len = 0;
    int pending_radix_snap_len = 0;
    int pending_seed_ppos = 0;
    int pending_last_cap_rows = 0;
    bool pending_slot_use_radix = false;
};

}  // namespace spark
