#include "spark/model.hpp"
#include "spark/kernels.cuh"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace spark {

namespace {

// Read Linux /proc/meminfo MemAvailable in bytes (returns 0 on non-Linux hosts so callers degrade safely).
size_t query_host_mem_available_bytes() noexcept {
    std::ifstream f("/proc/meminfo");
    if (!f) return 0;
    std::string key, unit;
    size_t val_kb = 0;
    while (f >> key >> val_kb) {
        std::getline(f, unit);
        if (key == "MemAvailable:") {
            return val_kb * 1024ULL;
        }
    }
    return 0;
}

}  // namespace

DeepSeekV41Model::DeepSeekV41Model(std::shared_ptr<WeightStore> weights,
                                   std::shared_ptr<Communicator> comm)
    : weights_(std::move(weights)), comm_(std::move(comm)), cfg_(weights_->config()) {
    const auto& rcfg = RuntimeConfig::global();
    if (rcfg.disable_decode_graph) use_decode_graph_ = false;
    if (rcfg.disable_radix_cache) use_radix_cache_ = false;
    if (rcfg.rdma_fp32) use_bf16_rdma_ = false;
    if (rcfg.profile) profile_enabled_ = true;
    const float init_topp = (std::isfinite(rcfg.expert_topp) && rcfg.expert_topp > 0.0f && rcfg.expert_topp < 1.0f)
                                ? rcfg.expert_topp
                                : 1.0f;
    default_expert_topp_.store(init_topp, std::memory_order_relaxed);
    expert_topp_.store(init_topp, std::memory_order_relaxed);

    SPARK_CUDA_CHECK(cudaStreamCreate(&stream_));
    SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&shared_stream_, cudaStreamNonBlocking));
    SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_xnorm_ready_, cudaEventDisableTiming));
    SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_shared_done_, cudaEventDisableTiming));
    init_buffers();
    engram_hasher_.init_default(cfg_);
}

void DeepSeekV41Model::invalidate_decode_graphs() {
    if (shared_stream_) SPARK_CUDA_CHECK(cudaStreamSynchronize(shared_stream_));
    if (stream_) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto reset_vec = [](std::vector<cudaGraphExec_t>& v) {
        for (auto& g : v) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    };
    reset_vec(decode_ffn_graphs_);
    reset_vec(seg_attn_pre_graphs_);
    reset_vec(seg_attn_post_graphs_);
    reset_vec(seg_ffn_graphs_);
    reset_vec(dspark_attn_graphs_);
    reset_vec(dspark_ffn_graphs_);
    if (dspark_head_graph_ != nullptr) {
        cudaGraphExecDestroy(dspark_head_graph_);
        dspark_head_graph_ = nullptr;
    }
    std::fill(decode_ffn_warmed_.begin(), decode_ffn_warmed_.end(), 0);
    std::fill(seg_attn_pre_warmed_.begin(), seg_attn_pre_warmed_.end(), 0);
    std::fill(seg_attn_post_warmed_.begin(), seg_attn_post_warmed_.end(), 0);
    std::fill(seg_ffn_warmed_.begin(), seg_ffn_warmed_.end(), 0);
    std::fill(dspark_attn_warmed_.begin(), dspark_attn_warmed_.end(), 0);
    std::fill(dspark_ffn_warmed_.begin(), dspark_ffn_warmed_.end(), 0);
    dspark_head_warmed_ = 0;
}

void DeepSeekV41Model::destroy_decode_graphs() {
    auto destroy_vec = [](std::vector<cudaGraphExec_t>& v) {
        for (auto& g : v) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
        v.clear();
    };
    destroy_vec(decode_ffn_graphs_);
    destroy_vec(seg_attn_pre_graphs_);
    destroy_vec(seg_attn_post_graphs_);
    destroy_vec(seg_ffn_graphs_);
    destroy_vec(dspark_attn_graphs_);
    destroy_vec(dspark_ffn_graphs_);
    if (dspark_head_graph_ != nullptr) {
        cudaGraphExecDestroy(dspark_head_graph_);
        dspark_head_graph_ = nullptr;
    }
    decode_ffn_warmed_.clear();
    seg_attn_pre_warmed_.clear();
    seg_attn_post_warmed_.clear();
    seg_ffn_warmed_.clear();
    dspark_attn_warmed_.clear();
    dspark_ffn_warmed_.clear();
    dspark_head_warmed_ = 0;
}

void DeepSeekV41Model::set_expert_topp(float topp) {
    const float clamped = (std::isfinite(topp) && topp > 0.0f && topp < 1.0f) ? topp : 1.0f;
    const float prev = expert_topp_.exchange(clamped, std::memory_order_relaxed);
    if (clamped != prev && expert_topp_dev_.bytes() >= sizeof(float) && stream_ != nullptr) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(expert_topp_dev_.data(), &clamped, sizeof(float),
                                         cudaMemcpyHostToDevice, stream_));
    }
}

void DeepSeekV41Model::set_default_expert_topp(float topp) {
    const float clamped = (std::isfinite(topp) && topp > 0.0f && topp < 1.0f) ? topp : 1.0f;
    default_expert_topp_.store(clamped, std::memory_order_relaxed);
    set_expert_topp(clamped);
}

uint64_t DeepSeekV41Model::runtime_feature_hash() const {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_pod = [&](const auto& v) {
        mix_bytes(&v, sizeof(v));
    };
    const uint8_t vis = has_vision() ? 1u : 0u;
    const uint64_t n_eng = static_cast<uint64_t>(engram_tables_.size());
    const uint64_t n_sharded = static_cast<uint64_t>(engram_wkv_sharded_.size());
    const int32_t max_seq = static_cast<int32_t>(cfg_.runtime_max_seq_len);
    const uint32_t pmode = weights_ ? static_cast<uint32_t>(weights_->parallel_mode()) : 0u;
    const uint64_t n_tens = weights_ ? static_cast<uint64_t>(weights_->num_tensors()) : 0ULL;
    float def_topp = default_expert_topp();
    if (def_topp == 0.0f) def_topp = 0.0f;
    mix_pod(vis);
    mix_pod(n_eng);
    mix_pod(n_sharded);
    if (!engram_wkv_sharded_.empty()) {
        mix_bytes(engram_wkv_sharded_.data(), engram_wkv_sharded_.size());
    }
    mix_pod(max_seq);
    mix_pod(pmode);
    mix_pod(n_tens);
    mix_pod(def_topp);
    return h;
}

DeepSeekV41Model::~DeepSeekV41Model() {
    if (shared_stream_) {
        cudaStreamSynchronize(shared_stream_);
    }
    if (stream_) {
        cudaStreamSynchronize(stream_);
    }
    destroy_decode_graphs();
    if (shared_stream_) {
        kernels::release_stream_scratch(shared_stream_);
        cudaStreamDestroy(shared_stream_);
        shared_stream_ = nullptr;
    }
    if (ev_xnorm_ready_) {
        cudaEventDestroy(ev_xnorm_ready_);
        ev_xnorm_ready_ = nullptr;
    }
    if (ev_shared_done_) {
        cudaEventDestroy(ev_shared_done_);
        ev_shared_done_ = nullptr;
    }
    if (batch_host_ring_) {
        cudaFreeHost(batch_host_ring_);
        batch_host_ring_ = nullptr;
        batch_host_cap_ = 0;
        batch_host_off_ = 0;
    }
    if (dspark_step_host_) {
        cudaFreeHost(dspark_step_host_);
        dspark_step_host_ = nullptr;
        dspark_step_dev_ = nullptr;
    }
    if (stream_) {
        kernels::release_stream_scratch(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

uint8_t* DeepSeekV41Model::alloc_batch_host_staging(size_t bytes) {
    size_t aligned = (bytes + 63ULL) & ~63ULL;
    if (aligned == 0) aligned = 64ULL;
    if (!batch_host_ring_ || aligned > batch_host_cap_) {
        if (stream_) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (batch_host_ring_) {
            cudaFreeHost(batch_host_ring_);
            batch_host_ring_ = nullptr;
        }
        batch_host_cap_ = std::max(aligned * 2, static_cast<size_t>(512ULL * 1024));
        SPARK_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&batch_host_ring_), batch_host_cap_));
        batch_host_off_ = 0;
    } else if (batch_host_off_ + aligned > batch_host_cap_) {
        if (stream_) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        batch_host_off_ = 0;
    }
    uint8_t* ptr = batch_host_ring_ + batch_host_off_;
    batch_host_off_ += aligned;
    return ptr;
}

void DeepSeekV41Model::init_buffers() {
    const int max_seq = cfg_.runtime_max_seq_len;
    rope_len_ = max_seq + std::max(32, cfg_.dspark_block_size + 8);
    const int rope_len = rope_len_;
    const int rope_half = cfg_.qk_rope_head_dim / 2;

    expert_topp_dev_.allocate(sizeof(float));
    {
        const float cur_topp = expert_topp();
        SPARK_CUDA_CHECK(cudaMemcpyAsync(expert_topp_dev_.data(), &cur_topp, sizeof(float),
                                         cudaMemcpyHostToDevice, stream_));
    }

    rope_cos_sw_.allocate(static_cast<size_t>(rope_len) * rope_half * sizeof(float));
    rope_sin_sw_.allocate(static_cast<size_t>(rope_len) * rope_half * sizeof(float));
    rope_cos_comp_.allocate(static_cast<size_t>(rope_len) * rope_half * sizeof(float));
    rope_sin_comp_.allocate(static_cast<size_t>(rope_len) * rope_half * sizeof(float));

    // SW-only layers use base rope_theta without YaRN; compressed layers use compress_rope_theta + YaRN
    kernels::launch_precompute_rope(
        rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
        rope_len, cfg_.qk_rope_head_dim, 0, cfg_.rope_theta,
        cfg_.rope_factor, cfg_.rope_beta_fast, cfg_.rope_beta_slow, stream_);

    kernels::launch_precompute_rope(
        rope_cos_comp_.as<float>(), rope_sin_comp_.as<float>(),
        rope_len, cfg_.qk_rope_head_dim, cfg_.original_max_position_embeddings,
        cfg_.compress_rope_theta, cfg_.rope_factor, cfg_.rope_beta_fast, cfg_.rope_beta_slow, stream_);

    // Per-layer CSA2 KV caches (compact FP4 E4M3 compressed KV = ~288 B/tok per source layer!)
    const int win_cap = window_ring_cap();
    kv_caches_.resize(cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = kv_caches_[l];
        kc.window_kv.allocate(static_cast<size_t>(win_cap) * cfg_.head_dim * sizeof(__nv_bfloat16));
        kc.window_kv.zero(stream_);
        if (cfg_.is_kv_source(l)) {
            int ratio = std::max(1, cfg_.compress_ratio(l));
            int comp_slots = std::max(1, (rope_len_ + ratio - 1) / ratio);
            kc.comp_kv_fp4.allocate(static_cast<size_t>(comp_slots) * (cfg_.head_dim / 2));
            kc.comp_kv_scale.allocate(static_cast<size_t>(comp_slots) * (cfg_.head_dim / 16));
            kc.index_k.allocate(static_cast<size_t>(comp_slots) * cfg_.index_head_dim * sizeof(__nv_bfloat16));
            if (ratio > 1) {
                kc.comp_kv_state.assign(static_cast<size_t>(ratio) * cfg_.head_dim, 0.0f);
                kc.comp_score_state.assign(static_cast<size_t>(ratio) * cfg_.head_dim, -1e30f);
                if (ratio == 2) {
                    kc.comp_kv_ring_dev.allocate(32ULL * cfg_.head_dim * sizeof(float));
                    kc.comp_score_ring_dev.allocate(32ULL * cfg_.head_dim * sizeof(float));
                    kc.comp_kv_ring_dev.zero(stream_);
                    kc.comp_score_ring_dev.zero(stream_);
                }
            }
        }
    }

    // DSpark 3-layer MTP speculative draft KV caches (auto-detected from checkpoint)
    has_dspark_ = (cfg_.num_nextn_predict_layers > 0 && cfg_.dspark_block_size > 0 &&
                   weights_->has("mtp.0.main_proj.weight"));
    if (has_dspark_) {
        mtp_window_kv_.resize(cfg_.num_nextn_predict_layers);
        for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
            mtp_window_kv_[m].allocate(static_cast<size_t>(cfg_.sliding_window) * cfg_.head_dim * sizeof(__nv_bfloat16));
            mtp_window_kv_[m].zero(stream_);
        }
    }

    // Pre-build GPU-resident ExpertWeightDesc tables & auto-detect EP vs TP routed MoE!
    auto build_expert_table = [&](const std::string& pfx, int total_experts, GpuBuffer& dst_buf,
                                  MoEPartition& out_part, int* out_uniform_bpw = nullptr) {
        int est = 0, ecnt = 0;
        int inter = cfg_.moe_intermediate_size;
        bool is_tp = false;
        const auto* e0 = weights_->find(pfx + "experts.0.w1.weight");
        const auto* e_last = weights_->find(pfx + "experts." + std::to_string(total_experts - 1) + ".w1.weight");
        if (comm_->world_size() > 1 && e0 && e_last &&
            static_cast<int>(e0->shape[0]) > 0 && static_cast<int>(e0->shape[0]) < cfg_.moe_intermediate_size) {
            est = 0;
            ecnt = total_experts;
            inter = static_cast<int>(e0->shape[0]);
            is_tp = true;
        } else {
            ModelConfig::shard_range(total_experts, comm_->rank(), comm_->world_size(), est, ecnt);
        }
        out_part = MoEPartition{est, ecnt, inter, is_tp};
        std::vector<kernels::ExpertWeightDesc> descs(ecnt);
        bool all_supported = true;
        int uniform_bpw = -1;
        for (int le = 0; le < ecnt; ++le) {
            int eid = est + le;
            std::string ep = pfx + "experts." + std::to_string(eid) + ".";
            const auto* w1 = weights_->find(ep + "w1.weight");
            const auto* w3 = weights_->find(ep + "w3.weight");
            const auto* w2 = weights_->find(ep + "w2.weight");
            if (!w1 || !w3 || !w2 ||
                (w1->dtype != TensorDType::EXL3_TRELLIS && w1->dtype != TensorDType::MXFP4_UE8M0) ||
                w3->dtype != w1->dtype || w2->dtype != w1->dtype ||
                w3->bpw_x100 != w1->bpw_x100 || w2->bpw_x100 != w1->bpw_x100 ||
                w3->flags != w1->flags || w2->flags != w1->flags) {
                all_supported = false;
                break;
            }
            bool aligned16 = (((reinterpret_cast<uintptr_t>(w1->data) & 15u) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w3->data) & 15u) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w2->data) & 15u) == 0));
            if (w1->dtype == TensorDType::EXL3_TRELLIS && aligned16) {
                int b = static_cast<int>(w1->bpw_x100);
                if (uniform_bpw == -1) uniform_bpw = b;
                else if (uniform_bpw != b) uniform_bpw = 0;
            } else {
                uniform_bpw = 0;
            }
            descs[le] = kernels::ExpertWeightDesc{
                eid, static_cast<uint32_t>(w1->dtype), w1->bpw_x100, w1->flags,
                w1->data, w1->scale, w1->aux,
                w3->data, w3->scale, w3->aux,
                w2->data, w2->scale, w2->aux
            };
        }
        if (all_supported && ecnt > 0) {
            dst_buf.allocate(descs.size() * sizeof(kernels::ExpertWeightDesc));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst_buf.data(), descs.data(),
                                             descs.size() * sizeof(kernels::ExpertWeightDesc),
                                             cudaMemcpyHostToDevice, stream_));
            if (out_uniform_bpw) *out_uniform_bpw = (uniform_bpw > 0) ? uniform_bpw : 0;
        } else if (out_uniform_bpw) {
            *out_uniform_bpw = 0;
        }
    };
    layer_expert_descs_.resize(cfg_.num_hidden_layers);
    layer_uniform_exl3_bpw_.assign(cfg_.num_hidden_layers, 0);
    layer_moe_part_.resize(cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        build_expert_table("layers." + std::to_string(l) + ".ffn.", cfg_.n_routed_experts,
                           layer_expert_descs_[l], layer_moe_part_[l], &layer_uniform_exl3_bpw_[l]);
    }
    if (has_dspark_) {
        mtp_expert_descs_.resize(cfg_.num_nextn_predict_layers);
        mtp_moe_part_.resize(cfg_.num_nextn_predict_layers);
        for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
            build_expert_table("mtp." + std::to_string(m) + ".ffn.", cfg_.dspark_n_routed_experts,
                               mtp_expert_descs_[m], mtp_moe_part_[m]);
        }
    }
    if (comm_->rank() == 0 && !layer_moe_part_.empty() && comm_->world_size() > 1) {
        const auto& mp = layer_moe_part_[0];
        std::cout << "[spark-infer] Routed MoE mode: " << (mp.is_tp ? "TP" : "EP")
                  << " (local_experts=" << mp.exp_count << ", local_inter=" << mp.inter_dim << ")\n";
    }

    // Auto-detect Attention sharding (supports TP=2 4/4 groups, uneven TP=3 3/3/2 groups, or replicated!)
    n_local_heads_ = cfg_.num_attention_heads;
    n_local_groups_ = cfg_.o_groups;
    tp_attn_ = false;
    if (comm_->world_size() > 1) {
        const auto* wqb0 = weights_->find("layers.0.attn.wq_b.weight");
        const auto* woa0 = weights_->find("layers.0.attn.wo_a.weight");
        if (wqb0 && woa0 && cfg_.head_dim > 0 && cfg_.o_lora_rank > 0 &&
            (wqb0->shape[0] % cfg_.head_dim) == 0 &&
            (woa0->shape[0] % cfg_.o_lora_rank) == 0) {
            int lh = static_cast<int>(wqb0->shape[0] / cfg_.head_dim);
            int lg = static_cast<int>(woa0->shape[0] / cfg_.o_lora_rank);
            if (lh > 0 && lh < cfg_.num_attention_heads && lg > 0 && lg < cfg_.o_groups) {
                n_local_heads_ = lh;
                n_local_groups_ = lg;
                tp_attn_ = true;
            }
        } else if (weights_->parallel_mode() == ParallelMode::TP_EP_2X) {
            int gs = 0, gc = 0, hs = 0, hc = 0;
            ModelConfig::attn_group_shard(cfg_.o_groups, cfg_.num_attention_heads,
                                          comm_->rank(), comm_->world_size(), gs, gc, hs, hc);
            n_local_heads_ = hc;
            n_local_groups_ = gc;
            tp_attn_ = true;
        }
        if (comm_->rank() == 0) {
            std::cout << "[spark-infer] Attention mode: " << (tp_attn_ ? "TP" : "Replicated")
                      << " (local_heads=" << n_local_heads_ << "/" << cfg_.num_attention_heads
                      << ", local_groups=" << n_local_groups_ << "/" << cfg_.o_groups << ")\n";
        }
    }

    // Preallocate reusable activation buffers & scratch arena (zero per-step cudaMalloc).
    // On single-node / replicated attention (64 local heads), cap prefill chunk at 2048 so
    // q + attn_o + h_next + idx_sc stay comfortably inside the 768 MiB ScratchArena & 112 GiB RSS budget.
    // On 3x Native TP=3 (tp_attn_ && MoE is TP -> 384 local experts, <=24 local heads), promote default
    // prefill chunk to 8192 whenever >=11 GiB unified RAM remains (cluster-lockstep across all ranks)
    // so L=8192 prefill streams 96.26 GB of routed MoE weights ONCE instead of twice!
    const auto& rcfg_init = RuntimeConfig::global();
    int max_chunk = std::min(rcfg_init.prefill_chunk, max_seq);
    if (!rcfg_init.prefill_chunk_explicit && tp_attn_ &&
        !layer_moe_part_.empty() && layer_moe_part_[0].is_tp &&
        cfg_.hidden_size > 1024 && max_seq > 4096) {
        max_chunk = std::min(8192, max_seq);
    }
    if (!tp_attn_ && cfg_.num_attention_heads >= 64) {
        max_chunk = std::min(max_chunk, 2048);
    }
    if (max_chunk > 4096 && cfg_.hidden_size > 1024) {
        const size_t avail_b = query_host_mem_available_bytes();
        // Require >= 11 GiB MemAvailable before allocating ~1.9 GiB (h_buf + scratch + main_hidden) + 2 GiB Radix
        // so >= 7+ GiB OS safety margin (>= 6 GiB hard constraint) is strictly preserved.
        if (avail_b > 0 && avail_b < (11ULL * 1024 * 1024 * 1024)) {
            max_chunk = 4096;
        }
        if (comm_->world_size() > 1) {
            int32_t local_mc = max_chunk;
            std::vector<int32_t> all_mc(static_cast<size_t>(comm_->world_size()), local_mc);
            comm_->all_gather_bytes_host(&local_mc, all_mc.data(), sizeof(int32_t));
            max_chunk = *std::min_element(all_mc.begin(), all_mc.end());
        }
        if (comm_->rank() == 0) {
            std::cout << "[spark-infer] Effective max_prefill_chunk: " << max_chunk << "\n";
        }
    }
    max_prefill_chunk_ = max_chunk;
    h_buf_.allocate(static_cast<size_t>(max_chunk) * cfg_.hc_mult * cfg_.hidden_size * sizeof(__nv_bfloat16));
    pre_mix_buf_.allocate(static_cast<size_t>(max_chunk) * cfg_.hc_mult * sizeof(float));

    int v_start = 0, v_count = 0;
    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), v_start, v_count);
    const auto* head_t = weights_->find("head.weight");
    const size_t local_v_cap = head_t ? std::max<size_t>(v_count, static_cast<size_t>(head_t->shape[0]))
                                      : static_cast<size_t>(v_count);
    // Size logits buffers for batched DSpark verification & multi-slot draft (up to max_batch * block_size)
    int max_ver_toks = std::max({8, cfg_.dspark_block_size + 2,
                                 RuntimeConfig::global().max_batch * std::max(1, cfg_.dspark_block_size)});
    logits_local_.allocate(static_cast<size_t>(max_ver_toks) * local_v_cap * sizeof(float));
    logits_full_.allocate(static_cast<size_t>(std::max(8, cfg_.dspark_block_size + 2)) * cfg_.vocab_size * sizeof(float));
    argmax_vals_dev_.allocate(static_cast<size_t>(max_chunk) * sizeof(float));
    argmax_idxs_dev_.allocate(static_cast<size_t>(max_chunk) * sizeof(int32_t));
    pos_dev_.allocate(static_cast<size_t>(max_chunk) * sizeof(int32_t));
    if (has_dspark_ && !cfg_.dspark_target_layer_ids.empty()) {
        size_t mh_stride = cfg_.dspark_target_layer_ids.size() * static_cast<size_t>(cfg_.hidden_size);
        main_hidden_dev_.allocate(static_cast<size_t>(max_chunk) * mh_stride * sizeof(__nv_bfloat16));
        last_mh_dev_.allocate(mh_stride * sizeof(__nv_bfloat16));
    }

    // Scratch arena sized generously for chunked prefill (up to max_chunk=2048/4096/8192) & decode
    size_t scratch_bytes = (max_chunk > 4096)
                               ? (1280ULL * 1024 * 1024)
                               : ((max_chunk > 2048 || (!tp_attn_ && cfg_.num_attention_heads >= 64 && max_chunk > 1024))
                                      ? (768ULL * 1024 * 1024)
                                      : (512ULL * 1024 * 1024));
    if (cfg_.hidden_size <= 1024) scratch_bytes = 32ULL * 1024 * 1024;
    scratch_.reserve(scratch_bytes);

    shared_topk_idxs_dev_.allocate(static_cast<size_t>(max_chunk) * (cfg_.sliding_window + cfg_.index_topk) * sizeof(int32_t));

    // Fixed buffers sized for kMaxGraphM (single-rank M=1 & multi-rank segmented M=1..6 CUDA Graphs!)
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int inter = cfg_.moe_intermediate_size;
    const size_t gm = static_cast<size_t>(kMaxGraphM);
    decode_h_next_.allocate(gm * hc * D * sizeof(__nv_bfloat16));
    decode_attn_pre_.allocate(gm * hc * sizeof(float));
    decode_attn_post_.allocate(gm * hc * sizeof(float));
    decode_attn_comb_.allocate(gm * hc * hc * sizeof(float));
    decode_ffn_pre_.allocate(gm * hc * sizeof(float));
    decode_ffn_post_.allocate(gm * hc * sizeof(float));
    decode_ffn_comb_.allocate(gm * hc * hc * sizeof(float));
    decode_x_col_.allocate(gm * D * sizeof(__nv_bfloat16));
    decode_x_norm_.allocate(gm * D * sizeof(__nv_bfloat16));
    decode_sub_out_.allocate(gm * D * sizeof(__nv_bfloat16));
    decode_router_logits_.allocate(gm * cfg_.n_routed_experts * sizeof(float));
    decode_topk_w_.allocate(gm * cfg_.num_experts_per_tok * sizeof(float));
    decode_topk_i_.allocate(gm * cfg_.num_experts_per_tok * sizeof(int32_t));
    decode_y_acc_f32_.allocate(gm * D * sizeof(float));
    decode_g_buf_.allocate(gm * inter * sizeof(__nv_bfloat16));
    decode_u_buf_.allocate(gm * inter * sizeof(__nv_bfloat16));
    decode_act_buf_.allocate(gm * std::max(1, cfg_.num_experts_per_tok) * inter * sizeof(__nv_bfloat16));
    const size_t sh_pre_m = std::max<size_t>(gm, 42u);
    shared_g_buf_.allocate(sh_pre_m * inter * sizeof(__nv_bfloat16));
    shared_u_buf_.allocate(sh_pre_m * inter * sizeof(__nv_bfloat16));
    shared_act_buf_.allocate(sh_pre_m * inter * sizeof(__nv_bfloat16));
    seg_qr_.allocate(gm * cfg_.q_lora_rank * sizeof(__nv_bfloat16));
    seg_qr_norm_.allocate(gm * cfg_.q_lora_rank * sizeof(__nv_bfloat16));
    seg_q_.allocate(gm * n_local_heads_ * cfg_.head_dim * sizeof(__nv_bfloat16));
    seg_kv_.allocate(gm * cfg_.head_dim * sizeof(__nv_bfloat16));
    seg_kv_norm_.allocate(gm * cfg_.head_dim * sizeof(__nv_bfloat16));
    seg_attn_o_.allocate(gm * n_local_heads_ * cfg_.head_dim * sizeof(__nv_bfloat16));
    seg_wo_mid_.allocate(gm * n_local_groups_ * cfg_.o_lora_rank * sizeof(__nv_bfloat16));
    shared_out_f32_.allocate(sh_pre_m * D * sizeof(float));
    noise_emb_dev_.allocate(static_cast<size_t>(D) * sizeof(__nv_bfloat16));
    noise_emb_ready_ = false;
    dspark_primary_kv0_ptr_ = (!mtp_window_kv_.empty()) ? mtp_window_kv_[0].data() : nullptr;
    dspark_idxs_win_ready_ = false;
    if (dspark_step_host_) {
        cudaFreeHost(dspark_step_host_);
        dspark_step_host_ = nullptr;
        dspark_step_dev_ = nullptr;
    }
    if (has_dspark_) {
        const size_t db = static_cast<size_t>(std::max(1, cfg_.dspark_block_size));
        const size_t dwin = static_cast<size_t>(std::max(1, cfg_.sliding_window));
        const size_t dmr = static_cast<size_t>(std::max(1, cfg_.dspark_markov_rank));
        dspark_emb0_.allocate(static_cast<size_t>(D) * sizeof(__nv_bfloat16));
        dspark_h_d_.allocate(db * hc * D * sizeof(__nv_bfloat16));
        dspark_pre_d_.allocate(db * hc * sizeof(float));
        dspark_dpos_.allocate(db * sizeof(int32_t));
        dspark_idxs_win_.allocate(db * (dwin + db) * sizeof(int32_t));
        dspark_kv_cat_.allocate((dwin + db) * cfg_.head_dim * sizeof(__nv_bfloat16));
        dspark_mk_e_.allocate(dmr * sizeof(__nv_bfloat16));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dspark_step_host_),
                                       sizeof(kernels::DSparkStepOut), cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dspark_step_dev_), dspark_step_host_, 0));
        dspark_attn_graphs_.assign(cfg_.num_nextn_predict_layers, nullptr);
        dspark_ffn_graphs_.assign(cfg_.num_nextn_predict_layers, nullptr);
        dspark_attn_warmed_.assign(cfg_.num_nextn_predict_layers, 0);
        dspark_ffn_warmed_.assign(cfg_.num_nextn_predict_layers, 0);
        dspark_head_graph_ = nullptr;
        dspark_head_warmed_ = 0;
    }
    if (batch_host_ring_) {
        cudaFreeHost(batch_host_ring_);
        batch_host_ring_ = nullptr;
    }
    batch_host_cap_ = 512ULL * 1024;
    SPARK_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&batch_host_ring_), batch_host_cap_));
    batch_host_off_ = 0;
    decode_ffn_graphs_.assign(cfg_.num_hidden_layers, nullptr);
    decode_ffn_warmed_.assign(cfg_.num_hidden_layers, 0);
    seg_attn_pre_graphs_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * kMaxGraphM, nullptr);
    seg_attn_post_graphs_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * kMaxGraphM, nullptr);
    seg_ffn_graphs_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * kMaxGraphM, nullptr);
    seg_attn_pre_warmed_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * kMaxGraphM, 0);
    seg_attn_post_warmed_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * kMaxGraphM, 0);
    seg_ffn_warmed_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * kMaxGraphM, 0);

    // S5 RadixAttention Prefix KV Cache aligned to lcm of CSA2 compression ratios
    int block_toks = 1;
    for (int r : cfg_.compress_ratios) {
        if (r > 1) block_toks = std::lcm(block_toks, r);
    }
    block_toks = std::max(2, block_toks);
    const size_t cache_mb = RuntimeConfig::global().radix_cache_mb;
    radix_cache_ = std::make_unique<RadixPrefixCache>(block_toks, cache_mb * 1024ULL * 1024ULL);

    // 32-layer Vision Encoder + 3x3 Aligner (auto-detected from checkpoint)
    vision_encoder_ = std::make_unique<VisionEncoder>(*weights_, cfg_);
    if (vision_encoder_->is_available()) {
        const size_t max_llm_toks = static_cast<size_t>(std::max(64, cfg_.vision_max_n_token));
        const size_t vr = static_cast<size_t>(std::max(1, cfg_.vision_downsample_ratio));
        const size_t max_vit_n = std::min<size_t>(512ULL * 512ULL, max_llm_toks * vr * vr);
        const size_t vdim = static_cast<size_t>(std::max(64, cfg_.vision_dim));
        const size_t vh = static_cast<size_t>(std::max(1, cfg_.vision_n_heads));
        const size_t vhead_dim = std::max<size_t>(1, vdim / vh);
        const size_t vinter = static_cast<size_t>(std::max<size_t>(vdim, cfg_.vision_inter_dim));
        const size_t vp = static_cast<size_t>(std::max(1, cfg_.vision_patch_size));
        const size_t emb_bytes = static_cast<size_t>(max_chunk) * (static_cast<size_t>(D) * 2 + 4);
        const size_t aligner_out_bytes = max_llm_toks * static_cast<size_t>(D) * 2;
        const size_t x_persist_bytes = max_vit_n * vdim * 4;  // x + x_norm BF16
        const size_t patch_tmp = max_vit_n * 3 * vp * vp * 2;
        const size_t attn_tmp = max_vit_n * (vhead_dim * 4 + vdim * 16);
        const size_t mlp_tmp = max_vit_n * (vhead_dim * 4 + vdim * 2 + vinter * 6);
        const size_t aligner_tmp = max_llm_toks * (vdim * vr * vr + static_cast<size_t>(D)) * 2;
        const size_t vis_need = emb_bytes + aligner_out_bytes + x_persist_bytes +
                                std::max({patch_tmp, attn_tmp, mlp_tmp, aligner_tmp}) + (16ULL * 1024 * 1024);
        if (scratch_.capacity() < vis_need) {
            scratch_.reserve(vis_need);
        }
        if (comm_->rank() == 0) {
            std::cout << "[spark-infer] Vision Encoder ENABLED (layers=" << vision_encoder_->num_layers()
                      << ", dim=" << cfg_.vision_dim << ", heads=" << cfg_.vision_n_heads
                      << ", patch=" << cfg_.vision_patch_size << ", r=" << cfg_.vision_downsample_ratio << ")\n";
        }
    }

    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DeepSeekV41Model::attach_engram_tables(const std::vector<std::string>& spke_paths,
                                            const std::string& engram_meta_path) {
    engram_tables_.clear();
    engram_wkv_sharded_.assign(spke_paths.size(), 0);
    // Auto-discover official engram_meta.bin next to the first .spke if not explicitly supplied
    std::string meta_p = engram_meta_path;
    if (meta_p.empty() && !spke_paths.empty()) {
        auto slash = spke_paths[0].rfind('/');
        meta_p = (slash == std::string::npos) ? "engram_meta.bin" : (spke_paths[0].substr(0, slash + 1) + "engram_meta.bin");
    }
    if (!meta_p.empty() && engram_hasher_.load_meta_bin(cfg_, meta_p)) {
        if (comm_->rank() == 0) {
            std::cout << "[spark-infer] Loaded official Engram hash metadata: " << meta_p << "\n";
        }
    } else if (!spke_paths.empty() && cfg_.hidden_size > 1024) {
        if (!RuntimeConfig::global().allow_synthetic_engram) {
            throw std::runtime_error(
                "Refusing to attach production Engram .spke tables without valid engram_meta.bin (tried: " +
                meta_p + "). Set SPARK_ALLOW_SYNTHETIC_ENGRAM=1 to override.");
        }
        if (comm_->rank() == 0) {
            std::cerr << "[spark-infer] WARNING: Using synthetic Engram hash table (engram_meta.bin missing)\n";
        }
    }
    const int full_cols = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_heads;
    const int full_in = full_cols * cfg_.engram_head_dim;
    size_t engram_max_rows = 262144;
    if (cfg_.hidden_size > 1024) {
        const size_t cache_mb = RuntimeConfig::global().engram_cache_mb;
        // Account for slab (head_dim+8) + cache_keys (8) + cache_ref (1) + unordered_map node/bucket (~56B)
        size_t per_row_bytes = static_cast<size_t>(cfg_.engram_head_dim) + 8u + 65u;
        engram_max_rows = std::max<size_t>(1024u, (cache_mb * 1024ULL * 1024ULL) / per_row_bytes);
        if (comm_->rank() == 0 && !spke_paths.empty()) {
            std::cout << "[spark-infer] Engram Clock cache: " << cache_mb
                      << " MiB/table (" << engram_max_rows << " rows/table)\n";
        }
    }
    for (size_t i = 0; i < spke_paths.size(); ++i) {
        auto tbl = std::make_unique<EngramTableNVMe>();
        tbl->open(spke_paths[i], engram_max_rows);
        engram_tables_.push_back(std::move(tbl));
        if (i < cfg_.engram_layer_ids.size() && comm_->world_size() >= 2 &&
            (full_cols % comm_->world_size()) == 0) {
            std::string nm = "layers." + std::to_string(cfg_.engram_layer_ids[i]) + ".engram.wkv.weight";
            const auto* wkv = weights_->find(nm);
            if (wkv && static_cast<int>(wkv->shape[1]) == full_in / comm_->world_size()) {
                engram_wkv_sharded_[i] = 1;
            }
        }
    }
}

void DeepSeekV41Model::reset_kv_cache() {
    token_history_.clear();
    image_mask_history_.clear();
    active_kv_source_layer_ = -1;
    shared_topk_seqlen_ = 0;
    shared_topk_comp_k_ = 0;
    shared_cand_seqlen_ = 0;
    shared_candidates_width_ = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        kv_caches_[l].window_kv.zero(stream_);
        kv_caches_[l].comp_len = 0;
        std::fill(kv_caches_[l].comp_kv_state.begin(), kv_caches_[l].comp_kv_state.end(), 0.0f);
        std::fill(kv_caches_[l].comp_score_state.begin(), kv_caches_[l].comp_score_state.end(), -1e30f);
        if (kv_caches_[l].comp_kv_ring_dev.bytes() > 0) {
            kv_caches_[l].comp_kv_ring_dev.zero(stream_);
            kv_caches_[l].comp_score_ring_dev.zero(stream_);
        }
    }
    for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DeepSeekV41Model::clear_radix_cache() {
    if (radix_cache_) radix_cache_->clear();
}

void DeepSeekV41Model::set_radix_cache_budget_mb(size_t mb) {
    if (radix_cache_) radix_cache_->set_max_bytes(mb * 1024ULL * 1024ULL);
}

RadixCacheStats DeepSeekV41Model::radix_cache_stats() const {
    return radix_cache_ ? radix_cache_->stats() : RadixCacheStats{};
}

void DeepSeekV41Model::print_profile(const char* label) const {
    if (!profile_enabled_ || prof_.calls <= 0) return;
    double n = static_cast<double>(prof_.calls);
    double sum = prof_.embed_ms + prof_.engram_ms + prof_.mhc_ms + prof_.attn_qkv_ms +
                 prof_.attn_comp_idx_ms + prof_.attn_csa2_ms + prof_.attn_wo_ms +
                 prof_.attn_rdma_ms + prof_.moe_gate_ms + prof_.moe_routed_ms +
                 prof_.moe_shared_rdma_ms + prof_.lm_head_ms + prof_.dspark_draft_ms;
    std::cout << "[PROFILE " << label << " | calls=" << prof_.calls << " | total=" << (sum / n) << " ms/call]\n"
              << "  embed=" << (prof_.embed_ms / n) << " ms"
              << "  engram=" << (prof_.engram_ms / n) << " ms"
              << "  mhc=" << (prof_.mhc_ms / n) << " ms\n"
              << "  attn_qkv=" << (prof_.attn_qkv_ms / n) << " ms"
              << "  attn_comp_idx=" << (prof_.attn_comp_idx_ms / n) << " ms"
              << "  attn_csa2=" << (prof_.attn_csa2_ms / n) << " ms\n"
              << "  attn_wo=" << (prof_.attn_wo_ms / n) << " ms"
              << "  attn_rdma=" << (prof_.attn_rdma_ms / n) << " ms\n"
              << "  moe_gate=" << (prof_.moe_gate_ms / n) << " ms"
              << "  moe_routed=" << (prof_.moe_routed_ms / n) << " ms"
              << "  moe_shared_rdma=" << (prof_.moe_shared_rdma_ms / n) << " ms\n"
              << "  lm_head=" << (prof_.lm_head_ms / n) << " ms"
              << "  dspark_draft=" << (prof_.dspark_draft_ms / n) << " ms\n" << std::flush;
}

RadixKVSnapshot DeepSeekV41Model::capture_kv_snapshot(int prefix_len,
                                                      const std::vector<uint16_t>* last_main_hidden,
                                                      bool capture_mtp_kv) {
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    RadixKVSnapshot snap;
    snap.prefix_len = prefix_len;
    snap.active_kv_source_layer = active_kv_source_layer_;
    snap.has_mtp_kv = false;
    snap.layers.resize(cfg_.num_hidden_layers);
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const int win_rows = std::min(prefix_len, win);
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& kc = kv_caches_[l];
        auto& dst = snap.layers[l];
        dst.window_rows = win_rows;
        dst.window_kv_bytes.resize(static_cast<size_t>(win_rows) * row_bytes);
        if (win_rows > 0) {
            // Store the live [prefix_len - win_rows .. prefix_len - 1] window chronologically.
            int h_start = (prefix_len - win_rows) % win_cap;
            int first_chunk = std::min(win_rows, win_cap - h_start);
            SPARK_CUDA_CHECK(cudaMemcpy(
                dst.window_kv_bytes.data(),
                kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                static_cast<size_t>(first_chunk) * row_bytes, cudaMemcpyDeviceToHost));
            int rem = win_rows - first_chunk;
            if (rem > 0) {
                SPARK_CUDA_CHECK(cudaMemcpy(
                    dst.window_kv_bytes.data() + static_cast<size_t>(first_chunk) * row_bytes,
                    kc.window_kv.data(),
                    static_cast<size_t>(rem) * row_bytes, cudaMemcpyDeviceToHost));
            }
        }
        if (cfg_.is_kv_source(l) && kc.comp_len > 0) {
            dst.comp_len = kc.comp_len;
            dst.comp_kv_fp4.resize(static_cast<size_t>(kc.comp_len) * (cfg_.head_dim / 2));
            dst.comp_kv_scale.resize(static_cast<size_t>(kc.comp_len) * (cfg_.head_dim / 16));
            dst.index_k.resize(static_cast<size_t>(kc.comp_len) * cfg_.index_head_dim * sizeof(__nv_bfloat16));
            SPARK_CUDA_CHECK(cudaMemcpy(dst.comp_kv_fp4.data(), kc.comp_kv_fp4.data(),
                                        dst.comp_kv_fp4.size(), cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(dst.comp_kv_scale.data(), kc.comp_kv_scale.data(),
                                        dst.comp_kv_scale.size(), cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(dst.index_k.data(), kc.index_k.data(),
                                        dst.index_k.size(), cudaMemcpyDeviceToHost));
        }
    }
    if (capture_mtp_kv && has_dspark_ && !mtp_window_kv_.empty()) {
        snap.has_mtp_kv = true;
        snap.mtp_window_kv_bytes.resize(mtp_window_kv_.size());
        for (size_t m = 0; m < mtp_window_kv_.size(); ++m) {
            snap.mtp_window_kv_bytes[m].resize(static_cast<size_t>(win_rows) * row_bytes);
            if (win_rows > 0) {
                SPARK_CUDA_CHECK(cudaMemcpy(snap.mtp_window_kv_bytes[m].data(), mtp_window_kv_[m].data(),
                                            snap.mtp_window_kv_bytes[m].size(), cudaMemcpyDeviceToHost));
            }
        }
    }
    if (last_main_hidden) {
        snap.last_main_hidden_bf16 = *last_main_hidden;
    }
    return snap;
}

void DeepSeekV41Model::restore_kv_snapshot(const RadixKVSnapshot& snap,
                                           const std::vector<int32_t>& prefix_tokens) {
    token_history_.assign(prefix_tokens.begin(), prefix_tokens.begin() + snap.prefix_len);
    image_mask_history_.clear();
    active_kv_source_layer_ = snap.active_kv_source_layer;
    shared_topk_seqlen_ = 0;
    shared_topk_comp_k_ = 0;
    shared_cand_seqlen_ = 0;
    shared_candidates_width_ = 0;

    const int win_cap = window_ring_cap();
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = kv_caches_[l];
        const auto& src = snap.layers[l];
        if (!src.window_kv_bytes.empty() && src.window_rows > 0) {
            int win_rows = src.window_rows;
            int h_start = (snap.prefix_len - win_rows) % win_cap;
            int first_chunk = std::min(win_rows, win_cap - h_start);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                src.window_kv_bytes.data(),
                static_cast<size_t>(first_chunk) * row_bytes, cudaMemcpyHostToDevice, stream_));
            int rem = win_rows - first_chunk;
            if (rem > 0) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    kc.window_kv.data(),
                    src.window_kv_bytes.data() + static_cast<size_t>(first_chunk) * row_bytes,
                    static_cast<size_t>(rem) * row_bytes, cudaMemcpyHostToDevice, stream_));
            }
        }
        kc.comp_len = src.comp_len;
        std::fill(kc.comp_kv_state.begin(), kc.comp_kv_state.end(), 0.0f);
        std::fill(kc.comp_score_state.begin(), kc.comp_score_state.end(), -1e30f);
        if (kc.comp_kv_ring_dev.bytes() > 0) {
            kc.comp_kv_ring_dev.zero(stream_);
            kc.comp_score_ring_dev.zero(stream_);
        }
        if (cfg_.is_kv_source(l) && src.comp_len > 0) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_fp4.data(), src.comp_kv_fp4.data(),
                                             src.comp_kv_fp4.size(), cudaMemcpyHostToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_scale.data(), src.comp_kv_scale.data(),
                                             src.comp_kv_scale.size(), cudaMemcpyHostToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.index_k.data(), src.index_k.data(),
                                             src.index_k.size(), cudaMemcpyHostToDevice, stream_));
        }
    }
    if (has_dspark_ && snap.has_mtp_kv && snap.mtp_window_kv_bytes.size() == mtp_window_kv_.size()) {
        for (size_t m = 0; m < mtp_window_kv_.size(); ++m) {
            if (!snap.mtp_window_kv_bytes[m].empty()) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(mtp_window_kv_[m].data(), snap.mtp_window_kv_bytes[m].data(),
                                                 snap.mtp_window_kv_bytes[m].size(), cudaMemcpyHostToDevice, stream_));
            }
        }
    } else if (has_dspark_) {
        for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
    }
}

std::vector<DeepSeekV41Model::CompressorCheckpoint> DeepSeekV41Model::save_compressor_checkpoints() const {
    std::vector<CompressorCheckpoint> out(cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        out[l].comp_len = kv_caches_[l].comp_len;
        if (!kv_caches_[l].comp_kv_state.empty()) {
            out[l].comp_kv_state = kv_caches_[l].comp_kv_state;
            out[l].comp_score_state = kv_caches_[l].comp_score_state;
        }
    }
    return out;
}

void DeepSeekV41Model::rollback_compressor_after_verify(const std::vector<CompressorCheckpoint>& saved,
                                                        int verify_start_pos,
                                                        int accepted_tokens) {
    const int new_end_pos = verify_start_pos + accepted_tokens;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (!cfg_.is_kv_source(l)) continue;
        int ratio = std::max(1, cfg_.compress_ratio(l));
        kv_caches_[l].comp_len = new_end_pos / ratio;
        // Restore pre-verify partial slots [0 .. verify_start_pos % ratio - 1] if we stayed in the
        // same partial group and rejected drafts could have wrapped modulo `ratio` over them.
        if (ratio > 1 && l < static_cast<int>(saved.size()) &&
            !saved[l].comp_kv_state.empty() &&
            (new_end_pos / ratio) == (verify_start_pos / ratio)) {
            int pre_slots = verify_start_pos % ratio;
            if (pre_slots > 0) {
                size_t elems = static_cast<size_t>(pre_slots) * cfg_.head_dim;
                std::memcpy(kv_caches_[l].comp_kv_state.data(),
                            saved[l].comp_kv_state.data(),
                            elems * sizeof(float));
                std::memcpy(kv_caches_[l].comp_score_state.data(),
                            saved[l].comp_score_state.data(),
                            elems * sizeof(float));
            }
        }
    }
}


}  // namespace spark
