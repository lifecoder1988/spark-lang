#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace spark {

struct DeepSeekV41Model::MoeDispatchCtx {
    int layer_id = 0;
    int seqlen = 0;
    bool is_mtp = false;
    int mtp_stage = 0;
    std::string pfx;
    int n_experts = 0;
    int topk = 0;
    int exp_start = 0;
    int exp_count = 0;
    int local_inter = 0;
    int ubpw_chk = 0;
    int sh_inter = 0;
    bool is_pure_mxfp4 = false;
    bool is_exl3_layer = false;
    bool is_uniform_exl3 = false;
    bool use_tc_prefill = false;
    bool use_mxfp4_tc_prefill = false;
    bool use_l2_dequant_prefill = false;
    bool use_fused_moe = false;
    bool eager_overlap_sh = false;
    bool eager_fused_shared_done = false;
    bool tc_shared_pre_done = false;
    bool prof_active = false;
    size_t moe_tmp_mark = 0;
    std::chrono::steady_clock::time_point tpm;
    const GpuBuffer* desc_buf = nullptr;
    float* topk_w = nullptr;
    int32_t* topk_i = nullptr;
    float* y_acc_f32 = nullptr;
    uint8_t* prequant_x_fp8 = nullptr;
    uint8_t* prequant_x_sc = nullptr;
    uint8_t* prequant_x_fp4 = nullptr;
    uint8_t* prequant_x_fp4_sc = nullptr;
};

void DeepSeekV41Model::moe_prepare_and_prelaunch_shared(const __nv_bfloat16* x_norm,
                                                        __nv_bfloat16* moe_out,
                                                        MoeDispatchCtx& ctx) {
    (void)moe_out;
    const auto* first_e = weights_->find(ctx.pfx + "experts." + std::to_string(ctx.exp_start) + ".w1.weight");
    ctx.is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0);
    ctx.is_exl3_layer = (!ctx.is_pure_mxfp4 && first_e && first_e->dtype == TensorDType::EXL3_TRELLIS);
    ctx.is_uniform_exl3 = (!ctx.is_pure_mxfp4 && (ctx.ubpw_chk == 250 || ctx.ubpw_chk == 275 || ctx.ubpw_chk == 300));

    ctx.use_tc_prefill = (!ctx.is_mtp && ctx.seqlen >= RuntimeConfig::exl3_tc_prefill_min_m_fast() && ctx.is_exl3_layer &&
                          ctx.desc_buf->bytes() > 0 && ctx.exp_count <= 1024 &&
                          (cfg_.hidden_size % 32 == 0) && (ctx.local_inter % 32 == 0));
    ctx.use_mxfp4_tc_prefill = (!ctx.is_mtp && ctx.seqlen >= 96 && ctx.is_pure_mxfp4 &&
                                ctx.desc_buf->bytes() > 0 && ctx.exp_count <= 1024 &&
                                (cfg_.hidden_size % 32 == 0) && (ctx.local_inter % 32 == 0));
    const bool any_tc_prefill = (ctx.use_tc_prefill || ctx.use_mxfp4_tc_prefill);
    const size_t fused_act_bytes = static_cast<size_t>(ctx.seqlen) * ctx.topk * ctx.local_inter * sizeof(__nv_bfloat16);
    ctx.use_l2_dequant_prefill = (!any_tc_prefill && ctx.seqlen >= RuntimeConfig::exl3_dequant_min_m_fast() &&
                                  ctx.is_uniform_exl3 &&
                                  (cfg_.hidden_size % 32 == 0) && (ctx.local_inter % 32 == 0));
    ctx.use_fused_moe = (!any_tc_prefill && !ctx.use_l2_dequant_prefill &&
                         fused_act_bytes <= (32ULL * 1024 * 1024) && ctx.desc_buf->bytes() > 0);

    const auto& sh_w1 = weights_->get(ctx.pfx + "shared_experts.w1.weight");
    const auto& sh_w3 = weights_->get(ctx.pfx + "shared_experts.w3.weight");
    const auto& sh_w2 = weights_->get(ctx.pfx + "shared_experts.w2.weight");
    ctx.sh_inter = static_cast<int>(sh_w1.shape[0]);
    ctx.eager_overlap_sh = (ctx.use_fused_moe && (ctx.is_uniform_exl3 || ctx.is_pure_mxfp4) &&
                            ctx.sh_inter < cfg_.moe_intermediate_size && comm_->world_size() > 1 &&
                            ctx.seqlen >= 1 && ctx.seqlen * ctx.topk <= 256 &&
                            (cfg_.hidden_size % 128 == 0) &&
                            (ctx.is_pure_mxfp4 || (ctx.local_inter % 128 == 0)));

    const bool can_prequant_reuse =
        (ctx.use_mxfp4_tc_prefill && (cfg_.hidden_size % 64 == 0) &&
         ((reinterpret_cast<uintptr_t>(x_norm) & 15u) == 0u) &&
         sh_w1.dtype == TensorDType::MXFP8_UE8M0 && sh_w3.dtype == TensorDType::MXFP8_UE8M0);
    if (can_prequant_reuse) {
        const size_t x_elems = static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size;
        ctx.prequant_x_fp8 = scratch_.alloc<uint8_t>(x_elems);
        ctx.prequant_x_sc  = scratch_.alloc<uint8_t>((x_elems + 31) / 32);
        const bool want_fp4 = (RuntimeConfig::fp4_tc_prefill_fast() &&
                               (cfg_.hidden_size % 64 == 0) && (ctx.local_inter % 64 == 0));
        if (want_fp4) {
            ctx.prequant_x_fp4 = scratch_.alloc<uint8_t>(x_elems / 2);
            ctx.prequant_x_fp4_sc = scratch_.alloc<uint8_t>((x_elems + 31) / 32);
            kernels::launch_quant_bf16_to_mxfp8_and_mxfp4_row32(
                x_norm, ctx.prequant_x_fp8, ctx.prequant_x_sc,
                ctx.prequant_x_fp4, ctx.prequant_x_fp4_sc, ctx.seqlen, cfg_.hidden_size, stream_);
        } else {
            kernels::launch_quant_bf16_to_mxfp8_row32(
                x_norm, ctx.prequant_x_fp8, ctx.prequant_x_sc, ctx.seqlen, cfg_.hidden_size, stream_);
        }
    }
    ctx.moe_tmp_mark = scratch_.mark();

    if (ctx.eager_overlap_sh) {
        const size_t need_sh = static_cast<size_t>(ctx.seqlen) * ctx.sh_inter * sizeof(__nv_bfloat16);
        const size_t need_so = static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size * sizeof(float);
        if (shared_act_buf_.bytes() < need_sh || shared_out_f32_.bytes() < need_so) invalidate_decode_graphs();
        if (shared_g_buf_.bytes() < need_sh) shared_g_buf_.allocate(need_sh);
        if (shared_u_buf_.bytes() < need_sh) shared_u_buf_.allocate(need_sh);
        if (shared_act_buf_.bytes() < need_sh) shared_act_buf_.allocate(need_sh);
        if (shared_out_f32_.bytes() < need_so) shared_out_f32_.allocate(need_so);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
        kernels::launch_shared_w13_swiglu(x_norm, sh_w1, sh_w3,
                                          shared_g_buf_.as<__nv_bfloat16>(), shared_u_buf_.as<__nv_bfloat16>(),
                                          shared_act_buf_.as<__nv_bfloat16>(), ctx.seqlen, ctx.sh_inter, cfg_.hidden_size,
                                          cfg_.swiglu_limit, shared_stream_);
        kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2, shared_out_f32_.as<float>(),
                                       ctx.seqlen, cfg_.hidden_size, ctx.sh_inter, false, shared_stream_);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));
    } else if (any_tc_prefill && ctx.sh_inter < cfg_.moe_intermediate_size && comm_->world_size() > 1) {
        bool shared_done = false;
        if (ctx.prequant_x_fp8 && sh_w2.dtype == TensorDType::MXFP8_UE8M0 && (ctx.sh_inter % 64 == 0)) {
            const size_t sh_elems = static_cast<size_t>(ctx.seqlen) * ctx.sh_inter;
            auto* sh_fp8 = scratch_.alloc<uint8_t>(sh_elems);
            auto* sh_sc  = scratch_.alloc<uint8_t>((sh_elems + 31) / 32);
            if (kernels::launch_shared_w13_swiglu_mxfp8_out_tc(
                    ctx.prequant_x_fp8, ctx.prequant_x_sc, sh_w1, sh_w3, sh_fp8, sh_sc,
                    ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, cfg_.swiglu_limit, stream_) &&
                kernels::launch_linear_mxfp8_prequant_f32_out(
                    sh_fp8, sh_sc, sh_w2, ctx.y_acc_f32, ctx.seqlen, cfg_.hidden_size, ctx.sh_inter, false, stream_)) {
                shared_done = true;
            } else {
                scratch_.restore(ctx.moe_tmp_mark);
            }
        }
        if (!shared_done) {
            auto* sh_a = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
            if (!(ctx.prequant_x_fp8 &&
                  kernels::launch_shared_w13_swiglu_mxfp8_prequant_tc(
                      ctx.prequant_x_fp8, ctx.prequant_x_sc, sh_w1, sh_w3, sh_a,
                      ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, cfg_.swiglu_limit, stream_))) {
                auto* sh_g = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
                auto* sh_u = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
                kernels::launch_linear(x_norm, sh_w1, sh_g, ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_linear(x_norm, sh_w3, sh_u, ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_swiglu_clamped(sh_g, sh_u, nullptr, sh_a, ctx.seqlen, ctx.sh_inter, cfg_.swiglu_limit, stream_);
            }
            kernels::launch_linear_f32_out(sh_a, sh_w2, ctx.y_acc_f32, ctx.seqlen, cfg_.hidden_size, ctx.sh_inter, false, stream_);
        }
        scratch_.restore(ctx.moe_tmp_mark);
        detail::record_profile_span(ctx.prof_active, stream_, prof_.moe_shared_rdma_ms, ctx.tpm);
        ctx.tc_shared_pre_done = true;
    } else {
        SPARK_CUDA_CHECK(cudaMemsetAsync(ctx.y_acc_f32, 0,
                                         static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size * sizeof(float), stream_));
    }
}

void DeepSeekV41Model::moe_run_fused_decode(const __nv_bfloat16* x_norm,
                                            __nv_bfloat16* moe_out,
                                            MoeDispatchCtx& ctx) {
    auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.topk * ctx.local_inter);
    const float* sh_ptr = ctx.eager_overlap_sh ? shared_out_f32_.as<float>() : nullptr;
    __nv_bfloat16* bf16_ptr = (ctx.eager_overlap_sh && use_bf16_rdma_) ? moe_out : nullptr;
    cudaEvent_t wait_ev = ctx.eager_overlap_sh ? ev_shared_done_ : nullptr;

    if (ctx.is_pure_mxfp4) {
        float* zero_y = (ctx.eager_overlap_sh && !(ctx.seqlen == 1 && ctx.topk <= 16)) ? ctx.y_acc_f32 : nullptr;
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            x_norm, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
            ctx.topk_i, ctx.topk_w, act_buf, ctx.exp_start, ctx.exp_count, ctx.topk,
            cfg_.hidden_size, ctx.local_inter, cfg_.swiglu_limit, stream_, ctx.seqlen, zero_y);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            act_buf, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
            ctx.topk_i, ctx.y_acc_f32, ctx.exp_start, ctx.exp_count, ctx.topk,
            cfg_.hidden_size, ctx.local_inter, stream_, ctx.seqlen, /*reuse_groups=*/true, sh_ptr, bf16_ptr, wait_ev);
        ctx.eager_fused_shared_done = ctx.eager_overlap_sh;
    } else if (kernels::launch_moe_decode_exl3_paired(
                   x_norm, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
                   ctx.topk_i, ctx.topk_w, act_buf, ctx.y_acc_f32,
                   ctx.exp_start, ctx.exp_count, ctx.topk, cfg_.hidden_size, ctx.local_inter,
                   cfg_.swiglu_limit, ctx.seqlen, ctx.ubpw_chk, stream_, sh_ptr, bf16_ptr, wait_ev)) {
        ctx.eager_fused_shared_done = ctx.eager_overlap_sh;
    } else {
        if (ctx.eager_overlap_sh && ctx.seqlen * ctx.topk > 256) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(ctx.y_acc_f32, 0,
                                             static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size * sizeof(float), stream_));
        }
        kernels::launch_moe_decode_w13_swiglu(
            x_norm, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
            ctx.topk_i, ctx.topk_w, act_buf, ctx.exp_start, ctx.exp_count, ctx.topk,
            cfg_.hidden_size, ctx.local_inter, cfg_.swiglu_limit, stream_, ctx.seqlen, ctx.ubpw_chk);
        kernels::launch_moe_decode_w2_reduce(
            act_buf, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
            ctx.topk_i, ctx.y_acc_f32, ctx.exp_start, ctx.exp_count, ctx.topk,
            cfg_.hidden_size, ctx.local_inter, stream_, ctx.seqlen, ctx.ubpw_chk, true, sh_ptr, bf16_ptr, wait_ev);
        ctx.eager_fused_shared_done = ctx.eager_overlap_sh;
    }
    scratch_.restore(ctx.moe_tmp_mark);
}

void DeepSeekV41Model::moe_run_bucketed_fallback(const __nv_bfloat16* x_norm, MoeDispatchCtx& ctx) {
    auto* g_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * cfg_.moe_intermediate_size);
    auto* u_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * cfg_.moe_intermediate_size);
    auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * cfg_.moe_intermediate_size);
    std::vector<float> h_w(static_cast<size_t>(ctx.seqlen) * ctx.topk);
    std::vector<int32_t> h_i(static_cast<size_t>(ctx.seqlen) * ctx.topk);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(h_w.data(), ctx.topk_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    SPARK_CUDA_CHECK(cudaMemcpyAsync(h_i.data(), ctx.topk_i, h_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto* exp_out = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size);
    auto* tok_in = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size);
    auto* tok_sc = scratch_.alloc<float>(ctx.seqlen);

    const int exp_end = ctx.exp_start + ctx.exp_count;
    std::vector<std::vector<std::pair<int, float>>> buckets(ctx.exp_count);
    for (int t = 0; t < ctx.seqlen; ++t) {
        for (int k = 0; k < ctx.topk; ++k) {
            const int eid = h_i[t * ctx.topk + k];
            if (eid >= ctx.exp_start && eid < exp_end) {
                buckets[eid - ctx.exp_start].emplace_back(t, h_w[t * ctx.topk + k]);
            }
        }
    }

    uint8_t* deq_fp8 = ctx.use_l2_dequant_prefill
                           ? scratch_.alloc<uint8_t>(static_cast<size_t>(cfg_.hidden_size) * ctx.local_inter)
                           : nullptr;
    uint8_t* deq_sc  = ctx.use_l2_dequant_prefill
                           ? scratch_.alloc<uint8_t>(static_cast<size_t>((cfg_.hidden_size + 31) / 32) * ((ctx.local_inter + 31) / 32))
                           : nullptr;

    for (int local_e = 0; local_e < ctx.exp_count; ++local_e) {
        const auto& items = buckets[local_e];
        if (items.empty()) continue;
        const int eid = ctx.exp_start + local_e;
        const int m_e = static_cast<int>(items.size());

        std::vector<float> scales_e(m_e);
        for (int j = 0; j < m_e; ++j) {
            const int t = items[j].first;
            scales_e[j] = items[j].second;
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                tok_in + static_cast<size_t>(j) * cfg_.hidden_size,
                x_norm + static_cast<size_t>(t) * cfg_.hidden_size,
                static_cast<size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(tok_sc, scales_e.data(), m_e * sizeof(float), cudaMemcpyHostToDevice, stream_));

        const std::string ep = ctx.pfx + "experts." + std::to_string(eid) + ".";
        if (ctx.use_l2_dequant_prefill) {
            const auto& w1 = weights_->get(ep + "w1.weight");
            const auto& w3 = weights_->get(ep + "w3.weight");
            const auto& w2 = weights_->get(ep + "w2.weight");
            MappedTensor tmp{};
            tmp.dtype = TensorDType::MXFP8_UE8M0;
            tmp.data = deq_fp8;
            tmp.scale = deq_sc;
            kernels::launch_exl3_dequant_to_mxfp8(w1.data, w1.scale, w1.aux, w1.flags, w1.bpw_x100, deq_fp8, deq_sc, ctx.local_inter, cfg_.hidden_size, stream_);
            kernels::launch_linear(tok_in, tmp, g_buf, m_e, ctx.local_inter, cfg_.hidden_size, false, stream_);
            kernels::launch_exl3_dequant_to_mxfp8(w3.data, w3.scale, w3.aux, w3.flags, w3.bpw_x100, deq_fp8, deq_sc, ctx.local_inter, cfg_.hidden_size, stream_);
            kernels::launch_linear(tok_in, tmp, u_buf, m_e, ctx.local_inter, cfg_.hidden_size, false, stream_);
            kernels::launch_swiglu_clamped(g_buf, u_buf, tok_sc, act_buf, m_e, ctx.local_inter, cfg_.swiglu_limit, stream_);
            kernels::launch_exl3_dequant_to_mxfp8(w2.data, w2.scale, w2.aux, w2.flags, w2.bpw_x100, deq_fp8, deq_sc, cfg_.hidden_size, ctx.local_inter, stream_);
            kernels::launch_linear(act_buf, tmp, exp_out, m_e, cfg_.hidden_size, ctx.local_inter, false, stream_);
        } else {
            kernels::launch_linear(tok_in, weights_->get(ep + "w1.weight"), g_buf, m_e, ctx.local_inter, cfg_.hidden_size, false, stream_);
            kernels::launch_linear(tok_in, weights_->get(ep + "w3.weight"), u_buf, m_e, ctx.local_inter, cfg_.hidden_size, false, stream_);
            kernels::launch_swiglu_clamped(g_buf, u_buf, tok_sc, act_buf, m_e, ctx.local_inter, cfg_.swiglu_limit, stream_);
            kernels::launch_linear(act_buf, weights_->get(ep + "w2.weight"), exp_out, m_e, cfg_.hidden_size, ctx.local_inter, false, stream_);
        }

        for (int j = 0; j < m_e; ++j) {
            kernels::launch_bf16_to_f32_add(
                ctx.y_acc_f32 + static_cast<size_t>(items[j].first) * cfg_.hidden_size,
                exp_out + static_cast<size_t>(j) * cfg_.hidden_size,
                cfg_.hidden_size, stream_);
        }
    }
    scratch_.restore(ctx.moe_tmp_mark);
}

void DeepSeekV41Model::moe_finish_shared_and_allreduce(const __nv_bfloat16* x_norm,
                                                       __nv_bfloat16* moe_out,
                                                       const MoeDispatchCtx& ctx,
                                                       std::vector<Communicator::AsyncCommHandle>* out_async_ar,
                                                       int async_strip_rows) {
    const auto& sh_w1 = weights_->get(ctx.pfx + "shared_experts.w1.weight");
    const auto& sh_w3 = weights_->get(ctx.pfx + "shared_experts.w3.weight");
    const auto& sh_w2 = weights_->get(ctx.pfx + "shared_experts.w2.weight");
    const size_t total_elems = static_cast<size_t>(ctx.seqlen) * cfg_.hidden_size;

    if (ctx.sh_inter < cfg_.moe_intermediate_size && comm_->world_size() > 1) {
        const bool use_strip_async = (use_bf16_rdma_ && out_async_ar != nullptr && async_strip_rows > 0);
        if (!ctx.eager_fused_shared_done) {
            if (ctx.eager_overlap_sh) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
            if (!ctx.tc_shared_pre_done) {
                auto* g_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
                auto* u_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
                auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
                kernels::launch_linear(x_norm, sh_w1, g_buf, ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_linear(x_norm, sh_w3, u_buf, ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_swiglu_clamped(g_buf, u_buf, nullptr, act_buf, ctx.seqlen, ctx.sh_inter, cfg_.swiglu_limit, stream_);
                kernels::launch_linear_f32_out(act_buf, sh_w2, ctx.y_acc_f32, ctx.seqlen, cfg_.hidden_size, ctx.sh_inter, true, stream_);
            }
            if (use_bf16_rdma_ && !use_strip_async) {
                kernels::launch_copy_f32_to_bf16(moe_out, ctx.y_acc_f32, total_elems, stream_);
            }
        }
        if (use_bf16_rdma_) {
            if (use_strip_async) {
                const int D = cfg_.hidden_size;
                out_async_ar->clear();
                for (int s0 = 0; s0 < ctx.seqlen; s0 += async_strip_rows) {
                    const int cs = std::min(async_strip_rows, ctx.seqlen - s0);
                    const size_t off = static_cast<size_t>(s0) * D;
                    const size_t cnt = static_cast<size_t>(cs) * D;
                    if (!ctx.eager_fused_shared_done) {
                        kernels::launch_copy_f32_to_bf16(moe_out + off, ctx.y_acc_f32 + off, cnt, stream_);
                    }
                    out_async_ar->push_back(comm_->all_reduce_sum_bf16_async(
                        reinterpret_cast<uint16_t*>(moe_out + off), cnt, stream_));
                }
                return;
            }
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(moe_out), total_elems, stream_);
        } else {
            comm_->all_reduce_sum_f32(ctx.y_acc_f32, total_elems, stream_);
            kernels::launch_copy_f32_to_bf16(moe_out, ctx.y_acc_f32, total_elems, stream_);
        }
        return;
    }

    if (comm_->world_size() > 1) {
        const size_t need_sh = static_cast<size_t>(ctx.seqlen) * ctx.sh_inter * sizeof(__nv_bfloat16);
        if (shared_act_buf_.bytes() < need_sh) invalidate_decode_graphs();
        if (shared_g_buf_.bytes() < need_sh) shared_g_buf_.allocate(need_sh);
        if (shared_u_buf_.bytes() < need_sh) shared_u_buf_.allocate(need_sh);
        if (shared_act_buf_.bytes() < need_sh) shared_act_buf_.allocate(need_sh);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
        kernels::launch_linear(x_norm, sh_w1, shared_g_buf_.as<__nv_bfloat16>(), ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, shared_stream_);
        kernels::launch_linear(x_norm, sh_w3, shared_u_buf_.as<__nv_bfloat16>(), ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, shared_stream_);
        kernels::launch_swiglu_clamped(shared_g_buf_.as<__nv_bfloat16>(), shared_u_buf_.as<__nv_bfloat16>(),
                                       nullptr, shared_act_buf_.as<__nv_bfloat16>(), ctx.seqlen, ctx.sh_inter, cfg_.swiglu_limit, shared_stream_);
        kernels::launch_linear(shared_act_buf_.as<__nv_bfloat16>(), sh_w2, moe_out, ctx.seqlen, cfg_.hidden_size, ctx.sh_inter, false, shared_stream_);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));

        comm_->all_reduce_sum_f32(ctx.y_acc_f32, total_elems, stream_);
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
        kernels::launch_add_f32_to_bf16(moe_out, ctx.y_acc_f32, total_elems, stream_);
        return;
    }

    auto* g_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
    auto* u_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
    auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ctx.seqlen) * ctx.sh_inter);
    kernels::launch_linear(x_norm, sh_w1, g_buf, ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, stream_);
    kernels::launch_linear(x_norm, sh_w3, u_buf, ctx.seqlen, ctx.sh_inter, cfg_.hidden_size, false, stream_);
    kernels::launch_swiglu_clamped(g_buf, u_buf, nullptr, act_buf, ctx.seqlen, ctx.sh_inter, cfg_.swiglu_limit, stream_);
    kernels::launch_linear_f32_out(act_buf, sh_w2, ctx.y_acc_f32, ctx.seqlen, cfg_.hidden_size, ctx.sh_inter, true, stream_);
    kernels::launch_copy_f32_to_bf16(moe_out, ctx.y_acc_f32, total_elems, stream_);
}

void DeepSeekV41Model::run_moe(int layer_id, const __nv_bfloat16* x_norm, __nv_bfloat16* moe_out,
                               int seqlen, bool is_mtp, int mtp_stage, const uint8_t* image_mask_dev,
                               std::vector<Communicator::AsyncCommHandle>* out_async_ar, int async_strip_rows) {
    MoeDispatchCtx ctx;
    ctx.layer_id = layer_id;
    ctx.seqlen = seqlen;
    ctx.is_mtp = is_mtp;
    ctx.mtp_stage = mtp_stage;
    ctx.pfx = is_mtp ? ("mtp." + std::to_string(mtp_stage) + ".ffn.")
                     : ("layers." + std::to_string(layer_id) + ".ffn.");
    ctx.n_experts = is_mtp ? cfg_.dspark_n_routed_experts : cfg_.n_routed_experts;
    ctx.topk = is_mtp ? cfg_.dspark_num_experts_per_tok : cfg_.num_experts_per_tok;
    const MoEPartition& mp = is_mtp ? mtp_moe_part_[mtp_stage] : layer_moe_part_[layer_id];
    ctx.exp_start = mp.exp_start;
    ctx.exp_count = mp.exp_count;
    ctx.local_inter = mp.inter_dim;
    ctx.ubpw_chk = (!is_mtp && layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size()))
                       ? layer_uniform_exl3_bpw_[layer_id]
                       : 0;
    ctx.desc_buf = is_mtp ? &mtp_expert_descs_[mtp_stage] : &layer_expert_descs_[layer_id];
    ctx.prof_active = (profile_enabled_ && !is_mtp);
    ctx.tpm = ctx.prof_active ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    auto* router_logits = scratch_.alloc<float>(static_cast<size_t>(seqlen) * ctx.n_experts);
    kernels::launch_linear_f32_out(x_norm, weights_->get(ctx.pfx + "gate.weight"),
                                   router_logits, seqlen, ctx.n_experts, cfg_.hidden_size, false, stream_);

    ctx.topk_w = scratch_.alloc<float>(static_cast<size_t>(seqlen) * ctx.topk);
    ctx.topk_i = scratch_.alloc<int32_t>(static_cast<size_t>(seqlen) * ctx.topk);
    const auto* gate_bias = weights_->find(ctx.pfx + "gate.bias");
    const auto* gate_bias_vl = (!is_mtp && image_mask_dev) ? weights_->find(ctx.pfx + "gate.bias_vl") : nullptr;
    kernels::launch_moe_gate(router_logits, gate_bias ? static_cast<const float*>(gate_bias->data) : nullptr,
                             ctx.topk_w, ctx.topk_i, seqlen, ctx.n_experts, ctx.topk,
                             cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_,
                             is_mtp ? 1.0f : expert_topp(),
                             gate_bias_vl ? static_cast<const float*>(gate_bias_vl->data) : nullptr,
                             image_mask_dev, is_mtp ? nullptr : expert_topp_dev_.as<float>());
    detail::record_profile_span(ctx.prof_active, stream_, prof_.moe_gate_ms, ctx.tpm);

    ctx.y_acc_f32 = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
    moe_prepare_and_prelaunch_shared(x_norm, moe_out, ctx);

    bool tc_prefill_done = false;
    if (ctx.use_mxfp4_tc_prefill) {
        const size_t x2_elems = static_cast<size_t>(seqlen) * ctx.topk * ctx.local_inter;
        const bool want_fp4_tc = (RuntimeConfig::fp4_tc_prefill_fast() &&
                                  (cfg_.hidden_size % 64 == 0) && (ctx.local_inter % 64 == 0));
        auto* tc_x2_buf = scratch_.alloc<uint8_t>(want_fp4_tc ? ((x2_elems + 1) / 2) : x2_elems);
        auto* tc_x2_sc  = scratch_.alloc<uint8_t>((x2_elems + 31) / 32);
        __nv_bfloat16* lm_bf16_out = (ctx.tc_shared_pre_done && use_bf16_rdma_) ? moe_out : nullptr;
        bool lm_wrote_bf16 = false;
        if (want_fp4_tc) {
            tc_prefill_done = kernels::launch_moe_prefill_mxf4_tc(
                x_norm, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
                ctx.topk_i, ctx.topk_w, tc_x2_buf, tc_x2_sc, ctx.y_acc_f32,
                ctx.exp_start, ctx.exp_count, ctx.topk, cfg_.hidden_size, ctx.local_inter,
                cfg_.swiglu_limit, seqlen, stream_, ctx.n_experts, lm_bf16_out, &lm_wrote_bf16,
                ctx.prequant_x_fp4, ctx.prequant_x_fp4_sc);
        }
        if (!tc_prefill_done) {
            if (want_fp4_tc) tc_x2_buf = scratch_.alloc<uint8_t>(x2_elems);
            tc_prefill_done = kernels::launch_moe_prefill_mxfp4_tc(
                x_norm, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
                ctx.topk_i, ctx.topk_w, tc_x2_buf, tc_x2_sc, ctx.y_acc_f32,
                ctx.exp_start, ctx.exp_count, ctx.topk, cfg_.hidden_size, ctx.local_inter,
                cfg_.swiglu_limit, seqlen, stream_, ctx.prequant_x_fp8, ctx.prequant_x_sc, ctx.n_experts,
                lm_bf16_out, &lm_wrote_bf16);
        }
        if (lm_wrote_bf16) ctx.eager_fused_shared_done = true;
        scratch_.restore(ctx.moe_tmp_mark);
    } else if (ctx.use_tc_prefill) {
        const size_t tc_elems = static_cast<size_t>(seqlen) * ctx.topk * ctx.local_inter;
        auto* tc_g = scratch_.alloc<__nv_bfloat16>(tc_elems);
        auto* tc_u = scratch_.alloc<__nv_bfloat16>(tc_elems);
        tc_prefill_done = kernels::launch_moe_prefill_exl3_fp8_tc(
            x_norm, ctx.desc_buf->as<kernels::ExpertWeightDesc>(),
            ctx.topk_i, ctx.topk_w, tc_g, tc_u, nullptr, ctx.y_acc_f32,
            ctx.exp_start, ctx.exp_count, ctx.topk, cfg_.hidden_size, ctx.local_inter,
            cfg_.swiglu_limit, seqlen, ctx.ubpw_chk, stream_, ctx.n_experts);
        scratch_.restore(ctx.moe_tmp_mark);
    }
    if (!tc_prefill_done && ctx.use_fused_moe) {
        moe_run_fused_decode(x_norm, moe_out, ctx);
    } else if (!tc_prefill_done) {
        moe_run_bucketed_fallback(x_norm, ctx);
    }

    detail::record_profile_span(ctx.prof_active, stream_, prof_.moe_routed_ms, ctx.tpm);
    moe_finish_shared_and_allreduce(x_norm, moe_out, ctx, out_async_ar, async_strip_rows);
    detail::record_profile_span(ctx.prof_active, stream_, prof_.moe_shared_rdma_ms, ctx.tpm);
}

}  // namespace spark
