#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/spkw_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace spark;

namespace {

void bench_one_topology(const char* label,
                        bool use_exl3,
                        int bpw_x100,
                        int local_active_experts,
                        int n_local_heads,
                        int n_local_groups,
                        int iters) {
    // Exact DeepSeek-V4.1-Flash-1214 full dimensions!
    const int D = 5120;
    const int I = 2304;
    const int H_dim = 512;
    const int q_lora = 1280;
    const int o_lora = 1024;
    const int sw_len = 128;
    const int comp_len = 512;
    const int topk = 6;

    cudaStream_t stream = nullptr;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));

    // Allocate full-size realistic Decode activations
    GpuBuffer x_in(D * 2), x_norm(D * 2), qr(q_lora * 2), q(n_local_heads * H_dim * 2);
    GpuBuffer sw_kv(sw_len * H_dim * 2), comp_fp4(comp_len * (H_dim / 2)), comp_sc(comp_len * (H_dim / 16));
    GpuBuffer attn_o(n_local_heads * H_dim * 2), wo_mid(n_local_groups * o_lora * 2), attn_out(D * 2);
    GpuBuffer attn_sink(n_local_heads * 4), topk_idxs((sw_len + comp_len) * 4);
    GpuBuffer inter_act(topk * I * 2), y_moe(D * 4);
    x_in.zero(stream); x_norm.zero(stream); sw_kv.zero(stream); comp_fp4.zero(stream); comp_sc.zero(stream);
    attn_sink.zero(stream); y_moe.zero(stream);

    std::vector<int32_t> h_idx(sw_len + comp_len);
    for (int i = 0; i < sw_len + comp_len; ++i) h_idx[i] = i;
    SPARK_CUDA_CHECK(cudaMemcpy(topk_idxs.data(), h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));

    // Deterministic PRNG filler so benchmarks reflect real divergent weights (never all-zero cache broadcast!)
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    auto fill_random_bytes = [&](void* dst, size_t nbytes, bool avoid_fp8_nan = true) {
        std::vector<uint8_t> tmp(nbytes);
        uint64_t s = rng_state;
        for (size_t i = 0; i < nbytes; ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            uint8_t b = static_cast<uint8_t>((s * 2685821657736338717ULL) >> 56);
            if (avoid_fp8_nan && (b & 0x7Fu) == 0x7Fu) b ^= 0x01u;
            tmp[i] = b;
        }
        rng_state = s;
        SPARK_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), nbytes, cudaMemcpyHostToDevice));
    };

    // Full-size MXFP8 attention dense weights
    auto make_mxfp8 = [&](int N, int K, GpuBuffer& dw, GpuBuffer& ds) -> MappedTensor {
        dw.allocate(static_cast<size_t>(N) * K);
        ds.allocate(static_cast<size_t>((N + 31) / 32) * ((K + 31) / 32));
        fill_random_bytes(dw.data(), dw.bytes(), true);
        SPARK_CUDA_CHECK(cudaMemset(ds.data(), 124, ds.bytes()));
        MappedTensor t;
        t.dtype = TensorDType::MXFP8_UE8M0;
        t.data = dw.data();
        t.scale = ds.data();
        return t;
    };

    GpuBuffer wqa_d, wqa_s, wqb_d, wqb_s, wob_d, wob_s, woa_d, woa_s;
    auto wqa = make_mxfp8(q_lora, D, wqa_d, wqa_s);
    auto wqb = make_mxfp8(n_local_heads * H_dim, q_lora, wqb_d, wqb_s);
    auto wob = make_mxfp8(D, n_local_groups * o_lora, wob_d, wob_s);
    int grp_in = (n_local_heads * H_dim) / n_local_groups;
    // Real DeepSeek-V4.1-Flash-1214 stores wo_a natively as MXFP8 (half VRAM, 2x bandwidth!)
    auto woa = make_mxfp8(n_local_groups * o_lora, grp_in, woa_d, woa_s);

    // Allocate `local_active_experts` distinct full-size [2304, 5120] & [5120, 2304] routed experts
    // so L2 cache is realistically flushed across distinct expert weights just like real inference!
    std::vector<GpuBuffer> exp_bufs;
    std::vector<kernels::ExpertWeightDesc> h_descs(local_active_experts);
    int tile_bytes = (256 * bpw_x100 / 100) / 8;

    for (int e = 0; e < local_active_experts; ++e) {
        auto alloc_w = [&](int N, int K, const void*& dp, const void*& sp, const void*& ap) {
            if (use_exl3) {
                size_t nt = static_cast<size_t>(N / 16) * (K / 16);
                exp_bufs.emplace_back(nt * tile_bytes);
                fill_random_bytes(exp_bufs.back().data(), exp_bufs.back().bytes(), false);
                dp = exp_bufs.back().data();
                exp_bufs.emplace_back(nt * 2);
                SPARK_CUDA_CHECK(cudaMemset(exp_bufs.back().data(), 0x3C, nt * 2));
                sp = exp_bufs.back().data();
                exp_bufs.emplace_back(N + K);
                SPARK_CUDA_CHECK(cudaMemset(exp_bufs.back().data(), 1, N + K));
                ap = exp_bufs.back().data();
            } else {
                exp_bufs.emplace_back(static_cast<size_t>(N) * (K / 2));
                fill_random_bytes(exp_bufs.back().data(), exp_bufs.back().bytes(), false);
                dp = exp_bufs.back().data();
                exp_bufs.emplace_back(static_cast<size_t>(N) * (K / 32));
                SPARK_CUDA_CHECK(cudaMemset(exp_bufs.back().data(), 124, exp_bufs.back().bytes()));
                sp = exp_bufs.back().data();
                ap = nullptr;
            }
        };
        auto& ed = h_descs[e];
        ed.expert_id = e;
        ed.dtype = static_cast<uint32_t>(use_exl3 ? TensorDType::EXL3_TRELLIS : TensorDType::MXFP4_UE8M0);
        ed.bpw_x100 = use_exl3 ? bpw_x100 : 425;
        ed.flags = use_exl3 ? 1 : 0;
        alloc_w(I, D, ed.w1_data, ed.w1_scale, ed.w1_aux);
        alloc_w(I, D, ed.w3_data, ed.w3_scale, ed.w3_aux);
        alloc_w(D, I, ed.w2_data, ed.w2_scale, ed.w2_aux);
    }

    GpuBuffer d_descs(h_descs.size() * sizeof(kernels::ExpertWeightDesc));
    SPARK_CUDA_CHECK(cudaMemcpy(d_descs.data(), h_descs.data(), d_descs.bytes(), cudaMemcpyHostToDevice));

    // Only `local_active_experts` of the 6 slots hit this rank (3 on 2x Spark, 2 on 3x Spark!)
    std::vector<int32_t> h_eids(topk, 999);
    std::vector<float> h_ewts(topk, 0.25f);
    for (int i = 0; i < local_active_experts; ++i) h_eids[i] = i;
    GpuBuffer d_eids(topk * 4), d_ewts(topk * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(d_eids.data(), h_eids.data(), topk * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(d_ewts.data(), h_ewts.data(), topk * 4, cudaMemcpyHostToDevice));

    auto run_layer_step = [&]() {
        kernels::launch_linear(x_norm.as<__nv_bfloat16>(), wqa, qr.as<__nv_bfloat16>(), 1, q_lora, D, false, stream);
        kernels::launch_linear(qr.as<__nv_bfloat16>(), wqb, q.as<__nv_bfloat16>(), 1, n_local_heads * H_dim, q_lora, false, stream);
        kernels::launch_csa2_sparse_attn(
            q.as<__nv_bfloat16>(), sw_kv.as<__nv_bfloat16>(),
            comp_fp4.as<uint8_t>(), comp_sc.as<uint8_t>(),
            attn_sink.as<float>(), topk_idxs.as<int32_t>(), attn_o.as<__nv_bfloat16>(),
            1, n_local_heads, H_dim, sw_len, comp_len, sw_len + comp_len,
            1.0f / std::sqrt(static_cast<float>(H_dim)), stream);
        kernels::launch_grouped_wo_a_tensor(attn_o.as<__nv_bfloat16>(), woa,
                                            wo_mid.as<__nv_bfloat16>(), 1, n_local_groups, o_lora, grp_in, stream);
        kernels::launch_linear(wo_mid.as<__nv_bfloat16>(), wob, attn_out.as<__nv_bfloat16>(),
                               1, D, n_local_groups * o_lora, false, stream);
        // Zero-host-sync Fused GPU MoE Decode!
        SPARK_CUDA_CHECK(cudaMemsetAsync(y_moe.data(), 0, D * 4, stream));
        if (use_exl3) {
            kernels::launch_moe_decode_w13_swiglu(
                x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), d_ewts.as<float>(), inter_act.as<__nv_bfloat16>(),
                0, local_active_experts, topk, D, I, 10.0f, stream, 1, bpw_x100);
            kernels::launch_moe_decode_w2_reduce(
                inter_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), y_moe.as<float>(),
                0, local_active_experts, topk, D, I, stream, 1, bpw_x100);
        } else {
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), d_ewts.as<float>(), inter_act.as<__nv_bfloat16>(),
                0, local_active_experts, topk, D, I, 10.0f, stream, 1);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                inter_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), y_moe.as<float>(),
                0, local_active_experts, topk, D, I, stream, 1);
        }
    };

    // 0. Per-kernel microsecond breakdown (find the exact bottleneck!)
    auto time_op = [&](const char* op_name, auto&& fn) {
        fn();
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto s0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) fn();
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto s1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(s1 - s0).count() / 20.0;
        std::cout << "    " << op_name << ": " << us << " us\n";
    };
    std::cout << "  [" << label << "] per-kernel breakdown:\n";
    time_op("wq_a (MXFP8)", [&]() { kernels::launch_linear(x_norm.as<__nv_bfloat16>(), wqa, qr.as<__nv_bfloat16>(), 1, q_lora, D, false, stream); });
    time_op("wq_b (MXFP8)", [&]() { kernels::launch_linear(qr.as<__nv_bfloat16>(), wqb, q.as<__nv_bfloat16>(), 1, n_local_heads * H_dim, q_lora, false, stream); });
    time_op("csa2_attn   ", [&]() {
        kernels::launch_csa2_sparse_attn(
            q.as<__nv_bfloat16>(), sw_kv.as<__nv_bfloat16>(),
            comp_fp4.as<uint8_t>(), comp_sc.as<uint8_t>(),
            attn_sink.as<float>(), topk_idxs.as<int32_t>(), attn_o.as<__nv_bfloat16>(),
            1, n_local_heads, H_dim, sw_len, comp_len, sw_len + comp_len,
            1.0f / std::sqrt(static_cast<float>(H_dim)), stream);
    });
    time_op("wo_a (MXFP8)", [&]() {
        kernels::launch_grouped_wo_a_tensor(attn_o.as<__nv_bfloat16>(), woa,
                                            wo_mid.as<__nv_bfloat16>(), 1, n_local_groups, o_lora, grp_in, stream);
    });
    time_op("wo_b (MXFP8)", [&]() {
        kernels::launch_linear(wo_mid.as<__nv_bfloat16>(), wob, attn_out.as<__nv_bfloat16>(),
                               1, D, n_local_groups * o_lora, false, stream);
    });
    time_op("moe_w13_swi ", [&]() {
        if (use_exl3) {
            kernels::launch_moe_decode_w13_swiglu(
                x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), d_ewts.as<float>(), inter_act.as<__nv_bfloat16>(),
                0, local_active_experts, topk, D, I, 10.0f, stream, 1, bpw_x100);
        } else {
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), d_ewts.as<float>(), inter_act.as<__nv_bfloat16>(),
                0, local_active_experts, topk, D, I, 10.0f, stream, 1);
        }
    });
    time_op("moe_w2_red  ", [&]() {
        SPARK_CUDA_CHECK(cudaMemsetAsync(y_moe.data(), 0, D * 4, stream));
        if (use_exl3) {
            kernels::launch_moe_decode_w2_reduce(
                inter_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), y_moe.as<float>(),
                0, local_active_experts, topk, D, I, stream, 1, bpw_x100);
        } else {
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                inter_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                d_eids.as<int32_t>(), y_moe.as<float>(),
                0, local_active_experts, topk, D, I, stream, 1);
        }
    });

    // 1. Eager stream timing
    for (int w = 0; w < 5; ++w) run_layer_step();
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) run_layer_step();
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::steady_clock::now();
    double eager_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    // 2. CUDA Graph captured timing (zero launch overhead!)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    SPARK_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    run_layer_step();
    SPARK_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    SPARK_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < 5; ++w) SPARK_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

    auto g0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) SPARK_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto g1 = std::chrono::steady_clock::now();
    double graph_ms = std::chrono::duration<double, std::milli>(g1 - g0).count() / iters;

    // Project 40-layer full model + measured CX7 RoCE v2 RDMA overhead (0.43 ms for 2x, 0.24 ms for 3x)
    double rdma_ms = (local_active_experts == 3) ? 0.43 : 0.24;
    double tot_40l_ms = graph_ms * 40.0 + rdma_ms;
    double raw_tps = 1000.0 / tot_40l_ms;

    std::cout << "[" << label << "] eager=" << eager_ms << " ms/L | cuda_graph=" << graph_ms
              << " ms/L | 40L+RoCE=" << tot_40l_ms << " ms/tok -> "
              << raw_tps << " tok/s (plain), ~" << (raw_tps * 2.2) << " tok/s (w/ DSpark 2.2x)\n";

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    kernels::release_stream_scratch(stream);
    cudaStreamDestroy(stream);
}

void bench_sm121a_tc_prefill_verify() {
    // Benchmark S2 Blackwell sm_121a Tensor Core Batched GEMM for DSpark Verify (M=6) & Prefill (M=128)
    // on real 1214 Attention Projection [16384 x 1280] MXFP8 and Expert [2304 x 5120] MXFP4!
    cudaStream_t stream = nullptr;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));

    const int N8 = 16384, K8 = 1280;
    const int N4 = 2304,  K4 = 5120;
    GpuBuffer w8_d(static_cast<size_t>(N8) * K8), w8_s(static_cast<size_t>(N8 / 32) * (K8 / 32));
    GpuBuffer w4_d(static_cast<size_t>(N4) * (K4 / 2)), w4_s(static_cast<size_t>(N4) * (K4 / 32));
    w8_d.zero(stream); SPARK_CUDA_CHECK(cudaMemset(w8_s.data(), 124, w8_s.bytes()));
    w4_d.zero(stream); SPARK_CUDA_CHECK(cudaMemset(w4_s.data(), 124, w4_s.bytes()));
    MappedTensor t8;
    t8.name = "wq_b_mxfp8"; t8.dtype = TensorDType::MXFP8_UE8M0;
    t8.data = w8_d.data(); t8.scale = w8_s.data();
    MappedTensor t4;
    t4.name = "exp_mxfp4"; t4.dtype = TensorDType::MXFP4_UE8M0;
    t4.data = w4_d.data(); t4.scale = w4_s.data();

    std::cout << "=== S2 Blackwell sm_121a Tensor Core Verify (M=6) & Prefill (M=128) Benchmark ===\n";
    for (int M : {1, 6, 32, 128}) {
        GpuBuffer x8(static_cast<size_t>(M) * K8 * 2), y8(static_cast<size_t>(M) * N8 * 2);
        GpuBuffer x4(static_cast<size_t>(M) * K4 * 2), y4(static_cast<size_t>(M) * N4 * 2);
        x8.zero(stream); x4.zero(stream);

        auto bench_t = [&](const MappedTensor& wt, const GpuBuffer& x, GpuBuffer& y, int N, int K) {
            for (int w = 0; w < 5; ++w) kernels::launch_linear(x.as<__nv_bfloat16>(), wt, y.as<__nv_bfloat16>(), M, N, K, false, stream);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            auto s0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 30; ++i) kernels::launch_linear(x.as<__nv_bfloat16>(), wt, y.as<__nv_bfloat16>(), M, N, K, false, stream);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            auto s1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(s1 - s0).count() / 30.0;
        };
        double u8 = bench_t(t8, x8, y8, N8, K8);
        double u4 = bench_t(t4, x4, y4, N4, K4);
        std::cout << "  M=" << M << " | wq_b MXFP8 [16384x1280]: " << u8 << " us (" << (u8 / M) << " us/tok)"
                  << " | expert MXFP4 [2304x5120]: " << u4 << " us (" << (u4 / M) << " us/tok)\n";
    }
    kernels::release_stream_scratch(stream);
    cudaStreamDestroy(stream);
}

void bench_tp3_bottleneck_roofline() {
    // Exact TP=3 bottleneck rank (24 heads, 3 o_groups, local_inter=768, 384 routed MXFP4 experts)
    // Allocates 64 distinct cold routed experts (401 MB > 16x 24 MiB L2) + 8 distinct mHC/dense sets
    // so every timed iteration streams cold LPDDR5X weights instead of hitting L2!
    const int D = 5120;
    const int hc = 4;
    const int I_local = 768;
    const int H_local = 24;
    const int G_local = 3;
    const int H_dim = 512;
    const int q_lora = 1280;
    const int o_lora = 1024;
    const int grp_in = (H_local * H_dim) / G_local;  // 4096
    const int topk = 6;
    const int n_pool_exp = 96;  // 96 * 6.267 MB = 601.6 MB cold MXFP4 pool (25x L2 cache!)

    cudaStream_t stream = nullptr;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto fill_rand = [&](void* dst, size_t nbytes, bool avoid_fp8_nan = true) {
        std::vector<uint8_t> tmp(nbytes);
        uint64_t s = rng;
        for (size_t i = 0; i < nbytes; ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            uint8_t b = static_cast<uint8_t>((s * 2685821657736338717ULL) >> 56);
            if (avoid_fp8_nan && (b & 0x7Fu) == 0x7Fu) b ^= 0x01u;
            tmp[i] = b;
        }
        rng = s;
        SPARK_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), nbytes, cudaMemcpyHostToDevice));
    };

    auto make_mxfp8 = [&](int N, int K, GpuBuffer& dw, GpuBuffer& ds) -> MappedTensor {
        dw.allocate(static_cast<size_t>(N) * K);
        ds.allocate(static_cast<size_t>((N + 31) / 32) * ((K + 31) / 32));
        fill_rand(dw.data(), dw.bytes(), true);
        SPARK_CUDA_CHECK(cudaMemset(ds.data(), 125, ds.bytes()));
        MappedTensor t;
        t.dtype = TensorDType::MXFP8_UE8M0;
        t.data = dw.data();
        t.scale = ds.data();
        return t;
    };

    // 8 cold sets of dense weights (~620 MB total) to defeat 24 MiB L2 caching
    constexpr int kSets = 8;
    std::vector<GpuBuffer> dense_bufs;
    dense_bufs.reserve(kSets * 20);
    struct DenseSet {
        MappedTensor wqa, wqb, wkv, woa, wob, sh1, sh3, sh2, gate;
        const float* hc_fn;
        const float* hc_scale;
        const float* hc_base;
    };
    std::vector<DenseSet> sets(kSets);
    for (int s = 0; s < kSets; ++s) {
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].wqa = make_mxfp8(q_lora, D, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].wqb = make_mxfp8(H_local * H_dim, q_lora, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].wkv = make_mxfp8(H_dim, D, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].woa = make_mxfp8(G_local * o_lora, grp_in, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].wob = make_mxfp8(D, G_local * o_lora, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].sh1 = make_mxfp8(I_local, D, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].sh3 = make_mxfp8(I_local, D, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(); dense_bufs.emplace_back();
        sets[s].sh2 = make_mxfp8(D, I_local, dense_bufs[dense_bufs.size() - 2], dense_bufs.back());
        dense_bufs.emplace_back(384ULL * D * 2);
        SPARK_CUDA_CHECK(cudaMemset(dense_bufs.back().data(), 0x38, dense_bufs.back().bytes()));
        sets[s].gate.dtype = TensorDType::BF16;
        sets[s].gate.data = dense_bufs.back().data();
        dense_bufs.emplace_back(24ULL * hc * D * 4);
        SPARK_CUDA_CHECK(cudaMemset(dense_bufs.back().data(), 0x3B, dense_bufs.back().bytes()));
        sets[s].hc_fn = dense_bufs.back().as<float>();
        dense_bufs.emplace_back(3 * 4);
        sets[s].hc_scale = dense_bufs.back().as<float>();
        dense_bufs.emplace_back(24 * 4);
        sets[s].hc_base = dense_bufs.back().as<float>();
    }

    std::vector<GpuBuffer> exp_bufs;
    exp_bufs.reserve(n_pool_exp * 6);
    std::vector<kernels::ExpertWeightDesc> h_descs(n_pool_exp);
    for (int e = 0; e < n_pool_exp; ++e) {
        auto alloc_m4 = [&](int N, int K, const void*& dp, const void*& sp) {
            exp_bufs.emplace_back(static_cast<size_t>(N) * (K / 2));
            fill_rand(exp_bufs.back().data(), exp_bufs.back().bytes(), false);
            dp = exp_bufs.back().data();
            exp_bufs.emplace_back(static_cast<size_t>(N) * (K / 32));
            SPARK_CUDA_CHECK(cudaMemset(exp_bufs.back().data(), 125, exp_bufs.back().bytes()));
            sp = exp_bufs.back().data();
        };
        auto& ed = h_descs[e];
        ed.expert_id = e;
        ed.dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
        ed.bpw_x100 = 425;
        ed.flags = 0;
        ed.w1_aux = ed.w3_aux = ed.w2_aux = nullptr;
        alloc_m4(I_local, D, ed.w1_data, ed.w1_scale);
        alloc_m4(I_local, D, ed.w3_data, ed.w3_scale);
        alloc_m4(D, I_local, ed.w2_data, ed.w2_scale);
    }
    GpuBuffer d_descs(h_descs.size() * sizeof(kernels::ExpertWeightDesc));
    SPARK_CUDA_CHECK(cudaMemcpy(d_descs.data(), h_descs.data(), d_descs.bytes(), cudaMemcpyHostToDevice));

    const int max_m = 8192;
    GpuBuffer h_stream(static_cast<size_t>(max_m) * hc * D * 2), h_next(static_cast<size_t>(max_m) * hc * D * 2);
    GpuBuffer pre_mix(static_cast<size_t>(max_m) * hc * 4), post_mix(static_cast<size_t>(max_m) * hc * 4), comb_mix(static_cast<size_t>(max_m) * 16 * 4);
    GpuBuffer norm_w(D * 2), x_norm(static_cast<size_t>(max_m) * D * 2), sub_out(static_cast<size_t>(max_m) * D * 2);
    GpuBuffer qr(static_cast<size_t>(max_m) * q_lora * 2), q(static_cast<size_t>(max_m) * H_local * H_dim * 2), kv(static_cast<size_t>(max_m) * H_dim * 2);
    GpuBuffer wo_mid(static_cast<size_t>(max_m) * G_local * o_lora * 2), rlog(static_cast<size_t>(max_m) * 384 * 4);
    GpuBuffer sh_g(static_cast<size_t>(max_m) * I_local * 2), sh_u(static_cast<size_t>(max_m) * I_local * 2), sh_a(static_cast<size_t>(max_m) * I_local * 2), sh_out(static_cast<size_t>(max_m) * D * 4);
    GpuBuffer inter_act(static_cast<size_t>(max_m) * topk * I_local * 2), y_acc(static_cast<size_t>(max_m) * D * 4);
    GpuBuffer x2_fp8(static_cast<size_t>(max_m) * topk * I_local), x2_sc(static_cast<size_t>(max_m) * topk * (I_local / 32));
    h_stream.zero(stream); h_next.zero(stream); pre_mix.zero(stream); norm_w.zero(stream); sub_out.zero(stream);

    // Full 384-expert cold pool (2.41 GB) for realistic TP=3 Binomial(M*6, 1/384) Prefill MoE benchmark!
    const int n_full_exp = 384;
    std::vector<GpuBuffer> extra_exp_bufs;
    extra_exp_bufs.reserve((n_full_exp - n_pool_exp) * 6);
    std::vector<kernels::ExpertWeightDesc> h_descs384(n_full_exp);
    for (int e = 0; e < n_full_exp; ++e) {
        if (e < n_pool_exp) {
            h_descs384[e] = h_descs[e];
            h_descs384[e].expert_id = e;
            continue;
        }
        auto alloc_m4_e = [&](int N, int K, const void*& dp, const void*& sp) {
            extra_exp_bufs.emplace_back(static_cast<size_t>(N) * (K / 2));
            fill_rand(extra_exp_bufs.back().data(), extra_exp_bufs.back().bytes(), false);
            dp = extra_exp_bufs.back().data();
            extra_exp_bufs.emplace_back(static_cast<size_t>(N) * (K / 32));
            SPARK_CUDA_CHECK(cudaMemset(extra_exp_bufs.back().data(), 125, extra_exp_bufs.back().bytes()));
            sp = extra_exp_bufs.back().data();
        };
        auto& ed = h_descs384[e];
        ed.expert_id = e;
        ed.dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
        ed.bpw_x100 = 425;
        ed.flags = 0;
        ed.w1_aux = ed.w3_aux = ed.w2_aux = nullptr;
        alloc_m4_e(I_local, D, ed.w1_data, ed.w1_scale);
        alloc_m4_e(I_local, D, ed.w3_data, ed.w3_scale);
        alloc_m4_e(D, I_local, ed.w2_data, ed.w2_scale);
    }
    GpuBuffer d_descs384(h_descs384.size() * sizeof(kernels::ExpertWeightDesc));
    SPARK_CUDA_CHECK(cudaMemcpy(d_descs384.data(), h_descs384.data(), d_descs384.bytes(), cudaMemcpyHostToDevice));

    // Prepare cold rotating expert IDs for M=1 (16 steps x 6 distinct experts) and M=6 (4 steps x 24 experts, some grouped!)
    std::vector<GpuBuffer> eids_m1(16), ewts_m1(16);
    for (int s = 0; s < 16; ++s) {
        std::vector<int32_t> id(topk);
        std::vector<float> wt(topk, 1.0f / 6.0f);
        for (int k = 0; k < topk; ++k) id[k] = (s * topk + k) % n_pool_exp;
        eids_m1[s].allocate(topk * 4); ewts_m1[s].allocate(topk * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(eids_m1[s].data(), id.data(), topk * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ewts_m1[s].data(), wt.data(), topk * 4, cudaMemcpyHostToDevice));
    }
    std::vector<GpuBuffer> eids_m6(4), ewts_m6(4);
    for (int s = 0; s < 4; ++s) {
        std::vector<int32_t> id(6 * topk);
        std::vector<float> wt(6 * topk, 1.0f / 6.0f);
        // Realistic DSpark M=6: ~25 unique experts across 36 slots (mix of cnt=1,2,3)
        for (int slot = 0; slot < 36; ++slot) id[slot] = (s * 24 + (slot * 17) % 24) % n_pool_exp;
        eids_m6[s].allocate(36 * 4); ewts_m6[s].allocate(36 * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(eids_m6[s].data(), id.data(), 36 * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ewts_m6[s].data(), wt.data(), 36 * 4, cudaMemcpyHostToDevice));
    }

    auto time_cold = [&](const char* tag, int M_tag, double bytes_mb, int reps, auto&& fn) {
        for (int w = 0; w < 4; ++w) fn(w);
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) fn(i);
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
        double gbs = (bytes_mb * 1e6) / (us * 1e-6) / 1e9;
        std::cout << "  [TP3 M=" << M_tag << "] " << tag << ": " << us << " us/L (" << (us * 40.0 / 1000.0)
                  << " ms/40L, " << gbs << " GB/s)\n";
    };

    std::cout << "\n=== Cold-DRAM TP=3 Bottleneck-Rank (24H/3G, I=768) Roofline Microbenchmark ===\n";
    time_cold("mhc (2x subL) ", 1, 3.932, 32, [&](int i) {
        const auto& st = sets[i % kSets];
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            sub_out.as<__nv_bfloat16>(), h_next.as<__nv_bfloat16>(),
            post_mix.as<float>(), comb_mix.as<float>(), h_stream.as<__nv_bfloat16>(),
            pre_mix.as<float>(), pre_mix.as<float>(), pre_mix.as<float>(),
            norm_w.as<__nv_bfloat16>(), nullptr, x_norm.as<__nv_bfloat16>(), 1, D, hc, 1e-20f, stream);
        kernels::launch_hc_mixes_sinkhorn(h_stream.as<__nv_bfloat16>(), st.hc_fn, st.hc_scale, st.hc_base,
                                          pre_mix.as<float>(), post_mix.as<float>(), comb_mix.as<float>(),
                                          1, D, hc, 20, 1e-20f, 1e-6f, stream);
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            sub_out.as<__nv_bfloat16>(), h_stream.as<__nv_bfloat16>(),
            post_mix.as<float>(), comb_mix.as<float>(), h_next.as<__nv_bfloat16>(),
            nullptr, nullptr, pre_mix.as<float>(),
            norm_w.as<__nv_bfloat16>(), nullptr, x_norm.as<__nv_bfloat16>(), 1, D, hc, 1e-20f, stream);
        kernels::launch_hc_mixes_sinkhorn(h_next.as<__nv_bfloat16>(), st.hc_fn, st.hc_scale, st.hc_base,
                                          pre_mix.as<float>(), post_mix.as<float>(), comb_mix.as<float>(),
                                          1, D, hc, 20, 1e-20f, 1e-6f, stream);
    });
    time_cold("attn_qkv      ", 1, 24.928, 32, [&](int i) {
        const auto& st = sets[i % kSets];
        kernels::launch_linear(x_norm.as<__nv_bfloat16>(), st.wqa, qr.as<__nv_bfloat16>(), 1, q_lora, D, false, stream);
        kernels::launch_linear(qr.as<__nv_bfloat16>(), st.wqb, q.as<__nv_bfloat16>(), 1, H_local * H_dim, q_lora, false, stream);
        kernels::launch_linear(x_norm.as<__nv_bfloat16>(), st.wkv, kv.as<__nv_bfloat16>(), 1, H_dim, D, false, stream);
    });
    time_cold("attn_wo       ", 1, 28.339, 32, [&](int i) {
        const auto& st = sets[i % kSets];
        kernels::launch_grouped_wo_a_tensor(q.as<__nv_bfloat16>(), st.woa, wo_mid.as<__nv_bfloat16>(), 1, G_local, o_lora, grp_in, stream);
        kernels::launch_linear(wo_mid.as<__nv_bfloat16>(), st.wob, sub_out.as<__nv_bfloat16>(), 1, D, G_local * o_lora, false, stream);
    });
    time_cold("gate + shared ", 1, 15.740, 32, [&](int i) {
        const auto& st = sets[i % kSets];
        kernels::launch_linear_f32_out(x_norm.as<__nv_bfloat16>(), st.gate, rlog.as<float>(), 1, 384, D, false, stream);
        kernels::launch_shared_w13_swiglu(x_norm.as<__nv_bfloat16>(), st.sh1, st.sh3,
                                          sh_g.as<__nv_bfloat16>(), sh_u.as<__nv_bfloat16>(),
                                          sh_a.as<__nv_bfloat16>(), 1, I_local, D, 10.0f, stream);
        kernels::launch_linear_f32_out(sh_a.as<__nv_bfloat16>(), st.sh2, sh_out.as<float>(), 1, D, I_local, false, stream);
    });
    time_cold("moe_routed M1 ", 1, 37.601, 32, [&](int i) {
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            eids_m1[i & 15].as<int32_t>(), ewts_m1[i & 15].as<float>(), inter_act.as<__nv_bfloat16>(),
            0, n_pool_exp, topk, D, I_local, 10.0f, stream, 1);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            inter_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            eids_m1[i & 15].as<int32_t>(), y_acc.as<float>(),
            0, n_pool_exp, topk, D, I_local, stream, 1, true, sh_out.as<float>(), sub_out.as<__nv_bfloat16>());
    });
    time_cold("moe_routed M6 ", 6, 24.0 * 6.26688, 16, [&](int i) {
        SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc.data(), 0, 6ULL * D * 4, stream));
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            eids_m6[i & 3].as<int32_t>(), ewts_m6[i & 3].as<float>(), inter_act.as<__nv_bfloat16>(),
            0, n_pool_exp, topk, D, I_local, 10.0f, stream, 6);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            inter_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            eids_m6[i & 3].as<int32_t>(), y_acc.as<float>(),
            0, n_pool_exp, topk, D, I_local, stream, 6, true, sh_out.as<float>(), sub_out.as<__nv_bfloat16>());
    });

    // Prefill M=2048, M=4096, M=8192 MXFP4 Grouped TC MoE (both 96E baseline & real 384E Binomial routing!) + mHC
    for (int M_pf : {2048, 4096, 8192}) {
        std::vector<int32_t> id(M_pf * topk), id384(M_pf * topk);
        std::vector<float> wt(M_pf * topk, 1.0f / 6.0f);
        uint64_t rstate = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(M_pf);
        for (int t = 0; t < M_pf; ++t) {
            int picked[6];
            for (int k = 0; k < topk; ++k) {
                id[t * topk + k] = ((t * topk + k) * 73 + 19) % n_pool_exp;
                int cand = 0;
                bool dup = true;
                while (dup) {
                    rstate ^= rstate >> 12; rstate ^= rstate << 25; rstate ^= rstate >> 27;
                    cand = static_cast<int>(((rstate * 2685821657736338717ULL) >> 32) % static_cast<uint64_t>(n_full_exp));
                    dup = false;
                    for (int pk = 0; pk < k; ++pk) if (picked[pk] == cand) dup = true;
                }
                picked[k] = cand;
                id384[t * topk + k] = cand;
            }
        }
        GpuBuffer d_id(id.size() * 4), d_id384(id384.size() * 4), d_wt(wt.size() * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(d_id.data(), id.data(), d_id.bytes(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_id384.data(), id384.data(), d_id384.bytes(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_wt.data(), wt.data(), d_wt.bytes(), cudaMemcpyHostToDevice));

        if (M_pf <= 4096) {
            time_cold("prefill_mhc_2x", M_pf, (M_pf * hc * D * 2 * 6.0) / 1e6, 8, [&](int i) {
                const auto& st = sets[i % kSets];
                kernels::launch_hc_post_bf16_pre_rmsnorm(
                    sub_out.as<__nv_bfloat16>(), h_next.as<__nv_bfloat16>(),
                    post_mix.as<float>(), comb_mix.as<float>(), h_stream.as<__nv_bfloat16>(),
                    pre_mix.as<float>(), pre_mix.as<float>(), pre_mix.as<float>(),
                    norm_w.as<__nv_bfloat16>(), nullptr, x_norm.as<__nv_bfloat16>(), M_pf, D, hc, 1e-20f, stream);
                kernels::launch_hc_mixes_sinkhorn(h_stream.as<__nv_bfloat16>(), st.hc_fn, st.hc_scale, st.hc_base,
                                                  pre_mix.as<float>(), post_mix.as<float>(), comb_mix.as<float>(),
                                                  M_pf, D, hc, 20, 1e-20f, 1e-6f, stream);
                kernels::launch_hc_post_bf16_pre_rmsnorm(
                    sub_out.as<__nv_bfloat16>(), h_stream.as<__nv_bfloat16>(),
                    post_mix.as<float>(), comb_mix.as<float>(), h_next.as<__nv_bfloat16>(),
                    nullptr, nullptr, pre_mix.as<float>(),
                    norm_w.as<__nv_bfloat16>(), nullptr, x_norm.as<__nv_bfloat16>(), M_pf, D, hc, 1e-20f, stream);
                kernels::launch_hc_mixes_sinkhorn(h_next.as<__nv_bfloat16>(), st.hc_fn, st.hc_scale, st.hc_base,
                                                  pre_mix.as<float>(), post_mix.as<float>(), comb_mix.as<float>(),
                                                  M_pf, D, hc, 20, 1e-20f, 1e-6f, stream);
            });
            time_cold("prefill_moe96 ", M_pf, n_pool_exp * 6.26688, 8, [&](int) {
                SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc.data(), 0, static_cast<size_t>(M_pf) * D * 4, stream));
                kernels::launch_moe_prefill_mxfp4_tc(
                    x_norm.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                    d_id.as<int32_t>(), d_wt.as<float>(), x2_fp8.as<uint8_t>(), x2_sc.as<uint8_t>(), y_acc.as<float>(),
                    0, n_pool_exp, topk, D, I_local, 10.0f, M_pf, stream);
            });
        }
        time_cold("prefill_moe384", M_pf, n_full_exp * 6.26688, 6, [&](int) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc.data(), 0, static_cast<size_t>(M_pf) * D * 4, stream));
            kernels::launch_moe_prefill_mxfp4_tc(
                x_norm.as<__nv_bfloat16>(), d_descs384.as<kernels::ExpertWeightDesc>(),
                d_id384.as<int32_t>(), d_wt.as<float>(), x2_fp8.as<uint8_t>(), x2_sc.as<uint8_t>(), y_acc.as<float>(),
                0, n_full_exp, topk, D, I_local, 10.0f, M_pf, stream);
        });
    }

    kernels::release_stream_scratch(stream);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    std::cout << "=== Real-Size DeepSeek-V4.1-Flash-1214 GB10 Decode Layer Microbenchmark ===\n";
    // Mode B: 2x DGX Spark (TP=2+EP=2, 32 local heads, 4 local groups, 3 local active experts @ EXL3 2.75 bpw)
    bench_one_topology("2x-Spark EXL3-2.75bpw", true, 275, 3, 32, 4, 40);
    // Mode A: 3x DGX Spark (EP=3, 64 heads replicated, 8 groups, 2 local active experts @ Native MXFP4)
    bench_one_topology("3x-Spark Native-MXFP4", false, 425, 2, 64, 8, 40);
    bench_sm121a_tc_prefill_verify();
    bench_tp3_bottleneck_roofline();
    return 0;
}
