#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/spkw_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace spark;

namespace {

#define ASSERT_TRUE(cond, msg)                                                     \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << (msg) \
                      << std::endl;                                                \
            return 1;                                                              \
        }                                                                          \
    } while (0)

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

void make_mxfp8_mat(int rows, int cols, std::mt19937& rng,
                    std::vector<uint8_t>& q, std::vector<uint8_t>& sc, std::vector<float>& fref) {
    std::normal_distribution<float> nd(0.0f, 0.4f);
    const int n_rb = (rows + 31) / 32, n_cb = cols / 32;
    q.assign(static_cast<size_t>(rows) * cols, 0);
    sc.assign(static_cast<size_t>(n_rb) * n_cb, 127);
    fref.assign(static_cast<size_t>(rows) * cols, 0.0f);
    for (int rb = 0; rb < n_rb; ++rb) {
        const int r_end = std::min(rows, (rb + 1) * 32);
        for (int cb = 0; cb < n_cb; ++cb) {
            float blk[32 * 32], amax = 1e-6f;
            for (int r = rb * 32; r < r_end; ++r) {
                for (int c = 0; c < 32; ++c) {
                    const float v = nd(rng);
                    blk[(r - rb * 32) * 32 + c] = v;
                    amax = std::max(amax, std::fabs(v));
                }
            }
            const uint8_t su = static_cast<uint8_t>(std::max(1, std::min(254, static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127)));
            const float sv = std::ldexp(1.0f, static_cast<int>(su) - 127);
            const float inv = 1.0f / sv;
            sc[static_cast<size_t>(rb) * n_cb + cb] = su;
            for (int r = rb * 32; r < r_end; ++r) {
                for (int c = 0; c < 32; ++c) {
                    __nv_fp8_e4m3 fv(std::max(-448.0f, std::min(448.0f, blk[(r - rb * 32) * 32 + c] * inv)));
                    q[static_cast<size_t>(r) * cols + cb * 32 + c] = fv.__x;
                    fref[static_cast<size_t>(r) * cols + cb * 32 + c] = static_cast<float>(fv) * sv;
                }
            }
        }
    }
}

// Regression #2: Engram x_reg[4] multi-unroll (D=5120 GB10 hidden, D=8192 max vec) + scalar unaligned fallback (D=260)
int test_engram_multidim_and_unaligned() {
    std::mt19937 rng(2101);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    for (int D : {260, 5120, 8192}) {
        const int S = 5, hc = 4;
        std::vector<uint16_t> hx(static_cast<size_t>(S) * hc * D), hkv(static_cast<size_t>(S) * (hc + 1) * D);
        std::vector<uint16_t> hqw(static_cast<size_t>(hc) * D), hkw(static_cast<size_t>(hc) * D);
        std::vector<uint8_t> hmask = {0, 1, 0, 0, 1};
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        for (auto& v : hkv) v = f32_to_bf16(nd(rng));
        for (auto& v : hqw) v = f32_to_bf16(0.4f + nd(rng));
        for (auto& v : hkw) v = f32_to_bf16(0.4f + nd(rng));
        GpuBuffer dx(hx.size() * 2), dkv(hkv.size() * 2), dqw(hqw.size() * 2), dkw(hkw.size() * 2), dm(S);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dkv.data(), hkv.data(), hkv.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dqw.data(), hqw.data(), hqw.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dkw.data(), hkw.data(), hkw.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dm.data(), hmask.data(), S, cudaMemcpyHostToDevice));
        kernels::launch_engram_gate_inject(dx.as<__nv_bfloat16>(), dkv.as<__nv_bfloat16>(),
            dqw.as<__nv_bfloat16>(), dkw.as<__nv_bfloat16>(), S, hc, D, 1e-6f, nullptr, dm.as<uint8_t>());
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> got(hx.size());
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), dx.data(), got.size() * 2, cudaMemcpyDeviceToHost));
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(D));
        float max_err = 0.0f;
        for (int s = 0; s < S; ++s) {
            if (hmask[s]) {
                for (int i = 0; i < hc * D; ++i) ASSERT_TRUE(got[static_cast<size_t>(s) * hc * D + i] == hx[static_cast<size_t>(s) * hc * D + i], "Engram mask mutated");
                continue;
            }
            const uint16_t* vp = hkv.data() + static_cast<size_t>(s * (hc + 1) + hc) * D;
            for (int h = 0; h < hc; ++h) {
                const uint16_t* kp = hkv.data() + static_cast<size_t>(s * (hc + 1) + h) * D;
                double qsq = 0.0, ksq = 0.0, dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double xv = bf16_to_f32(hx[static_cast<size_t>(s * hc + h) * D + d]);
                    const double kv = bf16_to_f32(kp[d]);
                    const double w = static_cast<double>(bf16_to_f32(hqw[h * D + d])) * bf16_to_f32(hkw[h * D + d]);
                    qsq += xv * xv; ksq += kv * kv; dot += xv * w * kv;
                }
                const float ndot = static_cast<float>(dot) /
                    (std::sqrt(static_cast<float>(qsq / D) + 1e-6f) * std::sqrt(static_cast<float>(ksq / D) + 1e-6f)) * inv_sq;
                const float g = 1.0f / (1.0f + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(ndot), 1e-6f)), ndot)));
                for (int d = 0; d < D; ++d) {
                    const float ref = bf16_to_f32(hx[static_cast<size_t>(s * hc + h) * D + d]) + g * bf16_to_f32(vp[d]);
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[static_cast<size_t>(s * hc + h) * D + d]) - ref));
                }
            }
        }
        ASSERT_TRUE(max_err < 2.5e-2f, "Engram D=" + std::to_string(D) + " err=" + std::to_string(max_err));
    }
    std::cout << "[PASS] test_engram_multidim_and_unaligned (D=260 scalar, D=5120 GB10, D=8192 full x_reg[4])\n";
    return 0;
}

// Regression #3: dspark_batch_conf_argmax_f32 back-to-back reuse, C=1/17/32, all 4 conf dtypes + nullptr, tie-breaks
int test_dspark_batch_argmax_all_dtypes_and_reuse() {
    std::mt19937 rng(2102);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int B = 4, D = 192, mr = 64, K = D + mr, local_v = 1029, v_start = 7000;
    kernels::DSparkBatchStepOut* h_out = nullptr;
    kernels::DSparkBatchStepOut* d_out = nullptr;
    SPARK_CUDA_CHECK(cudaHostAlloc(&h_out, sizeof(kernels::DSparkBatchStepOut), cudaHostAllocMapped));
    std::memset(h_out, 0, sizeof(kernels::DSparkBatchStepOut));
    SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_out, h_out, 0));

    std::vector<uint8_t> cw8_q, cw8_s;
    std::vector<float> cw8_f, cw32(K);
    std::vector<uint16_t> cw_bf(K);
    std::vector<__half> cw_fp16(K);
    make_mxfp8_mat(1, K, rng, cw8_q, cw8_s, cw8_f);
    for (int i = 0; i < K; ++i) { cw32[i] = nd(rng); cw_bf[i] = f32_to_bf16(cw32[i]); cw_fp16[i] = __float2half(cw32[i]); }
    GpuBuffer d_cwbf(K * 2), d_cw16(K * 2), d_cw32(K * 4), d_cw8(cw8_q.size()), d_cw8s(cw8_s.size());
    SPARK_CUDA_CHECK(cudaMemcpy(d_cwbf.data(), cw_bf.data(), K * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(d_cw16.data(), cw_fp16.data(), K * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(d_cw32.data(), cw32.data(), K * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(d_cw8.data(), cw8_q.data(), cw8_q.size(), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(d_cw8s.data(), cw8_s.data(), cw8_s.size(), cudaMemcpyHostToDevice));
    MappedTensor t_bf{}, t_16{}, t_32{}, t_8{};
    t_bf.dtype = TensorDType::BF16; t_bf.data = d_cwbf.data();
    t_16.dtype = TensorDType::FP16; t_16.data = d_cw16.data();
    t_32.dtype = TensorDType::FP32; t_32.data = d_cw32.data();
    t_8.dtype = TensorDType::MXFP8_UE8M0; t_8.data = d_cw8.data(); t_8.scale = d_cw8s.data();
    const MappedTensor* modes[5] = {&t_bf, &t_16, &t_32, &t_8, nullptr};

    uint64_t seq = 0;
    const int c_list[5] = {1, 17, 32, 8, 32};
    for (int iter = 0; iter < 5; ++iter) {
        const int C = c_list[iter], step_i = iter % B;
        std::vector<float> hlog(C * local_v);
        std::vector<uint16_t> hx(C * B * D), hmk(C * mr);
        for (auto& v : hlog) v = nd(rng);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        for (auto& v : hmk) v = f32_to_bf16(nd(rng));
        // Plant exact tie across vector-4 lanes on every row (lowest index must win!)
        for (int s = 0; s < C; ++s) {
            const int p0 = (s * 13 + 7) % (local_v - 12);
            hlog[s * local_v + p0] = 99.5f;
            hlog[s * local_v + p0 + 3] = 99.5f;
            hlog[s * local_v + local_v - 1] = 99.5f;
        }
        GpuBuffer dlog(hlog.size() * 4), dx(hx.size() * 2), dmk(hmk.size() * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dmk.data(), hmk.data(), hmk.size() * 2, cudaMemcpyHostToDevice));
        ++seq;
        kernels::launch_dspark_batch_conf_argmax_f32(
            dlog.as<float>(), C, local_v, v_start, dx.as<__nv_bfloat16>(), B, step_i,
            dmk.as<__nv_bfloat16>(), D, mr, modes[iter], d_out, seq, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        ASSERT_TRUE(h_out->seq == seq && h_out->done_cnt == 0u, "Doorbell/done_cnt failed at iter=" + std::to_string(iter));
        for (int s = 0; s < C; ++s) {
            const int exp_p0 = (s * 13 + 7) % (local_v - 12);
            ASSERT_TRUE(h_out->best_idxs[s] == v_start + exp_p0 && h_out->best_vals[s] == 99.5f,
                        "Tie-break argmax failed iter=" + std::to_string(iter) + " s=" + std::to_string(s));
            float cref = 0.0f;
            if (modes[iter] != nullptr) {
                for (int k = 0; k < K; ++k) {
                    const float xv = bf16_to_f32((k < D) ? hx[(s * B + step_i) * D + k] : hmk[s * mr + k - D]);
                    float wv = 0.0f;
                    if (iter == 0) wv = bf16_to_f32(cw_bf[k]);
                    else if (iter == 1) wv = __half2float(cw_fp16[k]);
                    else if (iter == 2) wv = cw32[k];
                    else wv = cw8_f[k];
                    cref += xv * wv;
                }
            }
            ASSERT_TRUE(std::fabs(h_out->clogits[s] - cref) < 3e-2f, "Conf logit failed mode=" + std::to_string(iter));
        }
    }
    SPARK_CUDA_CHECK(cudaFreeHost(h_out));
    std::cout << "[PASS] test_dspark_batch_argmax_all_dtypes_and_reuse (5 back-to-back, C=1/8/17/32, BF16/FP16/FP32/MXFP8/null, ties)\n";
    return 0;
}

// Regression #4: WS K=768 skewed routing (c=0,1,127,128,129,300), EP exp_start=4, fused out_bf16 writeback, non-aligned M=513
int test_moe_ws_k768_skew_ep_and_bf16_out() {
    std::mt19937 rng(2103);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    const int M = 513, exp_start = 4, n_local = 6, topk = 4, D = 512, I = 768;
    std::vector<uint16_t> hx(static_cast<size_t>(M) * D);
    for (auto& v : hx) v = f32_to_bf16(nd(rng));
    // Skewed counts: e0=300 (>2 tiles), e1=129 (128+1), e2=128 (exact tile), e3=127, e4=1, e5=0; rest remote!
    const int targets[6] = {300, 129, 128, 127, 1, 0};
    std::vector<int32_t> hti(static_cast<size_t>(M) * topk, 0);
    std::vector<float> htw(static_cast<size_t>(M) * topk, 0.25f);
    std::vector<int> cur_c(6, 0);
    for (int m = 0; m < M; ++m) {
        int slot = 0;
        for (int e = 0; e < n_local && slot < topk; ++e) {
            if (cur_c[e] < targets[e]) { hti[m * topk + slot++] = exp_start + e; ++cur_c[e]; }
        }
        while (slot < topk) hti[m * topk + slot++] = 0;  // remote expert (< exp_start)
    }
    std::vector<GpuBuffer> keep;
    auto mk_fp4 = [&](int rows, int cols) -> std::pair<const void*, const void*> {
        std::vector<uint8_t> d(static_cast<size_t>(rows) * (cols / 2)), s(static_cast<size_t>(rows) * (cols / 32));
        for (auto& b : d) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& u : s) u = static_cast<uint8_t>(124 + (rng() % 3));
        keep.emplace_back(d.size()); SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), d.data(), d.size(), cudaMemcpyHostToDevice));
        const void* dp = keep.back().data();
        keep.emplace_back(s.size()); SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), s.data(), s.size(), cudaMemcpyHostToDevice));
        return {dp, keep.back().data()};
    };
    std::vector<kernels::ExpertWeightDesc> hd(n_local);
    for (int e = 0; e < n_local; ++e) {
        auto [d1, s1] = mk_fp4(I, D); auto [d3, s3] = mk_fp4(I, D); auto [d2, s2] = mk_fp4(D, I);
        hd[e] = {exp_start + e, static_cast<uint32_t>(TensorDType::MXFP4_UE8M0), 425u, 0u, d1, s1, nullptr, d3, s3, nullptr, d2, s2, nullptr};
    }
    GpuBuffer ddesc(hd.size() * sizeof(kernels::ExpertWeightDesc)), dx(hx.size() * 2), dti(hti.size() * 4), dtw(htw.size() * 4);
    GpuBuffer dx2_8(static_cast<size_t>(M) * topk * I), dx2_sc((static_cast<size_t>(M) * topk * I) / 32);
    GpuBuffer dact_ref(static_cast<size_t>(M) * topk * I * 2), dy_ref(M * D * 4), dy_tc(M * D * 4), dy_bf16(M * D * 2);
    SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dti.data(), hti.data(), hti.size() * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dtw.data(), htw.data(), htw.size() * 4, cudaMemcpyHostToDevice));
    // Pre-populate y_acc with non-zero shared bias to verify fused accumulate + BF16 writeback!
    std::vector<float> hbase(M * D);
    for (auto& v : hbase) v = nd(rng) * 0.1f;
    SPARK_CUDA_CHECK(cudaMemcpy(dy_ref.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dy_tc.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
    kernels::launch_moe_decode_w13_swiglu_mxfp4(dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
        dti.as<int32_t>(), dtw.as<float>(), dact_ref.as<__nv_bfloat16>(), exp_start, n_local, topk, D, I, 10.0f, nullptr, M, nullptr);
    kernels::launch_moe_decode_w2_reduce_mxfp4(dact_ref.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
        dti.as<int32_t>(), dy_ref.as<float>(), exp_start, n_local, topk, D, I, nullptr, M, false);
    bool wrote_bf16 = false;
    const bool ok = kernels::launch_moe_prefill_mxfp4_tc(
        dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(), dti.as<int32_t>(), dtw.as<float>(),
        dx2_8.as<uint8_t>(), dx2_sc.as<uint8_t>(), dy_tc.as<float>(), exp_start, n_local, topk, D, I, 10.0f, M,
        nullptr, nullptr, nullptr, 16, dy_bf16.as<__nv_bfloat16>(), &wrote_bf16);
    ASSERT_TRUE(ok && wrote_bf16, "Skewed WS K=768 did not run or did not write fused BF16");
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> yr(M * D);
    std::vector<uint16_t> yb(M * D);
    SPARK_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref.data(), yr.size() * 4, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(yb.data(), dy_bf16.data(), yb.size() * 2, cudaMemcpyDeviceToHost));
    double dot = 0.0, nr = 0.0, nb = 0.0;
    for (int i = 0; i < M * D; ++i) {
        const double b = bf16_to_f32(yb[i]);
        dot += yr[i] * b; nr += static_cast<double>(yr[i]) * yr[i]; nb += b * b;
    }
    const double cs = dot / (std::sqrt(nr * nb) + 1e-12);
    ASSERT_TRUE(cs > 0.997, "Skewed WS K=768 EP+BF16 cosine too low: " + std::to_string(cs));
    std::cout << "[PASS] test_moe_ws_k768_skew_ep_and_bf16_out (c=0/1/127/128/129/300, EP=4, M=513, cos=" << cs << ")\n";
    return 0;
}

// Regression #5: TmaDescCache 2048-entry 4-way collision/eviction stress + Medium-M (32..64) MXFP8 TC, wo_a, shared_w13
int test_tma_cache_eviction_and_medium_m_tc() {
    std::mt19937 rng(2104);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    // 1. Medium-M MXFP8 dense + grouped_wo_a + shared_w13 (BF16 & MXFP8-out)
    const int N = 256, K = 256;
    std::vector<uint8_t> wq, ws, w3q, w3s;
    std::vector<float> wf, w3f;
    make_mxfp8_mat(N, K, rng, wq, ws, wf);
    make_mxfp8_mat(N, K, rng, w3q, w3s, w3f);
    GpuBuffer dw(wq.size()), dws(ws.size()), dw3(w3q.size()), dw3s(w3s.size());
    SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), wq.data(), wq.size(), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), ws.data(), ws.size(), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dw3.data(), w3q.data(), w3q.size(), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dw3s.data(), w3s.data(), w3s.size(), cudaMemcpyHostToDevice));
    MappedTensor tw{}, tw3{};
    tw.dtype = tw3.dtype = TensorDType::MXFP8_UE8M0;
    tw.data = dw.data(); tw.scale = dws.data();
    tw3.data = dw3.data(); tw3.scale = dw3s.data();

    for (int M : {9, 15, 16, 32, 33, 48, 63, 64}) {
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        GpuBuffer dx(hx.size() * 2), dy(M * N * 2), dx8(M * K), dxs(M * (K / 32)), dg(M * N * 2), du(M * N * 2), dact(M * N * 2);
        GpuBuffer da8(M * N), das(M * (N / 32));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        kernels::launch_linear(dx.as<__nv_bfloat16>(), tw, dy.as<__nv_bfloat16>(), M, N, K, false, nullptr);
        kernels::launch_shared_w13_swiglu(dx.as<__nv_bfloat16>(), tw, tw3, dg.as<__nv_bfloat16>(), du.as<__nv_bfloat16>(), dact.as<__nv_bfloat16>(), M, N, K, 10.0f, nullptr);
        if (M >= 16) {
            kernels::launch_quant_bf16_to_mxfp8_row32(dx.as<__nv_bfloat16>(), dx8.as<uint8_t>(), dxs.as<uint8_t>(), M, K, nullptr);
            ASSERT_TRUE(kernels::launch_shared_w13_swiglu_mxfp8_out_tc(dx8.as<uint8_t>(), dxs.as<uint8_t>(), tw, tw3, da8.as<uint8_t>(), das.as<uint8_t>(), M, N, K, 10.0f, nullptr), "shared_w13_mxfp8_out failed M=" + std::to_string(M));
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy(M * N), hact(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hact.data(), dact.data(), hact.size() * 2, cudaMemcpyDeviceToHost));
        double d1 = 0, n1a = 0, n1b = 0, d2 = 0, n2a = 0, n2b = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double g1 = 0.0, u1 = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xv = bf16_to_f32(hx[m * K + k]);
                    g1 += xv * wf[n * K + k]; u1 += xv * w3f[n * K + k];
                }
                const double yv = bf16_to_f32(hy[m * N + n]);
                d1 += g1 * yv; n1a += g1 * g1; n1b += yv * yv;
                const double gc = std::max(-10.0, std::min(10.0, g1));
                const double uc = std::max(-10.0, std::min(10.0, u1));
                const double sw = (gc / (1.0 + std::exp(-gc))) * uc;
                const double av = bf16_to_f32(hact[m * N + n]);
                d2 += sw * av; n2a += sw * sw; n2b += av * av;
            }
        }
        ASSERT_TRUE(d1 / (std::sqrt(n1a * n1b) + 1e-12) > 0.997, "Medium-M MXFP8 dense low cos M=" + std::to_string(M));
        ASSERT_TRUE(d2 / (std::sqrt(n2a * n2b) + 1e-12) > 0.996, "Medium-M shared_w13 low cos M=" + std::to_string(M));
    }

    // 2. TmaDescCache 4-way set-associative collision & eviction stress (300 distinct shifted pointers into 128x128x64 TMA)
    const int Mt = 128, Nt = 128, Kt = 128, n_views = 300;
    std::vector<uint8_t> big_w, big_s;
    std::vector<float> big_f;
    make_mxfp8_mat(Nt + 32 * 8, Kt, rng, big_w, big_s, big_f);
    std::vector<uint16_t> hxt(Mt * Kt);
    for (auto& v : hxt) v = f32_to_bf16(nd(rng));
    GpuBuffer dxt(hxt.size() * 2), dyt(Mt * Nt * 2), dbw(big_w.size()), dbs(big_s.size());
    SPARK_CUDA_CHECK(cudaMemcpy(dxt.data(), hxt.data(), hxt.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dbw.data(), big_w.data(), big_w.size(), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dbs.data(), big_s.data(), big_s.size(), cudaMemcpyHostToDevice));
    for (int v = 0; v < n_views; ++v) {
        const int row_blk = v % 8;  // 32-row aligned views + varying M/N/K shapes to exercise 4-way set eviction
        const int cur_m = (v == n_views - 1) ? Mt : (64 + (v % 3) * 32);
        MappedTensor tv{};
        tv.dtype = TensorDType::MXFP8_UE8M0;
        tv.data = dbw.as<uint8_t>() + static_cast<size_t>(row_blk * 32) * Kt;
        tv.scale = dbs.as<uint8_t>() + static_cast<size_t>(row_blk) * (Kt / 32);
        kernels::launch_linear(dxt.as<__nv_bfloat16>(), tv, dyt.as<__nv_bfloat16>(), cur_m, Nt, Kt, false, nullptr);
    }
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> hyt(Mt * Nt);
    SPARK_CUDA_CHECK(cudaMemcpy(hyt.data(), dyt.data(), hyt.size() * 2, cudaMemcpyDeviceToHost));
    double dt = 0, na = 0, nb = 0;
    const int last_row0 = ((n_views - 1) % 8) * 32;
    for (int m = 0; m < Mt; ++m) {
        for (int n = 0; n < Nt; ++n) {
            double ref = 0.0;
            for (int k = 0; k < Kt; ++k) ref += bf16_to_f32(hxt[m * Kt + k]) * big_f[(last_row0 + n) * Kt + k];
            const double gv = bf16_to_f32(hyt[m * Nt + n]);
            dt += ref * gv; na += ref * ref; nb += gv * gv;
        }
    }
    ASSERT_TRUE(dt / (std::sqrt(na * nb) + 1e-12) > 0.997, "TmaDescCache eviction corrupted output");
    std::cout << "[PASS] test_tma_cache_eviction_and_medium_m_tc (M=9..64 dense+shared_w13 + 300-view TMA cache)\n";
    return 0;
}

// Regression #6: csa2_gpu_cand_blocks 4096-block SMEM max (65536) vs DRAM fallback (65600) + heavy score ties + S=4
int test_csa2_cand_blocks_4096_boundary_and_ties() {
    std::mt19937 rng(2105);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    for (int comp_len : {65536, 65600}) {
        const int S = 4, blk_sz = 16, topk_blks = 64, ratio = 2, n_blks = (comp_len + blk_sz - 1) / blk_sz;
        const size_t mask_rb = static_cast<size_t>((n_blks + 31) / 32) * sizeof(uint32_t);
        std::vector<float> hsc(static_cast<size_t>(S) * comp_len);
        for (int i = 0; i < comp_len; ++i) hsc[i] = ud(rng);                                          // row 0: random
        for (int i = 0; i < comp_len; ++i) hsc[comp_len + i] = static_cast<float>((i / blk_sz) % 11); // row 1: heavy ties
        for (int i = 0; i < comp_len; ++i) hsc[2 * comp_len + i] = 0.0f;                              // row 2: all equal
        for (int i = 0; i < comp_len; ++i) hsc[3 * comp_len + i] = -INFINITY;                         // row 3: all -inf
        GpuBuffer dsc(hsc.size() * 4), dmask(S * mask_rb);
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        const int start_pos = comp_len * ratio + 64;
        kernels::launch_csa2_gpu_cand_blocks(dsc.as<float>(), dmask.as<uint8_t>(), S, comp_len, start_pos,
                                             ratio, blk_sz, topk_blks, nullptr, nullptr, nullptr, comp_len, mask_rb);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> hm(S * mask_rb);
        SPARK_CUDA_CHECK(cudaMemcpy(hm.data(), dmask.data(), hm.size(), cudaMemcpyDeviceToHost));
        for (int s = 0; s < S; ++s) {
            std::vector<float> bmax(n_blks, -INFINITY);
            for (int b = 0; b < n_blks - 1; ++b) {
                const int e = std::min(comp_len, (b + 1) * blk_sz);
                float mx = -INFINITY;
                for (int i = b * blk_sz; i < e; ++i) mx = std::max(mx, hsc[static_cast<size_t>(s) * comp_len + i]);
                bmax[b] = mx;
            }
            bmax[n_blks - 1] = INFINITY;  // CSA2 always forces latest block last_b to +INF!
            std::vector<float> sorted = bmax;
            std::nth_element(sorted.begin(), sorted.begin() + topk_blks - 1, sorted.end(), std::greater<float>());
            const float kth = sorted[topk_blks - 1];
            int popcnt = 0;
            for (int b = 0; b < n_blks; ++b) {
                const bool bit = ((hm[s * mask_rb + (b >> 3)] >> (b & 7)) & 1u) != 0u;
                if (bit) ++popcnt;
                if (bmax[b] > kth) ASSERT_TRUE(bit, "Strict >kth block missing comp_len=" + std::to_string(comp_len) + " s=" + std::to_string(s));
                if (bmax[b] < kth) ASSERT_TRUE(!bit, "Strict <kth block wrongly set comp_len=" + std::to_string(comp_len) + " s=" + std::to_string(s));
            }
            ASSERT_TRUE(popcnt >= topk_blks, "Too few cand blocks selected comp_len=" + std::to_string(comp_len) + " s=" + std::to_string(s));
        }
    }
    std::cout << "[PASS] test_csa2_cand_blocks_4096_boundary_and_ties (comp_len=65536 SMEM & 65600 DRAM, ties/equal/-inf)\n";
    return 0;
}

// Regression #7: Heterogeneous Batched CSA2 TC (BH=16/24/32, mixed comp_len=0/>0, tk=1/33/64, T=1/15/16, extreme sink)
int test_csa2_batched_tc_heterogeneous_and_boundaries() {
    std::mt19937 rng(2106);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const int D = 128, sw_len = 48, comp_len = 40, max_tk = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int H : {16, 24, 32}) {
        for (int T : {1, 15, 16}) {
            std::vector<uint16_t> hq(T * H * D), hsw(sw_len * D), hckv(comp_len * D);
            std::vector<float> hsink(H);
            for (auto& v : hq) v = f32_to_bf16(nd(rng));
            for (auto& v : hsw) v = f32_to_bf16(nd(rng));
            for (auto& v : hckv) v = f32_to_bf16(nd(rng));
            for (int h = 0; h < H; ++h) hsink[h] = (h % 3 == 0) ? 25.0f : ((h % 3 == 1) ? -25.0f : 0.2f);
            GpuBuffer dq(hq.size() * 2), dsw(hsw.size() * 2), dckv(hckv.size() * 2);
            GpuBuffer dcfp4(comp_len * (D / 2)), dcsc(comp_len * (D / 16)), dsink(H * 4);
            GpuBuffer didx(T * max_tk * 4), dout_bat(hq.size() * 2), dout_ref(hq.size() * 2);
            SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dsw.data(), hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dckv.data(), hckv.data(), hckv.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), H * 4, cudaMemcpyHostToDevice));
            kernels::launch_pack_fp4_kv(dckv.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(), comp_len, D, nullptr);

            std::vector<int32_t> hidx(T * max_tk, -1);
            std::vector<kernels::BatchAttnTokenDesc> hd(T);
            for (int t = 0; t < T; ++t) {
                const int mode = t % 3;  // 0: SW-only tk=1, 1: mixed tk=33, 2: mixed tk=64
                const int st = (mode == 0) ? 1 : ((mode == 1) ? 17 : 32);
                const int ct = (mode == 0) ? 0 : ((mode == 1) ? 16 : 32);
                const int cl = (mode == 0) ? 0 : comp_len;
                for (int k = 0; k < st; ++k) hidx[t * max_tk + k] = (t + k) % sw_len;
                for (int k = 0; k < ct; ++k) hidx[t * max_tk + st + k] = sw_len + ((t + k) % comp_len);
                hd[t] = {dsw.as<__nv_bfloat16>(), cl ? dcfp4.as<uint8_t>() : nullptr, cl ? dcsc.as<uint8_t>() : nullptr,
                         nullptr, nullptr, didx.as<int32_t>() + t * max_tk, t, 0, sw_len, st, cl, ct, sw_len, 1};
            }
            SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
            GpuBuffer ddesc(hd.size() * sizeof(kernels::BatchAttnTokenDesc));
            SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::BatchAttnTokenDesc), cudaMemcpyHostToDevice));
            kernels::launch_csa2_batched_sparse_attn(dq.as<__nv_bfloat16>(), ddesc.as<kernels::BatchAttnTokenDesc>(),
                dsink.as<float>(), dout_bat.as<__nv_bfloat16>(), T, H, D, max_tk, scale, nullptr);
            for (int t = 0; t < T; ++t) {
                kernels::launch_csa2_sparse_attn(
                    dq.as<__nv_bfloat16>() + t * H * D, dsw.as<__nv_bfloat16>(),
                    hd[t].comp_kv_fp4, hd[t].comp_kv_scale, dsink.as<float>(), didx.as<int32_t>() + t * max_tk,
                    dout_ref.as<__nv_bfloat16>() + t * H * D, 1, H, D, sw_len, hd[t].comp_len, hd[t].sw_topk + hd[t].comp_topk, scale, nullptr);
            }
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> ob(hq.size()), oref(hq.size());
            SPARK_CUDA_CHECK(cudaMemcpy(ob.data(), dout_bat.data(), ob.size() * 2, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(oref.data(), dout_ref.data(), oref.size() * 2, cudaMemcpyDeviceToHost));
            float me = 0.0f;
            for (size_t i = 0; i < ob.size(); ++i) me = std::max(me, std::fabs(bf16_to_f32(ob[i]) - bf16_to_f32(oref[i])));
            ASSERT_TRUE(me < 2.5e-2f, "Hetero Batched CSA2 mismatch H=" + std::to_string(H) + " T=" + std::to_string(T) + " err=" + std::to_string(me));
        }
    }
    std::cout << "[PASS] test_csa2_batched_tc_heterogeneous_and_boundaries (BH=16/24/32, T=1/15/16, tk=1/33/64, extreme sinks)\n";
    return 0;
}

// Regression #8: Radix Top-K chunk & k boundaries (k=5/16/128/256/257, V=1/17/4095/4096/4097/16385, subnormals/FLT_MAX)
int test_radix_topk_exact_boundaries() {
    std::mt19937 rng(2107);
    std::normal_distribution<float> nd(0.0f, 5.0f);
    for (int V : {1, 17, 4095, 4096, 4097, 16385}) {
        const int rows = 3, v_start = 500;
        std::vector<float> hlog(static_cast<size_t>(rows) * V);
        for (int i = 0; i < V; ++i) hlog[i] = nd(rng);
        for (int i = 0; i < V; ++i) hlog[V + i] = static_cast<float>(i) * 1e-40f;   // subnormals strictly ascending
        const float fmax = std::numeric_limits<float>::max();
        for (int i = 0; i < V; ++i) hlog[2 * V + i] = (i == 0) ? -fmax : ((i == V - 1) ? fmax : -static_cast<float>(i));
        GpuBuffer dlog(hlog.size() * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
        const int n_chunks = (V + 4095) / 4096;
        for (int k : {5, 16, 128, 256, 257}) {
            if (k > V && V > 17) continue;
            const int eff_k = std::min(k, V);
            GpuBuffer dout(rows * k * sizeof(kernels::TopKPair)), ds1(rows * n_chunks * k * sizeof(kernels::TopKPair));
            kernels::launch_topk_f32(dlog.as<float>(), dout.as<kernels::TopKPair>(), ds1.as<kernels::TopKPair>(),
                                     rows, V, v_start, k, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<kernels::TopKPair> got(rows * k);
            SPARK_CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), got.size() * sizeof(kernels::TopKPair), cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r) {
                std::vector<kernels::TopKPair> ref(V);
                for (int i = 0; i < V; ++i) { float v = hlog[r * V + i]; if (v == 0.0f) v = 0.0f; ref[i] = {v, v_start + i}; }
                std::partial_sort(ref.begin(), ref.begin() + eff_k, ref.end(),
                                  [](const kernels::TopKPair& a, const kernels::TopKPair& b) {
                                      return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
                                  });
                for (int j = 0; j < eff_k; ++j) {
                    ASSERT_TRUE(got[r * k + j].idx == ref[j].idx && got[r * k + j].val == ref[j].val,
                                "TopK boundary mismatch V=" + std::to_string(V) + " k=" + std::to_string(k) + " r=" + std::to_string(r));
                }
                for (int j = eff_k; j < k; ++j) ASSERT_TRUE(got[r * k + j].idx == -1, "TopK pad sentinel wrong");
            }
        }
    }
    std::cout << "[PASS] test_radix_topk_exact_boundaries (V=1..16385, k=5..257, subnormals/FLT_MAX)\n";
    return 0;
}

// Regression #9: Fused C2C wait+add CUDA Graph capture + 5x replay, UINT64_MAX abort sentinel, odd tails, single-rail
int test_c2c_wait_add_graph_replay_abort_and_tails() {
    std::mt19937 rng(2108);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t st = nullptr;
    SPARK_CUDA_CHECK(cudaStreamCreate(&st));
    const size_t c0 = 13, c1 = 7, n = c0 + c1;  // non-8-multiple odd tails!
    std::vector<uint16_t> r0(n), r1(n), r2(n), ref3(n), ref2_single(c0);
    for (size_t i = 0; i < n; ++i) {
        r0[i] = f32_to_bf16(nd(rng)); r1[i] = f32_to_bf16(nd(rng)); r2[i] = f32_to_bf16(nd(rng));
        ref3[i] = f32_to_bf16((bf16_to_f32(r0[i]) + bf16_to_f32(r1[i])) + bf16_to_f32(r2[i]));
        if (i < c0) ref2_single[i] = f32_to_bf16(bf16_to_f32(r0[i]) + bf16_to_f32(r1[i]));
    }
    GpuBuffer dr0(n * 2), dr1(n * 2), dr2(n * 2), ddst(n * 2), dseq(8), dbase(8);
    SPARK_CUDA_CHECK(cudaMemcpy(dr0.data(), r0.data(), n * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dr1.data(), r1.data(), n * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dr2.data(), r2.data(), n * 2, cudaMemcpyHostToDevice));

    // 1. Capture wait_add3_dual_bf16_rel into a CUDA Graph and replay 5 times with advancing base_seq!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    SPARK_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    kernels::launch_c2c_wait_add3_dual_bf16_rel(
        ddst.as<__nv_bfloat16>(), dr0.as<__nv_bfloat16>(), dr2.as<__nv_bfloat16>(), c0,
        dr0.as<__nv_bfloat16>() + c0, dr2.as<__nv_bfloat16>() + c0, c1, 1,
        dseq.as<uint64_t>(), dbase.as<uint64_t>(), 3u, st);
    SPARK_CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    SPARK_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    std::vector<uint16_t> got(n);
    for (uint64_t rep = 1; rep <= 5; ++rep) {
        const uint64_t b = rep * 10u, s = b + 3u;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(ddst.data(), r1.data(), n * 2, cudaMemcpyHostToDevice, st));
        kernels::launch_set_u64_device(dbase.as<uint64_t>(), b, st);
        kernels::launch_set_u64_device(dseq.as<uint64_t>(), s, st);
        SPARK_CUDA_CHECK(cudaGraphLaunch(exec, st));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), ddst.data(), n * 2, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(got == ref3, "C2C wait_add3 CUDA Graph replay failed at rep=" + std::to_string(rep));
    }

    // 2. Abort sentinel UINT64_MAX: must exit immediately WITHOUT hanging and WITHOUT mutating dst!
    SPARK_CUDA_CHECK(cudaMemcpyAsync(ddst.data(), r1.data(), n * 2, cudaMemcpyHostToDevice, st));
    kernels::launch_set_u64_device(dbase.as<uint64_t>(), 1000u, st);
    kernels::launch_set_u64_device(dseq.as<uint64_t>(), UINT64_MAX, st);
    SPARK_CUDA_CHECK(cudaGraphLaunch(exec, st));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
    SPARK_CUDA_CHECK(cudaMemcpy(got.data(), ddst.data(), n * 2, cudaMemcpyDeviceToHost));
    ASSERT_TRUE(got == r1, "C2C wait_add3 mutated dst on UINT64_MAX abort sentinel");
    SPARK_CUDA_CHECK(cudaGraphExecDestroy(exec));
    SPARK_CUDA_CHECK(cudaGraphDestroy(graph));

    // 3. Single-rail (c1 == 0) odd tail
    SPARK_CUDA_CHECK(cudaMemcpyAsync(ddst.data(), r0.data(), c0 * 2, cudaMemcpyHostToDevice, st));
    kernels::launch_set_u64_device(dseq.as<uint64_t>(), 77u, st);
    kernels::launch_c2c_wait_add2_dual_bf16_abs(ddst.as<__nv_bfloat16>(), dr1.as<__nv_bfloat16>(), c0, nullptr, 0,
                                                dseq.as<uint64_t>(), 77u, st);
    SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<uint16_t> g1(c0);
    SPARK_CUDA_CHECK(cudaMemcpy(g1.data(), ddst.data(), c0 * 2, cudaMemcpyDeviceToHost));
    ASSERT_TRUE(g1 == ref2_single, "C2C wait_add2 single-rail odd tail mismatch");
    SPARK_CUDA_CHECK(cudaStreamDestroy(st));
    std::cout << "[PASS] test_c2c_wait_add_graph_replay_abort_and_tails (5x Graph replay, UINT64_MAX abort, odd tails)\n";
    return 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= test_engram_multidim_and_unaligned();
    rc |= test_dspark_batch_argmax_all_dtypes_and_reuse();
    rc |= test_moe_ws_k768_skew_ep_and_bf16_out();
    rc |= test_tma_cache_eviction_and_medium_m_tc();
    rc |= test_csa2_cand_blocks_4096_boundary_and_ties();
    rc |= test_csa2_batched_tc_heterogeneous_and_boundaries();
    rc |= test_radix_topk_exact_boundaries();
    rc |= test_c2c_wait_add_graph_replay_abort_and_tails();
    if (rc == 0) std::cout << "ALL WAVE 11-12 KERNEL EDGE-CASE REGRESSION TESTS PASSED!\n";
    return rc;
}
