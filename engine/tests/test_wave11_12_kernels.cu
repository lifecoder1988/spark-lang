#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/spkw_format.hpp"

#include <cuda_bf16.h>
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

uint8_t host_quant_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t m = 0u;
    if (a < 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    else m = 7u;
    return static_cast<uint8_t>(sign | m);
}

uint8_t host_ue8m0_from_amax(float amax, float denom) {
    if (amax <= 0.0f) return 0u;
    const float ratio = amax / denom;
    int e = static_cast<int>(std::ceil(std::log2(static_cast<double>(ratio))));
    return static_cast<uint8_t>(std::max(0, std::min(254, e + 127)));
}

int test_wave11b_dual_quant_and_ws_k768() {
    std::mt19937 rng(1102);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Single-pass dual FP8+FP4 quant vs standalone FP8 quant + host FP4 reference
    {
        const int M = 73, K = 768;
        std::vector<uint16_t> hx(static_cast<size_t>(M) * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        GpuBuffer dx(hx.size() * 2), df8_ref(M * K), ds8_ref(M * (K / 32));
        GpuBuffer df8_d(M * K), ds8_d(M * (K / 32)), df4_d(M * (K / 2)), ds4_d(M * (K / 32));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        kernels::launch_quant_bf16_to_mxfp8_row32(dx.as<__nv_bfloat16>(), df8_ref.as<uint8_t>(), ds8_ref.as<uint8_t>(), M, K, nullptr);
        kernels::launch_quant_bf16_to_mxfp8_and_mxfp4_row32(
            dx.as<__nv_bfloat16>(), df8_d.as<uint8_t>(), ds8_d.as<uint8_t>(),
            df4_d.as<uint8_t>(), ds4_d.as<uint8_t>(), M, K, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> f8_ref(M * K), s8_ref(M * (K / 32)), f8_d(M * K), s8_d(M * (K / 32));
        std::vector<uint8_t> f4_d(M * (K / 2)), s4_d(M * (K / 32));
        SPARK_CUDA_CHECK(cudaMemcpy(f8_ref.data(), df8_ref.data(), f8_ref.size(), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(s8_ref.data(), ds8_ref.data(), s8_ref.size(), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(f8_d.data(), df8_d.data(), f8_d.size(), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(s8_d.data(), ds8_d.data(), s8_d.size(), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(f4_d.data(), df4_d.data(), f4_d.size(), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(s4_d.data(), ds4_d.data(), s4_d.size(), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(f8_ref == f8_d && s8_ref == s8_d, "Dual quant FP8 bytes/scales differ from standalone FP8 quant");

        static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                const uint8_t sc_u = s4_d[r * (K / 32) + b];
                const float sc = (sc_u == 0) ? 0.0f : std::ldexp(1.0f, static_cast<int>(sc_u) - 127);
                for (int j = 0; j < 32; ++j) {
                    const float ref = bf16_to_f32(hx[r * K + b * 32 + j]);
                    const uint8_t pk = f4_d[r * (K / 2) + b * 16 + (j >> 1)];
                    const uint8_t nib = (j & 1) ? (pk >> 4) : (pk & 0xFu);
                    const float dec = ((nib & 8u) ? -1.0f : 1.0f) * kLut[nib & 7u] * sc;
                    dot += static_cast<double>(ref) * dec;
                    na += static_cast<double>(ref) * ref;
                    nb += static_cast<double>(dec) * dec;
                }
            }
        }
        const double cos4 = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(cos4 > 0.985, "Dual quant FP4 roundtrip cosine too low: " + std::to_string(cos4));
    }

    // 2. Weight-stationary K=768 w2 kernel (FP8 & FP4 + multi-CTA hist with n_slots > 4096)
    {
        const int M = 544, n_local = 4, topk = 8, D = 512, I = 768;
        std::vector<uint16_t> hx(static_cast<size_t>(M) * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<int32_t> hti(static_cast<size_t>(M) * topk);
        std::vector<float> htw(static_cast<size_t>(M) * topk);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                hti[m * topk + k] = (k < 4) ? ((m + k) % n_local) : (n_local + (k % 2));
                htw[m * topk + k] = 0.25f;
            }
        }
        std::vector<GpuBuffer> keep;
        auto mk_fp4 = [&](int rows, int cols) -> std::pair<const void*, const void*> {
            std::vector<uint8_t> d(static_cast<size_t>(rows) * (cols / 2)), s(static_cast<size_t>(rows) * (cols / 32));
            for (auto& b : d) b = static_cast<uint8_t>(rng() & 0xFF);
            for (auto& u : s) u = static_cast<uint8_t>(124 + (rng() % 3));
            keep.emplace_back(d.size());
            SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), d.data(), d.size(), cudaMemcpyHostToDevice));
            const void* dp = keep.back().data();
            keep.emplace_back(s.size());
            SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), s.data(), s.size(), cudaMemcpyHostToDevice));
            return {dp, keep.back().data()};
        };
        std::vector<kernels::ExpertWeightDesc> hd(n_local);
        for (int e = 0; e < n_local; ++e) {
            auto [d1, s1] = mk_fp4(I, D);
            auto [d3, s3] = mk_fp4(I, D);
            auto [d2, s2] = mk_fp4(D, I);
            hd[e] = {e, static_cast<uint32_t>(TensorDType::MXFP4_UE8M0), 425u, 0u, d1, s1, nullptr, d3, s3, nullptr, d2, s2, nullptr};
        }
        GpuBuffer ddesc(hd.size() * sizeof(kernels::ExpertWeightDesc)), dx(hx.size() * 2);
        GpuBuffer dti(hti.size() * 4), dtw(htw.size() * 4);
        GpuBuffer dx8(M * D), dxs8(M * (D / 32)), dx4(M * (D / 2)), dxs4(M * (D / 32));
        GpuBuffer dx2_8(static_cast<size_t>(M) * topk * I), dx2_4((static_cast<size_t>(M) * topk * I) / 2);
        GpuBuffer dx2_sc((static_cast<size_t>(M) * topk * I) / 32);
        GpuBuffer dact_ref(static_cast<size_t>(M) * topk * I * 2);
        GpuBuffer dy_ref(M * D * 4), dy_fp8(M * D * 4), dy_fp4(M * D * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dti.data(), hti.data(), hti.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dtw.data(), htw.data(), htw.size() * 4, cudaMemcpyHostToDevice));
        dy_ref.zero(); dy_fp8.zero(); dy_fp4.zero();

        kernels::launch_quant_bf16_to_mxfp8_and_mxfp4_row32(
            dx.as<__nv_bfloat16>(), dx8.as<uint8_t>(), dxs8.as<uint8_t>(),
            dx4.as<uint8_t>(), dxs4.as<uint8_t>(), M, D, nullptr);
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dact_ref.as<__nv_bfloat16>(), 0, n_local, topk, D, I, 10.0f, nullptr, M, nullptr);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            dact_ref.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dy_ref.as<float>(), 0, n_local, topk, D, I, nullptr, M, false);
        const bool ok8 = kernels::launch_moe_prefill_mxfp4_tc(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dx2_8.as<uint8_t>(), dx2_sc.as<uint8_t>(),
            dy_fp8.as<float>(), 0, n_local, topk, D, I, 10.0f, M, nullptr, dx8.as<uint8_t>(), dxs8.as<uint8_t>());
        const bool ok4 = kernels::launch_moe_prefill_mxf4_tc(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dx2_4.as<uint8_t>(), dx2_sc.as<uint8_t>(),
            dy_fp4.as<float>(), 0, n_local, topk, D, I, 10.0f, M, nullptr, 0, nullptr, nullptr,
            dx4.as<uint8_t>(), dxs4.as<uint8_t>());
        ASSERT_TRUE(ok8 && ok4, "WS K=768 MoE prefill launchers returned false");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> yr(M * D), y8(M * D), y4(M * D);
        SPARK_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref.data(), yr.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(y8.data(), dy_fp8.data(), y8.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(y4.data(), dy_fp4.data(), y4.size() * 4, cudaMemcpyDeviceToHost));
        double d8 = 0.0, d4 = 0.0, nr = 0.0, n8 = 0.0, n4 = 0.0;
        for (int i = 0; i < M * D; ++i) {
            d8 += static_cast<double>(yr[i]) * y8[i]; d4 += static_cast<double>(yr[i]) * y4[i];
            nr += static_cast<double>(yr[i]) * yr[i]; n8 += static_cast<double>(y8[i]) * y8[i];
            n4 += static_cast<double>(y4[i]) * y4[i];
        }
        const double cos8 = d8 / (std::sqrt(nr * n8) + 1e-12);
        const double cos4 = d4 / (std::sqrt(nr * n4) + 1e-12);
        ASSERT_TRUE(cos8 > 0.998, "WS K=768 mxfp4_tc cosine too low: " + std::to_string(cos8));
        ASSERT_TRUE(cos4 > 0.975, "WS K=768 mxf4_tc cosine too low: " + std::to_string(cos4));
    }
    std::cout << "[PASS] test_wave11b_dual_quant_and_ws_k768\n";
    return 0;
}

int test_wave11c_fused_c2c_wait_add() {
    std::mt19937 rng(1103);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t c0 = 2048, c1 = 1536, n = c0 + c1;
    std::vector<uint16_t> r0(n), r1(n), r2(n), ref2(n), ref3(n);
    for (size_t i = 0; i < n; ++i) {
        r0[i] = f32_to_bf16(nd(rng));
        r1[i] = f32_to_bf16(nd(rng));
        r2[i] = f32_to_bf16(nd(rng));
        ref2[i] = f32_to_bf16(bf16_to_f32(r0[i]) + bf16_to_f32(r1[i]));
        ref3[i] = f32_to_bf16((bf16_to_f32(r0[i]) + bf16_to_f32(r1[i])) + bf16_to_f32(r2[i]));
    }
    GpuBuffer dr0(n * 2), dr1(n * 2), dr2(n * 2), ddst(n * 2);
    GpuBuffer dseq(8), dbase(8);
    uint64_t h_base = 40, h_seq = 47;
    SPARK_CUDA_CHECK(cudaMemcpy(dr0.data(), r0.data(), n * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dr1.data(), r1.data(), n * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dr2.data(), r2.data(), n * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dseq.data(), &h_seq, 8, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dbase.data(), &h_base, 8, cudaMemcpyHostToDevice));

    std::vector<uint16_t> got(n);
    // 2-rank abs + rel
    SPARK_CUDA_CHECK(cudaMemcpy(ddst.data(), r0.data(), n * 2, cudaMemcpyHostToDevice));
    kernels::launch_c2c_wait_add2_dual_bf16_abs(
        ddst.as<__nv_bfloat16>(), dr1.as<__nv_bfloat16>(), c0, dr1.as<__nv_bfloat16>() + c0, c1,
        dseq.as<uint64_t>(), 47, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    SPARK_CUDA_CHECK(cudaMemcpy(got.data(), ddst.data(), n * 2, cudaMemcpyDeviceToHost));
    ASSERT_TRUE(got == ref2, "launch_c2c_wait_add2_dual_bf16_abs mismatch");

    SPARK_CUDA_CHECK(cudaMemcpy(ddst.data(), r0.data(), n * 2, cudaMemcpyHostToDevice));
    kernels::launch_c2c_wait_add2_dual_bf16_rel(
        ddst.as<__nv_bfloat16>(), dr1.as<__nv_bfloat16>(), c0, dr1.as<__nv_bfloat16>() + c0, c1,
        dseq.as<uint64_t>(), dbase.as<uint64_t>(), 7, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    SPARK_CUDA_CHECK(cudaMemcpy(got.data(), ddst.data(), n * 2, cudaMemcpyDeviceToHost));
    ASSERT_TRUE(got == ref2, "launch_c2c_wait_add2_dual_bf16_rel mismatch");

    // 3-rank bit-exact rank-ordered across all 3 rank positions (abs + rel)
    const GpuBuffer* rbufs[3] = {&dr0, &dr1, &dr2};
    const std::vector<uint16_t>* hbufs[3] = {&r0, &r1, &r2};
    for (int rp = 0; rp < 3; ++rp) {
        const int plo = (rp == 0) ? 1 : 0;
        const int phi = (rp == 2) ? 1 : 2;
        for (int use_rel = 0; use_rel < 2; ++use_rel) {
            SPARK_CUDA_CHECK(cudaMemcpy(ddst.data(), hbufs[rp]->data(), n * 2, cudaMemcpyHostToDevice));
            if (use_rel) {
                kernels::launch_c2c_wait_add3_dual_bf16_rel(
                    ddst.as<__nv_bfloat16>(), rbufs[plo]->as<__nv_bfloat16>(), rbufs[phi]->as<__nv_bfloat16>(), c0,
                    rbufs[plo]->as<__nv_bfloat16>() + c0, rbufs[phi]->as<__nv_bfloat16>() + c0, c1,
                    rp, dseq.as<uint64_t>(), dbase.as<uint64_t>(), 7, nullptr);
            } else {
                kernels::launch_c2c_wait_add3_dual_bf16_abs(
                    ddst.as<__nv_bfloat16>(), rbufs[plo]->as<__nv_bfloat16>(), rbufs[phi]->as<__nv_bfloat16>(), c0,
                    rbufs[plo]->as<__nv_bfloat16>() + c0, rbufs[phi]->as<__nv_bfloat16>() + c0, c1,
                    rp, dseq.as<uint64_t>(), 47, nullptr);
            }
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            SPARK_CUDA_CHECK(cudaMemcpy(got.data(), ddst.data(), n * 2, cudaMemcpyDeviceToHost));
            ASSERT_TRUE(got == ref3, "launch_c2c_wait_add3_dual_bf16 rank=" + std::to_string(rp) + " mismatch");
        }
    }
    std::cout << "[PASS] test_wave11c_fused_c2c_wait_add\n";
    return 0;
}

int test_wave12a_csa2_batched_tc_and_engram() {
    std::mt19937 rng(1201);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Batched CSA2 TC (single-pass T=20 & Split-K T=6) for BH=24 and BH=32
    const int head_dim = 128, sw_len = 64, comp_len = 48, tk = 48;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int n_heads : {24, 32}) {
        for (int T : {6, 20}) {
            std::vector<uint16_t> hq(T * n_heads * head_dim), hsw(sw_len * head_dim), hckv_raw(comp_len * head_dim);
            std::vector<float> hsink(n_heads);
            for (auto& v : hq) v = f32_to_bf16(nd(rng));
            for (auto& v : hsw) v = f32_to_bf16(nd(rng));
            for (auto& v : hckv_raw) v = f32_to_bf16(nd(rng));
            for (auto& s : hsink) s = nd(rng);
            std::vector<int32_t> hidx(T * tk);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < tk; ++k) {
                    hidx[t * tk + k] = (k < 24) ? ((t + k) % sw_len) : (sw_len + ((t + k) % comp_len));
                }
            }
            GpuBuffer dq(hq.size() * 2), dsw(hsw.size() * 2), dckv_in(hckv_raw.size() * 2);
            GpuBuffer dcfp4(comp_len * (head_dim / 2)), dcsc(comp_len * (head_dim / 16));
            GpuBuffer dsink(hsink.size() * 4), didx(hidx.size() * 4);
            GpuBuffer dout_ref(hq.size() * 2), dout_bat(hq.size() * 2);
            SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dsw.data(), hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dckv_in.data(), hckv_raw.data(), hckv_raw.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
            kernels::launch_pack_fp4_kv(dckv_in.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(), comp_len, head_dim, nullptr);

            kernels::launch_csa2_sparse_attn(
                dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(),
                dsink.as<float>(), didx.as<int32_t>(), dout_ref.as<__nv_bfloat16>(),
                T, n_heads, head_dim, sw_len, comp_len, tk, scale, nullptr);

            std::vector<kernels::BatchAttnTokenDesc> hd(T);
            for (int t = 0; t < T; ++t) {
                hd[t] = {dsw.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(), nullptr, nullptr,
                         didx.as<int32_t>() + t * tk, t, 0, sw_len, 24, comp_len, 24, sw_len, 1};
            }
            GpuBuffer ddesc(hd.size() * sizeof(kernels::BatchAttnTokenDesc));
            SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::BatchAttnTokenDesc), cudaMemcpyHostToDevice));
            kernels::launch_csa2_batched_sparse_attn(
                dq.as<__nv_bfloat16>(), ddesc.as<kernels::BatchAttnTokenDesc>(), dsink.as<float>(),
                dout_bat.as<__nv_bfloat16>(), T, n_heads, head_dim, tk, scale, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> oref(hq.size()), obat(hq.size());
            SPARK_CUDA_CHECK(cudaMemcpy(oref.data(), dout_ref.data(), oref.size() * 2, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(obat.data(), dout_bat.data(), obat.size() * 2, cudaMemcpyDeviceToHost));
            float max_err = 0.0f;
            for (size_t i = 0; i < oref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(oref[i]) - bf16_to_f32(obat[i])));
            }
            ASSERT_TRUE(max_err < 2.5e-2f, "Batched CSA2 TC mismatch H=" + std::to_string(n_heads) +
                                               " T=" + std::to_string(T) + " err=" + std::to_string(max_err));
        }
    }

    // 2. Vectorized Engram gate inject with image_mask
    {
        const int S = 17, hc = 4, D = 256;
        std::vector<uint16_t> hx(S * hc * D), hkv(S * (hc + 1) * D), hqw(hc * D), hkw(hc * D);
        std::vector<uint8_t> hmask(S, 0);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        for (auto& v : hkv) v = f32_to_bf16(nd(rng));
        for (auto& v : hqw) v = f32_to_bf16(0.5f + nd(rng));
        for (auto& v : hkw) v = f32_to_bf16(0.5f + nd(rng));
        hmask[3] = 1; hmask[11] = 1;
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
        float max_err = 0.0f;
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(D));
        for (int s = 0; s < S; ++s) {
            if (hmask[s]) {
                for (int i = 0; i < hc * D; ++i) ASSERT_TRUE(got[s * hc * D + i] == hx[s * hc * D + i], "Engram masked token mutated");
                continue;
            }
            const uint16_t* val_p = hkv.data() + (s * (hc + 1) + hc) * D;
            for (int h = 0; h < hc; ++h) {
                const uint16_t* key_p = hkv.data() + (s * (hc + 1) + h) * D;
                double qsq = 0.0, ksq = 0.0, dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double xv = bf16_to_f32(hx[(s * hc + h) * D + d]);
                    const double kvv = bf16_to_f32(key_p[d]);
                    const double w = static_cast<double>(bf16_to_f32(hqw[h * D + d])) * bf16_to_f32(hkw[h * D + d]);
                    qsq += xv * xv; ksq += kvv * kvv; dot += xv * w * kvv;
                }
                const float ndot = static_cast<float>(dot) /
                    (std::sqrt(static_cast<float>(qsq / D) + 1e-6f) * std::sqrt(static_cast<float>(ksq / D) + 1e-6f)) * inv_sq;
                const float ssqrt = std::copysign(std::sqrt(std::max(std::fabs(ndot), 1e-6f)), ndot);
                const float g = 1.0f / (1.0f + std::exp(-ssqrt));
                for (int d = 0; d < D; ++d) {
                    const float ref = bf16_to_f32(hx[(s * hc + h) * D + d]) + g * bf16_to_f32(val_p[d]);
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[(s * hc + h) * D + d]) - ref));
                }
            }
        }
        ASSERT_TRUE(max_err < 2e-2f, "Engram gate inject max_err too high: " + std::to_string(max_err));
    }
    std::cout << "[PASS] test_wave12a_csa2_batched_tc_and_engram\n";
    return 0;
}

int test_wave12a_radix_topk_and_mhc_splitk() {
    std::mt19937 rng(1202);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    // 1. O(N) Radix Top-K (k = 32, 64, 256) with ties, -0.0/+0.0, -inf, all-equal row
    const int rows = 4, local_v = 6000, v_start = 1000;
    std::vector<float> hlog(rows * local_v);
    for (int i = 0; i < local_v; ++i) hlog[i] = nd(rng);
    for (int i = 0; i < local_v; ++i) hlog[local_v + i] = static_cast<float>((i % 19) - 9);  // heavy ties
    for (int i = 0; i < local_v; ++i) hlog[2 * local_v + i] = (i & 1) ? -0.0f : 0.0f;         // -0 / +0 ties
    for (int i = 0; i < local_v; ++i) hlog[3 * local_v + i] = (i % 7 == 0) ? -INFINITY : 1.25f;
    GpuBuffer dlog(hlog.size() * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
    const int n_chunks = (local_v + 4095) / 4096;
    for (int k : {32, 64, 256}) {
        GpuBuffer dout(rows * k * sizeof(kernels::TopKPair)), ds1(rows * n_chunks * k * sizeof(kernels::TopKPair));
        kernels::launch_topk_f32(dlog.as<float>(), dout.as<kernels::TopKPair>(), ds1.as<kernels::TopKPair>(),
                                 rows, local_v, v_start, k, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<kernels::TopKPair> got(rows * k);
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), got.size() * sizeof(kernels::TopKPair), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            std::vector<kernels::TopKPair> ref(local_v);
            for (int i = 0; i < local_v; ++i) {
                float v = hlog[r * local_v + i];
                if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
                ref[i] = {v, v_start + i};
            }
            std::partial_sort(ref.begin(), ref.begin() + k, ref.end(),
                              [](const kernels::TopKPair& a, const kernels::TopKPair& b) {
                                  return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
                              });
            for (int j = 0; j < k; ++j) {
                const auto& g = got[r * k + j];
                const auto& e = ref[j];
                ASSERT_TRUE(g.idx == e.idx && g.val == e.val,
                            "Radix TopK mismatch k=" + std::to_string(k) + " r=" + std::to_string(r) +
                            " j=" + std::to_string(j));
            }
        }
    }

    // 2. Adaptive SPLIT_K mHC Sinkhorn (M=1024 -> SPLIT_K=2, M=3072 -> SPLIT_K=1) vs M=1 (SPLIT_K=8)
    {
        const int D = 512, hc = 4, M = 3072, n_out = hc * 2 + hc * hc;
        std::vector<uint16_t> hx(static_cast<size_t>(M) * hc * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng) * 0.2f);
        std::vector<float> hfn(static_cast<size_t>(n_out) * hc * D), hsc(3, 0.15f), hbase(n_out, 0.0f);
        for (auto& v : hfn) v = nd(rng) * 0.05f;
        for (int i = 0; i < n_out; ++i) hbase[i] = 0.02f * static_cast<float>(i - 10);
        GpuBuffer dx(hx.size() * 2), dfn(hfn.size() * 4), dsc(12), dbase(hbase.size() * 4);
        GpuBuffer dpre(M * hc * 4), dpost(M * hc * 4), dcomb(M * hc * hc * 4);
        GpuBuffer rpre(hc * 4), rpost(hc * 4), rcomb(hc * hc * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dfn.data(), hfn.data(), hfn.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), 12, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dbase.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
        for (int test_m : {1024, 3072}) {
            kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>(), dfn.as<float>(), dsc.as<float>(),
                dbase.as<float>(), dpre.as<float>(), dpost.as<float>(), dcomb.as<float>(),
                test_m, D, hc, 20, 1e-6f, 1e-6f, nullptr);
            for (int probe : {0, test_m / 2, test_m - 1}) {
                kernels::launch_hc_mixes_sinkhorn(
                    dx.as<__nv_bfloat16>() + static_cast<size_t>(probe) * hc * D,
                    dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                    rpre.as<float>(), rpost.as<float>(), rcomb.as<float>(),
                    1, D, hc, 20, 1e-6f, 1e-6f, nullptr);
                SPARK_CUDA_CHECK(cudaDeviceSynchronize());
                float gpre[4], gpost[4], gcomb[16], epre[4], epost[4], ecomb[16];
                SPARK_CUDA_CHECK(cudaMemcpy(gpre, dpre.as<float>() + probe * hc, 16, cudaMemcpyDeviceToHost));
                SPARK_CUDA_CHECK(cudaMemcpy(gpost, dpost.as<float>() + probe * hc, 16, cudaMemcpyDeviceToHost));
                SPARK_CUDA_CHECK(cudaMemcpy(gcomb, dcomb.as<float>() + probe * 16, 64, cudaMemcpyDeviceToHost));
                SPARK_CUDA_CHECK(cudaMemcpy(epre, rpre.data(), 16, cudaMemcpyDeviceToHost));
                SPARK_CUDA_CHECK(cudaMemcpy(epost, rpost.data(), 16, cudaMemcpyDeviceToHost));
                SPARK_CUDA_CHECK(cudaMemcpy(ecomb, rcomb.data(), 64, cudaMemcpyDeviceToHost));
                float me = 0.0f;
                for (int i = 0; i < 4; ++i) me = std::max({me, std::fabs(gpre[i] - epre[i]), std::fabs(gpost[i] - epost[i])});
                for (int i = 0; i < 16; ++i) me = std::max(me, std::fabs(gcomb[i] - ecomb[i]));
                ASSERT_TRUE(me < 5e-4f, "Adaptive SPLIT_K mHC mismatch M=" + std::to_string(test_m) + " err=" + std::to_string(me));
            }
        }
    }
    std::cout << "[PASS] test_wave12a_radix_topk_and_mhc_splitk\n";
    return 0;
}

int test_wave12b_csa2_devlen_and_embed_dev() {
    std::mt19937 rng(1203);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    // 1. CSA2 Indexer mxf4 + SMEM cand_blocks (comp_len=5000) + topk_merge with pos_dev/comp_len_dev
    {
        const int S = 1, n_heads = 16, comp_len = 5000, stride = 6144, ratio = 2, win = 64, blk_sz = 16, topk_blks = 64;
        const int start_pos = comp_len * ratio + 32, sw_len = 64, sw_topk = 64, comp_topk = 512;
        const size_t mask_rb = 256;
        std::vector<uint16_t> hq(S * n_heads * 128), hk(comp_len * 128), hw(S * n_heads);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hk) v = f32_to_bf16(nd(rng));
        for (auto& v : hw) v = f32_to_bf16(0.2f + std::fabs(nd(rng)));
        GpuBuffer dq_bf(hq.size() * 2), dk_bf(hk.size() * 2), dw(hw.size() * 2);
        GpuBuffer dq80(S * n_heads * 80), dk80(comp_len * 80);
        GpuBuffer dsc_ref(comp_len * 4), dsc_dev(stride * 4);
        GpuBuffer dmask_ref(mask_rb), dmask_dev(mask_rb);
        GpuBuffer didx_ref((sw_topk + comp_topk) * 4), didx_dev((sw_topk + comp_topk) * 4);
        GpuBuffer dpos(4), dclen(4);
        SPARK_CUDA_CHECK(cudaMemcpy(dq_bf.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dk_bf.data(), hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dpos.data(), &start_pos, 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dclen.data(), &comp_len, 4, cudaMemcpyHostToDevice));
        kernels::launch_pack_mxfp4_index_128(dq_bf.as<__nv_bfloat16>(), dq80.as<uint8_t>(), S * n_heads, nullptr);
        kernels::launch_pack_mxfp4_index_128(dk_bf.as<__nv_bfloat16>(), dk80.as<uint8_t>(), comp_len, nullptr);

        kernels::launch_csa2_indexer_scores_mxf4(dq80.as<uint8_t>(), dk80.as<uint8_t>(), dw.as<__nv_bfloat16>(),
            dsc_ref.as<float>(), S, comp_len, n_heads, 0.25f, nullptr, -1, 0);
        kernels::launch_csa2_indexer_scores_mxf4(dq80.as<uint8_t>(), dk80.as<uint8_t>(), dw.as<__nv_bfloat16>(),
            dsc_dev.as<float>(), S, stride, n_heads, 0.25f, nullptr, -1, 0, nullptr, 0, 0, false, dclen.as<int32_t>(), stride);
        kernels::launch_csa2_gpu_cand_blocks(dsc_ref.as<float>(), dmask_ref.as<uint8_t>(), S, comp_len, start_pos,
            ratio, blk_sz, topk_blks, nullptr, nullptr, nullptr, comp_len, mask_rb);
        kernels::launch_csa2_gpu_cand_blocks(dsc_dev.as<float>(), dmask_dev.as<uint8_t>(), S, stride, 0,
            ratio, blk_sz, topk_blks, nullptr, dpos.as<int32_t>(), dclen.as<int32_t>(), stride, mask_rb);
        kernels::launch_csa2_gpu_topk_merge(dsc_ref.as<float>(), dmask_ref.as<uint8_t>(), didx_ref.as<int32_t>(),
            S, start_pos, win, sw_len, sw_topk, comp_len, comp_topk, ratio, 0, nullptr, -1, 0, blk_sz,
            nullptr, nullptr, comp_len, mask_rb);
        kernels::launch_csa2_gpu_topk_merge(dsc_dev.as<float>(), dmask_dev.as<uint8_t>(), didx_dev.as<int32_t>(),
            S, 0, win, sw_len, sw_topk, stride, comp_topk, ratio, 0, nullptr, -1, 0, blk_sz,
            dpos.as<int32_t>(), dclen.as<int32_t>(), stride, mask_rb);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> sref(comp_len), sdev(comp_len);
        std::vector<uint8_t> mref(mask_rb), mdev(mask_rb);
        std::vector<int32_t> iref(sw_topk + comp_topk), idev(sw_topk + comp_topk);
        SPARK_CUDA_CHECK(cudaMemcpy(sref.data(), dsc_ref.data(), sref.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(sdev.data(), dsc_dev.data(), sdev.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(mref.data(), dmask_ref.data(), mask_rb, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(mdev.data(), dmask_dev.data(), mask_rb, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(iref.data(), didx_ref.data(), iref.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(idev.data(), didx_dev.data(), idev.size() * 4, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(sref == sdev, "CSA2 mxf4 devlen scores not bit-exact");
        ASSERT_TRUE(mref == mdev, "CSA2 cand_blocks devlen mask not bit-exact");
        ASSERT_TRUE(iref == idev, "CSA2 topk_merge devlen indices not bit-exact");
    }

    // 2. launch_parallel_embedding_scalar_dev (in-shard and out-of-shard)
    {
        const int V = 128, D = 512, v_start = 64, v_count = 64;
        std::vector<uint16_t> hw(v_count * D);
        for (auto& v : hw) v = f32_to_bf16(nd(rng));
        GpuBuffer dw(hw.size() * 2), dtok(4), do_ref(D * 2), do_dev(D * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        for (int32_t tok : {10, 99}) {
            SPARK_CUDA_CHECK(cudaMemcpy(dtok.data(), &tok, 4, cudaMemcpyHostToDevice));
            kernels::launch_parallel_embedding_scalar(tok, dw.as<__nv_bfloat16>(), do_ref.as<__nv_bfloat16>(), D, v_start, v_count, nullptr);
            kernels::launch_parallel_embedding_scalar_dev(dtok.as<int32_t>(), dw.as<__nv_bfloat16>(), do_dev.as<__nv_bfloat16>(), D, v_start, v_count, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> a(D), b(D);
            SPARK_CUDA_CHECK(cudaMemcpy(a.data(), do_ref.data(), D * 2, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(b.data(), do_dev.data(), D * 2, cudaMemcpyDeviceToHost));
            ASSERT_TRUE(a == b, "parallel_embedding_scalar_dev mismatch for tok=" + std::to_string(tok));
        }
    }
    std::cout << "[PASS] test_wave12b_csa2_devlen_and_embed_dev\n";
    return 0;
}

int test_wave12c_batch_dspark_helpers() {
    std::mt19937 rng(1204);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    const int C = 6, B = 5, max_b = 4, D = 256, hc = 4, mr = 64, local_v = 5003, v_start = 10000;

    // 1. Broadcast HC init + Transpose + Gather
    std::vector<uint16_t> hc_emb(C * D), hnoise((B - 1) * D);
    for (auto& v : hc_emb) v = f32_to_bf16(nd(rng));
    for (auto& v : hnoise) v = f32_to_bf16(nd(rng));
    GpuBuffer dc_emb(hc_emb.size() * 2), dnoise(hnoise.size() * 2);
    GpuBuffer dh_ref(C * B * hc * D * 2), dpm_ref(C * B * hc * 4);
    GpuBuffer dh_bat(C * B * hc * D * 2), dpm_bat(C * B * hc * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(dc_emb.data(), hc_emb.data(), hc_emb.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dnoise.data(), hnoise.data(), hnoise.size() * 2, cudaMemcpyHostToDevice));
    for (int s = 0; s < C; ++s) {
        kernels::launch_dspark_broadcast_hc_init(
            dc_emb.as<__nv_bfloat16>() + s * D, dnoise.as<__nv_bfloat16>(),
            dh_ref.as<__nv_bfloat16>() + s * B * hc * D, dpm_ref.as<float>() + s * B * hc, B, D, hc, nullptr);
    }
    kernels::launch_dspark_batch_broadcast_hc_init(
        dc_emb.as<__nv_bfloat16>(), dnoise.as<__nv_bfloat16>(),
        dh_bat.as<__nv_bfloat16>(), dpm_bat.as<float>(), C, B, D, hc, nullptr);

    // Transpose [C, B, D] -> [max_b, C, D]
    std::vector<uint16_t> hsrc(C * B * D);
    for (auto& v : hsrc) v = f32_to_bf16(nd(rng));
    GpuBuffer dsrc(hsrc.size() * 2), dtr(max_b * C * D * 2);
    SPARK_CUDA_CHECK(cudaMemcpy(dsrc.data(), hsrc.data(), hsrc.size() * 2, cudaMemcpyHostToDevice));
    kernels::launch_transpose_bf16_rows(dsrc.as<__nv_bfloat16>(), dtr.as<__nv_bfloat16>(), C, B, max_b, D, nullptr);

    // Gather rows
    std::vector<int32_t> hridx = {0, 4, 11, 29};
    GpuBuffer dridx(hridx.size() * 4), dgh(hridx.size() * hc * D * 2), dgpm(hridx.size() * hc * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(dridx.data(), hridx.data(), hridx.size() * 4, cudaMemcpyHostToDevice));
    kernels::launch_gather_bf16_f32_rows(dh_bat.as<__nv_bfloat16>(), dpm_bat.as<float>(),
        dridx.as<int32_t>(), dgh.as<__nv_bfloat16>(), dgpm.as<float>(), static_cast<int>(hridx.size()), hc * D, hc, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> href(C * B * hc * D), hbat(C * B * hc * D), htr(max_b * C * D), hgh(hridx.size() * hc * D);
    std::vector<float> pmref(C * B * hc), pmbat(C * B * hc), hgpm(hridx.size() * hc);
    SPARK_CUDA_CHECK(cudaMemcpy(href.data(), dh_ref.data(), href.size() * 2, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(hbat.data(), dh_bat.data(), hbat.size() * 2, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(pmref.data(), dpm_ref.data(), pmref.size() * 4, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(pmbat.data(), dpm_bat.data(), pmbat.size() * 4, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(htr.data(), dtr.data(), htr.size() * 2, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(hgh.data(), dgh.data(), hgh.size() * 2, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(hgpm.data(), dgpm.data(), hgpm.size() * 4, cudaMemcpyDeviceToHost));
    ASSERT_TRUE(href == hbat && pmref == pmbat, "dspark_batch_broadcast_hc_init mismatch");
    for (int i = 0; i < max_b; ++i) {
        for (int s = 0; s < C; ++s) {
            for (int d = 0; d < D; ++d) {
                ASSERT_TRUE(htr[(i * C + s) * D + d] == hsrc[(s * B + i) * D + d], "transpose_bf16_rows mismatch");
            }
        }
    }
    for (size_t o = 0; o < hridx.size(); ++o) {
        const int r = hridx[o];
        for (int d = 0; d < hc * D; ++d) ASSERT_TRUE(hgh[o * hc * D + d] == hbat[r * hc * D + d], "gather h mismatch");
        for (int h = 0; h < hc; ++h) ASSERT_TRUE(hgpm[o * hc + h] == pmbat[r * hc + h], "gather pm mismatch");
    }

    // 2. Fused DSpark batch conf + argmax + sys doorbell (BF16 conf_proj)
    std::vector<float> hlog(C * local_v);
    std::vector<uint16_t> hmk(C * mr), hcw(D + mr);
    for (auto& v : hlog) v = nd(rng);
    for (auto& v : hmk) v = f32_to_bf16(nd(rng));
    for (auto& v : hcw) v = f32_to_bf16(nd(rng));
    GpuBuffer dlog(hlog.size() * 4), dmk(hmk.size() * 2), dcw(hcw.size() * 2);
    SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dmk.data(), hmk.data(), hmk.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dcw.data(), hcw.data(), hcw.size() * 2, cudaMemcpyHostToDevice));
    MappedTensor cw_t{}; cw_t.dtype = TensorDType::BF16; cw_t.data = dcw.data();
    kernels::DSparkBatchStepOut* h_out = nullptr;
    kernels::DSparkBatchStepOut* d_out = nullptr;
    SPARK_CUDA_CHECK(cudaHostAlloc(&h_out, sizeof(kernels::DSparkBatchStepOut), cudaHostAllocMapped));
    std::memset(h_out, 0, sizeof(kernels::DSparkBatchStepOut));
    SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_out, h_out, 0));
    const int step_i = 2;
    kernels::launch_dspark_batch_conf_argmax_f32(
        dlog.as<float>(), C, local_v, v_start, dsrc.as<__nv_bfloat16>(), B, step_i,
        dmk.as<__nv_bfloat16>(), D, mr, &cw_t, d_out, 99u, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_TRUE(h_out->seq == 99u && h_out->done_cnt == 0u, "DSpark batch doorbell seq/done_cnt invalid");
    for (int s = 0; s < C; ++s) {
        float bv = -INFINITY; int32_t bi = 0;
        for (int v = 0; v < local_v; ++v) {
            const float x = hlog[s * local_v + v];
            if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
        }
        float c_ref = 0.0f;
        for (int d = 0; d < D; ++d) c_ref += bf16_to_f32(hsrc[(s * B + step_i) * D + d]) * bf16_to_f32(hcw[d]);
        for (int k = 0; k < mr; ++k) c_ref += bf16_to_f32(hmk[s * mr + k]) * bf16_to_f32(hcw[D + k]);
        ASSERT_TRUE(h_out->best_idxs[s] == v_start + bi && h_out->best_vals[s] == bv, "Batch argmax mismatch");
        ASSERT_TRUE(std::fabs(h_out->clogits[s] - c_ref) < 2e-2f, "Batch conf logit mismatch");
    }
    SPARK_CUDA_CHECK(cudaFreeHost(h_out));
    std::cout << "[PASS] test_wave12c_batch_dspark_helpers\n";
    return 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= test_wave11b_dual_quant_and_ws_k768();
    rc |= test_wave11c_fused_c2c_wait_add();
    rc |= test_wave12a_csa2_batched_tc_and_engram();
    rc |= test_wave12a_radix_topk_and_mhc_splitk();
    rc |= test_wave12b_csa2_devlen_and_embed_dev();
    rc |= test_wave12c_batch_dspark_helpers();
    if (rc == 0) std::cout << "ALL WAVE 11-12 KERNEL PARITY TESTS PASSED!\n";
    return rc;
}
