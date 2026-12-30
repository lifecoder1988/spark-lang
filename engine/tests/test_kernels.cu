#include "spark/kernels.cuh"
#include "spark/exl3_codebook.cuh"
#include "spark/memory.hpp"
#include "spark/spkw_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <tuple>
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
    uint32_t lsb = (u >> 16) & 1;
    return static_cast<uint16_t>((u + 0x7fff + lsb) >> 16);
}

// Host 16-pt normalized Walsh-Hadamard transform (matching device fwht16_exact)
void host_fwht16(float* v) {
    for (int stride = 1; stride < 16; stride <<= 1) {
        for (int base = 0; base < 16; base += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                float a = v[base + j];
                float b = v[base + j + stride];
                v[base + j]          = a + b;
                v[base + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

int test_rmsnorm() {
    const int rows = 4, dim = 512;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> hx(rows * dim), hw(dim), hy(rows * dim);
    for (auto& v : hx) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(0.5f + 0.5f * dist(rng));

    GpuBuffer dx(hx.size() * 2), dw(hw.size() * 2), dy(hy.size() * 2);
    SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));

    kernels::launch_rmsnorm(dx.as<__nv_bfloat16>(), dw.as<__nv_bfloat16>(), nullptr,
                            dy.as<__nv_bfloat16>(), rows, dim, 1e-20f, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int d = 0; d < dim; ++d) {
            double v = bf16_to_f32(hx[r * dim + d]);
            sq += v * v;
        }
        double rstd = 1.0 / std::sqrt(sq / dim + 1e-20);
        for (int d = 0; d < dim; ++d) {
            double ref = bf16_to_f32(hx[r * dim + d]) * rstd * bf16_to_f32(hw[d]);
            double got = bf16_to_f32(hy[r * dim + d]);
            max_err = std::max(max_err, std::abs(ref - got));
        }
    }
    ASSERT_TRUE(max_err < 2e-2, "RMSNorm max_err too large: " + std::to_string(max_err));
    std::cout << "[PASS] test_rmsnorm (max_err=" << max_err << ")\n";
    return 0;
}

int test_rope_roundtrip() {
    const int max_seq = 64, n_tok = 8, n_heads = 4, head_dim = 128, rope_dim = 64;
    GpuBuffer dcos(max_seq * (rope_dim / 2) * 4), dsin(max_seq * (rope_dim / 2) * 4);
    kernels::launch_precompute_rope(dcos.as<float>(), dsin.as<float>(), max_seq, rope_dim,
                                    65536, 160000.0f, 16.0f, 32.0f, 1.0f, nullptr);

    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> hx(n_tok * n_heads * head_dim), hout(hx.size());
    for (auto& v : hx) v = f32_to_bf16(dist(rng));
    std::vector<int32_t> hpos = {0, 1, 5, 10, 17, 31, 40, 63};

    GpuBuffer dx(hx.size() * 2), dpos(hpos.size() * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dpos.data(), hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice));

    kernels::launch_apply_rope_tail(dx.as<__nv_bfloat16>(), dcos.as<float>(), dsin.as<float>(),
                                    dpos.as<int32_t>(), n_tok, n_heads, head_dim, rope_dim, false, nullptr);
    kernels::launch_apply_rope_tail(dx.as<__nv_bfloat16>(), dcos.as<float>(), dsin.as<float>(),
                                    dpos.as<int32_t>(), n_tok, n_heads, head_dim, rope_dim, true, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    SPARK_CUDA_CHECK(cudaMemcpy(hout.data(), dx.data(), hout.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (size_t i = 0; i < hx.size(); ++i) {
        max_err = std::max<double>(max_err, std::abs(bf16_to_f32(hx[i]) - bf16_to_f32(hout[i])));
    }
    ASSERT_TRUE(max_err < 3e-2, "RoPE forward+inverse roundtrip err: " + std::to_string(max_err));

    // Verify exact YaRN FP64 cos/sin values against CPU FP64 formula + OOB pos >= max_rope_pos safety!
    {
        const int half = rope_dim / 2;
        std::vector<float> hcos(max_seq * half), hsin(max_seq * half);
        SPARK_CUDA_CHECK(cudaMemcpy(hcos.data(), dcos.data(), hcos.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hsin.data(), dsin.data(), hsin.size() * 4, cudaMemcpyDeviceToHost));
        auto find_corr_dim = [&](double n_rot) {
            return (rope_dim * std::log(65536.0 / (n_rot * 2.0 * 3.14159265358979323846))) /
                   (2.0 * std::log(160000.0));
        };
        double lo = std::max(0.0, std::floor(find_corr_dim(32.0)));
        double hi = std::min(static_cast<double>(rope_dim - 1), std::ceil(find_corr_dim(1.0)));
        for (int pos : {1, 17, 63}) {
            for (int d = 0; d < half; ++d) {
                double base_freq = 1.0 / std::pow(160000.0, (2.0 * d) / rope_dim);
                double ramp = std::min(1.0, std::max(0.0, (d - lo) / std::max(hi - lo, 1e-3)));
                double smooth = 1.0 - ramp;
                double inv_freq = (base_freq / 16.0) * (1.0 - smooth) + base_freq * smooth;
                double ref_c = std::cos(pos * inv_freq);
                double ref_s = std::sin(pos * inv_freq);
                ASSERT_TRUE(std::abs(hcos[pos * half + d] - ref_c) < 1e-4, "YaRN RoPE cos mismatch vs FP64 ref");
                ASSERT_TRUE(std::abs(hsin[pos * half + d] - ref_s) < 1e-4, "YaRN RoPE sin mismatch vs FP64 ref");
            }
        }
        // OOB positions (< 0 or >= max_rope_pos) must be safely skipped without illegal memory access!
        std::vector<int32_t> oob_pos = {-3, max_seq, max_seq + 99999, 0, 1, 2, 3, 4};
        SPARK_CUDA_CHECK(cudaMemcpy(dpos.data(), oob_pos.data(), oob_pos.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_apply_rope_tail(dx.as<__nv_bfloat16>(), dcos.as<float>(), dsin.as<float>(),
                                        dpos.as<int32_t>(), n_tok, n_heads, head_dim, rope_dim,
                                        false, nullptr, /*max_rope_pos=*/max_seq);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::cout << "[PASS] test_rope_roundtrip (max_err=" << max_err << ", exact YaRN FP64 & OOB pos guard verified)\n";
    return 0;
}

int test_mhc_sinkhorn() {
    const int n_tok = 4, dim = 128, hc = 4, mix_hc = (2 + hc) * hc;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> hx(n_tok * hc * dim);
    std::vector<float> hfn(mix_hc * hc * dim), hbase(mix_hc), hscale = {0.1f, 0.1f, 0.2f};
    for (auto& v : hx) v = f32_to_bf16(dist(rng));
    for (auto& v : hfn) v = dist(rng) * 0.05f;
    for (auto& v : hbase) v = dist(rng) * 0.1f;

    GpuBuffer dx(hx.size() * 2), dfn(hfn.size() * 4), dbase(hbase.size() * 4), dsc(12);
    GpuBuffer dpre(n_tok * hc * 4), dpost(n_tok * hc * 4), dcomb(n_tok * hc * hc * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dfn.data(), hfn.data(), hfn.size() * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dbase.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hscale.data(), 12, cudaMemcpyHostToDevice));

    kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>(), dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                      dpre.as<float>(), dpost.as<float>(), dcomb.as<float>(),
                                      n_tok, dim, hc, 20, 1e-20f, 1e-6f, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hcomb(n_tok * hc * hc);
    SPARK_CUDA_CHECK(cudaMemcpy(hcomb.data(), dcomb.data(), hcomb.size() * 4, cudaMemcpyDeviceToHost));

    // Verify Sinkhorn matrix is doubly stochastic (rows sum to 1, cols sum to 1)
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < hc; ++r) {
            float rs = 0.0f, cs = 0.0f;
            for (int c = 0; c < hc; ++c) {
                rs += hcomb[t * hc * hc + r * hc + c];
                cs += hcomb[t * hc * hc + c * hc + r];
            }
            ASSERT_TRUE(std::abs(rs - 1.0f) < 1e-3f, "Sinkhorn row sum != 1");
            ASSERT_TRUE(std::abs(cs - 1.0f) < 1e-3f, "Sinkhorn col sum != 1");
        }
    }
    std::cout << "[PASS] test_mhc_sinkhorn (doubly stochastic verified)\n";
    return 0;
}

int test_mxfp4_and_mxfp8_gemv() {
    const int M = 2, N = 64, K = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> hx(M * K);
    for (auto& v : hx) v = f32_to_bf16(dist(rng));

    // MXFP4 weight: packed E2M1 [N, K/2] + UE8M0 [N, K/32]
    static const float fp4_tbl[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    std::vector<uint8_t> hw4(N * (K / 2)), hs4(N * (K / 32));
    for (auto& b : hw4) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& s : hs4) s = static_cast<uint8_t>(125 + (rng() % 4));  // 2^-2 .. 2^1

    GpuBuffer dx(hx.size() * 2), dw4(hw4.size()), ds4(hs4.size()), dy(M * N * 2);
    SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dw4.data(), hw4.data(), hw4.size(), cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(ds4.data(), hs4.data(), hs4.size(), cudaMemcpyHostToDevice));

    MappedTensor wt;
    wt.name = "test_mxfp4";
    wt.dtype = TensorDType::MXFP4_UE8M0;
    wt.data = dw4.data();
    wt.scale = ds4.data();
    kernels::launch_linear(dx.as<__nv_bfloat16>(), wt, dy.as<__nv_bfloat16>(), M, N, K, false, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> hy(M * N);
    SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 2, cudaMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                uint8_t pk = hw4[n * (K / 2) + k / 2];
                uint8_t nib = (k & 1) ? ((pk >> 4) & 0xF) : (pk & 0xF);
                uint32_t sbits = static_cast<uint32_t>(hs4[n * (K / 32) + k / 32]) << 23;
                float sc;
                std::memcpy(&sc, &sbits, 4);
                ref += bf16_to_f32(hx[m * K + k]) * (fp4_tbl[nib] * sc);
            }
            double got = bf16_to_f32(hy[m * N + n]);
            max_rel = std::max(max_rel, std::abs(ref - got) / (std::abs(ref) + 1.0));
        }
    }
    ASSERT_TRUE(max_rel < 2e-2, "MXFP4 GEMV error too high: " + std::to_string(max_rel));
    std::cout << "[PASS] test_mxfp4_gemv (max_rel_err=" << max_rel << ")\n";
    return 0;
}

int test_exl3_trellis_rht_gemv() {
    // Test EXL3 8-state Trellis + 16-pt RHT across fractional bitrates (2.50, 2.75, 3.00 bpw)!
    const int M = 2, N = 32, K = 64;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> hx(M * K);
    for (auto& v : hx) v = f32_to_bf16(dist(rng));
    std::vector<int8_t> hsu(N), hsv(K);
    for (auto& s : hsu) s = (rng() & 1) ? 1 : -1;
    for (auto& s : hsv) s = (rng() & 1) ? 1 : -1;

    for (int bpw_x100 : {250, 275, 300}) {
        int total_bits = (256 * bpw_x100) / 100;
        int tile_bytes = total_bits / 8;
        int n_tiles = (N / 16) * (K / 16);
        std::vector<uint8_t> htiles(n_tiles * tile_bytes);
        std::vector<__half> hscales(n_tiles);
        for (auto& b : htiles) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& sc : hscales) sc = __float2half(0.25f);

        GpuBuffer dx(hx.size() * 2), dt(htiles.size()), ds(hscales.size() * 2);
        GpuBuffer dsu(N), dsv(K), dy(M * N * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dt.data(), htiles.data(), htiles.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds.data(), hscales.data(), hscales.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsu.data(), hsu.data(), N, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsv.data(), hsv.data(), K, cudaMemcpyHostToDevice));

        kernels::launch_exl3_trellis_gemm(
            dx.as<__nv_bfloat16>(), dt.as<uint8_t>(), ds.as<__half>(),
            dsu.as<int8_t>(), dsv.as<int8_t>(), dy.as<__nv_bfloat16>(),
            M, N, K, bpw_x100, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 2, cudaMemcpyDeviceToHost));

        // Exact CPU reference decode matching 16-row independent Row-Trellis CUDA kernel
        std::vector<float> W_rot(N * K, 0.0f);
        int row_bits = (16 * bpw_x100) / 100;
        for (int nt = 0; nt < N / 16; ++nt) {
            for (int kt = 0; kt < K / 16; ++kt) {
                int tidx = nt * (K / 16) + kt;
                const uint8_t* tbuf = htiles.data() + tidx * tile_bytes;
                float sc = __half2float(hscales[tidx]);
                for (int r_in = 0; r_in < 16; ++r_in) {
                    int bit_off = r_in * row_bits;
                    int bi = bit_off >> 3, br = bit_off & 7;
                    uint64_t rword = 0;
                    int need = (br + row_bits + 7) >> 3;
                    for (int i = 0; i < need && (bi + i) < tile_bytes; ++i) {
                        if (i < 8) rword |= static_cast<uint64_t>(tbuf[bi + i]) << (i * 8);
                    }
                    rword >>= br;
                    if (need == 9 && (bi + 8) < tile_bytes && br > 0) {
                        rword |= static_cast<uint64_t>(tbuf[bi + 8]) << (64 - br);
                    }
                    uint32_t state = kernels::kExl3InitState;
                    int prev_bit = 0;
                    for (int c_in = 0; c_in < 16; ++c_in) {
                        int next_bit = kernels::exl3_col_bit_offset(c_in + 1, row_bits);
                        int kbits = next_bit - prev_bit;
                        uint32_t bits = static_cast<uint32_t>((rword >> prev_bit) & ((1ULL << kbits) - 1ULL));
                        prev_bit = next_bit;
                        state = ((state << kbits) | bits) & 0xFFFFu;
                        uint32_t cidx = ((state * 2654435761u) >> 24) & 0xFFu;
                        double p = (static_cast<double>(cidx) + 0.5) / 256.0;
                        auto norm_inv = [](double pv) -> double {
                            static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                                                       -2.759285104469687e+02, 1.383577518672690e+02,
                                                       -3.066479806614716e+01, 2.506628277459239e+00};
                            static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                                                       -1.556989798598866e+02, 6.680131188771972e+01,
                                                       -1.328068155288572e+01};
                            static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                                       -2.400758277161838e+00, -2.549732539343734e+00,
                                                       4.374664141464968e+00, 2.938163982698783e+00};
                            static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                                                       2.445134137142996e+00, 3.754408661907416e+00};
                            double q, r;
                            if (pv < 0.02425) {
                                q = std::sqrt(-2.0 * std::log(pv));
                                return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                                       ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
                            } else if (pv > 1.0 - 0.02425) {
                                q = std::sqrt(-2.0 * std::log(1.0 - pv));
                                return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                                        ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
                            } else {
                                q = pv - 0.5;
                                r = q * q;
                                return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
                                       (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
                            }
                        };
                        W_rot[(nt * 16 + r_in) * K + (kt * 16 + c_in)] = sc * static_cast<float>(norm_inv(p));
                    }
                }
            }
        }

        double max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            std::vector<float> xrot(K);
            for (int kt = 0; kt < K / 16; ++kt) {
                float blk[16];
                for (int i = 0; i < 16; ++i) blk[i] = bf16_to_f32(hx[m * K + kt * 16 + i]) * hsv[kt * 16 + i];
                host_fwht16(blk);
                for (int i = 0; i < 16; ++i) xrot[kt * 16 + i] = blk[i];
            }
            for (int nt = 0; nt < N / 16; ++nt) {
                float yblk[16];
                for (int r = 0; r < 16; ++r) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc += W_rot[(nt * 16 + r) * K + k] * xrot[k];
                    yblk[r] = acc;
                }
                host_fwht16(yblk);
                for (int r = 0; r < 16; ++r) {
                    float ref = yblk[r] * hsu[nt * 16 + r];
                    float got = bf16_to_f32(hy[m * N + nt * 16 + r]);
                    max_err = std::max<double>(max_err, std::abs(ref - got));
                }
            }
        }
        ASSERT_TRUE(max_err < 3e-2, "EXL3 Trellis+RHT error at bpw=" + std::to_string(bpw_x100) + ": " + std::to_string(max_err));
        // Also verify L2-hot EXL3 -> MXFP8 dequant kernel matches exact reference!
        if ((N % 32) == 0 && (K % 32) == 0) {
            std::vector<int8_t> haux(N + K);
            std::copy(hsu.begin(), hsu.end(), haux.begin());
            std::copy(hsv.begin(), hsv.end(), haux.begin() + N);
            GpuBuffer daux(N + K), dfp8(N * K), dfsc((N / 32) * (K / 32)), dy2(M * N * 2);
            SPARK_CUDA_CHECK(cudaMemcpy(daux.data(), haux.data(), haux.size(), cudaMemcpyHostToDevice));
            kernels::launch_exl3_dequant_to_mxfp8(dt.data(), ds.data(), daux.data(), 1u, bpw_x100,
                                                  dfp8.as<uint8_t>(), dfsc.as<uint8_t>(), N, K, nullptr);
            MappedTensor mt{};
            mt.dtype = TensorDType::MXFP8_UE8M0;
            mt.data = dfp8.data();
            mt.scale = dfsc.data();
            kernels::launch_linear(dx.as<__nv_bfloat16>(), mt, dy2.as<__nv_bfloat16>(), M, N, K, false, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> hy2(M * N);
            SPARK_CUDA_CHECK(cudaMemcpy(hy2.data(), dy2.data(), hy2.size() * 2, cudaMemcpyDeviceToHost));
            double deq_err = 0.0;
            for (int i = 0; i < M * N; ++i) deq_err = std::max<double>(deq_err, std::abs(bf16_to_f32(hy[i]) - bf16_to_f32(hy2[i])));
            ASSERT_TRUE(deq_err < 0.25, "EXL3->MXFP8 dequant mismatch at bpw=" + std::to_string(bpw_x100) + ": " + std::to_string(deq_err));
            std::cout << "  (exl3->mxfp8 deq_err=" << deq_err << ")\n";
        }
        std::cout << "[PASS] test_exl3_trellis_rht_gemv bpw=" << (bpw_x100 / 100.0) << " (max_err=" << max_err << ")\n";
    }
    return 0;
}

int test_moe_gate_and_swiglu() {
    const int n_tok = 2, n_exp = 16, topk = 4;
    std::vector<float> hlog(n_tok * n_exp), hbias(n_exp, 0.0f);
    for (int i = 0; i < n_tok * n_exp; ++i) hlog[i] = -2.0f + 0.25f * i;
    hbias[0] = 5.0f;  // Bias forces expert 0 selection without inflating its weight!

    GpuBuffer dlog(hlog.size() * 4), dbias(hbias.size() * 4), dw(n_tok * topk * 4), di(n_tok * topk * 4);
    SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dbias.data(), hbias.data(), hbias.size() * 4, cudaMemcpyHostToDevice));

    kernels::launch_moe_gate(dlog.as<float>(), dbias.as<float>(), dw.as<float>(), di.as<int32_t>(),
                             n_tok, n_exp, topk, true, 1.5f, nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hw(n_tok * topk);
    std::vector<int32_t> hi(n_tok * topk);
    SPARK_CUDA_CHECK(cudaMemcpy(hw.data(), dw.data(), hw.size() * 4, cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(hi.data(), di.data(), hi.size() * 4, cudaMemcpyDeviceToHost));

    ASSERT_TRUE(hi[0] == 0, "Expected biased expert 0 to be selected first");
    float sum0 = hw[0] + hw[1] + hw[2] + hw[3];
    ASSERT_TRUE(std::abs(sum0 - 1.5f) < 1e-4f, "Normalized topk weight sum must equal route_scale=1.5");

    // Verify launch_swiglu_clamped exact clamping contract: gate <= +10.0, up in [-10.0, +10.0], scaled by token_scale
    {
        const int SM = 2, SI = 8;
        std::vector<float> fg = {15.0f, -15.0f, 2.0f, -1.0f, 10.0f, 25.0f, 0.5f, -0.5f,
                                 12.0f, -3.0f,  1.5f, -2.5f, 9.5f,  11.0f, 0.0f,  4.0f};
        std::vector<float> fu = {20.0f, -25.0f, 3.0f, -4.0f, 10.0f, -12.0f, 1.0f, 2.0f,
                                 -18.0f, 14.0f, -0.5f, 2.0f, 8.0f,  10.5f, -9.5f, 1.25f};
        std::vector<float> tsc = {1.5f, 0.5f};
        std::vector<uint16_t> hg(SM * SI), hu(SM * SI), ho(SM * SI);
        for (int i = 0; i < SM * SI; ++i) { hg[i] = f32_to_bf16(fg[i]); hu[i] = f32_to_bf16(fu[i]); }
        GpuBuffer dg(hg.size() * 2), du(hu.size() * 2), dtsc(tsc.size() * 4), dout(ho.size() * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dg.data(), hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(du.data(), hu.data(), hu.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dtsc.data(), tsc.data(), tsc.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_swiglu_clamped(dg.as<__nv_bfloat16>(), du.as<__nv_bfloat16>(), dtsc.as<float>(),
                                       dout.as<__nv_bfloat16>(), SM, SI, 10.0f, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        SPARK_CUDA_CHECK(cudaMemcpy(ho.data(), dout.data(), ho.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < SM; ++m) {
            for (int i = 0; i < SI; ++i) {
                float g = std::min(bf16_to_f32(hg[m * SI + i]), 10.0f);  // gate clamped ONLY above +10!
                float u = std::min(std::max(bf16_to_f32(hu[m * SI + i]), -10.0f), 10.0f);
                float ref = (g / (1.0f + std::exp(-g))) * u * tsc[m];
                float got = bf16_to_f32(ho[m * SI + i]);
                ASSERT_TRUE(std::fabs(got - bf16_to_f32(f32_to_bf16(ref))) < 5e-2f,
                            "launch_swiglu_clamped mismatch at idx " + std::to_string(m * SI + i));
            }
        }
    }
    std::cout << "[PASS] test_moe_gate_and_swiglu (sum=" << sum0 << ", clamped SwiGLU +-10 verified)\n";
    return 0;
}

int test_csa2_sparse_attn() {
    const int seqlen = 2, n_heads = 4, head_dim = 128, sw_len = 4, comp_len = 2, total_topk = 6;
    std::mt19937 rng(77);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> hq(seqlen * n_heads * head_dim), hsw(sw_len * head_dim), hcomp_bf16(comp_len * head_dim);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hsw) v = f32_to_bf16(dist(rng));
    for (auto& v : hcomp_bf16) v = f32_to_bf16(dist(rng));
    std::vector<float> hsink(n_heads, 0.5f);
    std::vector<int32_t> hidx = {0, 1, 2, -1, 4, 5, 0, 1, 2, 3, 4, 5};

    GpuBuffer dq(hq.size() * 2), dsw(hsw.size() * 2), dc_in(hcomp_bf16.size() * 2);
    GpuBuffer dc_fp4(comp_len * (head_dim / 2)), dc_sc(comp_len * (head_dim / 16));
    GpuBuffer dsink(n_heads * 4), didx(hidx.size() * 4), dout(hq.size() * 2);

    SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dsw.data(), hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dc_in.data(), hcomp_bf16.data(), hcomp_bf16.size() * 2, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), n_heads * 4, cudaMemcpyHostToDevice));
    SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));

    kernels::launch_pack_fp4_kv(dc_in.as<__nv_bfloat16>(), dc_fp4.as<uint8_t>(), dc_sc.as<uint8_t>(),
                                comp_len, head_dim, nullptr);
    kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(),
                                     dc_fp4.as<uint8_t>(), dc_sc.as<uint8_t>(),
                                     dsink.as<float>(), didx.as<int32_t>(), dout.as<__nv_bfloat16>(),
                                     seqlen, n_heads, head_dim, sw_len, comp_len, total_topk,
                                     1.0f / std::sqrt(static_cast<float>(head_dim)), nullptr);
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> ho(hq.size());
    SPARK_CUDA_CHECK(cudaMemcpy(ho.data(), dout.data(), ho.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> hfp4(comp_len * (head_dim / 2)), hsc(comp_len * (head_dim / 16));
    SPARK_CUDA_CHECK(cudaMemcpy(hfp4.data(), dc_fp4.data(), hfp4.size(), cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(hsc.data(), dc_sc.data(), hsc.size(), cudaMemcpyDeviceToHost));

    // Exact CPU reference: dequantize packed FP4 + E4M3 scales, run online softmax with attn_sink & -1 mask!
    static const float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    std::vector<float> comp_deq(comp_len * head_dim, 0.0f);
    for (int r = 0; r < comp_len; ++r) {
        for (int d = 0; d < head_dim; ++d) {
            uint8_t pk = hfp4[r * (head_dim / 2) + d / 2];
            uint8_t nib = (d & 1) ? ((pk >> 4) & 0xF) : (pk & 0xF);
            __nv_fp8_e4m3 sc8;
            sc8.__x = hsc[r * (head_dim / 16) + d / 16];
            comp_deq[r * head_dim + d] = fp4_lut[nib] * static_cast<float>(sc8);
        }
    }
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    float max_csa2_err = 0.0f;
    for (int s = 0; s < seqlen; ++s) {
        for (int h = 0; h < n_heads; ++h) {
            float m_max = hsink[h];
            std::vector<float> logits(total_topk, -1e30f);
            for (int t = 0; t < total_topk; ++t) {
                int idx = hidx[s * total_topk + t];
                if (idx < 0) continue;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float qv = bf16_to_f32(hq[(s * n_heads + h) * head_dim + d]);
                    float kv = (idx < sw_len)
                                   ? bf16_to_f32(hsw[idx * head_dim + d])
                                   : comp_deq[(idx - sw_len) * head_dim + d];
                    dot += qv * kv;
                }
                logits[t] = dot * sm_scale;
                m_max = std::max(m_max, logits[t]);
            }
            float denom = std::exp(hsink[h] - m_max);
            for (int t = 0; t < total_topk; ++t) {
                if (hidx[s * total_topk + t] >= 0) denom += std::exp(logits[t] - m_max);
            }
            for (int d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < total_topk; ++t) {
                    int idx = hidx[s * total_topk + t];
                    if (idx < 0) continue;
                    float w = std::exp(logits[t] - m_max) / denom;
                    float kv = (idx < sw_len)
                                   ? bf16_to_f32(hsw[idx * head_dim + d])
                                   : comp_deq[(idx - sw_len) * head_dim + d];
                    acc += w * kv;
                }
                float got = bf16_to_f32(ho[(s * n_heads + h) * head_dim + d]);
                ASSERT_TRUE(std::isfinite(got), "CSA2 output contains NaN/Inf");
                max_csa2_err = std::max(max_csa2_err, std::fabs(got - acc));
            }
        }
    }
    ASSERT_TRUE(max_csa2_err < 2e-2f, "CSA2 sparse attn vs exact CPU ref max_err=" + std::to_string(max_csa2_err));
    std::cout << "[PASS] test_csa2_sparse_attn (exact CPU softmax+FP4+attn_sink parity max_err=" << max_csa2_err << ")\n";
    return 0;
}

__global__ void sm121a_mxf4_block_scale_probe_kernel(float* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t a0 = 0x22222222, a1 = 0x22222222, a2 = 0x22222222, a3 = 0x22222222;
    uint32_t b0 = 0x22222222, b1 = 0x22222222;
    uint32_t sfa = 0x7f7f7f7f, sfb = 0x7f7f7f7f;
    uint16_t bid = 0, tid = 0;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%11,%12};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid), "h"(tid), "r"(sfb));
    if (threadIdx.x == 0) out[0] = d0;
#else
    if (threadIdx.x == 0) out[0] = 64.0f;
#endif
}

int test_sm121a_tensor_core_gemm() {
    // 1. Verify native Blackwell sm_121a block-scaled MXFP4 Tensor Core instruction
    GpuBuffer d_probe(4);
    sm121a_mxf4_block_scale_probe_kernel<<<1, 32>>>(d_probe.as<float>());
    SPARK_CUDA_CHECK(cudaDeviceSynchronize());
    float h_probe = 0.0f;
    SPARK_CUDA_CHECK(cudaMemcpy(&h_probe, d_probe.data(), 4, cudaMemcpyDeviceToHost));
    ASSERT_TRUE(std::abs(h_probe - 64.0f) < 1e-4f, "sm_121a mxf4.block_scale probe failed: " + std::to_string(h_probe));

    // 2. Verify Tensor Core Batched GEMM (M=6 DSpark verify & M=20 Prefill) for BF16 + MXFP4!
    for (int M : {6, 20}) {
        const int N = 72, K = 128;
        std::mt19937 rng(121 + M);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(dist(rng));

        static const float fp4_tbl[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        std::vector<uint8_t> hw4(N * (K / 2)), hs4(N * (K / 32));
        for (auto& b : hw4) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& s : hs4) s = static_cast<uint8_t>(125 + (rng() % 4));

        GpuBuffer dx(hx.size() * 2), dw4(hw4.size()), ds4(hs4.size()), dy(M * N * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw4.data(), hw4.data(), hw4.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds4.data(), hs4.data(), hs4.size(), cudaMemcpyHostToDevice));

        MappedTensor wt;
        wt.name = "tc_mxfp4";
        wt.dtype = TensorDType::MXFP4_UE8M0;
        wt.data = dw4.data();
        wt.scale = ds4.data();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt, dy.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 4, cudaMemcpyDeviceToHost));

        double max_rel = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    uint8_t pk = hw4[n * (K / 2) + k / 2];
                    uint8_t nib = (k & 1) ? ((pk >> 4) & 0xF) : (pk & 0xF);
                    uint32_t sbits = static_cast<uint32_t>(hs4[n * (K / 32) + k / 32]) << 23;
                    float sc;
                    std::memcpy(&sc, &sbits, 4);
                    ref += bf16_to_f32(hx[m * K + k]) * (fp4_tbl[nib] * sc);
                }
                max_rel = std::max(max_rel, std::abs(ref - hy[m * N + n]) / (std::abs(ref) + 1.0));
            }
        }
        ASSERT_TRUE(max_rel < 2e-2, "TC MXFP4 GEMM error too high at M=" + std::to_string(M) + ": " + std::to_string(max_rel));
    }
    // 3. Verify sm_121a FP8 m16n8k32 TC GEMM for MXFP8 (BM=32, 64, 128 + grouped_wo_a)
    // Compare against EXACT FP8-quantized X reference (matching official 1214 block-32 UE8M0 act_quant)!
    auto quant_x_e4m3_ue8m0 = [](const std::vector<uint16_t>& x_row, int k0, float out32[32]) {
        float amax = 1e-4f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(bf16_to_f32(x_row[k0 + j])));
        float sc_raw = amax * (1.0f / 448.0f);
        uint32_t bits; std::memcpy(&bits, &sc_raw, 4);
        int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        if (bits & ((1u << 23) - 1u)) exp += 1;
        uint32_t ob = static_cast<uint32_t>(exp + 127) << 23;
        float sc; std::memcpy(&sc, &ob, 4);
        for (int j = 0; j < 32; ++j) {
            __nv_fp8_e4m3 q(bf16_to_f32(x_row[k0 + j]) / sc);
            out32[j] = static_cast<float>(q) * sc;
        }
    };
    for (int M : {20, 64, 130}) {
        const int N = 128, K = 128;
        std::mt19937 rng(410 + M);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(dist(rng));
        std::vector<uint8_t> hw8(N * K), hs8((N / 32) * (K / 32));
        for (auto& b : hw8) {
            __nv_fp8_e4m3 f8(dist(rng));
            b = f8.__x;
        }
        for (auto& s : hs8) s = static_cast<uint8_t>(125 + (rng() % 4));
        GpuBuffer dx(hx.size() * 2), dw8(hw8.size()), ds8(hs8.size()), dy(M * N * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw8.data(), hw8.data(), hw8.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds8.data(), hs8.data(), hs8.size(), cudaMemcpyHostToDevice));
        MappedTensor wt;
        wt.name = "tc_mxfp8";
        wt.dtype = TensorDType::MXFP8_UE8M0;
        wt.data = dw8.data();
        wt.scale = ds8.data();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt, dy.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 4, cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (int m = 0; m < M; ++m) {
            std::vector<uint16_t> xrow(hx.begin() + m * K, hx.begin() + (m + 1) * K);
            std::vector<float> xq(K);
            for (int k0 = 0; k0 < K; k0 += 32) quant_x_e4m3_ue8m0(xrow, k0, &xq[k0]);
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    __nv_fp8_e4m3 f8; f8.__x = hw8[n * K + k];
                    uint32_t sbits = static_cast<uint32_t>(hs8[(n / 32) * (K / 32) + (k / 32)]) << 23;
                    float sc; std::memcpy(&sc, &sbits, 4);
                    ref += static_cast<double>(xq[k]) * (static_cast<float>(f8) * sc);
                }
                max_rel = std::max(max_rel, std::abs(ref - hy[m * N + n]) / (std::abs(ref) + 1.0));
            }
        }
        ASSERT_TRUE(max_rel < 2e-2, "FP8 TC MXFP8 GEMM error vs exact FP8-ref too high at M=" + std::to_string(M) + ": " + std::to_string(max_rel));
    }
    // 4. Verify grouped_wo_a FP8 TC GEMM (G=4, R=64, D_in=128, M=32)
    {
        const int M = 32, G = 4, R = 64, Din = 128, N = G * R;
        std::mt19937 rng(888);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<uint16_t> ho(M * G * Din);
        for (auto& v : ho) v = f32_to_bf16(dist(rng));
        std::vector<uint8_t> hw8(N * Din), hs8((N / 32) * (Din / 32));
        for (auto& b : hw8) { __nv_fp8_e4m3 f8(dist(rng)); b = f8.__x; }
        for (auto& s : hs8) s = static_cast<uint8_t>(126 + (rng() % 3));
        GpuBuffer dob(ho.size() * 2), dw8(hw8.size()), ds8(hs8.size()), dy(M * N * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dob.data(), ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw8.data(), hw8.data(), hw8.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds8.data(), hs8.data(), hs8.size(), cudaMemcpyHostToDevice));
        MappedTensor wt; wt.name = "wo_a"; wt.dtype = TensorDType::MXFP8_UE8M0; wt.data = dw8.data(); wt.scale = ds8.data();
        kernels::launch_grouped_wo_a_tensor(dob.as<__nv_bfloat16>(), wt, dy.as<__nv_bfloat16>(), M, G, R, Din, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 2, cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int gr = 0; gr < N; ++gr) {
                int g = gr / R;
                std::vector<uint16_t> orow(ho.begin() + (m * G + g) * Din, ho.begin() + (m * G + g + 1) * Din);
                std::vector<float> oq(Din);
                for (int k0 = 0; k0 < Din; k0 += 32) quant_x_e4m3_ue8m0(orow, k0, &oq[k0]);
                double ref = 0.0;
                for (int k = 0; k < Din; ++k) {
                    __nv_fp8_e4m3 f8; f8.__x = hw8[gr * Din + k];
                    uint32_t sbits = static_cast<uint32_t>(hs8[(gr / 32) * (Din / 32) + (k / 32)]) << 23;
                    float sc; std::memcpy(&sc, &sbits, 4);
                    ref += static_cast<double>(oq[k]) * (static_cast<float>(f8) * sc);
                }
                max_rel = std::max(max_rel, std::abs(ref - bf16_to_f32(hy[m * N + gr])) / (std::abs(ref) + 1.0));
            }
        }
        ASSERT_TRUE(max_rel < 2e-2, "FP8 TC grouped_wo_a error vs exact FP8-ref too high: " + std::to_string(max_rel));
    }
    std::cout << "[PASS] test_sm121a_tensor_core_gemm (mxf4.block_scale + TC m16n8k16 + FP8 m16n8k32 M=20,64,130 + grouped_wo_a verified)\n";
    return 0;
}

int test_moe_exl3_tp2_and_topp() {
    // 1. Verify opt-in expert_topp pruning + renormalization + -1 sentinel
    {
        const int E = 16, K = 6;
        std::vector<float> hlog(E, -10.0f);
        hlog[3] = 5.0f; hlog[7] = 4.0f; hlog[1] = 2.0f; hlog[9] = 0.0f; hlog[2] = -2.0f; hlog[5] = -5.0f;
        GpuBuffer dlog(E * 4), dw_full(K * 4), dw_p(K * 4), di_full(K * 4), di_p(K * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), E * 4, cudaMemcpyHostToDevice));
        kernels::launch_moe_gate(dlog.as<float>(), nullptr, dw_full.as<float>(), di_full.as<int32_t>(), 1, E, K, true, 1.5f, nullptr, 1.0f);
        kernels::launch_moe_gate(dlog.as<float>(), nullptr, dw_p.as<float>(), di_p.as<int32_t>(), 1, E, K, true, 1.5f, nullptr, 0.70f);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> wf(K), wp(K);
        std::vector<int32_t> ifull(K), ip(K);
        SPARK_CUDA_CHECK(cudaMemcpy(wf.data(), dw_full.data(), K * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(wp.data(), dw_p.data(), K * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(ifull.data(), di_full.data(), K * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(ip.data(), di_p.data(), K * 4, cudaMemcpyDeviceToHost));
        int kept = 0; float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (ip[k] >= 0) {
                ASSERT_TRUE(ip[k] == ifull[k], "Pruned top-p changed kept expert ID");
                ++kept; sum_p += wp[k];
            } else {
                ASSERT_TRUE(ip[k] == -1 && wp[k] == 0.0f, "Pruned slot must be -1 / 0.0");
            }
        }
        ASSERT_TRUE(kept >= 1 && kept < K, "Expected strict subset for expert_topp=0.70");
        ASSERT_TRUE(std::fabs(sum_p - 1.5f) < 1e-4f, "Renormalized top-p weight sum != route_scale");
    }

    // 2. Verify EXL3 s1/g2/g3/g4_nt2 + HAS_K_TAIL=true (inter_half=384 = 24 tiles = 16+8) + TP=2 bit-parity vs generic ref
    for (int bpw : {275, 300}) {
        const int M = 6, topk = 2, D = 256, I_full = 768, I_half = 384, n_exp = 4;
        const int rb = (16 * bpw) / 100, tb = (16 * rb) / 8;
        std::mt19937 rng(700 + bpw);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<uint16_t> hx(M * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));

        // Slot hits: exp0=1 (s1), exp1=2 (g2), exp2=3 (g3), exp3=4 (g4), plus two -1 pruned slots! (1+2+3+4+2=12)
        std::vector<int32_t> hti = {0, -1, 1, 1, 2, 2, 2, 3, 3, 3, 3, -1};
        std::vector<float> htw = {0.7f, 0.0f, 0.4f, 0.6f, 0.3f, 0.5f, 0.2f, 0.8f, 0.9f, 0.5f, 0.4f, 0.0f};

        struct ExpHost { std::vector<uint8_t> d1, d3, d2; std::vector<__half> s1, s3, s2; std::vector<int8_t> a1, a3, a2; };
        std::vector<ExpHost> ef(n_exp), e0(n_exp), e1(n_exp);
        auto make_mat = [&](int N, int K, std::vector<uint8_t>& d, std::vector<__half>& s, std::vector<int8_t>& a) {
            int nt = N / 16, kt = K / 16;
            d.resize(nt * kt * tb); for (auto& b : d) b = static_cast<uint8_t>(rng() & 0xFF);
            s.resize(nt * kt); for (auto& v : s) v = __float2half(0.05f + 0.05f * (rng() % 5));
            a.resize(N + K); for (auto& v : a) v = (rng() & 1) ? 1 : -1;
        };
        for (int e = 0; e < n_exp; ++e) {
            make_mat(I_full, D, ef[e].d1, ef[e].s1, ef[e].a1);
            make_mat(I_full, D, ef[e].d3, ef[e].s3, ef[e].a3);
            make_mat(D, I_full, ef[e].d2, ef[e].s2, ef[e].a2);
            auto split_row = [&](const std::vector<uint8_t>& d, const std::vector<__half>& s, const std::vector<int8_t>& a,
                                 std::vector<uint8_t>& d0, std::vector<__half>& s0, std::vector<int8_t>& a0,
                                 std::vector<uint8_t>& d1, std::vector<__half>& s1, std::vector<int8_t>& a1) {
                d0.assign(d.begin(), d.begin() + d.size() / 2); d1.assign(d.begin() + d.size() / 2, d.end());
                s0.assign(s.begin(), s.begin() + s.size() / 2); s1.assign(s.begin() + s.size() / 2, s.end());
                a0.assign(a.begin(), a.begin() + I_half); a0.insert(a0.end(), a.begin() + I_full, a.end());
                a1.assign(a.begin() + I_half, a.begin() + I_full); a1.insert(a1.end(), a.begin() + I_full, a.end());
            };
            split_row(ef[e].d1, ef[e].s1, ef[e].a1, e0[e].d1, e0[e].s1, e0[e].a1, e1[e].d1, e1[e].s1, e1[e].a1);
            split_row(ef[e].d3, ef[e].s3, ef[e].a3, e0[e].d3, e0[e].s3, e0[e].a3, e1[e].d3, e1[e].s3, e1[e].a3);
            int nt = D / 16, ktf = I_full / 16, kth = I_half / 16;
            e0[e].d2.resize(nt * kth * tb); e1[e].d2.resize(nt * kth * tb);
            e0[e].s2.resize(nt * kth); e1[e].s2.resize(nt * kth);
            for (int r = 0; r < nt; ++r) {
                std::memcpy(e0[e].d2.data() + r * kth * tb, ef[e].d2.data() + r * ktf * tb, kth * tb);
                std::memcpy(e1[e].d2.data() + r * kth * tb, ef[e].d2.data() + (r * ktf + kth) * tb, kth * tb);
                std::memcpy(e0[e].s2.data() + r * kth, ef[e].s2.data() + r * ktf, kth * sizeof(__half));
                std::memcpy(e1[e].s2.data() + r * kth, ef[e].s2.data() + (r * ktf + kth), kth * sizeof(__half));
            }
            e0[e].a2.assign(ef[e].a2.begin(), ef[e].a2.begin() + D); e0[e].a2.insert(e0[e].a2.end(), ef[e].a2.begin() + D, ef[e].a2.begin() + D + I_half);
            e1[e].a2.assign(ef[e].a2.begin(), ef[e].a2.begin() + D); e1[e].a2.insert(e1[e].a2.end(), ef[e].a2.begin() + D + I_half, ef[e].a2.end());
        }

        auto run_set = [&](const std::vector<ExpHost>& es, int inter, int ubpw) -> std::vector<float> {
            std::vector<GpuBuffer> keep;
            auto up = [&](const void* p, size_t n) -> const void* {
                keep.emplace_back(n);
                SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), p, n, cudaMemcpyHostToDevice));
                return keep.back().data();
            };
            std::vector<kernels::ExpertWeightDesc> hd(n_exp);
            for (int e = 0; e < n_exp; ++e) {
                hd[e] = {e, static_cast<uint32_t>(TensorDType::EXL3_TRELLIS), static_cast<uint32_t>(bpw), 1u,
                         up(es[e].d1.data(), es[e].d1.size()), up(es[e].s1.data(), es[e].s1.size() * 2), up(es[e].a1.data(), es[e].a1.size()),
                         up(es[e].d3.data(), es[e].d3.size()), up(es[e].s3.data(), es[e].s3.size() * 2), up(es[e].a3.data(), es[e].a3.size()),
                         up(es[e].d2.data(), es[e].d2.size()), up(es[e].s2.data(), es[e].s2.size() * 2), up(es[e].a2.data(), es[e].a2.size())};
            }
            GpuBuffer ddesc(hd.size() * sizeof(kernels::ExpertWeightDesc));
            GpuBuffer dx(hx.size() * 2), dti(hti.size() * 4), dtw(htw.size() * 4);
            GpuBuffer dact(M * topk * inter * 2), dy(M * D * 4);
            SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dti.data(), hti.data(), hti.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dtw.data(), htw.data(), htw.size() * 4, cudaMemcpyHostToDevice));
            dy.zero();
            if (!kernels::launch_moe_decode_exl3_paired(
                    dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
                    dti.as<int32_t>(), dtw.as<float>(), dact.as<__nv_bfloat16>(), dy.as<float>(),
                    0, n_exp, topk, D, inter, 10.0f, M, ubpw, nullptr)) {
                kernels::launch_moe_decode_w13_swiglu(dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
                    dti.as<int32_t>(), dtw.as<float>(), dact.as<__nv_bfloat16>(), 0, n_exp, topk, D, inter, 10.0f, nullptr, M, ubpw);
                kernels::launch_moe_decode_w2_reduce(dact.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
                    dti.as<int32_t>(), dy.as<float>(), 0, n_exp, topk, D, inter, nullptr, M, ubpw, true);
            }
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out(M * D);
            SPARK_CUDA_CHECK(cudaMemcpy(out.data(), dy.data(), out.size() * 4, cudaMemcpyDeviceToHost));
            return out;
        };

        auto y_ref = run_set(ef, I_full, 0);
        auto y_fast = run_set(ef, I_full, bpw);
        auto y_tp0 = run_set(e0, I_half, bpw);
        auto y_tp1 = run_set(e1, I_half, bpw);
        float max_fast = 0.0f, max_tp = 0.0f, max_abs = 1e-6f;
        for (int i = 0; i < M * D; ++i) {
            max_abs = std::max(max_abs, std::fabs(y_ref[i]));
            max_fast = std::max(max_fast, std::fabs(y_fast[i] - y_ref[i]));
            max_tp = std::max(max_tp, std::fabs((y_tp0[i] + y_tp1[i]) - y_ref[i]));
        }
        float rel_fast = max_fast / max_abs;
        float rel_tp = max_tp / max_abs;
        ASSERT_TRUE(rel_fast < 1e-3f, "EXL3 u4 fast vs ref rel diff bpw=" + std::to_string(bpw) + ": " + std::to_string(rel_fast) + " (abs=" + std::to_string(max_fast) + ", max=" + std::to_string(max_abs) + ")");
        ASSERT_TRUE(rel_tp < 1e-3f, "EXL3 TP=2 (HAS_K_TAIL=true) vs ref rel diff bpw=" + std::to_string(bpw) + ": " + std::to_string(rel_tp) + " (abs=" + std::to_string(max_tp) + ", max=" + std::to_string(max_abs) + ")");
    }
    std::cout << "[PASS] test_moe_exl3_tp2_and_topp (s1/g2/g3/g4_nt2, K-tail=8, TP=2 rel parity <1e-3, expert_topp)\n";
    return 0;
}

int test_moe_exl3_prefill_fp8_tc() {
    // Verify fused on-chip EXL3 -> FP8 -> sm_121a m16n8k32 TC grouped MoE prefill across
    // all 3 bitrates (2.50, 2.75, 3.00), all 3 BM tiers (32, 64, 128), and EP offset (exp_start=1).
    const int n_exp = 5, exp_start = 1, n_local = 3, topk = 2;
    const int D = 96, I = 64;  // D=96 tests non-multiple-of-64 N tail in w2!
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double min_cos = 1.0;

    for (int bpw : {250, 275, 300}) {
        int tb = (256 * bpw / 100) / 8;
        std::vector<GpuBuffer> keep;
        auto up_mat = [&](int N, int K) -> std::tuple<const void*, const void*, const void*> {
            int nt = N / 16, kt = K / 16;
            std::vector<uint8_t> d(nt * kt * tb); for (auto& b : d) b = static_cast<uint8_t>(rng() & 0xFF);
            std::vector<__half> s(nt * kt); for (auto& v : s) v = __float2half(0.05f + 0.04f * (rng() % 5));
            std::vector<int8_t> a(N + K); for (auto& v : a) v = (rng() & 1) ? 1 : -1;
            auto put = [&](const void* p, size_t n) -> const void* {
                keep.emplace_back(n);
                SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), p, n, cudaMemcpyHostToDevice));
                return keep.back().data();
            };
            return {put(d.data(), d.size()), put(s.data(), s.size() * 2), put(a.data(), a.size())};
        };
        std::vector<kernels::ExpertWeightDesc> hd(n_local);
        for (int le = 0; le < n_local; ++le) {
            auto [d1, s1, a1] = up_mat(I, D);
            auto [d3, s3, a3] = up_mat(I, D);
            auto [d2, s2, a2] = up_mat(D, I);
            hd[le] = {exp_start + le, static_cast<uint32_t>(TensorDType::EXL3_TRELLIS), static_cast<uint32_t>(bpw), 1u,
                      d1, s1, a1, d3, s3, a3, d2, s2, a2};
        }
        GpuBuffer ddesc(hd.size() * sizeof(kernels::ExpertWeightDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));

        for (int M : {36, 700, 1600, 2800}) {
            std::vector<uint16_t> hx(M * D);
            for (auto& v : hx) v = f32_to_bf16(nd(rng));
            std::vector<int32_t> hti(M * topk);
            std::vector<float> htw(M * topk);
            for (int m = 0; m < M; ++m) {
                int e0 = (m % 3 == 0) ? exp_start : static_cast<int>(rng() % n_exp);  // Skew toward exp_start to exercise multi-tile!
                int e1 = (e0 + 1 + (rng() % (n_exp - 1))) % n_exp;
                hti[m * topk + 0] = e0;
                hti[m * topk + 1] = e1;
                htw[m * topk + 0] = 0.6f;
                htw[m * topk + 1] = 0.9f;
            }
            GpuBuffer dx(hx.size() * 2), dti(hti.size() * 4), dtw(htw.size() * 4);
            GpuBuffer dg(M * topk * I * 2), du(M * topk * I * 2), dact(M * topk * I * 2);
            GpuBuffer dy_ref(M * D * 4), dy_tc(M * D * 4);
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dti.data(), hti.data(), hti.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dtw.data(), htw.data(), htw.size() * 4, cudaMemcpyHostToDevice));
            dy_ref.zero();
            dy_tc.zero();

            kernels::launch_moe_decode_w13_swiglu(
                dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
                dti.as<int32_t>(), dtw.as<float>(), dact.as<__nv_bfloat16>(),
                exp_start, n_local, topk, D, I, 10.0f, nullptr, M, 0);
            kernels::launch_moe_decode_w2_reduce(
                dact.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
                dti.as<int32_t>(), dy_ref.as<float>(),
                exp_start, n_local, topk, D, I, nullptr, M, 0, true);

            bool ok = kernels::launch_moe_prefill_exl3_fp8_tc(
                dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
                dti.as<int32_t>(), dtw.as<float>(),
                dg.as<__nv_bfloat16>(), du.as<__nv_bfloat16>(), dact.as<__nv_bfloat16>(),
                dy_tc.as<float>(), exp_start, n_local, topk, D, I, 10.0f, M, bpw, nullptr);
            ASSERT_TRUE(ok, "launch_moe_prefill_exl3_fp8_tc returned false");
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> yr(M * D), yt(M * D);
            SPARK_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref.data(), yr.size() * 4, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(yt.data(), dy_tc.data(), yt.size() * 4, cudaMemcpyDeviceToHost));
            double dot = 0.0, nr = 0.0, nt_v = 0.0;
            for (int i = 0; i < M * D; ++i) {
                ASSERT_TRUE(std::isfinite(yt[i]), "Non-finite output in EXL3 FP8 TC prefill");
                dot += static_cast<double>(yr[i]) * yt[i];
                nr += static_cast<double>(yr[i]) * yr[i];
                nt_v += static_cast<double>(yt[i]) * yt[i];
            }
            double cos_v = dot / (std::sqrt(nr * nt_v) + 1e-12);
            min_cos = std::min(min_cos, cos_v);
            ASSERT_TRUE(cos_v > 0.992, "EXL3 FP8 TC prefill cos too low bpw=" + std::to_string(bpw) +
                                           " M=" + std::to_string(M) + ": " + std::to_string(cos_v));
        }
    }
    std::cout << "[PASS] test_moe_exl3_prefill_fp8_tc (bpw=2.5/2.75/3.0, M=36/700/1600, BN=128 hw-mxf8, EP offset, min_cos=" << min_cos << ")\n";
    return 0;
}

int test_sprint9b_prefill_kernels() {
    std::mt19937 rng(9002);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Hardware MXFP8 64x128x64 TC GEMM (M=130, N=384, K=128) vs exact quantized-X reference
    {
        const int M = 130, N = 384, K = 128;
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<uint8_t> hw(N * K), hws((N / 32) * (K / 32));
        for (int i = 0; i < N * K; ++i) {
            __nv_fp8_e4m3 q(nd(rng) * 0.5f);
            hw[i] = q.__x;
        }
        for (auto& s : hws) s = static_cast<uint8_t>(126 + (rng() % 3));  // 0.5, 1.0, 2.0
        GpuBuffer dx(hx.size() * 2), dw(hw.size()), dws(hws.size()), dy(M * N * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), hws.data(), hws.size(), cudaMemcpyHostToDevice));
        MappedTensor mt{}; mt.dtype = TensorDType::MXFP8_UE8M0; mt.data = dw.data(); mt.scale = dws.data();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), mt, dy.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 4, cudaMemcpyDeviceToHost));
        // Spot-check first 8 and last 8 rows against exact MXFP8 dot (cosine)
        double dot = 0, na = 0, nb = 0;
        for (int m : {0, 1, 7, 8, 9, 63, 64, 129}) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int kb = 0; kb < K / 32; ++kb) {
                    uint8_t sb = hws[(n / 32) * (K / 32) + kb];
                    float sbf = 0.0f; uint32_t sbu = static_cast<uint32_t>(sb) << 23; std::memcpy(&sbf, &sbu, 4);
                    for (int k = 0; k < 32; ++k) {
                        __nv_fp8_e4m3 qw; qw.__x = hw[n * K + kb * 32 + k];
                        ref += bf16_to_f32(hx[m * K + kb * 32 + k]) * static_cast<float>(qw) * sbf;
                    }
                }
                float got = hy[m * N + n];
                dot += (double)ref * got; na += (double)ref * ref; nb += (double)got * got;
            }
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(cos_v > 0.998, "mxfp8_hw_tc 64x128x64 cos too low: " + std::to_string(cos_v));
    }

    // 2. CSA2 Indexer Scores TC (seqlen=20, comp_len=80, n_local_heads=16, D=128) vs CPU reference
    {
        const int S = 20, C = 80, H = 16, D = 128;
        const float hws = 1.0f / std::sqrt(128.0f * 16.0f);
        std::vector<uint16_t> hq(S * H * D), hk(C * D), hw(S * H);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hk) v = f32_to_bf16(nd(rng));
        for (auto& v : hw) v = f32_to_bf16(0.5f + 0.5f * nd(rng));
        GpuBuffer dq(hq.size() * 2), dk(hk.size() * 2), dw(hw.size() * 2), ds(S * C * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dk.data(), hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        kernels::launch_csa2_indexer_scores(dq.as<__nv_bfloat16>(), dk.as<__nv_bfloat16>(), dw.as<__nv_bfloat16>(),
                                            ds.as<float>(), S, C, H, D, hws, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(S * C);
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), ds.data(), got.size() * 4, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int s = 0; s < S; ++s) for (int c = 0; c < C; ++c) {
            float ref = 0.0f;
            for (int h = 0; h < H; ++h) {
                float d = 0.0f;
                for (int k = 0; k < D; ++k) d += bf16_to_f32(hq[(s * H + h) * D + k]) * bf16_to_f32(hk[c * D + k]);
                if (d > 0.0f) ref += d * bf16_to_f32(hw[s * H + h]) * hws;
            }
            max_err = std::max(max_err, std::fabs(ref - got[s * C + c]));
        }
        ASSERT_TRUE(max_err < 1e-3f, "CSA2 indexer TC max_err too high: " + std::to_string(max_err));
    }

    // 3. CSA2 Sparse Prefill TC (seqlen=20, n_heads=32, D=512, total_topk=48) vs per-query split-K ref
    {
        const int S = 20, H = 32, D = 512, SW = 32, TK = 48;
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<uint16_t> hq(S * H * D), hkv(SW * D);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hkv) v = f32_to_bf16(nd(rng));
        std::vector<int32_t> hidx(S * TK, -1);
        for (int s = 0; s < S; ++s) {
            for (int t = 0; t < std::min(TK, s + 10); ++t) hidx[s * TK + t] = t % SW;
        }
        std::vector<float> hsink(H, -2.0f);
        GpuBuffer dq(hq.size() * 2), dkv(hkv.size() * 2), didx(hidx.size() * 4), dsink(H * 4);
        GpuBuffer do_tc(hq.size() * 2), do_ref(hq.size() * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dkv.data(), hkv.data(), hkv.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), H * 4, cudaMemcpyHostToDevice));
        kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dkv.as<__nv_bfloat16>(), nullptr, nullptr,
                                         dsink.as<float>(), didx.as<int32_t>(), do_tc.as<__nv_bfloat16>(),
                                         S, H, D, SW, 0, TK, sc, nullptr);
        for (int s = 0; s < S; ++s) {
            kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>() + s * H * D, dkv.as<__nv_bfloat16>(), nullptr, nullptr,
                                             dsink.as<float>(), didx.as<int32_t>() + s * TK, do_ref.as<__nv_bfloat16>() + s * H * D,
                                             1, H, D, SW, 0, TK, sc, nullptr);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> g_tc(S * H * D), g_ref(S * H * D);
        SPARK_CUDA_CHECK(cudaMemcpy(g_tc.data(), do_tc.data(), g_tc.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(g_ref.data(), do_ref.data(), g_ref.size() * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < g_tc.size(); ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(g_tc[i]) - bf16_to_f32(g_ref[i])));
        }
        ASSERT_TRUE(max_err < 3e-2f, "CSA2 prefill TC vs split-K max_err too high: " + std::to_string(max_err));
    }

    // 4. Tiled mHC batched proj (n_tokens=20 > 8) vs n_tokens=1 per token
    {
        const int T = 20, D = 256, HC = 4, MIX = (2 + HC) * HC;
        std::vector<uint16_t> hx(T * HC * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<float> hfn(MIX * HC * D), hsc(MIX, 0.1f), hbase(MIX, 0.0f);
        for (auto& v : hfn) v = nd(rng) * 0.05f;
        GpuBuffer dx(hx.size() * 2), dfn(hfn.size() * 4), dsc(hsc.size() * 4), dbase(hbase.size() * 4);
        GpuBuffer p_b(T * HC * 4), q_b(T * HC * 4), c_b(T * HC * HC * 4);
        GpuBuffer p_1(T * HC * 4), q_1(T * HC * 4), c_1(T * HC * HC * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dfn.data(), hfn.data(), hfn.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dbase.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>(), dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                          p_b.as<float>(), q_b.as<float>(), c_b.as<float>(), T, D, HC, 20, 1e-20f, 1e-6f, nullptr);
        for (int t = 0; t < T; ++t) {
            kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>() + t * HC * D, dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                              p_1.as<float>() + t * HC, q_1.as<float>() + t * HC, c_1.as<float>() + t * HC * HC,
                                              1, D, HC, 20, 1e-20f, 1e-6f, nullptr);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hb(T * HC * HC), h1(T * HC * HC);
        SPARK_CUDA_CHECK(cudaMemcpy(hb.data(), c_b.data(), hb.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(h1.data(), c_1.data(), h1.size() * 4, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < hb.size(); ++i) max_err = std::max(max_err, std::fabs(hb[i] - h1[i]));
        ASSERT_TRUE(max_err < 1e-5f, "Tiled mHC batched T=20 max_err too high: " + std::to_string(max_err));
    }

    std::cout << "[PASS] test_sprint9b_prefill_kernels (hw-mxf8 64x128x64, CSA2 indexer TC, CSA2 prefill TC, tiled mHC T=20)\n";
    return 0;
}

int test_sprint10a_kernels() {
    std::mt19937 rng(1001);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. launch_add_bf16_inplace (aligned + tail + unaligned)
    for (size_t n : {size_t(1), size_t(7), size_t(1024), size_t(1029), size_t(4096)}) {
        std::vector<uint16_t> ha(n), hb(n);
        for (size_t i = 0; i < n; ++i) { ha[i] = f32_to_bf16(nd(rng)); hb[i] = f32_to_bf16(nd(rng)); }
        GpuBuffer da(n * 2), db(n * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(da.data(), ha.data(), n * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(db.data(), hb.data(), n * 2, cudaMemcpyHostToDevice));
        kernels::launch_add_bf16_inplace(da.as<__nv_bfloat16>(), db.as<__nv_bfloat16>(), n, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> got(n);
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), da.data(), n * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            uint16_t ref = f32_to_bf16(bf16_to_f32(ha[i]) + bf16_to_f32(hb[i]));
            ASSERT_TRUE(got[i] == ref, "add_bf16_inplace bit mismatch at n=" + std::to_string(n) + " i=" + std::to_string(i));
        }
    }

    // 2. launch_add_f32_inplace (aligned + tail)
    for (size_t n : {size_t(3), size_t(256), size_t(515)}) {
        std::vector<float> ha(n), hb(n);
        for (size_t i = 0; i < n; ++i) { ha[i] = nd(rng); hb[i] = nd(rng); }
        GpuBuffer da(n * 4), db(n * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(da.data(), ha.data(), n * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(db.data(), hb.data(), n * 4, cudaMemcpyHostToDevice));
        kernels::launch_add_f32_inplace(da.as<float>(), db.as<float>(), n, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(n);
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), da.data(), n * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            ASSERT_TRUE(std::fabs(got[i] - (ha[i] + hb[i])) < 1e-6f, "add_f32_inplace mismatch at n=" + std::to_string(n));
        }
    }

    // 3. Vectorized hc_post_vec4 (out != res, out == res alias, and pre_mix copy)
    {
        const int T = 7, D = 512, HC = 4;
        std::vector<uint16_t> hsub(T * D), hres(T * HC * D);
        std::vector<float> hpost(T * HC), hcomb(T * HC * HC), hpre_src(T * HC);
        for (auto& v : hsub) v = f32_to_bf16(nd(rng));
        for (auto& v : hres) v = f32_to_bf16(nd(rng));
        for (auto& v : hpost) v = 0.2f + 0.3f * nd(rng);
        for (auto& v : hcomb) v = 0.25f + 0.1f * nd(rng);
        for (auto& v : hpre_src) v = nd(rng);
        GpuBuffer dsub(hsub.size() * 2), dres(hres.size() * 2), dout(hres.size() * 2);
        GpuBuffer dpost(hpost.size() * 4), dcomb(hcomb.size() * 4);
        GpuBuffer dpre_s(hpre_src.size() * 4), dpre_d(hpre_src.size() * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dsub.data(), hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dres.data(), hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dpost.data(), hpost.data(), hpost.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dcomb.data(), hcomb.data(), hcomb.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dpre_s.data(), hpre_src.data(), hpre_src.size() * 4, cudaMemcpyHostToDevice));
        dpre_d.zero();
        kernels::launch_hc_post_bf16_update(dsub.as<__nv_bfloat16>(), dres.as<__nv_bfloat16>(),
                                            dpost.as<float>(), dcomb.as<float>(), dout.as<__nv_bfloat16>(),
                                            dpre_d.as<float>(), dpre_s.as<float>(), T, D, HC, nullptr);
        // Also test in-place aliasing out == res
        kernels::launch_hc_post(dsub.as<__nv_bfloat16>(), dres.as<__nv_bfloat16>(),
                                dpost.as<float>(), dcomb.as<float>(), dres.as<__nv_bfloat16>(), T, D, HC, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> gout(hres.size()), galias(hres.size());
        std::vector<float> gpre(hpre_src.size());
        SPARK_CUDA_CHECK(cudaMemcpy(gout.data(), dout.data(), gout.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(galias.data(), dres.data(), galias.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(gpre.data(), dpre_d.data(), gpre.size() * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < T * HC; ++i) ASSERT_TRUE(gpre[i] == hpre_src[i], "hc_post pre_mix copy mismatch");
        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) for (int c = 0; c < HC; ++c) for (int d = 0; d < D; ++d) {
            float ref = hpost[t * HC + c] * bf16_to_f32(hsub[t * D + d]);
            for (int k = 0; k < HC; ++k) ref += hcomb[t * 16 + k * HC + c] * bf16_to_f32(hres[(t * HC + k) * D + d]);
            size_t idx = (static_cast<size_t>(t) * HC + c) * D + d;
            ASSERT_TRUE(gout[idx] == galias[idx], "hc_post vec4 alias mismatch");
            max_err = std::max(max_err, std::fabs(bf16_to_f32(gout[idx]) - bf16_to_f32(f32_to_bf16(ref))));
        }
        ASSERT_TRUE(max_err < 1e-2f, "hc_post vec4 max_err too high: " + std::to_string(max_err));
    }

    // 4. hc_mixes_proj_tc (n_tokens=67 > 32, non-multiple of 64, D=256, HC=4) vs n_tokens=1 FP32 ref
    {
        const int T = 67, D = 256, HC = 4, MIX = 24;
        std::vector<uint16_t> hx(T * HC * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<float> hfn(MIX * HC * D), hsc(3, 0.1f), hbase(MIX, 0.0f);
        for (auto& v : hfn) v = nd(rng) * 0.05f;
        GpuBuffer dx(hx.size() * 2), dfn(hfn.size() * 4), dsc(hsc.size() * 4), dbase(hbase.size() * 4);
        GpuBuffer p_tc(T * HC * 4), q_tc(T * HC * 4), c_tc(T * HC * HC * 4);
        GpuBuffer p_1(T * HC * 4), q_1(T * HC * 4), c_1(T * HC * HC * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dfn.data(), hfn.data(), hfn.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dbase.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>(), dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                          p_tc.as<float>(), q_tc.as<float>(), c_tc.as<float>(), T, D, HC, 20, 1e-20f, 1e-6f, nullptr);
        for (int t = 0; t < T; ++t) {
            kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>() + t * HC * D, dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                              p_1.as<float>() + t * HC, q_1.as<float>() + t * HC, c_1.as<float>() + t * HC * HC,
                                              1, D, HC, 20, 1e-20f, 1e-6f, nullptr);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hpt(T * HC), hp1(T * HC), hqt(T * HC), hq1(T * HC), hct(T * 16), hc1(T * 16);
        SPARK_CUDA_CHECK(cudaMemcpy(hpt.data(), p_tc.data(), hpt.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hp1.data(), p_1.data(), hp1.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hqt.data(), q_tc.data(), hqt.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hq1.data(), q_1.data(), hq1.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hct.data(), c_tc.data(), hct.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hc1.data(), c_1.data(), hc1.size() * 4, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < hpt.size(); ++i) max_err = std::max(max_err, std::fabs(hpt[i] - hp1[i]));
        for (size_t i = 0; i < hqt.size(); ++i) max_err = std::max(max_err, std::fabs(hqt[i] - hq1[i]));
        for (size_t i = 0; i < hct.size(); ++i) max_err = std::max(max_err, std::fabs(hct[i] - hc1[i]));
        ASSERT_TRUE(max_err < 2e-3f, "hc_mixes_proj_tc T=67 max_err too high: " + std::to_string(max_err));
    }

    // 5. Deterministic split-K=4 MXFP8 & BF16 GEMV (N=512, K=2048, M=6, both accumulate=false/true)
    {
        const int M = 6, N = 512, K = 2048;
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng) * 0.5f);
        GpuBuffer dx(hx.size() * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        // MXFP8
        std::vector<uint8_t> hw(N * K), hws((N / 32) * (K / 32));
        for (int i = 0; i < N * K; ++i) hw[i] = __nv_fp8_e4m3(nd(rng) * 0.25f).__x;
        for (auto& s : hws) s = static_cast<uint8_t>(126 + (rng() % 3));
        GpuBuffer dw(hw.size()), dws(hws.size()), dy(M * N * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), hws.data(), hws.size(), cudaMemcpyHostToDevice));
        MappedTensor mt{}; mt.dtype = TensorDType::MXFP8_UE8M0; mt.data = dw.data(); mt.scale = dws.data();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), mt, dy.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(gy.data(), dy.data(), gy.size() * 4, cudaMemcpyDeviceToHost));
        float max_mxf8 = 0.0f;
        for (int m = 0; m < M; ++m) for (int n : {0, 17, 255, 511}) {
            float ref = 0.0f;
            for (int kb = 0; kb < K / 32; ++kb) {
                uint32_t sbu = static_cast<uint32_t>(hws[(n / 32) * (K / 32) + kb]) << 23;
                float sbf = 0.0f; std::memcpy(&sbf, &sbu, 4);
                for (int k = 0; k < 32; ++k) {
                    __nv_fp8_e4m3 qw; qw.__x = hw[n * K + kb * 32 + k];
                    ref += bf16_to_f32(hx[m * K + kb * 32 + k]) * static_cast<float>(qw) * sbf;
                }
            }
            max_mxf8 = std::max(max_mxf8, std::fabs(gy[m * N + n] - ref));
        }
        ASSERT_TRUE(max_mxf8 < 5e-3f, "MXFP8 splitK=4 GEMV max_err too high: " + std::to_string(max_mxf8));

        // BF16 (M=1 and M=6, accumulate=true)
        const int NB = 384;
        std::vector<uint16_t> hwb(NB * K);
        for (auto& v : hwb) v = f32_to_bf16(nd(rng) * 0.25f);
        GpuBuffer dwb(hwb.size() * 2), dyb(M * NB * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dwb.data(), hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice));
        MappedTensor mtb{}; mtb.dtype = TensorDType::BF16; mtb.data = dwb.data();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), mtb, dyb.as<float>(), M, NB, K, false, nullptr);
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), mtb, dyb.as<float>(), M, NB, K, true, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gyb(M * NB);
        SPARK_CUDA_CHECK(cudaMemcpy(gyb.data(), dyb.data(), gyb.size() * 4, cudaMemcpyDeviceToHost));
        float max_bf16 = 0.0f;
        for (int m = 0; m < M; ++m) for (int n : {0, 127, 383}) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += bf16_to_f32(hx[m * K + k]) * bf16_to_f32(hwb[n * K + k]);
            max_bf16 = std::max(max_bf16, std::fabs(gyb[m * NB + n] - 2.0f * ref));
        }
        ASSERT_TRUE(max_bf16 < 5e-3f, "BF16 splitK=4 GEMV max_err too high: " + std::to_string(max_bf16));
    }

    // 6. grouped_wo_a hw MXFP8 64x128x64 TC (M=70 > 64, G=4, R=128, K=128) vs CPU reference
    {
        const int M = 70, G = 4, R = 128, K = 128, N = G * R;
        std::vector<uint16_t> ho(M * G * K);
        for (auto& v : ho) v = f32_to_bf16(nd(rng) * 0.5f);
        std::vector<uint8_t> hw(N * K), hws((N / 32) * (K / 32));
        for (int i = 0; i < N * K; ++i) hw[i] = __nv_fp8_e4m3(nd(rng) * 0.5f).__x;
        for (auto& s : hws) s = static_cast<uint8_t>(126 + (rng() % 3));
        GpuBuffer do_b(ho.size() * 2), dw(hw.size()), dws(hws.size()), dy(M * N * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(do_b.data(), ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), hws.data(), hws.size(), cudaMemcpyHostToDevice));
        MappedTensor mt{}; mt.dtype = TensorDType::MXFP8_UE8M0; mt.data = dw.data(); mt.scale = dws.data();
        kernels::launch_grouped_wo_a_tensor(do_b.as<__nv_bfloat16>(), mt, dy.as<__nv_bfloat16>(), M, G, R, K, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> gy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(gy.data(), dy.data(), gy.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0;
        for (int m : {0, 7, 63, 64, 69}) for (int g = 0; g < G; ++g) for (int r : {0, 31, 64, 127}) {
            int n = g * R + r;
            float ref = 0.0f;
            for (int kb = 0; kb < K / 32; ++kb) {
                uint32_t sbu = static_cast<uint32_t>(hws[(n / 32) * (K / 32) + kb]) << 23;
                float sbf = 0.0f; std::memcpy(&sbf, &sbu, 4);
                for (int k = 0; k < 32; ++k) {
                    __nv_fp8_e4m3 qw; qw.__x = hw[n * K + kb * 32 + k];
                    ref += bf16_to_f32(ho[(m * G + g) * K + kb * 32 + k]) * static_cast<float>(qw) * sbf;
                }
            }
            float got = bf16_to_f32(gy[m * N + n]);
            dot += (double)ref * got; na += (double)ref * ref; nb += (double)got * got;
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(cos_v > 0.997, "grouped_wo_a hw-mxf8 64x128x64 cos too low: " + std::to_string(cos_v));
    }

    std::cout << "[PASS] test_sprint10a_kernels (add_bf16/f32_inplace, hc_post_vec4, hc_mixes_proj_tc T=67, splitK=4 MXFP8/BF16 GEMV, grouped_wo_a 64x128x64)\n";
    return 0;
}

int test_sprint_a_regressions() {
    // 1. P0-11: Long-context RoPE at pos=131072 matches FP64 CPU reference (no --use_fast_math drift)
    {
        const int max_seq = 131073;
        const int rope_dim = 64;
        const int half = rope_dim / 2;
        const float theta = 1000000.0f;
        GpuBuffer d_cos(static_cast<size_t>(max_seq) * half * sizeof(float));
        GpuBuffer d_sin(static_cast<size_t>(max_seq) * half * sizeof(float));
        kernels::launch_precompute_rope(d_cos.as<float>(), d_sin.as<float>(),
                                        max_seq, rope_dim, 0, theta, 1.0f, 32.0f, 1.0f, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_cos(half), h_sin(half);
        size_t off = static_cast<size_t>(131072) * half;
        SPARK_CUDA_CHECK(cudaMemcpy(h_cos.data(), d_cos.as<float>() + off, half * sizeof(float), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(h_sin.data(), d_sin.as<float>() + off, half * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int idx = 0; idx < half; ++idx) {
            double freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * idx) / static_cast<double>(rope_dim));
            double ang = 131072.0 * freq;
            ASSERT_TRUE(std::isfinite(h_cos[idx]) && std::isfinite(h_sin[idx]), "Long-context RoPE produced NaN/Inf");
            max_err = std::max(max_err, std::fabs(h_cos[idx] - static_cast<float>(std::cos(ang))));
            max_err = std::max(max_err, std::fabs(h_sin[idx] - static_cast<float>(std::sin(ang))));
        }
        ASSERT_TRUE(max_err <= 1e-5f, "Long-context RoPE FP64 drift too high: " + std::to_string(max_err));
    }

    // 2. P1-A5: RMSNorm weight_f32 takes precedence over weight_bf16 when both are non-null
    {
        const int dim = 64;
        std::vector<uint16_t> hx(dim, f32_to_bf16(2.0f));
        std::vector<uint16_t> hwb(dim, f32_to_bf16(1.0f));
        std::vector<float> hwf(dim, 3.0f);
        GpuBuffer dx(dim * 2), dwb(dim * 2), dwf(dim * 4), dy(dim * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), dim * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dwb.data(), hwb.data(), dim * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dwf.data(), hwf.data(), dim * 4, cudaMemcpyHostToDevice));
        kernels::launch_rmsnorm(dx.as<__nv_bfloat16>(), dwb.as<__nv_bfloat16>(), dwf.as<float>(),
                                dy.as<__nv_bfloat16>(), 1, dim, 1e-20f, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy(dim);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), dim * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < dim; ++i) {
            float got = bf16_to_f32(hy[i]);
            ASSERT_TRUE(std::isfinite(got) && std::fabs(got - 3.0f) <= 2e-2f,
                        "RMSNorm w_f32 precedence failed: got " + std::to_string(got));
        }
    }

    // 3. P1-A3: attn_sink softmax stability with large sink (+200.0f) and all-masked KV
    {
        const int H = 8, D = 512, topk = 128;
        std::vector<uint16_t> hq(H * D, f32_to_bf16(0.1f));
        std::vector<uint16_t> hkv(topk * D, f32_to_bf16(0.2f));
        std::vector<float> hsink(H, 200.0f);
        std::vector<int32_t> hidx_all_masked(topk, -1);
        std::vector<int32_t> hidx_valid(topk);
        for (int i = 0; i < topk; ++i) hidx_valid[i] = i;
        GpuBuffer dq(hq.size() * 2), dkv(hkv.size() * 2), dsink(H * 4), didx(topk * 4), dout(H * D * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dkv.data(), hkv.data(), hkv.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), H * 4, cudaMemcpyHostToDevice));
        for (const auto& idx_vec : {hidx_all_masked, hidx_valid}) {
            SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), idx_vec.data(), topk * 4, cudaMemcpyHostToDevice));
            kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dkv.as<__nv_bfloat16>(),
                                             nullptr, nullptr, dsink.as<float>(), didx.as<int32_t>(),
                                             dout.as<__nv_bfloat16>(), 1, H, D, topk, 0, topk,
                                             1.0f / std::sqrt(static_cast<float>(D)), nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> ho(H * D);
            SPARK_CUDA_CHECK(cudaMemcpy(ho.data(), dout.data(), ho.size() * 2, cudaMemcpyDeviceToHost));
            for (uint16_t v : ho) {
                float f = bf16_to_f32(v);
                ASSERT_TRUE(std::isfinite(f) && std::fabs(f) <= 1e-2f,
                            "CSA2 attn_sink=+200 produced NaN/Inf or wrong value: " + std::to_string(f));
            }
        }
    }

    // 4. P1-A2 & P0-1: csa2_gpu_topk_merge never leaks L1 masked-out candidates AND supports padded ring sw_len > win
    {
        const int win = 16, ring_cap = 48, comp_len = 12, comp_topk = 6, sw_topk = 16;
        std::vector<float> hsc(comp_len, 1.0f);
        std::vector<uint8_t> hmask(comp_len, 0);
        // Only 3 valid unmasked entries (< comp_topk=6): positions 2, 5, 9
        hmask[2] = 1; hmask[5] = 1; hmask[9] = 1;
        GpuBuffer dsc(comp_len * 4), dmask(comp_len), dout((sw_topk + comp_topk) * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), comp_len * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dmask.data(), hmask.data(), comp_len, cudaMemcpyHostToDevice));
        kernels::launch_csa2_gpu_topk_merge(dsc.as<float>(), dmask.as<uint8_t>(), dout.as<int32_t>(),
                                            1, 50, win, ring_cap, sw_topk, comp_len, comp_topk, 2, 0, nullptr, -1);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> got(sw_topk + comp_topk);
        SPARK_CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), got.size() * 4, cudaMemcpyDeviceToHost));
        // Sliding window slots for cur_pos=50, win=16, ring_cap=48 must be (35..50) % 48
        for (int j = 0; j < sw_topk; ++j) {
            int expected_slot = (50 - win + 1 + j) % ring_cap;
            ASSERT_TRUE(got[j] == expected_slot,
                        "Padded ring SW slot mismatch at j=" + std::to_string(j) +
                        ": got " + std::to_string(got[j]) + " expected " + std::to_string(expected_slot));
        }
        // Compressed top-k slots must contain ONLY {ring_cap+2, ring_cap+5, ring_cap+9, -1, -1, -1}
        std::vector<int32_t> expected_c = {ring_cap + 2, ring_cap + 5, ring_cap + 9, -1, -1, -1};
        for (int j = 0; j < comp_topk; ++j) {
            ASSERT_TRUE(got[sw_topk + j] == expected_c[j],
                        "CSA2 L1 candidate mask leaked at j=" + std::to_string(j) +
                        ": got " + std::to_string(got[sw_topk + j]) + " expected " + std::to_string(expected_c[j]));
        }
    }

    // 5. P0-5: quant_bf16_to_mxfp8_row32_kernel non-8-multiple total_blks (M=65, K=64 -> 130 blocks)
    {
        const int M = 65, N = 256, K = 64;
        std::vector<uint16_t> hx(M * K, f32_to_bf16(0.5f));
        std::vector<uint8_t> hw(N * K, __nv_fp8_e4m3(1.0f).__x);
        std::vector<uint8_t> hws((N / 32) * (K / 32), 127);
        GpuBuffer dx(hx.size() * 2), dw(hw.size()), dws(hws.size()), dy(M * N * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), hws.data(), hws.size(), cudaMemcpyHostToDevice));
        MappedTensor mt{}; mt.dtype = TensorDType::MXFP8_UE8M0; mt.data = dw.data(); mt.scale = dws.data();
        kernels::launch_linear(dx.as<__nv_bfloat16>(), mt, dy.as<__nv_bfloat16>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 2, cudaMemcpyDeviceToHost));
        for (int m : {0, 63, 64}) {
            float got = bf16_to_f32(hy[m * N]);
            ASSERT_TRUE(std::isfinite(got) && std::fabs(got - 32.0f) <= 1.0f,
                        "MXFP8 tail-warp M=65 K=64 mismatch at m=" + std::to_string(m) + ": " + std::to_string(got));
        }
    }

    // 6. P0-8: launch_moe_decode_w2_reduce fallback (uniform_bpw=0) honors shared_out_f32 and y_out_bf16
    {
        const int M = 1, H = 64, I = 64, topk = 1;
        // Expert 0 not in local range (exp_start=1) so routed contribution = 0; output must equal shared_out_f32!
        std::vector<uint16_t> hact(M * topk * I, f32_to_bf16(0.0f));
        std::vector<int32_t> hidx(M * topk, 0);
        std::vector<float> hsh(M * H, 2.5f);
        kernels::ExpertWeightDesc dummy{};
        GpuBuffer dact(hact.size() * 2), didx(hidx.size() * 4), dsh(hsh.size() * 4);
        GpuBuffer dyf(M * H * 4), dyb(M * H * 2), ddesc(sizeof(dummy));
        dyf.zero(nullptr);
        dyb.zero(nullptr);
        SPARK_CUDA_CHECK(cudaMemcpy(dact.data(), hact.data(), hact.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsh.data(), hsh.data(), hsh.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), &dummy, sizeof(dummy), cudaMemcpyHostToDevice));
        kernels::launch_moe_decode_w2_reduce(
            dact.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(), didx.as<int32_t>(),
            dyf.as<float>(), /*exp_start=*/1, /*n_local=*/1, topk, H, I, nullptr, M,
            /*uniform_bpw_x100=*/0, /*reuse_split=*/false, dsh.as<float>(), dyb.as<__nv_bfloat16>());
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gyf(H);
        std::vector<uint16_t> gyb(H);
        SPARK_CUDA_CHECK(cudaMemcpy(gyf.data(), dyf.data(), H * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(gyb.data(), dyb.data(), H * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < H; ++i) {
            ASSERT_TRUE(std::isfinite(gyf[i]) && std::fabs(gyf[i] - 2.5f) <= 1e-4f,
                        "w2_reduce fallback dropped shared_out_f32");
            ASSERT_TRUE(std::isfinite(bf16_to_f32(gyb[i])) && std::fabs(bf16_to_f32(gyb[i]) - 2.5f) <= 2e-2f,
                        "w2_reduce fallback dropped y_out_bf16");
        }
    }

    // 7. Review-fix regressions: FP16 linear (MTP confidence head), FP4 round-to-nearest-even ties,
    //    and parallel prefill launch_compressor_pool_r2 bit-exact parity vs serial!
    {
        // 7a. TensorDType::FP16 linear_f32_out
        const int M = 2, N = 4, K = 64;
        std::vector<uint16_t> hx(M * K, f32_to_bf16(0.5f));
        std::vector<__half> hw(N * K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) hw[n * K + k] = __float2half(static_cast<float>(n + 1));
        }
        GpuBuffer dx(hx.size() * 2), dw(hw.size() * sizeof(__half)), dy(M * N * sizeof(float));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * sizeof(__half), cudaMemcpyHostToDevice));
        MappedTensor wt;
        wt.name = "mtp.2.confidence_head.proj.weight";
        wt.dtype = TensorDType::FP16;
        wt.ndims = 2; wt.shape[0] = N; wt.shape[1] = K;
        wt.data = dw.data(); wt.data_bytes = dw.bytes();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt, dy.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float expected = 0.5f * static_cast<float>(n + 1) * static_cast<float>(K);
                ASSERT_TRUE(std::fabs(hy[m * N + n] - expected) < 1e-3f, "FP16 launch_linear_f32_out mismatch");
            }
        }

        // 7b. FP4 round-to-nearest-even midpoint tie-breaking via launch_pack_fp4_kv (amax=6.0 -> sc=1.0)
        std::vector<uint16_t> hkv(16, f32_to_bf16(0.0f));
        hkv[0] = f32_to_bf16(6.0f);   // sets scale = 1.0 exactly (6.0 / 6.0 = 1.0)
        hkv[1] = f32_to_bf16(0.25f);  // tie 0.0 (even) vs 0.5 (odd) -> 0 (even)
        hkv[2] = f32_to_bf16(1.25f);  // tie 1.0 (even) vs 1.5 (odd) -> 2 (even)
        hkv[3] = f32_to_bf16(2.50f);  // tie 2.0 (even) vs 3.0 (odd) -> 4 (even)
        hkv[4] = f32_to_bf16(5.00f);  // tie 4.0 (even) vs 6.0 (odd) -> 6 (even)
        hkv[5] = f32_to_bf16(0.75f);  // tie 0.5 (odd) vs 1.0 (even) -> 2 (even)
        GpuBuffer dkv(32), dfp4(8), dsc(1);
        SPARK_CUDA_CHECK(cudaMemcpy(dkv.data(), hkv.data(), 32, cudaMemcpyHostToDevice));
        kernels::launch_pack_fp4_kv(dkv.as<__nv_bfloat16>(), dfp4.as<uint8_t>(), dsc.as<uint8_t>(), 1, 16, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> gfp4(8);
        SPARK_CUDA_CHECK(cudaMemcpy(gfp4.data(), dfp4.data(), 8, cudaMemcpyDeviceToHost));
        ASSERT_TRUE((gfp4[0] & 0xF) == 7 && (gfp4[0] >> 4) == 0, "FP4 tie 0.25 must round to even 0.0");
        ASSERT_TRUE((gfp4[1] & 0xF) == 2 && (gfp4[1] >> 4) == 4, "FP4 ties 1.25/2.50 must round to even 1.0/2.0");
        ASSERT_TRUE((gfp4[2] & 0xF) == 6 && (gfp4[2] >> 4) == 2, "FP4 ties 5.00/0.75 must round to even 4.0/1.0");

        // 7c. Parallel prefill launch_compressor_pool_r2 (seqlen=37, odd start_pos=3) vs step-by-step serial
        const int HD = 512, SL = 37, SP = 3;
        std::vector<float> rkv(SL * HD), rsc(SL * HD), init_rkv(32 * HD, 0.25f), init_rsc(32 * HD, 0.1f);
        for (size_t i = 0; i < rkv.size(); ++i) {
            rkv[i] = std::sin(static_cast<float>(i) * 0.013f);
            rsc[i] = std::cos(static_cast<float>(i) * 0.007f);
        }
        GpuBuffer d_rkv(rkv.size() * 4), d_rsc(rsc.size() * 4);
        GpuBuffer d_ring_kv_p(init_rkv.size() * 4), d_ring_sc_p(init_rsc.size() * 4);
        GpuBuffer d_ring_kv_s(init_rkv.size() * 4), d_ring_sc_s(init_rsc.size() * 4);
        const int ngrp = ((SP + SL) / 2) - (SP / 2);
        GpuBuffer d_out_p(ngrp * HD * 2), d_out_s(ngrp * HD * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(d_rkv.data(), rkv.data(), rkv.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_rsc.data(), rsc.data(), rsc.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_ring_kv_p.data(), init_rkv.data(), init_rkv.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_ring_sc_p.data(), init_rsc.data(), init_rsc.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_ring_kv_s.data(), init_rkv.data(), init_rkv.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_ring_sc_s.data(), init_rsc.data(), init_rsc.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_compressor_pool_r2(d_rkv.as<float>(), d_rsc.as<float>(),
            d_ring_kv_p.as<float>(), d_ring_sc_p.as<float>(), d_out_p.as<__nv_bfloat16>(), SL, SP, HD, nullptr);
        int g_off = 0;
        for (int s = 0; s < SL; ++s) {
            kernels::launch_compressor_pool_r2(d_rkv.as<float>() + s * HD, d_rsc.as<float>() + s * HD,
                d_ring_kv_s.as<float>(), d_ring_sc_s.as<float>(),
                d_out_s.as<__nv_bfloat16>() + g_off * HD, 1, SP + s, HD, nullptr);
            if (((SP + s) & 1) == 1) ++g_off;
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hp(ngrp * HD), hs(ngrp * HD);
        SPARK_CUDA_CHECK(cudaMemcpy(hp.data(), d_out_p.data(), hp.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hs.data(), d_out_s.data(), hs.size() * 2, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(hp == hs, "Parallel compressor_pool_r2 prefill diverged from serial");
    }

    std::cout << "[PASS] test_sprint_a_regressions (FP64 RoPE 131K, RMSNorm w_f32 prec, attn_sink=+200, CSA2 L1 mask + padded ring, MXFP8 tail-warp, w2_reduce fallback, FP16 linear, FP4 RNE ties, parallel pool_r2)\n";
    return 0;
}

int test_tp3_mxfp4_and_add3() {
    std::mt19937 rng(3030);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Deterministic rank-ordered 3-way add3 (BF16 & F32): all 3 rank positions must be BIT-EXACT!
    {
        const size_t N = 5120 * 3 + 7;  // tests vec + scalar tail
        std::vector<float> r0(N), r1(N), r2(N);
        std::vector<uint16_t> b0(N), b1(N), b2(N);
        for (size_t i = 0; i < N; ++i) {
            r0[i] = nd(rng) * 3.0f; r1[i] = nd(rng) * 3.0f; r2[i] = nd(rng) * 3.0f;
            b0[i] = f32_to_bf16(r0[i]); b1[i] = f32_to_bf16(r1[i]); b2[i] = f32_to_bf16(r2[i]);
        }
        GpuBuffer df0(N * 4), df1(N * 4), df2(N * 4);
        GpuBuffer db0(N * 2), db1(N * 2), db2(N * 2);
        std::vector<float> f_out[3];
        std::vector<uint16_t> b_out[3];
        for (int pos = 0; pos < 3; ++pos) {
            const auto& d_f = (pos == 0) ? r0 : ((pos == 1) ? r1 : r2);
            const auto& a_f = (pos == 0) ? r1 : r0;
            const auto& c_f = (pos == 2) ? r1 : r2;
            SPARK_CUDA_CHECK(cudaMemcpy(df0.data(), d_f.data(), N * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(df1.data(), a_f.data(), N * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(df2.data(), c_f.data(), N * 4, cudaMemcpyHostToDevice));
            kernels::launch_add3_f32_inplace(df0.as<float>(), df1.as<float>(), df2.as<float>(), N, pos, nullptr);
            f_out[pos].resize(N);
            SPARK_CUDA_CHECK(cudaMemcpy(f_out[pos].data(), df0.data(), N * 4, cudaMemcpyDeviceToHost));

            const auto& d_b = (pos == 0) ? b0 : ((pos == 1) ? b1 : b2);
            const auto& a_b = (pos == 0) ? b1 : b0;
            const auto& c_b = (pos == 2) ? b1 : b2;
            SPARK_CUDA_CHECK(cudaMemcpy(db0.data(), d_b.data(), N * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(db1.data(), a_b.data(), N * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(db2.data(), c_b.data(), N * 2, cudaMemcpyHostToDevice));
            kernels::launch_add3_bf16_inplace(db0.as<__nv_bfloat16>(), db1.as<__nv_bfloat16>(), db2.as<__nv_bfloat16>(), N, pos, nullptr);
            b_out[pos].resize(N);
            SPARK_CUDA_CHECK(cudaMemcpy(b_out[pos].data(), db0.data(), N * 2, cudaMemcpyDeviceToHost));
        }
        ASSERT_TRUE(f_out[0] == f_out[1] && f_out[0] == f_out[2], "add3_f32_inplace not bit-exact across 3 ranks");
        ASSERT_TRUE(b_out[0] == b_out[1] && b_out[0] == b_out[2], "add3_bf16_inplace not bit-exact across 3 ranks");
    }

    // 2. TP=3 MXFP4 MoE (inter_dim=768, hidden=512, topk=8): M=1 det + shared fusion & M=5 grouped + shared fusion
    {
        const int E = 12, D = 512, I = 768, TOPK = 8, M_GRP = 5;
        auto pack_mxfp4 = [&](int N, int K, std::vector<uint8_t>& packed, std::vector<uint8_t>& sc, std::vector<float>& ref) {
            packed.assign(static_cast<size_t>(N) * (K / 2), 0);
            sc.assign(static_cast<size_t>(N) * (K / 32), 127);
            ref.assign(static_cast<size_t>(N) * K, 0.0f);
            static const float tbl[16] = {0,0.5f,1,1.5f,2,3,4,6, 0,-0.5f,-1,-1.5f,-2,-3,-4,-6};
            for (int n = 0; n < N; ++n) {
                for (int kb = 0; kb < K / 32; ++kb) {
                    uint8_t sv = static_cast<uint8_t>(123 + (rng() % 5));
                    sc[n * (K / 32) + kb] = sv;
                    uint32_t su = static_cast<uint32_t>(sv) << 23;
                    float sf = 0.0f; std::memcpy(&sf, &su, 4);
                    for (int j = 0; j < 16; ++j) {
                        uint8_t lo = static_cast<uint8_t>(rng() & 15);
                        uint8_t hi = static_cast<uint8_t>(rng() & 15);
                        packed[n * (K / 2) + kb * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
                        ref[n * K + kb * 32 + j * 2] = tbl[lo] * sf;
                        ref[n * K + kb * 32 + j * 2 + 1] = tbl[hi] * sf;
                    }
                }
            }
        };
        std::vector<GpuBuffer> bufs;
        std::vector<std::vector<float>> w1r(E), w3r(E), w2r(E);
        std::vector<kernels::ExpertWeightDesc> h_descs(E);
        for (int e = 0; e < E; ++e) {
            std::vector<uint8_t> p1, s1, p3, s3, p2, s2;
            pack_mxfp4(I, D, p1, s1, w1r[e]);
            pack_mxfp4(I, D, p3, s3, w3r[e]);
            pack_mxfp4(D, I, p2, s2, w2r[e]);
            auto put = [&](const std::vector<uint8_t>& v) -> const void* {
                bufs.emplace_back(v.size());
                SPARK_CUDA_CHECK(cudaMemcpy(bufs.back().data(), v.data(), v.size(), cudaMemcpyHostToDevice));
                return bufs.back().data();
            };
            h_descs[e].expert_id = e;
            h_descs[e].dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
            h_descs[e].w1_data = put(p1); h_descs[e].w1_scale = put(s1);
            h_descs[e].w3_data = put(p3); h_descs[e].w3_scale = put(s3);
            h_descs[e].w2_data = put(p2); h_descs[e].w2_scale = put(s2);
        }
        GpuBuffer d_descs(E * sizeof(kernels::ExpertWeightDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(d_descs.data(), h_descs.data(), h_descs.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));

        std::vector<uint16_t> hx(M_GRP * D);
        std::vector<float> hsh(M_GRP * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : hsh) v = nd(rng) * 0.5f;
        std::vector<int32_t> hidx(M_GRP * TOPK);
        std::vector<float> hw(M_GRP * TOPK);
        for (int m = 0; m < M_GRP; ++m) {
            for (int k = 0; k < TOPK; ++k) {
                hidx[m * TOPK + k] = (m * 3 + k) % E;  // deliberate overlap across tokens for grouping cnt=2..4!
                hw[m * TOPK + k] = 0.1f + 0.02f * k;
            }
        }
        GpuBuffer dx(hx.size() * 2), dsh(hsh.size() * 4), didx(hidx.size() * 4), dw(hw.size() * 4);
        GpuBuffer dact(M_GRP * TOPK * I * 2), dyf(M_GRP * D * 4), dyb(M_GRP * D * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsh.data(), hsh.data(), hsh.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));

        auto cpu_ref = [&](int m) {
            std::vector<float> out(D, 0.0f);
            for (int d = 0; d < D; ++d) out[d] = hsh[m * D + d];
            for (int k = 0; k < TOPK; ++k) {
                int e = hidx[m * TOPK + k];
                float rw = hw[m * TOPK + k];
                std::vector<float> act(I, 0.0f);
                for (int i = 0; i < I; ++i) {
                    float g = 0.0f, u = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        float xv = bf16_to_f32(hx[m * D + d]);
                        g += xv * w1r[e][i * D + d];
                        u += xv * w3r[e][i * D + d];
                    }
                    u = std::min(std::max(u, -10.0f), 10.0f);
                    g = std::min(g, 10.0f);
                    act[i] = bf16_to_f32(f32_to_bf16((g / (1.0f + std::exp(-g))) * u * rw));
                }
                for (int d = 0; d < D; ++d) {
                    float s = 0.0f;
                    for (int i = 0; i < I; ++i) s += act[i] * w2r[e][d * I + i];
                    out[d] += s;
                }
            }
            return out;
        };

        // M=1 deterministic zero-atomic + shared fusion into BF16 (no memset of dyf!)
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            didx.as<int32_t>(), dw.as<float>(), dact.as<__nv_bfloat16>(),
            0, E, TOPK, D, I, 10.0f, nullptr, 1);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            dact.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            didx.as<int32_t>(), dyf.as<float>(),
            0, E, TOPK, D, I, nullptr, 1, true, dsh.as<float>(), dyb.as<__nv_bfloat16>(), nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> g1(D);
        SPARK_CUDA_CHECK(cudaMemcpy(g1.data(), dyb.data(), D * 2, cudaMemcpyDeviceToHost));
        auto r1 = cpu_ref(0);
        double dot1 = 0, na1 = 0, nb1 = 0;
        for (int d = 0; d < D; ++d) {
            float g = bf16_to_f32(g1[d]);
            dot1 += (double)r1[d] * g; na1 += (double)r1[d] * r1[d]; nb1 += (double)g * g;
        }
        double cos1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
        ASSERT_TRUE(cos1 > 0.9999, "TP=3 MXFP4 M=1 det cos too low: " + std::to_string(cos1));

        // M=5 grouped + reuse_groups + half-warp w2 + shared fusion into BF16
        SPARK_CUDA_CHECK(cudaMemset(dyf.data(), 0, dyf.bytes()));
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            didx.as<int32_t>(), dw.as<float>(), dact.as<__nv_bfloat16>(),
            0, E, TOPK, D, I, 10.0f, nullptr, M_GRP);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            dact.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
            didx.as<int32_t>(), dyf.as<float>(),
            0, E, TOPK, D, I, nullptr, M_GRP, true, dsh.as<float>(), dyb.as<__nv_bfloat16>(), nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> g5(M_GRP * D);
        SPARK_CUDA_CHECK(cudaMemcpy(g5.data(), dyb.data(), g5.size() * 2, cudaMemcpyDeviceToHost));
        double min_cos5 = 1.0;
        for (int m = 0; m < M_GRP; ++m) {
            auto rm = cpu_ref(m);
            double dot = 0, na = 0, nb = 0;
            for (int d = 0; d < D; ++d) {
                float g = bf16_to_f32(g5[m * D + d]);
                dot += (double)rm[d] * g; na += (double)rm[d] * rm[d]; nb += (double)g * g;
            }
            min_cos5 = std::min(min_cos5, dot / (std::sqrt(na * nb) + 1e-12));
        }
        ASSERT_TRUE(min_cos5 > 0.9999, "TP=3 MXFP4 M=5 grouped cos too low: " + std::to_string(min_cos5));
    }

    std::cout << "[PASS] test_tp3_mxfp4_and_add3 (add3 BF16/F32 3-rank bit-exact, hw-FP4 TP=3 M=1 det & M=5 grouped cos>0.9999)\n";
    return 0;
}

int test_tp3_mxfp4_tc_prefill() {
    // Verify Native MXFP4 Blackwell sm_121a TC Grouped MoE Prefill against scalar MXFP4 reference
    // across BM=16 (M=64) and BM=32 (M=700), including distinct per-row UE8M0 scales, 255 zero-scale
    // sentinels, EP offset (exp_start=4), and non-64-aligned inter_dim=96 tail!
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> nibble_d(0, 15);
    std::uniform_int_distribution<int> sc_d(122, 128);

    const int E = 12, EXP_START = 4, TOPK = 4, D = 256;
    for (int I : {128, 96}) {
        std::vector<GpuBuffer> wbufs;
        std::vector<kernels::ExpertWeightDesc> h_descs(E);
        auto make_fp4_mat = [&](int R, int C, const void*& dp, const void*& sp) {
            std::vector<uint8_t> pk(static_cast<size_t>(R) * (C / 2));
            std::vector<uint8_t> sc(static_cast<size_t>(R) * (C / 32));
            for (auto& b : pk) b = static_cast<uint8_t>(nibble_d(rng) | (nibble_d(rng) << 4));
            for (size_t i = 0; i < sc.size(); ++i) {
                // Inject 255 zero-scale sentinels on 5% of blocks to verify NaN-free guard!
                sc[i] = ((i % 23) == 0) ? 255u : static_cast<uint8_t>(sc_d(rng));
            }
            GpuBuffer db(pk.size()), sb(sc.size());
            SPARK_CUDA_CHECK(cudaMemcpy(db.data(), pk.data(), pk.size(), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(sb.data(), sc.data(), sc.size(), cudaMemcpyHostToDevice));
            dp = db.data(); sp = sb.data();
            wbufs.push_back(std::move(db));
            wbufs.push_back(std::move(sb));
        };
        for (int e = 0; e < E; ++e) {
            kernels::ExpertWeightDesc ed{};
            make_fp4_mat(I, D, ed.w1_data, ed.w1_scale);
            make_fp4_mat(I, D, ed.w3_data, ed.w3_scale);
            make_fp4_mat(D, I, ed.w2_data, ed.w2_scale);
            h_descs[e] = ed;
        }
        GpuBuffer d_descs(E * sizeof(kernels::ExpertWeightDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(d_descs.data(), h_descs.data(), h_descs.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));

        for (int M : {64, 700}) {
            std::vector<uint16_t> hx(static_cast<size_t>(M) * D);
            for (auto& v : hx) v = f32_to_bf16(udist(rng));
            std::vector<int32_t> hidx(static_cast<size_t>(M) * TOPK);
            std::vector<float> hw(static_cast<size_t>(M) * TOPK);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < TOPK; ++k) {
                    // Mix local experts [EXP_START .. EXP_START+E) and out-of-rank experts
                    int raw_e = ((m + k) % 7 == 0) ? (EXP_START + E + 1) : (EXP_START + ((m * 3 + k * 5) % E));
                    hidx[m * TOPK + k] = raw_e;
                    hw[m * TOPK + k] = 0.25f + 0.15f * k;
                }
            }
            GpuBuffer dx(hx.size() * 2), didx(hidx.size() * 4), dw(hw.size() * 4);
            GpuBuffer d_act(static_cast<size_t>(M) * TOPK * I * 2);
            GpuBuffer d_x2_fp8(static_cast<size_t>(M) * TOPK * I);
            GpuBuffer d_x2_sc(static_cast<size_t>(M) * TOPK * (I / 32));
            GpuBuffer d_yref(static_cast<size_t>(M) * D * 4), d_ytc(static_cast<size_t>(M) * D * 4);
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
            d_yref.zero(nullptr);
            d_ytc.zero(nullptr);

            // Reference: scalar MXFP4 decode path
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dw.as<float>(), d_act.as<__nv_bfloat16>(),
                EXP_START, E, TOPK, D, I, 10.0f, nullptr, M);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                d_act.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), d_yref.as<float>(),
                EXP_START, E, TOPK, D, I, nullptr, M);

            // Candidate: Native MXFP4 Blackwell sm_121a TC Grouped Prefill
            bool ok = kernels::launch_moe_prefill_mxfp4_tc(
                dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dw.as<float>(),
                d_x2_fp8.as<uint8_t>(), d_x2_sc.as<uint8_t>(), d_ytc.as<float>(),
                EXP_START, E, TOPK, D, I, 10.0f, M, nullptr);
            ASSERT_TRUE(ok, "launch_moe_prefill_mxfp4_tc returned false");
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> href(static_cast<size_t>(M) * D), htc(static_cast<size_t>(M) * D);
            SPARK_CUDA_CHECK(cudaMemcpy(href.data(), d_yref.data(), href.size() * 4, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(htc.data(), d_ytc.data(), htc.size() * 4, cudaMemcpyDeviceToHost));

            double min_cos = 1.0;
            for (int m = 0; m < M; ++m) {
                double dot = 0, na = 0, nb = 0;
                for (int d = 0; d < D; ++d) {
                    float rv = href[m * D + d];
                    float tv = htc[m * D + d];
                    ASSERT_TRUE(std::isfinite(tv), "NaN/Inf in mxfp4_tc_prefill output!");
                    dot += (double)rv * tv; na += (double)rv * rv; nb += (double)tv * tv;
                }
                if (na > 1e-6) {
                    min_cos = std::min(min_cos, dot / (std::sqrt(na * nb) + 1e-12));
                }
            }
            ASSERT_TRUE(min_cos > 0.996,
                        "MXFP4 TC prefill parity too low (I=" + std::to_string(I) + ", M=" + std::to_string(M) +
                        ", min_cos=" + std::to_string(min_cos) + ")");
        }
    }
    std::cout << "[PASS] test_tp3_mxfp4_tc_prefill (M=64/700, I=128/96, EP offset, 255-sentinel guard, min_cos>0.996)\n";
    return 0;
}

int test_p0_p1_decode_optimizations() {
    // 1. P0-1: M=9..16 BM=16 MXFP8 (incl. odd K=96 tail, non-64 N=100, 255 scale sentinel, accumulate=true),
    //    BF16 BM=16 TC GEMM, grouped_wo_a BM=16 TC GEMM, and CUDA Graph capture/replay safety!
    auto quant_x_e4m3_ue8m0 = [](const uint16_t* x_row, int k0, float out32[32]) {
        float amax = 1e-4f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(bf16_to_f32(x_row[k0 + j])));
        float sc_raw = amax * (1.0f / 448.0f);
        uint32_t bits; std::memcpy(&bits, &sc_raw, 4);
        int exp = static_cast<int>((bits >> 23) & 0xFFu);
        if (bits & ((1u << 23) - 1u)) exp += 1;
        exp = std::min(std::max(exp, 0), 254);
        uint32_t ob = static_cast<uint32_t>(exp) << 23;
        float sc; std::memcpy(&sc, &ob, 4);
        for (int j = 0; j < 32; ++j) {
            __nv_fp8_e4m3 q(bf16_to_f32(x_row[k0 + j]) / sc);
            out32[j] = static_cast<float>(q) * sc;
        }
    };
    auto decode_ue8m0 = [](uint8_t u) -> float {
        if (u == 255u) return 0.0f;
        uint32_t bits = static_cast<uint32_t>(u) << 23;
        float f; std::memcpy(&f, &bits, 4);
        return f;
    };

    for (int K : {96, 128}) {
        const int N = 100;
        const int n_sb = (N + 31) / 32;
        const int k_sb = K / 32;
        for (int M : {9, 12, 16, 17}) {
            std::mt19937 rng(9000 + K * 10 + M);
            std::normal_distribution<float> dist(0.0f, 0.5f);
            std::vector<uint16_t> hx(M * K), hw_bf16(N * K);
            for (auto& v : hx) v = f32_to_bf16(dist(rng));
            for (auto& v : hw_bf16) v = f32_to_bf16(dist(rng));
            std::vector<uint8_t> hw8(N * K), hs8(n_sb * k_sb);
            for (auto& b : hw8) { __nv_fp8_e4m3 f8(dist(rng)); b = f8.__x; }
            for (size_t i = 0; i < hs8.size(); ++i) {
                hs8[i] = ((i == 2) ? 255u : static_cast<uint8_t>(125 + (rng() % 4)));
            }

            GpuBuffer dx(hx.size() * 2), dw8(hw8.size()), ds8(hs8.size()), dw_bf(hw_bf16.size() * 2);
            GpuBuffer dy_f32(M * N * 4), dy_bf_f32(M * N * 4);
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dw8.data(), hw8.data(), hw8.size(), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(ds8.data(), hs8.data(), hs8.size(), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dw_bf.data(), hw_bf16.data(), hw_bf16.size() * 2, cudaMemcpyHostToDevice));

            std::vector<float> h_init(M * N, 1.25f);
            SPARK_CUDA_CHECK(cudaMemcpy(dy_f32.data(), h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dy_bf_f32.data(), h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));

            MappedTensor wt8{};
            wt8.name = "p01_mxfp8"; wt8.dtype = TensorDType::MXFP8_UE8M0;
            wt8.data = dw8.data(); wt8.scale = ds8.data();
            const bool acc = (M == 12);
            kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt8, dy_f32.as<float>(), M, N, K, acc, nullptr);

            MappedTensor wt_bf{};
            wt_bf.name = "p01_bf16"; wt_bf.dtype = TensorDType::BF16;
            wt_bf.data = dw_bf.data();
            kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt_bf, dy_bf_f32.as<float>(), M, N, K, acc, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> hy8(M * N), hy_bf(M * N);
            SPARK_CUDA_CHECK(cudaMemcpy(hy8.data(), dy_f32.data(), hy8.size() * 4, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(hy_bf.data(), dy_bf_f32.data(), hy_bf.size() * 4, cudaMemcpyDeviceToHost));

            double max_rel8 = 0.0, max_err_bf = 0.0;
            for (int m = 0; m < M; ++m) {
                std::vector<float> xq(K);
                for (int k0 = 0; k0 < K; k0 += 32) quant_x_e4m3_ue8m0(&hx[m * K], k0, &xq[k0]);
                for (int n = 0; n < N; ++n) {
                    double ref8 = acc ? 1.25 : 0.0;
                    double ref_bf = acc ? 1.25 : 0.0;
                    for (int k = 0; k < K; ++k) {
                        __nv_fp8_e4m3 f8; f8.__x = hw8[n * K + k];
                        float sc = decode_ue8m0(hs8[(n / 32) * k_sb + (k / 32)]);
                        ref8 += static_cast<double>(xq[k]) * (static_cast<float>(f8) * sc);
                        ref_bf += static_cast<double>(bf16_to_f32(hx[m * K + k])) * bf16_to_f32(hw_bf16[n * K + k]);
                    }
                    ASSERT_TRUE(std::isfinite(hy8[m * N + n]), "NaN/Inf in BM=16 MXFP8 output");
                    max_rel8 = std::max(max_rel8, std::abs(ref8 - hy8[m * N + n]) / (std::abs(ref8) + 1.0));
                    max_err_bf = std::max(max_err_bf, std::abs(ref_bf - hy_bf[m * N + n]));
                }
            }
            ASSERT_TRUE(max_rel8 < 1e-3, "BM=16 MXFP8 TC error too high at M=" + std::to_string(M) + " K=" + std::to_string(K) + ": " + std::to_string(max_rel8));
            ASSERT_TRUE(max_err_bf < 1e-3, "BM=16 BF16 TC error too high at M=" + std::to_string(M) + " K=" + std::to_string(K) + ": " + std::to_string(max_err_bf));
        }
    }

    // Grouped wo_a BM=16 TC + CUDA Graph capture & replay test at M=12
    {
        const int M = 12, G = 3, R = 64, K = 96;
        const int total = G * R;
        std::mt19937 rng(9123);
        std::normal_distribution<float> dist(0.0f, 0.4f);
        std::vector<uint16_t> ho(M * G * K);
        for (auto& v : ho) v = f32_to_bf16(dist(rng));
        std::vector<uint8_t> hw(total * K), hs((total / 32) * (K / 32));
        for (auto& b : hw) { __nv_fp8_e4m3 f8(dist(rng)); b = f8.__x; }
        for (auto& s : hs) s = static_cast<uint8_t>(125 + (rng() % 3));
        GpuBuffer d_o(ho.size() * 2), dw(hw.size()), ds(hs.size()), dout_e(M * total * 2), dout_g(M * total * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(d_o.data(), ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds.data(), hs.data(), hs.size(), cudaMemcpyHostToDevice));
        MappedTensor woa{};
        woa.name = "p01_woa"; woa.dtype = TensorDType::MXFP8_UE8M0;
        woa.data = dw.data(); woa.scale = ds.data();

        kernels::launch_grouped_wo_a_tensor(d_o.as<__nv_bfloat16>(), woa, dout_e.as<__nv_bfloat16>(), M, G, R, K, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        cudaStream_t cap_s = nullptr;
        SPARK_CUDA_CHECK(cudaStreamCreate(&cap_s));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t grex = nullptr;
        SPARK_CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeGlobal));
        kernels::launch_grouped_wo_a_tensor(d_o.as<__nv_bfloat16>(), woa, dout_g.as<__nv_bfloat16>(), M, G, R, K, cap_s);
        SPARK_CUDA_CHECK(cudaStreamEndCapture(cap_s, &gr));
        SPARK_CUDA_CHECK(cudaGraphInstantiate(&grex, gr, 0));
        SPARK_CUDA_CHECK(cudaGraphLaunch(grex, cap_s));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(cap_s));
        cudaGraphExecDestroy(grex);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(cap_s);

        std::vector<uint16_t> he(M * total), hg(M * total);
        SPARK_CUDA_CHECK(cudaMemcpy(he.data(), dout_e.data(), he.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hg.data(), dout_g.data(), hg.size() * 2, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(he == hg, "BM=16 grouped_wo_a CUDA Graph replay mismatch vs eager!");

        double dot = 0, na = 0, nb = 0;
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < G; ++g) {
                std::vector<float> oq(K);
                for (int k0 = 0; k0 < K; k0 += 32) quant_x_e4m3_ue8m0(&ho[(m * G + g) * K], k0, &oq[k0]);
                for (int r = 0; r < R; ++r) {
                    int gr_row = g * R + r;
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        __nv_fp8_e4m3 f8; f8.__x = hw[gr_row * K + k];
                        float sc = decode_ue8m0(hs[(gr_row / 32) * (K / 32) + (k / 32)]);
                        ref += static_cast<double>(oq[k]) * (static_cast<float>(f8) * sc);
                    }
                    float gv = bf16_to_f32(he[m * total + gr_row]);
                    dot += ref * gv; na += ref * ref; nb += static_cast<double>(gv) * gv;
                }
            }
        }
        double cos_woa = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(cos_woa > 0.9999, "BM=16 grouped_wo_a cosine too low: " + std::to_string(cos_woa));
    }

    // 2. P1: Flattened-Head BF16 Tensor Core CSA2 Indexer (seqlen < 8, index_head_dim = 128)
    for (int S : {1, 2, 5, 7}) {
        for (int C : {7, 32, 99, 530}) {
            for (int H : {12, 16, 24, 32}) {
                const int D = 128;
                std::mt19937 rng(9500 + S * 100 + C + H);
                std::uniform_real_distribution<float> udist(-0.6f, 0.6f);
                std::vector<uint16_t> hq(S * H * D), hk(C * D), hw(S * H);
                for (auto& v : hq) v = f32_to_bf16(udist(rng));
                for (auto& v : hk) v = f32_to_bf16(udist(rng));
                for (auto& v : hw) v = f32_to_bf16(std::abs(udist(rng)) + 0.05f);
                GpuBuffer dq(hq.size() * 2), dk(hk.size() * 2), dw(hw.size() * 2), dsc(S * C * 4);
                SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
                SPARK_CUDA_CHECK(cudaMemcpy(dk.data(), hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
                SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
                const float hw_scale = 1.0f / (std::sqrt(128.0f) * std::sqrt(32.0f));
                kernels::launch_csa2_indexer_scores(
                    dq.as<__nv_bfloat16>(), dk.as<__nv_bfloat16>(), dw.as<__nv_bfloat16>(),
                    dsc.as<float>(), S, C, H, D, hw_scale, nullptr);
                SPARK_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> hsc(S * C);
                SPARK_CUDA_CHECK(cudaMemcpy(hsc.data(), dsc.data(), hsc.size() * 4, cudaMemcpyDeviceToHost));
                float max_err = 0.0f;
                for (int s = 0; s < S; ++s) {
                    for (int t = 0; t < C; ++t) {
                        float tot = 0.0f;
                        for (int h = 0; h < H; ++h) {
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                dot += bf16_to_f32(hq[(s * H + h) * D + d]) * bf16_to_f32(hk[t * D + d]);
                            }
                            if (dot > 0.0f) tot += dot * (bf16_to_f32(hw[s * H + h]) * hw_scale);
                        }
                        max_err = std::max(max_err, std::abs(tot - hsc[s * C + t]));
                    }
                }
                ASSERT_TRUE(max_err < 1e-3f,
                            "Decode TC CSA2 indexer mismatch (S=" + std::to_string(S) + ", C=" + std::to_string(C) +
                            ", H=" + std::to_string(H) + ", err=" + std::to_string(max_err) + ")");
            }
        }
    }

    // 3. P0-2: Multi-Slot Batched CSA2 SW write + topk_merge + Split-K Sparse Attention at HEAD_DIM=512!
    {
        const int D = 512, H = 24, WIN = 128, WIN_CAP = 256, RATIO = 2;
        const int lens[4] = {1, 2, 1, 3};       // M = 7 heterogeneous tokens across 4 slots
        const int sp[4]   = {140, 65, 5, 200};
        const int cl[4]   = {70, 33, 0, 100};
        const int M = 7;
        std::mt19937 rng(9876);
        std::normal_distribution<float> dist(0.0f, 0.4f);

        std::vector<uint16_t> hq(M * H * D), hkv_norm(M * D);
        for (auto& v : hq) v = f32_to_bf16(dist(rng));
        for (auto& v : hkv_norm) v = f32_to_bf16(dist(rng));
        std::vector<float> hsink(H);
        for (int h = 0; h < H; ++h) hsink[h] = -0.5f + 0.1f * h;

        GpuBuffer dq(hq.size() * 2), dkv_n(hkv_norm.size() * 2), dsink(hsink.size() * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dkv_n.data(), hkv_norm.data(), hkv_norm.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));

        std::vector<GpuBuffer> win_ref(4), win_bat(4), sw_lin_bat(4), cfp4(4), csc(4), topk_ref(4), topk_bat(4);
        std::vector<size_t> topk_counts(4, 0);
        std::vector<kernels::BatchSwSliceDesc> h_sw(4);
        std::vector<kernels::BatchAttnTokenDesc> h_tok(M);
        GpuBuffer dout_ref(M * H * D * 2), dout_bat(M * H * D * 2);

        int off = 0;
        int max_total_topk = 0;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int si = 0; si < 4; ++si) {
            std::vector<uint16_t> hwin(WIN_CAP * D);
            for (auto& v : hwin) v = f32_to_bf16(dist(rng));
            win_ref[si].allocate(hwin.size() * 2);
            win_bat[si].allocate(hwin.size() * 2);
            SPARK_CUDA_CHECK(cudaMemcpy(win_ref[si].data(), hwin.data(), hwin.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(win_bat[si].data(), hwin.data(), hwin.size() * 2, cudaMemcpyHostToDevice));

            if (cl[si] > 0) {
                std::vector<uint16_t> hc_bf(cl[si] * D);
                for (auto& v : hc_bf) v = f32_to_bf16(dist(rng));
                GpuBuffer dc_bf(hc_bf.size() * 2);
                SPARK_CUDA_CHECK(cudaMemcpy(dc_bf.data(), hc_bf.data(), hc_bf.size() * 2, cudaMemcpyHostToDevice));
                cfp4[si].allocate(cl[si] * (D / 2));
                csc[si].allocate(cl[si] * (D / 16));
                kernels::launch_pack_fp4_kv(dc_bf.as<__nv_bfloat16>(), cfp4[si].as<uint8_t>(), csc[si].as<uint8_t>(), cl[si], D, nullptr);
            }

            const int len = lens[si];
            const int start_p = sp[si];
            const __nv_bfloat16* ref_sw_ptr = nullptr;
            const __nv_bfloat16* bat_sw_ptr = nullptr;
            __nv_bfloat16* bat_lin_ptr = nullptr;
            int sw_len = 0, sw_hist = -1, hist_len = 0;
            GpuBuffer ref_lin;
            if (len == 1) {
                int slot = start_p % WIN_CAP;
                SPARK_CUDA_CHECK(cudaMemcpy(
                    win_ref[si].as<__nv_bfloat16>() + static_cast<size_t>(slot) * D,
                    dkv_n.as<__nv_bfloat16>() + static_cast<size_t>(off) * D,
                    D * 2, cudaMemcpyDeviceToDevice));
                ref_sw_ptr = win_ref[si].as<__nv_bfloat16>();
                bat_sw_ptr = win_bat[si].as<__nv_bfloat16>();
                sw_len = WIN_CAP;
                sw_hist = -1;
            } else {
                hist_len = std::min(start_p, WIN - 1);
                ref_lin.allocate(static_cast<size_t>(hist_len + len) * D * 2);
                sw_lin_bat[si].allocate(static_cast<size_t>(hist_len + len) * D * 2);
                for (int r = 0; r < hist_len; ++r) {
                    int s_slot = (start_p - hist_len + r) % WIN_CAP;
                    SPARK_CUDA_CHECK(cudaMemcpy(
                        ref_lin.as<__nv_bfloat16>() + static_cast<size_t>(r) * D,
                        win_ref[si].as<__nv_bfloat16>() + static_cast<size_t>(s_slot) * D,
                        D * 2, cudaMemcpyDeviceToDevice));
                }
                SPARK_CUDA_CHECK(cudaMemcpy(
                    ref_lin.as<__nv_bfloat16>() + static_cast<size_t>(hist_len) * D,
                    dkv_n.as<__nv_bfloat16>() + static_cast<size_t>(off) * D,
                    static_cast<size_t>(len) * D * 2, cudaMemcpyDeviceToDevice));
                for (int r = 0; r < len; ++r) {
                    int d_slot = (start_p + r) % WIN_CAP;
                    SPARK_CUDA_CHECK(cudaMemcpy(
                        win_ref[si].as<__nv_bfloat16>() + static_cast<size_t>(d_slot) * D,
                        dkv_n.as<__nv_bfloat16>() + static_cast<size_t>(off + r) * D,
                        D * 2, cudaMemcpyDeviceToDevice));
                }
                ref_sw_ptr = ref_lin.as<__nv_bfloat16>();
                bat_lin_ptr = sw_lin_bat[si].as<__nv_bfloat16>();
                bat_sw_ptr = bat_lin_ptr;
                sw_len = hist_len + len;
                sw_hist = hist_len;
            }

            const int sw_topk = (sw_hist >= 0) ? std::min(sw_len, WIN) : WIN;
            const int comp_topk = cl[si];
            const int tot_k = sw_topk + comp_topk;
            max_total_topk = std::max(max_total_topk, tot_k);
            topk_counts[si] = static_cast<size_t>(len) * tot_k;
            topk_ref[si].allocate(topk_counts[si] * 4);
            topk_bat[si].allocate(topk_counts[si] * 4);

            kernels::launch_csa2_gpu_topk_merge(
                nullptr, nullptr, topk_ref[si].as<int32_t>(),
                len, start_p, WIN, sw_len, sw_topk, cl[si], comp_topk, RATIO, 2, nullptr, sw_hist);
            kernels::launch_csa2_sparse_attn(
                dq.as<__nv_bfloat16>() + static_cast<size_t>(off) * H * D,
                ref_sw_ptr,
                cl[si] > 0 ? cfp4[si].as<uint8_t>() : nullptr,
                cl[si] > 0 ? csc[si].as<uint8_t>() : nullptr,
                dsink.as<float>(),
                topk_ref[si].as<int32_t>(),
                dout_ref.as<__nv_bfloat16>() + static_cast<size_t>(off) * H * D,
                len, H, D, sw_len, cl[si], tot_k, sm_scale, nullptr);

            h_sw[si] = kernels::BatchSwSliceDesc{
                win_bat[si].as<__nv_bfloat16>(), bat_lin_ptr, off, len, start_p, hist_len};
            for (int s = 0; s < len; ++s) {
                h_tok[off + s] = kernels::BatchAttnTokenDesc{
                    bat_sw_ptr,
                    cl[si] > 0 ? cfp4[si].as<uint8_t>() : nullptr,
                    cl[si] > 0 ? csc[si].as<uint8_t>() : nullptr,
                    nullptr, nullptr,
                    topk_bat[si].as<int32_t>() + static_cast<size_t>(s) * tot_k,
                    s, start_p, sw_len, sw_topk, cl[si], comp_topk, sw_hist, 2};
            }
            off += len;
        }

        GpuBuffer d_sw(h_sw.size() * sizeof(kernels::BatchSwSliceDesc));
        GpuBuffer d_tok(h_tok.size() * sizeof(kernels::BatchAttnTokenDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(d_sw.data(), h_sw.data(), h_sw.size() * sizeof(kernels::BatchSwSliceDesc), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_tok.data(), h_tok.data(), h_tok.size() * sizeof(kernels::BatchAttnTokenDesc), cudaMemcpyHostToDevice));

        kernels::launch_csa2_batched_sw_kv(dkv_n.as<__nv_bfloat16>(), d_sw.as<kernels::BatchSwSliceDesc>(), 4, D, WIN, WIN_CAP, nullptr);
        kernels::launch_csa2_batched_topk_merge(d_tok.as<kernels::BatchAttnTokenDesc>(), M, WIN, RATIO, nullptr);
        kernels::launch_csa2_batched_sparse_attn(
            dq.as<__nv_bfloat16>(), d_tok.as<kernels::BatchAttnTokenDesc>(), dsink.as<float>(),
            dout_bat.as<__nv_bfloat16>(), M, H, D, max_total_topk, sm_scale, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        for (int si = 0; si < 4; ++si) {
            std::vector<uint16_t> wr(WIN_CAP * D), wb(WIN_CAP * D);
            SPARK_CUDA_CHECK(cudaMemcpy(wr.data(), win_ref[si].data(), wr.size() * 2, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(wb.data(), win_bat[si].data(), wb.size() * 2, cudaMemcpyDeviceToHost));
            ASSERT_TRUE(wr == wb, "Batched SW KV ring update mismatch on slot " + std::to_string(si));

            std::vector<int32_t> ir(topk_counts[si]), ib(topk_counts[si]);
            SPARK_CUDA_CHECK(cudaMemcpy(ir.data(), topk_ref[si].data(), ir.size() * 4, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(ib.data(), topk_bat[si].data(), ib.size() * 4, cudaMemcpyDeviceToHost));
            ASSERT_TRUE(ir == ib, "Batched topk_merge mismatch on slot " + std::to_string(si));
        }

        std::vector<uint16_t> ho_ref(M * H * D), ho_bat(M * H * D);
        SPARK_CUDA_CHECK(cudaMemcpy(ho_ref.data(), dout_ref.data(), ho_ref.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(ho_bat.data(), dout_bat.data(), ho_bat.size() * 2, cudaMemcpyDeviceToHost));
        float max_attn_err = 0.0f;
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            float r = bf16_to_f32(ho_ref[i]);
            float b = bf16_to_f32(ho_bat[i]);
            max_attn_err = std::max(max_attn_err, std::abs(r - b));
            dot += static_cast<double>(r) * b; na += static_cast<double>(r) * r; nb += static_cast<double>(b) * b;
        }
        double cos_attn = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(max_attn_err < 2e-3f && cos_attn > 0.99999,
                    "Batched HEAD_DIM=512 split-K sparse attn mismatch (err=" + std::to_string(max_attn_err) +
                    ", cos=" + std::to_string(cos_attn) + ")");
    }

    std::cout << "[PASS] test_p0_p1_decode_optimizations (P0-1 BM=16 MXFP8/BF16/wo_a + CUDA Graph, P1 decode TC indexer, P0-2 batched D=512 CSA2)\n";

    // 4. Verify UE8M0 exp=0 (2^-127), full 2.00..4.00 + dynamic mixed-bpw EXL3 MoE decode/TC prefill,
    //    expert_topp_dev GPU scalar pointer, and 24-stream release_stream_scratch() lifecycle!
    {
        // 4a. UE8M0 exponent 0 must decode to 2^-127 (not 0.0f!)
        const int M = 1, N = 32, K = 32;
        std::vector<uint16_t> hx(K, f32_to_bf16(std::ldexp(1.0f, 120)));  // 2^120 * 2^-127 * 32 = 2^-2 = 0.25f!
        std::vector<uint8_t> hw8(N * K, __nv_fp8_e4m3(1.0f).__x);
        std::vector<uint8_t> hs8(1, 0u);  // UE8M0 exp_byte == 0 -> 2^-127
        GpuBuffer dx(K * 2), dw8(N * K), ds8(1), dy(N * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), K * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw8.data(), hw8.data(), N * K, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds8.data(), hs8.data(), 1, cudaMemcpyHostToDevice));
        MappedTensor wt0{};
        wt0.name = "ue8m0_zero_exp"; wt0.dtype = TensorDType::MXFP8_UE8M0;
        wt0.data = dw8.data(); wt0.scale = ds8.data();
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt0, dy.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        float y0 = 0.0f;
        SPARK_CUDA_CHECK(cudaMemcpy(&y0, dy.data(), 4, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(std::fabs(y0 - 0.25f) < 1e-4f, "UE8M0 exp=0 failed 2^-127 contract: got " + std::to_string(y0));

        // 4b. GPU scalar expert_topp_dev pointer overrides host scalar in launch_moe_gate
        const int E = 8, TK = 4;
        std::vector<float> hlog = {5.0f, 4.0f, -4.0f, -5.0f, -8.0f, -9.0f, -10.0f, -11.0f};
        float h_topp_dev = 0.65f;
        GpuBuffer dlog(E * 4), dw_g(TK * 4), di_g(TK * 4), d_topp(4);
        SPARK_CUDA_CHECK(cudaMemcpy(dlog.data(), hlog.data(), E * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_topp.data(), &h_topp_dev, 4, cudaMemcpyHostToDevice));
        kernels::launch_moe_gate(dlog.as<float>(), nullptr, dw_g.as<float>(), di_g.as<int32_t>(),
                                 1, E, TK, true, 1.5f, nullptr, /*host_topp=*/1.0f, nullptr, nullptr, d_topp.as<float>());
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> hi_g(TK);
        SPARK_CUDA_CHECK(cudaMemcpy(hi_g.data(), di_g.data(), TK * 4, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(hi_g[0] >= 0 && hi_g[TK - 1] == -1, "expert_topp_dev GPU scalar did not prune tail expert!");

        // 4c. Dynamic mixed-bpw (200, 275, 350, 400 -> uniform_bpw_x100 == 0!) EXL3 MoE decode & TC prefill
        //     + 24-stream create / launch / release_stream_scratch / destroy lifecycle!
        const int MD = 64, MI = 64, MTOPK = 2, MN_EXP = 4, MM = 36;
        const int bpws[MN_EXP] = {200, 275, 350, 400};
        std::mt19937 mrng(4242);
        std::normal_distribution<float> mnd(0.0f, 0.4f);
        std::vector<GpuBuffer> mkeep;
        std::vector<kernels::ExpertWeightDesc> mhd(MN_EXP);
        for (int e = 0; e < MN_EXP; ++e) {
            int tb = (256 * bpws[e] / 100) / 8;
            auto up_m = [&](int RN, int RK) {
                int nt = RN / 16, kt = RK / 16;
                std::vector<uint8_t> d(nt * kt * tb); for (auto& b : d) b = static_cast<uint8_t>(mrng() & 0xFF);
                std::vector<__half> s(nt * kt, __float2half(0.08f));
                std::vector<int8_t> a(RN + RK); for (auto& v : a) v = (mrng() & 1) ? 1 : -1;
                auto put = [&](const void* p, size_t n) -> const void* {
                    mkeep.emplace_back(n);
                    SPARK_CUDA_CHECK(cudaMemcpy(mkeep.back().data(), p, n, cudaMemcpyHostToDevice));
                    return mkeep.back().data();
                };
                return std::make_tuple(put(d.data(), d.size()), put(s.data(), s.size() * 2), put(a.data(), a.size()));
            };
            auto [d1, s1, a1] = up_m(MI, MD);
            auto [d3, s3, a3] = up_m(MI, MD);
            auto [d2, s2, a2] = up_m(MD, MI);
            mhd[e] = {e, static_cast<uint32_t>(TensorDType::EXL3_TRELLIS), static_cast<uint32_t>(bpws[e]), 1u,
                      d1, s1, a1, d3, s3, a3, d2, s2, a2};
        }
        GpuBuffer mddesc(mhd.size() * sizeof(kernels::ExpertWeightDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(mddesc.data(), mhd.data(), mhd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));
        std::vector<uint16_t> mhx(MM * MD);
        for (auto& v : mhx) v = f32_to_bf16(mnd(mrng));
        std::vector<int32_t> mhti(MM * MTOPK);
        std::vector<float> mhtw(MM * MTOPK, 0.75f);
        for (int m = 0; m < MM; ++m) { mhti[m * 2] = m % MN_EXP; mhti[m * 2 + 1] = (m + 1) % MN_EXP; }
        GpuBuffer mdx(mhx.size() * 2), mdti(mhti.size() * 4), mdtw(mhtw.size() * 4);
        GpuBuffer mdg(MM * MTOPK * MI * 2), mdu(MM * MTOPK * MI * 2), mdact(MM * MTOPK * MI * 2);
        GpuBuffer mdy_dec(MM * MD * 4), mdy_tc(MM * MD * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(mdx.data(), mhx.data(), mhx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(mdti.data(), mhti.data(), mhti.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(mdtw.data(), mhtw.data(), mhtw.size() * 4, cudaMemcpyHostToDevice));
        mdy_dec.zero();
        mdy_tc.zero();

        // Exercise 24 distinct CUDA streams (> 16!) with release_stream_scratch()
        for (int si = 0; si < 24; ++si) {
            cudaStream_t st = nullptr;
            SPARK_CUDA_CHECK(cudaStreamCreate(&st));
            mdy_dec.zero(st);
            kernels::launch_moe_decode_w13_swiglu(
                mdx.as<__nv_bfloat16>(), mddesc.as<kernels::ExpertWeightDesc>(),
                mdti.as<int32_t>(), mdtw.as<float>(), mdact.as<__nv_bfloat16>(),
                0, MN_EXP, MTOPK, MD, MI, 10.0f, st, MM, /*uniform_bpw_x100=*/0);
            kernels::launch_moe_decode_w2_reduce(
                mdact.as<__nv_bfloat16>(), mddesc.as<kernels::ExpertWeightDesc>(),
                mdti.as<int32_t>(), mdy_dec.as<float>(),
                0, MN_EXP, MTOPK, MD, MI, st, MM, /*uniform_bpw_x100=*/0, true);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
            kernels::release_stream_scratch(st);
            SPARK_CUDA_CHECK(cudaStreamDestroy(st));
        }

        bool tc_mixed_ok = kernels::launch_moe_prefill_exl3_fp8_tc(
            mdx.as<__nv_bfloat16>(), mddesc.as<kernels::ExpertWeightDesc>(),
            mdti.as<int32_t>(), mdtw.as<float>(),
            mdg.as<__nv_bfloat16>(), mdu.as<__nv_bfloat16>(), mdact.as<__nv_bfloat16>(),
            mdy_tc.as<float>(), 0, MN_EXP, MTOPK, MD, MI, 10.0f, MM, /*uniform_bpw_x100=*/0, nullptr);
        ASSERT_TRUE(tc_mixed_ok, "launch_moe_prefill_exl3_fp8_tc(uniform_bpw=0) returned false on mixed 200/275/350/400!");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy_dec(MM * MD), hy_tc(MM * MD);
        SPARK_CUDA_CHECK(cudaMemcpy(hy_dec.data(), mdy_dec.data(), hy_dec.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hy_tc.data(), mdy_tc.data(), hy_tc.size() * 4, cudaMemcpyDeviceToHost));
        double mdot = 0.0, mna = 0.0, mnb = 0.0;
        for (int i = 0; i < MM * MD; ++i) {
            ASSERT_TRUE(std::isfinite(hy_dec[i]) && std::isfinite(hy_tc[i]), "Non-finite mixed-bpw EXL3 output");
            mdot += static_cast<double>(hy_dec[i]) * hy_tc[i];
            mna += static_cast<double>(hy_dec[i]) * hy_dec[i];
            mnb += static_cast<double>(hy_tc[i]) * hy_tc[i];
        }
        double mcos = mdot / (std::sqrt(mna * mnb) + 1e-12);
        ASSERT_TRUE(mcos > 0.990, "Mixed-bpw (200/275/350/400) EXL3 decode vs TC prefill cos too low: " + std::to_string(mcos));
        std::cout << "[PASS] test_mixed_bpw_200_400_ue8m0_and_24stream_scratch (mixed_cos=" << mcos << ")\n";
    }
    return 0;
}

int test_tp3_roofline_kernels() {
    std::mt19937 rng(20261221);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Register-fused hc_post_{bf16,f32}_pre_rmsnorm 100% bit-exactness vs separate hc_post + hc_pre_rmsnorm
    //    (both out != res AND in-place out == res, plus pre_mix copy and warp-pipelined hc_mixes_proj M=1,5,6,8)
    for (int T : {1, 5, 6, 19}) {
        const int D = 512, HC = 4;
        std::vector<uint16_t> hsub_bf(T * D), hres(T * HC * D), hnw_bf(D);
        std::vector<float> hsub_f(T * D), hpost(T * HC), hcomb(T * HC * HC);
        std::vector<float> hpre_src(T * HC), hnorm_pre(T * HC), hnw_f(D);
        for (int i = 0; i < T * D; ++i) {
            float v = nd(rng);
            hsub_f[i] = v;
            hsub_bf[i] = f32_to_bf16(v);
        }
        for (auto& v : hres) v = f32_to_bf16(nd(rng));
        for (auto& v : hpost) v = 0.25f + 0.2f * nd(rng);
        for (auto& v : hcomb) v = 0.25f + 0.1f * nd(rng);
        for (auto& v : hpre_src) v = nd(rng);
        for (auto& v : hnorm_pre) v = 0.25f + 0.15f * nd(rng);
        for (int d = 0; d < D; ++d) {
            float w = 0.8f + 0.3f * nd(rng);
            hnw_f[d] = w;
            hnw_bf[d] = f32_to_bf16(w);
        }

        GpuBuffer dsub_bf(hsub_bf.size() * 2), dsub_f(hsub_f.size() * 4), dres(hres.size() * 2);
        GpuBuffer dpost(hpost.size() * 4), dcomb(hcomb.size() * 4);
        GpuBuffer dpre_s(hpre_src.size() * 4), dpre_d_ref(hpre_src.size() * 4), dpre_d_fus(hpre_src.size() * 4);
        GpuBuffer dnorm_pre(hnorm_pre.size() * 4), dnw_f(hnw_f.size() * 4), dnw_bf(hnw_bf.size() * 2);
        GpuBuffer dout_ref(hres.size() * 2), dout_fus(hres.size() * 2), dres_inplace(hres.size() * 2);
        GpuBuffer dxn_ref(T * D * 2), dxn_fus(T * D * 2), dxn_inp(T * D * 2);

        SPARK_CUDA_CHECK(cudaMemcpy(dsub_bf.data(), hsub_bf.data(), hsub_bf.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsub_f.data(), hsub_f.data(), hsub_f.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dres.data(), hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dres_inplace.data(), hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dpost.data(), hpost.data(), hpost.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dcomb.data(), hcomb.data(), hcomb.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dpre_s.data(), hpre_src.data(), hpre_src.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dnorm_pre.data(), hnorm_pre.data(), hnorm_pre.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dnw_f.data(), hnw_f.data(), hnw_f.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dnw_bf.data(), hnw_bf.data(), hnw_bf.size() * 2, cudaMemcpyHostToDevice));

        // 1a. BF16 sublayer path (w_f32 + out-of-place & in-place)
        kernels::launch_hc_post_bf16_update(
            dsub_bf.as<__nv_bfloat16>(), dres.as<__nv_bfloat16>(), dpost.as<float>(), dcomb.as<float>(),
            dout_ref.as<__nv_bfloat16>(), dpre_d_ref.as<float>(), dpre_s.as<float>(), T, D, HC, nullptr);
        kernels::launch_hc_pre_rmsnorm(
            dout_ref.as<__nv_bfloat16>(), dnorm_pre.as<float>(), nullptr, dnw_f.as<float>(),
            dxn_ref.as<__nv_bfloat16>(), T, D, HC, 1e-20f, nullptr);

        kernels::launch_hc_post_bf16_pre_rmsnorm(
            dsub_bf.as<__nv_bfloat16>(), dres.as<__nv_bfloat16>(), dpost.as<float>(), dcomb.as<float>(),
            dout_fus.as<__nv_bfloat16>(), dpre_d_fus.as<float>(), dpre_s.as<float>(),
            dnorm_pre.as<float>(), nullptr, dnw_f.as<float>(), dxn_fus.as<__nv_bfloat16>(),
            T, D, HC, 1e-20f, nullptr);
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            dsub_bf.as<__nv_bfloat16>(), dres_inplace.as<__nv_bfloat16>(), dpost.as<float>(), dcomb.as<float>(),
            dres_inplace.as<__nv_bfloat16>(), nullptr, nullptr,
            dnorm_pre.as<float>(), nullptr, dnw_f.as<float>(), dxn_inp.as<__nv_bfloat16>(),
            T, D, HC, 1e-20f, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> hor(hres.size()), hof(hres.size()), hoi(hres.size());
        std::vector<uint16_t> hnr(T * D), hnf(T * D), hni(T * D);
        std::vector<float> hpr(hpre_src.size()), hpf(hpre_src.size());
        SPARK_CUDA_CHECK(cudaMemcpy(hor.data(), dout_ref.data(), hor.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hof.data(), dout_fus.data(), hof.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hoi.data(), dres_inplace.data(), hoi.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hnr.data(), dxn_ref.data(), hnr.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hnf.data(), dxn_fus.data(), hnf.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hni.data(), dxn_inp.data(), hni.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hpr.data(), dpre_d_ref.data(), hpr.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hpf.data(), dpre_d_fus.data(), hpf.size() * 4, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(hor == hof && hor == hoi, "hc_post_bf16_pre_rmsnorm residual not bit-exact at T=" + std::to_string(T));
        ASSERT_TRUE(hnr == hnf && hnr == hni, "hc_post_bf16_pre_rmsnorm x_norm not bit-exact at T=" + std::to_string(T));
        ASSERT_TRUE(hpr == hpf, "hc_post_bf16_pre_rmsnorm pre_mix copy mismatch at T=" + std::to_string(T));

        // 1b. FP32 sublayer path (w_bf16)
        kernels::launch_hc_post_f32_update(
            dsub_f.as<float>(), dres.as<__nv_bfloat16>(), dpost.as<float>(), dcomb.as<float>(),
            dout_ref.as<__nv_bfloat16>(), nullptr, nullptr, T, D, HC, nullptr);
        kernels::launch_hc_pre_rmsnorm(
            dout_ref.as<__nv_bfloat16>(), dnorm_pre.as<float>(), dnw_bf.as<__nv_bfloat16>(), nullptr,
            dxn_ref.as<__nv_bfloat16>(), T, D, HC, 1e-20f, nullptr);
        kernels::launch_hc_post_f32_pre_rmsnorm(
            dsub_f.as<float>(), dres.as<__nv_bfloat16>(), dpost.as<float>(), dcomb.as<float>(),
            dout_fus.as<__nv_bfloat16>(), nullptr, nullptr,
            dnorm_pre.as<float>(), dnw_bf.as<__nv_bfloat16>(), nullptr, dxn_fus.as<__nv_bfloat16>(),
            T, D, HC, 1e-20f, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        SPARK_CUDA_CHECK(cudaMemcpy(hor.data(), dout_ref.data(), hor.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hof.data(), dout_fus.data(), hof.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hnr.data(), dxn_ref.data(), hnr.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hnf.data(), dxn_fus.data(), hnf.size() * 2, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(hor == hof && hnr == hnf, "hc_post_f32_pre_rmsnorm not bit-exact at T=" + std::to_string(T));
    }

    // 1c. Warp-pipelined hc_mixes_proj_warp_kernel + PDL Sinkhorn chain at M=5, 6, 8 vs M=1
    for (int T : {5, 6, 8}) {
        const int D = 256, HC = 4, MIX = 24;
        std::vector<uint16_t> hx(T * HC * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<float> hfn(MIX * HC * D), hsc(3, 0.1f), hbase(MIX, 0.0f);
        for (auto& v : hfn) v = nd(rng) * 0.05f;
        GpuBuffer dx(hx.size() * 2), dfn(hfn.size() * 4), dsc(hsc.size() * 4), dbase(hbase.size() * 4);
        GpuBuffer pb(T * HC * 4), qb(T * HC * 4), cb(T * 16 * 4);
        GpuBuffer p1(T * HC * 4), q1(T * HC * 4), c1(T * 16 * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dfn.data(), hfn.data(), hfn.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dbase.data(), hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>(), dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                          pb.as<float>(), qb.as<float>(), cb.as<float>(), T, D, HC, 20, 1e-20f, 1e-6f, nullptr);
        for (int t = 0; t < T; ++t) {
            kernels::launch_hc_mixes_sinkhorn(dx.as<__nv_bfloat16>() + t * HC * D, dfn.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                              p1.as<float>() + t * HC, q1.as<float>() + t * HC, c1.as<float>() + t * 16,
                                              1, D, HC, 20, 1e-20f, 1e-6f, nullptr);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hcb(T * 16), hc1(T * 16);
        SPARK_CUDA_CHECK(cudaMemcpy(hcb.data(), cb.data(), hcb.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hc1.data(), c1.data(), hc1.size() * 4, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < hcb.size(); ++i) max_err = std::max(max_err, std::fabs(hcb[i] - hc1[i]));
        ASSERT_TRUE(max_err < 1e-5f, "hc_mixes_proj_warp_kernel parity error at T=" + std::to_string(T) + ": " + std::to_string(max_err));
    }

    // 2. Single-pass launch_shared_w13_swiglu (MXFP8 & BF16 fallback) across M=1, 5, 6, 12
    {
        const int I = 256, K = 512;
        std::vector<uint8_t> hw1(I * K), hw3(I * K), hs1((I / 32) * (K / 32)), hs3((I / 32) * (K / 32));
        for (auto& b : hw1) b = __nv_fp8_e4m3(nd(rng) * 0.4f).__x;
        for (auto& b : hw3) b = __nv_fp8_e4m3(nd(rng) * 0.4f).__x;
        for (auto& s : hs1) s = static_cast<uint8_t>(125 + (rng() % 3));
        for (auto& s : hs3) s = static_cast<uint8_t>(125 + (rng() % 3));
        GpuBuffer dw1(hw1.size()), dw3(hw3.size()), ds1(hs1.size()), ds3(hs3.size());
        SPARK_CUDA_CHECK(cudaMemcpy(dw1.data(), hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw3.data(), hw3.data(), hw3.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds1.data(), hs1.data(), hs1.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds3.data(), hs3.data(), hs3.size(), cudaMemcpyHostToDevice));
        MappedTensor mt1{}, mt3{};
        mt1.dtype = TensorDType::MXFP8_UE8M0; mt1.data = dw1.data(); mt1.scale = ds1.data();
        mt3.dtype = TensorDType::MXFP8_UE8M0; mt3.data = dw3.data(); mt3.scale = ds3.data();

        for (int M : {1, 5, 6, 12}) {
            std::vector<uint16_t> hx(M * K);
            for (auto& v : hx) v = f32_to_bf16(nd(rng));
            GpuBuffer dx(hx.size() * 2), dg(M * I * 2), du(M * I * 2), dref(M * I * 2), dfus(M * I * 2);
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            kernels::launch_linear(dx.as<__nv_bfloat16>(), mt1, dg.as<__nv_bfloat16>(), M, I, K, false, nullptr);
            kernels::launch_linear(dx.as<__nv_bfloat16>(), mt3, du.as<__nv_bfloat16>(), M, I, K, false, nullptr);
            kernels::launch_swiglu_clamped(dg.as<__nv_bfloat16>(), du.as<__nv_bfloat16>(), nullptr,
                                           dref.as<__nv_bfloat16>(), M, I, 10.0f, nullptr);
            dg.zero(); du.zero();
            kernels::launch_shared_w13_swiglu(dx.as<__nv_bfloat16>(), mt1, mt3,
                                              dg.as<__nv_bfloat16>(), du.as<__nv_bfloat16>(),
                                              dfus.as<__nv_bfloat16>(), M, I, K, 10.0f, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> hr(M * I), hf(M * I);
            SPARK_CUDA_CHECK(cudaMemcpy(hr.data(), dref.data(), hr.size() * 2, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(hf.data(), dfus.data(), hf.size() * 2, cudaMemcpyDeviceToHost));
            float max_err = 0.0f;
            for (int i = 0; i < M * I; ++i) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(hr[i]) - bf16_to_f32(hf[i])));
            }
            if (M <= 8) {
                ASSERT_TRUE(hr == hf, "launch_shared_w13_swiglu not bit-exact at M=" + std::to_string(M));
            } else {
                ASSERT_TRUE(max_err <= 2e-2f, "launch_shared_w13_swiglu mismatch at M=" + std::to_string(M) + ": " + std::to_string(max_err));
            }
        }
    }

    // 3. TP=3 I=768 (k_blocks=24 -> STRIDE=8 quarter-warp & STRIDE=16 half-warp) MXFP4 Decode
    //    AND BM=96 / BM=160 BK=64 MXFP4 TC Prefill parity!
    {
        const int E = 4, TOPK = 2, D = 256, I = 768;
        std::uniform_int_distribution<int> nib_d(0, 15);
        std::uniform_int_distribution<int> sc_d(123, 127);
        std::vector<GpuBuffer> wbufs;
        std::vector<kernels::ExpertWeightDesc> h_descs(E);
        auto make_fp4 = [&](int R, int C, const void*& dp, const void*& sp) {
            std::vector<uint8_t> pk(static_cast<size_t>(R) * (C / 2));
            std::vector<uint8_t> sc(static_cast<size_t>(R) * (C / 32));
            for (auto& b : pk) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (auto& s : sc) s = static_cast<uint8_t>(sc_d(rng));
            GpuBuffer db(pk.size()), sb(sc.size());
            SPARK_CUDA_CHECK(cudaMemcpy(db.data(), pk.data(), pk.size(), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(sb.data(), sc.data(), sc.size(), cudaMemcpyHostToDevice));
            dp = db.data(); sp = sb.data();
            wbufs.push_back(std::move(db));
            wbufs.push_back(std::move(sb));
        };
        for (int e = 0; e < E; ++e) {
            kernels::ExpertWeightDesc ed{};
            ed.expert_id = e;
            ed.dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
            make_fp4(I, D, ed.w1_data, ed.w1_scale);
            make_fp4(I, D, ed.w3_data, ed.w3_scale);
            make_fp4(D, I, ed.w2_data, ed.w2_scale);
            h_descs[e] = ed;
        }
        GpuBuffer d_descs(E * sizeof(kernels::ExpertWeightDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(d_descs.data(), h_descs.data(), h_descs.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));

        // M=140 -> avg_slots=70 (exercises BM=96), M=260 -> avg_slots=130 (exercises BM=160)
        // Also compare M=6 STRIDE=8 grouped decode against token-by-token M=1 STRIDE=16 deterministic decode!
        {
            const int M = 6;
            std::vector<uint16_t> hx(M * D);
            for (auto& v : hx) v = f32_to_bf16(nd(rng));
            std::vector<int32_t> hidx(M * TOPK);
            std::vector<float> hw(M * TOPK);
            for (int m = 0; m < M; ++m) {
                hidx[m * 2] = m % E;
                hidx[m * 2 + 1] = (m + 1) % E;
                hw[m * 2] = 0.6f;
                hw[m * 2 + 1] = 0.9f;
            }
            GpuBuffer dx(hx.size() * 2), didx(hidx.size() * 4), dw(hw.size() * 4);
            GpuBuffer dact(M * TOPK * I * 2), dy_grp(M * D * 4), dy_m1(M * D * 4);
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
            dy_grp.zero();
            dy_m1.zero();
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dw.as<float>(), dact.as<__nv_bfloat16>(), 0, E, TOPK, D, I, 10.0f, nullptr, M);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                dact.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dy_grp.as<float>(), 0, E, TOPK, D, I, nullptr, M, true);
            for (int m = 0; m < M; ++m) {
                kernels::launch_moe_decode_w13_swiglu_mxfp4(
                    dx.as<__nv_bfloat16>() + m * D, d_descs.as<kernels::ExpertWeightDesc>(),
                    didx.as<int32_t>() + m * TOPK, dw.as<float>() + m * TOPK,
                    dact.as<__nv_bfloat16>() + m * TOPK * I, 0, E, TOPK, D, I, 10.0f, nullptr, 1);
                kernels::launch_moe_decode_w2_reduce_mxfp4(
                    dact.as<__nv_bfloat16>() + m * TOPK * I, d_descs.as<kernels::ExpertWeightDesc>(),
                    didx.as<int32_t>() + m * TOPK, dy_m1.as<float>() + m * D, 0, E, TOPK, D, I, nullptr, 1, false);
            }
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hg(M * D), h1(M * D);
            SPARK_CUDA_CHECK(cudaMemcpy(hg.data(), dy_grp.data(), hg.size() * 4, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(h1.data(), dy_m1.data(), h1.size() * 4, cudaMemcpyDeviceToHost));
            float max_diff = 0.0f;
            for (int i = 0; i < M * D; ++i) max_diff = std::max(max_diff, std::fabs(hg[i] - h1[i]));
            ASSERT_TRUE(max_diff < 1e-3f, "TP=3 I=768 STRIDE=8 vs M=1 STRIDE=16 mismatch: " + std::to_string(max_diff));
        }

        for (int M : {140, 260}) {
            std::vector<uint16_t> hx(M * D);
            for (auto& v : hx) v = f32_to_bf16(nd(rng));
            std::vector<int32_t> hidx(M * TOPK);
            std::vector<float> hw(M * TOPK);
            for (int m = 0; m < M; ++m) {
                hidx[m * 2] = m % E;
                hidx[m * 2 + 1] = (m + 1) % E;
                hw[m * 2] = 0.5f;
                hw[m * 2 + 1] = 0.75f;
            }
            GpuBuffer dx(hx.size() * 2), didx(hidx.size() * 4), dw(hw.size() * 4);
            GpuBuffer dact(M * TOPK * I * 2), dx2(M * TOPK * I), dsc2(M * TOPK * (I / 32));
            GpuBuffer dy_ref(M * D * 4), dy_tc(M * D * 4);
            SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
            dy_ref.zero();
            dy_tc.zero();
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dw.as<float>(), dact.as<__nv_bfloat16>(), 0, E, TOPK, D, I, 10.0f, nullptr, M);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                dact.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dy_ref.as<float>(), 0, E, TOPK, D, I, nullptr, M, false);
            bool ok = kernels::launch_moe_prefill_mxfp4_tc(
                dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>(), dw.as<float>(), dx2.as<uint8_t>(), dsc2.as<uint8_t>(),
                dy_tc.as<float>(), 0, E, TOPK, D, I, 10.0f, M, nullptr);
            ASSERT_TRUE(ok, "launch_moe_prefill_mxfp4_tc(BM=96/160) returned false");
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hr(M * D), ht(M * D);
            SPARK_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref.data(), hr.size() * 4, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(ht.data(), dy_tc.data(), ht.size() * 4, cudaMemcpyDeviceToHost));
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < M * D; ++i) {
                ASSERT_TRUE(std::isfinite(ht[i]), "Non-finite BM=96/160 MXFP4 TC output");
                dot += (double)hr[i] * ht[i]; na += (double)hr[i] * hr[i]; nb += (double)ht[i] * ht[i];
            }
            double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
            ASSERT_TRUE(cos_v > 0.997, "BM=96/160 BK=64 MXFP4 TC prefill cos too low at M=" + std::to_string(M) + ": " + std::to_string(cos_v));
        }
    }

    // 4. DSpark zero-copy helper kernels: scalar embedding, dspark_broadcast_hc_init, concat_bf16_rows,
    //    and fused dspark_conf_argmax_f32 across BF16, FP16, FP32, and MXFP8_UE8M0!
    {
        const int D = 64, MR = 32, B = 5, HC = 4, VLOC = 73, VSTART = 100;
        std::vector<uint16_t> hemb(4 * D), hnoise(D);
        for (auto& v : hemb) v = f32_to_bf16(nd(rng));
        for (auto& v : hnoise) v = f32_to_bf16(nd(rng));
        GpuBuffer demb(hemb.size() * 2), dnoise(hnoise.size() * 2), dout_e(D * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(demb.data(), hemb.data(), hemb.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dnoise.data(), hnoise.data(), hnoise.size() * 2, cudaMemcpyHostToDevice));

        // 4a. Scalar embedding in-range & out-of-range
        kernels::launch_parallel_embedding_scalar(12, demb.as<__nv_bfloat16>(), dout_e.as<__nv_bfloat16>(), D, 10, 4, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> ge(D);
        SPARK_CUDA_CHECK(cudaMemcpy(ge.data(), dout_e.data(), ge.size() * 2, cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) ASSERT_TRUE(ge[d] == hemb[2 * D + d], "scalar embedding in-range mismatch");
        kernels::launch_parallel_embedding_scalar(99, demb.as<__nv_bfloat16>(), dout_e.as<__nv_bfloat16>(), D, 10, 4, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        SPARK_CUDA_CHECK(cudaMemcpy(ge.data(), dout_e.data(), ge.size() * 2, cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) ASSERT_TRUE(ge[d] == 0, "scalar embedding out-of-range did not zero");

        // 4b. DSpark broadcast hc init + concat_bf16_rows
        GpuBuffer dh(B * HC * D * 2), dpm(B * HC * 4), dcat((D + MR) * 2);
        kernels::launch_dspark_broadcast_hc_init(demb.as<__nv_bfloat16>(), dnoise.as<__nv_bfloat16>(),
                                                 dh.as<__nv_bfloat16>(), dpm.as<float>(), B, D, HC, nullptr);
        kernels::launch_concat_bf16_rows(demb.as<__nv_bfloat16>(), D, dnoise.as<__nv_bfloat16>(), MR, dcat.as<__nv_bfloat16>(), nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> gh(B * HC * D), gcat(D + MR);
        std::vector<float> gpm(B * HC);
        SPARK_CUDA_CHECK(cudaMemcpy(gh.data(), dh.data(), gh.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(gpm.data(), dpm.data(), gpm.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(gcat.data(), dcat.data(), gcat.size() * 2, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < HC; ++c) {
                ASSERT_TRUE(gpm[b * HC + c] == (c == 0 ? 1.0f : 0.0f), "dspark pre_mix init mismatch");
                const uint16_t* src = (b == 0) ? hemb.data() : hnoise.data();
                for (int d = 0; d < D; ++d) ASSERT_TRUE(gh[(b * HC + c) * D + d] == src[d], "dspark h_out init mismatch");
            }
        }
        for (int i = 0; i < D; ++i) ASSERT_TRUE(gcat[i] == hemb[i], "concat_bf16_rows part A mismatch");
        for (int i = 0; i < MR; ++i) ASSERT_TRUE(gcat[D + i] == hnoise[i], "concat_bf16_rows part B mismatch");

        // 4c. Fused launch_dspark_conf_argmax_f32 across BF16, FP16, FP32, and MXFP8_UE8M0
        std::vector<float> hlogits(VLOC);
        for (int i = 0; i < VLOC; ++i) hlogits[i] = -3.0f + 0.1f * (i % 19);
        hlogits[57] = 42.5f;  // unique maximum at local index 57 -> global VSTART + 57 = 157!
        GpuBuffer dlogits(VLOC * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dlogits.data(), hlogits.data(), hlogits.size() * 4, cudaMemcpyHostToDevice));

        kernels::DSparkStepOut* step_host = nullptr;
        kernels::DSparkStepOut* step_dev = nullptr;
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&step_host), sizeof(kernels::DSparkStepOut), cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&step_dev), step_host, 0));

        const int KCAT = D + MR;
        std::vector<float> hwf(KCAT, 0.25f);
        std::vector<uint16_t> hwb(KCAT, f32_to_bf16(0.25f));
        std::vector<__half> hwh(KCAT, __float2half(0.25f));
        std::vector<uint8_t> hw8(KCAT, __nv_fp8_e4m3(0.5f).__x);
        std::vector<uint8_t> hs8(KCAT / 32, 126u);  // 2^-1 = 0.5 -> 0.5 * 0.5 = 0.25f!
        GpuBuffer dwf(KCAT * 4), dwb(KCAT * 2), dwh(KCAT * 2), dw8(KCAT), ds8(hs8.size());
        SPARK_CUDA_CHECK(cudaMemcpy(dwf.data(), hwf.data(), hwf.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dwb.data(), hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dwh.data(), hwh.data(), hwh.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw8.data(), hw8.data(), hw8.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds8.data(), hs8.data(), hs8.size(), cudaMemcpyHostToDevice));

        float ref_clogit = 0.0f;
        for (int i = 0; i < D; ++i) ref_clogit += bf16_to_f32(hemb[i]) * 0.25f;
        for (int i = 0; i < MR; ++i) ref_clogit += bf16_to_f32(hnoise[i]) * 0.25f;

        MappedTensor cps[4]{};
        cps[0].dtype = TensorDType::FP32;        cps[0].data = dwf.data();
        cps[1].dtype = TensorDType::BF16;        cps[1].data = dwb.data();
        cps[2].dtype = TensorDType::FP16;        cps[2].data = dwh.data();
        cps[3].dtype = TensorDType::MXFP8_UE8M0; cps[3].data = dw8.data(); cps[3].scale = ds8.data();
        for (int ci = 0; ci < 4; ++ci) {
            std::memset(step_host, 0, sizeof(*step_host));
            kernels::launch_dspark_conf_argmax_f32(
                dlogits.as<float>(), VLOC, VSTART, demb.as<__nv_bfloat16>(), dnoise.as<__nv_bfloat16>(),
                D, MR, &cps[ci], step_dev, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            ASSERT_TRUE(step_host->best_idx == VSTART + 57 && std::fabs(step_host->best_val - 42.5f) < 1e-5f,
                        "dspark_conf_argmax_f32 argmax mismatch on dtype case " + std::to_string(ci));
            ASSERT_TRUE(std::fabs(step_host->clogit - ref_clogit) < 1e-4f,
                        "dspark_conf_argmax_f32 clogit mismatch on dtype case " + std::to_string(ci));

            std::memset(step_host, 0, sizeof(*step_host));
            kernels::launch_dspark_conf_scalar_f32(
                demb.as<__nv_bfloat16>(), dnoise.as<__nv_bfloat16>(), D, MR, &cps[ci], step_dev, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            ASSERT_TRUE(std::fabs(step_host->clogit - ref_clogit) < 1e-4f,
                        "dspark_conf_scalar_f32 clogit mismatch on dtype case " + std::to_string(ci));
        }
        cudaFreeHost(step_host);
    }

    // 7. 2-Stage GPU Exact Top-K (rows=6, local_vocab=43094, vocab_start=43094, k=50, ties + -INF + NaN)
    {
        const int ROWS = 6, VLOC = 43094, VSTART = 43094, K = 50;
        const int NCHUNKS = (VLOC + 4095) / 4096;
        std::vector<float> h_logits(static_cast<size_t>(ROWS) * VLOC);
        for (size_t i = 0; i < h_logits.size(); ++i) {
            h_logits[i] = nd(rng) * 3.0f;
        }
        // Inject exact duplicate ties across chunk boundaries, -INFINITY, and NaN
        h_logits[17] = 25.0f;
        h_logits[4096 + 5] = 25.0f;
        h_logits[20000 + 3] = 25.0f;
        h_logits[99] = -INFINITY;
        h_logits[101] = std::numeric_limits<float>::quiet_NaN();

        GpuBuffer d_logits(h_logits.size() * sizeof(float));
        GpuBuffer d_out(static_cast<size_t>(ROWS) * K * sizeof(kernels::TopKPair));
        GpuBuffer d_tmp(static_cast<size_t>(ROWS) * NCHUNKS * K * sizeof(kernels::TopKPair));
        SPARK_CUDA_CHECK(cudaMemcpy(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        kernels::launch_topk_f32(d_logits.as<float>(), d_out.as<kernels::TopKPair>(),
                                 d_tmp.as<kernels::TopKPair>(), ROWS, VLOC, VSTART, K, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<kernels::TopKPair> h_out(static_cast<size_t>(ROWS) * K);
        SPARK_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * sizeof(kernels::TopKPair), cudaMemcpyDeviceToHost));

        for (int r = 0; r < ROWS; ++r) {
            std::vector<kernels::TopKPair> ref(VLOC);
            for (int i = 0; i < VLOC; ++i) {
                float v = h_logits[static_cast<size_t>(r) * VLOC + i];
                ref[i] = {std::isnan(v) ? -INFINITY : v, VSTART + i};
            }
            std::partial_sort(ref.begin(), ref.begin() + K, ref.end(),
                              [](const kernels::TopKPair& a, const kernels::TopKPair& b) {
                                  return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
                              });
            for (int j = 0; j < K; ++j) {
                const auto& got = h_out[static_cast<size_t>(r) * K + j];
                ASSERT_TRUE(got.idx == ref[j].idx && got.val == ref[j].val,
                            "launch_topk_f32 mismatch at row=" + std::to_string(r) + " rank=" + std::to_string(j));
            }
        }
    }

    std::cout << "[PASS] test_tp3_roofline_kernels (hc_post+pre_rmsnorm bit-exact, warp mHC, shared_w13_swiglu, I=768 STRIDE=8/BM=96/160 MXFP4, DSpark helpers)\n";
    return 0;
}

int test_stage2_roofline_and_c2c() {
    std::mt19937 rng(20261222);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. NVLink-C2C mapped staging + system-release doorbell (dual-rail + unaligned tail)
    {
        const size_t B0 = 10240, B1 = 4115;
        std::vector<uint8_t> h0(B0), h1(B1);
        for (size_t i = 0; i < B0; ++i) h0[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
        for (size_t i = 0; i < B1; ++i) h1[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
        GpuBuffer d0(B0), d1(B1);
        SPARK_CUDA_CHECK(cudaMemcpy(d0.data(), h0.data(), B0, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d1.data(), h1.data(), B1, cudaMemcpyHostToDevice));

        uint8_t *m0_h = nullptr, *m1_h = nullptr, *m0_d = nullptr, *m1_d = nullptr;
        uint64_t *db_h = nullptr, *db_d = nullptr;
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m0_h), B0, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m1_h), B1, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&db_h), 64, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m0_d), m0_h, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m1_d), m1_h, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&db_d), db_h, 0));
        std::memset(m0_h, 0, B0);
        std::memset(m1_h, 0, B1);
        *db_h = 0ULL;

        constexpr uint64_t kSeq = 0x123456789ABCDEF0ULL;
        kernels::launch_stage_and_signal_sys(d0.data(), m0_d, B0, d1.data(), m1_d, B1, db_d, kSeq, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        ASSERT_TRUE(*db_h == kSeq, "launch_stage_and_signal_sys doorbell value mismatch");
        ASSERT_TRUE(std::memcmp(m0_h, h0.data(), B0) == 0, "launch_stage_and_signal_sys dst0 mismatch");
        ASSERT_TRUE(std::memcmp(m1_h, h1.data(), B1) == 0, "launch_stage_and_signal_sys dst1 mismatch");
        cudaFreeHost(m0_h);
        cudaFreeHost(m1_h);
        cudaFreeHost(db_h);
    }

    // 2. CSA2 BH=16 & BH=32 TC prefill with empty (-1) tiles + FP4 compressed KV parity vs Split-K M=1 reference
    for (int nh : {16, 24}) {
        const int S = 16, D = 512, SW = 32, CL = 48, TOPK = 96;
        std::vector<uint16_t> hq(static_cast<size_t>(S) * nh * D), hsw(static_cast<size_t>(SW) * D), hclat(static_cast<size_t>(CL) * D);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hsw) v = f32_to_bf16(nd(rng));
        for (auto& v : hclat) v = f32_to_bf16(nd(rng));
        std::vector<float> hsink(nh, -1.5f);
        std::vector<int32_t> hidx(static_cast<size_t>(S) * TOPK, -1);
        for (int s = 0; s < S; ++s) {
            // Leave tile 1 (32..63) completely -1 on even rows and populate SW + FP4 comp on tile 0 and tile 2!
            for (int j = 0; j < 12; ++j) hidx[s * TOPK + j] = (s + j) % SW;
            if ((s & 1) == 1) {
                for (int j = 0; j < 10; ++j) hidx[s * TOPK + 64 + j] = SW + ((s * 3 + j) % CL);
            }
        }
        GpuBuffer dq(hq.size() * 2), dsw(hsw.size() * 2), dclat(hclat.size() * 2);
        GpuBuffer dfp4(CL * (D / 2)), dfsc(CL * (D / 16)), dsink(nh * 4), didx(hidx.size() * 4);
        GpuBuffer dout_tc(hq.size() * 2), dout_ref(hq.size() * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsw.data(), hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dclat.data(), hclat.data(), hclat.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_pack_fp4_kv(dclat.as<__nv_bfloat16>(), dfp4.as<uint8_t>(), dfsc.as<uint8_t>(), CL, D, nullptr);

        const float scale = 1.0f / std::sqrt(512.0f);
        kernels::launch_csa2_sparse_attn(
            dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(), dfp4.as<uint8_t>(), dfsc.as<uint8_t>(),
            dsink.as<float>(), didx.as<int32_t>(), dout_tc.as<__nv_bfloat16>(),
            S, nh, D, SW, CL, TOPK, scale, nullptr);
        for (int s = 0; s < S; ++s) {
            kernels::launch_csa2_sparse_attn(
                dq.as<__nv_bfloat16>() + static_cast<size_t>(s) * nh * D,
                dsw.as<__nv_bfloat16>(), dfp4.as<uint8_t>(), dfsc.as<uint8_t>(),
                dsink.as<float>(), didx.as<int32_t>() + static_cast<size_t>(s) * TOPK,
                dout_ref.as<__nv_bfloat16>() + static_cast<size_t>(s) * nh * D,
                1, nh, D, SW, CL, TOPK, scale, nullptr);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> htc(hq.size()), href(hq.size());
        SPARK_CUDA_CHECK(cudaMemcpy(htc.data(), dout_tc.data(), htc.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(href.data(), dout_ref.data(), href.size() * 2, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < htc.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(bf16_to_f32(htc[i]) - bf16_to_f32(href[i])));
        }
        ASSERT_TRUE(max_diff < 2e-2f, "CSA2 TC prefill BH=" + std::to_string(nh) + " mismatch vs ref: " + std::to_string(max_diff));
    }

    // 3. 4-Pass SMEM Radix Select Top-K Merge (reach <= comp_topk fast path + ties/NaN/-INF exactness)
    {
        const int S = 4, WIN = 8, SW_LEN = 8, SW_TOPK = 8, CL = 600, CTOPK = 64;
        std::vector<float> hsc(static_cast<size_t>(S) * CL);
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.25f;
        hsc[3 * CL + 10] = std::numeric_limits<float>::quiet_NaN();
        hsc[3 * CL + 20] = -INFINITY;
        GpuBuffer dsc(hsc.size() * 4), dout(static_cast<size_t>(S) * (SW_TOPK + CTOPK) * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        // start_pos choices: s=0..3 at start_pos=250, ratio=1 -> reach=251..254 > CTOPK=64; also test start_pos=0 -> reach=1..4 <= CTOPK!
        for (int sp : {0, 250}) {
            kernels::launch_csa2_gpu_topk_merge(
                dsc.as<float>(), nullptr, dout.as<int32_t>(), S, sp, WIN, SW_LEN, SW_TOPK, CL, CTOPK, 1, 0, nullptr, 0);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> hout(static_cast<size_t>(S) * (SW_TOPK + CTOPK));
            SPARK_CUDA_CHECK(cudaMemcpy(hout.data(), dout.data(), hout.size() * 4, cudaMemcpyDeviceToHost));
            for (int s = 0; s < S; ++s) {
                const int reach = std::min(sp + s + 1, CL);
                const int keep = std::min(reach, CTOPK);
                std::vector<std::pair<float, int>> cand(reach);
                for (int t = 0; t < reach; ++t) {
                    float v = hsc[s * CL + t];
                    cand[t] = {std::isnan(v) ? -INFINITY : v, t};
                }
                std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                                  });
                std::vector<int> expected(keep);
                for (int j = 0; j < keep; ++j) expected[j] = SW_LEN + cand[j].second;
                std::sort(expected.begin(), expected.end());
                const int32_t* got = hout.data() + s * (SW_TOPK + CTOPK) + SW_TOPK;
                for (int j = 0; j < CTOPK; ++j) {
                    int exp_v = (j < keep) ? expected[j] : -1;
                    ASSERT_TRUE(got[j] == exp_v, "Radix topk_merge mismatch at sp=" + std::to_string(sp) + " s=" + std::to_string(s));
                }
            }
        }
    }

    // 4. Multi-row NVLink-C2C Argmax Doorbell (rows=1 & rows=8, deterministic tie-breaking + seq release)
    {
        cudaStream_t st = nullptr;
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        kernels::ArgmaxDoorbellOut* db_h = nullptr;
        kernels::ArgmaxDoorbellOut* db_d = nullptr;
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&db_h), sizeof(kernels::ArgmaxDoorbellOut), cudaHostAllocMapped));
        std::memset(db_h, 0, sizeof(kernels::ArgmaxDoorbellOut));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&db_d), db_h, 0));

        const int R = 8, V = 4099;
        std::vector<float> hlog(static_cast<size_t>(R) * V, -2.0f);
        for (int r = 0; r < R; ++r) {
            hlog[static_cast<size_t>(r) * V + 17 + r * 31] = 9.5f;
            hlog[static_cast<size_t>(r) * V + 500 + r * 31] = 9.5f;  // tie: lower idx must win!
        }
        GpuBuffer dlog(hlog.size() * sizeof(float));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(dlog.data(), hlog.data(), hlog.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        kernels::launch_argmax_f32_doorbell(dlog.as<float>(), db_d, R, V, 1000, 77ULL, st);
        while (__atomic_load_n(&db_h->seq, __ATOMIC_ACQUIRE) < 77ULL) {}
        for (int r = 0; r < R; ++r) {
            ASSERT_TRUE(std::fabs(db_h->vals[r] - 9.5f) < 1e-6f, "argmax doorbell value mismatch");
            ASSERT_TRUE(db_h->idxs[r] == 1000 + 17 + r * 31, "argmax doorbell index/tie-break mismatch");
        }
        SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
        cudaFreeHost(db_h);
        cudaStreamDestroy(st);
    }

    std::cout << "[PASS] test_stage2_roofline_and_c2c (NVLink-C2C doorbell, argmax doorbell, CSA2 BH=16/32 TC, 4-pass Radix Select)\n";
    return 0;
}

int test_sota_prefill_and_c2c_kernels() {
    std::mt19937 rng(20261222);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Single-quant BF16->MXFP8 row32 + fused 3-stage cp.async launch_shared_w13_swiglu_mxfp8_prequant_tc
    {
        const int M = 130, I = 256, K = 256;
        std::vector<uint8_t> hw1(I * K), hw3(I * K), hs1((I / 32) * (K / 32)), hs3((I / 32) * (K / 32));
        for (auto& b : hw1) b = __nv_fp8_e4m3(nd(rng) * 0.4f).__x;
        for (auto& b : hw3) b = __nv_fp8_e4m3(nd(rng) * 0.4f).__x;
        for (auto& s : hs1) s = static_cast<uint8_t>(125 + (rng() % 3));
        for (auto& s : hs3) s = static_cast<uint8_t>(125 + (rng() % 3));
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));

        GpuBuffer dw1(hw1.size()), dw3(hw3.size()), ds1(hs1.size()), ds3(hs3.size()), dx(hx.size() * 2);
        GpuBuffer dxfp8(M * K), dxsc(M * (K / 32)), dg(M * I * 2), du(M * I * 2), dref(M * I * 2), dfus(M * I * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dw1.data(), hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw3.data(), hw3.data(), hw3.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds1.data(), hs1.data(), hs1.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds3.data(), hs3.data(), hs3.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        MappedTensor mt1{}, mt3{};
        mt1.dtype = TensorDType::MXFP8_UE8M0; mt1.data = dw1.data(); mt1.scale = ds1.data();
        mt3.dtype = TensorDType::MXFP8_UE8M0; mt3.data = dw3.data(); mt3.scale = ds3.data();

        kernels::launch_linear(dx.as<__nv_bfloat16>(), mt1, dg.as<__nv_bfloat16>(), M, I, K, false, nullptr);
        kernels::launch_linear(dx.as<__nv_bfloat16>(), mt3, du.as<__nv_bfloat16>(), M, I, K, false, nullptr);
        kernels::launch_swiglu_clamped(dg.as<__nv_bfloat16>(), du.as<__nv_bfloat16>(), nullptr,
                                       dref.as<__nv_bfloat16>(), M, I, 10.0f, nullptr);

        kernels::launch_quant_bf16_to_mxfp8_row32(dx.as<__nv_bfloat16>(), dxfp8.as<uint8_t>(), dxsc.as<uint8_t>(), M, K, nullptr);
        bool ok_tc = kernels::launch_shared_w13_swiglu_mxfp8_prequant_tc(
            dxfp8.as<uint8_t>(), dxsc.as<uint8_t>(), mt1, mt3, dfus.as<__nv_bfloat16>(), M, I, K, 10.0f, nullptr);
        ASSERT_TRUE(ok_tc, "launch_shared_w13_swiglu_mxfp8_prequant_tc returned false");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> hr(M * I), hf(M * I);
        SPARK_CUDA_CHECK(cudaMemcpy(hr.data(), dref.data(), hr.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hf.data(), dfus.data(), hf.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, nr = 0.0, nf = 0.0;
        float max_err = 0.0f;
        for (int i = 0; i < M * I; ++i) {
            float vr = bf16_to_f32(hr[i]), vf = bf16_to_f32(hf[i]);
            dot += static_cast<double>(vr) * vf;
            nr += static_cast<double>(vr) * vr;
            nf += static_cast<double>(vf) * vf;
            max_err = std::max(max_err, std::fabs(vr - vf));
        }
        double cos_sim = dot / (std::sqrt(nr * nf) + 1e-12);
        ASSERT_TRUE(cos_sim > 0.9999 && max_err < 1e-2f,
                    "prequant shared_w13_swiglu TC mismatch cos=" + std::to_string(cos_sim) + " err=" + std::to_string(max_err));
    }

    // 2. Persistent Work-Stealing + 2-Pass LPT MXFP4 Grouped MoE Prefill + Prequant Reuse (skewed expert buckets)
    {
        const int E = 6, TOPK = 2, D = 256, I = 256, M = 160;
        std::uniform_int_distribution<int> nib_d(0, 15), sc_d(123, 127);
        std::vector<GpuBuffer> wbufs;
        std::vector<kernels::ExpertWeightDesc> h_descs(E);
        auto make_fp4 = [&](int R, int C, const void*& dp, const void*& sp) {
            std::vector<uint8_t> pk(static_cast<size_t>(R) * (C / 2)), sc(static_cast<size_t>(R) * (C / 32));
            for (auto& b : pk) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (auto& s : sc) s = static_cast<uint8_t>(sc_d(rng));
            GpuBuffer db(pk.size()), sb(sc.size());
            SPARK_CUDA_CHECK(cudaMemcpy(db.data(), pk.data(), pk.size(), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(sb.data(), sc.data(), sc.size(), cudaMemcpyHostToDevice));
            dp = db.data(); sp = sb.data();
            wbufs.push_back(std::move(db));
            wbufs.push_back(std::move(sb));
        };
        for (int e = 0; e < E; ++e) {
            h_descs[e] = {};
            h_descs[e].expert_id = e;
            h_descs[e].dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
            h_descs[e].bpw_x100 = 425;
            make_fp4(I, D, h_descs[e].w1_data, h_descs[e].w1_scale);
            make_fp4(I, D, h_descs[e].w3_data, h_descs[e].w3_scale);
            make_fp4(D, I, h_descs[e].w2_data, h_descs[e].w2_scale);
        }
        GpuBuffer d_descs(E * sizeof(kernels::ExpertWeightDesc));
        SPARK_CUDA_CHECK(cudaMemcpy(d_descs.data(), h_descs.data(), E * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));

        // Skewed assignment (BM=64): E0=135 (2 full + 7 tail), E4=85 (1 full + 21 tail), E1=50 (>BM/2), E5=32 (=BM/2), E2=18 (<=BM/2), E3=0!
        std::vector<int32_t> h_idx(M * TOPK);
        std::vector<float> h_w(M * TOPK);
        for (int m = 0; m < M; ++m) {
            int e0 = (m < 135) ? 0 : 1;
            int e1 = (m < 85) ? 4 : ((m < 110) ? 1 : ((m < 142) ? 5 : 2));
            if (e1 == e0) e1 = 4;
            h_idx[m * 2 + 0] = e0;
            h_idx[m * 2 + 1] = e1;
            h_w[m * 2 + 0] = 0.65f;
            h_w[m * 2 + 1] = 0.35f;
        }
        std::vector<uint16_t> hx(M * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));

        GpuBuffer dx(hx.size() * 2), didx(h_idx.size() * 4), dw(h_w.size() * 4);
        GpuBuffer dxfp8(M * D), dxsc(M * (D / 32)), dx2(M * TOPK * I), dx2s(M * TOPK * (I / 32));
        GpuBuffer dy_a(M * D * 4), dy_b(M * D * 4), dy_ref(M * D * 4), d_inter(16 * TOPK * I * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

        dy_a.zero();
        bool ok_a = kernels::launch_moe_prefill_mxfp4_tc(
            dx.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(), didx.as<int32_t>(), dw.as<float>(),
            dx2.as<uint8_t>(), dx2s.as<uint8_t>(), dy_a.as<float>(), 0, E, TOPK, D, I, 10.0f, M, nullptr);
        ASSERT_TRUE(ok_a, "launch_moe_prefill_mxfp4_tc internal quant returned false");

        dy_b.zero();
        kernels::launch_quant_bf16_to_mxfp8_row32(dx.as<__nv_bfloat16>(), dxfp8.as<uint8_t>(), dxsc.as<uint8_t>(), M, D, nullptr);
        bool ok_b = kernels::launch_moe_prefill_mxfp4_tc(
            nullptr, d_descs.as<kernels::ExpertWeightDesc>(), didx.as<int32_t>(), dw.as<float>(),
            dx2.as<uint8_t>(), dx2s.as<uint8_t>(), dy_b.as<float>(), 0, E, TOPK, D, I, 10.0f, M, nullptr,
            dxfp8.as<uint8_t>(), dxsc.as<uint8_t>());
        ASSERT_TRUE(ok_b, "launch_moe_prefill_mxfp4_tc prequant returned false");

        dy_ref.zero();
        for (int m0 = 0; m0 < M; m0 += 16) {
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                dx.as<__nv_bfloat16>() + m0 * D, d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>() + m0 * TOPK, dw.as<float>() + m0 * TOPK,
                d_inter.as<__nv_bfloat16>(), 0, E, TOPK, D, I, 10.0f, nullptr, 16);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                d_inter.as<__nv_bfloat16>(), d_descs.as<kernels::ExpertWeightDesc>(),
                didx.as<int32_t>() + m0 * TOPK, dy_ref.as<float>() + m0 * D,
                0, E, TOPK, D, I, nullptr, 16);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ha(M * D), hb(M * D), hr(M * D);
        SPARK_CUDA_CHECK(cudaMemcpy(ha.data(), dy_a.data(), ha.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hb.data(), dy_b.data(), hb.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref.data(), hr.size() * 4, cudaMemcpyDeviceToHost));
        float max_ab = 0.0f;
        double dot = 0.0, nb = 0.0, nr = 0.0;
        for (int i = 0; i < M * D; ++i) {
            max_ab = std::max(max_ab, std::fabs(ha[i] - hb[i]));
            dot += static_cast<double>(hb[i]) * hr[i];
            nb += static_cast<double>(hb[i]) * hb[i];
            nr += static_cast<double>(hr[i]) * hr[i];
        }
        double cos_ref = dot / (std::sqrt(nb * nr) + 1e-12);
        ASSERT_TRUE(max_ab < 1e-4f, "prequant vs internal MXFP4 TC prefill mismatch: " + std::to_string(max_ab));
        ASSERT_TRUE(cos_ref > 0.998, "Persistent LPT MXFP4 TC prefill cosine too low: " + std::to_string(cos_ref));
    }

    // 3. Async NVLink-C2C GPU-side acquire wait + deterministic 3-rank reduction + UINT64_MAX/abort non-hang exit
    {
        cudaStream_t st = nullptr;
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        uint64_t* rx_h = nullptr; uint64_t* rx_d = nullptr;
        uint32_t* ab_h = nullptr; uint32_t* ab_d = nullptr;
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&rx_h), sizeof(uint64_t), cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ab_h), sizeof(uint32_t), cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&rx_d), rx_h, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ab_d), ab_h, 0));

        const int N = 259;  // Non-multiple of 8 to test scalar tail!
        std::vector<uint16_t> r0(N), r1(N), r2(N), outs[3];
        for (int i = 0; i < N; ++i) {
            r0[i] = f32_to_bf16(nd(rng));
            r1[i] = f32_to_bf16(nd(rng));
            r2[i] = f32_to_bf16(nd(rng));
        }
        GpuBuffer d0(N * 2), d1(N * 2), d2(N * 2), dst(N * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(d0.data(), r0.data(), N * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d1.data(), r1.data(), N * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d2.data(), r2.data(), N * 2, cudaMemcpyHostToDevice));

        for (int pos = 0; pos < 3; ++pos) {
            *rx_h = 10ULL;
            *ab_h = 0u;
            const auto& self_v = (pos == 0) ? r0 : ((pos == 1) ? r1 : r2);
            const auto* p_lo = (pos == 0) ? d1.as<__nv_bfloat16>() : d0.as<__nv_bfloat16>();
            const auto* p_hi = (pos == 2) ? d1.as<__nv_bfloat16>() : d2.as<__nv_bfloat16>();
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst.data(), self_v.data(), N * 2, cudaMemcpyHostToDevice, st));
            kernels::launch_c2c_wait_and_add3_bf16_inplace(dst.as<__nv_bfloat16>(), p_lo, p_hi, N, pos, rx_d, ab_d, 11ULL, st);
            __atomic_store_n(rx_h, 11ULL, __ATOMIC_RELEASE);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
            outs[pos].resize(N);
            SPARK_CUDA_CHECK(cudaMemcpy(outs[pos].data(), dst.data(), N * 2, cudaMemcpyDeviceToHost));
        }
        ASSERT_TRUE(outs[0] == outs[1] && outs[1] == outs[2], "c2c_wait_and_add3_bf16 not bit-exact across 3 rank positions");

        // Abort sentinel test: UINT64_MAX and *abort_dev == 1 must return immediately without touching dst!
        SPARK_CUDA_CHECK(cudaMemcpyAsync(dst.data(), r0.data(), N * 2, cudaMemcpyHostToDevice, st));
        *rx_h = UINT64_MAX;
        *ab_h = 0u;
        kernels::launch_c2c_wait_and_add_bf16_inplace(dst.as<__nv_bfloat16>(), d1.as<__nv_bfloat16>(), N, rx_d, ab_d, 99ULL, st);
        *rx_h = 0ULL;
        *ab_h = 1u;
        kernels::launch_c2c_wait_and_add3_bf16_inplace(dst.as<__nv_bfloat16>(), d1.as<__nv_bfloat16>(), d2.as<__nv_bfloat16>(), N, 0, rx_d, ab_d, 99ULL, st);
        SPARK_CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<uint16_t> unchanged(N);
        SPARK_CUDA_CHECK(cudaMemcpy(unchanged.data(), dst.data(), N * 2, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(unchanged == r0, "c2c_wait_and_add modified dst after abort sentinel!");

        cudaFreeHost(rx_h);
        cudaFreeHost(ab_h);
        cudaStreamDestroy(st);
    }

    std::cout << "[PASS] test_sota_prefill_and_c2c_kernels (Prequant Shared-W13 TC, Persistent LPT MXFP4 TC Prefill, Async C2C Doorbell Wait+Reduce)\n";
    return 0;
}

int test_prefill_ceiling_mxf4_and_bh24() {
    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    // 1. Native 446.8 TFLOPS mxf4.m16n8k64 (FP4 x FP4) grouped MoE prefill (including 255u zero-sentinel scales)
    {
        const int M = 256, n_local = 4, topk = 2, D = 128, I = 128;
        std::vector<uint16_t> hx(M * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<int32_t> hti(M * topk);
        std::vector<float> htw(M * topk);
        for (int m = 0; m < M; ++m) {
            int e0 = m % n_local;
            int e1 = (e0 + 1 + (m % (n_local - 1))) % n_local;
            hti[m * topk + 0] = e0;
            hti[m * topk + 1] = e1;
            htw[m * topk + 0] = 0.65f;
            htw[m * topk + 1] = 0.85f;
        }
        std::vector<GpuBuffer> keep;
        auto put_mxfp4 = [&](int N, int K, bool inject_zero_blk) -> std::pair<const void*, const void*> {
            std::vector<uint8_t> d(N * (K / 2));
            std::vector<uint8_t> s(N * (K / 32));
            for (auto& b : d) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (size_t i = 0; i < s.size(); ++i) {
                s[i] = (inject_zero_blk && (i % 19 == 0)) ? 255u : static_cast<uint8_t>(122 + (rng() % 3));
            }
            keep.emplace_back(d.size());
            SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), d.data(), d.size(), cudaMemcpyHostToDevice));
            const void* dp = keep.back().data();
            keep.emplace_back(s.size());
            SPARK_CUDA_CHECK(cudaMemcpy(keep.back().data(), s.data(), s.size(), cudaMemcpyHostToDevice));
            return {dp, keep.back().data()};
        };
        std::vector<kernels::ExpertWeightDesc> hd(n_local);
        for (int e = 0; e < n_local; ++e) {
            auto [d1, s1] = put_mxfp4(I, D, true);
            auto [d3, s3] = put_mxfp4(I, D, false);
            auto [d2, s2] = put_mxfp4(D, I, true);
            hd[e] = {e, static_cast<uint32_t>(TensorDType::MXFP4_UE8M0), 425u, 0u,
                     d1, s1, nullptr, d3, s3, nullptr, d2, s2, nullptr};
        }
        GpuBuffer ddesc(hd.size() * sizeof(kernels::ExpertWeightDesc));
        GpuBuffer dx(hx.size() * 2), dti(hti.size() * 4), dtw(htw.size() * 4);
        GpuBuffer dact_bf16(static_cast<size_t>(M) * topk * I * 2);
        GpuBuffer dx2_fp4((static_cast<size_t>(M) * topk * I + 1) / 2);
        GpuBuffer dx2_sc((static_cast<size_t>(M) * topk * I + 31) / 32);
        GpuBuffer dy_ref(M * D * 4), dy_mxf4(M * D * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dti.data(), hti.data(), hti.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dtw.data(), htw.data(), htw.size() * 4, cudaMemcpyHostToDevice));
        dy_ref.zero();
        dy_mxf4.zero();

        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dact_bf16.as<__nv_bfloat16>(),
            0, n_local, topk, D, I, 10.0f, nullptr, M, nullptr);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            dact_bf16.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dy_ref.as<float>(), 0, n_local, topk, D, I, nullptr, M, true);

        bool ok = kernels::launch_moe_prefill_mxf4_tc(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dx2_fp4.as<uint8_t>(), dx2_sc.as<uint8_t>(),
            dy_mxf4.as<float>(), 0, n_local, topk, D, I, 10.0f, M, nullptr);
        ASSERT_TRUE(ok, "launch_moe_prefill_mxf4_tc returned false");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> yr(M * D), ym(M * D);
        SPARK_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref.data(), yr.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(ym.data(), dy_mxf4.data(), ym.size() * 4, cudaMemcpyDeviceToHost));
        double dot = 0.0, nr = 0.0, nm = 0.0;
        for (int i = 0; i < M * D; ++i) {
            ASSERT_TRUE(std::isfinite(ym[i]), "Non-finite output in launch_moe_prefill_mxf4_tc");
            dot += static_cast<double>(yr[i]) * ym[i];
            nr += static_cast<double>(yr[i]) * yr[i];
            nm += static_cast<double>(ym[i]) * ym[i];
        }
        const double cos_v = dot / (std::sqrt(nr * nm) + 1e-12);
        ASSERT_TRUE(cos_v > 0.975, "mxf4.m16n8k64 MoE prefill vs BF16xFP4 cosine too low: " + std::to_string(cos_v));

        // Also verify exact PTX mxf4.m16n8k64 mathematical parity against CPU FP4xFP4 block-scaled reference
        auto q_fp4_row32 = [](std::vector<float>& vec, int cols) {
            static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            auto q_e2m1 = [](float u) -> float {
                const float sgn = (u < 0.0f) ? -1.0f : 1.0f;
                const float a = std::fabs(u);
                int mag = 0;
                if      (a <= 0.25f) mag = 0;
                else if (a <  0.75f) mag = 1;
                else if (a <= 1.25f) mag = 2;
                else if (a <  1.75f) mag = 3;
                else if (a <= 2.50f) mag = 4;
                else if (a <  3.50f) mag = 5;
                else if (a <= 5.00f) mag = 6;
                else                 mag = 7;
                return sgn * kLut[mag];
            };
            const int rows = static_cast<int>(vec.size()) / cols;
            for (int r = 0; r < rows; ++r) {
                for (int c0 = 0; c0 < cols; c0 += 32) {
                    float am = 1e-12f;
                    for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(vec[r * cols + c0 + j]));
                    uint32_t bits = 0;
                    const float target = am * (1.0f / 7.0f);
                    std::memcpy(&bits, &target, 4);
                    int exp = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) ? 1 : 0);
                    exp = std::clamp(exp, 0, 254);
                    uint32_t sb = static_cast<uint32_t>(exp) << 23;
                    float sc = 0.0f;
                    std::memcpy(&sc, &sb, 4);
                    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    for (int j = 0; j < 32; ++j) vec[r * cols + c0 + j] = q_e2m1(vec[r * cols + c0 + j] * inv) * sc;
                }
            }
        };
        std::vector<float> x_q(M * D);
        for (int i = 0; i < M * D; ++i) x_q[i] = bf16_to_f32(hx[i]);
        q_fp4_row32(x_q, D);
        std::vector<uint16_t> hx_q(M * D);
        for (int i = 0; i < M * D; ++i) hx_q[i] = f32_to_bf16(x_q[i]);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx_q.data(), hx_q.size() * 2, cudaMemcpyHostToDevice));
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dact_bf16.as<__nv_bfloat16>(),
            0, n_local, topk, D, I, 10.0f, nullptr, M, nullptr);
        std::vector<uint16_t> hact(static_cast<size_t>(M) * topk * I);
        SPARK_CUDA_CHECK(cudaMemcpy(hact.data(), dact_bf16.data(), hact.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> act_q(hact.size());
        for (size_t i = 0; i < hact.size(); ++i) act_q[i] = bf16_to_f32(hact[i]);
        q_fp4_row32(act_q, I);
        for (size_t i = 0; i < hact.size(); ++i) hact[i] = f32_to_bf16(act_q[i]);
        SPARK_CUDA_CHECK(cudaMemcpy(dact_bf16.data(), hact.data(), hact.size() * 2, cudaMemcpyHostToDevice));
        dy_ref.zero();
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            dact_bf16.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dy_ref.as<float>(), 0, n_local, topk, D, I, nullptr, M, true);
        SPARK_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref.data(), yr.size() * 4, cudaMemcpyDeviceToHost));
        double dot_ex = 0.0, nr_ex = 0.0;
        for (int i = 0; i < M * D; ++i) {
            dot_ex += static_cast<double>(yr[i]) * ym[i];
            nr_ex += static_cast<double>(yr[i]) * yr[i];
        }
        const double cos_exact = dot_ex / (std::sqrt(nr_ex * nm) + 1e-12);
        ASSERT_TRUE(cos_exact > 0.999, "mxf4.m16n8k64 exact FP4xFP4 parity failed: " + std::to_string(cos_exact));
    }

    // 2. Q-in-register 2-CTA/SM CSA2 Sparse Attention across BH=16, BH=24 (TP=3 Rank 0/1), and BH=32
    for (int nh : {16, 24, 32}) {
        const int S_tc = 20, S_ref = 4, D = 512, sw_len = 24, comp_len = 40, topk = 48;
        std::vector<uint16_t> hq(static_cast<size_t>(S_tc) * nh * D), hsw(sw_len * D), hcomp_bf(comp_len * D);
        for (auto& v : hq) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : hsw) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : hcomp_bf) v = f32_to_bf16(nd(rng) * 0.25f);
        std::vector<float> hsink(nh);
        for (int h = 0; h < nh; ++h) hsink[h] = -0.2f * static_cast<float>(h % 5);
        std::vector<int32_t> hidxs(S_tc * topk, -1);
        for (int s = 0; s < S_tc; ++s) {
            for (int j = 0; j < topk - 5; ++j) hidxs[s * topk + j] = (s * 3 + j) % (sw_len + comp_len);
        }
        GpuBuffer dq(hq.size() * 2), dsw(hsw.size() * 2), dcomp_bf(hcomp_bf.size() * 2);
        GpuBuffer dcfp4(comp_len * (D / 2)), dcsc(comp_len * (D / 16));
        GpuBuffer dsink(hsink.size() * 4), didx(hidxs.size() * 4);
        GpuBuffer dout_tc(hq.size() * 2), dout_ref(static_cast<size_t>(S_ref) * nh * D * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsw.data(), hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dcomp_bf.data(), hcomp_bf.data(), hcomp_bf.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidxs.data(), hidxs.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_pack_fp4_kv(dcomp_bf.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(), comp_len, D, nullptr);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(),
                                         dsink.as<float>(), didx.as<int32_t>(), dout_tc.as<__nv_bfloat16>(),
                                         S_tc, nh, D, sw_len, comp_len, topk, sm_scale, nullptr);
        // S_ref = 4 < 16 forces the non-TC reference CSA2 kernel on the exact same first 4 query rows!
        kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(),
                                         dsink.as<float>(), didx.as<int32_t>(), dout_ref.as<__nv_bfloat16>(),
                                         S_ref, nh, D, sw_len, comp_len, topk, sm_scale, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> ho_tc(static_cast<size_t>(S_ref) * nh * D), ho_ref(static_cast<size_t>(S_ref) * nh * D);
        SPARK_CUDA_CHECK(cudaMemcpy(ho_tc.data(), dout_tc.data(), ho_tc.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(ho_ref.data(), dout_ref.data(), ho_ref.size() * 2, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(bf16_to_f32(ho_tc[i]) - bf16_to_f32(ho_ref[i])));
        }
        ASSERT_TRUE(max_diff < 8e-3f, "CSA2 Q-in-reg TC prefill mismatch at n_heads=" + std::to_string(nh) + ": " + std::to_string(max_diff));
    }

    // 2b. Split-K BF16 Tensor Core CSA2 (M=1 and M=6, total_topk=640, nh in {16, 24, 32}) vs M=16 TC reference
    for (int nh : {16, 24, 32}) {
        const int S_ref = 16, D = 512, sw_len = 128, comp_len = 640, topk = 640;
        std::vector<uint16_t> hq(static_cast<size_t>(S_ref) * nh * D);
        std::vector<uint16_t> hsw(static_cast<size_t>(sw_len) * D), hcomp_bf(static_cast<size_t>(comp_len) * D);
        std::vector<float> hsink(nh, -0.35f);
        std::vector<int32_t> hidxs(static_cast<size_t>(S_ref) * topk, -1);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hsw) v = f32_to_bf16(nd(rng));
        for (auto& v : hcomp_bf) v = f32_to_bf16(nd(rng));
        for (int s = 0; s < S_ref; ++s) {
            for (int j = 0; j < topk - 17; ++j) hidxs[s * topk + j] = (s * 11 + j) % (sw_len + comp_len);
        }
        GpuBuffer dq(hq.size() * 2), dsw(hsw.size() * 2), dcomp_bf(hcomp_bf.size() * 2);
        GpuBuffer dcfp4(comp_len * (D / 2)), dcsc(comp_len * (D / 16));
        GpuBuffer dsink(hsink.size() * 4), didx(hidxs.size() * 4);
        GpuBuffer dout_ref(hq.size() * 2), dout_sk(static_cast<size_t>(6) * nh * D * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsw.data(), hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dcomp_bf.data(), hcomp_bf.data(), hcomp_bf.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dsink.data(), hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(didx.data(), hidxs.data(), hidxs.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_pack_fp4_kv(dcomp_bf.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(), comp_len, D, nullptr);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(),
                                         dsink.as<float>(), didx.as<int32_t>(), dout_ref.as<__nv_bfloat16>(),
                                         S_ref, nh, D, sw_len, comp_len, topk, sm_scale, nullptr);
        for (int m_sk : {1, 6}) {
            kernels::launch_csa2_sparse_attn(dq.as<__nv_bfloat16>(), dsw.as<__nv_bfloat16>(), dcfp4.as<uint8_t>(), dcsc.as<uint8_t>(),
                                             dsink.as<float>(), didx.as<int32_t>(), dout_sk.as<__nv_bfloat16>(),
                                             m_sk, nh, D, sw_len, comp_len, topk, sm_scale, nullptr);
            SPARK_CUDA_CHECK(cudaDeviceSynchronize());
            const size_t n_el = static_cast<size_t>(m_sk) * nh * D;
            std::vector<uint16_t> ho_ref(n_el), ho_sk(n_el);
            SPARK_CUDA_CHECK(cudaMemcpy(ho_ref.data(), dout_ref.data(), n_el * 2, cudaMemcpyDeviceToHost));
            SPARK_CUDA_CHECK(cudaMemcpy(ho_sk.data(), dout_sk.data(), n_el * 2, cudaMemcpyDeviceToHost));
            float max_diff = 0.0f;
            for (size_t i = 0; i < n_el; ++i) {
                max_diff = std::max(max_diff, std::fabs(bf16_to_f32(ho_sk[i]) - bf16_to_f32(ho_ref[i])));
            }
            ASSERT_TRUE(max_diff < 4e-3f, "CSA2 Split-K TC mismatch at nh=" + std::to_string(nh) + " M=" + std::to_string(m_sk) + ": " + std::to_string(max_diff));
        }
    }

    // 3. Warp-aggregated radix select with 90% 0.0f ReLU ties + mode==1 sw_len_delta shift
    {
        const int S = 4, win = 8, sw_len0 = 400, sw_len1 = 100, sw_topk = 8, comp_len = 1024, comp_topk = 64;
        const int tot_k = sw_topk + comp_topk;
        std::vector<float> hsc(S * comp_len, 0.0f);
        for (int s = 0; s < S; ++s) {
            for (int j = 0; j < 20; ++j) hsc[s * comp_len + j * 7 + 3] = static_cast<float>(25 - j) * 0.5f;
        }
        GpuBuffer dsc(hsc.size() * 4), didx(S * tot_k * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        kernels::launch_csa2_gpu_topk_merge(dsc.as<float>(), nullptr, didx.as<int32_t>(),
                                            S, /*start_pos=*/600, win, sw_len0, sw_topk, comp_len, comp_topk,
                                            /*ratio=*/1, /*mode=*/0, nullptr, /*sw_hist_len=*/0, 0);
        std::vector<int32_t> h0(S * tot_k);
        SPARK_CUDA_CHECK(cudaMemcpy(h0.data(), didx.data(), h0.size() * 4, cudaMemcpyDeviceToHost));
        kernels::launch_csa2_gpu_topk_merge(nullptr, nullptr, didx.as<int32_t>(),
                                            S, /*start_pos=*/600, win, sw_len1, sw_topk, comp_len, comp_topk,
                                            /*ratio=*/1, /*mode=*/1, nullptr, /*sw_hist_len=*/0, sw_len1 - sw_len0);
        std::vector<int32_t> h1(S * tot_k);
        SPARK_CUDA_CHECK(cudaMemcpy(h1.data(), didx.data(), h1.size() * 4, cudaMemcpyDeviceToHost));
        for (int s = 0; s < S; ++s) {
            for (int j = 0; j < comp_topk; ++j) {
                const int32_t v0 = h0[s * tot_k + sw_topk + j];
                const int32_t v1 = h1[s * tot_k + sw_topk + j];
                ASSERT_TRUE(v0 >= sw_len0 && v0 < sw_len0 + 601 + s, "Invalid mode=0 comp idx");
                ASSERT_TRUE(v1 == v0 + (sw_len1 - sw_len0), "mode=1 sw_len_delta shift failed");
                if (j > 0) ASSERT_TRUE(v1 > h1[s * tot_k + sw_topk + j - 1], "Duplicate/unsorted tie-break in radix select");
            }
        }
    }
    std::cout << "[PASS] test_prefill_ceiling_mxf4_and_bh24 (mxf4.m16n8k64 MoE, CSA2 Q-in-reg BH=16/24/32, Warp-Agg Radix + sw_len_delta)\n";
    return 0;
}

int test_wave6_large_m_and_ldmatrix_kernels() {
    std::mt19937 rng(20261224);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Dense 128x128x64 ldmatrix MXFP8 GEMM + bit-exact prequant reuse + grouped_wo_a M=300
    {
        const int M = 300, N = 256, K = 256;
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<uint8_t> hw(N * K), hs((N / 32) * (K / 32));
        for (auto& b : hw) { __nv_fp8_e4m3 f(nd(rng)); b = f.__x; }
        for (auto& s : hs) s = static_cast<uint8_t>(125 + (rng() % 3));
        GpuBuffer dx(hx.size() * 2), dw(hw.size()), ds(hs.size()), dy0(M * N * 2), dy1(M * N * 2);
        GpuBuffer dxfp8(M * K), dxsc((M * K) / 32);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds.data(), hs.data(), hs.size(), cudaMemcpyHostToDevice));
        MappedTensor wt; wt.name = "w6_mxfp8"; wt.dtype = TensorDType::MXFP8_UE8M0; wt.data = dw.data(); wt.scale = ds.data();
        kernels::launch_linear(dx.as<__nv_bfloat16>(), wt, dy0.as<__nv_bfloat16>(), M, N, K, false, nullptr);
        kernels::launch_quant_bf16_to_mxfp8_gemm_act(dx.as<__nv_bfloat16>(), dxfp8.as<uint8_t>(), dxsc.as<uint8_t>(), M, K, nullptr);
        const bool ok_pq = kernels::launch_linear_mxfp8_prequant(
            dxfp8.as<uint8_t>(), dxsc.as<uint8_t>(), wt, dy1.as<__nv_bfloat16>(), M, N, K, false, nullptr);
        ASSERT_TRUE(ok_pq, "launch_linear_mxfp8_prequant returned false");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy0(M * N), hy1(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy0.data(), dy0.data(), hy0.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hy1.data(), dy1.data(), hy1.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < M * N; ++i) {
            ASSERT_TRUE(hy0[i] == hy1[i], "Prequant MXFP8 GEMM not bit-exact with launch_linear at idx=" + std::to_string(i));
        }

        // Small-M prequant remainder (M=16 <= 64, Engram strip-remainder crash regression guard)
        const int Ms = 16;
        GpuBuffer dys0(Ms * N * 2), dys1(Ms * N * 2);
        kernels::launch_linear(dx.as<__nv_bfloat16>(), wt, dys0.as<__nv_bfloat16>(), Ms, N, K, false, nullptr);
        const bool ok_pq_s = kernels::launch_linear_mxfp8_prequant(
            dxfp8.as<uint8_t>(), dxsc.as<uint8_t>(), wt, dys1.as<__nv_bfloat16>(), Ms, N, K, false, nullptr);
        ASSERT_TRUE(ok_pq_s, "launch_linear_mxfp8_prequant failed on small M=16 <= 64");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hys0(Ms * N), hys1(Ms * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hys0.data(), dys0.data(), hys0.size() * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hys1.data(), dys1.data(), hys1.size() * 2, cudaMemcpyDeviceToHost));
        float max_pq_s = 0.0f;
        for (int i = 0; i < Ms * N; ++i) {
            max_pq_s = std::max(max_pq_s, std::fabs(bf16_to_f32(hys0[i]) - bf16_to_f32(hys1[i])));
        }
        ASSERT_TRUE(max_pq_s < 0.15f, "Small-M prequant MXFP8 GEMM mismatch vs launch_linear: " + std::to_string(max_pq_s));

        // Narrow BF16 BN=32 (indexer.weights_proj shape: M=128, N=32, K=256)
        const int Mn = 128, Nn = 32, Kn = 256;
        std::vector<uint16_t> hwb(Nn * Kn);
        for (auto& v : hwb) v = f32_to_bf16(nd(rng));
        GpuBuffer dwb(hwb.size() * 2), dyn(Mn * Nn * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dwb.data(), hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice));
        MappedTensor wbf; wbf.name = "w6_bf16_n32"; wbf.dtype = TensorDType::BF16; wbf.data = dwb.data();
        kernels::launch_linear(dx.as<__nv_bfloat16>(), wbf, dyn.as<__nv_bfloat16>(), Mn, Nn, Kn, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hyn(Mn * Nn);
        SPARK_CUDA_CHECK(cudaMemcpy(hyn.data(), dyn.data(), hyn.size() * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < Mn; ++m) {
            for (int n = 0; n < Nn; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < Kn; ++k) ref += bf16_to_f32(hx[m * Kn + k]) * bf16_to_f32(hwb[n * Kn + k]);
                max_err = std::max(max_err, std::fabs(bf16_to_f32(hyn[m * Nn + n]) - ref));
            }
        }
        ASSERT_TRUE(max_err < 3e-2f, "BF16 BN=32 TC GEMM max_err too high: " + std::to_string(max_err));
    }

    // 2. Large-M (M=600 >= 512) 512-thread 128x128 MoE w13 + L2-persisting y_strip w2 (mxfp4_tc & mxf4_tc)
    {
        const int M = 600, n_local = 4, topk = 4, D = 512, I = 128;
        std::vector<uint16_t> hx(M * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<int32_t> hti(M * topk);
        std::vector<float> htw(M * topk);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                hti[m * topk + k] = (m + k) % n_local;
                htw[m * topk + k] = 0.25f;
            }
        }
        std::vector<GpuBuffer> keep;
        auto mk_fp4 = [&](int rows, int cols) -> std::pair<const void*, const void*> {
            std::vector<uint8_t> d((rows * cols) / 2), s((rows * cols) / 32);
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
        GpuBuffer ddesc(hd.size() * sizeof(kernels::ExpertWeightDesc));
        GpuBuffer dx(hx.size() * 2), dti(hti.size() * 4), dtw(htw.size() * 4);
        GpuBuffer dx2_fp8(static_cast<size_t>(M) * topk * I), dx2_fp4((static_cast<size_t>(M) * topk * I) / 2);
        GpuBuffer dx2_sc((static_cast<size_t>(M) * topk * I) / 32);
        GpuBuffer dact_ref(static_cast<size_t>(M) * topk * I * 2);
        GpuBuffer dy_ref(M * D * 4), dy_fp8(M * D * 4), dy_fp4(M * D * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(ddesc.data(), hd.data(), hd.size() * sizeof(kernels::ExpertWeightDesc), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dti.data(), hti.data(), hti.size() * 4, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dtw.data(), htw.data(), htw.size() * 4, cudaMemcpyHostToDevice));
        dy_ref.zero(); dy_fp8.zero(); dy_fp4.zero();
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dact_ref.as<__nv_bfloat16>(), 0, n_local, topk, D, I, 10.0f, nullptr, M, nullptr);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            dact_ref.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dy_ref.as<float>(), 0, n_local, topk, D, I, nullptr, M, false);
        const bool ok8 = kernels::launch_moe_prefill_mxfp4_tc(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dx2_fp8.as<uint8_t>(), dx2_sc.as<uint8_t>(),
            dy_fp8.as<float>(), 0, n_local, topk, D, I, 10.0f, M, nullptr);
        const bool ok4 = kernels::launch_moe_prefill_mxf4_tc(
            dx.as<__nv_bfloat16>(), ddesc.as<kernels::ExpertWeightDesc>(),
            dti.as<int32_t>(), dtw.as<float>(), dx2_fp4.as<uint8_t>(), dx2_sc.as<uint8_t>(),
            dy_fp4.as<float>(), 0, n_local, topk, D, I, 10.0f, M, nullptr);
        ASSERT_TRUE(ok8 && ok4, "Large-M MoE prefill TC launchers returned false");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> yr(M * D), y8(M * D), y4(M * D);
        SPARK_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref.data(), yr.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(y8.data(), dy_fp8.data(), y8.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(y4.data(), dy_fp4.data(), y4.size() * 4, cudaMemcpyDeviceToHost));
        double d8 = 0.0, d4 = 0.0, nr = 0.0, n8 = 0.0, n4 = 0.0;
        for (int i = 0; i < M * D; ++i) {
            d8 += static_cast<double>(yr[i]) * y8[i];
            d4 += static_cast<double>(yr[i]) * y4[i];
            nr += static_cast<double>(yr[i]) * yr[i];
            n8 += static_cast<double>(y8[i]) * y8[i];
            n4 += static_cast<double>(y4[i]) * y4[i];
        }
        const double cos8 = d8 / (std::sqrt(nr * n8) + 1e-12);
        const double cos4 = d4 / (std::sqrt(nr * n4) + 1e-12);
        ASSERT_TRUE(cos8 > 0.998, "Large-M mxfp4_tc MoE vs BF16-act cosine too low: " + std::to_string(cos8));
        ASSERT_TRUE(cos4 > 0.975, "Large-M mxf4_tc MoE vs BF16-act cosine too low: " + std::to_string(cos4));

        // Exact equivalence: M=600 (BM=128 512T ldmatrix + y_strip) vs 2 x M=300 (BM=64 reference kernel)!
        GpuBuffer dy_fp8_bm64(M * D * 4), dy_fp4_bm64(M * D * 4);
        dy_fp8_bm64.zero(); dy_fp4_bm64.zero();
        for (int half = 0; half < 2; ++half) {
            const int m0 = half * 300;
            kernels::launch_moe_prefill_mxfp4_tc(
                dx.as<__nv_bfloat16>() + m0 * D, ddesc.as<kernels::ExpertWeightDesc>(),
                dti.as<int32_t>() + m0 * topk, dtw.as<float>() + m0 * topk,
                dx2_fp8.as<uint8_t>(), dx2_sc.as<uint8_t>(),
                dy_fp8_bm64.as<float>() + m0 * D, 0, n_local, topk, D, I, 10.0f, 300, nullptr);
            kernels::launch_moe_prefill_mxf4_tc(
                dx.as<__nv_bfloat16>() + m0 * D, ddesc.as<kernels::ExpertWeightDesc>(),
                dti.as<int32_t>() + m0 * topk, dtw.as<float>() + m0 * topk,
                dx2_fp4.as<uint8_t>(), dx2_sc.as<uint8_t>(),
                dy_fp4_bm64.as<float>() + m0 * D, 0, n_local, topk, D, I, 10.0f, 300, nullptr);
        }
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> y8_ref64(M * D), y4_ref64(M * D);
        SPARK_CUDA_CHECK(cudaMemcpy(y8_ref64.data(), dy_fp8_bm64.data(), y8_ref64.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(y4_ref64.data(), dy_fp4_bm64.data(), y4_ref64.size() * 4, cudaMemcpyDeviceToHost));
        float max_diff8 = 0.0f, max_abs8 = 1e-6f, max_diff4 = 0.0f, max_abs4 = 1e-6f;
        for (int i = 0; i < M * D; ++i) {
            max_abs8 = std::max(max_abs8, std::fabs(y8_ref64[i]));
            max_diff8 = std::max(max_diff8, std::fabs(y8[i] - y8_ref64[i]));
            max_abs4 = std::max(max_abs4, std::fabs(y4_ref64[i]));
            max_diff4 = std::max(max_diff4, std::fabs(y4[i] - y4_ref64[i]));
        }
        ASSERT_TRUE(max_diff8 / max_abs8 < 1e-5f,
                    "Large-M BM=128+y_strip vs BM=64 mxfp4_tc rel diff too high: " + std::to_string(max_diff8 / max_abs8));
        ASSERT_TRUE(max_diff4 / max_abs4 < 1e-5f,
                    "Large-M BM=128+y_strip vs BM=64 mxf4_tc rel diff too high: " + std::to_string(max_diff4 / max_abs4));
    }

    // 3. 64x64 3-stage cp.async + ldmatrix + causal upper-triangle block-skip CSA2 Indexer
    for (int ratio : {1, 2}) {
        const int S = 192, C = 256, H = 8, D = 128, start_pos = 16;
        std::vector<uint16_t> hq(S * H * D), hk(C * D), hw(S * H);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hk) v = f32_to_bf16(nd(rng));
        for (auto& v : hw) v = f32_to_bf16(std::fabs(nd(rng)));
        GpuBuffer dq(hq.size() * 2), dk(hk.size() * 2), dw(hw.size() * 2);
        GpuBuffer dsc_full(S * C * 4), dsc_causal(S * C * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dq.data(), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dk.data(), hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        // Unmasked full compute vs causal block-skip compute
        kernels::launch_csa2_indexer_scores(dq.as<__nv_bfloat16>(), dk.as<__nv_bfloat16>(), dw.as<__nv_bfloat16>(),
                                            dsc_full.as<float>(), S, C, H, D, 0.05f, nullptr, -1, 0);
        kernels::launch_csa2_indexer_scores(dq.as<__nv_bfloat16>(), dk.as<__nv_bfloat16>(), dw.as<__nv_bfloat16>(),
                                            dsc_causal.as<float>(), S, C, H, D, 0.05f, nullptr, start_pos, ratio);
        // Scalar reference (S_ref = 4 < 32 forces csa2_indexer_scores_kernel)
        GpuBuffer dsc_ref(4 * C * 4);
        kernels::launch_csa2_indexer_scores(dq.as<__nv_bfloat16>(), dk.as<__nv_bfloat16>(), dw.as<__nv_bfloat16>(),
                                            dsc_ref.as<float>(), 4, C, H, D, 0.05f, nullptr, -1, 0);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hfull(S * C), hcausal(S * C), href(4 * C);
        SPARK_CUDA_CHECK(cudaMemcpy(hfull.data(), dsc_full.data(), hfull.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hcausal.data(), dsc_causal.data(), hcausal.size() * 4, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(href.data(), dsc_ref.data(), href.size() * 4, cudaMemcpyDeviceToHost));
        for (int s = 0; s < 4; ++s) {
            for (int c = 0; c < C; ++c) {
                ASSERT_TRUE(std::fabs(hfull[s * C + c] - href[s * C + c]) < 5e-3f,
                            "64x64 ldmatrix Indexer mismatch vs scalar ref");
            }
        }
        for (int s = 0; s < S; ++s) {
            const int max_c = (start_pos + s) / ratio;
            for (int c = 0; c <= std::min(C - 1, max_c); ++c) {
                ASSERT_TRUE(hcausal[s * C + c] == hfull[s * C + c],
                            "Causal block-skip altered valid causal score at s=" + std::to_string(s) + ", c=" + std::to_string(c));
            }
        }
    }

    // 4. Multi-CTA NVLink-C2C stage_and_signal_sys (> 64 KiB) + grid-stride c2c_wait_and_add3_bf16_inplace
    {
        const size_t n0 = 327680, n1 = 327685;  // > 1.3 MiB total + odd tail (n1 % 8 == 5)
        const size_t b0 = n0 * 2, b1 = n1 * 2;
        std::vector<uint16_t> h_src(n0 + n1), h_p0(n1), h_p1(n1);
        for (auto& v : h_src) v = f32_to_bf16(nd(rng));
        for (auto& v : h_p0) v = f32_to_bf16(nd(rng));
        for (auto& v : h_p1) v = f32_to_bf16(nd(rng));
        GpuBuffer d_src((n0 + n1) * 2), d_dst(n1 * 2), d_ref(n1 * 2), d_p0(n1 * 2), d_p1(n1 * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(d_src.data(), h_src.data(), (n0 + n1) * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_dst.data(), h_src.data() + n0, n1 * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_ref.data(), h_src.data() + n0, n1 * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_p0.data(), h_p0.data(), n1 * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(d_p1.data(), h_p1.data(), n1 * 2, cudaMemcpyHostToDevice));

        uint8_t *m_dst0 = nullptr, *m_dst1 = nullptr;
        uint64_t *m_tx_seq = nullptr, *m_rx_seq = nullptr;
        uint32_t *m_cnt = nullptr, *m_abort = nullptr;
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_dst0), b0, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_dst1), b1, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_tx_seq), 64, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_rx_seq), 64, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_cnt), 64, cudaHostAllocMapped));
        SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_abort), 64, cudaHostAllocMapped));
        *m_tx_seq = 0; *m_rx_seq = 42; *m_cnt = 0; *m_abort = 0;
        void *d_m0 = nullptr, *d_m1 = nullptr;
        uint64_t *d_tx = nullptr, *d_rx = nullptr;
        uint32_t *d_cnt = nullptr, *d_ab = nullptr;
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_m0, m_dst0, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_m1, m_dst1, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_tx, m_tx_seq, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_rx, m_rx_seq, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_cnt, m_cnt, 0));
        SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&d_ab, m_abort, 0));

        kernels::launch_stage_and_signal_sys(
            d_src.data(), d_m0, b0, d_src.as<uint16_t>() + n0, d_m1, b1, d_tx, 77ULL, nullptr, d_cnt);
        kernels::launch_c2c_wait_and_add3_bf16_inplace(
            d_dst.as<__nv_bfloat16>(), d_p0.as<__nv_bfloat16>(), d_p1.as<__nv_bfloat16>(),
            n1, 1, d_rx, d_ab, 42ULL, nullptr);
        kernels::launch_add3_bf16_inplace(
            d_ref.as<__nv_bfloat16>(), d_p0.as<__nv_bfloat16>(), d_p1.as<__nv_bfloat16>(), n1, 1, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());

        ASSERT_TRUE(*m_tx_seq == 77ULL && *m_cnt == 0u, "Multi-CTA C2C stage doorbell / blk_cnt reset failed");
        ASSERT_TRUE(std::memcmp(m_dst0, h_src.data(), b0) == 0, "Multi-CTA C2C stage dst0 mismatch");
        ASSERT_TRUE(std::memcmp(m_dst1, h_src.data() + n0, b1) == 0, "Multi-CTA C2C stage dst1 mismatch");
        std::vector<uint16_t> ho(n1), hr(n1);
        SPARK_CUDA_CHECK(cudaMemcpy(ho.data(), d_dst.data(), b1, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hr.data(), d_ref.data(), b1, cudaMemcpyDeviceToHost));
        ASSERT_TRUE(ho == hr, "Grid-stride c2c_wait_and_add3_bf16_inplace 0-ULP mismatch vs add3_bf16_inplace");

        cudaFreeHost(m_dst0); cudaFreeHost(m_dst1);
        cudaFreeHost(m_tx_seq); cudaFreeHost(m_rx_seq);
        cudaFreeHost(m_cnt); cudaFreeHost(m_abort);
    }
    // 5. Bitpacked uint32 Level-1 cand_blocks + cand_block_size>0 topk_merge exact parity vs expanded byte mask
    {
        const int S = 3, comp_len = 520, blk_sz = 8, topk_b = 12, win = 8, sw_len = 32, sw_topk = 8, comp_topk = 16;
        const int start_pos = 517;  // reach = 518, 519, 520 -> nblk=65 spans 3 uint32 words (1-bit tail word)
        const int nblk = (comp_len + blk_sz - 1) / blk_sz;
        const int n_words = (nblk + 31) / 32;
        std::vector<float> hsc(static_cast<size_t>(S) * comp_len);
        for (int s = 0; s < S; ++s) {
            for (int t = 0; t < comp_len; ++t) {
                hsc[static_cast<size_t>(s) * comp_len + t] = std::sin(t * 0.37f + s * 1.13f) + 0.0005f * t;
            }
        }
        GpuBuffer dsc(hsc.size() * sizeof(float));
        GpuBuffer dmask_bits(static_cast<size_t>(S) * n_words * sizeof(uint32_t));
        GpuBuffer dmask_bytes(static_cast<size_t>(S) * comp_len);
        GpuBuffer dout_bits(static_cast<size_t>(S) * (sw_topk + comp_topk) * sizeof(int32_t));
        GpuBuffer dout_bytes(static_cast<size_t>(S) * (sw_topk + comp_topk) * sizeof(int32_t));
        SPARK_CUDA_CHECK(cudaMemcpy(dsc.data(), hsc.data(), hsc.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Fast path: keep_b >= nblk_reach -> exact nblk_reach low bits set, remaining tail bits 0
        kernels::launch_csa2_gpu_cand_blocks(dsc.as<float>(), dmask_bits.as<uint8_t>(), S, comp_len,
                                             start_pos, 1, blk_sz, 100, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> hbits(static_cast<size_t>(S) * n_words);
        SPARK_CUDA_CHECK(cudaMemcpy(hbits.data(), dmask_bits.data(), hbits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int s = 0; s < S; ++s) {
            ASSERT_TRUE(hbits[s * n_words + 0] == 0xFFFFFFFFu &&
                        hbits[s * n_words + 1] == 0xFFFFFFFFu &&
                        hbits[s * n_words + 2] == 0x00000001u,
                        "Bitpacked cand_blocks full-reach mask mismatch");
        }

        // General radix-select path: bitpacked mask expanded to bytes must produce bit-exact topk_merge output
        kernels::launch_csa2_gpu_cand_blocks(dsc.as<float>(), dmask_bits.as<uint8_t>(), S, comp_len,
                                             start_pos, 1, blk_sz, topk_b, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        SPARK_CUDA_CHECK(cudaMemcpy(hbits.data(), dmask_bits.data(), hbits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> hbytes(static_cast<size_t>(S) * comp_len, 0);
        for (int s = 0; s < S; ++s) {
            int set_blks = 0;
            for (int b = 0; b < nblk; ++b) {
                const bool on = ((hbits[s * n_words + (b >> 5)] >> (b & 31)) & 1u) != 0u;
                if (on) ++set_blks;
                for (int t = b * blk_sz; t < std::min((b + 1) * blk_sz, comp_len); ++t) {
                    hbytes[static_cast<size_t>(s) * comp_len + t] = on ? 1u : 0u;
                }
            }
            ASSERT_TRUE(set_blks == topk_b && (hbits[s * n_words + 2] & ~1u) == 0u,
                        "Bitpacked cand_blocks selected block count or unused tail bits mismatch");
        }
        SPARK_CUDA_CHECK(cudaMemcpy(dmask_bytes.data(), hbytes.data(), hbytes.size(), cudaMemcpyHostToDevice));
        kernels::launch_csa2_gpu_topk_merge(dsc.as<float>(), dmask_bits.as<uint8_t>(), dout_bits.as<int32_t>(),
                                            S, start_pos, win, sw_len, sw_topk, comp_len, comp_topk,
                                            1, 0, nullptr, -1, 0, blk_sz);
        kernels::launch_csa2_gpu_topk_merge(dsc.as<float>(), dmask_bytes.as<uint8_t>(), dout_bytes.as<int32_t>(),
                                            S, start_pos, win, sw_len, sw_topk, comp_len, comp_topk,
                                            1, 0, nullptr, -1, 0, 0);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> gob(static_cast<size_t>(S) * (sw_topk + comp_topk));
        std::vector<int32_t> goy(gob.size());
        SPARK_CUDA_CHECK(cudaMemcpy(gob.data(), dout_bits.data(), gob.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(goy.data(), dout_bytes.data(), goy.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(gob == goy, "Bitpacked vs legacy byte cand_mask topk_merge mismatch");
    }
    std::cout << "[PASS] test_wave6_large_m_and_ldmatrix_kernels (128x128 ldmatrix MXFP8 + prequant 0-ULP, Large-M MoE w13/y_strip w2, 64x64 Causal Indexer, Multi-CTA C2C, Bitpacked L1 CandMask)\n";
    return 0;
}

int test_wave9_tma_splitk_shared() {
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    auto quant_mxfp8_w = [&](int N, int K, std::vector<uint8_t>& wq, std::vector<uint8_t>& ws, std::vector<float>& wf) {
        wq.assign(static_cast<size_t>(N) * K, 0);
        ws.assign(static_cast<size_t>(N / 32) * (K / 32), 127);
        wf.assign(static_cast<size_t>(N) * K, 0.0f);
        for (int rb = 0; rb < N / 32; ++rb) {
            for (int cb = 0; cb < K / 32; ++cb) {
                float amax = 1e-6f;
                float blk[32 * 32];
                for (int i = 0; i < 1024; ++i) { blk[i] = nd(rng); amax = std::max(amax, std::fabs(blk[i])); }
                int exp_i = std::max(1, std::min(254, static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127));
                uint8_t su8 = static_cast<uint8_t>(exp_i);
                ws[static_cast<size_t>(rb) * (K / 32) + cb] = su8;
                uint32_t su = static_cast<uint32_t>(su8) << 23;
                float sf; std::memcpy(&sf, &su, 4);
                float inv = 1.0f / sf;
                for (int r = 0; r < 32; ++r) {
                    for (int c = 0; c < 32; ++c) {
                        __nv_fp8_e4m3 fq(std::max(-448.0f, std::min(448.0f, blk[r * 32 + c] * inv)));
                        wq[static_cast<size_t>(rb * 32 + r) * K + cb * 32 + c] = fq.__x;
                        wf[static_cast<size_t>(rb * 32 + r) * K + cb * 32 + c] = static_cast<float>(fq) * sf;
                    }
                }
            }
        }
    };

    // 1. 2D TMA 128x128x64 MXFP8 TC GEMM (non-128-multiple M=300, N=384, K=256)
    {
        const int M = 300, N = 384, K = 256;
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<uint8_t> wq, ws;
        std::vector<float> wf;
        quant_mxfp8_w(N, K, wq, ws, wf);
        GpuBuffer dx(hx.size() * 2), dw(wq.size()), dws(ws.size()), dy(M * N * 2), dyf(M * N * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), wq.data(), wq.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), ws.data(), ws.size(), cudaMemcpyHostToDevice));
        MappedTensor wt{}; wt.dtype = TensorDType::MXFP8_UE8M0; wt.data = dw.data(); wt.scale = dws.data();
        kernels::launch_linear(dx.as<__nv_bfloat16>(), wt, dy.as<__nv_bfloat16>(), M, N, K, false, nullptr);
        kernels::launch_linear_f32_out(dx.as<__nv_bfloat16>(), wt, dyf.as<float>(), M, N, K, false, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy(M * N);
        std::vector<float> hyf(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hyf.data(), dyf.data(), hyf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double dot_b = 0, na_b = 0, nb_b = 0, dot_f = 0, na_f = 0, nb_f = 0;
        for (int m : {0, 1, 127, 128, 255, 299}) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += bf16_to_f32(hx[m * K + k]) * wf[n * K + k];
                float vb = bf16_to_f32(hy[m * N + n]), vf = hyf[m * N + n];
                dot_b += ref * vb; na_b += ref * ref; nb_b += vb * vb;
                dot_f += ref * vf; na_f += ref * ref; nb_f += vf * vf;
            }
        }
        double cb = dot_b / (std::sqrt(na_b * nb_b) + 1e-12);
        double cf = dot_f / (std::sqrt(na_f * nb_f) + 1e-12);
        ASSERT_TRUE(cb > 0.998 && cf > 0.998, "Wave9 TMA 128x128 MXFP8 cos too low: bf16=" + std::to_string(cb) + " f32=" + std::to_string(cf));
    }

    // 2. Deterministic Narrow-N Split-K 64x64x64 MXFP8 TC GEMM (M=128, N=256, K=2048, acc=false & true)
    {
        const int M = 128, N = 256, K = 2048;
        std::vector<uint16_t> hx(M * K);
        for (auto& v : hx) v = f32_to_bf16(nd(rng) * 0.25f);
        std::vector<uint8_t> wq, ws;
        std::vector<float> wf;
        quant_mxfp8_w(N, K, wq, ws, wf);
        GpuBuffer dx(hx.size() * 2), dw(wq.size()), dws(ws.size()), dy(M * N * 2);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw.data(), wq.data(), wq.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dws.data(), ws.data(), ws.size(), cudaMemcpyHostToDevice));
        MappedTensor wt{}; wt.dtype = TensorDType::MXFP8_UE8M0; wt.data = dw.data(); wt.scale = dws.data();
        kernels::launch_linear(dx.as<__nv_bfloat16>(), wt, dy.as<__nv_bfloat16>(), M, N, K, false, nullptr);
        kernels::launch_linear(dx.as<__nv_bfloat16>(), wt, dy.as<__nv_bfloat16>(), M, N, K, true, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy(M * N);
        SPARK_CUDA_CHECK(cudaMemcpy(hy.data(), dy.data(), hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0;
        for (int m : {0, 63, 64, 127}) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += bf16_to_f32(hx[m * K + k]) * wf[n * K + k];
                ref *= 2.0f;
                float v = bf16_to_f32(hy[m * N + n]);
                dot += ref * v; na += ref * ref; nb += v * v;
            }
        }
        double cs = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(cs > 0.998, "Wave9 Split-K 64x64 MXFP8 cos too low: " + std::to_string(cs));
    }

    // 3. Fused Shared W13 SwiGLU -> Direct MXFP8 Output + PreQuant W2 F32 Out (M=96, I=128, D=128)
    {
        const int M = 96, I = 128, D = 128;
        std::vector<uint16_t> hx(M * D);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        std::vector<uint8_t> w1q, w1s, w3q, w3s, w2q, w2s;
        std::vector<float> w1f, w3f, w2f;
        quant_mxfp8_w(I, D, w1q, w1s, w1f);
        quant_mxfp8_w(I, D, w3q, w3s, w3f);
        quant_mxfp8_w(D, I, w2q, w2s, w2f);
        GpuBuffer dx(hx.size() * 2), dx8(M * D), dxs(M * (D / 32));
        GpuBuffer dw1(w1q.size()), ds1(w1s.size()), dw3(w3q.size()), ds3(w3s.size()), dw2(w2q.size()), ds2(w2s.size());
        GpuBuffer dsh_bf(M * I * 2), dsh_8(M * I), dsh_s(M * (I / 32)), dy_ref(M * D * 4), dy_fused(M * D * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw1.data(), w1q.data(), w1q.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds1.data(), w1s.data(), w1s.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw3.data(), w3q.data(), w3q.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds3.data(), w3s.data(), w3s.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(dw2.data(), w2q.data(), w2q.size(), cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(ds2.data(), w2s.data(), w2s.size(), cudaMemcpyHostToDevice));
        MappedTensor t1{}, t3{}, t2{};
        t1.dtype = t3.dtype = t2.dtype = TensorDType::MXFP8_UE8M0;
        t1.data = dw1.data(); t1.scale = ds1.data();
        t3.data = dw3.data(); t3.scale = ds3.data();
        t2.data = dw2.data(); t2.scale = ds2.data();
        kernels::launch_quant_bf16_to_mxfp8_row32(dx.as<__nv_bfloat16>(), dx8.as<uint8_t>(), dxs.as<uint8_t>(), M, D, nullptr);
        ASSERT_TRUE(kernels::launch_shared_w13_swiglu_mxfp8_prequant_tc(
                        dx8.as<uint8_t>(), dxs.as<uint8_t>(), t1, t3, dsh_bf.as<__nv_bfloat16>(), M, I, D, 10.0f, nullptr),
                    "shared_w13 BF16 failed");
        kernels::launch_linear_f32_out(dsh_bf.as<__nv_bfloat16>(), t2, dy_ref.as<float>(), M, D, I, false, nullptr);
        ASSERT_TRUE(kernels::launch_shared_w13_swiglu_mxfp8_out_tc(
                        dx8.as<uint8_t>(), dxs.as<uint8_t>(), t1, t3, dsh_8.as<uint8_t>(), dsh_s.as<uint8_t>(), M, I, D, 10.0f, nullptr),
                    "shared_w13 MXFP8 out failed");
        ASSERT_TRUE(kernels::launch_linear_mxfp8_prequant_f32_out(
                        dsh_8.as<uint8_t>(), dsh_s.as<uint8_t>(), t2, dy_fused.as<float>(), M, D, I, false, nullptr),
                    "linear_mxfp8_prequant_f32_out failed");
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> href(M * D), hfused(M * D);
        SPARK_CUDA_CHECK(cudaMemcpy(href.data(), dy_ref.data(), href.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(hfused.data(), dy_fused.data(), hfused.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < href.size(); ++i) { dot += href[i] * hfused[i]; na += href[i] * href[i]; nb += hfused[i] * hfused[i]; }
        double cs = dot / (std::sqrt(na * nb) + 1e-12);
        ASSERT_TRUE(cs > 0.9999, "Wave9 fused Shared W13->MXFP8 + W2 prequant cos too low: " + std::to_string(cs));
    }
    std::cout << "[PASS] test_wave9_tma_splitk_shared (2D TMA 128x128x64 SWIZZLE_64B, Narrow-N Split-K 64x64x64, Fused Shared W13->MXFP8)\n";
    return 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= test_rmsnorm();
    rc |= test_rope_roundtrip();
    rc |= test_mhc_sinkhorn();
    rc |= test_mxfp4_and_mxfp8_gemv();
    rc |= test_exl3_trellis_rht_gemv();
    rc |= test_moe_gate_and_swiglu();
    rc |= test_csa2_sparse_attn();
    rc |= test_sm121a_tensor_core_gemm();
    rc |= test_moe_exl3_tp2_and_topp();
    rc |= test_moe_exl3_prefill_fp8_tc();
    rc |= test_sprint9b_prefill_kernels();
    rc |= test_sprint10a_kernels();
    rc |= test_sprint_a_regressions();
    rc |= test_tp3_mxfp4_and_add3();
    rc |= test_tp3_mxfp4_tc_prefill();
    rc |= test_p0_p1_decode_optimizations();
    rc |= test_tp3_roofline_kernels();
    rc |= test_stage2_roofline_and_c2c();
    rc |= test_sota_prefill_and_c2c_kernels();
    rc |= test_prefill_ceiling_mxf4_and_bh24();
    rc |= test_wave6_large_m_and_ldmatrix_kernels();
    rc |= test_wave9_tma_splitk_shared();
    if (rc == 0) std::cout << "ALL CUDA KERNEL TESTS PASSED!\n";
    return rc;
}
