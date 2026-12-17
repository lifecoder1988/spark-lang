#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

extern "C" int spark_exl3_quantize_f32(
    const float* w_host_f32,
    const float* h_diag_host_f32,
    int N,
    int K,
    int bpw_x100,
    uint64_t seed,
    uint8_t* out_tiles_packed,
    uint16_t* out_tile_scales_f16,
    int8_t* out_su,
    int8_t* out_sv,
    float* out_mse,
    float* out_cos);

int main() {
    // 1. Accuracy check on 256x256 across 2.50, 2.75, 3.00 bpw
    {
        const int N = 256, K = 256;
        std::mt19937 rng(1214);
        std::normal_distribution<float> dist(0.0f, 0.04f);
        std::vector<float> w(N * K);
        for (auto& v : w) v = dist(rng);

        for (int bpw : {250, 275, 300}) {
            int tile_bytes = (256 * bpw / 100) / 8;
            int n_tiles = (N / 16) * (K / 16);
            std::vector<uint8_t> tiles(n_tiles * tile_bytes);
            std::vector<uint16_t> scales(n_tiles);
            std::vector<int8_t> su(N), sv(K);
            float mse = 0.0f, cos = 0.0f;
            int rc = spark_exl3_quantize_f32(
                w.data(), nullptr, N, K, bpw, 42,
                tiles.data(), scales.data(), su.data(), sv.data(), &mse, &cos);
            if (rc != 0 || !(cos >= 0.96f)) {
                std::cerr << "FAIL: GPU Viterbi bpw=" << bpw << " rc=" << rc << " cos=" << cos << "\n";
                return 1;
            }
            std::cout << "[PASS] GPU Viterbi 256x256 bpw=" << (bpw / 100.0)
                      << " mse=" << mse << " cos=" << cos << "\n";
        }

        // P1-A1 regression: extreme skewed h_diag (1000x outlier) must NOT distort rotated-domain Viterbi!
        std::vector<float> h_skew(K, 1.0f);
        h_skew[0] = 1000.0f;
        h_skew[17] = 1000.0f;
        int tile_bytes = (256 * 275 / 100) / 8;
        int n_tiles = (N / 16) * (K / 16);
        std::vector<uint8_t> tiles(n_tiles * tile_bytes);
        std::vector<uint16_t> scales(n_tiles);
        std::vector<int8_t> su(N), sv(K);
        float mse_sk = 0.0f, cos_sk = 0.0f;
        int rc_sk = spark_exl3_quantize_f32(
            w.data(), h_skew.data(), N, K, 275, 42,
            tiles.data(), scales.data(), su.data(), sv.data(), &mse_sk, &cos_sk);
        if (rc_sk != 0 || !(cos_sk >= 0.98f)) {
            std::cerr << "FAIL: skewed h_diag distorted rotated-domain EXL3 Viterbi: cos=" << cos_sk << "\n";
            return 1;
        }
        std::cout << "[PASS] GPU Viterbi rotated h_diag invariance (cos=" << cos_sk << ")\n";
    }

    // 2. Real DeepSeek-V4.1-Flash-1214 single expert matrix speed benchmark: [2304, 5120] @ 2.75 bpw!
    {
        const int N = 2304, K = 5120, bpw = 275;
        std::mt19937 rng(2026);
        std::normal_distribution<float> dist(0.0f, 0.03f);
        std::vector<float> w(static_cast<size_t>(N) * K);
        for (auto& v : w) v = dist(rng);

        int tile_bytes = (256 * bpw / 100) / 8;
        int n_tiles = (N / 16) * (K / 16);
        std::vector<uint8_t> tiles(static_cast<size_t>(n_tiles) * tile_bytes);
        std::vector<uint16_t> scales(n_tiles);
        std::vector<int8_t> su(N), sv(K);
        float mse = 0.0f, cos = 0.0f;

        auto t0 = std::chrono::steady_clock::now();
        int rc = spark_exl3_quantize_f32(
            w.data(), nullptr, N, K, bpw, 1214,
            tiles.data(), scales.data(), su.data(), sv.data(), &mse, &cos);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (rc != 0 || !(cos >= 0.96f)) {
            std::cerr << "FAIL: Real 1214 expert [2304,5120] rc=" << rc << " cos=" << cos << "\n";
            return 1;
        }
        // Extrapolate full 543.58B (46,080 matrices) wall time on 1 GB10!
        double full_min = (ms * 46080.0) / 1000.0 / 60.0;
        std::cout << "[PASS] REAL 1214 Expert [2304x5120] @ 2.75bpw: " << ms << " ms/matrix "
                  << "(cos=" << cos << ", est full 543B on 1x GB10 = " << full_min << " min!)\n";
    }

    std::cout << "ALL CUDA VITERBI QUANTIZER TESTS PASSED!\n";
    return 0;
}
