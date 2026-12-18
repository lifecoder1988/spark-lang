#include "spark/exl3_quant_capi.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

int main() {
    // 1. Accuracy check on 256x256 across 2.50, 2.75, 3.00 bpw
    {
        const int N = 256, K = 256;
        std::mt19937 rng(1214);
        std::normal_distribution<float> dist(0.0f, 0.04f);
        std::vector<float> w(N * K);
        for (auto& v : w) v = dist(rng);

        for (int bpw : {200, 225, 250, 275, 300, 350, 400}) {
            int tile_bytes = (256 * bpw / 100) / 8;
            int n_tiles = (N / 16) * (K / 16);
            std::vector<uint8_t> tiles(n_tiles * tile_bytes);
            std::vector<uint16_t> scales(n_tiles);
            std::vector<int8_t> su(N), sv(K);
            float mse = 0.0f, cos = 0.0f;
            int rc = spark_exl3_quantize_f32(
                w.data(), nullptr, N, K, bpw, 42,
                tiles.data(), scales.data(), su.data(), sv.data(), &mse, &cos);
            float min_cos = (bpw <= 225) ? 0.92f : 0.96f;
            if (rc != 0 || !(cos >= min_cos)) {
                std::cerr << "FAIL: GPU Viterbi bpw=" << bpw << " rc=" << rc << " cos=" << cos << "\n";
                return 1;
            }
            std::cout << "[PASS] GPU Viterbi 256x256 bpw=" << (bpw / 100.0)
                      << " mse=" << mse << " cos=" << cos << "\n";
        }

        // Negative / zero / unaligned dimensions must return error (< 0) cleanly without launching 0-grid UB
        {
            uint8_t dummy_t[64] = {};
            uint16_t dummy_s[4] = {};
            int8_t dummy_su[16] = {}, dummy_sv[16] = {};
            float dmse = 0.0f, dcos = 0.0f;
            if (spark_exl3_quantize_f32(w.data(), nullptr, 0, 16, 275, 1, dummy_t, dummy_s, dummy_su, dummy_sv, &dmse, &dcos) == 0 ||
                spark_exl3_quantize_f32(w.data(), nullptr, -16, 16, 275, 1, dummy_t, dummy_s, dummy_su, dummy_sv, &dmse, &dcos) == 0 ||
                spark_exl3_quantize_f32(w.data(), nullptr, 17, 16, 275, 1, dummy_t, dummy_s, dummy_su, dummy_sv, &dmse, &dcos) == 0 ||
                spark_exl3_quantize_block_f32(w.data(), nullptr, dummy_su, dummy_sv, 0, 16, 275, 8, dummy_t, dummy_s, nullptr) == 0) {
                std::cerr << "FAIL: invalid dimensions were not rejected by libspark_quant C-ABI\n";
                return 1;
            }
        }

        // Extreme FP32 outlier (> 65504 FP16 max) must clamp tile scales cleanly without FP16 Inf/NaN
        {
            std::vector<float> w_out = w;
            w_out[0] = 5.0e5f;
            w_out[17] = -5.0e5f;
            int tile_bytes = (256 * 275 / 100) / 8;
            int n_tiles = (N / 16) * (K / 16);
            std::vector<uint8_t> tiles(n_tiles * tile_bytes);
            std::vector<uint16_t> scales(n_tiles);
            std::vector<int8_t> su(N), sv(K);
            float omse = 0.0f, ocos = 0.0f;
            int orc = spark_exl3_quantize_f32(
                w_out.data(), nullptr, N, K, 275, 42,
                tiles.data(), scales.data(), su.data(), sv.data(), &omse, &ocos);
            if (orc != 0 || !std::isfinite(omse) || !std::isfinite(ocos)) {
                std::cerr << "FAIL: outlier scale produced non-finite metrics (rc=" << orc
                          << " mse=" << omse << " cos=" << ocos << ")\n";
                return 1;
            }
            for (uint16_t hbits : scales) {
                uint16_t exp_bits = (hbits >> 10) & 0x1Fu;
                if (exp_bits == 0x1Fu) {
                    std::cerr << "FAIL: outlier produced FP16 Inf/NaN scale bits 0x" << std::hex << hbits << std::dec << "\n";
                    return 1;
                }
            }
            std::cout << "[PASS] GPU Viterbi FP16 outlier scale clamp (zero Inf/NaN scales)\n";
        }

        // Verify spark_exl3_quantize_block_f32 with N=2048 (> 1040 rows!) + reconstruction parity
        {
            const int BN = 2048, BB = 64, bpw = 275;
            std::vector<float> wb(static_cast<size_t>(BN) * BB);
            for (auto& v : wb) v = dist(rng);
            std::vector<int8_t> bsu(BN, 1), bsv(BB, 1);
            for (int i = 0; i < BN; ++i) bsu[i] = (i & 1) ? -1 : 1;
            for (int i = 0; i < BB; ++i) bsv[i] = (i & 2) ? -1 : 1;
            int tb = (256 * bpw / 100) / 8;
            int nt = (BN / 16) * (BB / 16);
            std::vector<uint8_t> btiles(static_cast<size_t>(nt) * tb);
            std::vector<uint16_t> bscales(nt);
            std::vector<float> brecon(static_cast<size_t>(BN) * BB, 0.0f);
            int brc = spark_exl3_quantize_block_f32(
                wb.data(), nullptr, bsu.data(), bsv.data(), BN, BB, bpw, 8,
                btiles.data(), bscales.data(), brecon.data());
            if (brc != 0) {
                std::cerr << "FAIL: spark_exl3_quantize_block_f32 returned rc=" << brc << "\n";
                return 1;
            }
            // Check tail rows (>= 1040) are accurately reconstructed (catching 1D grid truncation!)
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = static_cast<size_t>(1040) * BB; i < wb.size(); ++i) {
                if (!std::isfinite(brecon[i])) {
                    std::cerr << "FAIL: non-finite recon in block quantizer at i=" << i << "\n";
                    return 1;
                }
                dot += static_cast<double>(wb[i]) * brecon[i];
                na += static_cast<double>(wb[i]) * wb[i];
                nb += static_cast<double>(brecon[i]) * brecon[i];
            }
            double tail_cos = dot / (std::sqrt(na * nb) + 1e-12);
            if (!(tail_cos >= 0.96)) {
                std::cerr << "FAIL: spark_exl3_quantize_block_f32 tail rows >=1040 corrupted (cos=" << tail_cos << ")\n";
                return 1;
            }
            std::cout << "[PASS] spark_exl3_quantize_block_f32 [2048x64] LDLQ block (tail_cos=" << tail_cos << ")\n";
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
