#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Canonical C ABI for libspark_quant (implemented in engine/src/quantizer/exl3_cuda_quant.cu
// and consumed by engine/tests/test_cuda_viterbi.cpp + tools/quantizer/cuda_bridge.py).

int spark_exl3_quantize_f32_ex(
    const float* w_host_f32,
    const float* h_diag_host_f32,
    int N,
    int K,
    int bpw_x100,
    int beam_width,
    uint64_t seed,
    uint8_t* out_tiles_packed,
    uint16_t* out_tile_scales_f16,
    int8_t* out_su,
    int8_t* out_sv,
    float* out_mse,
    float* out_cos);

int spark_exl3_quantize_f32(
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

int spark_exl3_quantize_block_f32(
    const float* w_host_f32,
    const float* h_diag_host_f32,
    const int8_t* su_host,
    const int8_t* sv_host,
    int N,
    int B,
    int bpw_x100,
    int beam_width,
    uint8_t* out_tiles_packed,
    uint16_t* out_tile_scales_f16,
    float* out_recon_f32);

#ifdef __cplusplus
}
#endif
