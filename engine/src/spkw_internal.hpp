#pragma once

#include "spark/spkw_format.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace spark::spkw_detail {

inline void check_file_range(uint64_t off, uint64_t len, size_t file_size, const char* what) {
    if (len == 0) return;
    if (off > file_size || len > file_size - off) {
        throw std::runtime_error(std::string("Corrupt/truncated binary range for ") + what +
                                 " (off=" + std::to_string(off) + ", len=" + std::to_string(len) +
                                 ", file_size=" + std::to_string(file_size) + ")");
    }
}

inline uint64_t checked_align256(uint64_t x) {
    if (x > std::numeric_limits<uint64_t>::max() - 255ULL) {
        throw std::overflow_error("WeightStore align256 overflow");
    }
    return (x + 255ULL) & ~255ULL;
}

inline uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* what) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        throw std::overflow_error(std::string("WeightStore u64 overflow in ") + what);
    }
    return a + b;
}

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::overflow_error(std::string("WeightStore u64 mul overflow in ") + what);
    }
    return a * b;
}

inline void validate_entry_blob_ranges(const SpkwTensorEntry& e,
                                       const std::string& name,
                                       size_t file_size,
                                       const char* ctx) {
    if (e.data_bytes > 0) {
        if (e.data_offset == 0) {
            throw std::runtime_error("Invalid data_offset=0 with non-zero data_bytes for '" + name + "' in " + ctx);
        }
        check_file_range(e.data_offset, e.data_bytes, file_size, "tensor data");
    }
    if (e.scale_bytes > 0) {
        if (e.scale_offset == 0) {
            throw std::runtime_error("Invalid scale_offset=0 with non-zero scale_bytes for '" + name + "' in " + ctx);
        }
        check_file_range(e.scale_offset, e.scale_bytes, file_size, "tensor scale");
    }
    if (e.aux_bytes > 0) {
        if (e.aux_offset == 0) {
            throw std::runtime_error("Invalid aux_offset=0 with non-zero aux_bytes for '" + name + "' in " + ctx);
        }
        check_file_range(e.aux_offset, e.aux_bytes, file_size, "tensor aux");
    }
}

inline void validate_quantized_dtype_layout(const SpkwTensorEntry& e,
                                            const std::string& name,
                                            TensorDType dt,
                                            uint64_t numel,
                                            const char* ctx) {
    if (dt == TensorDType::MXFP8_UE8M0) {
        if (e.ndims < 2) {
            throw std::runtime_error("MXFP8_UE8M0 tensor requires ndims >= 2 for '" + name + "' in " + ctx);
        }
        uint64_t cols = static_cast<uint64_t>(e.shape[e.ndims - 1]);
        uint64_t rows = numel / cols;
        uint64_t min_sb = checked_mul_u64((rows + 31ULL) / 32ULL, (cols + 31ULL) / 32ULL, "mxfp8 min scale_bytes");
        if (e.data_offset == 0 || e.data_bytes < numel || e.scale_offset == 0 || e.scale_bytes < min_sb) {
            throw std::runtime_error("Invalid MXFP8_UE8M0 data/scale size or offset for '" + name + "' in " + ctx);
        }
    } else if (dt == TensorDType::MXFP4_UE8M0) {
        if (e.ndims < 2) {
            throw std::runtime_error("MXFP4_UE8M0 tensor requires ndims >= 2 for '" + name + "' in " + ctx);
        }
        uint64_t cols = static_cast<uint64_t>(e.shape[e.ndims - 1]);
        if ((cols % 2ULL) != 0ULL) {
            throw std::runtime_error("MXFP4_UE8M0 inner dim must be even for '" + name + "' in " + ctx);
        }
        uint64_t rows = numel / cols;
        uint64_t min_db = checked_mul_u64(rows, cols / 2ULL, "mxfp4 min data_bytes");
        uint64_t min_sb = checked_mul_u64(rows, (cols + 31ULL) / 32ULL, "mxfp4 min scale_bytes");
        if (e.data_offset == 0 || e.data_bytes < min_db || e.scale_offset == 0 || e.scale_bytes < min_sb) {
            throw std::runtime_error("Invalid MXFP4_UE8M0 data/scale size or offset for '" + name + "' in " + ctx);
        }
    } else if (dt == TensorDType::EXL3_TRELLIS) {
        if (e.ndims != 2) {
            throw std::runtime_error("EXL3_TRELLIS tensor requires ndims == 2 for '" + name + "' in " + ctx);
        }
        uint64_t n_rows = static_cast<uint64_t>(e.shape[0]);
        uint64_t n_cols = static_cast<uint64_t>(e.shape[1]);
        if ((n_rows % 16ULL) != 0ULL || (n_cols % 16ULL) != 0ULL) {
            throw std::runtime_error("EXL3_TRELLIS shape must be divisible by 16 for '" + name + "' in " + ctx);
        }
        uint64_t tile_bytes = (256ULL * static_cast<uint64_t>(e.bpw_x100)) / 800ULL;
        if (e.bpw_x100 < 100 || e.bpw_x100 > 800 || tile_bytes == 0) {
            throw std::runtime_error("Invalid EXL3_TRELLIS bpw_x100 for '" + name + "' in " + ctx);
        }
        uint64_t n_tiles = checked_mul_u64(n_rows / 16ULL, n_cols / 16ULL, "exl3 tiles");
        uint64_t min_db = checked_mul_u64(n_tiles, tile_bytes, "exl3 min data_bytes");
        uint64_t min_sb = checked_mul_u64(n_tiles, 2ULL, "exl3 min scale_bytes");
        if (e.data_offset == 0 || e.data_bytes < min_db || e.scale_offset == 0 || e.scale_bytes < min_sb) {
            throw std::runtime_error("Invalid EXL3_TRELLIS data/scale size or offset for '" + name + "' in " + ctx);
        }
        if ((e.flags & 1u) != 0u) {
            uint64_t min_ab = checked_add_u64(n_rows, n_cols, "exl3 min aux_bytes");
            if (e.aux_offset == 0 || e.aux_bytes < min_ab) {
                throw std::runtime_error("Invalid EXL3_TRELLIS RHT signs aux_offset/aux_bytes for '" + name + "' in " + ctx);
            }
        }
    }
}

inline void validate_tensor_entry(const SpkwTensorEntry& e,
                                  size_t file_size,
                                  int expected_hidden_size,
                                  const char* ctx) {
    std::string name(e.name, strnlen(e.name, sizeof(e.name)));
    if (name.empty()) {
        throw std::runtime_error(std::string("Empty tensor name in ") + ctx);
    }
    if (e.dtype > static_cast<uint32_t>(TensorDType::INT32)) {
        throw std::runtime_error("Invalid TensorDType (" + std::to_string(e.dtype) +
                                 ") for tensor '" + name + "' in " + ctx);
    }
    if (e.ndims > 4) {
        throw std::runtime_error("Invalid tensor ndims > 4 for '" + name + "' in " + ctx);
    }
    uint64_t numel = (e.ndims == 0) ? (e.data_bytes > 0 ? 1ULL : 0ULL) : 1ULL;
    for (uint32_t d = 0; d < e.ndims; ++d) {
        if (e.shape[d] < 0) {
            throw std::runtime_error("Negative tensor shape for '" + name + "' in " + ctx);
        }
        numel = checked_mul_u64(numel, static_cast<uint64_t>(e.shape[d]), "tensor numel");
    }

    validate_entry_blob_ranges(e, name, file_size, ctx);

    const auto dt = static_cast<TensorDType>(e.dtype);
    if (numel > 0) {
        if (dt == TensorDType::FP32 || dt == TensorDType::INT32) {
            uint64_t min_db = checked_mul_u64(numel, 4ULL, "fp32/int32 min data_bytes");
            if (e.data_offset == 0 || e.data_bytes < min_db) {
                throw std::runtime_error("Insufficient data_bytes for 32-bit tensor '" + name + "' in " + ctx);
            }
        } else if (dt == TensorDType::BF16 || dt == TensorDType::FP16) {
            uint64_t min_db = checked_mul_u64(numel, 2ULL, "bf16/fp16 min data_bytes");
            if (e.data_offset == 0 || e.data_bytes < min_db) {
                throw std::runtime_error("Insufficient data_bytes for 16-bit tensor '" + name + "' in " + ctx);
            }
        } else if (dt == TensorDType::UINT8) {
            if (e.data_offset == 0 || e.data_bytes < numel) {
                throw std::runtime_error("Insufficient data_bytes for UINT8 tensor '" + name + "' in " + ctx);
            }
        } else {
            validate_quantized_dtype_layout(e, name, dt, numel, ctx);
        }
    }

    if (name == "aligner.w2.weight" && numel > 0 && expected_hidden_size > 0) {
        if (e.ndims != 2 ||
            e.shape[0] != static_cast<int64_t>(expected_hidden_size) ||
            e.shape[1] != static_cast<int64_t>(expected_hidden_size)) {
            throw std::runtime_error(
                "aligner.w2.weight shape [" + std::to_string(e.shape[0]) + ", " +
                std::to_string(e.shape[1]) + "] mismatches config_.hidden_size (" +
                std::to_string(expected_hidden_size) + ")");
        }
    }
}

}  // namespace spark::spkw_detail
