#pragma once

// Pure C++20 POD binary ABI for .spkw v1, .spko v1, and .spke v1 containers.
// Zero CUDA / host-runtime dependencies — safe for CPU-only tools (spark-repack, Engram NVMe).

#include <bit>
#include <cstddef>
#include <cstdint>

namespace spark {

static_assert(std::endian::native == std::endian::little,
              "spark-lang binary containers (.spkw/.spko/.spke) require a little-endian host");

// Pure C++20 IEEE 802.3 CRC-32 (polynomial 0xEDB88320, bit-identical to Python zlib.crc32).
// Stored in header `reserved` fields as `crc ? crc : 1u` so `0` unambiguously denotes legacy v1 files.
inline uint32_t spk_crc32_update(uint32_t crc, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

inline uint32_t spk_crc32_nonzero(uint32_t crc) noexcept {
    return crc != 0u ? crc : 1u;
}

// Unified weight storage dtypes in .spkw v1 and .spko v1.
enum class TensorDType : uint32_t {
    FP32            = 0,
    BF16            = 1,
    FP16            = 2,
    MXFP8_UE8M0     = 3,  // E4M3FN data [out, in] + UE8M0 scale [ceil(out/32), ceil(in/32)]
    MXFP4_UE8M0     = 4,  // E2M1 packed [out, in/2] + UE8M0 scale [out, in/32]
    EXL3_TRELLIS    = 5,  // 8-state Trellis + RHT 16x16 tiles (2.0..4.0 bpw) + FP16 tile scales + RHT signs
    UINT8           = 6,
    INT32           = 7,
};

constexpr char SPKW_MAGIC[8] = {'S', 'P', 'K', 'W', '0', '0', '0', '1'};
constexpr char SPKO_MAGIC[8] = {'S', 'P', 'K', 'O', '0', '0', '0', '1'};
constexpr char SPKE_MAGIC[8] = {'S', 'P', 'K', 'E', '0', '0', '0', '1'};
constexpr uint64_t SPK_PAGE_ALIGN = 4096;

#pragma pack(push, 1)
struct SpkwHeader {
    char     magic[8];
    uint32_t version;
    uint32_t world_size;
    uint32_t rank;
    uint32_t parallel_mode;  // ParallelMode
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t config_json_offset;
    uint64_t config_json_len;
    uint64_t table_offset;
    uint64_t data_offset;
};

struct SpkwTensorEntry {
    char     name[80];
    uint32_t dtype;          // TensorDType
    uint32_t ndims;
    int64_t  shape[4];       // Logical shape (e.g. [out, in])
    uint32_t bpw_x100;       // Bits per weight * 100 (e.g. 275 for 2.75 bpw, 425 for MXFP4)
    uint32_t flags;          // bit 0: has_rht_signs
    uint64_t data_offset;    // File offset (4096B aligned)
    uint64_t data_bytes;
    uint64_t scale_offset;   // File offset (0 if none)
    uint64_t scale_bytes;
    uint64_t aux_offset;     // RHT sign vectors (su, sv) or metadata (0 if none)
    uint64_t aux_bytes;
};

struct SpkoHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_tensors;
    uint64_t meta_json_offset;
    uint64_t meta_json_len;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t reserved[2];
};

struct SpkeHeader {
    char     magic[8];
    uint32_t version;
    uint32_t layer_id;
    uint64_t num_embeddings;
    uint32_t head_dim;       // 256
    uint32_t block_size;     // 32
    uint32_t row_stride;     // 264 bytes = 256 FP8 + 8 UE8M0 scales
    uint32_t reserved;
    uint64_t data_offset;    // 4096B aligned
    uint64_t reserved2[2];
};
#pragma pack(pop)

static_assert(sizeof(SpkwHeader) == 64, "SpkwHeader must be 64 bytes");
static_assert(sizeof(SpkwTensorEntry) == 176, "SpkwTensorEntry size mismatch");
static_assert(sizeof(SpkoHeader) == 64, "SpkoHeader must be 64 bytes");
static_assert(sizeof(SpkeHeader) == 64, "SpkeHeader must be 64 bytes");

}  // namespace spark
