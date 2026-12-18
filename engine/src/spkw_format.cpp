#include "spark/spkw_format.hpp"
#include "spark/json_lite.hpp"
#include "spark/log.hpp"
#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace spark {

namespace {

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

inline bool is_allowed_spko_tensor(const std::string& name) {
    // Abliteration rules (docs/domain/abliteration/rules.md): ONLY layers.{L}.attn.wo_b.weight
    // or layers.{L}.ffn.shared_experts.w2.weight may be overlaid (never mtp.* or routed experts).
    if (name.rfind("layers.", 0) != 0) return false;
    size_t dot = name.find('.', 7);
    if (dot == std::string::npos || dot == 7) return false;
    for (size_t i = 7; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
    }
    std::string suffix = name.substr(dot + 1);
    return suffix == "attn.wo_b.weight" || suffix == "ffn.shared_experts.w2.weight";
}

inline size_t dtype_elem_bytes_for_slice(TensorDType dt, const std::string& name) {
    switch (dt) {
        case TensorDType::MXFP8_UE8M0:
        case TensorDType::UINT8:
            return 1;
        case TensorDType::BF16:
        case TensorDType::FP16:
            return 2;
        case TensorDType::FP32:
        case TensorDType::INT32:
            return 4;
        default:
            throw std::runtime_error("Unsupported dtype for overlay column slicing: " + name);
    }
}

void validate_tensor_entry(const SpkwTensorEntry& e,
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

    const auto dt = static_cast<TensorDType>(e.dtype);
    if (numel > 0) {
        switch (dt) {
            case TensorDType::FP32:
            case TensorDType::INT32: {
                uint64_t min_db = checked_mul_u64(numel, 4ULL, "fp32/int32 min data_bytes");
                if (e.data_offset == 0 || e.data_bytes < min_db) {
                    throw std::runtime_error("Insufficient data_bytes for 32-bit tensor '" + name + "' in " + ctx);
                }
                break;
            }
            case TensorDType::BF16:
            case TensorDType::FP16: {
                uint64_t min_db = checked_mul_u64(numel, 2ULL, "bf16/fp16 min data_bytes");
                if (e.data_offset == 0 || e.data_bytes < min_db) {
                    throw std::runtime_error("Insufficient data_bytes for 16-bit tensor '" + name + "' in " + ctx);
                }
                break;
            }
            case TensorDType::UINT8: {
                if (e.data_offset == 0 || e.data_bytes < numel) {
                    throw std::runtime_error("Insufficient data_bytes for UINT8 tensor '" + name + "' in " + ctx);
                }
                break;
            }
            case TensorDType::MXFP8_UE8M0: {
                if (e.ndims < 2) {
                    throw std::runtime_error("MXFP8_UE8M0 tensor requires ndims >= 2 for '" + name + "' in " + ctx);
                }
                uint64_t cols = static_cast<uint64_t>(e.shape[e.ndims - 1]);
                uint64_t rows = numel / cols;
                uint64_t min_sb = checked_mul_u64((rows + 31ULL) / 32ULL, (cols + 31ULL) / 32ULL, "mxfp8 min scale_bytes");
                if (e.data_offset == 0 || e.data_bytes < numel ||
                    e.scale_offset == 0 || e.scale_bytes < min_sb) {
                    throw std::runtime_error("Invalid MXFP8_UE8M0 data/scale size or offset for '" + name + "' in " + ctx);
                }
                break;
            }
            case TensorDType::MXFP4_UE8M0: {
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
                if (e.data_offset == 0 || e.data_bytes < min_db ||
                    e.scale_offset == 0 || e.scale_bytes < min_sb) {
                    throw std::runtime_error("Invalid MXFP4_UE8M0 data/scale size or offset for '" + name + "' in " + ctx);
                }
                break;
            }
            case TensorDType::EXL3_TRELLIS: {
                if (e.ndims != 2) {
                    throw std::runtime_error("EXL3_TRELLIS tensor requires ndims == 2 for '" + name + "' in " + ctx);
                }
                uint64_t N = static_cast<uint64_t>(e.shape[0]);
                uint64_t K = static_cast<uint64_t>(e.shape[1]);
                if ((N % 16ULL) != 0ULL || (K % 16ULL) != 0ULL) {
                    throw std::runtime_error("EXL3_TRELLIS shape must be divisible by 16 for '" + name + "' in " + ctx);
                }
                uint64_t tile_bytes = (256ULL * static_cast<uint64_t>(e.bpw_x100)) / 800ULL;
                if (e.bpw_x100 < 100 || e.bpw_x100 > 800 || tile_bytes == 0) {
                    throw std::runtime_error("Invalid EXL3_TRELLIS bpw_x100 for '" + name + "' in " + ctx);
                }
                uint64_t n_tiles = checked_mul_u64(N / 16ULL, K / 16ULL, "exl3 tiles");
                uint64_t min_db = checked_mul_u64(n_tiles, tile_bytes, "exl3 min data_bytes");
                uint64_t min_sb = checked_mul_u64(n_tiles, 2ULL, "exl3 min scale_bytes");
                if (e.data_offset == 0 || e.data_bytes < min_db ||
                    e.scale_offset == 0 || e.scale_bytes < min_sb) {
                    throw std::runtime_error("Invalid EXL3_TRELLIS data/scale size or offset for '" + name + "' in " + ctx);
                }
                if ((e.flags & 1u) != 0u) {
                    uint64_t min_ab = checked_add_u64(N, K, "exl3 min aux_bytes");
                    if (e.aux_offset == 0 || e.aux_bytes < min_ab) {
                        throw std::runtime_error("Invalid EXL3_TRELLIS RHT signs aux_offset/aux_bytes for '" + name + "' in " + ctx);
                    }
                }
                break;
            }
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

}  // namespace

void WeightStore::release_overlay() {
    if (overlay_mapped_ && overlay_mapped_ != MAP_FAILED) {
        munmap(overlay_mapped_, overlay_file_size_);
    }
    overlay_mapped_ = nullptr;
    overlay_file_size_ = 0;
    if (overlay_fd_ >= 0) {
#if defined(POSIX_FADV_DONTNEED)
        ::posix_fadvise(overlay_fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(overlay_fd_);
        overlay_fd_ = -1;
    }
}

void WeightStore::release_all() {
    tensors_.clear();
    owned_cuda_buffers_.clear();
    owned_host_buffers_.clear();
    release_overlay();
    if (mapped_ && mapped_ != MAP_FAILED) {
        munmap(mapped_, file_size_);
    }
    mapped_ = nullptr;
    file_size_ = 0;
    resident_bytes_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

WeightStore::~WeightStore() {
    release_all();
}

void WeightStore::load_spkw(const std::string& path, bool cuda_register) {
    release_all();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open .spkw file: " + path);
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SpkwHeader))) {
        release_all();
        throw std::runtime_error("Invalid .spkw file size: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);

    if (!cuda_register) {
        mapped_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            release_all();
            throw std::runtime_error("mmap failed for .spkw file: " + path);
        }
        resident_bytes_ = file_size_;
    }

    uint64_t bytes_since_fadvise = 0;
    auto read_file_exact = [&](uint64_t off, void* dst, size_t n) {
        check_file_range(off, n, file_size_, ".spkw read");
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd_, p + done, n - done, static_cast<off_t>(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed on .spkw: " + path + " (" + std::strerror(errno) + ")");
            }
            if (r == 0) throw std::runtime_error("Unexpected EOF on .spkw: " + path);
            done += static_cast<size_t>(r);
        }
        if (cuda_register && fd_ >= 0) {
            bytes_since_fadvise += static_cast<uint64_t>(n);
            if (bytes_since_fadvise >= (256ULL * 1024 * 1024)) {
#if defined(POSIX_FADV_DONTNEED)
                ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
                bytes_since_fadvise = 0;
            }
        }
    };

    read_file_exact(0, &header_, sizeof(SpkwHeader));
    if (std::memcmp(header_.magic, SPKW_MAGIC, 8) != 0) {
        throw std::runtime_error("Invalid .spkw magic in: " + path);
    }
    if (header_.version != 1) {
        throw std::runtime_error("Unsupported .spkw version: " + std::to_string(header_.version));
    }
    if (header_.world_size == 0 || header_.rank >= header_.world_size) {
        throw std::runtime_error("Invalid .spkw rank/world_size: " +
                                 std::to_string(header_.rank) + "/" + std::to_string(header_.world_size));
    }
    if (header_.config_json_len > (64ULL * 1024 * 1024)) {
        throw std::runtime_error("Unreasonable .spkw config_json_len in: " + path);
    }
    check_file_range(header_.config_json_offset, header_.config_json_len, file_size_, "config_json");
    uint64_t table_bytes = checked_mul_u64(static_cast<uint64_t>(header_.n_tensors), sizeof(SpkwTensorEntry), "tensor_table");
    check_file_range(header_.table_offset, table_bytes, file_size_, "tensor_table");

    std::string cfg_json(static_cast<size_t>(header_.config_json_len), '\0');
    if (header_.config_json_len > 0) {
        read_file_exact(header_.config_json_offset, cfg_json.data(), static_cast<size_t>(header_.config_json_len));
    }
    std::vector<SpkwTensorEntry> entries(header_.n_tensors);
    if (header_.n_tensors > 0) {
        read_file_exact(header_.table_offset, entries.data(), static_cast<size_t>(table_bytes));
    }
    if (header_.reserved != 0u) {
        uint32_t crc = 0u;
        if (!cfg_json.empty()) {
            crc = spk_crc32_update(crc, cfg_json.data(), cfg_json.size());
        }
        if (table_bytes > 0) {
            crc = spk_crc32_update(crc, entries.data(), static_cast<size_t>(table_bytes));
        }
        if (header_.reserved != spk_crc32_nonzero(crc)) {
            throw std::runtime_error("Corrupt .spkw header/table CRC32 mismatch in: " + path);
        }
    }
    config_ = ModelConfig::from_json_string(cfg_json);

    // Validate every tensor descriptor before allocating or touching memory!
    for (uint32_t i = 0; i < header_.n_tensors; ++i) {
        validate_tensor_entry(entries[i], file_size_, config_.hidden_size, ".spkw");
    }
    tensors_.reserve(header_.n_tensors);

    // Stream-load directly from NVMe into ONE single contiguous GPU slab (zero cudaMalloc
    // fragmentation across 24,000+ tensors!) with periodic POSIX_FADV_DONTNEED every 256 MiB
    // so Linux page cache never duplicates the 100 GiB file in GB10 unified RAM!
    std::vector<uint8_t> stage_buf;
    const uint8_t* mmap_base = static_cast<const uint8_t*>(mapped_);

    const bool shard_shared_2x = (cuda_register &&
                                  header_.parallel_mode == static_cast<uint32_t>(ParallelMode::TP_EP_2X) &&
                                  header_.world_size == 2);
    const auto& rcfg = RuntimeConfig::global();
    const bool shard_engram_wkv = (cuda_register && header_.world_size >= 2 && !rcfg.keep_full_engram_wkv);
    const bool shard_attn_3x = (cuda_register &&
                                header_.parallel_mode == static_cast<uint32_t>(ParallelMode::EP_3X) &&
                                header_.world_size >= 2 &&
                                !rcfg.keep_full_attn &&
                                config_.o_groups >= static_cast<int>(header_.world_size) &&
                                config_.num_attention_heads > 0 &&
                                (config_.num_attention_heads % config_.o_groups) == 0);
    int attn_g_start = 0, attn_g_count = 0, attn_h_start = 0, attn_h_count = 0;
    if (shard_attn_3x) {
        ModelConfig::attn_group_shard(config_.o_groups, config_.num_attention_heads,
                                      static_cast<int>(header_.rank),
                                      static_cast<int>(header_.world_size),
                                      attn_g_start, attn_g_count, attn_h_start, attn_h_count,
                                      rcfg.attn_small_rank);
    }

    struct SliceSpec {
        int kind = 0;         // 0=untouched, 1=2D row-slice, 2=2D col-slice, 3=1D elem-slice
        uint64_t start = 0;
        uint64_t count = 0;
        size_t elem_bytes = 1;
    };
    const int64_t engram_full_cols = static_cast<int64_t>(std::max(0, config_.engram_max_ngram_size - 1)) *
                                     static_cast<int64_t>(config_.engram_n_heads);
    const int64_t engram_full_in = engram_full_cols * static_cast<int64_t>(config_.engram_head_dim);

    auto classify_slice = [&](const SpkwTensorEntry& e) -> SliceSpec {
        const auto dt = static_cast<TensorDType>(e.dtype);
        const bool is_mxfp8 = (dt == TensorDType::MXFP8_UE8M0);
        const bool is_bf16 = (dt == TensorDType::BF16);
        std::string nm(e.name, strnlen(e.name, sizeof(e.name)));

        // 1. TP_EP_2X shared_experts load-time sharding (2x Spark)
        if (shard_shared_2x && is_mxfp8 && e.ndims == 2 &&
            (e.shape[0] % 64) == 0 && (e.shape[1] % 64) == 0) {
            if (nm.ends_with("shared_experts.w1.weight") || nm.ends_with("shared_experts.w3.weight")) {
                uint64_t half_r = static_cast<uint64_t>(e.shape[0] / 2);
                return SliceSpec{1, header_.rank == 1 ? half_r : 0, half_r, 1};
            }
            if (nm.ends_with("shared_experts.w2.weight")) {
                uint64_t half_c = static_cast<uint64_t>(e.shape[1] / 2);
                return SliceSpec{2, header_.rank == 1 ? half_c : 0, half_c, 1};
            }
        }

        // 2. Engram wkv column sharding across world_size >= 2 (exact 32-col alignment, e.g. 6144 -> 3072 or 2048)
        if (shard_engram_wkv && is_mxfp8 && e.ndims == 2 && nm.ends_with("engram.wkv.weight") &&
            engram_full_cols > 0 && e.shape[1] == engram_full_in &&
            (engram_full_cols % static_cast<int64_t>(header_.world_size)) == 0 &&
            (e.shape[0] % 32) == 0) {
            uint64_t c_cnt = static_cast<uint64_t>(e.shape[1]) / static_cast<uint64_t>(header_.world_size);
            if ((c_cnt % 32) == 0) {
                return SliceSpec{2, c_cnt * static_cast<uint64_t>(header_.rank), c_cnt, 1};
            }
        }

        // 3. EP_3X load-time uneven group-aligned TP=3 Attention sharding (3/3/2 groups = 24/24/16 heads).
        //    Matches strict ".attn." suffix so indexer.wq_b.weight is never touched, and checks full shape
        //    so pre-sharded checkpoints are never double-sliced.
        if (shard_attn_3x && attn_g_count > 0 && attn_h_count > 0) {
            if ((is_mxfp8 || is_bf16) && e.ndims == 2) {
                const size_t eb = is_mxfp8 ? 1u : 2u;
                if (nm.ends_with(".attn.wq_b.weight") &&
                    e.shape[0] == static_cast<int64_t>(config_.num_attention_heads) * config_.head_dim) {
                    uint64_t r0 = static_cast<uint64_t>(attn_h_start) * static_cast<uint64_t>(config_.head_dim);
                    uint64_t rc = static_cast<uint64_t>(attn_h_count) * static_cast<uint64_t>(config_.head_dim);
                    if (!is_mxfp8 || ((r0 % 32) == 0 && (rc % 32) == 0 && (e.shape[0] % 32) == 0 && (e.shape[1] % 32) == 0)) {
                        return SliceSpec{1, r0, rc, eb};
                    }
                }
                if (nm.ends_with(".attn.wo_a.weight") &&
                    e.shape[0] == static_cast<int64_t>(config_.o_groups) * config_.o_lora_rank) {
                    uint64_t r0 = static_cast<uint64_t>(attn_g_start) * static_cast<uint64_t>(config_.o_lora_rank);
                    uint64_t rc = static_cast<uint64_t>(attn_g_count) * static_cast<uint64_t>(config_.o_lora_rank);
                    if (!is_mxfp8 || ((r0 % 32) == 0 && (rc % 32) == 0 && (e.shape[0] % 32) == 0 && (e.shape[1] % 32) == 0)) {
                        return SliceSpec{1, r0, rc, eb};
                    }
                }
                if (nm.ends_with(".attn.wo_b.weight") &&
                    e.shape[1] == static_cast<int64_t>(config_.o_groups) * config_.o_lora_rank) {
                    uint64_t c0 = static_cast<uint64_t>(attn_g_start) * static_cast<uint64_t>(config_.o_lora_rank);
                    uint64_t cc = static_cast<uint64_t>(attn_g_count) * static_cast<uint64_t>(config_.o_lora_rank);
                    if (!is_mxfp8 || ((c0 % 32) == 0 && (cc % 32) == 0 && (e.shape[0] % 32) == 0 && (e.shape[1] % 32) == 0)) {
                        return SliceSpec{2, c0, cc, eb};
                    }
                }
            } else if (e.ndims == 1 && dt == TensorDType::FP32 &&
                       nm.ends_with(".attn.attn_sink") &&
                       e.shape[0] == config_.num_attention_heads) {
                return SliceSpec{3, static_cast<uint64_t>(attn_h_start), static_cast<uint64_t>(attn_h_count), sizeof(float)};
            }
        }
        return SliceSpec{};
    };

    // Enforce quantizer/rules.md: native-3x (EP_3X) preserves official BF16 head by default;
    // explicit opt-in SPARK_MXFP8_HEAD=1 allows on-the-fly MXFP8 head for max decode throughput.
    const bool mxfp8_head = (cuda_register &&
                             header_.world_size >= 2 &&
                             !rcfg.keep_bf16_head &&
                             (header_.parallel_mode == static_cast<uint32_t>(ParallelMode::TP_EP_2X) ||
                              rcfg.mxfp8_head));
    auto is_mxfp8_head = [&](const SpkwTensorEntry& e) -> bool {
        if (!mxfp8_head || e.dtype != static_cast<uint32_t>(TensorDType::BF16) || e.ndims != 2) return false;
        if (e.shape[0] <= 0 || e.shape[1] <= 0) return false;
        if ((e.shape[1] % 32) != 0 || e.data_offset == 0) return false;
        uint64_t expected_bf16 = checked_mul_u64(
            checked_mul_u64(static_cast<uint64_t>(e.shape[0]), static_cast<uint64_t>(e.shape[1]), "head elems"),
            2ULL, "head bf16 bytes");
        if (e.data_bytes < expected_bf16) return false;
        std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
        // Keep tiny 22 MB markov_head in exact BF16 on EP_3X so DSpark draft acceptance stays at ~90%!
        if (nm == "head.weight") return true;
        return (header_.parallel_mode == static_cast<uint32_t>(ParallelMode::TP_EP_2X)) &&
               nm.ends_with("markov_head.head.weight");
    };

    uint8_t* gpu_slab = nullptr;
    uint64_t total_gpu_bytes = 0;
    uint64_t slab_cursor = 0;
    if (cuda_register) {
        for (uint32_t i = 0; i < header_.n_tensors; ++i) {
            const SpkwTensorEntry& e = entries[i];
            SliceSpec sp = classify_slice(e);
            uint64_t db = e.data_bytes;
            uint64_t sb = e.scale_bytes;
            if (sp.kind == 1) {
                uint64_t full_r = static_cast<uint64_t>(e.shape[0]);
                uint64_t full_c = static_cast<uint64_t>(e.shape[1]);
                uint64_t full_db = checked_mul_u64(checked_mul_u64(full_r, full_c, "row-shard full elems"), sp.elem_bytes, "row-shard full db");
                db = checked_mul_u64(checked_mul_u64(sp.count, full_c, "row-shard elems"), sp.elem_bytes, "row-shard db");
                if (e.data_bytes < full_db || e.data_offset == 0 || sp.start + sp.count > full_r) {
                    throw std::runtime_error("Invalid row-shard tensor byte sizes/offsets in .spkw");
                }
                if (static_cast<TensorDType>(e.dtype) == TensorDType::MXFP8_UE8M0) {
                    uint64_t full_sb = checked_mul_u64(full_r / 32, full_c / 32, "row-shard full sb");
                    sb = checked_mul_u64(sp.count / 32, full_c / 32, "row-shard sb");
                    if (e.scale_bytes < full_sb || e.scale_offset == 0) {
                        throw std::runtime_error("Invalid row-shard MXFP8 scale sizes/offsets in .spkw");
                    }
                } else {
                    sb = 0;
                }
            } else if (sp.kind == 2) {
                uint64_t full_r = static_cast<uint64_t>(e.shape[0]);
                uint64_t full_c = static_cast<uint64_t>(e.shape[1]);
                uint64_t full_db = checked_mul_u64(checked_mul_u64(full_r, full_c, "col-shard full elems"), sp.elem_bytes, "col-shard full db");
                db = checked_mul_u64(checked_mul_u64(full_r, sp.count, "col-shard elems"), sp.elem_bytes, "col-shard db");
                if (e.data_bytes < full_db || e.data_offset == 0 || sp.start + sp.count > full_c) {
                    throw std::runtime_error("Invalid col-shard tensor byte sizes/offsets in .spkw");
                }
                if (static_cast<TensorDType>(e.dtype) == TensorDType::MXFP8_UE8M0) {
                    uint64_t full_sb = checked_mul_u64(full_r / 32, full_c / 32, "col-shard full sb");
                    sb = checked_mul_u64(full_r / 32, sp.count / 32, "col-shard sb");
                    if (e.scale_bytes < full_sb || e.scale_offset == 0) {
                        throw std::runtime_error("Invalid col-shard MXFP8 scale sizes/offsets in .spkw");
                    }
                } else {
                    sb = 0;
                }
            } else if (sp.kind == 3) {
                uint64_t full_n = static_cast<uint64_t>(e.shape[0]);
                uint64_t full_db = checked_mul_u64(full_n, sp.elem_bytes, "1d-shard full db");
                db = checked_mul_u64(sp.count, sp.elem_bytes, "1d-shard db");
                sb = 0;
                if (e.data_bytes < full_db || e.data_offset == 0 || sp.start + sp.count > full_n) {
                    throw std::runtime_error("Invalid 1d-shard tensor byte sizes/offsets in .spkw");
                }
            } else if (is_mxfp8_head(e)) {
                db = checked_mul_u64(static_cast<uint64_t>(e.shape[0]), static_cast<uint64_t>(e.shape[1]), "mxfp8 head db");
                sb = checked_mul_u64((static_cast<uint64_t>(e.shape[0]) + 31ULL) / 32ULL,
                                     static_cast<uint64_t>(e.shape[1] / 32), "mxfp8 head sb");
            }
            if (db > 0 && e.data_offset > 0) {
                total_gpu_bytes = checked_add_u64(total_gpu_bytes, checked_align256(db), "total_gpu_bytes");
            }
            if (sb > 0 && (e.scale_offset > 0 || is_mxfp8_head(e))) {
                total_gpu_bytes = checked_add_u64(total_gpu_bytes, checked_align256(sb), "total_gpu_bytes");
            }
            if (e.aux_bytes > 0 && e.aux_offset > 0) {
                total_gpu_bytes = checked_add_u64(total_gpu_bytes, checked_align256(e.aux_bytes), "total_gpu_bytes");
            }
        }
        if (total_gpu_bytes > 0) {
            GpuBuffer slab;
            slab.allocate(static_cast<size_t>(total_gpu_bytes), false);
            gpu_slab = slab.as<uint8_t>();
            resident_bytes_ += slab.bytes();
            owned_cuda_buffers_.push_back(std::move(slab));
        }
    }

    auto alloc_from_slab = [&](uint64_t bytes) -> uint8_t* {
        uint64_t aligned = checked_align256(bytes);
        if (aligned > total_gpu_bytes || slab_cursor > total_gpu_bytes - aligned) {
            throw std::runtime_error("WeightStore GPU slab cursor overflow");
        }
        uint8_t* p = gpu_slab + slab_cursor;
        slab_cursor += aligned;
        return p;
    };

    auto get_dev_ptr = [&](uint64_t off, uint64_t bytes) -> const void* {
        if (bytes == 0 || off == 0) return nullptr;
        check_file_range(off, bytes, file_size_, "tensor slice");
        if (!cuda_register) return mmap_base + off;
        uint8_t* dst_ptr = alloc_from_slab(bytes);
        constexpr size_t CHUNK = 64ULL * 1024 * 1024;
        size_t buf_sz = std::min<size_t>(static_cast<size_t>(bytes), CHUNK);
        if (stage_buf.size() < buf_sz) stage_buf.resize(buf_sz);
        uint64_t done = 0;
        while (done < bytes) {
            size_t cur = static_cast<size_t>(std::min<uint64_t>(CHUNK, bytes - done));
            read_file_exact(off + done, stage_buf.data(), cur);
            SPARK_CUDA_CHECK(cudaMemcpy(dst_ptr + done, stage_buf.data(), cur, cudaMemcpyHostToDevice));
            done += cur;
        }
        return dst_ptr;
    };

    auto get_col_slice_dev_ptr = [&](uint64_t off, uint64_t rows, uint64_t full_cols,
                                     uint64_t col_start, uint64_t col_count, size_t elem_bytes) -> const void* {
        uint64_t full_row_b = full_cols * static_cast<uint64_t>(elem_bytes);
        uint64_t slice_off_b = col_start * static_cast<uint64_t>(elem_bytes);
        uint64_t slice_row_b = col_count * static_cast<uint64_t>(elem_bytes);
        uint64_t slice_bytes = rows * slice_row_b;
        uint64_t full_bytes = rows * full_row_b;
        check_file_range(off, full_bytes, file_size_, "col_slice tensor");
        uint8_t* dst_ptr = alloc_from_slab(slice_bytes);
        // Stream in <= 16 MiB strips to keep transient host RAM tiny during wo_b / engram.wkv sharding
        constexpr uint64_t STRIP_BYTES = 16ULL * 1024 * 1024;
        uint64_t strip_rows = std::max<uint64_t>(1, std::min<uint64_t>(rows, STRIP_BYTES / std::max<uint64_t>(1, full_row_b)));
        std::vector<uint8_t> full_buf(strip_rows * full_row_b);
        std::vector<uint8_t> slice_buf(strip_rows * slice_row_b);
        for (uint64_t r0 = 0; r0 < rows; r0 += strip_rows) {
            uint64_t nr = std::min(strip_rows, rows - r0);
            read_file_exact(off + r0 * full_row_b, full_buf.data(), nr * full_row_b);
            for (uint64_t r = 0; r < nr; ++r) {
                std::memcpy(slice_buf.data() + r * slice_row_b,
                            full_buf.data() + r * full_row_b + slice_off_b,
                            slice_row_b);
            }
            SPARK_CUDA_CHECK(cudaMemcpy(dst_ptr + r0 * slice_row_b, slice_buf.data(), nr * slice_row_b, cudaMemcpyHostToDevice));
        }
        return dst_ptr;
    };

    for (uint32_t i = 0; i < header_.n_tensors; ++i) {
        const SpkwTensorEntry& e = entries[i];
        MappedTensor t;
        t.name = std::string(e.name, strnlen(e.name, sizeof(e.name)));
        t.dtype = static_cast<TensorDType>(e.dtype);
        t.ndims = static_cast<int>(e.ndims);
        for (int d = 0; d < 4; ++d) t.shape[d] = e.shape[d];
        t.bpw_x100 = e.bpw_x100;
        t.flags = e.flags;

        SliceSpec sp = classify_slice(e);
        if (sp.kind == 1) {
            // Row-shard 2D weight (shared_experts.{w1,w3} on 2x, attn.{wq_b,wo_a} on 3x)
            uint64_t full_c = static_cast<uint64_t>(e.shape[1]);
            uint64_t db = sp.count * full_c * static_cast<uint64_t>(sp.elem_bytes);
            uint64_t doff = e.data_offset + sp.start * full_c * static_cast<uint64_t>(sp.elem_bytes);
            t.shape[0] = static_cast<int64_t>(sp.count);
            t.data_bytes = db;
            t.aux_bytes = 0;
            t.data = get_dev_ptr(doff, db);
            t.aux = nullptr;
            if (t.dtype == TensorDType::MXFP8_UE8M0) {
                uint64_t sb = (sp.count / 32) * (full_c / 32);
                uint64_t soff = e.scale_offset + (sp.start / 32) * (full_c / 32);
                t.scale_bytes = sb;
                t.scale = get_dev_ptr(soff, sb);
            } else {
                t.scale_bytes = 0;
                t.scale = nullptr;
            }
        } else if (sp.kind == 2) {
            // Col-shard 2D weight (shared_experts.w2 on 2x, engram.wkv on 2x/3x, attn.wo_b on 3x)
            uint64_t full_r = static_cast<uint64_t>(e.shape[0]);
            uint64_t full_c = static_cast<uint64_t>(e.shape[1]);
            t.shape[1] = static_cast<int64_t>(sp.count);
            t.data_bytes = full_r * sp.count * static_cast<uint64_t>(sp.elem_bytes);
            t.aux_bytes = 0;
            t.data = get_col_slice_dev_ptr(e.data_offset, full_r, full_c, sp.start, sp.count, sp.elem_bytes);
            t.aux = nullptr;
            if (t.dtype == TensorDType::MXFP8_UE8M0) {
                t.scale_bytes = (full_r / 32) * (sp.count / 32);
                t.scale = get_col_slice_dev_ptr(e.scale_offset, full_r / 32, full_c / 32,
                                                sp.start / 32, sp.count / 32, 1);
            } else {
                t.scale_bytes = 0;
                t.scale = nullptr;
            }
        } else if (sp.kind == 3) {
            // 1D slice (attn.attn_sink FP32 on 3x)
            uint64_t db = sp.count * static_cast<uint64_t>(sp.elem_bytes);
            uint64_t doff = e.data_offset + sp.start * static_cast<uint64_t>(sp.elem_bytes);
            t.shape[0] = static_cast<int64_t>(sp.count);
            t.data_bytes = db;
            t.scale_bytes = 0;
            t.aux_bytes = 0;
            t.data = get_dev_ptr(doff, db);
            t.scale = nullptr;
            t.aux = nullptr;
        } else if (is_mxfp8_head(e)) {
            // On-the-fly MXFP8 E4M3FN + UE8M0 (32x32) quantization of head.weight:
            // Halves 662 MB -> 331 MB VRAM & doubles both lm_head and DSpark draft head bandwidth!
            uint64_t rows = static_cast<uint64_t>(e.shape[0]);
            uint64_t cols = static_cast<uint64_t>(e.shape[1]);
            uint64_t rblk = (rows + 31ULL) / 32ULL;
            uint64_t cblk = cols / 32;
            uint64_t db = rows * cols;
            uint64_t sb = rblk * cblk;
            uint8_t* d_dst = alloc_from_slab(db);
            uint8_t* s_dst = alloc_from_slab(sb);
            std::vector<uint8_t> s_host(sb, 255);
            constexpr uint64_t STRIP_BLKS = 32;  // 1024 rows at a time (~10 MB)
            std::vector<uint16_t> bf_strip(STRIP_BLKS * 32 * cols);
            std::vector<uint8_t> q_strip(STRIP_BLKS * 32 * cols);
            for (uint64_t rb0 = 0; rb0 < rblk; rb0 += STRIP_BLKS) {
                uint64_t cur_rb = std::min(STRIP_BLKS, rblk - rb0);
                uint64_t row_off = rb0 * 32;
                uint64_t cur_rows = std::min<uint64_t>(cur_rb * 32, rows - row_off);
                read_file_exact(e.data_offset + row_off * cols * 2, bf_strip.data(), cur_rows * cols * 2);
                for (uint64_t lr = 0; lr < cur_rb; ++lr) {
                    uint64_t dr_lim = std::min<uint64_t>(32, cur_rows - lr * 32);
                    for (uint64_t cb = 0; cb < cblk; ++cb) {
                        float amax = 0.0f;
                        for (uint64_t dr = 0; dr < dr_lim; ++dr) {
                            const uint16_t* rp = bf_strip.data() + (lr * 32 + dr) * cols + cb * 32;
                            for (uint64_t dc = 0; dc < 32; ++dc) {
                                uint32_t u = static_cast<uint32_t>(rp[dc]) << 16;
                                float v; std::memcpy(&v, &u, 4);
                                float av = std::fabs(v);
                                if (av > amax) amax = av;
                            }
                        }
                        uint8_t sc_u8 = 255;
                        float inv_sc = 0.0f;
                        if (std::isfinite(amax) && amax > 0.0f) {
                            float raw_sc = amax / 448.0f;
                            int exp_i = static_cast<int>(std::ceil(std::log2(std::max(raw_sc, 1e-37f)))) + 127;
                            exp_i = std::max(1, std::min(254, exp_i));
                            sc_u8 = static_cast<uint8_t>(exp_i);
                            uint32_t su = static_cast<uint32_t>(sc_u8) << 23;
                            float sc_f; std::memcpy(&sc_f, &su, 4);
                            inv_sc = 1.0f / sc_f;
                        }
                        s_host[(rb0 + lr) * cblk + cb] = sc_u8;
                        for (uint64_t dr = 0; dr < dr_lim; ++dr) {
                            const uint16_t* rp = bf_strip.data() + (lr * 32 + dr) * cols + cb * 32;
                            uint8_t* qp = q_strip.data() + (lr * 32 + dr) * cols + cb * 32;
                            for (uint64_t dc = 0; dc < 32; ++dc) {
                                uint32_t u = static_cast<uint32_t>(rp[dc]) << 16;
                                float v; std::memcpy(&v, &u, 4);
                                float sv = std::max(-448.0f, std::min(448.0f, v * inv_sc));
                                __nv_fp8_e4m3 fq(sv);
                                qp[dc] = fq.__x;
                            }
                        }
                    }
                }
                SPARK_CUDA_CHECK(cudaMemcpy(d_dst + row_off * cols, q_strip.data(), cur_rows * cols, cudaMemcpyHostToDevice));
            }
            SPARK_CUDA_CHECK(cudaMemcpy(s_dst, s_host.data(), sb, cudaMemcpyHostToDevice));
            t.dtype = TensorDType::MXFP8_UE8M0;
            t.data_bytes = db;
            t.scale_bytes = sb;
            t.aux_bytes = 0;
            t.data = d_dst;
            t.scale = s_dst;
            t.aux = nullptr;
        } else {
            t.data_bytes = e.data_bytes;
            t.scale_bytes = e.scale_bytes;
            t.aux_bytes = e.aux_bytes;
            t.data = get_dev_ptr(e.data_offset, e.data_bytes);
            t.scale = get_dev_ptr(e.scale_offset, e.scale_bytes);
            t.aux = get_dev_ptr(e.aux_offset, e.aux_bytes);
        }
        if (cuda_register) {
            t.data_cap_bytes = (t.data != nullptr && t.data_bytes > 0)
                                   ? static_cast<size_t>(checked_align256(t.data_bytes))
                                   : 0;
            t.scale_cap_bytes = (t.scale != nullptr && t.scale_bytes > 0)
                                    ? static_cast<size_t>(checked_align256(t.scale_bytes))
                                    : 0;
        }
        tensors_.emplace(t.name, std::move(t));
    }
    if (cuda_register && fd_ >= 0) {
        // Release page cache hint & close fd immediately so Linux never duplicates the 100 GiB file in GB10 RAM!
#if defined(POSIX_FADV_DONTNEED)
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd_);
        fd_ = -1;
    }
}

void WeightStore::apply_overlay(const std::string& spko_path,
                                bool cuda_register,
                                bool allow_unverified_kl) {
    // Always release the overlay file on exception; when cuda_register=true we overwrite slab slices in-place
    // (or copy into owned GPU memory) so the .spko mmap + page cache are ALWAYS released immediately!
    struct OverlayCleanupGuard {
        WeightStore* self;
        bool active = true;
        ~OverlayCleanupGuard() {
            if (active && self) self->release_overlay();
        }
    } ov_guard{this, true};

    release_overlay();
    overlay_fd_ = ::open(spko_path.c_str(), O_RDONLY);
    if (overlay_fd_ < 0) {
        throw std::runtime_error("Failed to open .spko overlay: " + spko_path);
    }
    struct stat st{};
    if (::fstat(overlay_fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SpkoHeader))) {
        throw std::runtime_error("Invalid .spko overlay size: " + spko_path);
    }
    overlay_file_size_ = static_cast<size_t>(st.st_size);
    overlay_mapped_ = ::mmap(nullptr, overlay_file_size_, PROT_READ, MAP_PRIVATE, overlay_fd_, 0);
    if (overlay_mapped_ == MAP_FAILED) {
        overlay_mapped_ = nullptr;
        throw std::runtime_error("mmap failed for .spko overlay: " + spko_path);
    }

    const uint8_t* base = static_cast<const uint8_t*>(overlay_mapped_);
    SpkoHeader oh{};
    std::memcpy(&oh, base, sizeof(SpkoHeader));
    if (std::memcmp(oh.magic, SPKO_MAGIC, 8) != 0 || oh.version != 1) {
        throw std::runtime_error("Invalid .spko header in: " + spko_path);
    }
    if (oh.meta_json_len > (64ULL * 1024 * 1024)) {
        throw std::runtime_error("Unreasonable .spko meta_json_len in: " + spko_path);
    }
    if (oh.meta_json_len > 0) {
        check_file_range(oh.meta_json_offset, oh.meta_json_len, overlay_file_size_, ".spko meta_json");
    }
    uint64_t table_bytes = checked_mul_u64(static_cast<uint64_t>(oh.n_tensors), sizeof(SpkwTensorEntry), ".spko table");
    check_file_range(oh.table_offset, table_bytes, overlay_file_size_, ".spko tensor_table");

    if (oh.reserved[0] != 0ULL) {
        uint32_t crc = 0u;
        if (oh.meta_json_len > 0) {
            crc = spk_crc32_update(crc, base + oh.meta_json_offset, static_cast<size_t>(oh.meta_json_len));
        }
        if (table_bytes > 0) {
            crc = spk_crc32_update(crc, base + oh.table_offset, static_cast<size_t>(table_bytes));
        }
        if (oh.reserved[0] != static_cast<uint64_t>(spk_crc32_nonzero(crc))) {
            throw std::runtime_error("Corrupt .spko header/table CRC32 mismatch in: " + spko_path);
        }
    }

    JsonValue meta_doc;
    bool has_meta_doc = false;
    if (oh.meta_json_len > 0) {
        std::string meta_str(reinterpret_cast<const char*>(base + oh.meta_json_offset),
                             static_cast<size_t>(oh.meta_json_len));
        std::string parse_err;
        if (!JsonParser::parse(meta_str, meta_doc, &parse_err) || !meta_doc.is_object()) {
            throw std::runtime_error("Malformed .spko meta_json: " + (parse_err.empty() ? "not a JSON object" : parse_err));
        }
        has_meta_doc = true;
    }
    if (!allow_unverified_kl) {
        if (!has_meta_doc) {
            throw std::runtime_error(
                "Rejected .spko overlay: missing meta_json with verified kl_divergence (pass allow_unverified_kl=true to override)");
        }
        const JsonValue* kl_v = meta_doc.find("kl_divergence");
        if (!kl_v || kl_v->is_null() || !kl_v->is_number()) {
            throw std::runtime_error(
                "Rejected .spko overlay: meta_json missing finite numeric kl_divergence");
        }
        const double kl = kl_v->as_double();
        if (!std::isfinite(kl) || kl < 0.0 || kl > 0.02) {
            throw std::runtime_error(
                "Rejected .spko overlay: kl_divergence=" + std::to_string(kl) +
                " violates hard intelligence guard [0.0, 0.02]");
        }
    }

    const auto* entries = reinterpret_cast<const SpkwTensorEntry*>(base + oh.table_offset);
    // Pre-validate every entry before mutating tensors_ (atomic all-or-nothing validation).
    for (uint32_t i = 0; i < oh.n_tensors; ++i) {
        const SpkwTensorEntry& e = entries[i];
        std::string name(e.name, strnlen(e.name, sizeof(e.name)));
        if (!is_allowed_spko_tensor(name)) {
            throw std::runtime_error(
                "Rejected .spko overlay tensor outside allowlist (only layers.{L}.attn.wo_b / shared_experts.w2 allowed): " +
                name);
        }
        if (e.data_bytes == 0) {
            throw std::runtime_error("Empty overlay tensor data_bytes=0 for: " + name);
        }
        validate_tensor_entry(e, overlay_file_size_, config_.hidden_size, ".spko overlay");
    }

    auto write_gpu_or_alloc = [&](MappedTensor& dst, const void* src_d, size_t d_bytes,
                                  const void* src_s, size_t s_bytes) {
        void* old_data_ptr = const_cast<void*>(dst.data);
        size_t old_data_cap = dst.data_cap_bytes;
        void* old_scale_ptr = const_cast<void*>(dst.scale);
        size_t old_scale_cap = dst.scale_cap_bytes;

        dst.data_bytes = d_bytes;
        dst.aux = nullptr;
        dst.aux_bytes = 0;

        if (old_data_ptr != nullptr && d_bytes <= old_data_cap) {
            SPARK_CUDA_CHECK(cudaMemcpy(old_data_ptr, src_d, d_bytes, cudaMemcpyHostToDevice));
        } else {
            GpuBuffer db(d_bytes, false);
            SPARK_CUDA_CHECK(cudaMemcpy(db.data(), src_d, d_bytes, cudaMemcpyHostToDevice));
            dst.data = db.data();
            dst.data_cap_bytes = db.bytes();
            resident_bytes_ += db.bytes();
            owned_cuda_buffers_.push_back(std::move(db));
        }

        if (src_s != nullptr && s_bytes > 0) {
            dst.scale_bytes = s_bytes;
            if (old_scale_ptr != nullptr && s_bytes <= old_scale_cap) {
                SPARK_CUDA_CHECK(cudaMemcpy(old_scale_ptr, src_s, s_bytes, cudaMemcpyHostToDevice));
            } else {
                GpuBuffer sb(s_bytes, false);
                SPARK_CUDA_CHECK(cudaMemcpy(sb.data(), src_s, s_bytes, cudaMemcpyHostToDevice));
                dst.scale = sb.data();
                dst.scale_cap_bytes = sb.bytes();
                resident_bytes_ += sb.bytes();
                owned_cuda_buffers_.push_back(std::move(sb));
            }
        } else {
            dst.scale = nullptr;
            dst.scale_bytes = 0;
            dst.scale_cap_bytes = 0;
        }
    };

    int applied = 0;
    for (uint32_t i = 0; i < oh.n_tensors; ++i) {
        const SpkwTensorEntry& e = entries[i];
        std::string name(e.name, strnlen(e.name, sizeof(e.name)));
        auto it = tensors_.find(name);
        if (it == tensors_.end()) continue;

        MappedTensor& dst = it->second;
        const uint8_t* src_data = base + e.data_offset;
        const uint8_t* src_scale = (e.scale_bytes > 0) ? (base + e.scale_offset) : nullptr;

        // If base weight is column-sharded (e.g., TP_EP_2X wo_b [5120, 4096] vs overlay full [5120, 8192]),
        // slice the exact columns owned by this rank!
        bool need_col_slice = (e.ndims == 2 && dst.ndims == 2 &&
                               e.shape[0] == dst.shape[0] && e.shape[1] > dst.shape[1]);

        if (!need_col_slice) {
            if (e.ndims != static_cast<uint32_t>(dst.ndims)) {
                throw std::runtime_error("Overlay ndims mismatch for: " + name);
            }
            for (int d = 0; d < dst.ndims; ++d) {
                if (e.shape[d] != dst.shape[d]) {
                    throw std::runtime_error("Overlay shape mismatch for: " + name);
                }
            }
            dst.dtype = static_cast<TensorDType>(e.dtype);
            dst.bpw_x100 = e.bpw_x100;
            dst.flags = e.flags;

            if (cuda_register) {
                write_gpu_or_alloc(dst,
                                   src_data, static_cast<size_t>(e.data_bytes),
                                   src_scale, src_scale ? static_cast<size_t>(e.scale_bytes) : 0);
            } else {
                dst.data_bytes = static_cast<size_t>(e.data_bytes);
                dst.data_cap_bytes = 0;
                dst.scale = nullptr;
                dst.scale_bytes = 0;
                dst.scale_cap_bytes = 0;
                dst.aux = nullptr;
                dst.aux_bytes = 0;
                auto hb = std::make_unique<uint8_t[]>(static_cast<size_t>(e.data_bytes));
                std::memcpy(hb.get(), src_data, static_cast<size_t>(e.data_bytes));
                dst.data = hb.get();
                owned_host_buffers_.push_back(std::move(hb));
                if (src_scale) {
                    auto sb = std::make_unique<uint8_t[]>(static_cast<size_t>(e.scale_bytes));
                    std::memcpy(sb.get(), src_scale, static_cast<size_t>(e.scale_bytes));
                    dst.scale = sb.get();
                    dst.scale_bytes = static_cast<size_t>(e.scale_bytes);
                    owned_host_buffers_.push_back(std::move(sb));
                }
            }
        } else {
            // RowParallel column slice along dim=1 (supports BF16, FP16, FP32, INT32, UINT8, MXFP8_UE8M0)
            int64_t rows = e.shape[0];
            int64_t full_cols = e.shape[1];
            if (rows <= 0 || full_cols <= 0 || full_cols > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Invalid overlay slice dimensions for: " + name);
            }
            int col_start = 0, col_count = 0;
            if (name.ends_with(".attn.wo_b.weight") &&
                config_.o_groups > 0 && config_.o_lora_rank > 0 &&
                full_cols == static_cast<int64_t>(config_.o_groups) * config_.o_lora_rank) {
                int gs = 0, gc = 0, hs = 0, hc = 0;
                ModelConfig::attn_group_shard(config_.o_groups, config_.num_attention_heads,
                                              static_cast<int>(header_.rank),
                                              static_cast<int>(header_.world_size),
                                              gs, gc, hs, hc,
                                              RuntimeConfig::global().attn_small_rank);
                col_start = gs * config_.o_lora_rank;
                col_count = gc * config_.o_lora_rank;
            } else {
                ModelConfig::shard_range(static_cast<int>(full_cols),
                                         static_cast<int>(header_.rank),
                                         static_cast<int>(header_.world_size),
                                         col_start, col_count);
            }
            if (col_count != dst.shape[1]) {
                throw std::runtime_error("Overlay column slice width mismatch for: " + name);
            }
            const auto dt = static_cast<TensorDType>(e.dtype);
            size_t elem_bytes = dtype_elem_bytes_for_slice(dt, name);
            uint64_t expected_full_bytes = checked_mul_u64(
                checked_mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(full_cols), "overlay full elems"),
                static_cast<uint64_t>(elem_bytes), "overlay full bytes");
            if (e.data_bytes < expected_full_bytes) {
                throw std::runtime_error("Overlay data_bytes too small for slice: " + name);
            }
            uint64_t sliced_bytes_u64 = checked_mul_u64(
                checked_mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(col_count), "overlay slice elems"),
                static_cast<uint64_t>(elem_bytes), "overlay slice bytes");
            size_t sliced_bytes = static_cast<size_t>(sliced_bytes_u64);
            auto sliced_host = std::make_unique<uint8_t[]>(sliced_bytes);
            for (int64_t r = 0; r < rows; ++r) {
                std::memcpy(sliced_host.get() + static_cast<size_t>(r) * col_count * elem_bytes,
                            src_data + (static_cast<size_t>(r) * full_cols + col_start) * elem_bytes,
                            static_cast<size_t>(col_count) * elem_bytes);
            }

            std::unique_ptr<uint8_t[]> s_host;
            size_t s_bytes = 0;
            if (src_scale && dt == TensorDType::MXFP8_UE8M0) {
                if ((col_start % 32) != 0) {
                    throw std::runtime_error("MXFP8 overlay col_start not divisible by 32 for: " + name);
                }
                uint64_t sb_rows = (static_cast<uint64_t>(rows) + 31ULL) / 32ULL;
                uint64_t sb_full_cols = (static_cast<uint64_t>(full_cols) + 31ULL) / 32ULL;
                uint64_t sb_col_start = static_cast<uint64_t>(col_start) / 32ULL;
                uint64_t sb_col_count = (static_cast<uint64_t>(col_count) + 31ULL) / 32ULL;
                uint64_t exp_scale_bytes = checked_mul_u64(sb_rows, sb_full_cols, "overlay scale full");
                if (e.scale_bytes < exp_scale_bytes) {
                    throw std::runtime_error("Overlay scale_bytes too small for MXFP8 slice: " + name);
                }
                s_bytes = static_cast<size_t>(checked_mul_u64(sb_rows, sb_col_count, "overlay scale slice"));
                s_host = std::make_unique<uint8_t[]>(s_bytes);
                for (uint64_t r = 0; r < sb_rows; ++r) {
                    std::memcpy(s_host.get() + static_cast<size_t>(r * sb_col_count),
                                src_scale + static_cast<size_t>(r * sb_full_cols + sb_col_start),
                                static_cast<size_t>(sb_col_count));
                }
            }

            dst.dtype = dt;
            dst.bpw_x100 = e.bpw_x100;
            dst.flags = e.flags;
            if (cuda_register) {
                write_gpu_or_alloc(dst, sliced_host.get(), sliced_bytes, s_host.get(), s_bytes);
            } else {
                dst.data = sliced_host.get();
                dst.data_bytes = sliced_bytes;
                dst.data_cap_bytes = 0;
                dst.aux = nullptr;
                dst.aux_bytes = 0;
                owned_host_buffers_.push_back(std::move(sliced_host));
                if (s_host && s_bytes > 0) {
                    dst.scale = s_host.get();
                    dst.scale_bytes = s_bytes;
                    dst.scale_cap_bytes = 0;
                    owned_host_buffers_.push_back(std::move(s_host));
                } else {
                    dst.scale = nullptr;
                    dst.scale_bytes = 0;
                    dst.scale_cap_bytes = 0;
                }
            }
        }
        ++applied;
    }

    // Always immediately unmap + POSIX_FADV_DONTNEED + close the .spko file (no page-cache/pinned copy lingers).
    release_overlay();
    ov_guard.active = false;
    SPARK_LOG_INFO("Applied .spko overlay (" << applied << " tensors fused, zero runtime overhead, mmap released)");
}

void WeightStore::load_extra_spkw(const std::string& path, bool cuda_register) {
    int efd = ::open(path.c_str(), O_RDONLY);
    if (efd < 0) {
        throw std::runtime_error("Failed to open auxiliary .spkw file: " + path);
    }
    struct FdGuard {
        int fd;
        ~FdGuard() {
            if (fd >= 0) {
#if defined(POSIX_FADV_DONTNEED)
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(fd);
            }
        }
    } fd_guard{efd};

    struct stat st{};
    if (::fstat(efd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SpkwHeader))) {
        throw std::runtime_error("Invalid auxiliary .spkw file size: " + path);
    }
    const size_t fsz = static_cast<size_t>(st.st_size);
    uint64_t extra_bytes_since_fadvise = 0;
    auto read_exact = [&](uint64_t off, void* dst, size_t n) {
        check_file_range(off, n, fsz, "extra .spkw read");
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(efd, p + done, n - done, static_cast<off_t>(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed on auxiliary .spkw: " + path);
            }
            if (r == 0) throw std::runtime_error("Unexpected EOF on auxiliary .spkw: " + path);
            done += static_cast<size_t>(r);
        }
        extra_bytes_since_fadvise += static_cast<uint64_t>(n);
        if (extra_bytes_since_fadvise >= (64ULL * 1024 * 1024)) {
#if defined(POSIX_FADV_DONTNEED)
            ::posix_fadvise(efd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            extra_bytes_since_fadvise = 0;
        }
    };

    SpkwHeader eh{};
    read_exact(0, &eh, sizeof(eh));
    if (std::memcmp(eh.magic, SPKW_MAGIC, 8) != 0 || eh.version != 1) {
        throw std::runtime_error("Invalid auxiliary .spkw magic/version: " + path);
    }
    if (eh.config_json_len > (64ULL * 1024 * 1024)) {
        throw std::runtime_error("Unreasonable auxiliary .spkw config_json_len: " + path);
    }
    check_file_range(eh.config_json_offset, eh.config_json_len, fsz, "extra config_json");
    uint64_t extra_table_bytes = checked_mul_u64(static_cast<uint64_t>(eh.n_tensors), sizeof(SpkwTensorEntry), "extra table");
    check_file_range(eh.table_offset, extra_table_bytes, fsz, "extra tensor_table");

    std::string cfg_s(static_cast<size_t>(eh.config_json_len), '\0');
    if (eh.config_json_len > 0) {
        read_exact(eh.config_json_offset, cfg_s.data(), cfg_s.size());
    }
    std::vector<SpkwTensorEntry> entries(eh.n_tensors);
    if (eh.n_tensors > 0) {
        read_exact(eh.table_offset, entries.data(), static_cast<size_t>(extra_table_bytes));
    }
    if (eh.reserved != 0u) {
        uint32_t crc = 0u;
        if (!cfg_s.empty()) {
            crc = spk_crc32_update(crc, cfg_s.data(), cfg_s.size());
        }
        if (extra_table_bytes > 0) {
            crc = spk_crc32_update(crc, entries.data(), static_cast<size_t>(extra_table_bytes));
        }
        if (eh.reserved != spk_crc32_nonzero(crc)) {
            throw std::runtime_error("Corrupt auxiliary .spkw header/table CRC32 mismatch in: " + path);
        }
    }

    ModelConfig ec{};
    bool has_ec = false;
    if (!cfg_s.empty()) {
        ec = ModelConfig::from_json_string(cfg_s);
        has_ec = true;
    }

    uint64_t total_slab = 0;
    for (const auto& e : entries) {
        validate_tensor_entry(e, fsz, config_.hidden_size, "auxiliary .spkw");
        if (e.data_bytes > 0) {
            total_slab = checked_add_u64(total_slab, checked_align256(e.data_bytes), "extra slab");
        }
        if (e.scale_bytes > 0) {
            total_slab = checked_add_u64(total_slab, checked_align256(e.scale_bytes), "extra slab");
        }
        if (e.aux_bytes > 0) {
            total_slab = checked_add_u64(total_slab, checked_align256(e.aux_bytes), "extra slab");
        }
    }

    if (has_ec && ec.vision_n_layers > 0) {
        config_.vision_n_layers = ec.vision_n_layers;
        config_.vision_dim = ec.vision_dim;
        config_.vision_n_heads = ec.vision_n_heads;
        config_.vision_inter_dim = ec.vision_inter_dim;
        config_.vision_patch_size = ec.vision_patch_size;
        config_.vision_rope_theta = ec.vision_rope_theta;
        config_.vision_downsample_ratio = ec.vision_downsample_ratio;
        config_.vision_max_n_token = ec.vision_max_n_token;
        config_.vision_min_pixels = ec.vision_min_pixels;
        config_.vision_max_wh_ratio = ec.vision_max_wh_ratio;
        if (ec.image_token_id > 0) config_.image_token_id = ec.image_token_id;
    }

    uint8_t* slab_base = nullptr;
    if (total_slab > 0) {
        if (cuda_register) {
            GpuBuffer gb(static_cast<size_t>(total_slab), false);
            slab_base = gb.as<uint8_t>();
            resident_bytes_ += gb.bytes();
            owned_cuda_buffers_.push_back(std::move(gb));
        } else {
            auto hb = std::make_unique<uint8_t[]>(static_cast<size_t>(total_slab));
            slab_base = hb.get();
            resident_bytes_ += static_cast<size_t>(total_slab);
            owned_host_buffers_.push_back(std::move(hb));
        }
    }

    std::vector<uint8_t> stage;
    uint64_t cursor = 0;
    constexpr size_t CHUNK = 64ULL * 1024 * 1024;
    auto copy_chunk = [&](uint64_t foff, uint64_t nbytes) -> const void* {
        if (nbytes == 0 || foff == 0) return nullptr;
        uint8_t* dst = slab_base + cursor;
        cursor += checked_align256(nbytes);
        if (cuda_register) {
            size_t buf_sz = std::min<size_t>(static_cast<size_t>(nbytes), CHUNK);
            if (stage.size() < buf_sz) stage.resize(buf_sz);
            uint64_t done = 0;
            while (done < nbytes) {
                size_t cur = static_cast<size_t>(std::min<uint64_t>(CHUNK, nbytes - done));
                read_exact(foff + done, stage.data(), cur);
                SPARK_CUDA_CHECK(cudaMemcpy(dst + done, stage.data(), cur, cudaMemcpyHostToDevice));
                done += cur;
            }
        } else {
            uint64_t done = 0;
            while (done < nbytes) {
                size_t cur = static_cast<size_t>(std::min<uint64_t>(CHUNK, nbytes - done));
                read_exact(foff + done, dst + done, cur);
                done += cur;
            }
        }
        return dst;
    };

    for (const auto& e : entries) {
        MappedTensor mt;
        mt.name = std::string(e.name, strnlen(e.name, sizeof(e.name)));
        mt.dtype = static_cast<TensorDType>(e.dtype);
        mt.ndims = static_cast<int>(e.ndims);
        for (int d = 0; d < 4; ++d) mt.shape[d] = e.shape[d];
        mt.bpw_x100 = e.bpw_x100;
        mt.flags = e.flags;
        mt.data = copy_chunk(e.data_offset, e.data_bytes);
        mt.data_bytes = static_cast<size_t>(e.data_bytes);
        mt.scale = copy_chunk(e.scale_offset, e.scale_bytes);
        mt.scale_bytes = static_cast<size_t>(e.scale_bytes);
        mt.aux = copy_chunk(e.aux_offset, e.aux_bytes);
        mt.aux_bytes = static_cast<size_t>(e.aux_bytes);
        if (cuda_register) {
            mt.data_cap_bytes = (mt.data != nullptr && mt.data_bytes > 0)
                                    ? static_cast<size_t>(checked_align256(mt.data_bytes))
                                    : 0;
            mt.scale_cap_bytes = (mt.scale != nullptr && mt.scale_bytes > 0)
                                     ? static_cast<size_t>(checked_align256(mt.scale_bytes))
                                     : 0;
        }
        tensors_[mt.name] = std::move(mt);
    }
    std::cout << "[spark-infer] Loaded auxiliary .spkw (" << eh.n_tensors << " tensors, "
              << (static_cast<double>(total_slab) / (1024.0 * 1024.0)) << " MiB) from " << path << "\n";
}

bool WeightStore::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const MappedTensor& WeightStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing required tensor in .spkw: " + name);
    }
    return it->second;
}

const MappedTensor* WeightStore::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

}  // namespace spark
