#include "spark/spkw_format.hpp"
#include "spkw_internal.hpp"
#include "spark/json_lite.hpp"
#include "spark/log.hpp"
#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace spark {

namespace {

using spkw_detail::check_file_range;
using spkw_detail::checked_mul_u64;
using spkw_detail::validate_tensor_entry;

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

struct OverlayDestMemory {
    size_t& resident_bytes;
    std::vector<GpuBuffer>& owned_cuda;
    std::vector<std::unique_ptr<uint8_t[]>>& owned_host;
};

void validate_spko_kl_guard(const uint8_t* base, const SpkoHeader& oh, bool allow_unverified_kl) {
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
}

SpkoHeader validate_spko_image(const uint8_t* base,
                               size_t overlay_file_size,
                               const std::string& spko_path,
                               int expected_hidden_size,
                               bool allow_unverified_kl) {
    SpkoHeader oh{};
    std::memcpy(&oh, base, sizeof(SpkoHeader));
    if (std::memcmp(oh.magic, SPKO_MAGIC, 8) != 0 || oh.version != 1) {
        throw std::runtime_error("Invalid .spko header in: " + spko_path);
    }
    if (oh.meta_json_len > (64ULL * 1024 * 1024)) {
        throw std::runtime_error("Unreasonable .spko meta_json_len in: " + spko_path);
    }
    if (oh.meta_json_len > 0) {
        check_file_range(oh.meta_json_offset, oh.meta_json_len, overlay_file_size, ".spko meta_json");
    }
    uint64_t table_bytes = checked_mul_u64(static_cast<uint64_t>(oh.n_tensors), sizeof(SpkwTensorEntry), ".spko table");
    check_file_range(oh.table_offset, table_bytes, overlay_file_size, ".spko tensor_table");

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

    validate_spko_kl_guard(base, oh, allow_unverified_kl);

    const auto* entries = reinterpret_cast<const SpkwTensorEntry*>(base + oh.table_offset);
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
        validate_tensor_entry(e, overlay_file_size, expected_hidden_size, ".spko overlay");
    }
    return oh;
}

void write_overlay_gpu_or_alloc(MappedTensor& dst,
                                const void* src_d,
                                size_t d_bytes,
                                const void* src_s,
                                size_t s_bytes,
                                OverlayDestMemory& mem) {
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
        mem.resident_bytes += db.bytes();
        mem.owned_cuda.push_back(std::move(db));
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
            mem.resident_bytes += sb.bytes();
            mem.owned_cuda.push_back(std::move(sb));
        }
    } else {
        dst.scale = nullptr;
        dst.scale_bytes = 0;
        dst.scale_cap_bytes = 0;
    }
}

void fuse_full_overlay_tensor(MappedTensor& dst,
                              const SpkwTensorEntry& e,
                              const std::string& name,
                              const uint8_t* src_data,
                              const uint8_t* src_scale,
                              bool cuda_register,
                              OverlayDestMemory& mem) {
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
        write_overlay_gpu_or_alloc(dst,
                                   src_data,
                                   static_cast<size_t>(e.data_bytes),
                                   src_scale,
                                   src_scale ? static_cast<size_t>(e.scale_bytes) : 0,
                                   mem);
        return;
    }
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
    mem.owned_host.push_back(std::move(hb));
    if (src_scale) {
        auto sb = std::make_unique<uint8_t[]>(static_cast<size_t>(e.scale_bytes));
        std::memcpy(sb.get(), src_scale, static_cast<size_t>(e.scale_bytes));
        dst.scale = sb.get();
        dst.scale_bytes = static_cast<size_t>(e.scale_bytes);
        mem.owned_host.push_back(std::move(sb));
    }
}

void resolve_overlay_col_shard(const std::string& name,
                               int64_t full_cols,
                               const ModelConfig& cfg,
                               const SpkwHeader& hdr,
                               int& col_start,
                               int& col_count) {
    if (name.ends_with(".attn.wo_b.weight") &&
        cfg.o_groups > 0 && cfg.o_lora_rank > 0 &&
        full_cols == static_cast<int64_t>(cfg.o_groups) * cfg.o_lora_rank) {
        int gs = 0, gc = 0, hs = 0, hc = 0;
        ModelConfig::attn_group_shard(cfg.o_groups,
                                      cfg.num_attention_heads,
                                      static_cast<int>(hdr.rank),
                                      static_cast<int>(hdr.world_size),
                                      gs, gc, hs, hc,
                                      RuntimeConfig::global().attn_small_rank);
        col_start = gs * cfg.o_lora_rank;
        col_count = gc * cfg.o_lora_rank;
    } else {
        ModelConfig::shard_range(static_cast<int>(full_cols),
                                 static_cast<int>(hdr.rank),
                                 static_cast<int>(hdr.world_size),
                                 col_start, col_count);
    }
}

void fuse_col_sliced_overlay_tensor(MappedTensor& dst,
                                    const SpkwTensorEntry& e,
                                    const std::string& name,
                                    const uint8_t* src_data,
                                    const uint8_t* src_scale,
                                    const ModelConfig& cfg,
                                    const SpkwHeader& hdr,
                                    bool cuda_register,
                                    OverlayDestMemory& mem) {
    int64_t rows = e.shape[0];
    int64_t full_cols = e.shape[1];
    if (rows <= 0 || full_cols <= 0 || full_cols > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Invalid overlay slice dimensions for: " + name);
    }
    int col_start = 0, col_count = 0;
    resolve_overlay_col_shard(name, full_cols, cfg, hdr, col_start, col_count);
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
    size_t sliced_bytes = static_cast<size_t>(checked_mul_u64(
        checked_mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(col_count), "overlay slice elems"),
        static_cast<uint64_t>(elem_bytes), "overlay slice bytes"));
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
        if (e.scale_bytes < checked_mul_u64(sb_rows, sb_full_cols, "overlay scale full")) {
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
        write_overlay_gpu_or_alloc(dst, sliced_host.get(), sliced_bytes, s_host.get(), s_bytes, mem);
    } else {
        dst.data = sliced_host.get();
        dst.data_bytes = sliced_bytes;
        dst.data_cap_bytes = 0;
        dst.aux = nullptr;
        dst.aux_bytes = 0;
        mem.owned_host.push_back(std::move(sliced_host));
        dst.scale = (s_host && s_bytes > 0) ? s_host.get() : nullptr;
        dst.scale_bytes = (s_host && s_bytes > 0) ? s_bytes : 0;
        dst.scale_cap_bytes = 0;
        if (s_host && s_bytes > 0) mem.owned_host.push_back(std::move(s_host));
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

void WeightStore::apply_overlay(const std::string& spko_path,
                                bool cuda_register,
                                bool allow_unverified_kl) {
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
    SpkoHeader oh = validate_spko_image(base, overlay_file_size_, spko_path, config_.hidden_size, allow_unverified_kl);
    const auto* entries = reinterpret_cast<const SpkwTensorEntry*>(base + oh.table_offset);
    OverlayDestMemory mem{resident_bytes_, owned_cuda_buffers_, owned_host_buffers_};

    // Pre-validate every matching entry read-only BEFORE mutating any resident tensor (strong exception safety).
    for (uint32_t i = 0; i < oh.n_tensors; ++i) {
        const SpkwTensorEntry& e = entries[i];
        std::string name(e.name, strnlen(e.name, sizeof(e.name)));
        auto it = tensors_.find(name);
        if (it == tensors_.end()) continue;
        const MappedTensor& dst = it->second;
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
            continue;
        }
        int64_t rows = e.shape[0], full_cols = e.shape[1];
        if (rows <= 0 || full_cols <= 0 || full_cols > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Invalid overlay slice dimensions for: " + name);
        }
        int col_start = 0, col_count = 0;
        resolve_overlay_col_shard(name, full_cols, config_, header_, col_start, col_count);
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
        if (e.scale_bytes > 0 && dt == TensorDType::MXFP8_UE8M0) {
            if ((col_start % 32) != 0) {
                throw std::runtime_error("MXFP8 overlay col_start not divisible by 32 for: " + name);
            }
            uint64_t sb_rows = (static_cast<uint64_t>(rows) + 31ULL) / 32ULL;
            uint64_t sb_full_cols = (static_cast<uint64_t>(full_cols) + 31ULL) / 32ULL;
            if (e.scale_bytes < checked_mul_u64(sb_rows, sb_full_cols, "overlay scale full")) {
                throw std::runtime_error("Overlay scale_bytes too small for MXFP8 slice: " + name);
            }
        }
    }

    int applied = 0;
    for (uint32_t i = 0; i < oh.n_tensors; ++i) {
        const SpkwTensorEntry& e = entries[i];
        std::string name(e.name, strnlen(e.name, sizeof(e.name)));
        auto it = tensors_.find(name);
        if (it == tensors_.end()) continue;

        MappedTensor& dst = it->second;
        const uint8_t* src_data = base + e.data_offset;
        const uint8_t* src_scale = (e.scale_bytes > 0) ? (base + e.scale_offset) : nullptr;
        bool need_col_slice = (e.ndims == 2 && dst.ndims == 2 &&
                               e.shape[0] == dst.shape[0] && e.shape[1] > dst.shape[1]);
        if (!need_col_slice) {
            fuse_full_overlay_tensor(dst, e, name, src_data, src_scale, cuda_register, mem);
        } else {
            fuse_col_sliced_overlay_tensor(dst, e, name, src_data, src_scale, config_, header_, cuda_register, mem);
        }
        ++applied;
    }

    release_overlay();
    ov_guard.active = false;
    SPARK_LOG_INFO("Applied .spko overlay (" << applied << " tensors fused, zero runtime overhead, mmap released)");
}

}  // namespace spark
