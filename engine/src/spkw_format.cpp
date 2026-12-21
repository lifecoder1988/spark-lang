#include "spark/spkw_format.hpp"
#include "spkw_internal.hpp"
#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace spark {

namespace {

using spkw_detail::check_file_range;
using spkw_detail::checked_add_u64;
using spkw_detail::checked_align256;
using spkw_detail::checked_mul_u64;
using spkw_detail::validate_tensor_entry;

struct PreadStream {
    int fd = -1;
    size_t file_size = 0;
    std::string path;
    bool evict_page_cache = false;
    uint64_t fadvise_threshold = 256ULL * 1024 * 1024;
    uint64_t bytes_since_fadvise = 0;
    const char* err_label = ".spkw";

    void read_exact(uint64_t off, void* dst, size_t n) {
        check_file_range(off, n, file_size, err_label);
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pread failed on ") + err_label + ": " + path +
                                         " (" + std::strerror(errno) + ")");
            }
            if (r == 0) {
                throw std::runtime_error(std::string("Unexpected EOF on ") + err_label + ": " + path);
            }
            done += static_cast<size_t>(r);
        }
        if (evict_page_cache && fd >= 0) {
            bytes_since_fadvise += static_cast<uint64_t>(n);
            if (bytes_since_fadvise >= fadvise_threshold) {
#if defined(POSIX_FADV_DONTNEED)
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                bytes_since_fadvise = 0;
            }
        }
    }
};

void read_and_verify_spkw_metadata(PreadStream& reader,
                                   bool is_primary,
                                   SpkwHeader& out_hdr,
                                   std::string& out_cfg_json,
                                   std::vector<SpkwTensorEntry>& out_entries) {
    reader.read_exact(0, &out_hdr, sizeof(SpkwHeader));
    if (std::memcmp(out_hdr.magic, SPKW_MAGIC, 8) != 0) {
        throw std::runtime_error((is_primary ? "Invalid .spkw magic in: " : "Invalid auxiliary .spkw magic/version: ") +
                                 reader.path);
    }
    if (out_hdr.version != 1) {
        if (is_primary) {
            throw std::runtime_error("Unsupported .spkw version: " + std::to_string(out_hdr.version));
        }
        throw std::runtime_error("Invalid auxiliary .spkw magic/version: " + reader.path);
    }
    if (is_primary && (out_hdr.world_size == 0 || out_hdr.rank >= out_hdr.world_size)) {
        throw std::runtime_error("Invalid .spkw rank/world_size: " +
                                 std::to_string(out_hdr.rank) + "/" + std::to_string(out_hdr.world_size));
    }
    if (out_hdr.config_json_len > (64ULL * 1024 * 1024)) {
        throw std::runtime_error((is_primary ? "Unreasonable .spkw config_json_len in: "
                                             : "Unreasonable auxiliary .spkw config_json_len: ") +
                                 reader.path);
    }
    check_file_range(out_hdr.config_json_offset, out_hdr.config_json_len, reader.file_size, "config_json");
    uint64_t table_bytes = checked_mul_u64(static_cast<uint64_t>(out_hdr.n_tensors),
                                           sizeof(SpkwTensorEntry), "tensor_table");
    check_file_range(out_hdr.table_offset, table_bytes, reader.file_size, "tensor_table");

    out_cfg_json.assign(static_cast<size_t>(out_hdr.config_json_len), '\0');
    if (out_hdr.config_json_len > 0) {
        reader.read_exact(out_hdr.config_json_offset, out_cfg_json.data(), out_cfg_json.size());
    }
    out_entries.resize(out_hdr.n_tensors);
    if (out_hdr.n_tensors > 0) {
        reader.read_exact(out_hdr.table_offset, out_entries.data(), static_cast<size_t>(table_bytes));
    }
    if (out_hdr.reserved != 0u) {
        uint32_t crc = 0u;
        if (!out_cfg_json.empty()) {
            crc = spk_crc32_update(crc, out_cfg_json.data(), out_cfg_json.size());
        }
        if (table_bytes > 0) {
            crc = spk_crc32_update(crc, out_entries.data(), static_cast<size_t>(table_bytes));
        }
        if (out_hdr.reserved != spk_crc32_nonzero(crc)) {
            throw std::runtime_error((is_primary ? "Corrupt .spkw header/table CRC32 mismatch in: "
                                                 : "Corrupt auxiliary .spkw header/table CRC32 mismatch in: ") +
                                     reader.path);
        }
    }
}

struct SliceSpec {
    int kind = 0;  // 0=untouched, 1=2D row-slice, 2=2D col-slice, 3=1D elem-slice
    uint64_t start = 0;
    uint64_t count = 0;
    size_t elem_bytes = 1;
};

struct SpkwShardPolicy {
    bool shard_shared_2x = false;
    bool shard_engram_wkv = false;
    bool shard_attn_3x = false;
    bool mxfp8_head = false;
    int attn_g_start = 0;
    int attn_g_count = 0;
    int attn_h_start = 0;
    int attn_h_count = 0;
    int64_t engram_full_cols = 0;
    int64_t engram_full_in = 0;
};

SpkwShardPolicy build_shard_policy(const SpkwHeader& hdr, const ModelConfig& cfg, bool cuda_register) {
    SpkwShardPolicy pol;
    const auto& rcfg = RuntimeConfig::global();
    pol.shard_shared_2x = (cuda_register &&
                           hdr.parallel_mode == static_cast<uint32_t>(ParallelMode::TP_EP_2X) &&
                           hdr.world_size == 2);
    pol.shard_engram_wkv = (cuda_register && hdr.world_size >= 2 && !rcfg.keep_full_engram_wkv);
    pol.shard_attn_3x = (cuda_register &&
                         hdr.parallel_mode == static_cast<uint32_t>(ParallelMode::EP_3X) &&
                         hdr.world_size >= 2 &&
                         !rcfg.keep_full_attn &&
                         cfg.o_groups >= static_cast<int>(hdr.world_size) &&
                         cfg.num_attention_heads > 0 &&
                         (cfg.num_attention_heads % cfg.o_groups) == 0);
    if (pol.shard_attn_3x) {
        ModelConfig::attn_group_shard(cfg.o_groups, cfg.num_attention_heads,
                                      static_cast<int>(hdr.rank), static_cast<int>(hdr.world_size),
                                      pol.attn_g_start, pol.attn_g_count, pol.attn_h_start, pol.attn_h_count,
                                      rcfg.attn_small_rank);
    }
    pol.engram_full_cols = static_cast<int64_t>(std::max(0, cfg.engram_max_ngram_size - 1)) *
                           static_cast<int64_t>(cfg.engram_n_heads);
    pol.engram_full_in = pol.engram_full_cols * static_cast<int64_t>(cfg.engram_head_dim);
    pol.mxfp8_head = (cuda_register &&
                      hdr.world_size >= 2 &&
                      !rcfg.keep_bf16_head &&
                      (hdr.parallel_mode == static_cast<uint32_t>(ParallelMode::TP_EP_2X) || rcfg.mxfp8_head));
    return pol;
}

SliceSpec classify_tensor_slice(const SpkwTensorEntry& e,
                                const SpkwHeader& hdr,
                                const ModelConfig& cfg,
                                const SpkwShardPolicy& pol) {
    const auto dt = static_cast<TensorDType>(e.dtype);
    const bool is_mxfp8 = (dt == TensorDType::MXFP8_UE8M0);
    const bool is_bf16 = (dt == TensorDType::BF16);
    std::string nm(e.name, strnlen(e.name, sizeof(e.name)));

    if (pol.shard_shared_2x && is_mxfp8 && e.ndims == 2 && (e.shape[0] % 64) == 0 && (e.shape[1] % 64) == 0) {
        if (nm.ends_with("shared_experts.w1.weight") || nm.ends_with("shared_experts.w3.weight")) {
            uint64_t half_r = static_cast<uint64_t>(e.shape[0] / 2);
            return SliceSpec{1, hdr.rank == 1 ? half_r : 0, half_r, 1};
        }
        if (nm.ends_with("shared_experts.w2.weight")) {
            uint64_t half_c = static_cast<uint64_t>(e.shape[1] / 2);
            return SliceSpec{2, hdr.rank == 1 ? half_c : 0, half_c, 1};
        }
    }

    if (pol.shard_engram_wkv && is_mxfp8 && e.ndims == 2 && nm.ends_with("engram.wkv.weight") &&
        pol.engram_full_cols > 0 && e.shape[1] == pol.engram_full_in &&
        (pol.engram_full_cols % static_cast<int64_t>(hdr.world_size)) == 0 &&
        (e.shape[0] % 32) == 0) {
        uint64_t c_cnt = static_cast<uint64_t>(e.shape[1]) / static_cast<uint64_t>(hdr.world_size);
        if ((c_cnt % 32) == 0) {
            return SliceSpec{2, c_cnt * static_cast<uint64_t>(hdr.rank), c_cnt, 1};
        }
    }

    if (pol.shard_attn_3x && pol.attn_g_count > 0 && pol.attn_h_count > 0) {
        if ((is_mxfp8 || is_bf16) && e.ndims == 2) {
            const size_t eb = is_mxfp8 ? 1u : 2u;
            const bool shape_aligned = ((e.shape[0] % 32) == 0 && (e.shape[1] % 32) == 0);
            if (nm.ends_with(".attn.wq_b.weight") &&
                e.shape[0] == static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim) {
                uint64_t r0 = static_cast<uint64_t>(pol.attn_h_start) * static_cast<uint64_t>(cfg.head_dim);
                uint64_t rc = static_cast<uint64_t>(pol.attn_h_count) * static_cast<uint64_t>(cfg.head_dim);
                if (!is_mxfp8 || ((r0 % 32) == 0 && (rc % 32) == 0 && shape_aligned)) {
                    return SliceSpec{1, r0, rc, eb};
                }
            }
            if (nm.ends_with(".attn.wo_a.weight") &&
                e.shape[0] == static_cast<int64_t>(cfg.o_groups) * cfg.o_lora_rank) {
                uint64_t r0 = static_cast<uint64_t>(pol.attn_g_start) * static_cast<uint64_t>(cfg.o_lora_rank);
                uint64_t rc = static_cast<uint64_t>(pol.attn_g_count) * static_cast<uint64_t>(cfg.o_lora_rank);
                if (!is_mxfp8 || ((r0 % 32) == 0 && (rc % 32) == 0 && shape_aligned)) {
                    return SliceSpec{1, r0, rc, eb};
                }
            }
            if (nm.ends_with(".attn.wo_b.weight") &&
                e.shape[1] == static_cast<int64_t>(cfg.o_groups) * cfg.o_lora_rank) {
                uint64_t c0 = static_cast<uint64_t>(pol.attn_g_start) * static_cast<uint64_t>(cfg.o_lora_rank);
                uint64_t cc = static_cast<uint64_t>(pol.attn_g_count) * static_cast<uint64_t>(cfg.o_lora_rank);
                if (!is_mxfp8 || ((c0 % 32) == 0 && (cc % 32) == 0 && shape_aligned)) {
                    return SliceSpec{2, c0, cc, eb};
                }
            }
        } else if (e.ndims == 1 && dt == TensorDType::FP32 &&
                   nm.ends_with(".attn.attn_sink") &&
                   e.shape[0] == cfg.num_attention_heads) {
            return SliceSpec{3, static_cast<uint64_t>(pol.attn_h_start),
                             static_cast<uint64_t>(pol.attn_h_count), sizeof(float)};
        }
    }
    return SliceSpec{};
}

bool is_mxfp8_head_entry(const SpkwTensorEntry& e, const SpkwHeader& hdr, const SpkwShardPolicy& pol) {
    if (!pol.mxfp8_head || e.dtype != static_cast<uint32_t>(TensorDType::BF16) || e.ndims != 2) return false;
    if (e.shape[0] <= 0 || e.shape[1] <= 0 || (e.shape[1] % 32) != 0 || e.data_offset == 0) return false;
    uint64_t expected_bf16 = checked_mul_u64(
        checked_mul_u64(static_cast<uint64_t>(e.shape[0]), static_cast<uint64_t>(e.shape[1]), "head elems"),
        2ULL, "head bf16 bytes");
    if (e.data_bytes < expected_bf16) return false;
    std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
    if (nm == "head.weight") return true;
    return (hdr.parallel_mode == static_cast<uint32_t>(ParallelMode::TP_EP_2X)) &&
           nm.ends_with("markov_head.head.weight");
}

uint64_t compute_entry_gpu_slab_bytes(const SpkwTensorEntry& e,
                                      const SpkwHeader& hdr,
                                      const ModelConfig& cfg,
                                      const SpkwShardPolicy& pol) {
    SliceSpec sp = classify_tensor_slice(e, hdr, cfg, pol);
    const bool head_q = (sp.kind == 0 && is_mxfp8_head_entry(e, hdr, pol));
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
    } else if (head_q) {
        db = checked_mul_u64(static_cast<uint64_t>(e.shape[0]), static_cast<uint64_t>(e.shape[1]), "mxfp8 head db");
        sb = checked_mul_u64((static_cast<uint64_t>(e.shape[0]) + 31ULL) / 32ULL,
                             static_cast<uint64_t>(e.shape[1] / 32), "mxfp8 head sb");
    }

    uint64_t acc = 0;
    if (db > 0 && e.data_offset > 0) acc = checked_add_u64(acc, checked_align256(db), "total_gpu_bytes");
    if (sb > 0 && (e.scale_offset > 0 || head_q)) acc = checked_add_u64(acc, checked_align256(sb), "total_gpu_bytes");
    if (e.aux_bytes > 0 && e.aux_offset > 0) acc = checked_add_u64(acc, checked_align256(e.aux_bytes), "total_gpu_bytes");
    return acc;
}

struct SlabLoader {
    PreadStream& reader;
    bool cuda_register = true;
    const uint8_t* mmap_base = nullptr;
    uint8_t* gpu_slab = nullptr;
    uint64_t total_gpu_bytes = 0;
    uint64_t slab_cursor = 0;
    std::vector<uint8_t> stage_buf;

    uint8_t* alloc(uint64_t bytes) {
        uint64_t aligned = checked_align256(bytes);
        if (aligned > total_gpu_bytes || slab_cursor > total_gpu_bytes - aligned) {
            throw std::runtime_error("WeightStore GPU slab cursor overflow");
        }
        uint8_t* p = gpu_slab + slab_cursor;
        slab_cursor += aligned;
        return p;
    }

    const void* load_span(uint64_t off, uint64_t bytes) {
        if (bytes == 0 || off == 0) return nullptr;
        check_file_range(off, bytes, reader.file_size, "tensor slice");
        if (!cuda_register) return mmap_base + off;
        uint8_t* dst_ptr = alloc(bytes);
        constexpr size_t CHUNK = 64ULL * 1024 * 1024;
        size_t buf_sz = std::min<size_t>(static_cast<size_t>(bytes), CHUNK);
        if (stage_buf.size() < buf_sz) stage_buf.resize(buf_sz);
        uint64_t done = 0;
        while (done < bytes) {
            size_t cur = static_cast<size_t>(std::min<uint64_t>(CHUNK, bytes - done));
            reader.read_exact(off + done, stage_buf.data(), cur);
            SPARK_CUDA_CHECK(cudaMemcpy(dst_ptr + done, stage_buf.data(), cur, cudaMemcpyHostToDevice));
            done += cur;
        }
        return dst_ptr;
    }

    const void* load_col_slice(uint64_t off,
                               uint64_t rows,
                               uint64_t full_cols,
                               uint64_t col_start,
                               uint64_t col_count,
                               size_t elem_bytes) {
        uint64_t full_row_b = full_cols * static_cast<uint64_t>(elem_bytes);
        uint64_t slice_off_b = col_start * static_cast<uint64_t>(elem_bytes);
        uint64_t slice_row_b = col_count * static_cast<uint64_t>(elem_bytes);
        uint64_t slice_bytes = rows * slice_row_b;
        check_file_range(off, rows * full_row_b, reader.file_size, "col_slice tensor");
        uint8_t* dst_ptr = alloc(slice_bytes);
        constexpr uint64_t STRIP_BYTES = 16ULL * 1024 * 1024;
        uint64_t strip_rows = std::max<uint64_t>(1, std::min<uint64_t>(rows, STRIP_BYTES / std::max<uint64_t>(1, full_row_b)));
        std::vector<uint8_t> full_buf(strip_rows * full_row_b);
        std::vector<uint8_t> slice_buf(strip_rows * slice_row_b);
        for (uint64_t r0 = 0; r0 < rows; r0 += strip_rows) {
            uint64_t nr = std::min(strip_rows, rows - r0);
            reader.read_exact(off + r0 * full_row_b, full_buf.data(), nr * full_row_b);
            for (uint64_t r = 0; r < nr; ++r) {
                std::memcpy(slice_buf.data() + r * slice_row_b,
                            full_buf.data() + r * full_row_b + slice_off_b,
                            slice_row_b);
            }
            SPARK_CUDA_CHECK(cudaMemcpy(dst_ptr + r0 * slice_row_b, slice_buf.data(), nr * slice_row_b, cudaMemcpyHostToDevice));
        }
        return dst_ptr;
    }
};

void quantize_bf16_head_to_mxfp8_slab(const SpkwTensorEntry& e, SlabLoader& loader, MappedTensor& t) {
    uint64_t rows = static_cast<uint64_t>(e.shape[0]);
    uint64_t cols = static_cast<uint64_t>(e.shape[1]);
    uint64_t rblk = (rows + 31ULL) / 32ULL;
    uint64_t cblk = cols / 32;
    uint64_t db = rows * cols;
    uint64_t sb = rblk * cblk;
    uint8_t* d_dst = loader.alloc(db);
    uint8_t* s_dst = loader.alloc(sb);
    std::vector<uint8_t> s_host(sb, 255);
    constexpr uint64_t STRIP_BLKS = 32;
    std::vector<uint16_t> bf_strip(STRIP_BLKS * 32 * cols);
    std::vector<uint8_t> q_strip(STRIP_BLKS * 32 * cols);

    for (uint64_t rb0 = 0; rb0 < rblk; rb0 += STRIP_BLKS) {
        uint64_t cur_rb = std::min(STRIP_BLKS, rblk - rb0);
        uint64_t row_off = rb0 * 32;
        uint64_t cur_rows = std::min<uint64_t>(cur_rb * 32, rows - row_off);
        loader.reader.read_exact(e.data_offset + row_off * cols * 2, bf_strip.data(), cur_rows * cols * 2);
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
                    int exp_i = std::max(1, std::min(254, static_cast<int>(std::ceil(std::log2(std::max(raw_sc, 1e-37f)))) + 127));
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
                        __nv_fp8_e4m3 fq(std::max(-448.0f, std::min(448.0f, v * inv_sc)));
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
}

MappedTensor populate_mapped_tensor(const SpkwTensorEntry& e,
                                    const SpkwHeader& hdr,
                                    const ModelConfig& cfg,
                                    const SpkwShardPolicy& pol,
                                    SlabLoader& loader) {
    MappedTensor t;
    t.name = std::string(e.name, strnlen(e.name, sizeof(e.name)));
    t.dtype = static_cast<TensorDType>(e.dtype);
    t.ndims = static_cast<int>(e.ndims);
    for (int d = 0; d < 4; ++d) t.shape[d] = e.shape[d];
    t.bpw_x100 = e.bpw_x100;
    t.flags = e.flags;

    SliceSpec sp = classify_tensor_slice(e, hdr, cfg, pol);
    if (sp.kind == 1) {
        uint64_t full_c = static_cast<uint64_t>(e.shape[1]);
        uint64_t db = sp.count * full_c * static_cast<uint64_t>(sp.elem_bytes);
        uint64_t doff = e.data_offset + sp.start * full_c * static_cast<uint64_t>(sp.elem_bytes);
        t.shape[0] = static_cast<int64_t>(sp.count);
        t.data_bytes = db;
        t.aux_bytes = 0;
        t.data = loader.load_span(doff, db);
        t.aux = nullptr;
        if (t.dtype == TensorDType::MXFP8_UE8M0) {
            uint64_t sb = (sp.count / 32) * (full_c / 32);
            uint64_t soff = e.scale_offset + (sp.start / 32) * (full_c / 32);
            t.scale_bytes = sb;
            t.scale = loader.load_span(soff, sb);
        } else {
            t.scale_bytes = 0;
            t.scale = nullptr;
        }
    } else if (sp.kind == 2) {
        uint64_t full_r = static_cast<uint64_t>(e.shape[0]);
        uint64_t full_c = static_cast<uint64_t>(e.shape[1]);
        t.shape[1] = static_cast<int64_t>(sp.count);
        t.data_bytes = full_r * sp.count * static_cast<uint64_t>(sp.elem_bytes);
        t.aux_bytes = 0;
        t.data = loader.load_col_slice(e.data_offset, full_r, full_c, sp.start, sp.count, sp.elem_bytes);
        t.aux = nullptr;
        if (t.dtype == TensorDType::MXFP8_UE8M0) {
            t.scale_bytes = (full_r / 32) * (sp.count / 32);
            t.scale = loader.load_col_slice(e.scale_offset, full_r / 32, full_c / 32, sp.start / 32, sp.count / 32, 1);
        } else {
            t.scale_bytes = 0;
            t.scale = nullptr;
        }
    } else if (sp.kind == 3) {
        uint64_t db = sp.count * static_cast<uint64_t>(sp.elem_bytes);
        uint64_t doff = e.data_offset + sp.start * static_cast<uint64_t>(sp.elem_bytes);
        t.shape[0] = static_cast<int64_t>(sp.count);
        t.data_bytes = db;
        t.scale_bytes = 0;
        t.aux_bytes = 0;
        t.data = loader.load_span(doff, db);
        t.scale = nullptr;
        t.aux = nullptr;
    } else if (is_mxfp8_head_entry(e, hdr, pol)) {
        quantize_bf16_head_to_mxfp8_slab(e, loader, t);
    } else {
        t.data_bytes = e.data_bytes;
        t.scale_bytes = e.scale_bytes;
        t.aux_bytes = e.aux_bytes;
        t.data = loader.load_span(e.data_offset, e.data_bytes);
        t.scale = loader.load_span(e.scale_offset, e.scale_bytes);
        t.aux = loader.load_span(e.aux_offset, e.aux_bytes);
    }

    if (loader.cuda_register) {
        t.data_cap_bytes = (t.data != nullptr && t.data_bytes > 0)
                               ? static_cast<size_t>(checked_align256(t.data_bytes))
                               : 0;
        t.scale_cap_bytes = (t.scale != nullptr && t.scale_bytes > 0)
                                ? static_cast<size_t>(checked_align256(t.scale_bytes))
                                : 0;
    }
    return t;
}

void merge_extra_vision_config(ModelConfig& dst, const ModelConfig& ec) {
    if (ec.vision_n_layers <= 0) return;
    dst.vision_n_layers = ec.vision_n_layers;
    dst.vision_dim = ec.vision_dim;
    dst.vision_n_heads = ec.vision_n_heads;
    dst.vision_inter_dim = ec.vision_inter_dim;
    dst.vision_patch_size = ec.vision_patch_size;
    dst.vision_rope_theta = ec.vision_rope_theta;
    dst.vision_downsample_ratio = ec.vision_downsample_ratio;
    dst.vision_max_n_token = ec.vision_max_n_token;
    dst.vision_min_pixels = ec.vision_min_pixels;
    dst.vision_max_wh_ratio = ec.vision_max_wh_ratio;
    if (ec.image_token_id > 0) dst.image_token_id = ec.image_token_id;
}

const void* copy_extra_slab_chunk(PreadStream& reader,
                                  uint8_t* slab_base,
                                  uint64_t& cursor,
                                  std::vector<uint8_t>& stage,
                                  bool cuda_register,
                                  uint64_t foff,
                                  uint64_t nbytes) {
    if (nbytes == 0 || foff == 0) return nullptr;
    constexpr size_t CHUNK = 64ULL * 1024 * 1024;
    uint8_t* dst = slab_base + cursor;
    cursor += checked_align256(nbytes);
    if (cuda_register) {
        size_t buf_sz = std::min<size_t>(static_cast<size_t>(nbytes), CHUNK);
        if (stage.size() < buf_sz) stage.resize(buf_sz);
        for (uint64_t done = 0; done < nbytes;) {
            size_t cur = static_cast<size_t>(std::min<uint64_t>(CHUNK, nbytes - done));
            reader.read_exact(foff + done, stage.data(), cur);
            SPARK_CUDA_CHECK(cudaMemcpy(dst + done, stage.data(), cur, cudaMemcpyHostToDevice));
            done += cur;
        }
    } else {
        for (uint64_t done = 0; done < nbytes;) {
            size_t cur = static_cast<size_t>(std::min<uint64_t>(CHUNK, nbytes - done));
            reader.read_exact(foff + done, dst + done, cur);
            done += cur;
        }
    }
    return dst;
}

}  // namespace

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

    PreadStream reader{fd_, file_size_, path, cuda_register, 256ULL * 1024 * 1024, 0, ".spkw"};
    std::string cfg_json;
    std::vector<SpkwTensorEntry> entries;
    read_and_verify_spkw_metadata(reader, true, header_, cfg_json, entries);
    config_ = ModelConfig::from_json_string(cfg_json);

    for (uint32_t i = 0; i < header_.n_tensors; ++i) {
        validate_tensor_entry(entries[i], file_size_, config_.hidden_size, ".spkw");
    }
    tensors_.reserve(header_.n_tensors);

    SpkwShardPolicy pol = build_shard_policy(header_, config_, cuda_register);
    uint8_t* gpu_slab = nullptr;
    uint64_t total_gpu_bytes = 0;
    if (cuda_register) {
        for (uint32_t i = 0; i < header_.n_tensors; ++i) {
            total_gpu_bytes = checked_add_u64(
                total_gpu_bytes,
                compute_entry_gpu_slab_bytes(entries[i], header_, config_, pol),
                "total_gpu_bytes");
        }
        if (total_gpu_bytes > 0) {
            GpuBuffer slab;
            slab.allocate(static_cast<size_t>(total_gpu_bytes), false);
            gpu_slab = slab.as<uint8_t>();
            resident_bytes_ += slab.bytes();
            owned_cuda_buffers_.push_back(std::move(slab));
        }
    }

    SlabLoader loader{reader, cuda_register, static_cast<const uint8_t*>(mapped_), gpu_slab, total_gpu_bytes, 0, {}};
    for (uint32_t i = 0; i < header_.n_tensors; ++i) {
        MappedTensor t = populate_mapped_tensor(entries[i], header_, config_, pol, loader);
        tensors_.emplace(t.name, std::move(t));
    }
    if (cuda_register && fd_ >= 0) {
#if defined(POSIX_FADV_DONTNEED)
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd_);
        fd_ = -1;
    }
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

    PreadStream reader{efd, fsz, path, true, 64ULL * 1024 * 1024, 0, "auxiliary .spkw"};
    SpkwHeader eh{};
    std::string cfg_s;
    std::vector<SpkwTensorEntry> entries;
    read_and_verify_spkw_metadata(reader, false, eh, cfg_s, entries);

    uint64_t total_slab = 0;
    for (const auto& e : entries) {
        validate_tensor_entry(e, fsz, config_.hidden_size, "auxiliary .spkw");
        if (e.data_bytes > 0) total_slab = checked_add_u64(total_slab, checked_align256(e.data_bytes), "extra slab");
        if (e.scale_bytes > 0) total_slab = checked_add_u64(total_slab, checked_align256(e.scale_bytes), "extra slab");
        if (e.aux_bytes > 0) total_slab = checked_add_u64(total_slab, checked_align256(e.aux_bytes), "extra slab");
    }

    if (!cfg_s.empty()) {
        merge_extra_vision_config(config_, ModelConfig::from_json_string(cfg_s));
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
    for (const auto& e : entries) {
        MappedTensor mt;
        mt.name = std::string(e.name, strnlen(e.name, sizeof(e.name)));
        mt.dtype = static_cast<TensorDType>(e.dtype);
        mt.ndims = static_cast<int>(e.ndims);
        for (int d = 0; d < 4; ++d) mt.shape[d] = e.shape[d];
        mt.bpw_x100 = e.bpw_x100;
        mt.flags = e.flags;
        mt.data = copy_extra_slab_chunk(reader, slab_base, cursor, stage, cuda_register, e.data_offset, e.data_bytes);
        mt.data_bytes = static_cast<size_t>(e.data_bytes);
        mt.scale = copy_extra_slab_chunk(reader, slab_base, cursor, stage, cuda_register, e.scale_offset, e.scale_bytes);
        mt.scale_bytes = static_cast<size_t>(e.scale_bytes);
        mt.aux = copy_extra_slab_chunk(reader, slab_base, cursor, stage, cuda_register, e.aux_offset, e.aux_bytes);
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
