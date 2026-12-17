#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "spark/config.hpp"
#include "spark/memory.hpp"

namespace spark {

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

struct MappedTensor {
    std::string name;
    TensorDType dtype = TensorDType::FP32;
    int ndims = 0;
    int64_t shape[4] = {0, 0, 0, 0};
    uint32_t bpw_x100 = 0;
    uint32_t flags = 0;
    const void* data = nullptr;    // Device pointer (single-slab GPU stream) or host mmap pointer
    size_t data_bytes = 0;
    const void* scale = nullptr;
    size_t scale_bytes = 0;
    const void* aux = nullptr;
    size_t aux_bytes = 0;
};

// Streaming single-slab GPU / zero-copy host mmap loader for .spkw v1 with optional .spko v1 overlay fusion.
// On NVIDIA GB10 unified memory (cuda_register=true), streams directly from NVMe into ONE contiguous GPU slab
// while evicting Linux page cache via POSIX_FADV_DONTNEED so weights are never double-buffered!
class WeightStore {
public:
    WeightStore() = default;
    ~WeightStore();

    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;

    // Load .spkw v1 weights directly into GPU slab (cuda_register=true) or host read-only mmap (false).
    void load_spkw(const std::string& path, bool cuda_register = true);

    // Load an auxiliary .spkw v1 file (e.g. standalone vision.spkw sidecar) and merge its tensors
    // and vision_config fields into this WeightStore without touching the primary weight slab.
    void load_extra_spkw(const std::string& path, bool cuda_register = true);

    // Apply a .spko abliteration overlay in-place in tensor map (zero runtime overhead!).
    // When parallel_mode == TP_EP_2X, full-width wo_b overlays are automatically column-sliced for this rank.
    void apply_overlay(const std::string& spko_path, bool cuda_register = true);

    const ModelConfig& config() const { return config_; }
    uint32_t world_size() const { return header_.world_size; }
    uint32_t rank() const { return header_.rank; }
    ParallelMode parallel_mode() const { return static_cast<ParallelMode>(header_.parallel_mode); }

    bool has(const std::string& name) const;
    const MappedTensor& get(const std::string& name) const;
    const MappedTensor* find(const std::string& name) const;
    size_t num_tensors() const { return tensors_.size(); }
    size_t total_mapped_bytes() const { return resident_bytes_ ? resident_bytes_ : file_size_; }

private:
    void release_overlay();
    void release_all();

    SpkwHeader header_{};
    ModelConfig config_{};
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t file_size_ = 0;
    size_t resident_bytes_ = 0;
    bool cuda_registered_ = false;

    // Optional overlay backing buffers (either direct mmap or owned GPU/host buffers)
    int overlay_fd_ = -1;
    void* overlay_mapped_ = nullptr;
    size_t overlay_file_size_ = 0;
    bool overlay_cuda_registered_ = false;
    std::vector<GpuBuffer> owned_cuda_buffers_;
    std::vector<std::unique_ptr<uint8_t[]>> owned_host_buffers_;

    std::unordered_map<std::string, MappedTensor> tensors_;
};

}  // namespace spark
