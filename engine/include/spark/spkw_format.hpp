#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "spark/config.hpp"
#include "spark/memory.hpp"
#include "spark/spkw_abi.hpp"

namespace spark {

struct MappedTensor {
    std::string name;
    TensorDType dtype = TensorDType::FP32;
    int ndims = 0;
    int64_t shape[4] = {0, 0, 0, 0};
    uint32_t bpw_x100 = 0;
    uint32_t flags = 0;
    const void* data = nullptr;    // Device pointer (single-slab GPU stream) or host mmap pointer
    size_t data_bytes = 0;
    size_t data_cap_bytes = 0;     // Allocated GPU slab capacity for zero-overhead in-place .spko fusion
    const void* scale = nullptr;
    size_t scale_bytes = 0;
    size_t scale_cap_bytes = 0;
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
    // Enforces hard finite kl_divergence <= 0.02 in meta_json unless allow_unverified_kl=true.
    // Overwrites primary GPU slab slices in-place when capacity permits so resident memory does not grow.
    void apply_overlay(const std::string& spko_path,
                       bool cuda_register = true,
                       bool allow_unverified_kl = false);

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

    // Optional overlay backing buffers (either direct mmap or owned GPU/host buffers)
    int overlay_fd_ = -1;
    void* overlay_mapped_ = nullptr;
    size_t overlay_file_size_ = 0;
    std::vector<GpuBuffer> owned_cuda_buffers_;
    std::vector<std::unique_ptr<uint8_t[]>> owned_host_buffers_;

    std::unordered_map<std::string, MappedTensor> tensors_;
};

}  // namespace spark
