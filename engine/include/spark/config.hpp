#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace spark {

enum class ParallelMode : uint32_t {
    SINGLE    = 0,  // world_size == 1 (unit tests / small models)
    TP_EP_2X  = 1,  // 2x DGX Spark: TP=2 attention/embed/head + EP=2 routed MoE (EXL3/QTIP ~2.85 bpw)
    EP_3X     = 2,  // 3x DGX Spark: Replicated attention + EP=3 routed MoE + sharded embed/head/shared (Native MXFP4)
};

struct ModelConfig {
    // Defaults match official deepseek-ai/DeepSeek-V4.1-Flash-1214 config.json
    int vocab_size = 129280;
    int hidden_size = 5120;
    int moe_intermediate_size = 2304;
    int num_hidden_layers = 40;
    int num_attention_heads = 64;
    int num_key_value_heads = 1;
    int head_dim = 512;
    int qk_rope_head_dim = 64;
    int q_lora_rank = 1280;
    int o_lora_rank = 1024;
    int o_groups = 8;

    float swiglu_limit = 10.0f;
    float rms_norm_eps = 1e-20f;

    int max_position_embeddings = 1048576;
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 16.0f;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;
    int original_max_position_embeddings = 65536;

    int n_routed_experts = 384;
    int n_shared_experts = 1;
    int num_experts_per_tok = 6;
    float routed_scaling_factor = 1.5f;
    bool norm_topk_prob = true;
    std::string scoring_func = "sqrtsoftplus";

    int sliding_window = 128;
    std::vector<int> compress_ratios = {
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0
    };
    std::vector<int> kv_source_layer_ids = {2, 8, 14, 20};
    std::vector<int> index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    int index_n_heads = 32;
    int index_head_dim = 128;
    int index_topk = 512;
    int candidate_source_layer_id = 20;
    int candidate_topk_blocks = 2048;
    int candidate_block_size = 8;

    // Hyper-Connections (Single-Pass mHC)
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // Engram conditional memory (NVMe mmap)
    std::vector<int> engram_layer_ids = {1, 14};
    std::vector<int64_t> engram_num_embeddings = {384006168LL, 384016682LL};
    int engram_max_ngram_size = 4;
    int64_t engram_vocab_size = 16000000LL;
    int engram_n_heads = 8;
    int engram_head_dim = 256;
    int engram_pad_token_id = 2;
    int engram_compressed_vocab_size = 99092;

    // DSpark speculative decoding (3 MTP blocks)
    int num_nextn_predict_layers = 3;
    int dspark_block_size = 5;
    int dspark_noise_token_id = 128799;
    std::vector<int> dspark_target_layer_ids = {37, 38, 39};
    int dspark_markov_rank = 256;
    int dspark_n_routed_experts = 128;
    int dspark_num_experts_per_tok = 3;

    // Special token IDs
    int bos_token_id = 0;
    int eos_token_id = 1;
    int pad_token_id = 2;
    int image_token_id = 129264;

    // 32-Layer Vision Encoder + 3x3 Aligner (DeepSeek-V4.1-Flash-1214 VL)
    int vision_n_layers = 0;
    int vision_dim = 1024;
    int vision_n_heads = 16;
    int vision_inter_dim = 2816;
    int vision_patch_size = 14;
    float vision_rope_theta = 10000.0f;
    int vision_downsample_ratio = 3;
    int vision_max_n_token = 1024;
    int vision_min_pixels = 295936;  // 544 * 544
    float vision_max_wh_ratio = 0.0f;

    // Runtime sizing (compressed KV starts at 32K slots and grows dynamically up to 1M)
    int runtime_max_seq_len = 1048576;
    int runtime_max_batch = 4;

    bool is_kv_source(int layer_id) const;
    bool is_index_source(int layer_id) const;
    int engram_index_for_layer(int layer_id) const;
    int compress_ratio(int layer_id) const;

    // Balanced sharding helpers that work cleanly for world_size = 1, 2, 3, ...
    static void shard_range(int total, int rank, int world_size, int& start, int& count) {
        if (world_size <= 0 || rank < 0 || rank >= world_size) {
            start = 0;
            count = 0;
            return;
        }
        int base = total / world_size;
        int rem  = total % world_size;
        start = rank * base + (rank < rem ? rank : rem);
        count = base + (rank < rem ? 1 : 0);
    }

    // Group-aligned attention sharding for TP=2 (4/4 groups = 32/32 heads) and
    // uneven TP=3 (3/3/2 groups = 24/24/16 heads) with exact 32-element MXFP8 alignment.
    // Optional small_rank (in [0, world_size)) places the smaller group shard on a specific rank
    // (e.g. a busier node running background services) so all ranks finish Attention simultaneously.
    static void attn_group_shard(int total_groups, int total_heads, int rank, int world_size,
                                 int& g_start, int& g_count, int& h_start, int& h_count,
                                 int small_rank = -1) {
        if (world_size <= 0 || rank < 0 || rank >= world_size || total_groups <= 0 ||
            total_heads <= 0 || (total_heads % total_groups) != 0) {
            g_start = 0;
            g_count = 0;
            h_start = 0;
            h_count = 0;
            return;
        }
        const int base = total_groups / world_size;
        const int rem  = total_groups % world_size;
        if (rem > 0 && rem == world_size - 1 && small_rank >= 0 && small_rank < world_size) {
            // Exactly one rank gets `base` groups (small_rank) and all other ranks get `base + 1`.
            int off = 0;
            for (int r = 0; r < rank; ++r) off += (r == small_rank) ? base : (base + 1);
            g_start = off;
            g_count = (rank == small_rank) ? base : (base + 1);
        } else {
            shard_range(total_groups, rank, world_size, g_start, g_count);
        }
        int heads_per_group = total_heads / total_groups;
        h_start = g_start * heads_per_group;
        h_count = g_count * heads_per_group;
    }

    static ModelConfig from_json_string(const std::string& json);
    static ModelConfig from_json_file(const std::string& path);
    std::string to_json_string() const;
};

struct TopologyConfig {
    int rank = 0;
    int world_size = 1;
    ParallelMode parallel_mode = ParallelMode::SINGLE;
    std::string transport = "auto";  // "rdma" | "tcp" | "auto"
    std::vector<std::string> peer_addrs;  // e.g. ["10.0.0.1:29500", "10.0.0.2:29500"]
    std::vector<std::string> rdma_devs;   // e.g. ["rocep1s0f0", "roceP2p1s0f0"]
    int base_port = 29500;
};

}  // namespace spark
