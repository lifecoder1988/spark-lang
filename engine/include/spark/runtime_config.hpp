#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "spark/log.hpp"

namespace spark {

// Centralized, validated runtime configuration for all SPARK_* environment variables.
// Eliminates scattered std::getenv() calls and provides cluster_consistency_hash() so
// multi-rank deployments fail fast if nodes diverge on numerically/collectively relevant knobs.
struct RuntimeConfig {
    // Logging
    LogLevel log_level = LogLevel::INFO;

    // Weight loading (.spkw)
    bool keep_full_engram_wkv = false;   // SPARK_KEEP_FULL_ENGRAM_WKV
    bool keep_full_attn = false;         // SPARK_KEEP_FULL_ATTN
    int attn_small_rank = -1;            // SPARK_ATTN_SMALL_RANK (-1 = default last rank)
    bool keep_bf16_head = false;         // SPARK_KEEP_BF16_HEAD
    bool mxfp8_head = false;             // SPARK_MXFP8_HEAD (opt-in MXFP8 head on EP_3X)

    // Execution, caching & speculative decoding
    bool disable_decode_graph = false;   // SPARK_DISABLE_DECODE_GRAPH
    bool disable_pdl = false;            // SPARK_DISABLE_PDL
    bool disable_radix_cache = false;    // SPARK_DISABLE_RADIX_CACHE
    size_t radix_cache_mb = 2048;        // SPARK_RADIX_CACHE_MB
    size_t engram_cache_mb = 512;        // SPARK_ENGRAM_CACHE_MB
    bool allow_synthetic_engram = false; // SPARK_ALLOW_SYNTHETIC_ENGRAM
    int max_seq_len = 0;                 // SPARK_MAX_SEQ_LEN (0 = model default, else [128, 1048576])
    int prefill_chunk = 4096;            // SPARK_PREFILL_CHUNK [64, 32768]
    bool prefill_chunk_explicit = false; // True when SPARK_PREFILL_CHUNK was explicitly set in env
    bool disable_pyramid_prefill = false; // SPARK_DISABLE_PYRAMID_PREFILL
    bool fp4_tc_prefill = false;          // SPARK_FP4_TC_PREFILL (opt-in native mxf4.m16n8k64 MoE prefill)
    float expert_topp = 1.0f;            // SPARK_EXPERT_TOPP (0.0, 1.0]
    int exl3_tc_prefill_min_m = 192;     // SPARK_EXL3_TC_PREFILL_MIN_M
    int exl3_dequant_min_m = 4096;       // SPARK_EXL3_DEQUANT_MIN_M
    bool optimal_stop = false;           // SPARK_OPTIMAL_STOP
    bool copy_drafter = false;           // SPARK_COPY_DRAFTER
    bool suffix_decoding = false;        // SPARK_SUFFIX_DECODING
    bool tree_dspark = false;            // SPARK_TREE_DSPARK
    int batch_max_draft = -1;            // SPARK_BATCH_MAX_DRAFT (-1 = adaptive)

    // Multi-rank collectives & RDMA
    bool rdma_fp32 = false;              // SPARK_RDMA_FP32
    size_t rdma_dual_kb = 32;            // SPARK_RDMA_DUAL_KB (>= 4)
    bool rdma_async_doorbell = true;     // SPARK_RDMA_ASYNC_DOORBELL
    int ctrl_timeout_sec = 30;           // SPARK_CTRL_TIMEOUT_SEC [0, 86400] (0 = infinite)

    // HTTP/SSE OpenAI server (rank 0)
    int max_batch = 4;                   // SPARK_MAX_BATCH [1, 16]
    int max_conns = 160;                 // SPARK_MAX_CONNS [4, 4096] (>= max_queue + probe headroom)
    size_t max_queue = 128;              // SPARK_MAX_QUEUE [4, 4096]
    std::string api_key;                 // SPARK_API_KEY (masked in summary)

    // Profiling & benchmarking
    bool profile = false;                // SPARK_PROFILE
    bool profile_prefill = false;        // SPARK_PROFILE_PREFILL
    bool skip_single_bench = false;      // SPARK_SKIP_SINGLE_BENCH
    bool conf_sweep = false;             // SPARK_CONF_SWEEP
    bool topp_sweep = false;             // SPARK_TOPP_SWEEP
    bool prefill_bench = false;          // SPARK_PREFILL_BENCH
    int prefill_max_len = 8192;          // SPARK_PREFILL_MAX_LEN
    bool batch_extra = false;            // SPARK_BATCH_EXTRA

    // Parse & validate all SPARK_* environment variables. Throws std::invalid_argument on invalid values.
    static RuntimeConfig from_env();

    // Process-wide validated configuration singleton (lazy-loaded from env; overridable in tests).
    // Returns a thread-safe value copy so concurrent set_global()/reload_from_env() never causes UAF.
    static RuntimeConfig global();
    static void set_global(RuntimeConfig cfg);
    static void reload_from_env();
    // Lock-free fast-path accessors for hot CUDA kernel/RDMA/model launchers (updated atomically on set_global).
    static bool pdl_enabled_fast();
    static size_t rdma_dual_kb_fast();
    static bool fp4_tc_prefill_fast();
    static bool disable_pyramid_prefill_fast();
    static bool prefill_chunk_explicit_fast();
    static int exl3_tc_prefill_min_m_fast();
    static int exl3_dequant_min_m_fast();
    static bool optimal_stop_fast();
    static bool copy_drafter_fast();
    static bool suffix_decoding_fast();
    static int batch_max_draft_fast();

    // Deterministic FNV-1a 64-bit fingerprint over all collective/numerical fields that must match across ranks.
    uint64_t cluster_consistency_hash() const;

    // Human-readable startup summary (secrets such as api_key are never printed).
    std::string summary() const;
};

}  // namespace spark
