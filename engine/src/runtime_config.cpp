#include "spark/runtime_config.hpp"
#include "spark/comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace spark {

namespace {

bool parse_bool_env(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def;
    std::string s(v);
    if (s == "1" || s == "true" || s == "TRUE" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "FALSE" || s == "no" || s == "off") return false;
    throw std::invalid_argument(std::string("Invalid boolean for ") + name + ": '" + s + "'");
}

long parse_long_env(const char* name, long def, long min_v, long max_v) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def;
    char* ep = nullptr;
    long parsed = std::strtol(v, &ep, 10);
    if (ep == v || *ep != '\0') {
        throw std::invalid_argument(std::string("Invalid integer for ") + name + ": '" + v + "'");
    }
    if (parsed < min_v || parsed > max_v) {
        throw std::invalid_argument(std::string("Out-of-range value for ") + name + ": " +
                                    std::to_string(parsed) + " (expected [" +
                                    std::to_string(min_v) + ", " + std::to_string(max_v) + "])");
    }
    return parsed;
}

float parse_float_env(const char* name, float def, float min_v, float max_v, bool min_exclusive = false) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def;
    char* ep = nullptr;
    float parsed = std::strtof(v, &ep);
    if (ep == v || *ep != '\0' || !std::isfinite(parsed)) {
        throw std::invalid_argument(std::string("Invalid float for ") + name + ": '" + v + "'");
    }
    if ((min_exclusive ? (parsed <= min_v) : (parsed < min_v)) || parsed > max_v) {
        throw std::invalid_argument(std::string("Out-of-range float for ") + name + ": " + v);
    }
    return parsed;
}

inline void fnv1a_mix(uint64_t& h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
}

template <typename T>
inline void fnv1a_val(uint64_t& h, T v) {
    fnv1a_mix(h, &v, sizeof(T));
}

struct GlobalRuntimeConfigState {
    std::mutex mu;
    bool initialized = false;
    RuntimeConfig cfg;
};

GlobalRuntimeConfigState& global_state() {
    static GlobalRuntimeConfigState st;
    return st;
}

}  // namespace

RuntimeConfig RuntimeConfig::from_env() {
    RuntimeConfig c;
    if (const char* ll = std::getenv("SPARK_LOG_LEVEL"); ll && ll[0] != '\0') {
        c.log_level = parse_log_level(ll);
    }

    c.keep_full_engram_wkv   = parse_bool_env("SPARK_KEEP_FULL_ENGRAM_WKV", false);
    c.keep_bf16_head         = parse_bool_env("SPARK_KEEP_BF16_HEAD", false);
    c.disable_decode_graph   = parse_bool_env("SPARK_DISABLE_DECODE_GRAPH", false);
    c.disable_radix_cache    = parse_bool_env("SPARK_DISABLE_RADIX_CACHE", false);
    c.radix_cache_mb         = static_cast<size_t>(parse_long_env("SPARK_RADIX_CACHE_MB", 2048, 0, 32768));
    c.engram_cache_mb        = static_cast<size_t>(parse_long_env("SPARK_ENGRAM_CACHE_MB", 512, 1, 16384));
    c.allow_synthetic_engram = parse_bool_env("SPARK_ALLOW_SYNTHETIC_ENGRAM", false);
    c.prefill_chunk          = static_cast<int>(parse_long_env("SPARK_PREFILL_CHUNK", 4096, 64, 4096));
    c.expert_topp            = parse_float_env("SPARK_EXPERT_TOPP", 1.0f, 0.0f, 1.0f, true);
    c.exl3_tc_prefill_min_m  = static_cast<int>(parse_long_env("SPARK_EXL3_TC_PREFILL_MIN_M", 192, 1, 65536));
    c.exl3_dequant_min_m     = static_cast<int>(parse_long_env("SPARK_EXL3_DEQUANT_MIN_M", 4096, 1, 1000000));
    c.optimal_stop           = parse_bool_env("SPARK_OPTIMAL_STOP", false);
    c.copy_drafter           = parse_bool_env("SPARK_COPY_DRAFTER", false);
    c.batch_max_draft        = static_cast<int>(parse_long_env("SPARK_BATCH_MAX_DRAFT", -1, -1, 16));

    c.rdma_fp32              = parse_bool_env("SPARK_RDMA_FP32", false);
    c.rdma_dual_kb           = static_cast<size_t>(parse_long_env("SPARK_RDMA_DUAL_KB", 32, 4, 8192));

    c.max_batch              = static_cast<int>(parse_long_env("SPARK_MAX_BATCH", 4, 1, 16));
    c.max_conns              = static_cast<int>(parse_long_env("SPARK_MAX_CONNS", 64, 4, 1024));
    c.max_queue              = static_cast<size_t>(parse_long_env("SPARK_MAX_QUEUE", 128, 4, 4096));
    if (const char* key = std::getenv("SPARK_API_KEY"); key != nullptr) {
        c.api_key = key;
    }

    c.profile                = parse_bool_env("SPARK_PROFILE", false);
    c.profile_prefill        = parse_bool_env("SPARK_PROFILE_PREFILL", false);
    c.skip_single_bench      = parse_bool_env("SPARK_SKIP_SINGLE_BENCH", false);
    c.conf_sweep             = parse_bool_env("SPARK_CONF_SWEEP", false);
    c.topp_sweep             = parse_bool_env("SPARK_TOPP_SWEEP", false);
    c.prefill_bench          = parse_bool_env("SPARK_PREFILL_BENCH", false);
    c.prefill_max_len        = static_cast<int>(parse_long_env("SPARK_PREFILL_MAX_LEN", 8192, 32, 262144));
    c.batch_extra            = parse_bool_env("SPARK_BATCH_EXTRA", false);
    return c;
}

const RuntimeConfig& RuntimeConfig::global() {
    auto& st = global_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.initialized) {
        st.cfg = RuntimeConfig::from_env();
        set_log_level(st.cfg.log_level);
        st.initialized = true;
    }
    return st.cfg;
}

void RuntimeConfig::set_global(RuntimeConfig cfg) {
    auto& st = global_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.cfg = std::move(cfg);
    set_log_level(st.cfg.log_level);
    st.initialized = true;
}

void RuntimeConfig::reload_from_env() {
    set_global(RuntimeConfig::from_env());
}

uint64_t RuntimeConfig::cluster_consistency_hash() const {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_val(h, static_cast<uint8_t>(keep_full_engram_wkv));
    fnv1a_val(h, static_cast<uint8_t>(keep_bf16_head));
    fnv1a_val(h, static_cast<uint8_t>(disable_decode_graph));
    fnv1a_val(h, static_cast<uint8_t>(disable_radix_cache));
    fnv1a_val(h, static_cast<uint8_t>(allow_synthetic_engram));
    fnv1a_val(h, static_cast<int32_t>(prefill_chunk));
    uint32_t topp_bits = 0;
    std::memcpy(&topp_bits, &expert_topp, sizeof(uint32_t));
    fnv1a_val(h, topp_bits);
    fnv1a_val(h, static_cast<int32_t>(exl3_tc_prefill_min_m));
    fnv1a_val(h, static_cast<int32_t>(exl3_dequant_min_m));
    fnv1a_val(h, static_cast<uint8_t>(optimal_stop));
    fnv1a_val(h, static_cast<uint8_t>(copy_drafter));
    fnv1a_val(h, static_cast<int32_t>(batch_max_draft));
    fnv1a_val(h, static_cast<uint8_t>(rdma_fp32));
    fnv1a_val(h, static_cast<uint64_t>(rdma_dual_kb));
    return h;
}

std::string RuntimeConfig::summary() const {
    std::ostringstream oss;
    oss << "RuntimeConfig{decode_graph=" << (!disable_decode_graph ? "on" : "off")
        << ", radix_cache=" << (!disable_radix_cache ? std::to_string(radix_cache_mb) + "MiB" : "off")
        << ", engram_cache=" << engram_cache_mb << "MiB"
        << ", prefill_chunk=" << prefill_chunk
        << ", expert_topp=" << expert_topp
        << ", rdma=" << (rdma_fp32 ? "fp32" : "bf16") << "(dual>=" << rdma_dual_kb << "KiB)"
        << ", max_batch=" << max_batch
        << ", max_conns=" << max_conns
        << ", max_queue=" << max_queue
        << ", auth=" << (api_key.empty() ? "off" : "bearer")
        << ", hash=0x" << std::hex << std::setw(16) << std::setfill('0') << cluster_consistency_hash()
        << "}";
    return oss.str();
}

void RuntimeConfig::verify_cluster_consistency(Communicator& comm, const RuntimeConfig& cfg) {
    if (comm.world_size() <= 1) return;
    const uint64_t my_hash = cfg.cluster_consistency_hash();
    std::vector<uint64_t> all_hashes(static_cast<size_t>(comm.world_size()), 0);
    comm.all_gather_bytes_host(&my_hash, all_hashes.data(), sizeof(uint64_t));
    for (int r = 1; r < comm.world_size(); ++r) {
        if (all_hashes[static_cast<size_t>(r)] != all_hashes[0]) {
            std::ostringstream oss;
            oss << "Cluster RuntimeConfig mismatch between rank 0 (hash=0x"
                << std::hex << all_hashes[0] << ") and rank " << std::dec << r
                << " (hash=0x" << std::hex << all_hashes[static_cast<size_t>(r)]
                << ")! Ensure SPARK_* environment variables match across all DGX Spark nodes.";
            throw std::runtime_error(oss.str());
        }
    }
}

}  // namespace spark
