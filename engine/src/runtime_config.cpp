#include "spark/runtime_config.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>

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
    std::atomic<bool> fast_ready{false};
    std::atomic<int> pdl_state{-1};  // -1=uninit, 0=disabled, 1=enabled
    std::atomic<size_t> rdma_dual_kb{32};
    std::atomic<bool> fp4_tc_prefill{false};
    std::atomic<bool> disable_pyramid_prefill{false};
    std::atomic<bool> prefill_chunk_explicit{false};
    std::atomic<int> exl3_tc_prefill_min_m{192};
    std::atomic<int> exl3_dequant_min_m{4096};
    std::atomic<bool> optimal_stop{false};
    std::atomic<bool> copy_drafter{false};
    std::atomic<bool> suffix_decoding{false};
    std::atomic<int> batch_max_draft{-1};
};

void sync_fast_atomics(GlobalRuntimeConfigState& st) {
    st.pdl_state.store(st.cfg.disable_pdl ? 0 : 1, std::memory_order_relaxed);
    st.rdma_dual_kb.store(st.cfg.rdma_dual_kb, std::memory_order_relaxed);
    st.fp4_tc_prefill.store(st.cfg.fp4_tc_prefill, std::memory_order_relaxed);
    st.disable_pyramid_prefill.store(st.cfg.disable_pyramid_prefill, std::memory_order_relaxed);
    st.prefill_chunk_explicit.store(st.cfg.prefill_chunk_explicit, std::memory_order_relaxed);
    st.exl3_tc_prefill_min_m.store(st.cfg.exl3_tc_prefill_min_m, std::memory_order_relaxed);
    st.exl3_dequant_min_m.store(st.cfg.exl3_dequant_min_m, std::memory_order_relaxed);
    st.optimal_stop.store(st.cfg.optimal_stop, std::memory_order_relaxed);
    st.copy_drafter.store(st.cfg.copy_drafter, std::memory_order_relaxed);
    st.suffix_decoding.store(st.cfg.suffix_decoding, std::memory_order_relaxed);
    st.batch_max_draft.store(st.cfg.batch_max_draft, std::memory_order_relaxed);
    st.fast_ready.store(true, std::memory_order_release);
}

GlobalRuntimeConfigState& global_state() {
    static GlobalRuntimeConfigState st;
    return st;
}

}  // namespace

RuntimeConfig RuntimeConfig::from_env() {
    RuntimeConfig c;
    if (const char* ll = std::getenv("SPARK_LOG_LEVEL"); ll && ll[0] != '\0') {
        std::string_view sv(ll);
        if (sv == "debug" || sv == "DEBUG") c.log_level = LogLevel::DEBUG;
        else if (sv == "info" || sv == "INFO") c.log_level = LogLevel::INFO;
        else if (sv == "warn" || sv == "WARN" || sv == "warning" || sv == "WARNING") c.log_level = LogLevel::WARN;
        else if (sv == "error" || sv == "ERROR") c.log_level = LogLevel::ERROR;
        else throw std::invalid_argument(std::string("Invalid SPARK_LOG_LEVEL: '") + ll + "' (expected debug|info|warn|error)");
    }

    c.keep_full_engram_wkv   = parse_bool_env("SPARK_KEEP_FULL_ENGRAM_WKV", false);
    c.keep_full_attn         = parse_bool_env("SPARK_KEEP_FULL_ATTN", false);
    c.attn_small_rank        = static_cast<int>(parse_long_env("SPARK_ATTN_SMALL_RANK", -1, -1, 15));
    c.keep_bf16_head         = parse_bool_env("SPARK_KEEP_BF16_HEAD", false);
    c.mxfp8_head             = parse_bool_env("SPARK_MXFP8_HEAD", false);
    c.disable_decode_graph   = parse_bool_env("SPARK_DISABLE_DECODE_GRAPH", false);
    c.disable_pdl            = parse_bool_env("SPARK_DISABLE_PDL", false);
    c.disable_radix_cache    = parse_bool_env("SPARK_DISABLE_RADIX_CACHE", false);
    c.radix_cache_mb         = static_cast<size_t>(parse_long_env("SPARK_RADIX_CACHE_MB", 2048, 0, 32768));
    c.engram_cache_mb        = static_cast<size_t>(parse_long_env("SPARK_ENGRAM_CACHE_MB", 512, 1, 16384));
    c.allow_synthetic_engram = parse_bool_env("SPARK_ALLOW_SYNTHETIC_ENGRAM", false);
    c.max_seq_len            = static_cast<int>(parse_long_env("SPARK_MAX_SEQ_LEN", 0, 0, 1048576));
    if (c.max_seq_len > 0 && c.max_seq_len < 128) {
        throw std::invalid_argument("Out-of-range value for SPARK_MAX_SEQ_LEN: " +
                                    std::to_string(c.max_seq_len) + " (expected 0 or [128, 1048576])");
    }
    if (const char* pc_env = std::getenv("SPARK_PREFILL_CHUNK"); pc_env && pc_env[0] != '\0') {
        c.prefill_chunk_explicit = true;
    }
    c.prefill_chunk          = static_cast<int>(parse_long_env("SPARK_PREFILL_CHUNK", 4096, 64, 32768));
    c.disable_pyramid_prefill = parse_bool_env("SPARK_DISABLE_PYRAMID_PREFILL", false);
    c.fp4_tc_prefill          = parse_bool_env("SPARK_FP4_TC_PREFILL", false);
    c.expert_topp            = parse_float_env("SPARK_EXPERT_TOPP", 1.0f, 0.0f, 1.0f, true);
    c.exl3_tc_prefill_min_m  = static_cast<int>(parse_long_env("SPARK_EXL3_TC_PREFILL_MIN_M", 192, 1, 65536));
    c.exl3_dequant_min_m     = static_cast<int>(parse_long_env("SPARK_EXL3_DEQUANT_MIN_M", 4096, 1, 1000000));
    c.optimal_stop           = parse_bool_env("SPARK_OPTIMAL_STOP", false);
    c.copy_drafter           = parse_bool_env("SPARK_COPY_DRAFTER", false);
    c.suffix_decoding        = parse_bool_env("SPARK_SUFFIX_DECODING", false);
    c.tree_dspark            = parse_bool_env("SPARK_TREE_DSPARK", false);
    c.batch_max_draft        = static_cast<int>(parse_long_env("SPARK_BATCH_MAX_DRAFT", -1, -1, 16));

    c.rdma_fp32              = parse_bool_env("SPARK_RDMA_FP32", false);
    c.rdma_dual_kb           = static_cast<size_t>(parse_long_env("SPARK_RDMA_DUAL_KB", 32, 4, 8192));
    c.rdma_async_doorbell    = parse_bool_env("SPARK_RDMA_ASYNC_DOORBELL", true);
    c.ctrl_timeout_sec       = static_cast<int>(parse_long_env("SPARK_CTRL_TIMEOUT_SEC", 30, 0, 86400));

    c.max_batch              = static_cast<int>(parse_long_env("SPARK_MAX_BATCH", 4, 1, 16));
    c.max_conns              = static_cast<int>(parse_long_env("SPARK_MAX_CONNS", 160, 4, 4096));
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

RuntimeConfig RuntimeConfig::global() {
    auto& st = global_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.initialized) {
        st.cfg = RuntimeConfig::from_env();
        set_log_level(st.cfg.log_level);
        sync_fast_atomics(st);
        st.initialized = true;
    }
    return st.cfg;
}

void RuntimeConfig::set_global(RuntimeConfig cfg) {
    auto& st = global_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.cfg = std::move(cfg);
    set_log_level(st.cfg.log_level);
    sync_fast_atomics(st);
    st.initialized = true;
}

void RuntimeConfig::reload_from_env() {
    set_global(RuntimeConfig::from_env());
}

bool RuntimeConfig::pdl_enabled_fast() {
    auto& st = global_state();
    int v = st.pdl_state.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    return !global().disable_pdl;
}

size_t RuntimeConfig::rdma_dual_kb_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.rdma_dual_kb.load(std::memory_order_relaxed);
}

bool RuntimeConfig::fp4_tc_prefill_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.fp4_tc_prefill.load(std::memory_order_relaxed);
}

bool RuntimeConfig::disable_pyramid_prefill_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.disable_pyramid_prefill.load(std::memory_order_relaxed);
}

bool RuntimeConfig::prefill_chunk_explicit_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.prefill_chunk_explicit.load(std::memory_order_relaxed);
}

int RuntimeConfig::exl3_tc_prefill_min_m_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.exl3_tc_prefill_min_m.load(std::memory_order_relaxed);
}

int RuntimeConfig::exl3_dequant_min_m_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.exl3_dequant_min_m.load(std::memory_order_relaxed);
}

bool RuntimeConfig::optimal_stop_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.optimal_stop.load(std::memory_order_relaxed);
}

bool RuntimeConfig::copy_drafter_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.copy_drafter.load(std::memory_order_relaxed);
}

bool RuntimeConfig::suffix_decoding_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.suffix_decoding.load(std::memory_order_relaxed);
}

int RuntimeConfig::batch_max_draft_fast() {
    auto& st = global_state();
    if (!st.fast_ready.load(std::memory_order_acquire)) (void)global();
    return st.batch_max_draft.load(std::memory_order_relaxed);
}

uint64_t RuntimeConfig::cluster_consistency_hash() const {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_val(h, static_cast<uint8_t>(keep_full_engram_wkv));
    fnv1a_val(h, static_cast<uint8_t>(keep_full_attn));
    fnv1a_val(h, static_cast<int32_t>(attn_small_rank));
    fnv1a_val(h, static_cast<uint8_t>(keep_bf16_head));
    fnv1a_val(h, static_cast<uint8_t>(mxfp8_head));
    fnv1a_val(h, static_cast<uint8_t>(disable_decode_graph));
    fnv1a_val(h, static_cast<uint8_t>(disable_pdl));
    fnv1a_val(h, static_cast<uint8_t>(disable_radix_cache));
    fnv1a_val(h, static_cast<uint64_t>(radix_cache_mb));
    fnv1a_val(h, static_cast<uint8_t>(allow_synthetic_engram));
    fnv1a_val(h, static_cast<int32_t>(max_seq_len));
    fnv1a_val(h, static_cast<int32_t>(prefill_chunk));
    fnv1a_val(h, static_cast<uint8_t>(disable_pyramid_prefill));
    fnv1a_val(h, static_cast<uint8_t>(fp4_tc_prefill));
    uint32_t topp_bits = 0;
    std::memcpy(&topp_bits, &expert_topp, sizeof(uint32_t));
    fnv1a_val(h, topp_bits);
    fnv1a_val(h, static_cast<int32_t>(exl3_tc_prefill_min_m));
    fnv1a_val(h, static_cast<int32_t>(exl3_dequant_min_m));
    fnv1a_val(h, static_cast<uint8_t>(optimal_stop));
    fnv1a_val(h, static_cast<uint8_t>(copy_drafter));
    fnv1a_val(h, static_cast<uint8_t>(suffix_decoding));
    fnv1a_val(h, static_cast<uint8_t>(tree_dspark));
    fnv1a_val(h, static_cast<int32_t>(batch_max_draft));
    fnv1a_val(h, static_cast<uint8_t>(rdma_fp32));
    fnv1a_val(h, static_cast<uint64_t>(rdma_dual_kb));
    fnv1a_val(h, static_cast<uint8_t>(rdma_async_doorbell));
    fnv1a_val(h, static_cast<uint8_t>(skip_single_bench));
    fnv1a_val(h, static_cast<uint8_t>(conf_sweep));
    fnv1a_val(h, static_cast<uint8_t>(topp_sweep));
    fnv1a_val(h, static_cast<uint8_t>(prefill_bench));
    fnv1a_val(h, static_cast<int32_t>(prefill_max_len));
    fnv1a_val(h, static_cast<uint8_t>(batch_extra));
    return h;
}

std::string RuntimeConfig::summary() const {
    std::ostringstream oss;
    oss << "RuntimeConfig{decode_graph=" << (!disable_decode_graph ? "on" : "off")
        << ", pdl=" << (!disable_pdl ? "on" : "off")
        << ", radix_cache=" << (!disable_radix_cache ? std::to_string(radix_cache_mb) + "MiB" : "off")
        << ", engram_cache=" << engram_cache_mb << "MiB"
        << ", max_seq_len=" << (max_seq_len > 0 ? std::to_string(max_seq_len) : "auto")
        << ", prefill_chunk=" << prefill_chunk
        << ", pyramid_prefill=" << (!disable_pyramid_prefill ? "on" : "off")
        << ", fp4_tc_prefill=" << (fp4_tc_prefill ? "on" : "off")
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

}  // namespace spark
