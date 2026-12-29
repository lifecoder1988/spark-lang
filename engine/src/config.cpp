#include "spark/config.hpp"
#include "spark/json_lite.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace spark {

namespace {

// Minimal dependency-free JSON extractor for config.json (handles flat & nested text_config).
size_t find_key(const std::string& s, const std::string& key, size_t start = 0) {
    std::string needle = "\"" + key + "\"";
    size_t pos = start;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p < s.size() && s[p] == ':') {
            ++p;
            while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
            return p;
        }
        pos += needle.size();
    }
    return std::string::npos;
}

bool read_int(const std::string& s, const std::string& key, int& out) {
    size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str() + p, &end, 10);
    if (end == s.c_str() + p) return false;
    out = static_cast<int>(v);
    return true;
}

bool read_i64(const std::string& s, const std::string& key, int64_t& out) {
    size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str() + p, &end, 10);
    if (end == s.c_str() + p) return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool read_float(const std::string& s, const std::string& key, float& out) {
    size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    char* end = nullptr;
    float v = std::strtof(s.c_str() + p, &end);
    if (end == s.c_str() + p) return false;
    out = v;
    return true;
}

bool read_bool(const std::string& s, const std::string& key, bool& out) {
    size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    if (s.compare(p, 4, "true") == 0) { out = true; return true; }
    if (s.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

template <typename T>
bool read_vec(const std::string& s, const std::string& key, std::vector<T>& out) {
    size_t p = find_key(s, key);
    if (p == std::string::npos || s[p] != '[') return false;
    size_t end = s.find(']', p);
    if (end == std::string::npos) return false;
    std::vector<T> vals;
    size_t i = p + 1;
    while (i < end) {
        while (i < end && (std::isspace(static_cast<unsigned char>(s[i])) || s[i] == ',')) ++i;
        if (i >= end) break;
        char* ep = nullptr;
        long long v = std::strtoll(s.c_str() + i, &ep, 10);
        if (ep == s.c_str() + i) break;
        vals.push_back(static_cast<T>(v));
        i = static_cast<size_t>(ep - s.c_str());
    }
    out = std::move(vals);
    return true;
}

std::string join_vec_int(const std::vector<int>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ",";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

std::string join_vec_i64(const std::vector<int64_t>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ",";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

void parse_text_config_fields(const std::string& text_json, ModelConfig& c) {
    read_int(text_json, "vocab_size", c.vocab_size);
    read_int(text_json, "hidden_size", c.hidden_size);
    read_int(text_json, "dim", c.hidden_size);
    read_int(text_json, "moe_intermediate_size", c.moe_intermediate_size);
    read_int(text_json, "moe_inter_dim", c.moe_intermediate_size);
    read_int(text_json, "num_hidden_layers", c.num_hidden_layers);
    read_int(text_json, "n_layers", c.num_hidden_layers);
    read_int(text_json, "num_attention_heads", c.num_attention_heads);
    read_int(text_json, "n_heads", c.num_attention_heads);
    read_int(text_json, "head_dim", c.head_dim);
    read_int(text_json, "qk_rope_head_dim", c.qk_rope_head_dim);
    read_int(text_json, "rope_head_dim", c.qk_rope_head_dim);
    read_int(text_json, "q_lora_rank", c.q_lora_rank);
    read_int(text_json, "o_lora_rank", c.o_lora_rank);
    read_int(text_json, "o_groups", c.o_groups);
    read_float(text_json, "swiglu_limit", c.swiglu_limit);
    read_float(text_json, "rms_norm_eps", c.rms_norm_eps);
    read_float(text_json, "norm_eps", c.rms_norm_eps);

    read_int(text_json, "max_position_embeddings", c.max_position_embeddings);
    read_float(text_json, "rope_theta", c.rope_theta);
    read_float(text_json, "compress_rope_theta", c.compress_rope_theta);
    read_float(text_json, "factor", c.rope_factor);
    read_float(text_json, "rope_factor", c.rope_factor);
    read_float(text_json, "beta_fast", c.rope_beta_fast);
    read_float(text_json, "beta_slow", c.rope_beta_slow);
    read_int(text_json, "original_max_position_embeddings", c.original_max_position_embeddings);
    read_int(text_json, "original_seq_len", c.original_max_position_embeddings);

    read_int(text_json, "n_routed_experts", c.n_routed_experts);
    read_int(text_json, "n_shared_experts", c.n_shared_experts);
    read_int(text_json, "num_experts_per_tok", c.num_experts_per_tok);
    read_int(text_json, "n_activated_experts", c.num_experts_per_tok);
    read_float(text_json, "routed_scaling_factor", c.routed_scaling_factor);
    read_float(text_json, "route_scale", c.routed_scaling_factor);
    read_bool(text_json, "norm_topk_prob", c.norm_topk_prob);

    read_int(text_json, "sliding_window", c.sliding_window);
    read_int(text_json, "window_size", c.sliding_window);
    read_vec(text_json, "compress_ratios", c.compress_ratios);
    read_vec(text_json, "kv_source_layer_ids", c.kv_source_layer_ids);
    read_vec(text_json, "kv_source_layers", c.kv_source_layer_ids);
    read_vec(text_json, "index_source_layer_ids", c.index_source_layer_ids);
    read_vec(text_json, "index_source_layers", c.index_source_layer_ids);
    read_int(text_json, "index_n_heads", c.index_n_heads);
    read_int(text_json, "index_head_dim", c.index_head_dim);
    read_int(text_json, "index_topk", c.index_topk);
    read_int(text_json, "candidate_source_layer_id", c.candidate_source_layer_id);
    read_int(text_json, "candidate_source_layer", c.candidate_source_layer_id);
    read_int(text_json, "candidate_topk_blocks", c.candidate_topk_blocks);
    read_int(text_json, "candidate_block_size", c.candidate_block_size);

    read_int(text_json, "hc_mult", c.hc_mult);
    read_int(text_json, "hc_sinkhorn_iters", c.hc_sinkhorn_iters);
    read_float(text_json, "hc_eps", c.hc_eps);

    read_vec(text_json, "engram_layer_ids", c.engram_layer_ids);
    read_vec(text_json, "engram_num_embeddings", c.engram_num_embeddings);
    read_int(text_json, "engram_max_ngram_size", c.engram_max_ngram_size);
    read_i64(text_json, "engram_vocab_size", c.engram_vocab_size);
    read_int(text_json, "engram_n_heads", c.engram_n_heads);
    read_int(text_json, "engram_head_dim", c.engram_head_dim);
    read_int(text_json, "engram_pad_token_id", c.engram_pad_token_id);
    read_int(text_json, "engram_compressed_vocab_size", c.engram_compressed_vocab_size);

    read_int(text_json, "num_nextn_predict_layers", c.num_nextn_predict_layers);
    read_int(text_json, "n_mtp_layers", c.num_nextn_predict_layers);
    read_int(text_json, "dspark_block_size", c.dspark_block_size);
    read_int(text_json, "dspark_noise_token_id", c.dspark_noise_token_id);
    read_vec(text_json, "dspark_target_layer_ids", c.dspark_target_layer_ids);
    read_int(text_json, "dspark_markov_rank", c.dspark_markov_rank);
    read_int(text_json, "dspark_n_routed_experts", c.dspark_n_routed_experts);
    read_int(text_json, "dspark_num_experts_per_tok", c.dspark_num_experts_per_tok);

    read_int(text_json, "bos_token_id", c.bos_token_id);
    read_int(text_json, "eos_token_id", c.eos_token_id);
    read_int(text_json, "pad_token_id", c.pad_token_id);
    read_int(text_json, "image_token_id", c.image_token_id);
    read_int(text_json, "runtime_max_seq_len", c.runtime_max_seq_len);
}

void parse_vision_config_fields(const std::string& json, const std::string& vision_json, ModelConfig& c) {
    read_int(json, "vision_n_layers", c.vision_n_layers);
    read_int(json, "vision_dim", c.vision_dim);
    read_int(json, "vision_n_heads", c.vision_n_heads);
    read_int(json, "vision_inter_dim", c.vision_inter_dim);
    read_int(json, "vision_patch_size", c.vision_patch_size);
    read_float(json, "vision_rope_theta", c.vision_rope_theta);
    read_int(json, "vision_downsample_ratio", c.vision_downsample_ratio);
    read_int(json, "vision_max_n_token", c.vision_max_n_token);
    read_int(json, "vision_min_pixels", c.vision_min_pixels);
    read_float(json, "vision_max_wh_ratio", c.vision_max_wh_ratio);

    if (!vision_json.empty()) {
        read_int(vision_json, "num_hidden_layers", c.vision_n_layers);
        read_int(vision_json, "hidden_size", c.vision_dim);
        read_int(vision_json, "num_attention_heads", c.vision_n_heads);
        read_int(vision_json, "intermediate_size", c.vision_inter_dim);
        read_int(vision_json, "patch_size", c.vision_patch_size);
        read_float(vision_json, "rope_theta", c.vision_rope_theta);
        read_int(vision_json, "downsample_ratio", c.vision_downsample_ratio);
        read_int(vision_json, "max_image_tokens", c.vision_max_n_token);
        read_int(vision_json, "min_pixels", c.vision_min_pixels);
        read_float(vision_json, "max_wh_ratio", c.vision_max_wh_ratio);
    }
}

}  // namespace

bool ModelConfig::is_kv_source(int layer_id) const {
    return std::find(kv_source_layer_ids.begin(), kv_source_layer_ids.end(), layer_id) != kv_source_layer_ids.end();
}

bool ModelConfig::is_index_source(int layer_id) const {
    return std::find(index_source_layer_ids.begin(), index_source_layer_ids.end(), layer_id) != index_source_layer_ids.end();
}

int ModelConfig::engram_index_for_layer(int layer_id) const {
    for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
        if (engram_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

int ModelConfig::compress_ratio(int layer_id) const {
    if (layer_id < 0 || layer_id >= static_cast<int>(compress_ratios.size())) return 0;
    return compress_ratios[layer_id];
}

ModelConfig ModelConfig::from_json_string(const std::string& json) {
    ModelConfig c;
    // Extract text_config / vision_config sub-objects if present so vision_config's
    // num_hidden_layers / hidden_size never collide with text_config!
    std::string text_json = json;
    std::string vision_json;
    JsonValue parsed_root;
    if (JsonParser::parse(json, parsed_root) && parsed_root.is_object()) {
        if (const auto* tc = parsed_root.find("text_config"); tc && tc->is_object()) {
            text_json = json_stringify(*tc);
        }
        if (const auto* vc = parsed_root.find("vision_config"); vc && vc->is_object()) {
            vision_json = json_stringify(*vc);
        }
        if (const auto* itok = parsed_root.find("image_token_id"); itok && itok->is_number()) {
            c.image_token_id = static_cast<int>(itok->as_int(129264));
        }
        if (const auto* b = parsed_root.find("bos_token_id"); b && b->is_number()) {
            c.bos_token_id = static_cast<int>(b->as_int(0));
        }
        if (const auto* e = parsed_root.find("eos_token_id"); e && e->is_number()) {
            c.eos_token_id = static_cast<int>(e->as_int(1));
        }
        if (const auto* p = parsed_root.find("pad_token_id"); p && p->is_number()) {
            c.pad_token_id = static_cast<int>(p->as_int(2));
        }
    }
    parse_text_config_fields(text_json, c);
    parse_vision_config_fields(json, vision_json, c);
    if (c.max_position_embeddings > 0 && c.runtime_max_seq_len > c.max_position_embeddings) {
        c.runtime_max_seq_len = c.max_position_embeddings;
    }
    return c;
}

ModelConfig ModelConfig::from_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open config file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return from_json_string(oss.str());
}

std::string ModelConfig::to_json_string() const {
    std::ostringstream oss;
    oss << "{"
        << "\"vocab_size\":" << vocab_size << ","
        << "\"hidden_size\":" << hidden_size << ","
        << "\"moe_intermediate_size\":" << moe_intermediate_size << ","
        << "\"num_hidden_layers\":" << num_hidden_layers << ","
        << "\"num_attention_heads\":" << num_attention_heads << ","
        << "\"head_dim\":" << head_dim << ","
        << "\"qk_rope_head_dim\":" << qk_rope_head_dim << ","
        << "\"q_lora_rank\":" << q_lora_rank << ","
        << "\"o_lora_rank\":" << o_lora_rank << ","
        << "\"o_groups\":" << o_groups << ","
        << "\"swiglu_limit\":" << swiglu_limit << ","
        << "\"rms_norm_eps\":" << rms_norm_eps << ","
        << "\"max_position_embeddings\":" << max_position_embeddings << ","
        << "\"rope_theta\":" << rope_theta << ","
        << "\"compress_rope_theta\":" << compress_rope_theta << ","
        << "\"rope_factor\":" << rope_factor << ","
        << "\"beta_fast\":" << rope_beta_fast << ","
        << "\"beta_slow\":" << rope_beta_slow << ","
        << "\"original_max_position_embeddings\":" << original_max_position_embeddings << ","
        << "\"n_routed_experts\":" << n_routed_experts << ","
        << "\"n_shared_experts\":" << n_shared_experts << ","
        << "\"num_experts_per_tok\":" << num_experts_per_tok << ","
        << "\"routed_scaling_factor\":" << routed_scaling_factor << ","
        << "\"norm_topk_prob\":" << (norm_topk_prob ? "true" : "false") << ","
        << "\"sliding_window\":" << sliding_window << ","
        << "\"compress_ratios\":" << join_vec_int(compress_ratios) << ","
        << "\"kv_source_layer_ids\":" << join_vec_int(kv_source_layer_ids) << ","
        << "\"index_source_layer_ids\":" << join_vec_int(index_source_layer_ids) << ","
        << "\"index_n_heads\":" << index_n_heads << ","
        << "\"index_head_dim\":" << index_head_dim << ","
        << "\"index_topk\":" << index_topk << ","
        << "\"candidate_source_layer_id\":" << candidate_source_layer_id << ","
        << "\"candidate_topk_blocks\":" << candidate_topk_blocks << ","
        << "\"candidate_block_size\":" << candidate_block_size << ","
        << "\"hc_mult\":" << hc_mult << ","
        << "\"hc_sinkhorn_iters\":" << hc_sinkhorn_iters << ","
        << "\"hc_eps\":" << hc_eps << ","
        << "\"engram_layer_ids\":" << join_vec_int(engram_layer_ids) << ","
        << "\"engram_num_embeddings\":" << join_vec_i64(engram_num_embeddings) << ","
        << "\"engram_max_ngram_size\":" << engram_max_ngram_size << ","
        << "\"engram_vocab_size\":" << engram_vocab_size << ","
        << "\"engram_n_heads\":" << engram_n_heads << ","
        << "\"engram_head_dim\":" << engram_head_dim << ","
        << "\"engram_pad_token_id\":" << engram_pad_token_id << ","
        << "\"engram_compressed_vocab_size\":" << engram_compressed_vocab_size << ","
        << "\"num_nextn_predict_layers\":" << num_nextn_predict_layers << ","
        << "\"dspark_block_size\":" << dspark_block_size << ","
        << "\"dspark_noise_token_id\":" << dspark_noise_token_id << ","
        << "\"dspark_target_layer_ids\":" << join_vec_int(dspark_target_layer_ids) << ","
        << "\"dspark_markov_rank\":" << dspark_markov_rank << ","
        << "\"dspark_n_routed_experts\":" << dspark_n_routed_experts << ","
        << "\"dspark_num_experts_per_tok\":" << dspark_num_experts_per_tok << ","
        << "\"bos_token_id\":" << bos_token_id << ","
        << "\"eos_token_id\":" << eos_token_id << ","
        << "\"pad_token_id\":" << pad_token_id << ","
        << "\"image_token_id\":" << image_token_id << ","
        << "\"vision_n_layers\":" << vision_n_layers << ","
        << "\"vision_dim\":" << vision_dim << ","
        << "\"vision_n_heads\":" << vision_n_heads << ","
        << "\"vision_inter_dim\":" << vision_inter_dim << ","
        << "\"vision_patch_size\":" << vision_patch_size << ","
        << "\"vision_rope_theta\":" << vision_rope_theta << ","
        << "\"vision_downsample_ratio\":" << vision_downsample_ratio << ","
        << "\"vision_max_n_token\":" << vision_max_n_token << ","
        << "\"vision_min_pixels\":" << vision_min_pixels << ","
        << "\"vision_max_wh_ratio\":" << vision_max_wh_ratio << ","
        << "\"runtime_max_seq_len\":" << runtime_max_seq_len
        << "}";
    return oss.str();
}

}  // namespace spark
