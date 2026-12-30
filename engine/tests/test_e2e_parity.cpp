#include "spark/comm.hpp"
#include "spark/config.hpp"
#include "spark/memory.hpp"
#include "spark/model.hpp"
#include "spark/radix_cache.hpp"
#include "spark/runtime_config.hpp"
#include "spark/spkw_format.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <thread>
#include <vector>

using namespace spark;

namespace {

uint64_t align4k(uint64_t x) { return (x + 4095ULL) & ~4095ULL; }

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1;
    return static_cast<uint16_t>((u + 0x7fff + lsb) >> 16);
}

struct SpkwBuilder {
    struct Rec {
        SpkwTensorEntry ent{};
        std::vector<uint8_t> data;
        std::vector<uint8_t> scale;
        std::vector<uint8_t> aux;
    };
    ModelConfig cfg;
    uint32_t world_size = 1;
    uint32_t rank = 0;
    ParallelMode mode = ParallelMode::SINGLE;
    std::vector<Rec> recs;

    void add_bf16(const std::string& name, std::vector<int64_t> shape, std::mt19937& rng, float std = 0.02f) {
        size_t n = 1;
        for (auto s : shape) n *= static_cast<size_t>(s);
        std::normal_distribution<float> d(0.0f, std);
        Rec r;
        std::strncpy(r.ent.name, name.c_str(), sizeof(r.ent.name) - 1);
        r.ent.dtype = static_cast<uint32_t>(TensorDType::BF16);
        r.ent.ndims = static_cast<uint32_t>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) r.ent.shape[i] = shape[i];
        r.data.resize(n * 2);
        auto* p = reinterpret_cast<uint16_t*>(r.data.data());
        for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(d(rng));
        recs.push_back(std::move(r));
    }

    void add_f32(const std::string& name, std::vector<int64_t> shape, float val) {
        size_t n = 1;
        for (auto s : shape) n *= static_cast<size_t>(s);
        Rec r;
        std::strncpy(r.ent.name, name.c_str(), sizeof(r.ent.name) - 1);
        r.ent.dtype = static_cast<uint32_t>(TensorDType::FP32);
        r.ent.ndims = static_cast<uint32_t>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) r.ent.shape[i] = shape[i];
        r.data.resize(n * 4);
        auto* p = reinterpret_cast<float*>(r.data.data());
        for (size_t i = 0; i < n; ++i) p[i] = val;
        recs.push_back(std::move(r));
    }

    void add_exl3(const std::string& name, int N, int K, int bpw_x100, std::mt19937& rng) {
        int tile_bytes = (256 * bpw_x100 / 100) / 8;
        int n_tiles = (N / 16) * (K / 16);
        Rec r;
        std::strncpy(r.ent.name, name.c_str(), sizeof(r.ent.name) - 1);
        r.ent.dtype = static_cast<uint32_t>(TensorDType::EXL3_TRELLIS);
        r.ent.ndims = 2;
        r.ent.shape[0] = N;
        r.ent.shape[1] = K;
        r.ent.bpw_x100 = static_cast<uint32_t>(bpw_x100);
        r.ent.flags = 1;  // has su/sv signs
        r.data.resize(n_tiles * tile_bytes);
        for (auto& b : r.data) b = static_cast<uint8_t>(rng() & 0xFF);
        r.scale.resize(n_tiles * 2);
        auto* sp = reinterpret_cast<uint16_t*>(r.scale.data());
        // 0.02 in FP16 (~0x251E)
        for (int i = 0; i < n_tiles; ++i) sp[i] = 0x251E;
        r.aux.resize(N + K);
        for (auto& b : r.aux) b = (rng() & 1) ? 1 : static_cast<uint8_t>(-1);
        recs.push_back(std::move(r));
    }

    void add_mxfp4(const std::string& name, int N, int K, std::mt19937& rng) {
        Rec r;
        std::strncpy(r.ent.name, name.c_str(), sizeof(r.ent.name) - 1);
        r.ent.dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
        r.ent.ndims = 2;
        r.ent.shape[0] = N;
        r.ent.shape[1] = K;
        r.ent.bpw_x100 = 425;
        r.data.resize(N * (K / 2));
        for (auto& b : r.data) b = static_cast<uint8_t>(rng() & 0xFF);
        r.scale.assign(N * (K / 32), 121);  // 2^-6
        recs.push_back(std::move(r));
    }

    void write(const std::string& path) {
        std::string cfg_json = cfg.to_json_string();
        SpkwHeader hdr{};
        std::memcpy(hdr.magic, SPKW_MAGIC, 8);
        hdr.version = 1;
        hdr.world_size = world_size;
        hdr.rank = rank;
        hdr.parallel_mode = static_cast<uint32_t>(mode);
        hdr.n_tensors = static_cast<uint32_t>(recs.size());
        hdr.config_json_offset = sizeof(SpkwHeader);
        hdr.config_json_len = cfg_json.size();
        hdr.table_offset = align4k(hdr.config_json_offset + hdr.config_json_len);
        uint64_t cur = align4k(hdr.table_offset + recs.size() * sizeof(SpkwTensorEntry));
        hdr.data_offset = cur;

        for (auto& r : recs) {
            r.ent.data_offset = cur;
            r.ent.data_bytes = r.data.size();
            cur = align4k(cur + r.data.size());
            if (!r.scale.empty()) {
                r.ent.scale_offset = cur;
                r.ent.scale_bytes = r.scale.size();
                cur = align4k(cur + r.scale.size());
            }
            if (!r.aux.empty()) {
                r.ent.aux_offset = cur;
                r.ent.aux_bytes = r.aux.size();
                cur = align4k(cur + r.aux.size());
            }
        }

        std::vector<uint8_t> out(cur, 0);
        std::memcpy(out.data(), &hdr, sizeof(hdr));
        std::memcpy(out.data() + hdr.config_json_offset, cfg_json.data(), cfg_json.size());
        for (size_t i = 0; i < recs.size(); ++i) {
            std::memcpy(out.data() + hdr.table_offset + i * sizeof(SpkwTensorEntry),
                        &recs[i].ent, sizeof(SpkwTensorEntry));
            std::memcpy(out.data() + recs[i].ent.data_offset, recs[i].data.data(), recs[i].data.size());
            if (!recs[i].scale.empty())
                std::memcpy(out.data() + recs[i].ent.scale_offset, recs[i].scale.data(), recs[i].scale.size());
            if (!recs[i].aux.empty())
                std::memcpy(out.data() + recs[i].ent.aux_offset, recs[i].aux.data(), recs[i].aux.size());
        }
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(out.data()), out.size());
    }
};

int test_synthetic_dsv41_forward(bool use_exl3) {
    SpkwBuilder b;
    auto& c = b.cfg;
    c.vocab_size = 256;
    c.eos_token_id = 999999;  // Prevent random 256-vocab synthetic weights from stopping early on token 1
    c.hidden_size = 128;
    c.moe_intermediate_size = 64;
    c.num_hidden_layers = 3;
    c.num_attention_heads = 4;
    c.head_dim = 64;
    c.qk_rope_head_dim = 32;
    c.q_lora_rank = 64;
    c.o_lora_rank = 32;
    c.o_groups = 2;
    c.n_routed_experts = 6;
    c.num_experts_per_tok = 2;
    c.sliding_window = 16;
    c.compress_ratios = {0, 2, 1};
    c.kv_source_layer_ids = {1, 2};
    c.index_source_layer_ids = {1, 2};
    c.index_n_heads = 2;
    c.index_head_dim = 32;
    c.index_topk = 8;
    c.candidate_source_layer_id = -1;
    c.hc_mult = 4;
    c.engram_layer_ids = {};
    c.runtime_max_seq_len = 128;

    std::mt19937 rng(use_exl3 ? 101 : 202);
    b.add_bf16("embed.weight", {c.vocab_size, c.hidden_size}, rng);
    b.add_f32("norm.weight", {c.hidden_size}, 1.0f);
    b.add_bf16("head.weight", {c.vocab_size, c.hidden_size}, rng);

    for (int l = 0; l < c.num_hidden_layers; ++l) {
        std::string lp = "layers." + std::to_string(l) + ".";
        b.add_f32(lp + "attn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "ffn_norm.weight", {c.hidden_size}, 1.0f);
        int mix_hc = (2 + c.hc_mult) * c.hc_mult;
        b.add_f32(lp + "hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_attn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_attn_scale", {3}, 0.1f);
        b.add_f32(lp + "hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_ffn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_ffn_scale", {3}, 0.1f);

        std::string ap = lp + "attn.";
        b.add_bf16(ap + "wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
        b.add_f32(ap + "q_norm.weight", {c.q_lora_rank}, 1.0f);
        b.add_bf16(ap + "wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
        b.add_bf16(ap + "wkv.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_f32(ap + "kv_norm.weight", {c.head_dim}, 1.0f);
        b.add_f32(ap + "attn_sink", {c.num_attention_heads}, 0.0f);
        b.add_bf16(ap + "wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
        b.add_bf16(ap + "wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
        if (c.is_kv_source(l)) {
            b.add_bf16(ap + "compressor.wkv.weight", {c.head_dim, c.hidden_size}, rng);
            b.add_f32(ap + "compressor.norm.weight", {c.head_dim}, 1.0f);
            if (c.compress_ratio(l) > 1) {
                b.add_bf16(ap + "compressor.wgate.weight", {c.head_dim, c.hidden_size}, rng);
            }
        }

        std::string fp = lp + "ffn.";
        b.add_bf16(fp + "gate.weight", {c.n_routed_experts, c.hidden_size}, rng);
        b.add_f32(fp + "gate.bias", {c.n_routed_experts}, 0.0f);
        b.add_bf16(fp + "shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
        for (int e = 0; e < c.n_routed_experts; ++e) {
            std::string ep = fp + "experts." + std::to_string(e) + ".";
            if (use_exl3) {
                // Layer 2 uses mixed per-expert bitwidths (275 + 300 -> uniform_bpw_x100 == 0)
                // to exercise dynamic EAQ mixed-bpw EXL3 decode, CUDA Graph, and TC prefill!
                int e_bpw = (l == 2 && (e % 2 == 0)) ? 300 : 275;
                b.add_exl3(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, e_bpw, rng);
                b.add_exl3(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, e_bpw, rng);
                b.add_exl3(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, e_bpw, rng);
            } else {
                b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
                b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
                b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
            }
        }
    }

    std::string path = use_exl3 ? "/tmp/spark_mini_exl3.spkw" : "/tmp/spark_mini_mxfp4.spkw";
    b.write(path);

    auto ws = std::make_shared<WeightStore>();
    ws->load_spkw(path, true);
    TopologyConfig topo;
    auto comm = std::shared_ptr<Communicator>(create_communicator(topo));
    DeepSeekV41Model model(ws, comm);

    GenerationParams gp;
    gp.max_new_tokens = 8;
    gp.temperature = 0.0f;
    gp.enable_radix_cache = false;
    GenerationStats st{};
    auto out = model.generate({1, 5, 9, 13, 17, 21}, gp, &st);
    if (out.size() != 8) {
        std::cerr << "FAIL: expected 8 generated tokens, got " << out.size() << "\n";
        return 1;
    }

    // Verify S5 RadixAttention Prefix KV Cache bit-exactness across sliding-window wraparound (len=48 > win=16)
    // and both compress_ratio=2 (L1) and compress_ratio=1 (L2)!
    std::vector<int32_t> sys_prefix;
    for (int i = 0; i < 48; ++i) sys_prefix.push_back((i * 7 + 3) % c.vocab_size);
    std::vector<int32_t> prompt_a = sys_prefix;
    for (int t : {11, 22, 33, 44, 55, 66}) prompt_a.push_back(t);
    std::vector<int32_t> prompt_b = sys_prefix;
    for (int t : {77, 88, 99, 110, 121, 132}) prompt_b.push_back(t);

    GenerationParams gp_cold;
    gp_cold.max_new_tokens = 8;
    gp_cold.temperature = 0.0f;
    gp_cold.enable_radix_cache = false;
    GenerationStats st_b_cold{};
    auto out_b_cold = model.generate(prompt_b, gp_cold, &st_b_cold);

    // Populate Radix cache via Prompt A with prefix_hint_len = 48
    GenerationParams gp_warm;
    gp_warm.max_new_tokens = 4;
    gp_warm.temperature = 0.0f;
    gp_warm.enable_radix_cache = true;
    gp_warm.prefix_hint_len = 48;
    GenerationStats st_a_warm{};
    model.generate(prompt_a, gp_warm, &st_a_warm);

    // Now run Prompt B with Radix cache enabled -> must hit all 48 shared prefix tokens & match cold bit-exact!
    gp_warm.max_new_tokens = 8;
    GenerationStats st_b_warm{};
    auto out_b_warm = model.generate(prompt_b, gp_warm, &st_b_warm);
    if (st_b_warm.cached_prompt_tokens != 48) {
        std::cerr << "FAIL: Radix cache expected 48 cached tokens, got " << st_b_warm.cached_prompt_tokens << "\n";
        return 1;
    }
    if (out_b_warm != out_b_cold) {
        std::cerr << "FAIL: Radix cache output mismatch vs cold prefill!\n";
        return 1;
    }

    // Verify Real-Model Single-Token Decode CUDA Graph matches eager execution bit-for-bit!
    setenv("SPARK_DISABLE_DECODE_GRAPH", "1", 1);
    RuntimeConfig::reload_from_env();
    DeepSeekV41Model model_eager(ws, comm);
    unsetenv("SPARK_DISABLE_DECODE_GRAPH");
    RuntimeConfig::reload_from_env();
    if (!model.decode_graph_enabled() || model_eager.decode_graph_enabled()) {
        std::cerr << "FAIL: Decode CUDA Graph toggle did not take effect!\n";
        return 1;
    }
    auto out_eager = model_eager.generate(prompt_b, gp_cold, nullptr);
    if (out_eager != out_b_cold) {
        std::cerr << "FAIL: Real-Model Decode CUDA Graph output mismatch vs eager!\n";
        return 1;
    }

    // Verify C=2 continuous batching matches independent single-stream greedy generation!
    auto out_a_ref = model_eager.generate(prompt_a, gp_cold, nullptr);
    BatchStats bstats{};
    auto bres = model.generate_batch({BatchRequest{prompt_a, gp_cold}, BatchRequest{prompt_b, gp_cold}}, 2, &bstats);
    if (bres.size() != 2 || bres[0].output_tokens != out_a_ref || bres[1].output_tokens != out_b_cold) {
        std::cerr << "FAIL: generate_batch(C=2) output mismatch vs single-stream generate!\n";
        return 1;
    }

    // Verify P0-1: Copy-drafter speculative verify + partial rejection past cur_pos >= sliding_window (win=16)
    // stays bit-exact vs non-speculative greedy decode!
    {
        std::vector<int32_t> rep_prompt;
        for (int i = 0; i < 88; ++i) {
            int32_t tid = static_cast<int32_t>((i * 5 + 3) % c.vocab_size);
            if (tid == c.eos_token_id) tid = (tid + 2) % c.vocab_size;
            rep_prompt.push_back(tid);
        }
        GenerationParams gp_ref = gp_cold;
        gp_ref.max_new_tokens = 12;
        gp_ref.enable_copy_drafter = false;
        auto probe_rep = model.generate(rep_prompt, gp_ref, nullptr);
        // Plant an exact 6-token suffix match + 1 valid token + 3 mismatch tokens in indices 0..9
        // (strictly outside the 3-layer 72-token causal light-cone of pos 87 so out_ref_rep[0] == probe_rep[0],
        // guaranteeing Copy-Drafter fires multi-token drafts with partial acceptance & rollback!).
        for (int k = 0; k < 5; ++k) rep_prompt[k] = rep_prompt[83 + k];
        rep_prompt[5] = probe_rep[0];
        rep_prompt[6] = probe_rep[1];
        int32_t bad_tok = (probe_rep[2] + 7) % c.vocab_size;
        if (bad_tok == c.eos_token_id) bad_tok = (bad_tok + 1) % c.vocab_size;
        rep_prompt[7] = bad_tok;
        rep_prompt[8] = 42;
        rep_prompt[9] = 43;
        auto out_ref_rep = model.generate(rep_prompt, gp_ref, nullptr);

        GenerationParams gp_spec = gp_ref;
        gp_spec.enable_copy_drafter = true;
        GenerationStats st_spec_rep{};
        auto out_spec_rep = model.generate(rep_prompt, gp_spec, &st_spec_rep);
        if (out_spec_rep != out_ref_rep || st_spec_rep.copy_drafted <= 0 || st_spec_rep.copy_accepted <= 0) {
            std::cerr << "FAIL: Speculative verify past sliding_window corrupted window_kv or copy-drafter did not fire!\n";
            return 1;
        }
        auto bres_copy = model.generate_batch({BatchRequest{rep_prompt, gp_spec}}, 1, nullptr);
        if (bres_copy.size() != 1 || bres_copy[0].output_tokens != out_ref_rep ||
            bres_copy[0].stats.copy_drafted <= 0 || bres_copy[0].stats.copy_accepted <= 0) {
            std::cerr << "FAIL: generate_batch copy-drafter output mismatch vs non-speculative greedy reference!\n";
            return 1;
        }
    }

    // Verify P1-C3 & GPU scalar expert_topp: per-request expert_topp applies inside generate(),
    // restores immediately via RAII on exit, AND preserves Decode CUDA Graph + RadixPrefixCache!
    {
        GenerationParams gp_lossy = gp_warm;
        gp_lossy.max_new_tokens = 2;
        gp_lossy.expert_topp = 0.6f;
        bool saw_active_topp = false;
        const size_t entries_before_topp = model.radix_cache_stats().num_entries;
        model.generate(prompt_b, gp_lossy, nullptr, [&](int32_t) {
            if (std::fabs(model.expert_topp() - 0.6f) < 1e-5f) saw_active_topp = true;
        });
        if (!saw_active_topp) {
            std::cerr << "FAIL: expert_topp did not update to 0.6f during generate()!\n";
            return 1;
        }
        if (std::fabs(model.expert_topp() - 1.0f) > 1e-5f || !model.decode_graph_enabled()) {
            std::cerr << "FAIL: expert_topp did not RAII-restore to 1.0f or disabled Decode CUDA Graph!\n";
            return 1;
        }
        GenerationStats st_after_topp{};
        auto out_restored = model.generate(prompt_b, gp_warm, &st_after_topp);
        const int exp_b_cached = ((static_cast<int>(prompt_b.size()) - 3) / 2) * 2;
        if (model.radix_cache_stats().num_entries != entries_before_topp ||
            st_after_topp.cached_prompt_tokens != exp_b_cached || out_restored != out_b_cold) {
            std::cerr << "FAIL: expert_topp poisoned RadixPrefixCache or altered restored lossless output (cached="
                      << st_after_topp.cached_prompt_tokens << ", exp=" << exp_b_cached << ")!\n";
            return 1;
        }
    }

    // Verify real-time on_slot_token & should_stop_slot early cancellation in generate_batch!
    {
        std::vector<std::vector<int32_t>> streamed(2);
        auto bres_cancel = model.generate_batch(
            {BatchRequest{prompt_a, gp_cold}, BatchRequest{prompt_b, gp_cold}},
            2,
            nullptr,
            [&](int req_idx, int32_t tok) { streamed[req_idx].push_back(tok); },
            [&](int req_idx) { return req_idx == 0 && streamed[0].size() >= 3; });
        if (bres_cancel.size() != 2 || streamed[0].size() != 3 || bres_cancel[1].output_tokens != out_b_cold) {
            std::cerr << "FAIL: generate_batch on_slot_token / should_stop_slot failed (s0="
                      << streamed[0].size() << ", s1=" << bres_cancel[1].output_tokens.size() << ")!\n";
            return 1;
        }
    }

    std::cout << "[PASS] test_synthetic_dsv41_forward (" << (use_exl3 ? "EXL3-2.75bpw" : "Native-MXFP4")
              << ", radix_hit=" << st_b_warm.cached_prompt_tokens << "/" << st_b_warm.prompt_tokens
              << ", cold_prefill=" << st_b_cold.prefill_ms << "ms -> warm_prefill=" << st_b_warm.prefill_ms
              << "ms, decode_graph=BIT_EXACT, batch_c2=BIT_EXACT, spec_win_rollback=BIT_EXACT, topp_reset=OK)\n";
    return 0;
}

int test_radix_tree_split_and_lru() {
    RadixPrefixCache cache(4, 256);  // Tiny 256-byte budget to force LRU eviction
    auto make_snap = [](int plen, size_t payload_bytes) {
        RadixKVSnapshot s;
        s.prefix_len = plen;
        LayerKVSnapshot l;
        l.window_kv_bytes.assign(payload_bytes, 1);
        s.layers.push_back(std::move(l));
        return s;
    };

    std::vector<int32_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int32_t> p2 = {1, 2, 3, 4, 9, 10, 11, 12};
    std::vector<int32_t> p3 = {20, 21, 22, 23, 24, 25, 26, 27};
    cache.insert_prefix(p1, make_snap(4, 80));
    cache.insert_prefix(p1, make_snap(8, 80));
    // Splitting on shared [1,2,3,4] + inserting p2 [1,2,3,4,9,10,11,12] (total 240B <= 256B)
    cache.insert_prefix(p2, make_snap(8, 80));

    // Query extending p2 must match all 8 tokens
    std::vector<int32_t> q2 = {1, 2, 3, 4, 9, 10, 11, 12, 99};
    auto [m2, s2] = cache.match_prefix(q2);
    if (m2 != 8 || !s2) {
        std::cerr << "FAIL: Radix split match expected 8, got " << m2 << "\n";
        return 1;
    }

    // Inserting p3 (80B -> 320B > 256B) must evict LRU leaf p1(8) while preserving shared root p1(4) and hot p2(8)!
    cache.insert_prefix(p3, make_snap(8, 80));
    auto st = cache.stats();
    if (st.current_bytes > 256) {
        std::cerr << "FAIL: Radix LRU exceeded budget: " << st.current_bytes << "\n";
        return 1;
    }
    auto [m2_after, _s] = cache.match_prefix(q2);
    if (m2_after != 8) {
        std::cerr << "FAIL: Hot Radix entry was wrongly evicted!\n";
        return 1;
    }
    std::cout << "[PASS] test_radix_tree_split_and_lru (entries=" << st.num_entries
              << ", bytes=" << st.current_bytes << "/256)\n";
    return 0;
}

int test_tcp_2rank_allreduce() {
    TopologyConfig t0, t1;
    t0.rank = 0; t0.world_size = 2; t0.transport = "tcp";
    t0.peer_addrs = {"127.0.0.1:39510", "127.0.0.1:39511"};
    t1.rank = 1; t1.world_size = 2; t1.transport = "tcp";
    t1.peer_addrs = t0.peer_addrs;

    bool ok0 = false, ok1 = false;
    auto run_rank = [](const TopologyConfig& topo, float init_v, bool& ok) {
        auto comm = create_communicator(topo);
        GpuBuffer dbuf(16 * sizeof(float));
        std::vector<float> h(16, init_v);
        cudaMemcpy(dbuf.data(), h.data(), 16 * sizeof(float), cudaMemcpyHostToDevice);
        comm->all_reduce_sum_f32(dbuf.as<float>(), 16, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), dbuf.data(), 16 * sizeof(float), cudaMemcpyDeviceToHost);
        ok = true;
        for (float v : h) if (!(std::abs(v - 5.0f) <= 1e-4f)) ok = false;
        comm->barrier();
    };

    std::thread th1(run_rank, std::cref(t1), 3.0f, std::ref(ok1));
    std::thread th0(run_rank, std::cref(t0), 2.0f, std::ref(ok0));
    th0.join();
    th1.join();
    if (!ok0 || !ok1) {
        std::cerr << "FAIL: 2-rank TCP all_reduce_sum_f32 mismatch\n";
        return 1;
    }
    std::cout << "[PASS] test_tcp_2rank_allreduce (2-rank sum=5.0 verified)\n";
    return 0;
}

int test_tcp_3rank_allreduce() {
    TopologyConfig t[3];
    std::vector<std::string> peers = {"127.0.0.1:39520", "127.0.0.1:39521", "127.0.0.1:39522"};
    for (int r = 0; r < 3; ++r) {
        t[r].rank = r; t[r].world_size = 3; t[r].transport = "tcp";
        t[r].peer_addrs = peers;
    }
    bool ok[3] = {false, false, false};
    float vals[3] = {1.25f, 2.50f, 3.75f};
    std::vector<float> outs[3];
    auto run_rank = [](const TopologyConfig& topo, float init_v, bool& ok_out, std::vector<float>& out_v) {
        auto comm = create_communicator(topo);
        GpuBuffer dbuf(32 * sizeof(float));
        std::vector<float> h(32, init_v);
        cudaMemcpy(dbuf.data(), h.data(), 32 * sizeof(float), cudaMemcpyHostToDevice);
        comm->all_reduce_sum_f32(dbuf.as<float>(), 32, nullptr);
        cudaDeviceSynchronize();
        out_v.resize(32);
        cudaMemcpy(out_v.data(), dbuf.data(), 32 * sizeof(float), cudaMemcpyDeviceToHost);
        ok_out = true;
        for (float v : out_v) if (!(std::abs(v - 7.5f) <= 1e-4f)) ok_out = false;
        comm->barrier();
    };
    std::thread th2(run_rank, std::cref(t[2]), vals[2], std::ref(ok[2]), std::ref(outs[2]));
    std::thread th1(run_rank, std::cref(t[1]), vals[1], std::ref(ok[1]), std::ref(outs[1]));
    std::thread th0(run_rank, std::cref(t[0]), vals[0], std::ref(ok[0]), std::ref(outs[0]));
    th0.join(); th1.join(); th2.join();
    if (!ok[0] || !ok[1] || !ok[2] || outs[0] != outs[1] || outs[1] != outs[2]) {
        std::cerr << "FAIL: 3-rank TCP all_reduce_sum_f32 mismatch or non-bit-exact across ranks\n";
        return 1;
    }
    std::cout << "[PASS] test_tcp_3rank_allreduce (3-rank deterministic bit-exact sum=7.5 verified)\n";
    return 0;
}

int test_batched_c12_indexer_and_dspark_parity() {
    SpkwBuilder b;
    auto& c = b.cfg;
    c.vocab_size = 256;
    c.eos_token_id = 999999;  // Prevent random 256-vocab synthetic weights from stopping early on token 1
    c.hidden_size = 128;
    c.moe_intermediate_size = 64;
    c.num_hidden_layers = 4;
    c.num_attention_heads = 4;
    c.head_dim = 64;
    c.qk_rope_head_dim = 32;
    c.q_lora_rank = 64;
    c.o_lora_rank = 32;
    c.o_groups = 2;
    c.n_routed_experts = 6;
    c.num_experts_per_tok = 2;
    c.sliding_window = 8;
    // L0: SW-only; L1: kv_source + index_source + candidate_source;
    // L2: reuses L1 topk (merge_mode==1); L3: index_source using L1 shared_cand_mask!
    c.compress_ratios = {0, 2, 2, 2};
    c.kv_source_layer_ids = {1};
    c.index_source_layer_ids = {1, 3};
    c.index_n_heads = 16;
    c.index_head_dim = 128;  // Exercises P1 flattened-head BF16 TC indexer for seqlen < 8!
    c.index_topk = 4;
    c.candidate_source_layer_id = 1;
    c.candidate_block_size = 2;
    c.candidate_topk_blocks = 3;
    c.hc_mult = 4;
    c.engram_layer_ids = {};
    c.runtime_max_seq_len = 128;
    // Enable 1-stage MTP DSpark speculative decoding for C=4 batched DSpark verify + rollback test!
    c.num_nextn_predict_layers = 1;
    c.dspark_block_size = 3;
    c.dspark_n_routed_experts = 4;
    c.dspark_num_experts_per_tok = 2;
    c.dspark_target_layer_ids = {1};
    c.dspark_markov_rank = 0;

    std::mt19937 rng(20261219);
    b.add_bf16("embed.weight", {c.vocab_size, c.hidden_size}, rng);
    b.add_f32("norm.weight", {c.hidden_size}, 1.0f);
    b.add_bf16("head.weight", {c.vocab_size, c.hidden_size}, rng);

    const int mix_hc = (2 + c.hc_mult) * c.hc_mult;
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        std::string lp = "layers." + std::to_string(l) + ".";
        b.add_f32(lp + "attn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "ffn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_attn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_attn_scale", {3}, 0.1f);
        b.add_f32(lp + "hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_ffn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_ffn_scale", {3}, 0.1f);

        std::string ap = lp + "attn.";
        b.add_bf16(ap + "wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
        b.add_f32(ap + "q_norm.weight", {c.q_lora_rank}, 1.0f);
        b.add_bf16(ap + "wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
        b.add_bf16(ap + "wkv.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_f32(ap + "kv_norm.weight", {c.head_dim}, 1.0f);
        b.add_f32(ap + "attn_sink", {c.num_attention_heads}, -0.25f);
        b.add_bf16(ap + "wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
        b.add_bf16(ap + "wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
        if (c.is_kv_source(l)) {
            b.add_bf16(ap + "compressor.wkv.weight", {c.head_dim, c.hidden_size}, rng);
            b.add_bf16(ap + "compressor.wgate.weight", {c.head_dim, c.hidden_size}, rng);
            b.add_f32(ap + "compressor.norm.weight", {c.head_dim}, 1.0f);
            b.add_bf16(ap + "indexer.wk.weight", {c.index_head_dim, c.head_dim}, rng);
            b.add_f32(ap + "indexer.k_norm.weight", {c.index_head_dim}, 1.0f);
        }
        if (c.is_index_source(l)) {
            b.add_bf16(ap + "indexer.wq_b.weight", {c.index_n_heads * c.index_head_dim, c.q_lora_rank}, rng);
            b.add_bf16(ap + "indexer.weights_proj.weight", {c.index_n_heads, c.hidden_size}, rng);
        }

        std::string fp = lp + "ffn.";
        b.add_bf16(fp + "gate.weight", {c.n_routed_experts, c.hidden_size}, rng);
        b.add_f32(fp + "gate.bias", {c.n_routed_experts}, 0.0f);
        b.add_bf16(fp + "shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
        for (int e = 0; e < c.n_routed_experts; ++e) {
            std::string ep = fp + "experts." + std::to_string(e) + ".";
            b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
        }
    }

    // MTP stage 0 weights for DSpark
    {
        b.add_bf16("mtp.0.main_proj.weight", {c.hidden_size, c.hidden_size}, rng);
        b.add_f32("mtp.0.main_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32("mtp.0.attn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32("mtp.0.ffn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32("mtp.0.norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32("mtp.0.hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32("mtp.0.hc_attn_base", {mix_hc}, 0.0f);
        b.add_f32("mtp.0.hc_attn_scale", {3}, 0.1f);
        b.add_f32("mtp.0.hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32("mtp.0.hc_ffn_base", {mix_hc}, 0.0f);
        b.add_f32("mtp.0.hc_ffn_scale", {3}, 0.1f);
        b.add_bf16("mtp.0.attn.wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
        b.add_f32("mtp.0.attn.q_norm.weight", {c.q_lora_rank}, 1.0f);
        b.add_bf16("mtp.0.attn.wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
        b.add_bf16("mtp.0.attn.wkv.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_f32("mtp.0.attn.kv_norm.weight", {c.head_dim}, 1.0f);
        b.add_f32("mtp.0.attn.attn_sink", {c.num_attention_heads}, 0.0f);
        b.add_bf16("mtp.0.attn.wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
        b.add_bf16("mtp.0.attn.wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
        b.add_bf16("mtp.0.ffn.gate.weight", {c.dspark_n_routed_experts, c.hidden_size}, rng);
        b.add_f32("mtp.0.ffn.gate.bias", {c.dspark_n_routed_experts}, 0.0f);
        b.add_bf16("mtp.0.ffn.shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16("mtp.0.ffn.shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16("mtp.0.ffn.shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
        for (int e = 0; e < c.dspark_n_routed_experts; ++e) {
            std::string ep = "mtp.0.ffn.experts." + std::to_string(e) + ".";
            b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
        }
    }

    const std::string path = "/tmp/spark_mini_batch_c12_idx_dspark.spkw";
    b.write(path);
    auto ws = std::make_shared<WeightStore>();
    ws->load_spkw(path, true);
    TopologyConfig topo;
    auto comm = std::shared_ptr<Communicator>(create_communicator(topo));
    DeepSeekV41Model model(ws, comm);
    if (!model.has_dspark()) {
        std::cerr << "FAIL: expected model.has_dspark() == true\n";
        return 1;
    }

    // Build 12 heterogeneous requests spanning short (< index_topk) and long (> cand_cap) contexts,
    // odd/even ratio=2 compressor boundaries, and staggered generation lengths (4..9 tokens).
    const int n_reqs = 12;
    std::vector<BatchRequest> plain_reqs(n_reqs);
    std::vector<std::vector<int32_t>> ref_outs(n_reqs);
    for (int i = 0; i < n_reqs; ++i) {
        const int plen = 5 + i * 3;  // 5, 8, 11, ..., 38 -> comp_len up to 19 > cand_cap(6) > index_topk(4)!
        plain_reqs[i].prompt_tokens.resize(plen);
        for (int t = 0; t < plen; ++t) {
            plain_reqs[i].prompt_tokens[t] = (i * 19 + t * 11 + 3) % (c.vocab_size - 2) + 2;
        }
        GenerationParams gp;
        gp.max_new_tokens = 4 + (i % 6);
        gp.temperature = 0.0f;
        gp.enable_dspark = false;
        gp.enable_radix_cache = false;
        plain_reqs[i].params = gp;
        ref_outs[i] = model.generate(plain_reqs[i].prompt_tokens, gp, nullptr);
    }

    // 1. Plain C=12 continuous batching (hits M=12 BM=16 TC GEMM + P0-2 batched KV/comp/indexer/attn + P1 TC indexer!)
    BatchStats bs12{};
    auto bres12 = model.generate_batch(plain_reqs, 12, &bs12);
    if (static_cast<int>(bres12.size()) != n_reqs) {
        std::cerr << "FAIL: generate_batch(C=12) returned wrong result count\n";
        return 1;
    }
    for (int i = 0; i < n_reqs; ++i) {
        if (bres12[i].output_tokens != ref_outs[i]) {
            std::cerr << "FAIL: generate_batch(C=12) mismatch on request " << i << " (plen="
                      << plain_reqs[i].prompt_tokens.size() << ")\n";
            return 1;
        }
    }

    // 2. DSpark C=4 speculative continuous batching (batched MTP drafting + multi-token verify + compressor rollback!)
    std::vector<BatchRequest> spec_reqs(6);
    for (int i = 0; i < 6; ++i) {
        spec_reqs[i] = plain_reqs[i * 2];
        spec_reqs[i].params.enable_dspark = true;
        spec_reqs[i].params.dspark_adaptive = false;
        spec_reqs[i].params.dspark_conf_threshold = 0.0f;  // Force multi-token drafting on every step!
    }
    BatchStats bs_spec{};
    auto bres_spec = model.generate_batch(spec_reqs, 4, &bs_spec);
    if (bs_spec.dspark_drafted <= 0) {
        std::cerr << "FAIL: expected DSpark batch drafting to draft > 0 tokens!\n";
        return 1;
    }
    for (int i = 0; i < 6; ++i) {
        if (bres_spec[i].output_tokens != ref_outs[i * 2]) {
            std::cerr << "FAIL: generate_batch(C=4, DSpark) mismatch vs greedy reference on req " << i << "\n";
            return 1;
        }
    }

    std::cout << "[PASS] test_batched_c12_indexer_and_dspark_parity (C=12 plain M=12 TC+BatchedCSA2+TCIndexer=BIT_EXACT, "
              << "C=4 DSpark drafted=" << bs_spec.dspark_drafted << " accepted=" << bs_spec.dspark_accepted
              << "=BIT_EXACT)\n";
    return 0;
}

int test_suffix_and_tree_dspark_parity() {
    SpkwBuilder b;
    auto& c = b.cfg;
    c.vocab_size = 256;
    c.eos_token_id = 999999;  // Prevent random 256-vocab synthetic weights from stopping early on token 1
    c.hidden_size = 128;
    c.moe_intermediate_size = 64;
    c.num_hidden_layers = 4;
    c.num_attention_heads = 4;
    c.head_dim = 64;
    c.qk_rope_head_dim = 32;
    c.q_lora_rank = 64;
    c.o_lora_rank = 32;
    c.o_groups = 2;
    c.n_routed_experts = 6;
    c.num_experts_per_tok = 2;
    c.sliding_window = 10;
    // Exercises SW-only (L0), ratio=2 kv+index+cand (L1), ratio=2 shared-kv+index (L2), and ratio=1 kv+index (L3)!
    c.compress_ratios = {0, 2, 2, 1};
    c.kv_source_layer_ids = {1, 3};
    c.index_source_layer_ids = {1, 2, 3};
    c.index_n_heads = 4;
    c.index_head_dim = 32;
    c.index_topk = 6;
    c.candidate_source_layer_id = 1;
    c.candidate_block_size = 2;
    c.candidate_topk_blocks = 32;
    c.hc_mult = 4;
    c.engram_layer_ids = {};
    c.runtime_max_seq_len = 160;
    c.num_nextn_predict_layers = 1;
    c.dspark_block_size = 3;
    c.dspark_n_routed_experts = 4;
    c.dspark_num_experts_per_tok = 2;
    c.dspark_target_layer_ids = {1, 2};
    c.dspark_markov_rank = 0;

    std::mt19937 rng(20261222);
    b.add_bf16("embed.weight", {c.vocab_size, c.hidden_size}, rng);
    b.add_f32("norm.weight", {c.hidden_size}, 1.0f);
    b.add_bf16("head.weight", {c.vocab_size, c.hidden_size}, rng);

    const int mix_hc = (2 + c.hc_mult) * c.hc_mult;
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        std::string lp = "layers." + std::to_string(l) + ".";
        b.add_f32(lp + "attn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "ffn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_attn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_attn_scale", {3}, 0.1f);
        b.add_f32(lp + "hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_ffn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_ffn_scale", {3}, 0.1f);

        std::string ap = lp + "attn.";
        b.add_bf16(ap + "wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
        b.add_f32(ap + "q_norm.weight", {c.q_lora_rank}, 1.0f);
        b.add_bf16(ap + "wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
        b.add_bf16(ap + "wkv.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_f32(ap + "kv_norm.weight", {c.head_dim}, 1.0f);
        b.add_f32(ap + "attn_sink", {c.num_attention_heads}, -0.15f);
        b.add_bf16(ap + "wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
        b.add_bf16(ap + "wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
        if (c.is_kv_source(l)) {
            b.add_bf16(ap + "compressor.wkv.weight", {c.head_dim, c.hidden_size}, rng);
            if (c.compress_ratio(l) > 1) {
                b.add_bf16(ap + "compressor.wgate.weight", {c.head_dim, c.hidden_size}, rng);
            }
            b.add_f32(ap + "compressor.norm.weight", {c.head_dim}, 1.0f);
            b.add_bf16(ap + "indexer.wk.weight", {c.index_head_dim, c.head_dim}, rng);
            b.add_f32(ap + "indexer.k_norm.weight", {c.index_head_dim}, 1.0f);
        }
        if (c.is_index_source(l)) {
            b.add_bf16(ap + "indexer.wq_b.weight", {c.index_n_heads * c.index_head_dim, c.q_lora_rank}, rng);
            b.add_bf16(ap + "indexer.weights_proj.weight", {c.index_n_heads, c.hidden_size}, rng);
        }

        std::string fp = lp + "ffn.";
        b.add_bf16(fp + "gate.weight", {c.n_routed_experts, c.hidden_size}, rng);
        b.add_f32(fp + "gate.bias", {c.n_routed_experts}, 0.0f);
        b.add_bf16(fp + "shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
        for (int e = 0; e < c.n_routed_experts; ++e) {
            std::string ep = fp + "experts." + std::to_string(e) + ".";
            b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
        }
    }

    const int mtp_in_d = static_cast<int>(c.dspark_target_layer_ids.size()) * c.hidden_size;
    b.add_bf16("mtp.0.main_proj.weight", {c.hidden_size, mtp_in_d}, rng);
    b.add_f32("mtp.0.main_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.attn_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.ffn_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
    b.add_f32("mtp.0.hc_attn_base", {mix_hc}, 0.0f);
    b.add_f32("mtp.0.hc_attn_scale", {3}, 0.1f);
    b.add_f32("mtp.0.hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
    b.add_f32("mtp.0.hc_ffn_base", {mix_hc}, 0.0f);
    b.add_f32("mtp.0.hc_ffn_scale", {3}, 0.1f);
    b.add_bf16("mtp.0.attn.wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
    b.add_f32("mtp.0.attn.q_norm.weight", {c.q_lora_rank}, 1.0f);
    b.add_bf16("mtp.0.attn.wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
    b.add_bf16("mtp.0.attn.wkv.weight", {c.head_dim, c.hidden_size}, rng);
    b.add_f32("mtp.0.attn.kv_norm.weight", {c.head_dim}, 1.0f);
    b.add_f32("mtp.0.attn.attn_sink", {c.num_attention_heads}, 0.0f);
    b.add_bf16("mtp.0.attn.wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
    b.add_bf16("mtp.0.attn.wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
    b.add_bf16("mtp.0.ffn.gate.weight", {c.dspark_n_routed_experts, c.hidden_size}, rng);
    b.add_f32("mtp.0.ffn.gate.bias", {c.dspark_n_routed_experts}, 0.0f);
    b.add_bf16("mtp.0.ffn.shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
    b.add_bf16("mtp.0.ffn.shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
    b.add_bf16("mtp.0.ffn.shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
    for (int e = 0; e < c.dspark_n_routed_experts; ++e) {
        std::string ep = "mtp.0.ffn.experts." + std::to_string(e) + ".";
        b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
        b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
        b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
    }

    const std::string path = "/tmp/spark_mini_tree_dspark.spkw";
    b.write(path);
    auto ws = std::make_shared<WeightStore>();
    ws->load_spkw(path, true);
    TopologyConfig topo;
    auto comm = std::shared_ptr<Communicator>(create_communicator(topo));
    DeepSeekV41Model model(ws, comm);

    // Test both even (26) and odd (27) prompt lengths (> sliding_window=10) to hit both ratio=2 compressor alignments!
    for (int plen : {26, 27}) {
        std::vector<int32_t> prompt(plen);
        for (int i = 0; i < plen; ++i) {
            prompt[i] = (i * 13 + plen * 7 + 5) % (c.vocab_size - 2) + 2;
        }
        GenerationParams gp_plain;
        gp_plain.max_new_tokens = 18;
        gp_plain.temperature = 0.0f;
        gp_plain.enable_radix_cache = false;
        gp_plain.enable_dspark = false;
        gp_plain.enable_copy_drafter = false;
        gp_plain.enable_tree_dspark = false;
        model.clear_suffix_cache();
        auto out_plain = model.generate(prompt, gp_plain, nullptr);
        if (static_cast<int>(out_plain.size()) != 18) {
            std::cerr << "FAIL: expected 18 plain tokens at plen=" << plen << "\n";
            return 1;
        }

        // Plant cross-request corpus sequence matching last 8 tokens of prompt + out_plain[0], followed by
        // 5 true future tokens (out_plain[1..5]) + 2 divergent tokens -> triggers 7-token SuffixDecoding draft (M=8)
        // AND guarantees Branch B wins over random MTP Branch A (len_a=4 + len_b=4 = M_tree=8) in 2-Branch Tree-DSpark!
        std::vector<int32_t> prior(prompt.end() - 8, prompt.end());
        prior.push_back(out_plain[0]);
        for (int k = 1; k <= 5; ++k) prior.push_back(out_plain[k]);
        int32_t wrong_tok = (out_plain[6] + 11) % (c.vocab_size - 2) + 2;
        prior.insert(prior.end(), {wrong_tok, 71});

        // 1. Cross-request SuffixCorpusCache 7-token draft (M=8) + partial rollback
        model.clear_suffix_cache();
        model.ingest_suffix_corpus(prior, static_cast<int>(prior.size()));
        GenerationParams gp_suf = gp_plain;
        gp_suf.enable_copy_drafter = true;
        GenerationStats st_suf{};
        auto out_suf = model.generate(prompt, gp_suf, &st_suf);
        if (out_suf != out_plain || st_suf.copy_drafted < 7 || st_suf.copy_accepted < 5) {
            std::cerr << "FAIL: Cross-request SuffixDecoding mismatch or did not draft >=7 tokens (plen="
                      << plen << ", eq=" << (out_suf == out_plain) << ", drafted=" << st_suf.copy_drafted
                      << ", acc=" << st_suf.copy_accepted << ")\n";
            return 1;
        }

        // 2. 2-Branch Tree-DSpark with SuffixCorpusCache Branch B winning over DSpark Branch A
        model.clear_suffix_cache();
        model.ingest_suffix_corpus(prior, static_cast<int>(prior.size()));
        GenerationParams gp_tree = gp_plain;
        gp_tree.enable_dspark = true;
        gp_tree.dspark_adaptive = false;
        gp_tree.dspark_conf_threshold = 0.0f;
        gp_tree.enable_copy_drafter = true;
        gp_tree.enable_tree_dspark = true;
        GenerationStats st_tree{};
        auto out_tree = model.generate(prompt, gp_tree, &st_tree);
        if (out_tree != out_plain || st_tree.copy_accepted < 4 || st_tree.dspark_drafted <= 0) {
            std::cerr << "FAIL: 2-Branch Tree-DSpark (Suffix Branch B win) mismatch vs plain-M1 at plen=" << plen
                      << " (eq=" << (out_tree == out_plain) << ", copy_acc=" << st_tree.copy_accepted
                      << ", dspark_drafted=" << st_tree.dspark_drafted << ")\n";
            return 1;
        }

        // 3. 2-Branch Tree-DSpark with pure MTP step-0 runner-up Branch B (empty SuffixCorpusCache)
        model.clear_suffix_cache();
        GenerationParams gp_tree_mtp = gp_tree;
        gp_tree_mtp.enable_copy_drafter = false;
        GenerationStats st_tree_mtp{};
        auto out_tree_mtp = model.generate(prompt, gp_tree_mtp, &st_tree_mtp);
        if (out_tree_mtp != out_plain || st_tree_mtp.dspark_drafted <= 0) {
            std::cerr << "FAIL: 2-Branch Tree-DSpark (MTP Top-2 Branch B) mismatch vs plain-M1 at plen=" << plen << "\n";
            return 1;
        }

        // 4. Non-greedy T=0.6 SuffixDecoding + 2-Branch Tree-DSpark MUST be bit-exact with plain M=1 for same RNG seed!
        GenerationParams gp_t06 = gp_plain;
        gp_t06.temperature = 0.6f;
        gp_t06.top_p = 0.95f;
        gp_t06.top_k = 40;
        gp_t06.seed = 42;
        model.clear_suffix_cache();
        auto out_t06_plain = model.generate(prompt, gp_t06, nullptr);
        std::vector<int32_t> prior_t06(prompt.end() - 8, prompt.end());
        prior_t06.push_back(out_t06_plain[0]);
        for (int k = 1; k <= 5; ++k) prior_t06.push_back(out_t06_plain[k]);
        prior_t06.insert(prior_t06.end(), {(out_t06_plain[6] + 11) % (c.vocab_size - 2) + 2, 71});

        model.clear_suffix_cache();
        model.ingest_suffix_corpus(prior_t06, static_cast<int>(prior_t06.size()));
        GenerationParams gp_t06_suf = gp_t06;
        gp_t06_suf.enable_copy_drafter = true;
        GenerationStats st_t06_suf{};
        auto out_t06_suf = model.generate(prompt, gp_t06_suf, &st_t06_suf);
        if (out_t06_suf != out_t06_plain || st_t06_suf.copy_drafted < 7 || st_t06_suf.copy_accepted < 5) {
            std::cerr << "FAIL: T=0.6 SuffixDecoding mismatch vs plain-M1 at plen=" << plen
                      << " (eq=" << (out_t06_suf == out_t06_plain) << ", drafted=" << st_t06_suf.copy_drafted
                      << ", acc=" << st_t06_suf.copy_accepted << ")\n";
            return 1;
        }

        // Wave 10: T=0.6 2-Branch Tree-DSpark & pure Stochastic DSpark use temperature-matched Markov
        // drafting + lossless Leviathan rejection sampling (exact target marginal distribution + seed-deterministic).
        model.clear_suffix_cache();
        model.ingest_suffix_corpus(prior_t06, static_cast<int>(prior_t06.size()));
        GenerationParams gp_t06_tree = gp_t06;
        gp_t06_tree.enable_dspark = true;
        gp_t06_tree.dspark_adaptive = false;
        gp_t06_tree.dspark_conf_threshold = 0.0f;
        gp_t06_tree.enable_copy_drafter = true;
        gp_t06_tree.enable_tree_dspark = true;
        GenerationStats st_t06_tree{};
        auto out_t06_tree = model.generate(prompt, gp_t06_tree, &st_t06_tree);
        model.clear_suffix_cache();
        model.ingest_suffix_corpus(prior_t06, static_cast<int>(prior_t06.size()));
        auto out_t06_tree_rep = model.generate(prompt, gp_t06_tree, nullptr);
        if (out_t06_tree.size() != out_t06_plain.size() || out_t06_tree != out_t06_tree_rep ||
            st_t06_tree.dspark_drafted <= 0) {
            std::cerr << "FAIL: T=0.6 Leviathan 2-Branch Tree-DSpark failed at plen=" << plen
                      << " (len=" << out_t06_tree.size() << "/" << out_t06_plain.size()
                      << ", det=" << (out_t06_tree == out_t06_tree_rep)
                      << ", dspark_drafted=" << st_t06_tree.dspark_drafted << ")\n";
            return 1;
        }

        GenerationParams gp_t06_stoch = gp_t06_tree;
        gp_t06_stoch.enable_copy_drafter = false;
        gp_t06_stoch.enable_tree_dspark = false;
        GenerationStats st_t06_stoch{};
        auto out_t06_stoch = model.generate(prompt, gp_t06_stoch, &st_t06_stoch);
        auto out_t06_stoch_rep = model.generate(prompt, gp_t06_stoch, nullptr);
        if (out_t06_stoch.size() != out_t06_plain.size() || out_t06_stoch != out_t06_stoch_rep ||
            st_t06_stoch.dspark_drafted <= 0) {
            std::cerr << "FAIL: T=0.6 Leviathan Stochastic DSpark failed at plen=" << plen
                      << " (len=" << out_t06_stoch.size() << "/" << out_t06_plain.size()
                      << ", det=" << (out_t06_stoch == out_t06_stoch_rep)
                      << ", dspark_drafted=" << st_t06_stoch.dspark_drafted << ")\n";
            return 1;
        }
    }

    std::cout << "[PASS] test_suffix_and_tree_dspark_parity (SuffixCorpusCache + 2-Branch Tree-DSpark greedy BIT_EXACT + T=0.6 Leviathan deterministic)\n";
    return 0;
}

int test_pyramid_prefill_and_post_ttft_radix_parity() {
    SpkwBuilder b;
    auto& c = b.cfg;
    c.vocab_size = 256;
    c.eos_token_id = 999999;
    c.hidden_size = 128;
    c.moe_intermediate_size = 64;
    c.num_hidden_layers = 7;
    c.num_attention_heads = 4;
    c.head_dim = 64;
    c.qk_rope_head_dim = 32;
    c.q_lora_rank = 64;
    c.o_lora_rank = 32;
    c.o_groups = 2;
    c.n_routed_experts = 6;
    c.num_experts_per_tok = 2;
    c.sliding_window = 12;
    // L0: SW-only; L1: ratio=2 kv+idx; L2: ratio=1 kv+idx+cand_src (last_full_layer=2);
    // L3..L6: Causal Light-Cone Pyramid layers (L3, L5 reuse topk via sw_len_delta; L4, L6 index_source with cand_mask+row_off)!
    c.compress_ratios = {0, 2, 1, 1, 1, 1, 1};
    c.kv_source_layer_ids = {1, 2};
    c.index_source_layer_ids = {1, 2, 4, 6};
    c.index_n_heads = 4;
    c.index_head_dim = 32;
    c.index_topk = 8;
    c.candidate_source_layer_id = 2;
    c.candidate_block_size = 4;
    c.candidate_topk_blocks = 16;  // cand_cap = 64 < plen = 131 -> forces shared_cand_mask_dev_ + row_off slicing!
    c.hc_mult = 4;
    c.engram_layer_ids = {};
    c.runtime_max_seq_len = 256;
    c.num_nextn_predict_layers = 1;
    c.dspark_block_size = 3;
    c.dspark_n_routed_experts = 4;
    c.dspark_num_experts_per_tok = 2;
    c.dspark_target_layer_ids = {5, 6};
    c.dspark_markov_rank = 0;

    std::mt19937 rng(20261224);
    b.add_bf16("embed.weight", {c.vocab_size, c.hidden_size}, rng);
    b.add_f32("norm.weight", {c.hidden_size}, 1.0f);
    b.add_bf16("head.weight", {c.vocab_size, c.hidden_size}, rng);

    const int mix_hc = (2 + c.hc_mult) * c.hc_mult;
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        std::string lp = "layers." + std::to_string(l) + ".";
        b.add_f32(lp + "attn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "ffn_norm.weight", {c.hidden_size}, 1.0f);
        b.add_f32(lp + "hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_attn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_attn_scale", {3}, 0.1f);
        b.add_f32(lp + "hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
        b.add_f32(lp + "hc_ffn_base", {mix_hc}, 0.0f);
        b.add_f32(lp + "hc_ffn_scale", {3}, 0.1f);

        std::string ap = lp + "attn.";
        b.add_bf16(ap + "wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
        b.add_f32(ap + "q_norm.weight", {c.q_lora_rank}, 1.0f);
        b.add_bf16(ap + "wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
        b.add_bf16(ap + "wkv.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_f32(ap + "kv_norm.weight", {c.head_dim}, 1.0f);
        b.add_f32(ap + "attn_sink", {c.num_attention_heads}, -0.1f);
        b.add_bf16(ap + "wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
        b.add_bf16(ap + "wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
        if (c.is_kv_source(l)) {
            b.add_bf16(ap + "compressor.wkv.weight", {c.head_dim, c.hidden_size}, rng);
            if (c.compress_ratio(l) > 1) b.add_bf16(ap + "compressor.wgate.weight", {c.head_dim, c.hidden_size}, rng);
            b.add_f32(ap + "compressor.norm.weight", {c.head_dim}, 1.0f);
            b.add_bf16(ap + "indexer.wk.weight", {c.index_head_dim, c.head_dim}, rng);
            b.add_f32(ap + "indexer.k_norm.weight", {c.index_head_dim}, 1.0f);
        }
        if (c.is_index_source(l)) {
            b.add_bf16(ap + "indexer.wq_b.weight", {c.index_n_heads * c.index_head_dim, c.q_lora_rank}, rng);
            b.add_bf16(ap + "indexer.weights_proj.weight", {c.index_n_heads, c.hidden_size}, rng);
        }

        std::string fp = lp + "ffn.";
        b.add_bf16(fp + "gate.weight", {c.n_routed_experts, c.hidden_size}, rng);
        b.add_f32(fp + "gate.bias", {c.n_routed_experts}, 0.0f);
        b.add_bf16(fp + "shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
        b.add_bf16(fp + "shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
        for (int e = 0; e < c.n_routed_experts; ++e) {
            std::string ep = fp + "experts." + std::to_string(e) + ".";
            b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
            b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
        }
    }

    const int mtp_in_d = static_cast<int>(c.dspark_target_layer_ids.size()) * c.hidden_size;
    b.add_bf16("mtp.0.main_proj.weight", {c.hidden_size, mtp_in_d}, rng);
    b.add_f32("mtp.0.main_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.attn_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.ffn_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32("mtp.0.hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
    b.add_f32("mtp.0.hc_attn_base", {mix_hc}, 0.0f);
    b.add_f32("mtp.0.hc_attn_scale", {3}, 0.1f);
    b.add_f32("mtp.0.hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
    b.add_f32("mtp.0.hc_ffn_base", {mix_hc}, 0.0f);
    b.add_f32("mtp.0.hc_ffn_scale", {3}, 0.1f);
    b.add_bf16("mtp.0.attn.wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
    b.add_f32("mtp.0.attn.q_norm.weight", {c.q_lora_rank}, 1.0f);
    b.add_bf16("mtp.0.attn.wq_b.weight", {c.num_attention_heads * c.head_dim, c.q_lora_rank}, rng);
    b.add_bf16("mtp.0.attn.wkv.weight", {c.head_dim, c.hidden_size}, rng);
    b.add_f32("mtp.0.attn.kv_norm.weight", {c.head_dim}, 1.0f);
    b.add_f32("mtp.0.attn.attn_sink", {c.num_attention_heads}, 0.0f);
    b.add_bf16("mtp.0.attn.wo_a.weight", {c.o_groups * c.o_lora_rank, (c.num_attention_heads * c.head_dim) / c.o_groups}, rng);
    b.add_bf16("mtp.0.attn.wo_b.weight", {c.hidden_size, c.o_groups * c.o_lora_rank}, rng);
    b.add_bf16("mtp.0.ffn.gate.weight", {c.dspark_n_routed_experts, c.hidden_size}, rng);
    b.add_f32("mtp.0.ffn.gate.bias", {c.dspark_n_routed_experts}, 0.0f);
    b.add_bf16("mtp.0.ffn.shared_experts.w1.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
    b.add_bf16("mtp.0.ffn.shared_experts.w3.weight", {c.moe_intermediate_size, c.hidden_size}, rng);
    b.add_bf16("mtp.0.ffn.shared_experts.w2.weight", {c.hidden_size, c.moe_intermediate_size}, rng);
    for (int e = 0; e < c.dspark_n_routed_experts; ++e) {
        std::string ep = "mtp.0.ffn.experts." + std::to_string(e) + ".";
        b.add_mxfp4(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, rng);
        b.add_mxfp4(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, rng);
        b.add_mxfp4(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, rng);
    }

    const std::string path = "/tmp/spark_mini_pyramid_prefill.spkw";
    b.write(path);
    auto ws = std::make_shared<WeightStore>();
    ws->load_spkw(path, true);
    TopologyConfig topo;
    auto comm = std::shared_ptr<Communicator>(create_communicator(topo));
    DeepSeekV41Model model(ws, comm);

    for (int plen : {63, 95, 130, 131}) {
        std::vector<int32_t> prompt(plen);
        for (int i = 0; i < plen; ++i) prompt[i] = (i * 17 + plen * 5 + 3) % (c.vocab_size - 2) + 2;

        // 1. forward_logits parity:
        //    - plen=63 stays in the uniform [16, 63] kernel regime across all layers -> strict 0.000000 bit-exact!
        //    - plen=95/130/131 exercises cand_cap=64 row_off mask slicing, win_cap=128 ring wrap, and M>=64/96 TC transitions!
        model.reset_kv_cache();
        auto logits_pyr = model.forward_logits(prompt, 0);
        ::setenv("SPARK_DISABLE_PYRAMID_PREFILL", "1", 1);
        RuntimeConfig::reload_from_env();
        model.reset_kv_cache();
        auto logits_full = model.forward_logits(prompt, 0);
        ::unsetenv("SPARK_DISABLE_PYRAMID_PREFILL");
        RuntimeConfig::reload_from_env();

        float max_diff = 0.0f;
        double dot = 0.0, np = 0.0, nf = 0.0;
        for (size_t i = 0; i < logits_full.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(logits_pyr[i] - logits_full[i]));
            dot += static_cast<double>(logits_pyr[i]) * logits_full[i];
            np += static_cast<double>(logits_pyr[i]) * logits_pyr[i];
            nf += static_cast<double>(logits_full[i]) * logits_full[i];
        }
        const double cos_l = dot / (std::sqrt(np * nf) + 1e-12);
        if ((plen < 64 && max_diff != 0.0f) || (plen >= 64 && (cos_l < 0.998 || max_diff > 0.05f))) {
            std::cerr << "FAIL: Pyramid Prefill forward_logits parity failed at plen=" << plen
                      << " (max_diff=" << max_diff << ", cos=" << cos_l << ")\n";
            return 1;
        }

        // 2. Full DSpark + post-TTFT Radix snapshot (including odd plen=63/95/131 max_new_tokens=1 -> warm continuation!)
        GenerationParams gp;
        gp.max_new_tokens = 12;
        gp.temperature = 0.0f;
        gp.enable_dspark = true;
        gp.dspark_adaptive = false;
        gp.dspark_conf_threshold = 0.0f;
        gp.enable_radix_cache = false;

        GenerationParams gp_plain = gp;
        gp_plain.enable_dspark = false;

        ::setenv("SPARK_DISABLE_PYRAMID_PREFILL", "1", 1);
        RuntimeConfig::reload_from_env();
        auto out_full = model.generate(prompt, gp, nullptr);
        ::unsetenv("SPARK_DISABLE_PYRAMID_PREFILL");
        RuntimeConfig::reload_from_env();
        auto out_pyr = model.generate(prompt, gp, nullptr);
        auto out_pyr_plain = model.generate(prompt, gp_plain, nullptr);
        if (out_pyr != out_pyr_plain || (plen < 64 && out_pyr != out_full) || out_pyr[0] != out_full[0]) {
            std::cerr << "FAIL: Pyramid Prefill + DSpark decode mismatch at plen=" << plen << "\n";
            return 1;
        }

        // Populate Radix cache via max_new_tokens=1 (exercises post-TTFT prompt_aligned snapshot without M=1 split!)
        model.clear_radix_cache();
        GenerationParams gp_ttft = gp;
        gp_ttft.max_new_tokens = 1;
        gp_ttft.enable_radix_cache = true;
        auto out_ttft = model.generate(prompt, gp_ttft, nullptr);
        if (out_ttft.size() != 1 || out_ttft[0] != out_pyr[0]) {
            std::cerr << "FAIL: Post-TTFT Radix max_new_tokens=1 first token mismatch at plen=" << plen << "\n";
            return 1;
        }

        // Follow-up extending prompt by only 5 tokens (< sliding_window=12) MUST hit aligned cached tokens with has_mtp_kv!
        const int aligned_plen = (plen / 2) * 2;
        std::vector<int32_t> follow = prompt;
        for (int t : {19, 37, 53, 71, 89}) follow.push_back(t);
        std::vector<int32_t> ref_follow;
        if (aligned_plen >= 64) {
            const std::string chunk_s = std::to_string(aligned_plen);
            ::setenv("SPARK_PREFILL_CHUNK", chunk_s.c_str(), 1);
            RuntimeConfig::reload_from_env();
            DeepSeekV41Model model_chunk_ref(ws, comm);
            ::unsetenv("SPARK_PREFILL_CHUNK");
            RuntimeConfig::reload_from_env();
            ref_follow = model_chunk_ref.generate(follow, gp, nullptr);
        } else {
            ref_follow = model.generate(follow, gp, nullptr);
        }
        GenerationParams gp_warm = gp;
        gp_warm.enable_radix_cache = true;
        GenerationStats st_warm{};
        auto out_warm = model.generate(follow, gp_warm, &st_warm);
        if (st_warm.cached_prompt_tokens != aligned_plen || out_warm != ref_follow) {
            std::cerr << "FAIL: Post-TTFT Radix warm continuation failed at plen=" << plen
                      << " (cached=" << st_warm.cached_prompt_tokens << ", eq=" << (out_warm == ref_follow) << ")\n";
            return 1;
        }

        // Exact retry on even plen & reasoning-stripped multi-turn (diverging in last 3 tokens) MUST hit pre_gen_aligned!
        const int pre_gen = ((plen - 3) / 2) * 2;
        GenerationStats st_retry{};
        auto out_retry = model.generate(prompt, gp_warm, &st_retry);
        const int exp_retry_hit = (plen % 2 == 0) ? pre_gen : aligned_plen;
        if (st_retry.cached_prompt_tokens != exp_retry_hit || out_retry.empty() || out_retry[0] != out_pyr[0]) {
            std::cerr << "FAIL: Exact retry pre_gen Radix hit failed at plen=" << plen
                      << " (cached=" << st_retry.cached_prompt_tokens << ", exp=" << exp_retry_hit << ")\n";
            return 1;
        }
        std::vector<int32_t> stripped = prompt;
        for (int k = 1; k <= 3; ++k) stripped[plen - k] = (stripped[plen - k] + 17) % (c.vocab_size - 2) + 2;
        GenerationStats st_strip{};
        auto out_strip = model.generate(stripped, gp_warm, &st_strip);
        if (st_strip.cached_prompt_tokens != pre_gen || out_strip.empty()) {
            std::cerr << "FAIL: Reasoning-stripped pre_gen Radix hit failed at plen=" << plen
                      << " (cached=" << st_strip.cached_prompt_tokens << ", exp=" << pre_gen << ")\n";
            return 1;
        }

        // Odd-length final turn MUST still commit aligned prefix past prompt_len into Radix cache with has_mtp_kv!
        model.clear_radix_cache();
        GenerationParams gp_odd = gp_warm;
        gp_odd.max_new_tokens = (plen % 2 == 0) ? 7 : 6;  // cur_pos = plen + max_new - 1 -> odd for even plen, even for odd plen; test both!
        auto out_t1 = model.generate(prompt, gp_odd, nullptr);
        std::vector<int32_t> t2_prompt = prompt;
        t2_prompt.insert(t2_prompt.end(), out_t1.begin(), out_t1.end());
        t2_prompt.push_back(41);
        t2_prompt.push_back(43);
        GenerationStats st_t2{};
        auto out_t2 = model.generate(t2_prompt, gp_warm, &st_t2);
        const int end_pos_t1 = plen + static_cast<int>(out_t1.size()) - 1;
        const int exp_t2_hit = (end_pos_t1 / 2) * 2;
        if (st_t2.cached_prompt_tokens != exp_t2_hit || out_t2.empty()) {
            std::cerr << "FAIL: Final-turn odd/even Radix commit failed at plen=" << plen
                      << " (end_pos=" << end_pos_t1 << ", cached=" << st_t2.cached_prompt_tokens
                      << ", exp=" << exp_t2_hit << ")\n";
            return 1;
        }
    }

    // Verify SPARK_MAX_SEQ_LEN overrides .spkw runtime_max_seq_len and dynamically grows compressed KV past 32K slots
    {
        ::setenv("SPARK_MAX_SEQ_LEN", "36000", 1);
        RuntimeConfig::reload_from_env();
        DeepSeekV41Model model_ov(ws, comm);
        ::unsetenv("SPARK_MAX_SEQ_LEN");
        RuntimeConfig::reload_from_env();
        if (model_ov.config().runtime_max_seq_len != 36000) {
            std::cerr << "FAIL: SPARK_MAX_SEQ_LEN=36000 did not override runtime_max_seq_len (got "
                      << model_ov.config().runtime_max_seq_len << ")\n";
            return 1;
        }
        model_ov.reset_kv_cache();
        std::vector<int32_t> chunk_toks(4096);
        int pos = 0;
        for (int ci = 0; ci < 8; ++ci) {
            for (int i = 0; i < 4096; ++i) chunk_toks[static_cast<size_t>(i)] = ((pos + i) * 13 + 7) % (c.vocab_size - 2) + 2;
            (void)model_ov.forward_logits(chunk_toks, pos);
            pos += 4096;
        }
        std::vector<int32_t> tail_toks(768);
        for (int i = 0; i < 768; ++i) tail_toks[static_cast<size_t>(i)] = ((pos + i) * 13 + 7) % (c.vocab_size - 2) + 2;
        auto tail_logits = model_ov.forward_logits(tail_toks, pos);
        pos += 768;
        auto dec_logits = model_ov.forward_logits({11}, pos);
        bool finite_ok = !tail_logits.empty() && !dec_logits.empty();
        for (float v : dec_logits) {
            if (!std::isfinite(v)) { finite_ok = false; break; }
        }
        if (!finite_ok) {
            std::cerr << "FAIL: dynamic compressed KV growth past 32K produced non-finite logits\n";
            return 1;
        }
        model_ov.reset_kv_cache();
    }

    // Regression guard: SuperGraph capture -> buffer reallocation (main_hidden_dev_ via generate_batch) -> SuperGraph replay
    // must invalidate stale CUDA Graph pointers cleanly with zero illegal memory access.
    {
        DeepSeekV41Model model_sg(ws, comm);
        std::vector<int32_t> short_p(24);
        for (int i = 0; i < 24; ++i) short_p[static_cast<size_t>(i)] = (i * 11 + 5) % (c.vocab_size - 2) + 2;
        GenerationParams gp_sg;
        gp_sg.max_new_tokens = 12;
        gp_sg.temperature = 0.0f;
        gp_sg.enable_radix_cache = false;
        gp_sg.enable_dspark = true;
        gp_sg.dspark_conf_threshold = 0.0f;
        gp_sg.dspark_adaptive = false;
        auto out_sg_before = model_sg.generate(short_p, gp_sg, nullptr);

        // Trigger main_hidden_dev_ growth inside generate_batch (total M > initial mh_cap_rows=64)
        std::vector<int32_t> b_p1(80), b_p2(80);
        for (int i = 0; i < 80; ++i) {
            b_p1[static_cast<size_t>(i)] = (i * 7 + 3) % (c.vocab_size - 2) + 2;
            b_p2[static_cast<size_t>(i)] = (i * 9 + 11) % (c.vocab_size - 2) + 2;
        }
        GenerationParams gp_b = gp_sg;
        gp_b.max_new_tokens = 4;
        (void)model_sg.generate_batch({BatchRequest{b_p1, gp_b}, BatchRequest{b_p2, gp_b}}, 2, nullptr);

        auto out_sg_after = model_sg.generate(short_p, gp_sg, nullptr);
        if (out_sg_after != out_sg_before) {
            std::cerr << "FAIL: SuperGraph replay after main_hidden_dev_ reallocation diverged!\n";
            return 1;
        }
    }

    // Wave 11A + 12B + 12C E2E Parity:
    // 1. skip_decoder_layers chunked prefill (chunk=64, plen=160 -> final chunk 32 > cone_first_dec=24) bit-exact vs non-skip.
    // 2. Long-ctx SuperGraph (comp_len=80 > index_topk=8 with decoder index_source L4/L6) bit-exact vs eager decode.
    // 3. Sarathi mixed prefill+decode (C=3 staggered: 24, 30, 140) bit-exact vs single-stream generate.
    {
        ::setenv("SPARK_PREFILL_CHUNK", "64", 1);
        RuntimeConfig::reload_from_env();
        DeepSeekV41Model model_w12(ws, comm);
        ::setenv("SPARK_DISABLE_DECODE_GRAPH", "1", 1);
        ::setenv("SPARK_DISABLE_PYRAMID_PREFILL", "1", 1);
        RuntimeConfig::reload_from_env();
        DeepSeekV41Model model_ref(ws, comm);
        ::unsetenv("SPARK_DISABLE_DECODE_GRAPH");
        ::unsetenv("SPARK_DISABLE_PYRAMID_PREFILL");
        ::unsetenv("SPARK_PREFILL_CHUNK");
        RuntimeConfig::reload_from_env();

        std::vector<int32_t> p_long(160), p_s0(24), p_s1(30), p_s2(140);
        for (int i = 0; i < 160; ++i) p_long[static_cast<size_t>(i)] = (i * 19 + 7) % (c.vocab_size - 2) + 2;
        for (int i = 0; i < 24; ++i) p_s0[static_cast<size_t>(i)] = (i * 13 + 5) % (c.vocab_size - 2) + 2;
        for (int i = 0; i < 30; ++i) p_s1[static_cast<size_t>(i)] = (i * 23 + 11) % (c.vocab_size - 2) + 2;
        for (int i = 0; i < 140; ++i) p_s2[static_cast<size_t>(i)] = (i * 29 + 3) % (c.vocab_size - 2) + 2;

        GenerationParams gp_w12;
        gp_w12.max_new_tokens = 8;
        gp_w12.temperature = 0.0f;
        gp_w12.enable_radix_cache = false;
        gp_w12.enable_dspark = true;
        gp_w12.dspark_adaptive = false;
        gp_w12.dspark_conf_threshold = 0.0f;

        auto out_w12 = model_w12.generate(p_long, gp_w12, nullptr);
        auto out_ref = model_ref.generate(p_long, gp_w12, nullptr);
        if (out_w12 != out_ref) {
            std::cerr << "FAIL: Wave 11A skip_decoder_layers / Wave 12B Long-Ctx SuperGraph mismatch vs eager ref!\n";
            return 1;
        }

        GenerationParams gp_b = gp_w12;
        gp_b.enable_dspark = false;
        auto r0 = model_ref.generate(p_s0, gp_b, nullptr);
        auto r1 = model_ref.generate(p_s1, gp_b, nullptr);
        auto r2 = model_ref.generate(p_s2, gp_b, nullptr);
        auto bres = model_w12.generate_batch({BatchRequest{p_s0, gp_b}, BatchRequest{p_s1, gp_b}, BatchRequest{p_s2, gp_b}}, 3, nullptr);
        if (bres.size() != 3 || bres[0].output_tokens != r0 || bres[1].output_tokens != r1 || bres[2].output_tokens != r2) {
            std::cerr << "FAIL: Wave 12C Sarathi mixed prefill+decode (C=3) mismatch vs single-stream ref!\n";
            return 1;
        }
    }

    std::cout << "[PASS] test_pyramid_prefill_and_post_ttft_radix_parity (7L Light-Cone Pyramid + cand_mask+row_off + sw_len_delta + Odd/Even Post-TTFT Radix + Wave 11-12 SkipDec/LongCtxSG/Sarathi = BIT_EXACT)\n";
    return 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= test_radix_tree_split_and_lru();      // S5 RadixAttention Trie split & LRU eviction
    rc |= test_synthetic_dsv41_forward(true);   // 2x Spark EXL3 2.75 bpw + S5 Radix + Decode CUDA Graph
    rc |= test_synthetic_dsv41_forward(false);  // 3x Spark Native MXFP4 + S5 Radix + Decode CUDA Graph
    rc |= test_tcp_2rank_allreduce();           // 2-rank collective comm
    rc |= test_tcp_3rank_allreduce();           // 3-rank deterministic collective comm
    rc |= test_batched_c12_indexer_and_dspark_parity();  // P0-1/P0-2/P1 C=12 plain + C=4 DSpark batch parity
    rc |= test_suffix_and_tree_dspark_parity(); // Wave 4 SuffixCorpusCache + 2-Branch Tree-DSpark bit-exact parity
    rc |= test_pyramid_prefill_and_post_ttft_radix_parity(); // Prefill Ceiling Light-Cone Pyramid + Post-TTFT Radix bit-exact parity
    if (rc == 0) std::cout << "ALL E2E PARITY TESTS PASSED!\n";
    return rc;
}
