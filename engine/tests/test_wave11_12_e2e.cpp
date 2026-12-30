#include "spark/comm.hpp"
#include "spark/config.hpp"
#include "spark/memory.hpp"
#include "spark/model.hpp"
#include "spark/runtime_config.hpp"
#include "spark/spkw_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace spark;

namespace {

uint64_t align4k(uint64_t x) { return (x + 4095ULL) & ~4095ULL; }

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

struct SpkwBuilder {
    struct Rec {
        SpkwTensorEntry ent{};
        std::vector<uint8_t> data;
        std::vector<uint8_t> scale;
    };
    ModelConfig cfg;
    uint32_t world_size = 1;
    uint32_t rank = 0;
    ParallelMode mode = ParallelMode::SINGLE;
    std::vector<Rec> recs;

    void add_bf16(const std::string& name, std::vector<int64_t> shape, std::mt19937& rng, float sd = 0.02f) {
        size_t n = 1;
        for (auto s : shape) n *= static_cast<size_t>(s);
        std::normal_distribution<float> d(0.0f, sd);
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

    void add_mxfp4(const std::string& name, int N, int K, std::mt19937& rng) {
        Rec r;
        std::strncpy(r.ent.name, name.c_str(), sizeof(r.ent.name) - 1);
        r.ent.dtype = static_cast<uint32_t>(TensorDType::MXFP4_UE8M0);
        r.ent.ndims = 2;
        r.ent.shape[0] = N;
        r.ent.shape[1] = K;
        r.ent.bpw_x100 = 425;
        r.data.resize(static_cast<size_t>(N) * (K / 2));
        for (auto& b : r.data) b = static_cast<uint8_t>(rng() & 0xFF);
        r.scale.assign(static_cast<size_t>(N) * (K / 32), 121);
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
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        f.write(cfg_json.data(), static_cast<std::streamsize>(cfg_json.size()));
        auto pad_to = [&](uint64_t off) {
            const uint64_t pos = static_cast<uint64_t>(f.tellp());
            if (off > pos) { std::vector<char> z(static_cast<size_t>(off - pos), 0); f.write(z.data(), static_cast<std::streamsize>(z.size())); }
        };
        pad_to(hdr.table_offset);
        for (const auto& r : recs) f.write(reinterpret_cast<const char*>(&r.ent), sizeof(r.ent));
        for (const auto& r : recs) {
            pad_to(r.ent.data_offset);
            f.write(reinterpret_cast<const char*>(r.data.data()), static_cast<std::streamsize>(r.data.size()));
            if (!r.scale.empty()) {
                pad_to(r.ent.scale_offset);
                f.write(reinterpret_cast<const char*>(r.scale.data()), static_cast<std::streamsize>(r.scale.size()));
            }
        }
    }
};

void populate_layer(SpkwBuilder& b, int l, int ws, std::mt19937& rng) {
    const auto& c = b.cfg;
    const int lh = c.num_attention_heads / ws, lg = c.o_groups / ws;
    const int lih = c.index_n_heads / ws, li = c.moe_intermediate_size / ws;
    const int mix_hc = (2 + c.hc_mult) * c.hc_mult;
    const std::string lp = "layers." + std::to_string(l) + ".", ap = lp + "attn.", fp = lp + "ffn.";
    b.add_f32(lp + "attn_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32(lp + "ffn_norm.weight", {c.hidden_size}, 1.0f);
    b.add_f32(lp + "hc_attn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
    b.add_f32(lp + "hc_attn_base", {mix_hc}, 0.0f);
    b.add_f32(lp + "hc_attn_scale", {3}, 0.1f);
    b.add_f32(lp + "hc_ffn_fn", {mix_hc, c.hc_mult * c.hidden_size}, 0.001f);
    b.add_f32(lp + "hc_ffn_base", {mix_hc}, 0.0f);
    b.add_f32(lp + "hc_ffn_scale", {3}, 0.1f);
    b.add_bf16(ap + "wq_a.weight", {c.q_lora_rank, c.hidden_size}, rng);
    b.add_f32(ap + "q_norm.weight", {c.q_lora_rank}, 1.0f);
    b.add_bf16(ap + "wq_b.weight", {lh * c.head_dim, c.q_lora_rank}, rng);
    b.add_bf16(ap + "wkv.weight", {c.head_dim, c.hidden_size}, rng);
    b.add_f32(ap + "kv_norm.weight", {c.head_dim}, 1.0f);
    b.add_f32(ap + "attn_sink", {lh}, -0.15f);
    b.add_bf16(ap + "wo_a.weight", {lg * c.o_lora_rank, (lh * c.head_dim) / lg}, rng);
    b.add_bf16(ap + "wo_b.weight", {c.hidden_size, lg * c.o_lora_rank}, rng);
    if (c.is_kv_source(l)) {
        b.add_bf16(ap + "compressor.wkv.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_f32(ap + "compressor.norm.weight", {c.head_dim}, 1.0f);
        if (c.compress_ratio(l) > 1) b.add_bf16(ap + "compressor.wgate.weight", {c.head_dim, c.hidden_size}, rng);
        b.add_bf16(ap + "indexer.wk.weight", {c.index_head_dim, c.head_dim}, rng);
        b.add_f32(ap + "indexer.k_norm.weight", {c.index_head_dim}, 1.0f);
    }
    if (c.is_index_source(l)) {
        b.add_bf16(ap + "indexer.wq_b.weight", {lih * c.index_head_dim, c.q_lora_rank}, rng);
        b.add_bf16(ap + "indexer.weights_proj.weight", {lih, c.hidden_size}, rng);
    }
    b.add_bf16(fp + "gate.weight", {c.n_routed_experts, c.hidden_size}, rng);
    b.add_f32(fp + "gate.bias", {c.n_routed_experts}, 0.0f);
    b.add_bf16(fp + "shared_experts.w1.weight", {li, c.hidden_size}, rng);
    b.add_bf16(fp + "shared_experts.w3.weight", {li, c.hidden_size}, rng);
    b.add_bf16(fp + "shared_experts.w2.weight", {c.hidden_size, li}, rng);
    for (int e = 0; e < c.n_routed_experts; ++e) {
        const std::string ep = fp + "experts." + std::to_string(e) + ".";
        b.add_mxfp4(ep + "w1.weight", li, c.hidden_size, rng);
        b.add_mxfp4(ep + "w3.weight", li, c.hidden_size, rng);
        b.add_mxfp4(ep + "w2.weight", c.hidden_size, li, rng);
    }
}

void write_wave12_mini_spkw(const std::string& path, int ws, int rank) {
    SpkwBuilder b;
    b.world_size = static_cast<uint32_t>(ws);
    b.rank = static_cast<uint32_t>(rank);
    b.mode = (ws > 1) ? ParallelMode::TP_EP_2X : ParallelMode::SINGLE;
    auto& c = b.cfg;
    c.vocab_size = 256;
    c.eos_token_id = 999999;
    c.hidden_size = 128;
    c.moe_intermediate_size = 128;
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
    c.compress_ratios = {0, 2, 1, 1, 1, 1, 1};
    c.kv_source_layer_ids = {1, 2};
    c.index_source_layer_ids = {1, 2, 4, 6};
    c.index_n_heads = 8;
    c.index_head_dim = 128;
    c.index_topk = 8;
    c.candidate_source_layer_id = 2;
    c.candidate_block_size = 4;
    c.candidate_topk_blocks = 16;
    c.hc_mult = 4;
    c.runtime_max_seq_len = 512;
    c.num_nextn_predict_layers = 1;
    c.dspark_block_size = 4;
    c.dspark_n_routed_experts = 4;
    c.dspark_num_experts_per_tok = 2;
    c.dspark_target_layer_ids = {5, 6};
    c.dspark_markov_rank = 32;

    std::mt19937 rng(20261230u + static_cast<uint32_t>(rank) * 97u);
    const int lv = c.vocab_size / ws, lh = c.num_attention_heads / ws, lg = c.o_groups / ws, li = c.moe_intermediate_size / ws;
    b.add_bf16("embed.weight", {lv, c.hidden_size}, rng);
    b.add_f32("norm.weight", {c.hidden_size}, 1.0f);
    b.add_bf16("head.weight", {lv, c.hidden_size}, rng);
    for (int l = 0; l < c.num_hidden_layers; ++l) populate_layer(b, l, ws, rng);

    const int mix_hc = (2 + c.hc_mult) * c.hc_mult;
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
    b.add_bf16("mtp.0.attn.wq_b.weight", {lh * c.head_dim, c.q_lora_rank}, rng);
    b.add_bf16("mtp.0.attn.wkv.weight", {c.head_dim, c.hidden_size}, rng);
    b.add_f32("mtp.0.attn.kv_norm.weight", {c.head_dim}, 1.0f);
    b.add_f32("mtp.0.attn.attn_sink", {lh}, 0.0f);
    b.add_bf16("mtp.0.attn.wo_a.weight", {lg * c.o_lora_rank, (lh * c.head_dim) / lg}, rng);
    b.add_bf16("mtp.0.attn.wo_b.weight", {c.hidden_size, lg * c.o_lora_rank}, rng);
    b.add_bf16("mtp.0.ffn.gate.weight", {c.dspark_n_routed_experts, c.hidden_size}, rng);
    b.add_f32("mtp.0.ffn.gate.bias", {c.dspark_n_routed_experts}, 0.0f);
    b.add_bf16("mtp.0.ffn.shared_experts.w1.weight", {li, c.hidden_size}, rng);
    b.add_bf16("mtp.0.ffn.shared_experts.w3.weight", {li, c.hidden_size}, rng);
    b.add_bf16("mtp.0.ffn.shared_experts.w2.weight", {c.hidden_size, li}, rng);
    for (int e = 0; e < c.dspark_n_routed_experts; ++e) {
        const std::string ep = "mtp.0.ffn.experts." + std::to_string(e) + ".";
        b.add_mxfp4(ep + "w1.weight", li, c.hidden_size, rng);
        b.add_mxfp4(ep + "w3.weight", li, c.hidden_size, rng);
        b.add_mxfp4(ep + "w2.weight", c.hidden_size, li, rng);
    }
    b.add_bf16("mtp.0.markov_head.embed.weight", {lv, c.dspark_markov_rank}, rng);
    b.add_bf16("mtp.0.markov_head.head.weight", {lv, c.dspark_markov_rank}, rng);
    b.add_bf16("mtp.0.confidence_head.proj.weight", {1, c.hidden_size + c.dspark_markov_rank}, rng);
    b.write(path);
}

std::vector<int32_t> make_prompt(int len, int seed) {
    std::vector<int32_t> p(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) p[static_cast<size_t>(i)] = ((i * 19 + seed * 7 + 3) % 250) + 2;
    return p;
}

// Regression #1 & #10a: Native-MXFP4 M<96 regime lock (plen=54/63/68/95 BIT-EXACT) + skip_decoder_layers active & guarded-off
int test_mxfp4_m96_regime_and_skip_decoder_guards(const std::shared_ptr<WeightStore>& ws) {
    TopologyConfig topo;
    auto comm = std::shared_ptr<Communicator>(create_communicator(topo));
    DeepSeekV41Model model(ws, comm);
    GenerationParams gp;
    gp.max_new_tokens = 8;
    gp.temperature = 0.0f;
    gp.enable_dspark = true;
    gp.dspark_adaptive = false;
    gp.dspark_conf_threshold = 0.0f;

    // 1. Lock M < 96 uniform BF16-act regime: plen=54/63/68/95 Pyramid vs Full & Radix warm follow-up BIT-EXACT
    for (int plen : {54, 63, 68, 95}) {
        auto prompt = make_prompt(plen, plen);
        model.reset_kv_cache();
        auto l_pyr = model.forward_logits(prompt, 0);
        ::setenv("SPARK_DISABLE_PYRAMID_PREFILL", "1", 1);
        RuntimeConfig::reload_from_env();
        model.reset_kv_cache();
        auto l_full = model.forward_logits(prompt, 0);
        ::unsetenv("SPARK_DISABLE_PYRAMID_PREFILL");
        RuntimeConfig::reload_from_env();
        if (l_pyr != l_full) {
            std::cerr << "FAIL: M<96 regime broken at plen=" << plen << " (non-bit-exact!)\n";
            return 1;
        }
        model.clear_radix_cache();
        GenerationParams gp_r = gp;
        gp_r.enable_radix_cache = true;
        gp_r.max_new_tokens = 1;
        (void)model.generate(prompt, gp_r, nullptr);
        auto follow = prompt;
        if (plen <= 90) for (int t : {11, 22, 33, 44, 55}) follow.push_back(t);  // stays < 96
        std::vector<int32_t> ref;
        GenerationParams gp_cold = gp;
        gp_cold.enable_radix_cache = false;
        const int aligned_plen = (plen / 2) * 2;
        if (aligned_plen >= 64) {
            const std::string cs = std::to_string(aligned_plen);
            ::setenv("SPARK_PREFILL_CHUNK", cs.c_str(), 1);
            RuntimeConfig::reload_from_env();
            DeepSeekV41Model m_chk(ws, comm);
            ::unsetenv("SPARK_PREFILL_CHUNK");
            RuntimeConfig::reload_from_env();
            ref = m_chk.generate(follow, gp_cold, nullptr);
        } else {
            ref = model.generate(follow, gp_cold, nullptr);
        }
        gp_r.max_new_tokens = 8;
        GenerationStats st{};
        auto warm = model.generate(follow, gp_r, &st);
        if (st.cached_prompt_tokens != aligned_plen || warm != ref) {
            std::cerr << "FAIL: M<96 Radix follow-up mismatch at plen=" << plen << " cached=" << st.cached_prompt_tokens << "\n";
            return 1;
        }
    }

    // 2. skip_decoder_layers: chunk=64, plen=160 (final=32 > cone_first_dec=24 -> SKIP ACTIVE) AND
    //    plen=144 (final=16 <= cone_first_dec=24 -> SKIP GUARDED OFF!) must BOTH match non-pyramid BIT-EXACT!
    for (int plen : {144, 160}) {
        auto prompt = make_prompt(plen, plen + 7);
        ::setenv("SPARK_PREFILL_CHUNK", "64", 1);
        RuntimeConfig::reload_from_env();
        DeepSeekV41Model m_skip(ws, comm);
        ::setenv("SPARK_DISABLE_PYRAMID_PREFILL", "1", 1);
        RuntimeConfig::reload_from_env();
        DeepSeekV41Model m_ref(ws, comm);
        ::unsetenv("SPARK_DISABLE_PYRAMID_PREFILL");
        ::unsetenv("SPARK_PREFILL_CHUNK");
        RuntimeConfig::reload_from_env();
        gp.enable_radix_cache = false;
        if (m_skip.generate(prompt, gp, nullptr) != m_ref.generate(prompt, gp, nullptr)) {
            std::cerr << "FAIL: skip_decoder_layers parity failed at plen=" << plen << "\n";
            return 1;
        }
    }
    // 3. 1-rank Long-Ctx SuperGraph (L2 cand_mask + L4/L6 index_source inside CUDA Graph) vs Eager BIT-EXACT!
    {
        auto p80 = make_prompt(80, 777);  // comp_len(L2)=80 > cand_cap=64 -> exercises cand_mask + L4/L6 SuperGraph!
        GenerationParams gp_sg = gp;
        gp_sg.enable_radix_cache = false;
        gp_sg.enable_dspark = false;
        gp_sg.max_new_tokens = 12;
        auto sg_out = model.generate(p80, gp_sg, nullptr);
        ::setenv("SPARK_DISABLE_DECODE_GRAPH", "1", 1);
        RuntimeConfig::reload_from_env();
        DeepSeekV41Model m_eg(ws, comm);
        ::unsetenv("SPARK_DISABLE_DECODE_GRAPH");
        RuntimeConfig::reload_from_env();
        if (sg_out != m_eg.generate(p80, gp_sg, nullptr)) {
            std::cerr << "FAIL: 1-rank Long-Ctx SuperGraph (cand_mask + L4/L6 index_source) diverged vs Eager!\n";
            return 1;
        }
    }
    std::cout << "[PASS] test_mxfp4_m96_regime_and_skip_decoder_guards (plen=54/63/68/95 + skip_dec + 1-rank LongCtxSG BIT-EXACT)\n";
    return 0;
}

// Regression #10b: C=8 kMaxGraphM=32 + dynamic admission (6 reqs on C=4) + Batched DSpark (markov_rank=32 + conf_proj + optimal_stop)
int test_batch_c8_graph32_admission_and_dspark_markov(const std::shared_ptr<WeightStore>& ws) {
    TopologyConfig topo;
    auto comm = std::shared_ptr<Communicator>(create_communicator(topo));
    ::setenv("SPARK_OPTIMAL_STOP", "1", 1);
    ::setenv("SPARK_PREFILL_CHUNK", "64", 1);
    RuntimeConfig::reload_from_env();
    DeepSeekV41Model model(ws, comm);
    ::unsetenv("SPARK_OPTIMAL_STOP");
    ::unsetenv("SPARK_PREFILL_CHUNK");
    RuntimeConfig::reload_from_env();

    GenerationParams gp_plain;
    gp_plain.max_new_tokens = 10;
    gp_plain.temperature = 0.0f;
    gp_plain.enable_radix_cache = false;
    gp_plain.enable_dspark = false;

    GenerationParams gp_ds = gp_plain;
    gp_ds.enable_dspark = true;
    gp_ds.dspark_adaptive = true;
    gp_ds.dspark_conf_threshold = -1.0f;  // Triggers Wave 12C load-aware concurrency-scaled optimal stopping!

    // 1. C=8 Batched DSpark (M reaches 8*4=32, hitting kMaxGraphM=32!) must match BOTH C=8 Plain & C=8 Eager BIT-EXACT!
    std::vector<BatchRequest> reqs8_p, reqs8_d;
    for (int i = 0; i < 8; ++i) {
        auto p = make_prompt(22 + i * 3, 400 + i);
        reqs8_p.push_back(BatchRequest{p, gp_plain});
        reqs8_d.push_back(BatchRequest{p, gp_ds});
    }
    auto out8_p = model.generate_batch(reqs8_p, 8, nullptr);
    auto out8_d = model.generate_batch(reqs8_d, 8, nullptr);
    ::setenv("SPARK_DISABLE_DECODE_GRAPH", "1", 1);
    RuntimeConfig::reload_from_env();
    DeepSeekV41Model m_eager(ws, comm);
    ::unsetenv("SPARK_DISABLE_DECODE_GRAPH");
    RuntimeConfig::reload_from_env();
    auto out8_e = m_eager.generate_batch(reqs8_d, 8, nullptr);
    if (out8_d.size() != 8) { std::cerr << "FAIL: C=8 batch size mismatch\n"; return 1; }
    for (int i = 0; i < 8; ++i) {
        if (out8_d[static_cast<size_t>(i)].output_tokens != out8_p[static_cast<size_t>(i)].output_tokens ||
            out8_d[static_cast<size_t>(i)].output_tokens != out8_e[static_cast<size_t>(i)].output_tokens) {
            std::cerr << "FAIL: C=8 Batched DSpark (kMaxGraphM=32 + markov_rank=32 + optimal_stop) diverged at slot " << i << "\n";
            return 1;
        }
    }

    // 2. Dynamic mid-flight admission: 6 staggered prompts (incl. chunked 136-tok prompt) on max_batch=4
    std::vector<BatchRequest> reqs6_p, reqs6_d;
    const int lens[6] = {20, 136, 26, 30, 132, 24};
    for (int i = 0; i < 6; ++i) {
        auto p = make_prompt(lens[i], 500 + i);
        reqs6_p.push_back(BatchRequest{p, gp_plain});
        reqs6_d.push_back(BatchRequest{p, gp_ds});
    }
    auto out6_p = model.generate_batch(reqs6_p, 4, nullptr);
    auto out6_d = model.generate_batch(reqs6_d, 4, nullptr);
    for (int i = 0; i < 6; ++i) {
        if (out6_d[static_cast<size_t>(i)].output_tokens != out6_p[static_cast<size_t>(i)].output_tokens) {
            std::cerr << "FAIL: Dynamic admission Sarathi + Batched DSpark diverged at req " << i << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] test_batch_c8_graph32_admission_and_dspark_markov (C=8 M<=32 + 6-req dynamic Sarathi + Markov/Conf/OptStop = BIT_EXACT)\n";
    return 0;
}

// Regression #10c: 2-rank TCP multi-rank Long-Ctx SuperGraph + Tree-DSpark + Batched DSpark (C=3)
int test_multirank_2x_supergraph_tree_and_batch_dspark() {
    const std::string p0 = "/tmp/spark_w12_tp2_r0.spkw", p1 = "/tmp/spark_w12_tp2_r1.spkw";
    write_wave12_mini_spkw(p0, 2, 0);
    write_wave12_mini_spkw(p1, 2, 1);

    TopologyConfig t[2];
    const std::vector<std::string> peers = {"127.0.0.1:39610", "127.0.0.1:39611"};
    for (int r = 0; r < 2; ++r) { t[r].rank = r; t[r].world_size = 2; t[r].transport = "tcp"; t[r].peer_addrs = peers; }

    auto prompt_long = make_prompt(80, 701);  // comp_len(L1)=40>8 & comp_len(L2)=80>cand_cap=64, <96 deterministic prefill!
    auto pb0 = make_prompt(24, 711), pb1 = make_prompt(30, 712), pb2 = make_prompt(36, 713);

    bool ok[2] = {false, false};
    std::vector<int32_t> sg_out[2], tree_out[2], eager_out[2], b0_out[2];
    auto run_rank = [&](int r) {
        auto ws = std::make_shared<WeightStore>();
        ws->load_spkw(r == 0 ? p0 : p1, true);
        auto comm = std::shared_ptr<Communicator>(create_communicator(t[r]));
        DeepSeekV41Model m_sg(ws, comm);

        GenerationParams gp_plain;
        gp_plain.max_new_tokens = 10;
        gp_plain.temperature = 0.0f;
        gp_plain.enable_radix_cache = false;
        gp_plain.enable_dspark = false;

        GenerationParams gp_tree = gp_plain;
        gp_tree.enable_dspark = true;
        gp_tree.enable_tree_dspark = true;
        gp_tree.dspark_adaptive = false;
        gp_tree.dspark_conf_threshold = 0.0f;

        sg_out[r] = m_sg.generate(prompt_long, gp_plain, nullptr);
        tree_out[r] = m_sg.generate(prompt_long, gp_tree, nullptr);

        GenerationParams gp_b = gp_tree;
        gp_b.enable_tree_dspark = false;
        gp_b.dspark_conf_threshold = -1.0f;
        auto bres = m_sg.generate_batch({BatchRequest{pb0, gp_b}, BatchRequest{pb1, gp_b}, BatchRequest{pb2, gp_b}}, 3, nullptr);
        auto b0_ref = m_sg.generate(pb0, gp_plain, nullptr);
        b0_out[r] = (bres.size() == 3) ? bres[0].output_tokens : std::vector<int32_t>{};

        // Eager reference (no Decode Graph) — synchronize both in-process threads around global RuntimeConfig toggle!
        comm->barrier();
        if (r == 0) { ::setenv("SPARK_DISABLE_DECODE_GRAPH", "1", 1); RuntimeConfig::reload_from_env(); }
        comm->barrier();
        DeepSeekV41Model m_eager(ws, comm);
        comm->barrier();
        if (r == 0) { ::unsetenv("SPARK_DISABLE_DECODE_GRAPH"); RuntimeConfig::reload_from_env(); }
        comm->barrier();
        eager_out[r] = m_eager.generate(prompt_long, gp_plain, nullptr);
        comm->barrier();
        ok[r] = (sg_out[r] == eager_out[r]) && (tree_out[r] == eager_out[r]) && (b0_out[r] == b0_ref) && !sg_out[r].empty();
        if (!ok[r]) {
            std::cerr << "[rank " << r << "] sg==eager:" << (sg_out[r] == eager_out[r])
                      << " tree==eager:" << (tree_out[r] == eager_out[r])
                      << " batch0==ref:" << (b0_out[r] == b0_ref) << "\n";
        }
    };
    std::thread th1(run_rank, 1);
    std::thread th0(run_rank, 0);
    th0.join();
    th1.join();
    if (!ok[0] || !ok[1] || sg_out[0] != sg_out[1] || tree_out[0] != tree_out[1] || b0_out[0] != b0_out[1]) {
        std::cerr << "FAIL: 2-rank Long-Ctx SuperGraph / Tree-DSpark / Batched DSpark mismatch (ok0=" << ok[0] << ", ok1=" << ok[1] << ")\n";
        return 1;
    }
    std::cout << "[PASS] test_multirank_2x_supergraph_tree_and_batch_dspark (2-rank LongCtxSG + Tree-DSpark + C=3 Markov/OptStop = BIT_EXACT)\n";
    return 0;
}

// Regression #11: Large >512 KiB non-multiple-of-3 3-rank deterministic BF16 & FP32 AllReduce bit-exactness
int test_large_3rank_deterministic_allreduce() {
    TopologyConfig t[3];
    const std::vector<std::string> peers = {"127.0.0.1:39620", "127.0.0.1:39621", "127.0.0.1:39622"};
    for (int r = 0; r < 3; ++r) { t[r].rank = r; t[r].world_size = 3; t[r].transport = "tcp"; t[r].peer_addrs = peers; }
    const size_t n_bf16 = 262147, n_f32 = 131075;  // >512 KiB, prime-ish non-multiple-of-3!
    std::vector<uint16_t> out_bf[3];
    std::vector<float> out_f32[3];
    auto run_rank = [&](int r) {
        auto comm = create_communicator(t[r]);
        std::vector<uint16_t> hb(n_bf16);
        std::vector<float> hf(n_f32);
        for (size_t i = 0; i < n_bf16; ++i) hb[i] = f32_to_bf16(0.25f * static_cast<float>((r + 1) * ((i % 7) - 3)));
        for (size_t i = 0; i < n_f32; ++i) hf[i] = 0.125f * static_cast<float>((r + 1) * ((i % 11) - 5));
        GpuBuffer db(n_bf16 * 2), df(n_f32 * 4);
        SPARK_CUDA_CHECK(cudaMemcpy(db.data(), hb.data(), n_bf16 * 2, cudaMemcpyHostToDevice));
        SPARK_CUDA_CHECK(cudaMemcpy(df.data(), hf.data(), n_f32 * 4, cudaMemcpyHostToDevice));
        comm->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(db.data()), n_bf16, nullptr);
        comm->all_reduce_sum_f32(df.as<float>(), n_f32, nullptr);
        SPARK_CUDA_CHECK(cudaDeviceSynchronize());
        out_bf[r].resize(n_bf16); out_f32[r].resize(n_f32);
        SPARK_CUDA_CHECK(cudaMemcpy(out_bf[r].data(), db.data(), n_bf16 * 2, cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(out_f32[r].data(), df.data(), n_f32 * 4, cudaMemcpyDeviceToHost));
        comm->barrier();
    };
    std::thread th2(run_rank, 2), th1(run_rank, 1), th0(run_rank, 0);
    th0.join(); th1.join(); th2.join();
    if (out_bf[0] != out_bf[1] || out_bf[0] != out_bf[2] || out_f32[0] != out_f32[1] || out_f32[0] != out_f32[2]) {
        std::cerr << "FAIL: Large 3-rank AllReduce not bit-exact across ranks!\n";
        return 1;
    }
    std::cout << "[PASS] test_large_3rank_deterministic_allreduce (>512KiB BF16 n=262147 & FP32 n=131075 BIT_EXACT across 3 ranks)\n";
    return 0;
}

}  // namespace

int main() {
    const std::string spkw_1x = "/tmp/spark_w12_1x_e2e.spkw";
    write_wave12_mini_spkw(spkw_1x, 1, 0);
    auto ws = std::make_shared<WeightStore>();
    ws->load_spkw(spkw_1x, true);

    int rc = 0;
    rc |= test_mxfp4_m96_regime_and_skip_decoder_guards(ws);
    rc |= test_batch_c8_graph32_admission_and_dspark_markov(ws);
    rc |= test_multirank_2x_supergraph_tree_and_batch_dspark();
    rc |= test_large_3rank_deterministic_allreduce();
    if (rc == 0) std::cout << "ALL WAVE 11-12 E2E & MULTI-RANK REGRESSION TESTS PASSED!\n";
    return rc;
}
