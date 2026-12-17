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
                b.add_exl3(ep + "w1.weight", c.moe_intermediate_size, c.hidden_size, 275, rng);
                b.add_exl3(ep + "w3.weight", c.moe_intermediate_size, c.hidden_size, 275, rng);
                b.add_exl3(ep + "w2.weight", c.hidden_size, c.moe_intermediate_size, 275, rng);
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
        for (int i = 0; i < 24; ++i) rep_prompt.push_back((i * 5 + 1) % c.vocab_size);
        // Repeat a 6-gram at the tail so copy-drafter fires multi-token drafts right across cur_pos >= 16!
        for (int i = 4; i < 10; ++i) rep_prompt.push_back(rep_prompt[i]);
        GenerationParams gp_ref = gp_cold;
        gp_ref.max_new_tokens = 12;
        gp_ref.enable_copy_drafter = false;
        auto out_ref_rep = model.generate(rep_prompt, gp_ref, nullptr);

        GenerationParams gp_spec = gp_ref;
        gp_spec.enable_copy_drafter = true;
        auto out_spec_rep = model.generate(rep_prompt, gp_spec, nullptr);
        if (out_spec_rep != out_ref_rep) {
            std::cerr << "FAIL: Speculative verify past sliding_window corrupted window_kv!\n";
            return 1;
        }
    }

    // Verify P1-C3: expert_topp resets cleanly back to lossless 1.0f after a lossy < 1.0f request!
    {
        GenerationParams gp_lossy = gp_cold;
        gp_lossy.max_new_tokens = 2;
        gp_lossy.expert_topp = 0.6f;
        model.generate(prompt_b, gp_lossy, nullptr);
        if (std::fabs(model.expert_topp() - 0.6f) > 1e-5f) {
            std::cerr << "FAIL: expert_topp did not update to 0.6f!\n";
            return 1;
        }
        auto out_restored = model.generate(prompt_b, gp_cold, nullptr);
        if (std::fabs(model.expert_topp() - 1.0f) > 1e-5f || out_restored != out_b_cold) {
            std::cerr << "FAIL: expert_topp did not reset back to lossless 1.0f!\n";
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

}  // namespace

int main() {
    int rc = 0;
    rc |= test_radix_tree_split_and_lru();      // S5 RadixAttention Trie split & LRU eviction
    rc |= test_synthetic_dsv41_forward(true);   // 2x Spark EXL3 2.75 bpw + S5 Radix + Decode CUDA Graph
    rc |= test_synthetic_dsv41_forward(false);  // 3x Spark Native MXFP4 + S5 Radix + Decode CUDA Graph
    rc |= test_tcp_2rank_allreduce();           // 2-rank collective comm
    rc |= test_tcp_3rank_allreduce();           // 3-rank deterministic collective comm
    if (rc == 0) std::cout << "ALL E2E PARITY TESTS PASSED!\n";
    return rc;
}
