#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "spark/comm.hpp"
#include "spark/config.hpp"
#include "spark/engram.hpp"
#include "spark/memory.hpp"
#include "spark/radix_cache.hpp"
#include "spark/spec_sampling.hpp"
#include "spark/spkw_format.hpp"
#include "spark/suffix_cache.hpp"
#include "spark/vision.hpp"

namespace spark {

namespace kernels {
struct ArgmaxDoorbellOut;
struct DSparkStepOut;
struct DSparkBatchStepOut;
struct TopKPair;
}

struct GenerationParams {
    int max_new_tokens = 256;
    float temperature = 0.6f;
    float top_p = 0.95f;
    int top_k = 50;
    bool enable_dspark = true;
    bool dspark_adaptive = true;
    float dspark_conf_threshold = 0.60f;
    bool enable_copy_drafter = false;  // Opt-in lossless SuffixDecoding drafter (orders 3..64 + corpus cache)
    bool enable_tree_dspark = false;   // Opt-in 2-branch Tree-DSpark parallel speculative verification
    float expert_topp = 1.0f;          // Opt-in lossy MoE top-p expert pruning (1.0 = strictly lossless top-k)
    bool enable_radix_cache = true;
    int prefix_hint_len = 0;  // Optional shared system-prompt token boundary for Radix caching
    bool force_rank0_sampling = false;  // Set automatically under constrained decoding for multi-rank lockstep
    uint64_t seed = 42;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int cached_prompt_tokens = 0;
    int generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int dspark_drafted = 0;
    int dspark_accepted = 0;
    int dspark_skipped_steps = 0;
    int copy_drafted = 0;
    int copy_accepted = 0;
    float dspark_avg_conf = 0.0f;
};

struct BatchRequest {
    std::vector<int32_t> prompt_tokens;
    GenerationParams params;
};

struct BatchResult {
    std::vector<int32_t> output_tokens;
    GenerationStats stats;
};

struct BatchStats {
    int num_requests = 0;
    int max_concurrency = 0;
    int total_prompt_tokens = 0;
    int total_generated_tokens = 0;
    double wall_ms = 0.0;
    double decode_wall_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    int decode_steps = 0;
    int total_slot_steps = 0;
    int dspark_drafted = 0;
    int dspark_accepted = 0;
};

// Runtime KV cache for DeepSeek-V4.1-Flash-1214 CSA2 + Sliding Window + Compressor state.
struct LayerKVCache {
    GpuBuffer window_kv;        // [window_ring_cap(), head_dim] BF16 ring buffer (padded for lossless verify rollback)
    GpuBuffer comp_kv_fp4;      // [max_seq / ratio, head_dim / 2] E2M1 packed (only kv_source layers)
    GpuBuffer comp_kv_scale;    // [max_seq / ratio, head_dim / 16] E4M3 scales (only kv_source layers)
    GpuBuffer index_k;          // [max_seq / ratio, index_head_dim] BF16 (only kv_source layers)
    // Partial group buffer for compress_ratio > 1 (plus 8-slot GPU ring for zero-sync ratio=2 decode/verify)
    std::vector<float> comp_kv_state;
    std::vector<float> comp_score_state;
    GpuBuffer comp_kv_ring_dev;     // [32, head_dim] FP32
    GpuBuffer comp_score_ring_dev;  // [32, head_dim] FP32
    int comp_len = 0;
};

class DeepSeekV41Model {
public:
    DeepSeekV41Model(std::shared_ptr<WeightStore> weights,
                     std::shared_ptr<Communicator> comm);
    ~DeepSeekV41Model();

    void attach_engram_tables(const std::vector<std::string>& spke_paths,
                              const std::string& engram_meta_json = "");

    void reset_kv_cache();
    void clear_radix_cache();
    void set_radix_cache_budget_mb(size_t mb);
    RadixCacheStats radix_cache_stats() const;
    SuffixCacheStats suffix_cache_stats() const;
    void clear_suffix_cache();

    // Run forward pass for `tokens` starting at `start_pos`.
    // Returns full FP32 logits for the last token [vocab_size] on host.
    std::vector<float> forward_logits(const std::vector<int32_t>& tokens,
                                      int start_pos,
                                      const std::vector<ImageInput>* images = nullptr);

    // Full autoregressive (+ optional RadixAttention prefix reuse + Confidence-Adaptive DSpark) generation.
    // Optional `on_token` callback is invoked synchronously as each output token is accepted/generated.
    // Optional `logit_processor` masks/modifies FP32 logits [vocab_size] before sampling (e.g. JSON Schema).
    // Optional `images` supplies preprocessed VL images spliced into <｜deepseek_image｜> spans.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_tokens,
                                  const GenerationParams& params,
                                  GenerationStats* stats = nullptr,
                                  const std::function<void(int32_t)>& on_token = nullptr,
                                  const std::function<void(float*, int)>& logit_processor = nullptr,
                                  const std::vector<ImageInput>* images = nullptr,
                                  const std::function<bool()>& should_stop = nullptr);

    // Iteration-level continuous batching across up to `max_batch` concurrent KV slots.
    // All active sequences share one batched forward pass (embed, Engram, mHC, QKV/WO, MoE, RDMA, LM head);
    // CSA2 KV cache update & sparse attention execute per slot. Supports both plain and DSpark modes,
    // real-time per-slot token streaming (`on_slot_token(req_idx, tok)`), and lockstep cancellation.
    std::vector<BatchResult> generate_batch(
        const std::vector<BatchRequest>& requests,
        int max_batch = 4,
        BatchStats* batch_stats = nullptr,
        const std::function<void(int, int32_t)>& on_slot_token = nullptr,
        const std::function<bool(int)>& should_stop_slot = nullptr,
        const std::function<void(int, const BatchResult&)>& on_slot_done = nullptr,
        const std::function<int(int, std::vector<BatchRequest>&)>& poll_admit = nullptr);

    bool has_dspark() const { return has_dspark_; }
    bool has_vision() const { return vision_encoder_ && vision_encoder_->is_available(); }
    const VisionEncoder* vision_encoder() const { return vision_encoder_.get(); }
    bool decode_graph_enabled() const { return use_decode_graph_; }
    void reset_profile() { prof_.reset(); }
    void print_profile(const char* label) const;
    void set_expert_topp(float topp);
    void set_default_expert_topp(float topp);
    float expert_topp() const { return expert_topp_.load(std::memory_order_relaxed); }
    float default_expert_topp() const { return default_expert_topp_.load(std::memory_order_relaxed); }
    uint64_t runtime_feature_hash() const;
    const ModelConfig& config() const { return cfg_; }
    const WeightStore& weights() const { return *weights_; }
    void ingest_suffix_corpus(const std::vector<int32_t>& tokens, int valid_len);

private:
    struct CompressorCheckpoint {
        int comp_len = 0;
        std::vector<float> comp_kv_state;
        std::vector<float> comp_score_state;
    };

    struct EngramPrefetchResult {
        bool is_mxfp8 = false;
        std::vector<uint16_t> bf16;
        std::vector<uint8_t> fp8;
        std::vector<uint8_t> sc;
    };

    struct SeqKVState {
        std::vector<LayerKVCache> kv_caches;
        std::vector<GpuBuffer> mtp_window_kv;
        std::vector<int32_t> token_history;
        std::vector<uint8_t> image_mask_history;
        int active_kv_source_layer = -1;
        GpuBuffer shared_topk_idxs_dev;
        int shared_topk_seqlen = 0;
        int shared_topk_sw_k = 0;
        int shared_topk_comp_k = 0;
        int shared_topk_sw_len = 0;
        GpuBuffer shared_cand_mask_dev;
        int shared_cand_seqlen = 0;
        int shared_candidates_width = 0;
        bool allocated = false;
    };

    struct BatchSlice {
        int slot_idx = 0;
        int start_pos = 0;
        std::vector<int32_t> tokens;
    };

    struct DraftSlotReq {
        int slot_idx = 0;
        int32_t last_tok = 0;
        int cur_pos = 0;
        float conf_threshold = 0.60f;
        int max_draft = 5;
    };

    struct SeedSlotReq {
        int slot_idx = 0;
        const __nv_bfloat16* mh_dev = nullptr;
        int start_pos = 0;
        int seqlen = 0;
    };

    void ensure_batch_slot(int slot_idx);
    void swap_in_slot(SeqKVState& st);
    // RAII guard guaranteeing swap_in_slot() is always reversed even if an exception is thrown.
    struct SlotSwapGuard {
        DeepSeekV41Model* model = nullptr;
        SeqKVState* slot = nullptr;
        SlotSwapGuard(DeepSeekV41Model* m, SeqKVState& s) : model(m), slot(&s) {
            model->swap_in_slot(*slot);
        }
        SlotSwapGuard(const SlotSwapGuard&) = delete;
        SlotSwapGuard& operator=(const SlotSwapGuard&) = delete;
        ~SlotSwapGuard() {
            if (model && slot) model->swap_in_slot(*slot);
        }
    };
    void run_seg_attn_post_and_allreduce(int layer_id,
                                         int seqlen,
                                         __nv_bfloat16* attn_o,
                                         const int32_t* pos_dev,
                                         const float* cos_tbl,
                                         const float* sin_tbl,
                                         int n_local_heads,
                                         int n_local_groups,
                                         float* out_tp_partial_f32,
                                         __nv_bfloat16* out_tp_partial_bf16);
    bool try_run_layer_segmented(int layer_id,
                                 __nv_bfloat16* h_stream,
                                 float* pre_mix,
                                 int seqlen,
                                 int start_pos,
                                 const std::vector<BatchSlice>* batch_slices = nullptr,
                                 const std::vector<int>* batch_offsets = nullptr);
    void run_attention_kv_slice(int layer_id,
                                const __nv_bfloat16* x_norm,
                                const __nv_bfloat16* qr_norm,
                                const __nv_bfloat16* q,
                                const __nv_bfloat16* kv_norm,
                                const int32_t* pos_dev,
                                __nv_bfloat16* attn_o,
                                int seqlen,
                                int start_pos,
                                int n_local_heads,
                                int row_off = 0);
    void run_attention_kv_batch(int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                                const __nv_bfloat16* q, const __nv_bfloat16* kv_norm, const int32_t* pos_dev,
                                __nv_bfloat16* attn_o, int total_tokens, int n_local_heads,
                                const std::vector<BatchSlice>& slices, const std::vector<int>& offsets);
    uint8_t* alloc_batch_host_staging(size_t bytes);
    std::vector<float> forward_batch_tokens(const std::vector<BatchSlice>& slices, bool all_logits,
                                            bool capture_main_hidden_dev, std::vector<int32_t>* out_greedy_ids,
                                            int gpu_topk = 0, std::vector<kernels::TopKPair>* out_topk_pairs = nullptr,
                                            const std::vector<int>* logit_rows = nullptr);

    int window_ring_cap() const { return cfg_.sliding_window + std::max(cfg_.sliding_window, 32); }
    void init_buffers();
    void invalidate_decode_graphs();
    void destroy_decode_graphs();
    RadixKVSnapshot capture_kv_snapshot(int prefix_len, const std::vector<uint16_t>* last_main_hidden = nullptr,
                                        bool capture_mtp_kv = false, const RadixKVSnapshot* base_snap = nullptr);
    void restore_kv_snapshot(const RadixKVSnapshot& snap, const std::vector<int32_t>& prefix_tokens,
                             const std::vector<ImageInput>* images = nullptr);
    std::vector<CompressorCheckpoint> save_compressor_checkpoints() const;
    void rollback_compressor_after_verify(const std::vector<CompressorCheckpoint>& saved,
                                          int verify_start_pos, int accepted_tokens);

    // Forward pass returning logits for all `seqlen` positions if all_logits=true, else last token only.
    // When capture_main_hidden_dev=true, stores hc-mean target layer activations directly in main_hidden_dev_ (GPU).
    // When out_greedy_ids!=nullptr, computes exact distributed GPU argmax (8 B/row RDMA) and returns empty logits.
    std::vector<float> forward_internal(const std::vector<int32_t>& tokens, int start_pos, bool all_logits,
                                        bool capture_main_hidden_dev = false, std::vector<int32_t>* out_greedy_ids = nullptr,
                                        const std::vector<ImageInput>* images = nullptr, int gpu_topk = 0,
                                        std::vector<kernels::TopKPair>* out_topk_pairs = nullptr,
                                        bool compute_logits = true,
                                        bool skip_decoder_layers = false);
    void run_layer(int layer_id, __nv_bfloat16* h_stream, float* pre_mix, int seqlen, int start_pos,
                   const std::vector<int32_t>& token_history,
                   std::vector<std::future<EngramPrefetchResult>>* engram_prefetch = nullptr,
                   const uint8_t* image_mask_dev = nullptr, __nv_bfloat16* shared_x_norm_buf = nullptr,
                   bool* inout_x_norm_ready = nullptr, size_t scratch_base_mark = 0, int row_off = 0);
    void run_attention(int layer_id, const __nv_bfloat16* x_norm, __nv_bfloat16* attn_out, int seqlen, int start_pos,
                       bool precomputed_qkv = false, float* out_tp_partial_f32 = nullptr,
                       bool use_seg_post_graph = false, __nv_bfloat16* out_tp_partial_bf16 = nullptr,
                       int row_off = 0, __nv_bfloat16* overlap_wo_mid_out = nullptr);
    void run_moe(int layer_id, const __nv_bfloat16* x_norm, __nv_bfloat16* moe_out, int seqlen,
                 bool is_mtp = false, int mtp_stage = 0, const uint8_t* image_mask_dev = nullptr,
                 std::vector<Communicator::AsyncCommHandle>* out_async_ar = nullptr, int async_strip_rows = 0);
    void run_decode_ffn_block(int layer_id, __nv_bfloat16* h_stream, float* pre_mix,
                              const __nv_bfloat16* h_next, const float* attn_pre);
    void run_dspark_prefill_seed_dev(const __nv_bfloat16* mh_dev, int start_pos, int seqlen);
    void run_dspark_prefill_seed_batch_dev(const std::vector<SeedSlotReq>& reqs);
    std::vector<int32_t> run_dspark_draft_dev(int32_t last_tok,
                                              const __nv_bfloat16* mh_last_dev,
                                              int cur_pos,
                                              float conf_threshold,
                                              std::vector<float>* out_conf = nullptr,
                                              bool main_kv_already_seeded = false,
                                              int32_t* out_step0_alt_tok = nullptr,
                                              const GenerationParams* sample_params = nullptr,
                                              uint64_t* draft_rng = nullptr,
                                              std::vector<SparseTokenDist>* out_draft_dists = nullptr);
    bool run_dspark_draft_batch_dev(const std::vector<DraftSlotReq>& reqs,
                                    std::vector<std::vector<int32_t>>& out_drafts,
                                    std::vector<std::vector<float>>& out_confs);
    std::vector<int32_t> distributed_argmax_f32(const float* logits_local_dev,
                                                int rows,
                                                int local_v,
                                                int vocab_start);
    std::vector<kernels::TopKPair> distributed_topk_f32(const float* logits_local_dev,
                                                        int rows,
                                                        int local_v,
                                                        int vocab_start,
                                                        int k);
    int32_t sample_logits(const float* logits_ptr,
                          int vocab_size,
                          const GenerationParams& params,
                          uint64_t& rng_state);
    int32_t sample_topk_pairs(const kernels::TopKPair* row_pairs,
                              int avail_k,
                              const GenerationParams& params,
                              uint64_t& rng_state);

    struct MoEPartition;
    struct GenerateCtx;
    struct DSparkDraftWorkspace;
    struct DSparkBatchWorkspace;
    struct BatchActiveSlot;
    struct BatchSchedulerCtx;
    struct MoeDispatchCtx;
    struct EngramPrefetchWorker;
    struct TreeSpecPlan;
    struct TreeSpecPlanDeleter {
        void operator()(TreeSpecPlan* p) const noexcept;
    };
    struct SuperGraphCache;
    struct SuperGraphCacheDeleter {
        void operator()(SuperGraphCache* p) const noexcept;
    };
    struct SuperGraphSpanCfg;

    void init_super_graphs_and_replicated_mk_emb();
    void invalidate_super_graphs();
    void destroy_super_graphs();
    int try_run_decode_super_graph_span(int l_start, int seqlen, int start_pos,
                                        bool capture_main, int n_targets);
    bool build_super_graph_span_cfg(int l_start, int seqlen, int start_pos, bool capture_main,
                                    int n_targets, SuperGraphSpanCfg& sc, int& out_src_l,
                                    int& out_comp_len, bool& out_has_idx_src, bool& out_builds_cand);
    void emit_super_graph_index_source(int l, const SuperGraphSpanCfg& sc, const float* cos_tbl,
                                       const float* sin_tbl, int ratio);
    void emit_super_graph_layer(int l, const SuperGraphSpanCfg& sc);
    bool run_or_capture_dspark_whole_graph(const void* kv0_ptr, const void* logits_ptr,
                                           const std::function<void()>& body);
    void update_dspark_timing_ema(int verify_m, double elapsed_ms) noexcept;
    void get_dspark_optimal_stop_params(float& out_base_ms, float& out_slope_ms) const noexcept;
    void invalidate_dspark_attn_graphs();
    std::future<void> submit_engram_task(std::function<void()> fn);
    void stop_engram_worker();

    void init_rope_and_kv_caches();
    void build_moe_expert_table(const std::string& pfx, int total_experts, GpuBuffer& dst_buf,
                                MoEPartition& out_part, int* out_uniform_bpw = nullptr);
    void init_moe_and_attn_sharding();
    void init_activation_and_scratch_buffers();
    void init_decode_graph_and_aux_buffers();
    void init_radix_and_vision();
    void init_suffix_and_tree_spec();
    bool is_tree_spec_active() const noexcept;
    void fill_active_positions(int start_pos, int seqlen, std::vector<int32_t>& out_pos) const;
    void compute_active_engram_hashes(int eng_idx, const std::vector<int32_t>& hist_snap,
                                      int local_start, int seqlen,
                                      const std::vector<uint8_t>* img_mask_snap,
                                      std::vector<int64_t>& out_hash_ids) const;
    void tree_update_kv_source_compressor(int layer_id, const __nv_bfloat16* x_norm,
                                          const float* cos_tbl, const float* sin_tbl,
                                          int total_seqlen, int ratio);
    void run_tree_attention_kv_slice(int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                                     const __nv_bfloat16* q, const __nv_bfloat16* kv_norm,
                                     const int32_t* pos_dev, __nv_bfloat16* attn_o,
                                     int seqlen, int n_local_heads);
    void commit_tree_branch_b_kv(int acc_b, bool capture_mh, size_t mh_stride);
    bool can_run_2branch_tree(int start_pos, int len_a, int len_b) const noexcept;
    bool generate_verify_and_commit_tree_2branch(const std::vector<int32_t>& branch_a,
                                                 const std::vector<int32_t>& branch_b,
                                                 bool branch_b_is_copy,
                                                 const GenerationParams& params,
                                                 const std::function<void(int32_t)>& on_token,
                                                 const std::function<bool()>& should_stop,
                                                 GenerateCtx& ctx,
                                                 bool& out_stop_decode_loop);
    void finalize_tree_2branch_commit(const std::vector<int32_t>& branch_a,
                                      bool branch_b_is_copy,
                                      const std::vector<CompressorCheckpoint>& comp_ckpts,
                                      int acc_a, int acc_b, int32_t bonus_a, int32_t bonus_b,
                                      const GenerationParams& params,
                                      const std::function<void(int32_t)>& on_token,
                                      const std::function<bool()>& should_stop,
                                      GenerateCtx& ctx,
                                      bool& out_stop_decode_loop);

    void generate_match_and_restore_radix(const std::vector<int32_t>& prompt_tokens,
                                          const std::vector<ImageInput>* images, GenerateCtx& ctx);
    void generate_commit_prompt_radix(const std::vector<int32_t>& prompt_tokens, GenerateCtx& ctx);
    void generate_commit_final_radix(const GenerateCtx& ctx);
    bool generate_run_prefill(const std::vector<int32_t>& prompt_tokens, const std::vector<ImageInput>* images,
                              const std::function<bool()>& should_stop, GenerateCtx& ctx);
    int32_t generate_select_next_token(std::vector<float>& step_logits, const std::vector<int32_t>& g_ids,
                                       const GenerationParams& params, const std::function<void(float*, int)>& logit_processor,
                                       const std::function<bool()>& should_stop, bool already_cancelled,
                                       GenerateCtx& ctx, bool& out_cancelled);
    std::vector<int32_t> try_copy_draft_suffix_hist(const std::vector<int32_t>& hist, int cur_pos,
                                                    int32_t next_tok, int max_draft_fit) const;
    std::vector<int32_t> try_copy_draft_suffix(int cur_pos, int32_t next_tok, int max_draft_fit) const;
    void generate_sample_verify_tokens(const std::vector<int32_t>& drafts, std::vector<float>& all_l,
                                       const GenerationParams& params, const std::function<void(float*, int)>& logit_processor,
                                       const std::function<bool()>& should_stop, GenerateCtx& ctx,
                                       std::vector<int32_t>& verify_toks, bool& verify_cancelled);
    void generate_verify_and_commit_spec(const std::vector<int32_t>& drafts, bool used_copy,
                                         const GenerationParams& params, const std::function<void(int32_t)>& on_token,
                                         const std::function<void(float*, int)>& logit_processor,
                                         const std::function<bool()>& should_stop, GenerateCtx& ctx, bool& stop_decode_loop);
    bool generate_try_spec_step(const GenerationParams& params, const std::function<void(int32_t)>& on_token,
                                const std::function<void(float*, int)>& logit_processor,
                                const std::function<bool()>& should_stop, GenerateCtx& ctx, bool& stop_decode_loop);
    bool generate_run_plain_step(const GenerationParams& params, const std::function<void(int32_t)>& on_token,
                                 const std::function<void(float*, int)>& logit_processor,
                                 const std::function<bool()>& should_stop, GenerateCtx& ctx);
    void seed_dspark_after_decode_step(int old_cur_pos, int advance, bool will_continue, GenerateCtx& ctx);

    void dspark_prepare_draft_workspace(int32_t last_tok, const __nv_bfloat16* mh_last_dev, int cur_pos,
                                        bool main_kv_already_seeded, DSparkDraftWorkspace& ws);
    void dspark_assign_draft_buffers(bool fixed_bufs_ok, bool main_kv_already_seeded, DSparkDraftWorkspace& ws);
    void dspark_run_mtp_attn_stage(int m, int cur_pos, bool main_kv_already_seeded, DSparkDraftWorkspace& ws);
    void dspark_run_mtp_ffn_stage(int m, DSparkDraftWorkspace& ws);
    std::vector<int32_t> dspark_sample_markov_gpu(int32_t last_tok, float conf_threshold,
                                                  std::vector<float>* out_conf, const DSparkDraftWorkspace& ws,
                                                  int32_t* out_step0_alt_tok = nullptr);
    std::vector<int32_t> dspark_sample_markov_stochastic_gpu(int32_t last_tok,
                                                             float conf_threshold,
                                                             std::vector<float>* out_conf,
                                                             const DSparkDraftWorkspace& ws,
                                                             const GenerationParams& sample_params,
                                                             uint64_t& draft_rng,
                                                             std::vector<SparseTokenDist>& out_draft_dists);
    std::vector<int32_t> dspark_sample_markov_fallback(int32_t last_tok, float conf_threshold,
                                                       std::vector<float>* out_conf, const DSparkDraftWorkspace& ws,
                                                       int32_t* out_step0_alt_tok = nullptr);
    void dspark_batch_init_inputs(const std::vector<DraftSlotReq>& reqs, DSparkBatchWorkspace& ws);
    void dspark_batch_run_stage(int m, const std::vector<DraftSlotReq>& reqs, DSparkBatchWorkspace& ws);
    void dspark_batch_autoreg_steps(const std::vector<DraftSlotReq>& reqs, DSparkBatchWorkspace& ws,
                                    std::vector<std::vector<int32_t>>& out_drafts,
                                    std::vector<std::vector<float>>& out_confs);

    int batch_prepare_flat_inputs(const std::vector<BatchSlice>& slices, std::vector<int>& offsets,
                                  std::vector<int32_t>& flat_toks, std::vector<int32_t>& flat_pos);
    std::future<void> batch_start_engram_prefetch(const std::vector<BatchSlice>& slices, int total_tokens,
                                                  std::vector<std::future<EngramPrefetchResult>>& engram_prefetch);
    void batch_inject_engram_layer(int layer_id, int total_tokens, __nv_bfloat16* h_stream,
                                   std::vector<std::future<EngramPrefetchResult>>& engram_prefetch);
    void batch_run_eager_layer(int layer_id, int total_tokens, __nv_bfloat16* h_stream, float* pre_mix,
                               const std::vector<BatchSlice>& slices, const std::vector<int>& offsets);
    std::vector<float> batch_run_lm_head(int total_tokens, int v_start, bool all_logits,
                                         const __nv_bfloat16* h_stream, const float* pre_mix,
                                         std::vector<int32_t>* out_greedy_ids,
                                         int gpu_topk = 0,
                                         std::vector<kernels::TopKPair>* out_topk_pairs = nullptr,
                                         const std::vector<int>* logit_rows = nullptr);
    int batch_match_and_restore_radix(const BatchRequest& req, BatchActiveSlot& slot, bool slot_use_radix);
    bool batch_prefill_admitted_slot(const BatchRequest& req, BatchActiveSlot& slot, bool slot_use_radix,
                                     const std::function<bool(int)>& should_stop_slot,
                                     std::vector<float>& logits, std::vector<int32_t>& greedy_ids,
                                     std::vector<kernels::TopKPair>& topk_pairs, bool& prefill_cancelled);
    void batch_commit_prompt_radix(const BatchRequest& req, BatchActiveSlot& slot);
    void batch_admit_waiting_requests(const std::vector<BatchRequest>& requests,
                                      const std::function<void(int, int32_t)>& on_slot_token,
                                      const std::function<bool(int)>& should_stop_slot, BatchSchedulerCtx& ctx);
    void batch_draft_active_slots(BatchSchedulerCtx& ctx, bool& any_spec, bool& all_greedy);
    void batch_build_step_slices(const std::vector<BatchRequest>& requests, BatchSchedulerCtx& ctx,
                                 std::vector<BatchSlice>& slices, std::vector<int>& logit_rows,
                                 bool& has_prefill_slice);
    void batch_forward_and_sample_step(const std::vector<BatchRequest>& requests,
                                       const std::function<bool(int)>& should_stop_slot, bool any_spec, bool all_greedy,
                                       BatchSchedulerCtx& ctx, std::vector<uint8_t>& slot_cancelled,
                                       std::vector<int32_t>& greedy_ids, std::vector<int32_t>& batch_picked);
    void batch_advance_prefill_slot(const std::vector<BatchRequest>& requests, BatchActiveSlot& a, bool cancelled,
                                    bool all_greedy, const std::vector<int32_t>& greedy_ids,
                                    const std::vector<int32_t>& batch_picked,
                                    const std::function<void(int, int32_t)>& on_slot_token,
                                    const std::function<bool(int)>& should_stop_slot, BatchSchedulerCtx& ctx,
                                    std::vector<BatchActiveSlot>& next_active, std::vector<SeedSlotReq>& seed_reqs);
    void batch_verify_and_advance_slots(const std::vector<BatchRequest>& requests,
                                        const std::function<void(int, int32_t)>& on_slot_token,
                                        const std::function<bool(int)>& should_stop_slot, bool all_greedy,
                                        const std::vector<uint8_t>& slot_cancelled, const std::vector<int32_t>& greedy_ids,
                                        const std::vector<int32_t>& batch_picked, BatchSchedulerCtx& ctx);

    void validate_and_record_images(const std::vector<int32_t>& tokens, int start_pos,
                                    const std::vector<ImageInput>* images,
                                    std::vector<uint8_t>& chunk_img_mask, bool& has_chunk_images);
    std::future<void> start_single_engram_prefetch(int start_pos, int seqlen,
                                                   std::vector<std::future<EngramPrefetchResult>>& engram_prefetch);
    const uint8_t* embed_and_splice_vision(const std::vector<int32_t>& tokens, int start_pos, bool has_chunk_images,
                                           const std::vector<ImageInput>* images,
                                           const std::vector<uint8_t>& chunk_img_mask, int& out_v_start);
    std::vector<float> run_forward_lm_head(int seqlen, bool all_logits, int v_start,
                                           std::vector<int32_t>* out_greedy_ids,
                                           int gpu_topk = 0,
                                           std::vector<kernels::TopKPair>* out_topk_pairs = nullptr);

    void launch_decode_ffn_body(int layer_id, __nv_bfloat16* h_stream, float* pre_mix,
                                const __nv_bfloat16* h_next, const float* attn_pre);
    void launch_seg_attn_pre_body(int layer_id, int seqlen, bool fold_prev_post,
                                  __nv_bfloat16* h_stream, float* pre_mix);
    void launch_seg_ffn_pre_and_gate(int layer_id, int seqlen, __nv_bfloat16* h_stream,
                                     bool& overlap_shared, bool& overlap_shared_w2);
    void launch_seg_ffn_routed_and_shared_tail(int layer_id, int seqlen,
                                               bool overlap_shared, bool overlap_shared_w2);
    EngramPrefetchResult fetch_layer_engram_rows(int eng_idx, int seqlen, int start_pos,
                                                 const std::vector<int32_t>& token_history,
                                                 std::vector<std::future<EngramPrefetchResult>>* engram_prefetch,
                                                 bool wkv_sharded, int ncols, int col_start, int local_cols,
                                                 const MappedTensor& wkv_t, int out_dim, int in_dim);
    void run_layer_engram(int layer_id, int seqlen, int start_pos, __nv_bfloat16* h_stream,
                          const std::vector<int32_t>& token_history,
                          std::vector<std::future<EngramPrefetchResult>>* engram_prefetch,
                          const uint8_t* image_mask_dev, bool restore_to_mark, size_t scratch_base_mark);
    void run_attn_mhc_ffn_transition(int layer_id, int seqlen, const __nv_bfloat16* overlap_wo_mid,
                                     __nv_bfloat16* sub_out, const __nv_bfloat16* h_stream,
                                     const float* attn_pre, const float* attn_post, const float* attn_comb,
                                     __nv_bfloat16* h_next, __nv_bfloat16* x_norm,
                                     float* ffn_pre, float* ffn_post, float* ffn_comb);
    void run_moe_mhc_post_transition(int layer_id, int seqlen, int strip_rows,
                                     const std::vector<Communicator::AsyncCommHandle>& ar_handles,
                                     const __nv_bfloat16* sub_out, const __nv_bfloat16* h_next,
                                     const float* ffn_pre, const float* ffn_post, const float* ffn_comb,
                                     __nv_bfloat16* h_stream, float* pre_mix,
                                     __nv_bfloat16* shared_x_norm_buf, bool fuse_next_attn_norm);

    void attn_project_wo(const std::string& pfx, const __nv_bfloat16* attn_o, __nv_bfloat16* attn_out,
                         int seqlen, float* out_tp_partial_f32, __nv_bfloat16* out_tp_partial_bf16,
                         __nv_bfloat16* overlap_wo_mid_out, std::chrono::steady_clock::time_point& tp);

    void attn_update_sliding_window(LayerKVCache& kc, const __nv_bfloat16* kv_norm, int seqlen, int start_pos,
                                    const __nv_bfloat16*& out_sw_kv, int& out_sw_len, int& out_sw_hist_len,
                                    bool pyramid_sliced = false);
    int attn_pool_compressor_host(LayerKVCache& kc, const __nv_bfloat16* x_norm,
                                  const MappedTensor& comp_wkv, const MappedTensor& comp_wgate,
                                  __nv_bfloat16* comp_lat, int seqlen, int start_pos, int ratio);
    void attn_update_kv_source_compressor(int layer_id, const __nv_bfloat16* x_norm, const int32_t* pos_dev,
                                          const float* cos_tbl, const float* sin_tbl,
                                          int seqlen, int start_pos, int ratio);
    bool attn_select_sparse_candidates(int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                                       const int32_t* pos_dev, const float* cos_tbl, const float* sin_tbl,
                                       int seqlen, int start_pos, int ratio, int row_off,
                                       int sw_len, int sw_topk, int sw_hist_len, int32_t* topk_out,
                                       const uint8_t*& comp_fp4_ptr, const uint8_t*& comp_sc_ptr,
                                       int& comp_len, int& comp_topk, int& merge_mode, int& sw_len_delta);
    int attn_batch_check_fast_path(int layer_id, int total_tokens,
                                   const std::vector<BatchSlice>& slices, const std::vector<int>& offsets) const;
    __nv_bfloat16* attn_batch_compute_comp_latents(int layer_id, int total_tokens, int n_active, int ratio,
                                                   const __nv_bfloat16* x_norm,
                                                   const std::vector<BatchSlice>& slices,
                                                   const std::vector<int>& offsets, int& out_total_new_groups);
    void attn_batch_scatter_comp_groups(int layer_id, int total_new_groups, int ratio,
                                        const __nv_bfloat16* comp_lat_all, const float* cos_tbl, const float* sin_tbl,
                                        const std::vector<BatchSlice>& slices);
    float* attn_batch_compute_indexer_scores(int layer_id, int total_tokens,
                                             const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                                             const int32_t* pos_dev, const float* cos_tbl, const float* sin_tbl,
                                             const std::vector<BatchSlice>& slices, const std::vector<int>& offsets);
    void attn_batch_prepare_slot_comp(int layer_id, int len, int start_pos, int ratio, int cand_cap,
                                      bool has_idx_weights, const float* idx_sc_cat, size_t& sc_off,
                                      SeqKVState& slot, const uint8_t*& comp_fp4_ptr, const uint8_t*& comp_sc_ptr,
                                      int& comp_len, int& comp_topk, int& merge_mode,
                                      const float*& slice_idx_sc, const uint8_t*& slice_cand_mask);
    void attn_batch_dispatch_sparse(int layer_id, int total_tokens, int n_active,
                                    const __nv_bfloat16* q, const __nv_bfloat16* kv_norm, const float* idx_sc_cat,
                                    __nv_bfloat16* attn_o, const std::vector<BatchSlice>& slices,
                                    const std::vector<int>& offsets);

    void moe_prepare_and_prelaunch_shared(const __nv_bfloat16* x_norm, __nv_bfloat16* moe_out, MoeDispatchCtx& ctx);
    void moe_run_fused_decode(const __nv_bfloat16* x_norm, __nv_bfloat16* moe_out, MoeDispatchCtx& ctx);
    void moe_run_bucketed_fallback(const __nv_bfloat16* x_norm, MoeDispatchCtx& ctx);
    void moe_finish_shared_and_allreduce(const __nv_bfloat16* x_norm, __nv_bfloat16* moe_out,
                                         const MoeDispatchCtx& ctx,
                                         std::vector<Communicator::AsyncCommHandle>* out_async_ar = nullptr,
                                         int async_strip_rows = 0);

    std::shared_ptr<WeightStore> weights_;
    std::shared_ptr<Communicator> comm_;
    ModelConfig cfg_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t shared_stream_ = nullptr;
    cudaEvent_t ev_xnorm_ready_ = nullptr;
    cudaEvent_t ev_shared_done_ = nullptr;
    bool has_dspark_ = false;
    bool use_decode_graph_ = true;
    bool use_radix_cache_ = true;
    bool use_bf16_rdma_ = true;
    bool profile_enabled_ = false;
    std::atomic<float> expert_topp_{1.0f};
    std::atomic<float> default_expert_topp_{1.0f};
    GpuBuffer expert_topp_dev_;
    int rope_len_ = 0;
    bool tp_attn_ = false;
    int n_local_heads_ = 0;
    int n_local_groups_ = 0;

    // Auto-detected per-layer routed MoE partition: supports EP=2/3 and TP=2 seamlessly!
    struct MoEPartition {
        int exp_start = 0;
        int exp_count = 0;
        int inter_dim = 0;
        bool is_tp = false;
    };

    struct DecodeProfile {
        int calls = 0;
        double embed_ms = 0.0;
        double engram_ms = 0.0;
        double mhc_ms = 0.0;
        double attn_qkv_ms = 0.0;
        double attn_comp_idx_ms = 0.0;
        double attn_csa2_ms = 0.0;
        double attn_wo_ms = 0.0;
        double attn_rdma_ms = 0.0;
        double moe_gate_ms = 0.0;
        double moe_routed_ms = 0.0;
        double moe_shared_rdma_ms = 0.0;
        double lm_head_ms = 0.0;
        double dspark_draft_ms = 0.0;
        void reset() { *this = DecodeProfile{}; }
    } prof_;

    // Precomputed RoPE tables (base SW theta=10000 and compressed YaRN theta=160000)
    GpuBuffer rope_cos_sw_, rope_sin_sw_;
    GpuBuffer rope_cos_comp_, rope_sin_comp_;

    // Per-layer CSA2 KV caches + MTP DSpark sliding-window KV caches
    std::vector<LayerKVCache> kv_caches_;
    std::vector<GpuBuffer> mtp_window_kv_;
    // S5 SGLang-style RadixAttention prefix KV cache + SuffixDecoding corpus cache + Tree-DSpark plan
    std::unique_ptr<RadixPrefixCache> radix_cache_;
    std::unique_ptr<SuffixCorpusCache> suffix_cache_;
    std::unique_ptr<TreeSpecPlan, TreeSpecPlanDeleter> tree_spec_;
    // Pre-built GPU expert descriptor tables for zero-host-sync fused Decode MoE!
    std::vector<GpuBuffer> layer_expert_descs_;
    std::vector<int> layer_uniform_exl3_bpw_;
    std::vector<MoEPartition> layer_moe_part_;
    std::vector<GpuBuffer> mtp_expert_descs_;
    std::vector<MoEPartition> mtp_moe_part_;
    std::vector<uint8_t> engram_wkv_sharded_;
    // Per-layer captured CUDA Graphs: single-rank M=1 FFN + multi-rank segmented M=1..kMaxGraphM!
    static constexpr int kMaxGraphM = 32;
    static constexpr int kMaxGpuSampleTopK = 256;
    int max_prefill_chunk_ = 2048;
    std::vector<cudaGraphExec_t> decode_ffn_graphs_;
    std::vector<uint8_t> decode_ffn_warmed_;
    std::vector<cudaGraphExec_t> seg_attn_pre_graphs_;
    std::vector<cudaGraphExec_t> seg_attn_post_graphs_;
    std::vector<cudaGraphExec_t> seg_ffn_graphs_;
    std::vector<uint8_t> seg_attn_pre_warmed_;
    std::vector<uint8_t> seg_attn_post_warmed_;
    std::vector<uint8_t> seg_ffn_warmed_;
    GpuBuffer decode_h_next_;
    GpuBuffer decode_attn_pre_;
    GpuBuffer decode_attn_post_;
    GpuBuffer decode_attn_comb_;
    GpuBuffer decode_ffn_pre_;
    GpuBuffer decode_ffn_post_;
    GpuBuffer decode_ffn_comb_;
    GpuBuffer decode_x_col_;
    GpuBuffer decode_x_norm_;
    GpuBuffer decode_sub_out_;
    GpuBuffer decode_router_logits_;
    GpuBuffer decode_topk_w_;
    GpuBuffer decode_topk_i_;
    GpuBuffer decode_y_acc_f32_;
    GpuBuffer decode_g_buf_;
    GpuBuffer decode_u_buf_;
    GpuBuffer decode_act_buf_;
    GpuBuffer seg_qr_;
    GpuBuffer seg_qr_norm_;
    GpuBuffer seg_q_;
    GpuBuffer seg_kv_;
    GpuBuffer seg_kv_norm_;
    GpuBuffer seg_attn_o_;
    GpuBuffer seg_wo_mid_;
    GpuBuffer shared_out_f32_;
    GpuBuffer noise_emb_dev_;
    bool noise_emb_ready_ = false;
    std::vector<cudaGraphExec_t> dspark_attn_graphs_;
    std::vector<cudaGraphExec_t> dspark_ffn_graphs_;
    cudaGraphExec_t dspark_head_graph_ = nullptr;
    std::vector<uint8_t> dspark_attn_warmed_;
    std::vector<uint8_t> dspark_ffn_warmed_;
    uint8_t dspark_head_warmed_ = 0;
    const void* dspark_captured_kv0_ptr_ = nullptr;
    int dspark_idxs_valid_w_ = -1;
    GpuBuffer dspark_emb0_;
    GpuBuffer dspark_h_d_;
    GpuBuffer dspark_pre_d_;
    GpuBuffer dspark_dpos_;
    GpuBuffer dspark_idxs_win_;
    GpuBuffer dspark_kv_cat_;
    GpuBuffer dspark_mk_e_;
    GpuBuffer dspark_mk_emb_full_;
    GpuBuffer dspark_last_tok_dev_;
    GpuBuffer super_comp_len_dev_;
    GpuBuffer super_idx_q_;
    GpuBuffer super_idx_w_;
    GpuBuffer super_idx_q80_;
    GpuBuffer super_idx_sc_;
    kernels::DSparkStepOut* dspark_step_host_ = nullptr;
    kernels::DSparkStepOut* dspark_step_dev_ = nullptr;
    uint64_t dspark_step_seq_ = 0;
    kernels::DSparkBatchStepOut* dspark_batch_step_host_ = nullptr;
    kernels::DSparkBatchStepOut* dspark_batch_step_dev_ = nullptr;
    uint64_t dspark_batch_step_seq_ = 0;
    kernels::ArgmaxDoorbellOut* argmax_doorbell_host_ = nullptr;
    kernels::ArgmaxDoorbellOut* argmax_doorbell_dev_ = nullptr;
    uint64_t argmax_doorbell_seq_ = 0;
    kernels::TopKPair* topk_doorbell_pairs_host_ = nullptr;
    kernels::TopKPair* topk_doorbell_pairs_dev_ = nullptr;
    uint64_t* topk_doorbell_seq_host_ = nullptr;
    uint64_t* topk_doorbell_seq_dev_ = nullptr;
    uint64_t topk_doorbell_seq_ = 0;
    std::unique_ptr<SuperGraphCache, SuperGraphCacheDeleter> super_graphs_;
    float dspark_ema_base_ms_ = 0.0f;
    float dspark_ema_slope_ms_ = 0.0f;
    bool dspark_ema_has_base_ = false;
    bool dspark_ema_has_slope_ = false;

    int active_kv_source_layer_ = -1;
    const uint8_t* active_qr_fp8_ = nullptr;
    const uint8_t* active_qr_sc_ = nullptr;
    GpuBuffer shared_topk_idxs_dev_;
    int shared_topk_seqlen_ = 0;
    int shared_topk_sw_k_ = 0;
    int shared_topk_comp_k_ = 0;
    int shared_topk_sw_len_ = 0;
    GpuBuffer shared_cand_mask_dev_;
    int shared_cand_seqlen_ = 0;
    int shared_candidates_width_ = 0;
    size_t shared_candidates_row_bytes_ = 0;
    // Dedicated buffers for dual-stream Shared Expert overlap with RoCE AllReduce
    GpuBuffer shared_g_buf_, shared_u_buf_, shared_act_buf_;

    // Engram NVMe tables + hasher + persistent background prefetch worker
    EngramHasher engram_hasher_;
    std::vector<std::unique_ptr<EngramTableNVMe>> engram_tables_;
    std::unique_ptr<EngramPrefetchWorker> engram_worker_;

    // Reusable activation buffers (zero per-step malloc)
    ScratchArena scratch_;
    GpuBuffer h_buf_;            // [max_chunk, hc_mult, hidden]
    GpuBuffer pre_mix_buf_;      // [max_chunk, hc_mult]
    GpuBuffer logits_local_;     // [max_ver_toks, local_vocab]
    GpuBuffer logits_full_;      // [max_ver_toks, vocab_size]
    GpuBuffer main_hidden_dev_;  // [max_chunk, n_targets, hidden] BF16 (GPU-resident for DSpark)
    GpuBuffer last_mh_dev_;      // [n_targets, hidden] BF16
    GpuBuffer argmax_vals_dev_;  // [max_chunk] FP32
    GpuBuffer argmax_idxs_dev_;  // [max_chunk] int32
    GpuBuffer topk_pairs_dev_;   // [max_ver_toks * kMaxGpuSampleTopK] TopKPair
    GpuBuffer pos_dev_;          // [max_chunk] int32 (uploaded once per forward_internal instead of 40x!)
    GpuBuffer image_mask_dev_;   // [max_chunk] uint8 (uploaded when chunk contains VL image tokens)
    std::unique_ptr<VisionEncoder> vision_encoder_;
    std::vector<int32_t> token_history_;
    std::vector<uint8_t> image_mask_history_;
    // Lazy pool of independent KV states for C=2..16 continuous batching (~60 MB/slot @ 32K ctx)
    std::vector<SeqKVState> batch_slots_;
    uint8_t* batch_host_ring_ = nullptr;
    size_t batch_host_cap_ = 0;
    size_t batch_host_off_ = 0;
};

}  // namespace spark
