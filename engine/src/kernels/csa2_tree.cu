#include "csa2_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

static __device__ __forceinline__ uint32_t tree_float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

template <typename ValidFn, typename KeyFn>
static __device__ __forceinline__ void tree_radix_select_kth_u32(
    int limit,
    int k_keep,
    int tid,
    int* s_hist,
    ValidFn is_valid,
    KeyFn get_key,
    uint32_t& out_thresh,
    int& out_rem_ties) {
    uint32_t prefix = 0u;
    int rem_k = k_keep;
    bool underfull = false;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (3 - pass) * 8;
        s_hist[tid] = 0;
        __syncthreads();
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        const int lane = tid & 31;
        for (int i0 = 0; i0 < limit; i0 += 256) {
            const int i = i0 + tid;
            bool ok = false;
            uint32_t bkt = 0u;
            if (i < limit && is_valid(i)) {
                const uint32_t u = get_key(i);
                if (pass == 0 || (u & mask) == prefix) {
                    ok = true;
                    bkt = (u >> shift) & 0xFFu;
                }
            }
            const uint32_t active = __ballot_sync(0xFFFFFFFFu, ok);
            if (active != 0u && ok) {
                const uint32_t same = __match_any_sync(active, bkt);
                if (lane == (__ffs(same) - 1)) atomicAdd(&s_hist[bkt], __popc(same));
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, chosen = 0, found = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (acc + c >= rem_k) {
                    chosen = b;
                    found = 1;
                    break;
                }
                acc += c;
            }
            s_hist[0] = chosen;
            s_hist[1] = acc;
            s_hist[2] = found;
        }
        __syncthreads();
        if (s_hist[2] == 0) {
            underfull = true;
            break;
        }
        rem_k -= s_hist[1];
        prefix |= (static_cast<uint32_t>(s_hist[0]) << shift);
        __syncthreads();
    }
    out_thresh = underfull ? 0u : prefix;
    out_rem_ties = underfull ? k_keep : rem_k;
}

__global__ void compressor_pool_r2_branch_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    __nv_bfloat16* __restrict__ pooled_out,
    int anchor_row,
    int branch_off,
    int branch_len,
    int fork_pos,
    int head_dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    float prev_kv = (anchor_row >= 0) ? raw_kv[static_cast<size_t>(anchor_row) * head_dim + d] : 0.0f;
    float prev_sc = (anchor_row >= 0) ? raw_sc[static_cast<size_t>(anchor_row) * head_dim + d] : 0.0f;
    int out_g = 0;
    for (int j = 0; j < branch_len; ++j) {
        const int gpos = fork_pos + j;
        const float kv_v = raw_kv[static_cast<size_t>(branch_off + j) * head_dim + d];
        const float sc_v = raw_sc[static_cast<size_t>(branch_off + j) * head_dim + d];
        if ((gpos & 1) == 1) {
            const float mx = fmaxf(prev_sc, sc_v);
            const float e0 = expf(prev_sc - mx);
            const float e1 = expf(sc_v - mx);
            const float denom = fmaxf(e0 + e1, 1e-30f);
            pooled_out[static_cast<size_t>(out_g) * head_dim + d] =
                __float2bfloat16((e0 * prev_kv + e1 * kv_v) / denom);
            ++out_g;
        }
        prev_kv = kv_v;
        prev_sc = sc_v;
    }
}

__global__ void csa2_tree_2branch_topk_merge_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_idxs,
    int start_pos,
    int len_a,
    int shared_p,
    int win,
    int sw_len,
    int sw_topk,
    int sw_hist_len,
    int total_comp_len,
    int comp_a_end,
    int fork_g,
    int comp_topk,
    int ratio,
    int mode,
    const uint8_t* __restrict__ cand_mask,
    int cand_block_size,
    size_t cand_mask_row_bytes) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int total_topk = sw_topk + comp_topk;
    int32_t* dst = out_idxs + static_cast<size_t>(s) * total_topk;

    const bool is_b = (s >= len_a);
    const int j_b = s - len_a;
    const int trunk_anc = sw_hist_len + 1 + shared_p;  // history + root + shared_p
    const int cur_pos = is_b ? (start_pos + 1 + shared_p + j_b) : (start_pos + s);

    if (!is_b) {
        const int q_lin = sw_hist_len + s;
        const int base = max(0, q_lin - win + 1);
        for (int j = tid; j < sw_topk; j += 256) {
            const int idx = base + j;
            dst[j] = (idx <= q_lin) ? idx : -1;
        }
    } else {
        const int n_anc = trunk_anc + j_b + 1;
        const int valid = min(n_anc, win);
        const int skip = n_anc - valid;
        for (int j = tid; j < sw_topk; j += 256) {
            if (j < valid) {
                const int a_idx = skip + j;
                dst[j] = (a_idx < trunk_anc) ? a_idx : (sw_hist_len + len_a + (a_idx - trunk_anc));
            } else {
                dst[j] = -1;
            }
        }
    }

    if (comp_topk <= 0 || mode == 1) return;

    const int logical_reach = (ratio > 0) ? ((cur_pos + 1) / ratio) : 0;
    const int reach_a = min(logical_reach, comp_a_end);
    const int b_groups_avail = max(0, total_comp_len - comp_a_end);
    const int reach_b_pre = min(logical_reach, fork_g);
    const int reach_b_own = min(max(0, logical_reach - fork_g), b_groups_avail);
    const int eff_comp_cnt = is_b ? (reach_b_pre + reach_b_own) : reach_a;

    const uint8_t* cm_row = (cand_mask && cand_mask_row_bytes > 0)
        ? (cand_mask + static_cast<size_t>(s) * cand_mask_row_bytes) : nullptr;
    auto is_comp_valid = [&](int t) -> bool {
        const bool causal_ok = (!is_b) ? (t < reach_a)
            : ((t < reach_b_pre) || (t >= comp_a_end && t < comp_a_end + reach_b_own));
        if (!causal_ok) return false;
        if (!cm_row) return true;
        if (cand_block_size > 0) {
            const int b = t / cand_block_size;
            return ((cm_row[b >> 3] >> (b & 7)) & 1u) != 0u;
        }
        return cm_row[t] != 0u;
    };
    const int scan_limit = is_b ? (comp_a_end + reach_b_own) : reach_a;
    int32_t* cdst = dst + sw_topk;
    const float* sc_row = scores ? (scores + static_cast<size_t>(s) * total_comp_len) : nullptr;

    if (mode == 2 || !sc_row || eff_comp_cnt <= comp_topk) {
        const int drop = max(0, eff_comp_cnt - comp_topk);
        for (int j = tid; j < comp_topk; j += 256) {
            const int ord = drop + j;
            if (ord < eff_comp_cnt) {
                const int cidx = (!is_b || ord < reach_b_pre) ? ord : (comp_a_end + (ord - reach_b_pre));
                cdst[j] = sw_len + cidx;
            } else {
                cdst[j] = -1;
            }
        }
        return;
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;
    __shared__ int s_hist[256];
    uint32_t thresh = 0u;
    int rem_ties = 0;
    if (scan_limit > 0) {
        tree_radix_select_kth_u32(
            scan_limit, comp_topk, tid, s_hist, is_comp_valid,
            [&](int t) {
                const float sv = __ldg(sc_row + t);
                return tree_float_to_ordered_u32(isnan(sv) ? -INFINITY : sv);
            },
            thresh, rem_ties);
    }

    __shared__ int s_out_pos;
    __shared__ int s_tie_used;
    __shared__ int s_w_tie[8];
    __shared__ int s_w_sel[8];
    if (tid == 0) {
        s_out_pos = 0;
        s_tie_used = 0;
    }
    __syncthreads();

    for (int t0 = 0; t0 < scan_limit; t0 += 256) {
        const int t = t0 + tid;
        bool is_gt = false, is_tie = false;
        if (t < scan_limit && is_comp_valid(t)) {
            const float sv = __ldg(sc_row + t);
            const uint32_t u = tree_float_to_ordered_u32(isnan(sv) ? -INFINITY : sv);
            is_gt = (u > thresh);
            is_tie = (u == thresh);
        }
        const uint32_t tie_ballot = __ballot_sync(0xFFFFFFFFu, is_tie);
        const int tie_in_warp = __popc(tie_ballot & lane_mask);
        if (lane == 0) s_w_tie[wid] = __popc(tie_ballot);
        __syncthreads();

        int tie_base = 0, tie_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_w_tie[w];
            if (w < wid) tie_base += wc;
            tie_tot += wc;
        }
        const bool sel = is_gt || (is_tie && (s_tie_used + tie_base + tie_in_warp < rem_ties));
        const uint32_t sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        const int sel_in_warp = __popc(sel_ballot & lane_mask);
        if (lane == 0) s_w_sel[wid] = __popc(sel_ballot);
        __syncthreads();

        int sel_base = 0, sel_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_w_sel[w];
            if (w < wid) sel_base += wc;
            sel_tot += wc;
        }
        if (sel) {
            const int out_i = s_out_pos + sel_base + sel_in_warp;
            if (out_i < comp_topk) cdst[out_i] = sw_len + t;
        }
        if (tid == 0) {
            s_out_pos += sel_tot;
            s_tie_used += tie_tot;
        }
        __syncthreads();
    }
    for (int j = s_out_pos + tid; j < comp_topk; j += 256) cdst[j] = -1;
}

}  // namespace

void launch_compressor_pool_r2_branch(
    const float* raw_kv,
    const float* raw_sc,
    __nv_bfloat16* pooled_out,
    int anchor_row,
    int branch_off,
    int branch_len,
    int fork_pos,
    int head_dim,
    cudaStream_t stream) {
    if (branch_len <= 0 || head_dim <= 0) return;
    const int blocks_x = (head_dim + 255) / 256;
    compressor_pool_r2_branch_kernel<<<blocks_x, 256, 0, stream>>>(
        raw_kv, raw_sc, pooled_out, anchor_row, branch_off, branch_len, fork_pos, head_dim);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_tree_2branch_topk_merge(
    const float* scores,
    int32_t* out_idxs,
    int total_seqlen,
    int start_pos,
    int len_a,
    int shared_p,
    int win,
    int sw_len,
    int sw_topk,
    int sw_hist_len,
    int total_comp_len,
    int comp_a_end,
    int fork_g,
    int comp_topk,
    int ratio,
    int mode,
    cudaStream_t stream,
    const uint8_t* cand_mask,
    int cand_block_size,
    size_t cand_mask_row_bytes) {
    if (total_seqlen <= 0) return;
    csa2_tree_2branch_topk_merge_kernel<<<total_seqlen, 256, 0, stream>>>(
        scores, out_idxs, start_pos, len_a, shared_p, win, sw_len, sw_topk, sw_hist_len,
        total_comp_len, comp_a_end, fork_g, comp_topk, ratio, mode,
        cand_mask, cand_block_size, cand_mask_row_bytes);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
