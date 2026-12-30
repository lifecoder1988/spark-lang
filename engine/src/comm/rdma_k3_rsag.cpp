#include "rdma_c2c_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include "spark/kernels_elem.cuh"

#include <algorithm>
#include <cstdint>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

namespace {

inline void split_dual_bytes(size_t total_b, bool dual, size_t& b0, size_t& b1) {
    if (!dual) {
        b0 = total_b;
        b1 = 0;
        return;
    }
    b0 = (total_b / 2) & ~static_cast<size_t>(63);
    b1 = total_b - b0;
}

struct RsagChunk {
    uint8_t* p_lo_ptr = nullptr;
    uint8_t* p_hi_ptr = nullptr;
    uint8_t* my_ptr = nullptr;
    size_t b0[3]{};
    size_t b1[3]{};
    bool cdual = false;
    uint64_t seq_rs = 0;
    size_t rx_rs = 0;
    uint64_t seq_ag = 0;
    size_t rx_ag = 0;
};

inline bool make_rsag_chunk(void* buf, size_t count, size_t ci, size_t max_chunk_e, size_t elem_sz,
                            int rank, int p_lo, int p_hi, bool use_dual, size_t dual_thresh, RsagChunk& c) {
    const size_t elem_off = ci * max_chunk_e;
    const size_t ce = std::min(max_chunk_e, count - elem_off);
    const size_t align_e = 64 / elem_sz;
    if (ce < 3 * align_e) return false;
    const size_t s_elem = ((ce / 3) / align_e) * align_e;
    const size_t s_off[3] = {0, s_elem, 2 * s_elem};
    const size_t s_bytes[3] = {s_elem * elem_sz, s_elem * elem_sz, (ce - 2 * s_elem) * elem_sz};
    c.cdual = use_dual && (std::min({s_bytes[0], s_bytes[1], s_bytes[2]}) >= dual_thresh);
    for (int r = 0; r < 3; ++r) split_dual_bytes(s_bytes[r], c.cdual, c.b0[r], c.b1[r]);
    uint8_t* cptr = static_cast<uint8_t*>(buf) + elem_off * elem_sz;
    c.p_lo_ptr = cptr + s_off[p_lo] * elem_sz;
    c.p_hi_ptr = cptr + s_off[p_hi] * elem_sz;
    c.my_ptr = cptr + s_off[rank] * elem_sz;
    return true;
}

inline void enqueue_rsag_finish_ag(const RsagChunk& c, int p_lo, int p_hi,
                                   PeerConn& pc_lo, PeerConn& pc_hi,
                                   const uint64_t* rx_seq_p, cudaStream_t stream) {
    kernels::launch_c2c_wait_doorbell(rx_seq_p, c.seq_ag, stream);
    kernels::launch_c2c_copy2_bytes(
        c.p_lo_ptr, static_cast<const uint8_t*>(pc_lo.rails[0].recv_dev) + c.rx_ag, c.b0[p_lo],
        c.p_hi_ptr, static_cast<const uint8_t*>(pc_hi.rails[0].recv_dev) + c.rx_ag, c.b0[p_hi], rx_seq_p, stream);
    if (c.cdual) {
        kernels::launch_c2c_copy2_bytes(
            c.p_lo_ptr + c.b0[p_lo], static_cast<const uint8_t*>(pc_lo.rails[1].recv_dev) + c.rx_ag, c.b1[p_lo],
            c.p_hi_ptr + c.b0[p_hi], static_cast<const uint8_t*>(pc_hi.rails[1].recv_dev) + c.rx_ag, c.b1[p_hi],
            rx_seq_p, stream);
    }
}

}  // namespace

void RdmaCommunicator::c2c_proxy_exec_3node_rs(
    uint64_t seq, size_t tx_off, size_t rx_off,
    size_t b_lo0, size_t b_lo1, size_t b_hi0, size_t b_hi1,
    size_t rx_b0, size_t rx_b1, bool dual_rail) {
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    c2c_proxy_wait_tx_doorbell(seq, "3-node-rs");

    PeerRailQp& lo0 = pc_lo.rails[0];
    PeerRailQp& hi0 = pc_hi.rails[0];
    const uint64_t wr_lo0 = static_cast<uint64_t>(p_lo) * 16 + 0;
    const uint64_t wr_hi0 = static_cast<uint64_t>(p_hi) * 16 + 0;
    post_send_only_wr(lo0, lo0.send_buf + tx_off, lo0.send_mr->lkey, rx_off, b_lo0,
                      wr_lo0, /*selective_sig=*/false, &c2c_proxy_->stop, "rs-lo0");
    post_send_only_wr(hi0, hi0.send_buf + tx_off, hi0.send_mr->lkey, rx_off, b_hi0,
                      wr_hi0, /*selective_sig=*/false, &c2c_proxy_->stop, "rs-hi0");
    if (dual_rail) {
        PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi1 = pc_hi.rails[1];
        const uint64_t wr_lo1 = static_cast<uint64_t>(p_lo) * 16 + 4;
        const uint64_t wr_hi1 = static_cast<uint64_t>(p_hi) * 16 + 4;
        post_send_only_wr(lo1, lo1.send_buf + tx_off, lo1.send_mr->lkey, rx_off, b_lo1,
                          wr_lo1, /*selective_sig=*/false, &c2c_proxy_->stop, "rs-lo1");
        post_send_only_wr(hi1, hi1.send_buf + tx_off, hi1.send_mr->lkey, rx_off, b_hi1,
                          wr_hi1, /*selective_sig=*/false, &c2c_proxy_->stop, "rs-hi1");
        ibv_cq* rcqs[4] = {lo0.recv_cq, lo1.recv_cq, hi0.recv_cq, hi1.recv_cq};
        const size_t exp[4] = {rx_b0, rx_b1, rx_b0, rx_b1};
        poll_recv_cqs_until_done(rcqs, exp, 4, &c2c_proxy_->stop, "rs-dual");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(lo0, wr_lo0 + 1, "rs-lo0");
        post_recv_only_wr(hi0, wr_hi0 + 1, "rs-hi0");
        post_recv_only_wr(lo1, wr_lo1 + 1, "rs-lo1");
        post_recv_only_wr(hi1, wr_hi1 + 1, "rs-hi1");
    } else {
        ibv_cq* rcqs[2] = {lo0.recv_cq, hi0.recv_cq};
        const size_t exp[2] = {rx_b0, rx_b0};
        poll_recv_cqs_until_done(rcqs, exp, 2, &c2c_proxy_->stop, "rs-single");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(lo0, wr_lo0 + 1, "rs-lo0");
        post_recv_only_wr(hi0, wr_hi0 + 1, "rs-hi0");
    }
}

void RdmaCommunicator::c2c_proxy_exec_3node_ag(
    uint64_t seq, size_t tx_off, size_t rx_off,
    size_t tx_b0, size_t tx_b1,
    size_t rx_lo0, size_t rx_lo1, size_t rx_hi0, size_t rx_hi1, bool dual_rail) {
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    c2c_proxy_wait_tx_doorbell(seq, "3-node-ag");

    PeerRailQp& lo0 = pc_lo.rails[0];
    PeerRailQp& hi0 = pc_hi.rails[0];
    const uint64_t wr_lo0 = static_cast<uint64_t>(p_lo) * 16 + 0;
    const uint64_t wr_hi0 = static_cast<uint64_t>(p_hi) * 16 + 0;
    // AG sends our own reduced 1/3 shard to both peers via shared_lo_send_mr (zero memcpy!).
    post_send_only_wr(lo0, lo0.send_buf + tx_off, lo0.send_mr->lkey, rx_off, tx_b0,
                      wr_lo0, /*selective_sig=*/false, &c2c_proxy_->stop, "ag-lo0");
    post_send_only_wr(hi0, lo0.send_buf + tx_off, hi0.shared_lo_send_mr->lkey, rx_off, tx_b0,
                      wr_hi0, /*selective_sig=*/false, &c2c_proxy_->stop, "ag-hi0");
    if (dual_rail) {
        PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi1 = pc_hi.rails[1];
        const uint64_t wr_lo1 = static_cast<uint64_t>(p_lo) * 16 + 4;
        const uint64_t wr_hi1 = static_cast<uint64_t>(p_hi) * 16 + 4;
        post_send_only_wr(lo1, lo1.send_buf + tx_off, lo1.send_mr->lkey, rx_off, tx_b1,
                          wr_lo1, /*selective_sig=*/false, &c2c_proxy_->stop, "ag-lo1");
        post_send_only_wr(hi1, lo1.send_buf + tx_off, hi1.shared_lo_send_mr->lkey, rx_off, tx_b1,
                          wr_hi1, /*selective_sig=*/false, &c2c_proxy_->stop, "ag-hi1");
        ibv_cq* rcqs[4] = {lo0.recv_cq, lo1.recv_cq, hi0.recv_cq, hi1.recv_cq};
        const size_t exp[4] = {rx_lo0, rx_lo1, rx_hi0, rx_hi1};
        poll_recv_cqs_until_done(rcqs, exp, 4, &c2c_proxy_->stop, "ag-dual");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(lo0, wr_lo0 + 1, "ag-lo0");
        post_recv_only_wr(hi0, wr_hi0 + 1, "ag-hi0");
        post_recv_only_wr(lo1, wr_lo1 + 1, "ag-lo1");
        post_recv_only_wr(hi1, wr_hi1 + 1, "ag-hi1");
    } else {
        ibv_cq* rcqs[2] = {lo0.recv_cq, hi0.recv_cq};
        const size_t exp[2] = {rx_lo0, rx_hi0};
        poll_recv_cqs_until_done(rcqs, exp, 2, &c2c_proxy_->stop, "ag-single");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(lo0, wr_lo0 + 1, "ag-lo0");
        post_recv_only_wr(hi0, wr_hi0 + 1, "ag-hi0");
    }
}

bool RdmaCommunicator::try_all_reduce_3node_rsag_c2c(void* buf,
                                                     size_t count,
                                                     size_t bytes,
                                                     bool is_bf16,
                                                     cudaStream_t stream) {
    if (world_size_ != 3 || !cluster_c2c_async_ok_ || !c2c_proxy_ || bytes < (512ULL * 1024ULL)) return false;
    const size_t elem_sz = is_bf16 ? sizeof(uint16_t) : sizeof(float);
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    const bool use_dual = cluster_dual_rail_ok_;
    const size_t max_shard_b = use_dual ? (2 * RDMA_LARGE_C2C_SLOT_BYTES - 256) : (RDMA_LARGE_C2C_SLOT_BYTES - 128);
    const size_t max_chunk_e = (3 * max_shard_b) / elem_sz;
    const size_t n_chunks = (count + max_chunk_e - 1) / max_chunk_e;

    auto alloc_seq = [&]() -> uint64_t {
        const uint64_t s = ++c2c_proxy_->next_submit_seq;
        while (s - c2c_proxy_->completed_seq.load(std::memory_order_acquire) >= (RdmaC2cProxyState::kQueueCap - 1)) {
            if (c2c_proxy_->has_error.load(std::memory_order_acquire)) drain_async_c2c(false);
            cpu_relax_spin();
        }
        return s;
    };
    auto submit_desc = [&](const AsyncC2cDesc& desc) {
        c2c_proxy_->ring[desc.seq & (RdmaC2cProxyState::kQueueCap - 1)] = desc;
        c2c_proxy_->submitted_seq.store(desc.seq, std::memory_order_release);
        if (c2c_proxy_->sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
            c2c_proxy_->cv.notify_one();
        }
    };
    uint32_t* blk_base = gpu_blk_cnt_dev_ ? gpu_blk_cnt_dev_ : c2c_proxy_->mbox_dev->stage_blk_cnt;
    const auto* rx_seq_p = &c2c_proxy_->mbox_dev->async_rx_seq;

    auto stage_rs = [&](RsagChunk& c) {
        c.seq_rs = alloc_seq();
        const size_t sl = static_cast<size_t>((c2c_proxy_->large_cursor++) & (RDMA_LARGE_C2C_SLOTS - 1));
        const size_t tx = RDMA_LARGE_C2C_TX_BASE + sl * RDMA_LARGE_C2C_SLOT_BYTES;
        c.rx_rs = RDMA_LARGE_C2C_RX_BASE + sl * RDMA_LARGE_C2C_SLOT_BYTES;
        if (c.cdual) {
            kernels::launch_stage_and_signal_sys(
                c.p_lo_ptr, static_cast<uint8_t*>(pc_lo.rails[0].send_dev) + tx, c.b0[p_lo],
                c.p_lo_ptr + c.b0[p_lo], static_cast<uint8_t*>(pc_lo.rails[1].send_dev) + tx, c.b1[p_lo],
                nullptr, 0, stream, nullptr);
            kernels::launch_stage_and_signal_sys(
                c.p_hi_ptr, static_cast<uint8_t*>(pc_hi.rails[0].send_dev) + tx, c.b0[p_hi],
                c.p_hi_ptr + c.b0[p_hi], static_cast<uint8_t*>(pc_hi.rails[1].send_dev) + tx, c.b1[p_hi],
                &c2c_proxy_->mbox_dev->async_tx_seq, c.seq_rs, stream, &blk_base[c.seq_rs & 3u]);
        } else {
            kernels::launch_stage_and_signal_sys(
                c.p_lo_ptr, static_cast<uint8_t*>(pc_lo.rails[0].send_dev) + tx, c.b0[p_lo],
                c.p_hi_ptr, static_cast<uint8_t*>(pc_hi.rails[0].send_dev) + tx, c.b0[p_hi],
                &c2c_proxy_->mbox_dev->async_tx_seq, c.seq_rs, stream, &blk_base[c.seq_rs & 3u]);
        }
        submit_desc(AsyncC2cDesc{c.seq_rs, tx, c.rx_rs, c.b0[p_lo], c.b1[p_lo], c.b0[p_hi], c.b1[p_hi],
                                 c.b0[rank_], c.b1[rank_], AsyncC2cOp::Rs3Node, c.cdual, false, false});
    };
    auto reduce_and_stage_ag = [&](RsagChunk& c) {
        enqueue_c2c_wait_reduce(c.my_ptr, c.seq_rs, c.rx_rs, c.b0[rank_] / elem_sz, c.b1[rank_] / elem_sz,
                                c.cdual, is_bf16, stream);
        c.seq_ag = alloc_seq();
        const size_t sl = static_cast<size_t>((c2c_proxy_->large_cursor++) & (RDMA_LARGE_C2C_SLOTS - 1));
        const size_t tx = RDMA_LARGE_C2C_TX_BASE + sl * RDMA_LARGE_C2C_SLOT_BYTES;
        c.rx_ag = RDMA_LARGE_C2C_RX_BASE + sl * RDMA_LARGE_C2C_SLOT_BYTES;
        kernels::launch_stage_and_signal_sys(
            c.my_ptr, static_cast<uint8_t*>(pc_lo.rails[0].send_dev) + tx, c.b0[rank_],
            c.cdual ? (c.my_ptr + c.b0[rank_]) : nullptr,
            c.cdual ? (static_cast<uint8_t*>(pc_lo.rails[1].send_dev) + tx) : nullptr, c.b1[rank_],
            &c2c_proxy_->mbox_dev->async_tx_seq, c.seq_ag, stream, &blk_base[c.seq_ag & 3u]);
        submit_desc(AsyncC2cDesc{c.seq_ag, tx, c.rx_ag, c.b0[rank_], c.b1[rank_], c.b0[p_hi], c.b1[p_hi],
                                 c.b0[p_lo], c.b1[p_lo], AsyncC2cOp::Ag3Node, c.cdual, true, false});
    };

    const size_t dual_th = dual_rail_threshold_bytes();
    for (size_t ci = 0; ci < n_chunks; ) {
        RsagChunk c0{}, c1{};
        if (!make_rsag_chunk(buf, count, ci, max_chunk_e, elem_sz, rank_, p_lo, p_hi, use_dual, dual_th, c0)) {
            const size_t elem_off = ci * max_chunk_e;
            const size_t ce = std::min(max_chunk_e, count - elem_off);
            return (ci == 0) ? false : try_all_reduce_c2c_async(
                static_cast<uint8_t*>(buf) + elem_off * elem_sz, ce, ce * elem_sz, is_bf16, stream);
        }
        if (ci + 1 < n_chunks &&
            make_rsag_chunk(buf, count, ci + 1, max_chunk_e, elem_sz, rank_, p_lo, p_hi, use_dual, dual_th, c1)) {
            stage_rs(c0); stage_rs(c1);
            reduce_and_stage_ag(c0); reduce_and_stage_ag(c1);
            enqueue_rsag_finish_ag(c0, p_lo, p_hi, pc_lo, pc_hi, rx_seq_p, stream);
            enqueue_rsag_finish_ag(c1, p_lo, p_hi, pc_lo, pc_hi, rx_seq_p, stream);
            ci += 2;
        } else {
            stage_rs(c0); reduce_and_stage_ag(c0);
            enqueue_rsag_finish_ag(c0, p_lo, p_hi, pc_lo, pc_hi, rx_seq_p, stream);
            ci += 1;
        }
    }
    c2c_proxy_->last_gpu_stream = stream;
    c2c_proxy_->gpu_inflight = true;
    return true;
}

}  // namespace rdma_internal
#endif

}  // namespace spark
