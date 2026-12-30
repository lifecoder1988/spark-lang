#include "rdma_c2c_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include "spark/kernels_elem.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

void RdmaCommunicator::RdmaC2cProxyDeleter::operator()(RdmaC2cProxyState* p) const noexcept {
    delete p;
}

void RdmaCommunicator::init_c2c_async_proxy() {
    if (world_size_ != 2 && world_size_ != 3) return;

    bool local_c2c = RuntimeConfig::global().rdma_async_doorbell &&
                     (doorbell_pinned_ && doorbell_host_ != nullptr && doorbell_dev_ != nullptr);
    bool local_dual = true;
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        const PeerConn& pc = peers_[p];
        if (pc.n_rails < 1) local_c2c = false;
        if (pc.n_rails < 2) local_dual = false;
        for (int r = 0; r < pc.n_rails; ++r) {
            const PeerRailQp& pq = pc.rails[r];
            if (!pq.cuda_pinned || !pq.send_dev || !pq.recv_dev) local_c2c = false;
        }
    }
    if (world_size_ == 3) {
        const int p_hi = (rank_ == 2) ? 1 : 2;
        if (!peers_[p_hi].rails[0].shared_lo_send_mr) local_c2c = false;
        if (local_dual && !peers_[p_hi].rails[1].shared_lo_send_mr) local_dual = false;
    }

    const uint8_t my_caps = (local_c2c ? 1u : 0u) | (local_dual ? 2u : 0u);
    uint8_t all_caps = my_caps;
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        uint8_t peer_caps = 0u;
        if (rank_ < p) {
            send_exact(peers_[p].ctrl_fd, &my_caps, sizeof(my_caps));
            recv_exact(peers_[p].ctrl_fd, &peer_caps, sizeof(peer_caps));
        } else {
            recv_exact(peers_[p].ctrl_fd, &peer_caps, sizeof(peer_caps));
            send_exact(peers_[p].ctrl_fd, &my_caps, sizeof(my_caps));
        }
        all_caps &= peer_caps;
    }
    cluster_c2c_async_ok_ = ((all_caps & 1u) != 0u);
    cluster_dual_rail_ok_ = ((all_caps & 2u) != 0u);
    if (!cluster_c2c_async_ok_) return;

    c2c_proxy_.reset(std::make_unique<RdmaC2cProxyState>().release());
    c2c_proxy_->mbox_host = reinterpret_cast<C2cRdmaMailbox*>(doorbell_host_);
    c2c_proxy_->mbox_dev = reinterpret_cast<C2cRdmaMailbox*>(doorbell_dev_);
    std::memset(c2c_proxy_->mbox_host, 0, sizeof(C2cRdmaMailbox));
    c2c_proxy_->worker = std::thread([this]() { c2c_proxy_worker_loop(); });
}

void RdmaCommunicator::stop_c2c_async_proxy() noexcept {
    if (!c2c_proxy_) return;
    const uint64_t target = c2c_proxy_->submitted_seq.load(std::memory_order_relaxed);
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    while (c2c_proxy_->send_clean_seq.load(std::memory_order_acquire) < target &&
           !c2c_proxy_->has_error.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() > drain_deadline) break;
        cpu_relax_spin();
    }
    const bool drained_ok = (c2c_proxy_->completed_seq.load(std::memory_order_acquire) >= target) &&
                            !c2c_proxy_->has_error.load(std::memory_order_acquire);
    if (!drained_ok && c2c_proxy_->mbox_host) {
        __atomic_store_n(&c2c_proxy_->mbox_host->async_abort, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, UINT64_MAX, __ATOMIC_RELEASE);
    }
    c2c_proxy_->stop.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
        c2c_proxy_->cv.notify_all();
    }
    if (c2c_proxy_->worker.joinable()) c2c_proxy_->worker.join();
    if (drained_ok && c2c_proxy_->gpu_inflight && c2c_proxy_->last_gpu_stream != nullptr) {
        try {
            if (!c2c_proxy_->gpu_done_ev) {
                SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&c2c_proxy_->gpu_done_ev, cudaEventDisableTiming));
            }
            SPARK_CUDA_CHECK(cudaEventRecord(c2c_proxy_->gpu_done_ev, c2c_proxy_->last_gpu_stream));
            SPARK_CUDA_CHECK(cudaEventSynchronize(c2c_proxy_->gpu_done_ev));
        } catch (...) {
        }
        c2c_proxy_->gpu_inflight = false;
    }
    if (c2c_proxy_->gpu_done_ev) {
        cudaEventDestroy(c2c_proxy_->gpu_done_ev);
        c2c_proxy_->gpu_done_ev = nullptr;
    }
    c2c_proxy_.reset();
    cluster_c2c_async_ok_ = false;
}

void RdmaCommunicator::drain_async_c2c(bool sync_gpu_stream) {
    if (!c2c_proxy_) return;
    const uint64_t target = c2c_proxy_->submitted_seq.load(std::memory_order_relaxed);
    while (c2c_proxy_->send_clean_seq.load(std::memory_order_acquire) < target) {
        if (c2c_proxy_->has_error.load(std::memory_order_acquire)) break;
        cpu_relax_spin();
    }
    if (sync_gpu_stream && c2c_proxy_->gpu_inflight && c2c_proxy_->last_gpu_stream != nullptr) {
        if (!c2c_proxy_->gpu_done_ev) {
            SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&c2c_proxy_->gpu_done_ev, cudaEventDisableTiming));
        }
        SPARK_CUDA_CHECK(cudaEventRecord(c2c_proxy_->gpu_done_ev, c2c_proxy_->last_gpu_stream));
        SPARK_CUDA_CHECK(cudaEventSynchronize(c2c_proxy_->gpu_done_ev));
        c2c_proxy_->gpu_inflight = false;
    }
    if (c2c_proxy_->has_error.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
        throw std::runtime_error(c2c_proxy_->error_msg.empty()
                                     ? "Async C2C RDMA collective failed"
                                     : c2c_proxy_->error_msg);
    }
}

void RdmaCommunicator::c2c_proxy_wait_tx_doorbell(uint64_t seq, const char* tag) {
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point tx_deadline{};
    bool tx_deadline_set = false;
    while (__atomic_load_n(&c2c_proxy_->mbox_host->async_tx_seq, __ATOMIC_ACQUIRE) < seq) {
        if (c2c_proxy_->stop.load(std::memory_order_acquire)) {
            throw std::runtime_error(std::string(tag) + ": GPU TX doorbell aborted on shutdown");
        }
        cpu_relax_spin();
        if ((++spins & 4095u) == 0u) {
            const auto now = std::chrono::steady_clock::now();
            if (!tx_deadline_set) {
                tx_deadline = now + std::chrono::seconds(15);
                tx_deadline_set = true;
            } else if (now > tx_deadline) {
                throw std::runtime_error(std::string(tag) + ": GPU TX doorbell timed out (15s)");
            }
        }
    }
}

void RdmaCommunicator::c2c_proxy_reap_send_cqs(bool block_all) {
    const uint32_t limit = block_all ? 0u : 1u;
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        PeerConn& pc = peers_[p];
        for (int r = 0; r < pc.n_rails; ++r) {
            if (pc.rails[r].pending_send_cq > 0) {
                reap_send_cq_qp(pc.rails[r], limit, &c2c_proxy_->stop, "c2c-send-reap");
            }
        }
    }
}

void RdmaCommunicator::c2c_proxy_exec_2node(
    uint64_t seq, size_t tx_off, size_t rx_off, size_t b0, size_t b1, bool dual_rail, bool small_ring) {
    const int peer = 1 - rank_;
    PeerConn& pc = peers_[peer];
    c2c_proxy_wait_tx_doorbell(seq, "2-node");

    PeerRailQp& q0 = pc.rails[0];
    const uint64_t wr0 = static_cast<uint64_t>(peer) * 16 + 0;
    post_send_only_wr(q0, q0.send_buf + tx_off, q0.send_mr->lkey, rx_off, b0, wr0, small_ring, &c2c_proxy_->stop, "2-node-r0");
    if (dual_rail) {
        PeerRailQp& q1 = pc.rails[1];
        const uint64_t wr1 = static_cast<uint64_t>(peer) * 16 + 4;
        post_send_only_wr(q1, q1.send_buf + tx_off, q1.send_mr->lkey, rx_off, b1, wr1, small_ring, &c2c_proxy_->stop, "2-node-r1");
        ibv_cq* rcqs[2] = {q0.recv_cq, q1.recv_cq};
        const size_t exp[2] = {b0, b1};
        poll_recv_cqs_until_done(rcqs, exp, 2, &c2c_proxy_->stop, "2-node-dual");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(q0, wr0 + 1, "2-node-r0");
        post_recv_only_wr(q1, wr1 + 1, "2-node-r1");
    } else {
        ibv_cq* rcqs[1] = {q0.recv_cq};
        const size_t exp[1] = {b0};
        poll_recv_cqs_until_done(rcqs, exp, 1, &c2c_proxy_->stop, "2-node-single");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(q0, wr0 + 1, "2-node-r0");
    }
}

void RdmaCommunicator::c2c_proxy_exec_3node(
    uint64_t seq, size_t tx_off, size_t rx_off, size_t b0, size_t b1, bool dual_rail, bool share_lo, bool small_ring) {
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    c2c_proxy_wait_tx_doorbell(seq, "3-node");

    PeerRailQp& lo0 = pc_lo.rails[0];
    PeerRailQp& hi0 = pc_hi.rails[0];
    const uint64_t wr_lo0 = static_cast<uint64_t>(p_lo) * 16 + 0;
    const uint64_t wr_hi0 = static_cast<uint64_t>(p_hi) * 16 + 0;
    post_send_only_wr(lo0, lo0.send_buf + tx_off, lo0.send_mr->lkey, rx_off, b0,
                      wr_lo0, small_ring, &c2c_proxy_->stop, "3-node-lo0");
    post_send_only_wr(hi0, (share_lo ? lo0.send_buf : hi0.send_buf) + tx_off,
                      share_lo ? hi0.shared_lo_send_mr->lkey : hi0.send_mr->lkey,
                      rx_off, b0, wr_hi0, small_ring, &c2c_proxy_->stop, "3-node-hi0");
    if (dual_rail) {
        PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi1 = pc_hi.rails[1];
        const uint64_t wr_lo1 = static_cast<uint64_t>(p_lo) * 16 + 4;
        const uint64_t wr_hi1 = static_cast<uint64_t>(p_hi) * 16 + 4;
        post_send_only_wr(lo1, lo1.send_buf + tx_off, lo1.send_mr->lkey, rx_off, b1,
                          wr_lo1, small_ring, &c2c_proxy_->stop, "3-node-lo1");
        post_send_only_wr(hi1, (share_lo ? lo1.send_buf : hi1.send_buf) + tx_off,
                          share_lo ? hi1.shared_lo_send_mr->lkey : hi1.send_mr->lkey,
                          rx_off, b1, wr_hi1, small_ring, &c2c_proxy_->stop, "3-node-hi1");
        ibv_cq* rcqs[4] = {lo0.recv_cq, lo1.recv_cq, hi0.recv_cq, hi1.recv_cq};
        const size_t exp[4] = {b0, b1, b0, b1};
        poll_recv_cqs_until_done(rcqs, exp, 4, &c2c_proxy_->stop, "3-node-dual");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(lo0, wr_lo0 + 1, "3-node-lo0");
        post_recv_only_wr(hi0, wr_hi0 + 1, "3-node-hi0");
        post_recv_only_wr(lo1, wr_lo1 + 1, "3-node-lo1");
        post_recv_only_wr(hi1, wr_hi1 + 1, "3-node-hi1");
    } else {
        ibv_cq* rcqs[2] = {lo0.recv_cq, hi0.recv_cq};
        const size_t exp[2] = {b0, b0};
        poll_recv_cqs_until_done(rcqs, exp, 2, &c2c_proxy_->stop, "3-node-single");
        __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, seq, __ATOMIC_RELEASE);
        post_recv_only_wr(lo0, wr_lo0 + 1, "3-node-lo0");
        post_recv_only_wr(hi0, wr_hi0 + 1, "3-node-hi0");
    }
}

void RdmaCommunicator::c2c_proxy_worker_loop() {
    pin_thread_to_perf_core();
    uint64_t next_seq = 1;
    uint32_t idle_spins = 0;
    while (!c2c_proxy_->stop.load(std::memory_order_acquire)) {
        const uint64_t sub = c2c_proxy_->submitted_seq.load(std::memory_order_acquire);
        if (next_seq <= sub) {
            idle_spins = 0;
            const AsyncC2cDesc desc = c2c_proxy_->ring[next_seq & (RdmaC2cProxyState::kQueueCap - 1)];
            try {
                if (desc.op == AsyncC2cOp::Rs3Node) {
                    c2c_proxy_exec_3node_rs(next_seq, desc.tx_off, desc.rx_off, desc.b0, desc.b1,
                                            desc.b_hi0, desc.b_hi1, desc.rx_b0, desc.rx_b1, desc.dual_rail);
                } else if (desc.op == AsyncC2cOp::Ag3Node) {
                    c2c_proxy_exec_3node_ag(next_seq, desc.tx_off, desc.rx_off, desc.b0, desc.b1,
                                            desc.rx_b0, desc.rx_b1, desc.b_hi0, desc.b_hi1, desc.dual_rail);
                } else if (world_size_ == 2) {
                    c2c_proxy_exec_2node(next_seq, desc.tx_off, desc.rx_off, desc.b0, desc.b1,
                                         desc.dual_rail, desc.small_ring);
                } else {
                    c2c_proxy_exec_3node(next_seq, desc.tx_off, desc.rx_off, desc.b0, desc.b1,
                                         desc.dual_rail, desc.share_lo, desc.small_ring);
                }
                c2c_proxy_reap_send_cqs(/*block_all=*/false);
                c2c_proxy_->completed_seq.store(next_seq, std::memory_order_release);
                ++next_seq;
                if (next_seq > c2c_proxy_->submitted_seq.load(std::memory_order_acquire)) {
                    c2c_proxy_reap_send_cqs(/*block_all=*/true);
                    c2c_proxy_->send_clean_seq.store(next_seq - 1, std::memory_order_release);
                }
            } catch (const std::exception& ex) {
                {
                    std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
                    if (c2c_proxy_->error_msg.empty()) c2c_proxy_->error_msg = ex.what();
                }
                __atomic_store_n(&c2c_proxy_->mbox_host->async_abort, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, UINT64_MAX, __ATOMIC_RELEASE);
                c2c_proxy_->has_error.store(true, std::memory_order_release);
                c2c_proxy_->completed_seq.store(UINT64_MAX, std::memory_order_release);
                c2c_proxy_->send_clean_seq.store(UINT64_MAX, std::memory_order_release);
                return;
            }
            continue;
        }
        if (c2c_proxy_->send_clean_seq.load(std::memory_order_relaxed) < next_seq - 1) {
            try {
                c2c_proxy_reap_send_cqs(/*block_all=*/true);
                c2c_proxy_->send_clean_seq.store(next_seq - 1, std::memory_order_release);
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
                if (c2c_proxy_->error_msg.empty()) c2c_proxy_->error_msg = ex.what();
                __atomic_store_n(&c2c_proxy_->mbox_host->async_abort, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, UINT64_MAX, __ATOMIC_RELEASE);
                c2c_proxy_->has_error.store(true, std::memory_order_release);
                c2c_proxy_->completed_seq.store(UINT64_MAX, std::memory_order_release);
                c2c_proxy_->send_clean_seq.store(UINT64_MAX, std::memory_order_release);
                return;
            }
        }
        if (++idle_spins < 65536u) {
            cpu_relax_spin();
            continue;
        }
        idle_spins = 0;
        std::unique_lock<std::mutex> lk(c2c_proxy_->mu);
        c2c_proxy_->sleeping.store(true, std::memory_order_seq_cst);
        if (c2c_proxy_->submitted_seq.load(std::memory_order_acquire) < next_seq &&
            !c2c_proxy_->stop.load(std::memory_order_acquire)) {
            c2c_proxy_->cv.wait(lk, [this, next_seq]() {
                return c2c_proxy_->stop.load(std::memory_order_acquire) ||
                       c2c_proxy_->submitted_seq.load(std::memory_order_acquire) >= next_seq;
            });
        }
        c2c_proxy_->sleeping.store(false, std::memory_order_release);
    }
}

void RdmaCommunicator::enqueue_c2c_stage(const void* buf, uint64_t seq, size_t tx_off, size_t rx_off,
                                         size_t b0, size_t b1, bool use_dual, bool small_ring, cudaStream_t stream) {
    const uint8_t* src_b = static_cast<const uint8_t*>(buf);
    const int tx_peer = (world_size_ == 2) ? (1 - rank_) : ((rank_ == 0) ? 1 : 0);
    PeerConn& pc_tx = peers_[tx_peer];
    void* tx0 = static_cast<uint8_t*>(pc_tx.rails[0].send_dev) + tx_off;
    void* tx1 = use_dual ? (static_cast<uint8_t*>(pc_tx.rails[1].send_dev) + tx_off) : nullptr;
    uint32_t* blk_cnt_base = gpu_blk_cnt_dev_ ? gpu_blk_cnt_dev_ : c2c_proxy_->mbox_dev->stage_blk_cnt;
    uint32_t* blk_cnt_p = ((b0 + b1) > 65536u) ? &blk_cnt_base[seq & 3u] : nullptr;
    kernels::launch_stage_and_signal_sys(
        src_b, tx0, b0, use_dual ? (src_b + b0) : nullptr, tx1, b1,
        &c2c_proxy_->mbox_dev->async_tx_seq, seq, stream, blk_cnt_p);

    const bool share_lo = (world_size_ == 3);
    AsyncC2cDesc desc{};
    desc.seq = seq;
    desc.tx_off = tx_off;
    desc.rx_off = rx_off;
    desc.b0 = b0;
    desc.b1 = b1;
    desc.op = AsyncC2cOp::Direct;
    desc.dual_rail = use_dual;
    desc.share_lo = share_lo;
    desc.small_ring = small_ring;
    c2c_proxy_->ring[seq & (RdmaC2cProxyState::kQueueCap - 1)] = desc;
    c2c_proxy_->submitted_seq.store(seq, std::memory_order_release);
    if (c2c_proxy_->sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
        c2c_proxy_->cv.notify_one();
    }
}

void RdmaCommunicator::enqueue_c2c_wait_reduce(void* buf, uint64_t seq, size_t rx_off,
                                               size_t c0, size_t c1, bool use_dual, bool is_bf16, cudaStream_t stream) {
    const auto* rx_seq_p = &c2c_proxy_->mbox_dev->async_rx_seq;
    const bool small_bf16_fuse = (is_bf16 && (c0 + c1) * sizeof(uint16_t) <= RDMA_C2C_DOORBELL_MAX_BYTES);
    if (!small_bf16_fuse) {
        kernels::launch_c2c_wait_doorbell(rx_seq_p, seq, stream);
    }
    if (world_size_ == 2) {
        PeerConn& pc = peers_[1 - rank_];
        const void* rx0 = static_cast<const uint8_t*>(pc.rails[0].recv_dev) + rx_off;
        const void* rx1 = (use_dual && c1 > 0) ? (static_cast<const uint8_t*>(pc.rails[1].recv_dev) + rx_off) : nullptr;
        if (small_bf16_fuse) {
            kernels::launch_c2c_wait_add2_dual_bf16_abs(
                static_cast<__nv_bfloat16*>(buf), static_cast<const __nv_bfloat16*>(rx0), c0,
                static_cast<const __nv_bfloat16*>(rx1), use_dual ? c1 : 0, rx_seq_p, seq, stream);
        } else if (is_bf16) {
            kernels::launch_c2c_add2_dual_bf16_inplace(
                static_cast<__nv_bfloat16*>(buf), static_cast<const __nv_bfloat16*>(rx0), c0,
                static_cast<const __nv_bfloat16*>(rx1), use_dual ? c1 : 0, rx_seq_p, stream);
        } else {
            kernels::launch_c2c_add2_dual_f32_inplace(
                static_cast<float*>(buf), static_cast<const float*>(rx0), c0,
                static_cast<const float*>(rx1), use_dual ? c1 : 0, rx_seq_p, stream);
        }
        return;
    }

    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    const void* rx_lo0 = static_cast<const uint8_t*>(pc_lo.rails[0].recv_dev) + rx_off;
    const void* rx_hi0 = static_cast<const uint8_t*>(pc_hi.rails[0].recv_dev) + rx_off;
    const void* rx_lo1 = (use_dual && c1 > 0) ? (static_cast<const uint8_t*>(pc_lo.rails[1].recv_dev) + rx_off) : nullptr;
    const void* rx_hi1 = (use_dual && c1 > 0) ? (static_cast<const uint8_t*>(pc_hi.rails[1].recv_dev) + rx_off) : nullptr;
    if (small_bf16_fuse) {
        kernels::launch_c2c_wait_add3_dual_bf16_abs(
            static_cast<__nv_bfloat16*>(buf),
            static_cast<const __nv_bfloat16*>(rx_lo0), static_cast<const __nv_bfloat16*>(rx_hi0), c0,
            static_cast<const __nv_bfloat16*>(rx_lo1), static_cast<const __nv_bfloat16*>(rx_hi1),
            use_dual ? c1 : 0, rank_, rx_seq_p, seq, stream);
    } else if (is_bf16) {
        kernels::launch_c2c_add3_dual_bf16_inplace(
            static_cast<__nv_bfloat16*>(buf),
            static_cast<const __nv_bfloat16*>(rx_lo0), static_cast<const __nv_bfloat16*>(rx_hi0), c0,
            static_cast<const __nv_bfloat16*>(rx_lo1), static_cast<const __nv_bfloat16*>(rx_hi1),
            use_dual ? c1 : 0, rank_, rx_seq_p, stream);
    } else {
        kernels::launch_c2c_add3_dual_f32_inplace(
            static_cast<float*>(buf),
            static_cast<const float*>(rx_lo0), static_cast<const float*>(rx_hi0), c0,
            static_cast<const float*>(rx_lo1), static_cast<const float*>(rx_hi1),
            use_dual ? c1 : 0, rank_, rx_seq_p, stream);
    }
}

void RdmaCommunicator::enqueue_c2c_wait_reduce_graph(void* buf, uint64_t rel_off, size_t rx_off,
                                                     size_t c0, size_t c1, bool use_dual, bool is_bf16,
                                                     cudaStream_t stream) {
    const auto* rx_seq_p = &c2c_proxy_->mbox_dev->async_rx_seq;
    if (!is_bf16) {
        kernels::launch_c2c_wait_doorbell_rel(rx_seq_p, gpu_graph_base_seq_dev_, rel_off, stream);
    }
    if (world_size_ == 2) {
        PeerConn& pc = peers_[1 - rank_];
        const void* rx0 = static_cast<const uint8_t*>(pc.rails[0].recv_dev) + rx_off;
        const void* rx1 = (use_dual && c1 > 0) ? (static_cast<const uint8_t*>(pc.rails[1].recv_dev) + rx_off) : nullptr;
        if (is_bf16) {
            kernels::launch_c2c_wait_add2_dual_bf16_rel(
                static_cast<__nv_bfloat16*>(buf), static_cast<const __nv_bfloat16*>(rx0), c0,
                static_cast<const __nv_bfloat16*>(rx1), use_dual ? c1 : 0,
                rx_seq_p, gpu_graph_base_seq_dev_, rel_off, stream);
        } else {
            kernels::launch_c2c_add2_dual_f32_inplace(
                static_cast<float*>(buf), static_cast<const float*>(rx0), c0,
                static_cast<const float*>(rx1), use_dual ? c1 : 0, rx_seq_p, stream);
        }
        return;
    }
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    const void* rx_lo0 = static_cast<const uint8_t*>(pc_lo.rails[0].recv_dev) + rx_off;
    const void* rx_hi0 = static_cast<const uint8_t*>(pc_hi.rails[0].recv_dev) + rx_off;
    const void* rx_lo1 = (use_dual && c1 > 0) ? (static_cast<const uint8_t*>(pc_lo.rails[1].recv_dev) + rx_off) : nullptr;
    const void* rx_hi1 = (use_dual && c1 > 0) ? (static_cast<const uint8_t*>(pc_hi.rails[1].recv_dev) + rx_off) : nullptr;
    if (is_bf16) {
        kernels::launch_c2c_wait_add3_dual_bf16_rel(
            static_cast<__nv_bfloat16*>(buf),
            static_cast<const __nv_bfloat16*>(rx_lo0), static_cast<const __nv_bfloat16*>(rx_hi0), c0,
            static_cast<const __nv_bfloat16*>(rx_lo1), static_cast<const __nv_bfloat16*>(rx_hi1),
            use_dual ? c1 : 0, rank_, rx_seq_p, gpu_graph_base_seq_dev_, rel_off, stream);
    } else {
        kernels::launch_c2c_add3_dual_f32_inplace(
            static_cast<float*>(buf),
            static_cast<const float*>(rx_lo0), static_cast<const float*>(rx_hi0), c0,
            static_cast<const float*>(rx_lo1), static_cast<const float*>(rx_hi1),
            use_dual ? c1 : 0, rank_, rx_seq_p, stream);
    }
}

uint64_t RdmaCommunicator::begin_c2c_graph_capture(cudaStream_t stream) {
    if (!has_c2c_graph_capture() || !c2c_proxy_) return 0;
    if (c2c_proxy_->active_capture_plan_id != 0) return 0;
    const uint64_t pid = c2c_proxy_->next_plan_id++;
    c2c_proxy_->graph_plans[pid] = RdmaC2cProxyState::GraphPlan{};
    c2c_proxy_->active_capture_plan_id = pid;
    c2c_proxy_->active_capture_stream = stream;
    return pid;
}

size_t RdmaCommunicator::end_c2c_graph_capture(uint64_t plan_id) {
    if (!c2c_proxy_ || plan_id == 0) return 0;
    if (c2c_proxy_->active_capture_plan_id == plan_id) {
        c2c_proxy_->active_capture_plan_id = 0;
        c2c_proxy_->active_capture_stream = nullptr;
    }
    auto it = c2c_proxy_->graph_plans.find(plan_id);
    return (it != c2c_proxy_->graph_plans.end()) ? it->second.descs.size() : 0;
}

void RdmaCommunicator::destroy_c2c_graph_plan(uint64_t plan_id) noexcept {
    if (!c2c_proxy_ || plan_id == 0) return;
    if (c2c_proxy_->active_capture_plan_id == plan_id) {
        c2c_proxy_->active_capture_plan_id = 0;
        c2c_proxy_->active_capture_stream = nullptr;
    }
    c2c_proxy_->graph_plans.erase(plan_id);
}

void RdmaCommunicator::prepare_c2c_graph_replay(uint64_t plan_id, cudaStream_t stream) {
    if (!c2c_proxy_ || plan_id == 0) return;
    auto it = c2c_proxy_->graph_plans.find(plan_id);
    if (it == c2c_proxy_->graph_plans.end() || it->second.descs.empty()) return;
    if (c2c_proxy_->has_error.load(std::memory_order_acquire)) drain_async_c2c(false);
    if (c2c_proxy_->gpu_inflight && c2c_proxy_->last_gpu_stream != nullptr && c2c_proxy_->last_gpu_stream != stream) {
        if (!c2c_proxy_->gpu_done_ev) {
            SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&c2c_proxy_->gpu_done_ev, cudaEventDisableTiming));
        }
        SPARK_CUDA_CHECK(cudaEventRecord(c2c_proxy_->gpu_done_ev, c2c_proxy_->last_gpu_stream));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, c2c_proxy_->gpu_done_ev, 0));
    }

    const auto& descs = it->second.descs;
    const uint64_t n_ops = static_cast<uint64_t>(descs.size());
    const uint64_t base_seq = c2c_proxy_->next_submit_seq;
    const uint64_t end_seq = base_seq + n_ops;
    while (end_seq - c2c_proxy_->completed_seq.load(std::memory_order_acquire) >= (RdmaC2cProxyState::kQueueCap - 1)) {
        if (c2c_proxy_->has_error.load(std::memory_order_acquire)) drain_async_c2c(false);
        cpu_relax_spin();
    }
    for (uint64_t k = 0; k < n_ops; ++k) {
        AsyncC2cDesc d = descs[static_cast<size_t>(k)];
        d.seq = base_seq + k + 1;
        c2c_proxy_->ring[d.seq & (RdmaC2cProxyState::kQueueCap - 1)] = d;
    }
    c2c_proxy_->next_submit_seq = end_seq;
    c2c_proxy_->small_cursor = end_seq;
    c2c_proxy_->submitted_seq.store(end_seq, std::memory_order_release);
    if (c2c_proxy_->sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
        c2c_proxy_->cv.notify_one();
    }
    kernels::launch_set_u64_device(gpu_graph_base_seq_dev_, base_seq, stream);
    c2c_proxy_->last_gpu_stream = stream;
    c2c_proxy_->gpu_inflight = true;
}

bool RdmaCommunicator::try_capture_c2c_graph_op(void* buf, size_t count, size_t bytes, bool is_bf16, cudaStream_t stream) {
    if (!c2c_proxy_ || !gpu_graph_base_seq_dev_ || bytes > RDMA_C2C_DOORBELL_MAX_BYTES) return false;
    const uint64_t pid = c2c_proxy_->active_capture_plan_id;
    if (pid == 0 || c2c_proxy_->active_capture_stream != stream) return false;
    auto it = c2c_proxy_->graph_plans.find(pid);
    if (it == c2c_proxy_->graph_plans.end()) return false;
    auto& descs = it->second.descs;
    if (descs.size() >= RdmaC2cProxyState::kQueueCap - 16) return false;

    const uint64_t rel_off = static_cast<uint64_t>(descs.size()) + 1;
    const size_t slot = static_cast<size_t>((rel_off - 1) & (RDMA_ASYNC_RING_SLOTS - 1));
    const size_t tx_off = RDMA_ASYNC_TX_BASE + slot * RDMA_C2C_DOORBELL_MAX_BYTES;
    const size_t rx_off = RDMA_ASYNC_RX_BASE + slot * RDMA_C2C_DOORBELL_MAX_BYTES;
    const bool use_dual = cluster_dual_rail_ok_ && (bytes >= dual_rail_threshold_bytes());
    const size_t b0 = use_dual ? ((bytes / 2) & ~static_cast<size_t>(63)) : bytes;
    const size_t b1 = use_dual ? (bytes - b0) : 0;
    const size_t elem_sz = is_bf16 ? sizeof(uint16_t) : sizeof(float);

    const uint8_t* src_b = static_cast<const uint8_t*>(buf);
    const int tx_peer = (world_size_ == 2) ? (1 - rank_) : ((rank_ == 0) ? 1 : 0);
    PeerConn& pc_tx = peers_[tx_peer];
    void* tx0 = static_cast<uint8_t*>(pc_tx.rails[0].send_dev) + tx_off;
    void* tx1 = use_dual ? (static_cast<uint8_t*>(pc_tx.rails[1].send_dev) + tx_off) : nullptr;
    uint32_t* blk_cnt_p = ((b0 + b1) > 65536u && gpu_blk_cnt_dev_) ? &gpu_blk_cnt_dev_[rel_off & 3u] : nullptr;
    kernels::launch_stage_and_signal_sys_rel(
        src_b, tx0, b0, use_dual ? (src_b + b0) : nullptr, tx1, b1,
        &c2c_proxy_->mbox_dev->async_tx_seq, gpu_graph_base_seq_dev_, rel_off, stream, blk_cnt_p);
    enqueue_c2c_wait_reduce_graph(buf, rel_off, rx_off, b0 / elem_sz, b1 / elem_sz, use_dual, is_bf16, stream);

    AsyncC2cDesc desc{};
    desc.tx_off = tx_off;
    desc.rx_off = rx_off;
    desc.b0 = b0;
    desc.b1 = b1;
    desc.op = AsyncC2cOp::Direct;
    desc.dual_rail = use_dual;
    desc.share_lo = (world_size_ == 3);
    desc.small_ring = true;
    descs.push_back(desc);
    return true;
}

bool RdmaCommunicator::try_all_reduce_c2c_async(void* buf,
                                                size_t count,
                                                size_t bytes,
                                                bool is_bf16,
                                                cudaStream_t stream) {
    if (!cluster_c2c_async_ok_ || !c2c_proxy_ || count == 0 || bytes == 0) {
        return false;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
        return try_capture_c2c_graph_op(buf, count, bytes, is_bf16, stream);
    }
    if (c2c_proxy_->has_error.load(std::memory_order_acquire)) {
        drain_async_c2c(false);
    }
    if (c2c_proxy_->gpu_inflight && c2c_proxy_->last_gpu_stream != nullptr && c2c_proxy_->last_gpu_stream != stream) {
        if (!c2c_proxy_->gpu_done_ev) {
            SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&c2c_proxy_->gpu_done_ev, cudaEventDisableTiming));
        }
        SPARK_CUDA_CHECK(cudaEventRecord(c2c_proxy_->gpu_done_ev, c2c_proxy_->last_gpu_stream));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, c2c_proxy_->gpu_done_ev, 0));
    }

    // 3-node 1-hop Reduce-Scatter + All-Gather for large prefill payloads (>= 512 KiB): 1.50x wire BW!
    if (world_size_ == 3 && bytes >= (512ULL * 1024ULL)) {
        if (try_all_reduce_3node_rsag_c2c(buf, count, bytes, is_bf16, stream)) {
            return true;
        }
    }

    auto alloc_seq = [&]() -> uint64_t {
        const uint64_t s = ++c2c_proxy_->next_submit_seq;
        while (s - c2c_proxy_->completed_seq.load(std::memory_order_acquire) >= (RdmaC2cProxyState::kQueueCap - 1)) {
            if (c2c_proxy_->has_error.load(std::memory_order_acquire)) drain_async_c2c(false);
            cpu_relax_spin();
        }
        return s;
    };
    const size_t elem_sz = is_bf16 ? sizeof(uint16_t) : sizeof(float);

    if (bytes <= RDMA_C2C_DOORBELL_MAX_BYTES) {
        const bool use_dual = cluster_dual_rail_ok_ && (bytes >= dual_rail_threshold_bytes());
        const size_t b0 = use_dual ? ((bytes / 2) & ~static_cast<size_t>(63)) : bytes;
        const size_t b1 = use_dual ? (bytes - b0) : 0;
        const uint64_t seq = alloc_seq();
        const size_t slot = static_cast<size_t>((c2c_proxy_->small_cursor++) & (RDMA_ASYNC_RING_SLOTS - 1));
        const size_t tx_off = RDMA_ASYNC_TX_BASE + slot * RDMA_C2C_DOORBELL_MAX_BYTES;
        const size_t rx_off = RDMA_ASYNC_RX_BASE + slot * RDMA_C2C_DOORBELL_MAX_BYTES;
        enqueue_c2c_stage(buf, seq, tx_off, rx_off, b0, b1, use_dual, /*small_ring=*/true, stream);
        enqueue_c2c_wait_reduce(buf, seq, rx_off, b0 / elem_sz, b1 / elem_sz, use_dual, is_bf16, stream);
        c2c_proxy_->last_gpu_stream = stream;
        c2c_proxy_->gpu_inflight = true;
        return true;
    }

    const size_t max_cb = cluster_dual_rail_ok_ ? (2 * RDMA_LARGE_C2C_SLOT_BYTES - 128) : RDMA_LARGE_C2C_SLOT_BYTES;
    const size_t chunk_elems = max_cb / elem_sz;
    const size_t n_chunks = (count + chunk_elems - 1) / chunk_elems;
    struct ChunkInfo {
        uint8_t* ptr = nullptr;
        uint64_t seq = 0;
        size_t rx_off = 0;
        size_t c0 = 0;
        size_t c1 = 0;
        bool dual = false;
    };
    auto issue_large_stage = [&](size_t ci) -> ChunkInfo {
        const size_t elem_off = ci * chunk_elems;
        const size_t ce = std::min(chunk_elems, count - elem_off);
        const size_t cb = ce * elem_sz;
        const bool use_dual = cluster_dual_rail_ok_ && (cb >= dual_rail_threshold_bytes());
        const size_t b0 = use_dual ? ((cb / 2) & ~static_cast<size_t>(63)) : cb;
        const size_t b1 = use_dual ? (cb - b0) : 0;
        const uint64_t seq = alloc_seq();
        const size_t slot = static_cast<size_t>((c2c_proxy_->large_cursor++) & (RDMA_LARGE_C2C_SLOTS - 1));
        const size_t tx_off = RDMA_LARGE_C2C_TX_BASE + slot * RDMA_LARGE_C2C_SLOT_BYTES;
        const size_t rx_off = RDMA_LARGE_C2C_RX_BASE + slot * RDMA_LARGE_C2C_SLOT_BYTES;
        uint8_t* cptr = static_cast<uint8_t*>(buf) + elem_off * elem_sz;
        enqueue_c2c_stage(cptr, seq, tx_off, rx_off, b0, b1, use_dual, /*small_ring=*/false, stream);
        return ChunkInfo{cptr, seq, rx_off, b0 / elem_sz, b1 / elem_sz, use_dual};
    };

    ChunkInfo prev = issue_large_stage(0);
    for (size_t ci = 1; ci < n_chunks; ++ci) {
        ChunkInfo cur = issue_large_stage(ci);
        enqueue_c2c_wait_reduce(prev.ptr, prev.seq, prev.rx_off, prev.c0, prev.c1, prev.dual, is_bf16, stream);
        prev = cur;
    }
    enqueue_c2c_wait_reduce(prev.ptr, prev.seq, prev.rx_off, prev.c0, prev.c1, prev.dual, is_bf16, stream);

    c2c_proxy_->last_gpu_stream = stream;
    c2c_proxy_->gpu_inflight = true;
    return true;
}

}  // namespace rdma_internal
#endif

}  // namespace spark
