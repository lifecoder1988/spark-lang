#include "rdma_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include "spark/kernels_elem.cuh"

#include <arpa/inet.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

struct AsyncC2cDesc {
    uint64_t seq = 0;
    size_t tx_off = 0;
    size_t rx_off = 0;
    size_t b0 = 0;
    size_t b1 = 0;
    bool dual_rail = false;
    bool share_lo = false;
};

struct RdmaCommunicator::RdmaC2cProxyState {
    static constexpr size_t kQueueCap = 4096;  // Power of two (supports full 40-layer prefill queued ahead)

    C2cRdmaMailbox* mbox_host = nullptr;
    C2cRdmaMailbox* mbox_dev = nullptr;
    AsyncC2cDesc ring[kQueueCap]{};

    uint64_t next_submit_seq = 0;
    uint64_t small_cursor = 0;
    uint64_t large_cursor = 0;
    std::atomic<uint64_t> submitted_seq{0};
    std::atomic<uint64_t> completed_seq{0};
    std::atomic<bool> sleeping{false};
    std::atomic<bool> stop{false};
    std::atomic<bool> has_error{false};

    std::mutex mu;
    std::condition_variable cv;
    std::string error_msg;
    std::thread worker;

    cudaStream_t last_gpu_stream = nullptr;
    cudaEvent_t gpu_done_ev = nullptr;
    bool gpu_inflight = false;
};

void RdmaCommunicator::RdmaC2cProxyDeleter::operator()(RdmaC2cProxyState* p) const noexcept {
    delete p;
}

namespace {

inline void cpu_relax_spin() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

void post_async_rail_wr(PeerRailQp& pq,
                        const uint8_t* tx_ptr,
                        uint32_t tx_lkey,
                        size_t rx_off,
                        size_t len,
                        uint64_t wr_base,
                        const char* tag) {
    ibv_recv_wr rwr{};
    ibv_recv_wr* bad_r = nullptr;
    rwr.wr_id = wr_base + 1;
    if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) {
        throw std::runtime_error(std::string(tag) + ": async ibv_post_recv failed");
    }
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(tx_ptr);
    sge.length = static_cast<uint32_t>(len);
    sge.lkey = tx_lkey;

    ibv_send_wr swr{};
    ibv_send_wr* bad_s = nullptr;
    swr.wr_id = wr_base;
    swr.sg_list = &sge;
    swr.num_sge = 1;
    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    swr.send_flags = IBV_SEND_SIGNALED | ((len <= pq.max_inline_data) ? IBV_SEND_INLINE : 0);
    swr.imm_data = htonl(static_cast<uint32_t>(len));
    swr.wr.rdma.remote_addr = pq.remote_vaddr + rx_off;
    swr.wr.rdma.rkey = pq.remote_rkey;
    if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) {
        throw std::runtime_error(std::string(tag) + ": async ibv_post_send failed");
    }
}

void poll_cqs_until_done(ibv_cq** cqs,
                         const size_t* expected_recv,
                         int n_cqs,
                         const char* tag) {
    bool done[8] = {};
    int rem = n_cqs;
    uint32_t spins = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (rem > 0) {
        for (int k = 0; k < n_cqs; ++k) {
            if (done[k]) continue;
            ibv_wc wc{};
            const int n = ibv_poll_cq(cqs[k], 1, &wc);
            if (n < 0) throw std::runtime_error(std::string(tag) + ": async ibv_poll_cq error");
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    throw std::runtime_error(std::string(tag) + ": async RDMA WC error (" +
                                             ibv_wc_status_str(wc.status) + ")");
                }
                if ((k & 1) != 0) {
                    const uint32_t got_b = ntohl(wc.imm_data);
                    if (got_b != static_cast<uint32_t>(expected_recv[k])) {
                        throw std::runtime_error(std::string(tag) + ": async RDMA size mismatch");
                    }
                }
                done[k] = true;
                --rem;
            }
        }
        if (rem > 0) {
            cpu_relax_spin();
            if (((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error(std::string(tag) + ": async RDMA exchange timed out (15s)");
            }
        }
    }
}

}  // namespace

void RdmaCommunicator::init_c2c_async_proxy() {
    if (world_size_ != 2 && world_size_ != 3) return;

    bool local_c2c = (doorbell_pinned_ && doorbell_host_ != nullptr && doorbell_dev_ != nullptr);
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
    cluster_c2c_async_ok_ = ((all_caps & 1u) != 0u) && RuntimeConfig::global().rdma_async_doorbell;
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
    try {
        drain_async_c2c(/*sync_gpu_stream=*/true);
    } catch (...) {
    }
    c2c_proxy_->stop.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
        c2c_proxy_->cv.notify_all();
    }
    if (c2c_proxy_->worker.joinable()) c2c_proxy_->worker.join();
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
    while (c2c_proxy_->completed_seq.load(std::memory_order_acquire) < target) {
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

void RdmaCommunicator::c2c_proxy_exec_2node(
    uint64_t seq, size_t tx_off, size_t rx_off, size_t b0, size_t b1, bool dual_rail) {
    const int peer = 1 - rank_;
    PeerConn& pc = peers_[peer];

    uint32_t spins = 0;
    const auto tx_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(&c2c_proxy_->mbox_host->async_tx_seq, __ATOMIC_ACQUIRE) < seq) {
        cpu_relax_spin();
        if (((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > tx_deadline) {
            throw std::runtime_error("Async C2C GPU TX doorbell timed out (15s)");
        }
    }

    PeerRailQp& q0 = pc.rails[0];
    post_async_rail_wr(q0, q0.send_buf + tx_off, q0.send_mr->lkey, rx_off, b0,
                       static_cast<uint64_t>(peer) * 16 + 0, "2-node-r0");
    if (dual_rail) {
        PeerRailQp& q1 = pc.rails[1];
        post_async_rail_wr(q1, q1.send_buf + tx_off, q1.send_mr->lkey, rx_off, b1,
                           static_cast<uint64_t>(peer) * 16 + 4, "2-node-r1");
        ibv_cq* cqs[4] = {q0.send_cq, q0.recv_cq, q1.send_cq, q1.recv_cq};
        const size_t exp[4] = {0, b0, 0, b1};
        poll_cqs_until_done(cqs, exp, 4, "2-node-dual");
    } else {
        ibv_cq* cqs[2] = {q0.send_cq, q0.recv_cq};
        const size_t exp[2] = {0, b0};
        poll_cqs_until_done(cqs, exp, 2, "2-node-single");
    }
}

void RdmaCommunicator::c2c_proxy_exec_3node(
    uint64_t seq, size_t tx_off, size_t rx_off, size_t b0, size_t b1, bool dual_rail, bool share_lo) {
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];

    uint32_t spins = 0;
    const auto tx_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(&c2c_proxy_->mbox_host->async_tx_seq, __ATOMIC_ACQUIRE) < seq) {
        cpu_relax_spin();
        if (((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > tx_deadline) {
            throw std::runtime_error("3-node Async C2C GPU TX doorbell timed out (15s)");
        }
    }

    PeerRailQp& lo0 = pc_lo.rails[0];
    PeerRailQp& hi0 = pc_hi.rails[0];
    post_async_rail_wr(lo0, lo0.send_buf + tx_off, lo0.send_mr->lkey, rx_off, b0,
                       static_cast<uint64_t>(p_lo) * 16 + 0, "3-node-lo0");
    post_async_rail_wr(hi0, (share_lo ? lo0.send_buf : hi0.send_buf) + tx_off,
                       share_lo ? hi0.shared_lo_send_mr->lkey : hi0.send_mr->lkey,
                       rx_off, b0, static_cast<uint64_t>(p_hi) * 16 + 0, "3-node-hi0");
    if (dual_rail) {
        PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi1 = pc_hi.rails[1];
        post_async_rail_wr(lo1, lo1.send_buf + tx_off, lo1.send_mr->lkey, rx_off, b1,
                           static_cast<uint64_t>(p_lo) * 16 + 4, "3-node-lo1");
        post_async_rail_wr(hi1, (share_lo ? lo1.send_buf : hi1.send_buf) + tx_off,
                           share_lo ? hi1.shared_lo_send_mr->lkey : hi1.send_mr->lkey,
                           rx_off, b1, static_cast<uint64_t>(p_hi) * 16 + 4, "3-node-hi1");
        ibv_cq* cqs[8] = {lo0.send_cq, lo0.recv_cq, lo1.send_cq, lo1.recv_cq,
                          hi0.send_cq, hi0.recv_cq, hi1.send_cq, hi1.recv_cq};
        const size_t exp[8] = {0, b0, 0, b1, 0, b0, 0, b1};
        poll_cqs_until_done(cqs, exp, 8, "3-node-dual");
    } else {
        ibv_cq* cqs[4] = {lo0.send_cq, lo0.recv_cq, hi0.send_cq, hi0.recv_cq};
        const size_t exp[4] = {0, b0, 0, b0};
        poll_cqs_until_done(cqs, exp, 4, "3-node-single");
    }
}

void RdmaCommunicator::c2c_proxy_worker_loop() {
    uint64_t next_seq = 1;
    uint32_t idle_spins = 0;
    while (!c2c_proxy_->stop.load(std::memory_order_acquire)) {
        const uint64_t sub = c2c_proxy_->submitted_seq.load(std::memory_order_acquire);
        if (next_seq <= sub) {
            idle_spins = 0;
            const AsyncC2cDesc desc = c2c_proxy_->ring[next_seq & (RdmaC2cProxyState::kQueueCap - 1)];
            try {
                if (world_size_ == 2) {
                    c2c_proxy_exec_2node(next_seq, desc.tx_off, desc.rx_off, desc.b0, desc.b1, desc.dual_rail);
                } else {
                    c2c_proxy_exec_3node(next_seq, desc.tx_off, desc.rx_off, desc.b0, desc.b1, desc.dual_rail, desc.share_lo);
                }
                __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, next_seq, __ATOMIC_RELEASE);
                c2c_proxy_->completed_seq.store(next_seq, std::memory_order_release);
                ++next_seq;
            } catch (const std::exception& ex) {
                {
                    std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
                    if (c2c_proxy_->error_msg.empty()) c2c_proxy_->error_msg = ex.what();
                }
                __atomic_store_n(&c2c_proxy_->mbox_host->async_abort, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&c2c_proxy_->mbox_host->async_rx_seq, UINT64_MAX, __ATOMIC_RELEASE);
                c2c_proxy_->has_error.store(true, std::memory_order_release);
                c2c_proxy_->completed_seq.store(UINT64_MAX, std::memory_order_release);
                return;
            }
            continue;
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
                                         size_t b0, size_t b1, bool use_dual, cudaStream_t stream) {
    const uint8_t* src_b = static_cast<const uint8_t*>(buf);
    const int tx_peer = (world_size_ == 2) ? (1 - rank_) : ((rank_ == 0) ? 1 : 0);
    PeerConn& pc_tx = peers_[tx_peer];
    void* tx0 = static_cast<uint8_t*>(pc_tx.rails[0].send_dev) + tx_off;
    void* tx1 = use_dual ? (static_cast<uint8_t*>(pc_tx.rails[1].send_dev) + tx_off) : nullptr;
    uint32_t* blk_cnt_p = ((b0 + b1) > 65536u) ? &c2c_proxy_->mbox_dev->stage_blk_cnt[seq & 3u] : nullptr;
    kernels::launch_stage_and_signal_sys(
        src_b, tx0, b0, use_dual ? (src_b + b0) : nullptr, tx1, b1,
        &c2c_proxy_->mbox_dev->async_tx_seq, seq, stream, blk_cnt_p);

    const bool share_lo = (world_size_ == 3);
    c2c_proxy_->ring[seq & (RdmaC2cProxyState::kQueueCap - 1)] =
        AsyncC2cDesc{seq, tx_off, rx_off, b0, b1, use_dual, share_lo};
    c2c_proxy_->submitted_seq.store(seq, std::memory_order_release);
    if (c2c_proxy_->sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(c2c_proxy_->mu);
        c2c_proxy_->cv.notify_one();
    }
}

void RdmaCommunicator::enqueue_c2c_wait_reduce(void* buf, uint64_t seq, size_t rx_off,
                                               size_t c0, size_t c1, bool use_dual, bool is_bf16, cudaStream_t stream) {
    const auto* rx_seq_p = &c2c_proxy_->mbox_dev->async_rx_seq;
    const auto* abort_p = &c2c_proxy_->mbox_dev->async_abort;
    if (world_size_ == 2) {
        PeerConn& pc = peers_[1 - rank_];
        const void* rx0 = static_cast<const uint8_t*>(pc.rails[0].recv_dev) + rx_off;
        if (is_bf16) {
            kernels::launch_c2c_wait_and_add_bf16_inplace(
                static_cast<__nv_bfloat16*>(buf), static_cast<const __nv_bfloat16*>(rx0), c0, rx_seq_p, abort_p, seq, stream);
            if (use_dual && c1 > 0) {
                const void* rx1 = static_cast<const uint8_t*>(pc.rails[1].recv_dev) + rx_off;
                kernels::launch_c2c_wait_and_add_bf16_inplace(
                    static_cast<__nv_bfloat16*>(buf) + c0, static_cast<const __nv_bfloat16*>(rx1), c1, rx_seq_p, abort_p, seq, stream);
            }
        } else {
            kernels::launch_c2c_wait_and_add_f32_inplace(
                static_cast<float*>(buf), static_cast<const float*>(rx0), c0, rx_seq_p, abort_p, seq, stream);
            if (use_dual && c1 > 0) {
                const void* rx1 = static_cast<const uint8_t*>(pc.rails[1].recv_dev) + rx_off;
                kernels::launch_c2c_wait_and_add_f32_inplace(
                    static_cast<float*>(buf) + c0, static_cast<const float*>(rx1), c1, rx_seq_p, abort_p, seq, stream);
            }
        }
        return;
    }

    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    const void* rx_lo0 = static_cast<const uint8_t*>(pc_lo.rails[0].recv_dev) + rx_off;
    const void* rx_hi0 = static_cast<const uint8_t*>(pc_hi.rails[0].recv_dev) + rx_off;
    if (is_bf16) {
        kernels::launch_c2c_wait_and_add3_bf16_inplace(
            static_cast<__nv_bfloat16*>(buf), static_cast<const __nv_bfloat16*>(rx_lo0),
            static_cast<const __nv_bfloat16*>(rx_hi0), c0, rank_, rx_seq_p, abort_p, seq, stream);
        if (use_dual && c1 > 0) {
            const void* rx_lo1 = static_cast<const uint8_t*>(pc_lo.rails[1].recv_dev) + rx_off;
            const void* rx_hi1 = static_cast<const uint8_t*>(pc_hi.rails[1].recv_dev) + rx_off;
            kernels::launch_c2c_wait_and_add3_bf16_inplace(
                static_cast<__nv_bfloat16*>(buf) + c0, static_cast<const __nv_bfloat16*>(rx_lo1),
                static_cast<const __nv_bfloat16*>(rx_hi1), c1, rank_, rx_seq_p, abort_p, seq, stream);
        }
    } else {
        kernels::launch_c2c_wait_and_add3_f32_inplace(
            static_cast<float*>(buf), static_cast<const float*>(rx_lo0),
            static_cast<const float*>(rx_hi0), c0, rank_, rx_seq_p, abort_p, seq, stream);
        if (use_dual && c1 > 0) {
            const void* rx_lo1 = static_cast<const uint8_t*>(pc_lo.rails[1].recv_dev) + rx_off;
            const void* rx_hi1 = static_cast<const uint8_t*>(pc_hi.rails[1].recv_dev) + rx_off;
            kernels::launch_c2c_wait_and_add3_f32_inplace(
                static_cast<float*>(buf) + c0, static_cast<const float*>(rx_lo1),
                static_cast<const float*>(rx_hi1), c1, rank_, rx_seq_p, abort_p, seq, stream);
        }
    }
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
        return false;
    }
    if (c2c_proxy_->has_error.load(std::memory_order_acquire)) {
        drain_async_c2c(false);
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
        enqueue_c2c_stage(buf, seq, tx_off, rx_off, b0, b1, use_dual, stream);
        enqueue_c2c_wait_reduce(buf, seq, rx_off, b0 / elem_sz, b1 / elem_sz, use_dual, is_bf16, stream);
        c2c_proxy_->last_gpu_stream = stream;
        c2c_proxy_->gpu_inflight = true;
        return true;
    }

    // Large payload (> 256 KiB): 4-slot x 4 MiB dual-rail lookahead-1 software-pipelined ring in [8..16 / 16..24 MiB).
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
        enqueue_c2c_stage(cptr, seq, tx_off, rx_off, b0, b1, use_dual, stream);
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
