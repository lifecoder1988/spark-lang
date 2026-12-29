#include "rdma_internal.hpp"

#include <stdexcept>

#ifdef SPARK_HAS_IBVERBS
#include <arpa/inet.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

void RdmaCommunicator::try_add_rdma_device(ibv_device* dev) {
    if (static_cast<int>(rails_.size()) >= MAX_RDMA_RAILS) return;
    std::string dname = ibv_get_device_name(dev);
    for (const auto& existing : rails_) {
        if (existing.hca_name == dname) return;
    }
    ibv_context* ctx = ibv_open_device(dev);
    if (!ctx) return;
    ibv_port_attr pattr{};
    if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
        ibv_close_device(ctx);
        return;
    }
    ibv_gid gid{};
    int gidx = select_roce_v2_gid(ctx, dname, 1, pattr.gid_tbl_len, gid);
    if (gidx < 0) {
        ibv_close_device(ctx);
        return;
    }
    ibv_pd* pd = ibv_alloc_pd(ctx);
    if (!pd) {
        ibv_close_device(ctx);
        return;
    }
    RdmaRail rail;
    rail.hca_name = dname;
    rail.ctx = ctx;
    rail.pd = pd;
    rail.gid_idx = gidx;
    rail.local_lid = pattr.lid;
    rail.active_mtu = pattr.active_mtu;
    rail.local_gid = gid;
    rails_.push_back(rail);
}

void RdmaCommunicator::discover_roce_rails(const TopologyConfig& topo) {
    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) {
        throw std::runtime_error("No libibverbs RDMA devices found");
    }
    if (!topo.rdma_devs.empty()) {
        for (const auto& req : topo.rdma_devs) {
            for (int i = 0; i < num_devs; ++i) {
                if (req == ibv_get_device_name(dev_list[i])) {
                    try_add_rdma_device(dev_list[i]);
                }
            }
        }
    }
    if (rails_.empty()) {
        for (int i = 0; i < num_devs; ++i) {
            try_add_rdma_device(dev_list[i]);
        }
    }
    ibv_free_device_list(dev_list);

    if (rails_.empty()) {
        throw std::runtime_error("No PORT_ACTIVE ConnectX-7 RoCE v2 HCA found");
    }
}

RdmaCommunicator::RdmaCommunicator(const TopologyConfig& topo)
    : rank_(topo.rank), world_size_(topo.world_size), peers_(topo.world_size > 0 ? topo.world_size : 0) {
    if (world_size_ <= 0 || rank_ < 0 || rank_ >= world_size_) {
        throw std::runtime_error("Invalid RDMA rank/world_size");
    }
    if (static_cast<int>(topo.peer_addrs.size()) != world_size_) {
        throw std::runtime_error("RDMA peer_addrs count must match world_size");
    }

    try {
        discover_roce_rails(topo);
        bootstrap_tcp_mesh(topo);

        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            setup_peer_rails(p);
        }

        void* db_mem = nullptr;
        if (posix_memalign(&db_mem, 4096, 4096) == 0 && db_mem != nullptr) {
            std::memset(db_mem, 0, 4096);
            doorbell_host_ = static_cast<uint64_t*>(db_mem);
            if (cudaHostRegister(doorbell_host_, 4096, cudaHostRegisterMapped) == cudaSuccess) {
                doorbell_pinned_ = true;
                if (cudaHostGetDevicePointer(&doorbell_dev_, doorbell_host_, 0) != cudaSuccess) {
                    doorbell_dev_ = nullptr;
                    cudaGetLastError();
                }
            } else {
                cudaGetLastError();
            }
        }

        // On 3-node switchless triangle (world_size == 3), cross-register q_lo.send_buf onto q_hi.qp->pd
        // so both peers' ConnectX-7 HCAs DMA-read the single GPU->pinned D2H staging buffer with zero host memcpy.
        if (world_size_ == 3) {
            const int p_lo = (rank_ == 0) ? 1 : 0;
            const int p_hi = (rank_ == 2) ? 1 : 2;
            const int n_sh = std::min(peers_[p_lo].n_rails, peers_[p_hi].n_rails);
            for (int r = 0; r < n_sh; ++r) {
                PeerRailQp& q_lo = peers_[p_lo].rails[r];
                PeerRailQp& q_hi = peers_[p_hi].rails[r];
                if (q_lo.send_buf && q_hi.qp && q_hi.qp->pd) {
                    q_hi.shared_lo_send_mr = ibv_reg_mr(
                        q_hi.qp->pd, q_lo.send_buf, RDMA_SEND_MR_BYTES, IBV_ACCESS_LOCAL_WRITE);
                }
            }
        }
        if (cudaMalloc(&gpu_blk_cnt_dev_, 32) == cudaSuccess) {
            (void)cudaMemset(gpu_blk_cnt_dev_, 0, 32);
            gpu_graph_base_seq_dev_ = reinterpret_cast<uint64_t*>(gpu_blk_cnt_dev_ + 4);
        } else {
            gpu_blk_cnt_dev_ = nullptr;
            gpu_graph_base_seq_dev_ = nullptr;
            cudaGetLastError();
        }
        init_c2c_async_proxy();
        init_overlap_worker();

        std::string names;
        for (size_t i = 0; i < rails_.size(); ++i) {
            if (i > 0) names += "+";
            names += rails_[i].hca_name;
        }
        backend_label_ = "roce-v2-rdma:" + names;
        std::cout << "[spark-comm] RoCE v2 RDMA ready on " << names
                  << " (rails=" << rails_.size() << ", rank=" << rank_ << "/" << world_size_ << ")\n";
    } catch (...) {
        cleanup();
        throw;
    }
}

RdmaCommunicator::~RdmaCommunicator() {
    cleanup();
}

void RdmaCommunicator::cleanup() noexcept {
    stop_overlap_worker();
    stop_c2c_async_proxy();
    // Pre-pass: destroy all QPs/CQs and deregister cross-PD shared_lo_send_mr BEFORE any peer frees send_buf.
    for (auto& pc : peers_) {
        for (int r = 0; r < MAX_PEER_RAILS; ++r) {
            auto& pq = pc.rails[r];
            if (pq.qp) { ibv_destroy_qp(pq.qp); pq.qp = nullptr; }
            if (pq.send_cq) { ibv_destroy_cq(pq.send_cq); pq.send_cq = nullptr; }
            if (pq.recv_cq) { ibv_destroy_cq(pq.recv_cq); pq.recv_cq = nullptr; }
            if (pq.shared_lo_send_mr) { ibv_dereg_mr(pq.shared_lo_send_mr); pq.shared_lo_send_mr = nullptr; }
        }
    }
    for (auto& pc : peers_) {
        for (int r = 0; r < MAX_PEER_RAILS; ++r) {
            auto& pq = pc.rails[r];
            if (pq.recv_slot_ev[0]) { cudaEventDestroy(pq.recv_slot_ev[0]); pq.recv_slot_ev[0] = nullptr; }
            if (pq.recv_slot_ev[1]) { cudaEventDestroy(pq.recv_slot_ev[1]); pq.recv_slot_ev[1] = nullptr; }
            if (pq.send_h2d_ev) { cudaEventDestroy(pq.send_h2d_ev); pq.send_h2d_ev = nullptr; }
            if (pq.send_mr) { ibv_dereg_mr(pq.send_mr); pq.send_mr = nullptr; }
            if (pq.recv_mr) { ibv_dereg_mr(pq.recv_mr); pq.recv_mr = nullptr; }
            if (pq.cuda_pinned) {
                if (pq.send_buf) cudaHostUnregister(pq.send_buf);
                if (pq.recv_buf) cudaHostUnregister(pq.recv_buf);
                cudaGetLastError();
                pq.cuda_pinned = false;
            }
            pq.send_dev = nullptr;
            pq.recv_dev = nullptr;
            if (pq.send_buf) { std::free(pq.send_buf); pq.send_buf = nullptr; }
            if (pq.recv_buf) { std::free(pq.recv_buf); pq.recv_buf = nullptr; }
        }
        pc.n_rails = 0;
        if (pc.ctrl_fd >= 0) { ::close(pc.ctrl_fd); pc.ctrl_fd = -1; }
    }
    if (d2h_done_ev_[0]) { cudaEventDestroy(d2h_done_ev_[0]); d2h_done_ev_[0] = nullptr; }
    if (d2h_done_ev_[1]) { cudaEventDestroy(d2h_done_ev_[1]); d2h_done_ev_[1] = nullptr; }
    if (pipe_ready_ev_) { cudaEventDestroy(pipe_ready_ev_); pipe_ready_ev_ = nullptr; }
    if (d2h_stream_) { cudaStreamDestroy(d2h_stream_); d2h_stream_ = nullptr; }
    if (gpu_blk_cnt_dev_) {
        cudaFree(gpu_blk_cnt_dev_);
        gpu_blk_cnt_dev_ = nullptr;
        gpu_graph_base_seq_dev_ = nullptr;
        cudaGetLastError();
    }
    if (doorbell_pinned_ && doorbell_host_) {
        cudaHostUnregister(doorbell_host_);
        cudaGetLastError();
        doorbell_pinned_ = false;
    }
    doorbell_dev_ = nullptr;
    if (doorbell_host_) {
        std::free(doorbell_host_);
        doorbell_host_ = nullptr;
    }
    for (auto& rl : rails_) {
        if (rl.pd) { ibv_dealloc_pd(rl.pd); rl.pd = nullptr; }
        if (rl.ctx) { ibv_close_device(rl.ctx); rl.ctx = nullptr; }
    }
    rails_.clear();
}

void RdmaCommunicator::ensure_slot_idle(PeerRailQp& pq, uint32_t slot) {
    if (pq.recv_slot_busy[slot]) {
        if (pq.recv_slot_has_ev[slot]) {
            SPARK_CUDA_CHECK(cudaEventSynchronize(pq.recv_slot_ev[slot]));
        } else {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(pq.recv_slot_stream[slot]));
        }
        pq.recv_slot_busy[slot] = false;
        pq.recv_slot_has_ev[slot] = false;
        pq.recv_slot_stream[slot] = nullptr;
    }
}

void RdmaCommunicator::mark_slot_busy(PeerRailQp& pq, uint32_t slot, cudaStream_t stream) {
    if (!pq.recv_slot_ev[slot]) {
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&pq.recv_slot_ev[slot], cudaEventDisableTiming));
    }
    SPARK_CUDA_CHECK(cudaEventRecord(pq.recv_slot_ev[slot], stream));
    pq.recv_slot_busy[slot] = true;
    pq.recv_slot_has_ev[slot] = true;
    pq.recv_slot_stream[slot] = stream;
}

void RdmaCommunicator::mark_slot_busy_stream(PeerRailQp& pq, uint32_t slot, cudaStream_t stream) noexcept {
    pq.recv_slot_busy[slot] = true;
    pq.recv_slot_has_ev[slot] = false;
    pq.recv_slot_stream[slot] = stream;
}

void RdmaCommunicator::retire_slots_for_stream(cudaStream_t stream) noexcept {
    for (auto& pc : peers_) {
        for (int r = 0; r < pc.n_rails; ++r) {
            auto& pq = pc.rails[r];
            for (uint32_t s = 0; s < 2; ++s) {
                if (pq.recv_slot_busy[s] && !pq.recv_slot_has_ev[s] && pq.recv_slot_stream[s] == stream) {
                    pq.recv_slot_busy[s] = false;
                    pq.recv_slot_stream[s] = nullptr;
                }
            }
        }
    }
}

void RdmaCommunicator::ensure_send_idle(PeerRailQp& pq) {
    if (pq.send_h2d_busy) {
        SPARK_CUDA_CHECK(cudaEventSynchronize(pq.send_h2d_ev));
        pq.send_h2d_busy = false;
    }
}

void RdmaCommunicator::mark_send_busy(PeerRailQp& pq, cudaStream_t stream) {
    if (!pq.send_h2d_ev) {
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&pq.send_h2d_ev, cudaEventDisableTiming));
    }
    SPARK_CUDA_CHECK(cudaEventRecord(pq.send_h2d_ev, stream));
    pq.send_h2d_busy = true;
}

void RdmaCommunicator::rdma_exchange_dual_rail_inplace(int peer,
                                                       PeerConn& pc,
                                                       size_t b0,
                                                       size_t b1,
                                                       uint32_t& out_used0,
                                                       size_t& out_off0,
                                                       uint32_t& out_used1,
                                                       size_t& out_off1,
                                                       const char* err_tag) {
    if (b0 > RDMA_STAGE_BYTES || b1 > RDMA_STAGE_BYTES) {
        throw std::runtime_error("RDMA dual-rail slice exceeds persistent MR size");
    }
    drain_async_c2c(std::max(b0, b1) > RDMA_ASYNC_TX_BASE);
    PeerRailQp& q0 = pc.rails[0];
    PeerRailQp& q1 = pc.rails[1];
    ensure_slot_idle(q0, q0.recv_slot);
    ensure_slot_idle(q0, q0.recv_slot ^ 1u);
    ensure_slot_idle(q1, q1.recv_slot);
    ensure_slot_idle(q1, q1.recv_slot ^ 1u);

    auto post_rail = [&](PeerRailQp& pq, int r_idx, size_t len) {
        ibv_recv_wr rwr{};
        ibv_recv_wr* bad_rwr = nullptr;
        rwr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2 + 1;
        if (ibv_post_recv(pq.qp, &rwr, &bad_rwr) != 0) {
            throw std::runtime_error(std::string("Dual-rail ") + err_tag + " ibv_post_recv failed");
        }
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
        sge.length = static_cast<uint32_t>(len);
        sge.lkey = pq.send_mr->lkey;

        ibv_send_wr swr{};
        ibv_send_wr* bad_swr = nullptr;
        swr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2;
        swr.sg_list = &sge;
        swr.num_sge = 1;
        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        swr.send_flags = IBV_SEND_SIGNALED | ((len <= pq.max_inline_data) ? IBV_SEND_INLINE : 0);
        swr.imm_data = htonl(static_cast<uint32_t>(len));
        swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
        swr.wr.rdma.rkey = pq.remote_rkey;
        if (ibv_post_send(pq.qp, &swr, &bad_swr) != 0) {
            throw std::runtime_error(std::string("Dual-rail ") + err_tag + " ibv_post_send failed");
        }
    };

    post_rail(q0, 0, b0);
    post_rail(q1, 1, b1);

    bool s0 = false, r0 = false, s1 = false, r1 = false;
    std::chrono::steady_clock::time_point deadline{};
    bool deadline_set = false;
    auto poll_one = [peer, err_tag](ibv_cq* cq, bool& flag, bool is_recv, size_t expected_len) {
        if (flag) return;
        ibv_wc wc{};
        int n = ibv_poll_cq(cq, 1, &wc);
        if (n < 0) throw std::runtime_error(std::string("ibv_poll_cq error: ") + err_tag);
        if (n == 1) {
            if (wc.status != IBV_WC_SUCCESS) {
                throw std::runtime_error(std::string("RDMA WC error (") + err_tag + "): " +
                                         ibv_wc_status_str(wc.status));
            }
            if (is_recv) {
                uint32_t peer_bytes = ntohl(wc.imm_data);
                if (peer_bytes != static_cast<uint32_t>(expected_len)) {
                    throw std::runtime_error(std::string("Dual-rail ") + err_tag + " RDMA size mismatch with peer " +
                                             std::to_string(peer) + ": expected " + std::to_string(expected_len) +
                                             "B, got " + std::to_string(peer_bytes) + "B");
                }
            }
            flag = true;
        }
    };
    uint32_t spins = 0;
    while (!s0 || !r0 || !s1 || !r1) {
        poll_one(q0.send_cq, s0, false, b0);
        poll_one(q0.recv_cq, r0, true,  b0);
        poll_one(q1.send_cq, s1, false, b1);
        poll_one(q1.recv_cq, r1, true,  b1);
        if (!s0 || !r0 || !s1 || !r1) {
            cpu_relax_spin();
            if ((++spins & 4095u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (!deadline_set) { deadline = now + std::chrono::seconds(15); deadline_set = true; }
                else if (now > deadline) {
                    throw std::runtime_error(std::string("Dual-rail ") + err_tag + " RDMA timeout with peer " +
                                             std::to_string(peer));
                }
            }
        }
    }
    out_used0 = q0.recv_slot;
    out_used1 = q1.recv_slot;
    out_off0 = static_cast<size_t>(out_used0) * RDMA_STAGE_BYTES;
    out_off1 = static_cast<size_t>(out_used1) * RDMA_STAGE_BYTES;
    q0.recv_slot ^= 1u;
    q1.recv_slot ^= 1u;
}

void RdmaCommunicator::rdma_exchange(int peer, const void* send_src, void* recv_dst, size_t bytes) {
    if (bytes > RDMA_ASYNC_TX_BASE) drain_async_c2c(true);
    PeerConn& pc = peers_[peer];
    if (pc.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
        size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
        size_t b1 = bytes - b0;
        if (b0 > RDMA_STAGE_BYTES || b1 > RDMA_STAGE_BYTES) {
            throw std::runtime_error("RDMA dual-rail slice exceeds persistent MR size");
        }
        PeerRailQp& q0 = pc.rails[0];
        PeerRailQp& q1 = pc.rails[1];
        ensure_send_idle(q0);
        ensure_send_idle(q1);
        const uint8_t* src_b = static_cast<const uint8_t*>(send_src);
        uint8_t* dst_b = static_cast<uint8_t*>(recv_dst);
        std::memcpy(q0.send_buf, src_b, b0);
        std::memcpy(q1.send_buf, src_b + b0, b1);
        uint32_t u0 = 0, u1 = 0;
        size_t off0 = 0, off1 = 0;
        rdma_exchange_dual_rail_inplace(peer, pc, b0, b1, u0, off0, u1, off1, "exchange");
        std::memcpy(dst_b, q0.recv_buf + off0, b0);
        std::memcpy(dst_b + b0, q1.recv_buf + off1, b1);
        return;
    }

    if (bytes > RDMA_STAGE_BYTES) {
        throw std::runtime_error("RDMA message exceeds persistent MR size");
    }
    PeerRailQp& pq = pc.rails[0];
    ensure_send_idle(pq);
    std::memcpy(pq.send_buf, send_src, bytes);
    const size_t slot_off = rdma_exchange_inplace(pq, peer, bytes);
    std::memcpy(recv_dst, pq.recv_buf + slot_off, bytes);
}

size_t RdmaCommunicator::rdma_exchange_inplace(PeerRailQp& pq, int peer, size_t bytes) {
    drain_async_c2c(bytes > RDMA_ASYNC_TX_BASE);
    ensure_slot_idle(pq, pq.recv_slot);
    ensure_slot_idle(pq, pq.recv_slot ^ 1u);
    const size_t slot_off = static_cast<size_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
    ibv_recv_wr rwr{};
    ibv_recv_wr* bad_rwr = nullptr;
    rwr.wr_id = static_cast<uint64_t>(peer) * 2 + 1;
    if (ibv_post_recv(pq.qp, &rwr, &bad_rwr) != 0) {
        throw std::runtime_error("ibv_post_recv failed");
    }
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
    sge.length = static_cast<uint32_t>(bytes);
    sge.lkey = pq.send_mr->lkey;

    ibv_send_wr swr{};
    ibv_send_wr* bad_swr = nullptr;
    swr.wr_id = static_cast<uint64_t>(peer) * 2;
    swr.sg_list = &sge;
    swr.num_sge = 1;
    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    swr.send_flags = IBV_SEND_SIGNALED | (bytes <= pq.max_inline_data ? IBV_SEND_INLINE : 0);
    swr.imm_data = htonl(static_cast<uint32_t>(bytes));
    swr.wr.rdma.remote_addr = pq.remote_vaddr + slot_off;
    swr.wr.rdma.rkey = pq.remote_rkey;
    if (ibv_post_send(pq.qp, &swr, &bad_swr) != 0) {
        throw std::runtime_error("ibv_post_send failed");
    }
    bool got_send = false, got_recv = false;
    std::chrono::steady_clock::time_point deadline{};
    bool deadline_set = false;
    uint32_t spins = 0;
    while (!got_send || !got_recv) {
        ibv_wc wc{};
        if (!got_send) {
            int ns = ibv_poll_cq(pq.send_cq, 1, &wc);
            if (ns < 0) throw std::runtime_error("ibv_poll_cq(send) error");
            if (ns == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    throw std::runtime_error("RDMA send WC error: " + std::string(ibv_wc_status_str(wc.status)));
                }
                got_send = true;
            }
        }
        if (!got_recv) {
            int nr = ibv_poll_cq(pq.recv_cq, 1, &wc);
            if (nr < 0) throw std::runtime_error("ibv_poll_cq(recv) error");
            if (nr == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    throw std::runtime_error("RDMA recv WC error: " + std::string(ibv_wc_status_str(wc.status)));
                }
                uint32_t peer_bytes = ntohl(wc.imm_data);
                if (peer_bytes != static_cast<uint32_t>(bytes)) {
                    throw std::runtime_error("RDMA collective size mismatch with peer " + std::to_string(peer) +
                                             ": expected " + std::to_string(bytes) +
                                             "B, got " + std::to_string(peer_bytes) + "B");
                }
                got_recv = true;
            }
        }
        if (!got_send || !got_recv) {
            cpu_relax_spin();
            if ((++spins & 4095u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (!deadline_set) { deadline = now + std::chrono::seconds(15); deadline_set = true; }
                else if (now > deadline) {
                    throw std::runtime_error("RDMA exchange timeout with peer " + std::to_string(peer));
                }
            }
        }
    }
    pq.recv_slot ^= 1u;
    return slot_off;
}

void RdmaCommunicator::rdma_exchange_two_peers_inplace(int p_lo,
                                                       PeerRailQp& q_lo,
                                                       int p_hi,
                                                       PeerRailQp& q_hi,
                                                       size_t bytes,
                                                       uint32_t& out_slot_lo,
                                                       size_t& out_off_lo,
                                                       uint32_t& out_slot_hi,
                                                       size_t& out_off_hi,
                                                       bool share_lo_send) {
    if (bytes > RDMA_STAGE_BYTES) {
        throw std::runtime_error("3-node RDMA exchange exceeds persistent MR size");
    }
    drain_async_c2c(bytes > RDMA_ASYNC_TX_BASE);
    out_slot_lo = q_lo.recv_slot;
    out_slot_hi = q_hi.recv_slot;
    ensure_slot_idle(q_lo, out_slot_lo);
    ensure_slot_idle(q_lo, out_slot_lo ^ 1u);
    ensure_slot_idle(q_hi, out_slot_hi);
    ensure_slot_idle(q_hi, out_slot_hi ^ 1u);
    out_off_lo = static_cast<size_t>(out_slot_lo) * RDMA_STAGE_BYTES;
    out_off_hi = static_cast<size_t>(out_slot_hi) * RDMA_STAGE_BYTES;

    auto post_one = [&](int peer, PeerRailQp& pq, const uint8_t* tx_buf, uint32_t tx_lkey,
                        uint32_t slot, uint64_t wr_base) {
        ibv_recv_wr rwr{}; ibv_recv_wr* bad_r = nullptr;
        rwr.wr_id = wr_base + 1;
        if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) {
            throw std::runtime_error("3-node ibv_post_recv failed for peer " + std::to_string(peer));
        }
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uintptr_t>(tx_buf);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = tx_lkey;
        ibv_send_wr swr{}; ibv_send_wr* bad_s = nullptr;
        swr.wr_id = wr_base;
        swr.sg_list = &sge;
        swr.num_sge = 1;
        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        swr.send_flags = IBV_SEND_SIGNALED | ((bytes <= pq.max_inline_data) ? IBV_SEND_INLINE : 0);
        swr.imm_data = htonl(static_cast<uint32_t>(bytes));
        swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(slot) * RDMA_STAGE_BYTES;
        swr.wr.rdma.rkey = pq.remote_rkey;
        if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) {
            throw std::runtime_error("3-node ibv_post_send failed for peer " + std::to_string(peer));
        }
    };
    const bool use_sh = share_lo_send && (q_hi.shared_lo_send_mr != nullptr);
    post_one(p_lo, q_lo, q_lo.send_buf, q_lo.send_mr->lkey,
             out_slot_lo, static_cast<uint64_t>(p_lo) * 16 + 0);
    post_one(p_hi, q_hi, use_sh ? q_lo.send_buf : q_hi.send_buf,
             use_sh ? q_hi.shared_lo_send_mr->lkey : q_hi.send_mr->lkey,
             out_slot_hi, static_cast<uint64_t>(p_hi) * 16 + 0);

    bool slo = false, rlo = false, shi = false, rhi = false;
    std::chrono::steady_clock::time_point deadline{};
    bool deadline_set = false;
    auto poll_send = [](ibv_cq* cq, bool& flag) {
        if (flag) return;
        ibv_wc wc{};
        int n = ibv_poll_cq(cq, 1, &wc);
        if (n < 0) throw std::runtime_error("3-node ibv_poll_cq(send) error");
        if (n == 1) {
            if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("3-node RDMA send WC error");
            flag = true;
        }
    };
    auto poll_recv = [&](ibv_cq* cq, bool& flag, int peer) {
        if (flag) return;
        ibv_wc wc{};
        int n = ibv_poll_cq(cq, 1, &wc);
        if (n < 0) throw std::runtime_error("3-node ibv_poll_cq(recv) error");
        if (n == 1) {
            if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("3-node RDMA recv WC error");
            uint32_t peer_bytes = ntohl(wc.imm_data);
            if (peer_bytes != static_cast<uint32_t>(bytes)) {
                throw std::runtime_error("3-node RDMA size mismatch with peer " + std::to_string(peer));
            }
            flag = true;
        }
    };
    uint32_t spins = 0;
    while (!slo || !rlo || !shi || !rhi) {
        poll_send(q_lo.send_cq, slo);
        poll_recv(q_lo.recv_cq, rlo, p_lo);
        poll_send(q_hi.send_cq, shi);
        poll_recv(q_hi.recv_cq, rhi, p_hi);
        if (!slo || !rlo || !shi || !rhi) {
            cpu_relax_spin();
            if ((++spins & 4095u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (!deadline_set) { deadline = now + std::chrono::seconds(15); deadline_set = true; }
                else if (now > deadline) {
                    throw std::runtime_error("3-node parallel RDMA exchange timeout");
                }
            }
        }
    }
    q_lo.recv_slot ^= 1u;
    q_hi.recv_slot ^= 1u;
}

void RdmaCommunicator::rdma_exchange_two_peers_dual_rail_inplace(int p_lo,
                                                                 PeerConn& pc_lo,
                                                                 int p_hi,
                                                                 PeerConn& pc_hi,
                                                                 size_t b0,
                                                                 size_t b1,
                                                                 uint32_t& s_lo0,
                                                                 size_t& o_lo0,
                                                                 uint32_t& s_lo1,
                                                                 size_t& o_lo1,
                                                                 uint32_t& s_hi0,
                                                                 size_t& o_hi0,
                                                                 uint32_t& s_hi1,
                                                                 size_t& o_hi1,
                                                                 bool share_lo_send,
                                                                 size_t tx_offset) {
    if (tx_offset + b0 > RDMA_STAGE_BYTES || tx_offset + b1 > RDMA_STAGE_BYTES) {
        throw std::runtime_error("4-rail 3-node RDMA slice exceeds persistent MR size");
    }
    drain_async_c2c((tx_offset + std::max(b0, b1)) > RDMA_ASYNC_TX_BASE);
    PeerRailQp& lo0 = pc_lo.rails[0]; PeerRailQp& lo1 = pc_lo.rails[1];
    PeerRailQp& hi0 = pc_hi.rails[0]; PeerRailQp& hi1 = pc_hi.rails[1];
    s_lo0 = lo0.recv_slot; s_lo1 = lo1.recv_slot;
    s_hi0 = hi0.recv_slot; s_hi1 = hi1.recv_slot;
    ensure_slot_idle(lo0, s_lo0); ensure_slot_idle(lo0, s_lo0 ^ 1u);
    ensure_slot_idle(lo1, s_lo1); ensure_slot_idle(lo1, s_lo1 ^ 1u);
    ensure_slot_idle(hi0, s_hi0); ensure_slot_idle(hi0, s_hi0 ^ 1u);
    ensure_slot_idle(hi1, s_hi1); ensure_slot_idle(hi1, s_hi1 ^ 1u);
    o_lo0 = static_cast<size_t>(s_lo0) * RDMA_STAGE_BYTES;
    o_lo1 = static_cast<size_t>(s_lo1) * RDMA_STAGE_BYTES;
    o_hi0 = static_cast<size_t>(s_hi0) * RDMA_STAGE_BYTES;
    o_hi1 = static_cast<size_t>(s_hi1) * RDMA_STAGE_BYTES;

    auto post_one = [](PeerRailQp& pq, const uint8_t* tx_buf, uint32_t tx_lkey,
                       uint32_t slot, size_t len, uint64_t wr_base) {
        ibv_recv_wr rwr{}; ibv_recv_wr* bad_r = nullptr;
        rwr.wr_id = wr_base + 1;
        if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) throw std::runtime_error("4-rail ibv_post_recv failed");
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uintptr_t>(tx_buf);
        sge.length = static_cast<uint32_t>(len);
        sge.lkey = tx_lkey;
        ibv_send_wr swr{}; ibv_send_wr* bad_s = nullptr;
        swr.wr_id = wr_base;
        swr.sg_list = &sge; swr.num_sge = 1;
        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        swr.send_flags = IBV_SEND_SIGNALED | ((len <= pq.max_inline_data) ? IBV_SEND_INLINE : 0);
        swr.imm_data = htonl(static_cast<uint32_t>(len));
        swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(slot) * RDMA_STAGE_BYTES;
        swr.wr.rdma.rkey = pq.remote_rkey;
        if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) throw std::runtime_error("4-rail ibv_post_send failed");
    };
    const bool use_sh0 = share_lo_send && (hi0.shared_lo_send_mr != nullptr);
    const bool use_sh1 = share_lo_send && (hi1.shared_lo_send_mr != nullptr);
    post_one(lo0, lo0.send_buf + tx_offset, lo0.send_mr->lkey, s_lo0, b0, static_cast<uint64_t>(p_lo) * 16 + 0);
    post_one(lo1, lo1.send_buf + tx_offset, lo1.send_mr->lkey, s_lo1, b1, static_cast<uint64_t>(p_lo) * 16 + 4);
    post_one(hi0, (use_sh0 ? lo0.send_buf : hi0.send_buf) + tx_offset,
             use_sh0 ? hi0.shared_lo_send_mr->lkey : hi0.send_mr->lkey,
             s_hi0, b0, static_cast<uint64_t>(p_hi) * 16 + 0);
    post_one(hi1, (use_sh1 ? lo1.send_buf : hi1.send_buf) + tx_offset,
             use_sh1 ? hi1.shared_lo_send_mr->lkey : hi1.send_mr->lkey,
             s_hi1, b1, static_cast<uint64_t>(p_hi) * 16 + 4);

    bool done[8] = {};
    ibv_cq* cqs[8] = {
        lo0.send_cq, lo0.recv_cq, lo1.send_cq, lo1.recv_cq,
        hi0.send_cq, hi0.recv_cq, hi1.send_cq, hi1.recv_cq
    };
    const size_t expected_recv[8] = {0, b0, 0, b1, 0, b0, 0, b1};
    std::chrono::steady_clock::time_point deadline{};
    bool deadline_set = false;
    uint32_t spins = 0;
    int rem = 8;
    while (rem > 0) {
        for (int k = 0; k < 8; ++k) {
            if (done[k]) continue;
            ibv_wc wc{};
            int n = ibv_poll_cq(cqs[k], 1, &wc);
            if (n < 0) throw std::runtime_error("4-rail ibv_poll_cq error");
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("4-rail RDMA WC error");
                if ((k & 1) != 0) {
                    uint32_t peer_bytes = ntohl(wc.imm_data);
                    if (peer_bytes != static_cast<uint32_t>(expected_recv[k])) {
                        throw std::runtime_error("4-rail 3-node RDMA size mismatch: expected " +
                                                 std::to_string(expected_recv[k]) + "B, got " +
                                                 std::to_string(peer_bytes) + "B");
                    }
                }
                done[k] = true;
                --rem;
            }
        }
        if (rem > 0) {
            cpu_relax_spin();
            if ((++spins & 4095u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (!deadline_set) { deadline = now + std::chrono::seconds(15); deadline_set = true; }
                else if (now > deadline) {
                    throw std::runtime_error("4-rail 3-node RDMA exchange timeout");
                }
            }
        }
    }
    lo0.recv_slot ^= 1u; lo1.recv_slot ^= 1u;
    hi0.recv_slot ^= 1u; hi1.recv_slot ^= 1u;
}

}  // namespace rdma_internal

std::unique_ptr<Communicator> create_rdma_communicator(const TopologyConfig& topo) {
    return std::make_unique<rdma_internal::RdmaCommunicator>(topo);
}
#else
std::unique_ptr<Communicator> create_rdma_communicator(const TopologyConfig&) {
    throw std::runtime_error("Engine built without libibverbs support");
}
#endif

}  // namespace spark
