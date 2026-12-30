#pragma once

#include "rdma_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include <arpa/inet.h>
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace spark {
namespace rdma_internal {

enum class AsyncC2cOp : uint8_t {
    Direct = 0,
    Rs3Node = 1,
    Ag3Node = 2,
};

struct AsyncC2cDesc {
    uint64_t seq = 0;
    size_t tx_off = 0;
    size_t rx_off = 0;
    size_t b0 = 0;
    size_t b1 = 0;
    size_t b_hi0 = 0;
    size_t b_hi1 = 0;
    size_t rx_b0 = 0;
    size_t rx_b1 = 0;
    AsyncC2cOp op = AsyncC2cOp::Direct;
    bool dual_rail = false;
    bool share_lo = false;
    bool small_ring = true;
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
    std::atomic<uint64_t> send_clean_seq{0};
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

    struct GraphPlan {
        std::vector<AsyncC2cDesc> descs;
    };
    std::unordered_map<uint64_t, GraphPlan> graph_plans;
    uint64_t next_plan_id = 1;
    uint64_t active_capture_plan_id = 0;
    cudaStream_t active_capture_stream = nullptr;
};

inline void pin_thread_to_perf_core() noexcept {
#if defined(__linux__)
    int best_cpu = -1;
    long best_freq = -1;
    for (int cpu = 0; cpu < 128; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
        if (!f) continue;
        long freq = 0;
        if ((f >> freq) && freq >= best_freq) {
            best_freq = freq;
            best_cpu = cpu;  // Pick highest-numbered P-core to stay clear of cpu0 OS IRQs
        }
    }
    if (best_cpu >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(best_cpu, &cpuset);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }
#endif
}

inline void reap_send_cq_qp(PeerRailQp& pq,
                            uint32_t max_remaining,
                            const std::atomic<bool>* stop_flag,
                            const char* tag) {
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point deadline{};
    bool deadline_set = false;
    while (pq.pending_send_cq > 0) {
        ibv_wc wcs[16];
        const int n = ibv_poll_cq(pq.send_cq, 16, wcs);
        if (n < 0) throw std::runtime_error(std::string(tag) + ": async send ibv_poll_cq error");
        if (n > 0) {
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    throw std::runtime_error(std::string(tag) + ": async send WC error (" +
                                             ibv_wc_status_str(wcs[i].status) + ")");
                }
            }
            const uint32_t reaped = static_cast<uint32_t>(n);
            pq.pending_send_cq = (reaped >= pq.pending_send_cq) ? 0u : (pq.pending_send_cq - reaped);
            continue;
        }
        if (pq.pending_send_cq <= max_remaining) break;
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) {
            throw std::runtime_error(std::string(tag) + ": async RDMA send reap aborted on shutdown");
        }
        cpu_relax_spin();
        if ((++spins & 4095u) == 0u) {
            const auto now = std::chrono::steady_clock::now();
            if (!deadline_set) {
                deadline = now + std::chrono::seconds(15);
                deadline_set = true;
            } else if (now > deadline) {
                throw std::runtime_error(std::string(tag) + ": async RDMA send CQ timed out (15s)");
            }
        }
    }
}

inline void post_send_only_wr(PeerRailQp& pq,
                              const uint8_t* tx_ptr,
                              uint32_t tx_lkey,
                              size_t rx_off,
                              size_t len,
                              uint64_t wr_id,
                              bool selective_sig,
                              const std::atomic<bool>* stop_flag,
                              const char* tag) {
    // Bound in-flight WRs below large-ring capacity (4 slots) so lookahead-1 RSAG overlaps on wire safely.
    const uint32_t max_pend = selective_sig ? 2u : 2u;
    if (pq.pending_send_cq > max_pend) {
        reap_send_cq_qp(pq, max_pend, stop_flag, tag);
    }
    bool do_sig = !selective_sig || (pq.unsignaled_since_sig >= 7u);
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(tx_ptr);
    sge.length = static_cast<uint32_t>(len);
    sge.lkey = tx_lkey;

    ibv_send_wr swr{};
    ibv_send_wr* bad_s = nullptr;
    swr.wr_id = wr_id;
    swr.sg_list = &sge;
    swr.num_sge = 1;
    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    swr.send_flags = (do_sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u) |
                     ((len <= pq.max_inline_data) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
    swr.imm_data = htonl(static_cast<uint32_t>(len));
    swr.wr.rdma.remote_addr = pq.remote_vaddr + rx_off;
    swr.wr.rdma.rkey = pq.remote_rkey;
    if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) {
        throw std::runtime_error(std::string(tag) + ": async ibv_post_send failed");
    }
    if (do_sig) {
        pq.unsignaled_since_sig = 0u;
        ++pq.pending_send_cq;
    } else {
        ++pq.unsignaled_since_sig;
    }
}

inline void post_recv_only_wr(PeerRailQp& pq, uint64_t wr_id, const char* tag) {
    ibv_recv_wr rwr{};
    ibv_recv_wr* bad_r = nullptr;
    rwr.wr_id = wr_id;
    if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) {
        throw std::runtime_error(std::string(tag) + ": async ibv_post_recv failed");
    }
}

inline void poll_recv_cqs_until_done(ibv_cq** recv_cqs,
                                     const size_t* expected_recv,
                                     int n_cqs,
                                     const std::atomic<bool>* stop_flag,
                                     const char* tag) {
    bool done[4] = {};
    int rem = n_cqs;
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point deadline{};
    bool deadline_set = false;
    while (rem > 0) {
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) {
            throw std::runtime_error(std::string(tag) + ": async RDMA aborted on shutdown");
        }
        for (int k = 0; k < n_cqs; ++k) {
            if (done[k]) continue;
            ibv_wc wc{};
            const int n = ibv_poll_cq(recv_cqs[k], 1, &wc);
            if (n < 0) throw std::runtime_error(std::string(tag) + ": async recv ibv_poll_cq error");
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    throw std::runtime_error(std::string(tag) + ": async recv WC error (" +
                                             ibv_wc_status_str(wc.status) + ")");
                }
                const uint32_t got_b = ntohl(wc.imm_data);
                if (got_b != static_cast<uint32_t>(expected_recv[k])) {
                    throw std::runtime_error(std::string(tag) + ": async RDMA size mismatch");
                }
                done[k] = true;
                --rem;
            }
        }
        if (rem > 0) {
            cpu_relax_spin();
            if ((++spins & 4095u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (!deadline_set) {
                    deadline = now + std::chrono::seconds(15);
                    deadline_set = true;
                } else if (now > deadline) {
                    throw std::runtime_error(std::string(tag) + ": async RDMA recv timed out (15s)");
                }
            }
        }
    }
}

}  // namespace rdma_internal
}  // namespace spark
#endif
