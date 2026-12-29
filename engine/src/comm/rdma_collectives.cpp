#include "rdma_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include "spark/kernels_elem.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

void RdmaCommunicator::stage_gpu_to_send(const void* src0, PeerRailQp& dst0, size_t b0,
                                         const void* src1, PeerRailQp* dst1, size_t b1,
                                         cudaStream_t stream) {
    drain_async_c2c(std::max(b0, b1) > RDMA_ASYNC_TX_BASE);
    ensure_send_idle(dst0);
    if (b1 > 0 && dst1 != nullptr) ensure_send_idle(*dst1);

    const bool can_c2c_doorbell =
        ((b0 + b1) <= RDMA_C2C_DOORBELL_MAX_BYTES) &&
        (doorbell_host_ != nullptr) && (doorbell_dev_ != nullptr) &&
        (dst0.send_dev != nullptr) &&
        (b1 == 0 || (dst1 != nullptr && dst1->send_dev != nullptr));

    if (can_c2c_doorbell) {
        const uint64_t target_seq = ++doorbell_seq_;
        kernels::launch_stage_and_signal_sys(
            src0, dst0.send_dev, b0,
            src1, (b1 > 0 && dst1 != nullptr) ? dst1->send_dev : nullptr, b1,
            doorbell_dev_, target_seq, stream);
        uint32_t spins = 0;
        while (__atomic_load_n(doorbell_host_, __ATOMIC_ACQUIRE) < target_seq) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#endif
            if (++spins >= 262144u) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                break;
            }
        }
        retire_slots_for_stream(stream);
        return;
    }

    SPARK_CUDA_CHECK(cudaMemcpyAsync(dst0.send_buf, src0, b0, cudaMemcpyDeviceToHost, stream));
    if (b1 > 0 && dst1 != nullptr) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(dst1->send_buf, src1, b1, cudaMemcpyDeviceToHost, stream));
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    retire_slots_for_stream(stream);
}

void RdmaCommunicator::ensure_d2h_pipeline() {
    if (!d2h_stream_) {
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
    }
    if (!pipe_ready_ev_) {
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&pipe_ready_ev_, cudaEventDisableTiming));
    }
    for (int i = 0; i < 2; ++i) {
        if (!d2h_done_ev_[i]) {
            SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&d2h_done_ev_[i], cudaEventDisableTiming));
        }
    }
}

void RdmaCommunicator::all_reduce_sum_f32_host(float* buf, size_t count) {
    if (count == 0) return;
    drain_overlap_worker();
    const size_t max_elems = RDMA_STAGE_BYTES / sizeof(float);
    if (count > max_elems) {
        for (size_t off = 0; off < count; off += max_elems) {
            all_reduce_sum_f32_host(buf + off, std::min(max_elems, count - off));
        }
        return;
    }
    const size_t bytes = count * sizeof(float);
    if (bytes > RDMA_ASYNC_TX_BASE) drain_async_c2c(true);
    if (world_size_ == 3 && bytes <= RDMA_STAGE_BYTES) {
        const int p_lo = (rank_ == 0) ? 1 : 0;
        const int p_hi = (rank_ == 2) ? 1 : 2;
        PeerConn& pc_lo = peers_[p_lo];
        PeerConn& pc_hi = peers_[p_hi];
        if (pc_lo.n_rails >= 2 && pc_hi.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
            size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
            size_t b1 = bytes - b0;
            PeerRailQp& lo0 = pc_lo.rails[0]; PeerRailQp& lo1 = pc_lo.rails[1];
            PeerRailQp& hi0 = pc_hi.rails[0]; PeerRailQp& hi1 = pc_hi.rails[1];
            const bool share_lo = (hi0.shared_lo_send_mr != nullptr && hi1.shared_lo_send_mr != nullptr);
            ensure_send_idle(lo0); ensure_send_idle(lo1);
            if (!share_lo) { ensure_send_idle(hi0); ensure_send_idle(hi1); }
            std::memcpy(lo0.send_buf, buf, b0);
            std::memcpy(lo1.send_buf, reinterpret_cast<const uint8_t*>(buf) + b0, b1);
            if (!share_lo) {
                std::memcpy(hi0.send_buf, lo0.send_buf, b0);
                std::memcpy(hi1.send_buf, lo1.send_buf, b1);
            }
            uint32_t s_lo0, s_lo1, s_hi0, s_hi1;
            size_t o_lo0, o_lo1, o_hi0, o_hi1;
            rdma_exchange_two_peers_dual_rail_inplace(
                p_lo, pc_lo, p_hi, pc_hi, b0, b1,
                s_lo0, o_lo0, s_lo1, o_lo1, s_hi0, o_hi0, s_hi1, o_hi1, share_lo);
            const size_t c0 = b0 / sizeof(float);
            const size_t c1 = b1 / sizeof(float);
            const float* __restrict__ a0 = reinterpret_cast<const float*>(lo0.recv_buf + o_lo0);
            const float* __restrict__ pb0 = reinterpret_cast<const float*>(hi0.recv_buf + o_hi0);
            for (size_t i = 0; i < c0; ++i) {
                const float d = buf[i];
                buf[i] = (rank_ == 0) ? ((d + a0[i]) + pb0[i]) : ((rank_ == 1) ? ((a0[i] + d) + pb0[i]) : ((a0[i] + pb0[i]) + d));
            }
            const float* __restrict__ a1 = reinterpret_cast<const float*>(lo1.recv_buf + o_lo1);
            const float* __restrict__ pb1 = reinterpret_cast<const float*>(hi1.recv_buf + o_hi1);
            float* __restrict__ buf1 = buf + c0;
            for (size_t i = 0; i < c1; ++i) {
                const float d = buf1[i];
                buf1[i] = (rank_ == 0) ? ((d + a1[i]) + pb1[i]) : ((rank_ == 1) ? ((a1[i] + d) + pb1[i]) : ((a1[i] + pb1[i]) + d));
            }
            return;
        }
        PeerRailQp& q_lo = pc_lo.rails[0];
        PeerRailQp& q_hi = pc_hi.rails[0];
        const bool share_lo = (q_hi.shared_lo_send_mr != nullptr);
        ensure_send_idle(q_lo);
        if (!share_lo) ensure_send_idle(q_hi);
        std::memcpy(q_lo.send_buf, buf, bytes);
        if (!share_lo) std::memcpy(q_hi.send_buf, buf, bytes);
        uint32_t s_lo = 0, s_hi = 0;
        size_t o_lo = 0, o_hi = 0;
        rdma_exchange_two_peers_inplace(p_lo, q_lo, p_hi, q_hi, bytes, s_lo, o_lo, s_hi, o_hi, share_lo);
        const float* __restrict__ a = reinterpret_cast<const float*>(q_lo.recv_buf + o_lo);
        const float* __restrict__ b = reinterpret_cast<const float*>(q_hi.recv_buf + o_hi);
        for (size_t i = 0; i < count; ++i) {
            const float d = buf[i];
            buf[i] = (rank_ == 0) ? ((d + a[i]) + b[i]) : ((rank_ == 1) ? ((a[i] + d) + b[i]) : ((a[i] + b[i]) + d));
        }
        return;
    }
    const size_t total_elems = static_cast<size_t>(world_size_) * count;
    if (stage_peer_.size() < total_elems) stage_peer_.resize(total_elems);
    float* my_slice = stage_peer_.data() + static_cast<size_t>(rank_) * count;
    std::memcpy(my_slice, buf, count * sizeof(float));
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        rdma_exchange(p, my_slice, stage_peer_.data() + static_cast<size_t>(p) * count, count * sizeof(float));
    }
    // Accumulate in deterministic canonical rank order (0 .. world_size_ - 1)
    std::memcpy(buf, stage_peer_.data(), count * sizeof(float));
    for (int p = 1; p < world_size_; ++p) {
        const float* src = stage_peer_.data() + static_cast<size_t>(p) * count;
        for (size_t i = 0; i < count; ++i) buf[i] += src[i];
    }
}

void RdmaCommunicator::all_reduce_f32_2node(float* buf, size_t count, size_t bytes, cudaStream_t stream) {
    int peer = 1 - rank_;
    PeerConn& pc = peers_[peer];
    if (pc.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
        size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
        size_t b1 = bytes - b0;
        PeerRailQp& q0 = pc.rails[0];
        PeerRailQp& q1 = pc.rails[1];
        stage_gpu_to_send(buf, q0, b0, reinterpret_cast<const uint8_t*>(buf) + b0, &q1, b1, stream);

        uint32_t used0 = 0, used1 = 0;
        size_t off0 = 0, off1 = 0;
        rdma_exchange_dual_rail_inplace(peer, pc, b0, b1, used0, off0, used1, off1, "FP32");

        const size_t c0 = b0 / sizeof(float);
        const size_t c1 = b1 / sizeof(float);
        if (q0.recv_dev && q1.recv_dev) {
            kernels::launch_add_f32_inplace(
                buf, reinterpret_cast<const float*>(static_cast<const uint8_t*>(q0.recv_dev) + off0), c0, stream);
            kernels::launch_add_f32_inplace(
                buf + c0, reinterpret_cast<const float*>(static_cast<const uint8_t*>(q1.recv_dev) + off1), c1, stream);
            mark_slot_busy_stream(q0, used0, stream);
            mark_slot_busy_stream(q1, used1, stream);
        } else {
            float* __restrict__ d0 = reinterpret_cast<float*>(q0.send_buf);
            const float* __restrict__ p0 = reinterpret_cast<const float*>(q0.recv_buf + off0);
            for (size_t i = 0; i < c0; ++i) d0[i] += p0[i];
            float* __restrict__ d1 = reinterpret_cast<float*>(q1.send_buf);
            const float* __restrict__ p1 = reinterpret_cast<const float*>(q1.recv_buf + off1);
            for (size_t i = 0; i < c1; ++i) d1[i] += p1[i];
            SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q0.send_buf, b0, cudaMemcpyHostToDevice, stream));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, q1.send_buf, b1,
                                             cudaMemcpyHostToDevice, stream));
            mark_send_busy(q0, stream);
            mark_send_busy(q1, stream);
        }
        return;
    }

    PeerRailQp& pq = pc.rails[0];
    stage_gpu_to_send(buf, pq, bytes, nullptr, nullptr, 0, stream);
    const uint32_t used_slot = pq.recv_slot;
    const size_t off = rdma_exchange_inplace(pq, peer, bytes);
    if (pq.recv_dev) {
        kernels::launch_add_f32_inplace(
            buf, reinterpret_cast<const float*>(static_cast<const uint8_t*>(pq.recv_dev) + off), count, stream);
        mark_slot_busy_stream(pq, used_slot, stream);
    } else {
        float* __restrict__ dst = reinterpret_cast<float*>(pq.send_buf);
        const float* __restrict__ src = reinterpret_cast<const float*>(pq.recv_buf + off);
        for (size_t i = 0; i < count; ++i) dst[i] += src[i];
        SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, pq.send_buf, bytes, cudaMemcpyHostToDevice, stream));
        mark_send_busy(pq, stream);
    }
}

void RdmaCommunicator::all_reduce_f32_3node(float* buf, size_t count, size_t bytes, cudaStream_t stream) {
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    if (pc_lo.n_rails >= 2 && pc_hi.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
        size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
        size_t b1 = bytes - b0;
        PeerRailQp& lo0 = pc_lo.rails[0]; PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi0 = pc_hi.rails[0]; PeerRailQp& hi1 = pc_hi.rails[1];
        const bool share_lo = (hi0.shared_lo_send_mr != nullptr && hi1.shared_lo_send_mr != nullptr);
        if (!share_lo) { ensure_send_idle(hi0); ensure_send_idle(hi1); }
        stage_gpu_to_send(buf, lo0, b0, reinterpret_cast<const uint8_t*>(buf) + b0, &lo1, b1, stream);
        if (!share_lo) {
            std::memcpy(hi0.send_buf, lo0.send_buf, b0);
            std::memcpy(hi1.send_buf, lo1.send_buf, b1);
        }

        uint32_t s_lo0, s_lo1, s_hi0, s_hi1;
        size_t o_lo0, o_lo1, o_hi0, o_hi1;
        rdma_exchange_two_peers_dual_rail_inplace(
            p_lo, pc_lo, p_hi, pc_hi, b0, b1,
            s_lo0, o_lo0, s_lo1, o_lo1, s_hi0, o_hi0, s_hi1, o_hi1, share_lo);
        const size_t c0 = b0 / sizeof(float);
        const size_t c1 = b1 / sizeof(float);
        if (lo0.recv_dev && lo1.recv_dev && hi0.recv_dev && hi1.recv_dev) {
            kernels::launch_add3_f32_inplace(
                buf,
                reinterpret_cast<const float*>(static_cast<const uint8_t*>(lo0.recv_dev) + o_lo0),
                reinterpret_cast<const float*>(static_cast<const uint8_t*>(hi0.recv_dev) + o_hi0),
                c0, rank_, stream);
            kernels::launch_add3_f32_inplace(
                buf + c0,
                reinterpret_cast<const float*>(static_cast<const uint8_t*>(lo1.recv_dev) + o_lo1),
                reinterpret_cast<const float*>(static_cast<const uint8_t*>(hi1.recv_dev) + o_hi1),
                c1, rank_, stream);
            mark_slot_busy_stream(lo0, s_lo0, stream); mark_slot_busy_stream(lo1, s_lo1, stream);
            mark_slot_busy_stream(hi0, s_hi0, stream); mark_slot_busy_stream(hi1, s_hi1, stream);
        } else {
            float* __restrict__ d0 = reinterpret_cast<float*>(lo0.send_buf);
            const float* __restrict__ a0 = reinterpret_cast<const float*>(lo0.recv_buf + o_lo0);
            const float* __restrict__ pb0 = reinterpret_cast<const float*>(hi0.recv_buf + o_hi0);
            for (size_t i = 0; i < c0; ++i) {
                d0[i] = (rank_ == 0) ? ((d0[i] + a0[i]) + pb0[i]) : ((rank_ == 1) ? ((a0[i] + d0[i]) + pb0[i]) : ((a0[i] + pb0[i]) + d0[i]));
            }
            float* __restrict__ d1 = reinterpret_cast<float*>(lo1.send_buf);
            const float* __restrict__ a1 = reinterpret_cast<const float*>(lo1.recv_buf + o_lo1);
            const float* __restrict__ pb1 = reinterpret_cast<const float*>(hi1.recv_buf + o_hi1);
            for (size_t i = 0; i < c1; ++i) {
                d1[i] = (rank_ == 0) ? ((d1[i] + a1[i]) + pb1[i]) : ((rank_ == 1) ? ((a1[i] + d1[i]) + pb1[i]) : ((a1[i] + pb1[i]) + d1[i]));
            }
            SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, lo0.send_buf, b0, cudaMemcpyHostToDevice, stream));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, lo1.send_buf, b1,
                                             cudaMemcpyHostToDevice, stream));
            mark_send_busy(lo0, stream);
            mark_send_busy(lo1, stream);
        }
        return;
    }

    PeerRailQp& q_lo = pc_lo.rails[0];
    PeerRailQp& q_hi = pc_hi.rails[0];
    const bool share_lo = (q_hi.shared_lo_send_mr != nullptr);
    if (!share_lo) ensure_send_idle(q_hi);
    stage_gpu_to_send(buf, q_lo, bytes, nullptr, nullptr, 0, stream);
    if (!share_lo) std::memcpy(q_hi.send_buf, q_lo.send_buf, bytes);
    uint32_t s_lo = 0, s_hi = 0;
    size_t o_lo = 0, o_hi = 0;
    rdma_exchange_two_peers_inplace(p_lo, q_lo, p_hi, q_hi, bytes, s_lo, o_lo, s_hi, o_hi, share_lo);
    if (q_lo.recv_dev && q_hi.recv_dev) {
        kernels::launch_add3_f32_inplace(
            buf,
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(q_lo.recv_dev) + o_lo),
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(q_hi.recv_dev) + o_hi),
            count, rank_, stream);
        mark_slot_busy_stream(q_lo, s_lo, stream);
        mark_slot_busy_stream(q_hi, s_hi, stream);
        return;
    }
    float* __restrict__ d = reinterpret_cast<float*>(q_lo.send_buf);
    const float* __restrict__ a = reinterpret_cast<const float*>(q_lo.recv_buf + o_lo);
    const float* __restrict__ b = reinterpret_cast<const float*>(q_hi.recv_buf + o_hi);
    for (size_t i = 0; i < count; ++i) {
        d[i] = (rank_ == 0) ? ((d[i] + a[i]) + b[i]) : ((rank_ == 1) ? ((a[i] + d[i]) + b[i]) : ((a[i] + b[i]) + d[i]));
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q_lo.send_buf, bytes, cudaMemcpyHostToDevice, stream));
    mark_send_busy(q_lo, stream);
}

template <typename ElemT, typename LaunchAdd3Fn, typename TailFn>
bool RdmaCommunicator::try_all_reduce_3node_pipelined(ElemT* buf, size_t count, cudaStream_t stream,
                                                      LaunchAdd3Fn&& launch_add3, TailFn&& run_tail) {
    if (world_size_ != 3) return false;
    const size_t total_bytes = count * sizeof(ElemT);
    if (total_bytes < (1024ULL * 1024ULL)) return false;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return false;
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo], &pc_hi = peers_[p_hi];
    if (pc_lo.n_rails < 2 || pc_hi.n_rails < 2) return false;
    PeerRailQp &lo0 = pc_lo.rails[0], &lo1 = pc_lo.rails[1];
    PeerRailQp &hi0 = pc_hi.rails[0], &hi1 = pc_hi.rails[1];
    if (!lo0.cuda_pinned || !lo1.cuda_pinned || !hi0.cuda_pinned || !hi1.cuda_pinned) return false;
    if (!lo0.recv_dev || !lo1.recv_dev || !hi0.recv_dev || !hi1.recv_dev) return false;

    size_t pipe_chunk_bytes = RDMA_STAGE_BYTES - 128;
    if (total_bytes <= (4ULL * 1024ULL * 1024ULL)) pipe_chunk_bytes = 512ULL * 1024ULL;
    else if (total_bytes <= (16ULL * 1024ULL * 1024ULL)) pipe_chunk_bytes = 2ULL * 1024ULL * 1024ULL;
    else if (total_bytes <= (64ULL * 1024ULL * 1024ULL)) pipe_chunk_bytes = 4ULL * 1024ULL * 1024ULL;

    const size_t half_stage = RDMA_STAGE_BYTES / 2;
    const size_t chunk_elems = pipe_chunk_bytes / sizeof(ElemT);
    const size_t dual_min_elems = (dual_rail_threshold_bytes() + sizeof(ElemT) - 1) / sizeof(ElemT);
    const size_t n_pipe = count / chunk_elems;
    const size_t rem_elems = count - n_pipe * chunk_elems;
    const bool rem_in_pipe = (rem_elems >= dual_min_elems);
    const size_t total_pipe = n_pipe + (rem_in_pipe ? 1u : 0u);
    if (total_pipe < 2) return false;

    const bool share_lo = (hi0.shared_lo_send_mr != nullptr && hi1.shared_lo_send_mr != nullptr);
    drain_async_c2c(true);
    ensure_d2h_pipeline();
    ensure_send_idle(lo0); ensure_send_idle(lo1);
    if (!share_lo) { ensure_send_idle(hi0); ensure_send_idle(hi1); }
    SPARK_CUDA_CHECK(cudaEventRecord(pipe_ready_ev_, stream));
    SPARK_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, pipe_ready_ev_, 0));

    auto chunk_span = [&](size_t ci, size_t& out_off, size_t& out_b0, size_t& out_b1) {
        out_off = ci * chunk_elems;
        const size_t cb = std::min(chunk_elems, count - out_off) * sizeof(ElemT);
        out_b0 = (cb / 2) & ~static_cast<size_t>(63);
        out_b1 = cb - out_b0;
    };
    auto enqueue_d2h = [&](size_t ci) {
        size_t off = 0, b0 = 0, b1 = 0;
        chunk_span(ci, off, b0, b1);
        const size_t ping = ci & 1u, tx_off = ping * half_stage;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(buf + off);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(lo0.send_buf + tx_off, src, b0, cudaMemcpyDeviceToHost, d2h_stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(lo1.send_buf + tx_off, src + b0, b1, cudaMemcpyDeviceToHost, d2h_stream_));
        if (!share_lo) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(hi0.send_buf + tx_off, src, b0, cudaMemcpyDeviceToHost, d2h_stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(hi1.send_buf + tx_off, src + b0, b1, cudaMemcpyDeviceToHost, d2h_stream_));
        }
        SPARK_CUDA_CHECK(cudaEventRecord(d2h_done_ev_[ping], d2h_stream_));
    };

    enqueue_d2h(0);
    for (size_t ci = 0; ci < total_pipe; ++ci) {
        if (ci + 1 < total_pipe) enqueue_d2h(ci + 1);
        size_t off = 0, b0 = 0, b1 = 0;
        chunk_span(ci, off, b0, b1);
        const size_t ping = ci & 1u;
        SPARK_CUDA_CHECK(cudaEventSynchronize(d2h_done_ev_[ping]));
        uint32_t s_lo0, s_lo1, s_hi0, s_hi1;
        size_t o_lo0, o_lo1, o_hi0, o_hi1;
        rdma_exchange_two_peers_dual_rail_inplace(
            p_lo, pc_lo, p_hi, pc_hi, b0, b1,
            s_lo0, o_lo0, s_lo1, o_lo1, s_hi0, o_hi0, s_hi1, o_hi1, share_lo, ping * half_stage);
        const size_t c0 = b0 / sizeof(ElemT), c1 = b1 / sizeof(ElemT);
        launch_add3(buf + off,
                    static_cast<const uint8_t*>(lo0.recv_dev) + o_lo0,
                    static_cast<const uint8_t*>(hi0.recv_dev) + o_hi0, c0);
        launch_add3(buf + off + c0,
                    static_cast<const uint8_t*>(lo1.recv_dev) + o_lo1,
                    static_cast<const uint8_t*>(hi1.recv_dev) + o_hi1, c1);
        mark_slot_busy(lo0, s_lo0, stream); mark_slot_busy(lo1, s_lo1, stream);
        mark_slot_busy(hi0, s_hi0, stream); mark_slot_busy(hi1, s_hi1, stream);
    }
    if (!rem_in_pipe && rem_elems > 0) {
        const size_t tail_off = n_pipe * chunk_elems;
        run_tail(buf + tail_off, rem_elems, rem_elems * sizeof(ElemT));
    }
    return true;
}

void RdmaCommunicator::all_reduce_sum_f32(float* buf, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    drain_overlap_worker();
    const size_t bytes = count * sizeof(float);
    if (try_all_reduce_c2c_async(buf, count, bytes, /*is_bf16=*/false, stream)) return;
    const size_t max_elems = RDMA_STAGE_BYTES / sizeof(float);
    if (world_size_ == 3 && bytes >= (1024ULL * 1024ULL)) {
        const bool ok = try_all_reduce_3node_pipelined(
            buf, count, stream,
            [&](float* dst, const uint8_t* p0, const uint8_t* p1, size_t n) {
                kernels::launch_add3_f32_inplace(
                    dst, reinterpret_cast<const float*>(p0), reinterpret_cast<const float*>(p1), n, rank_, stream);
            },
            [&](float* dst, size_t n, size_t b) { all_reduce_f32_3node(dst, n, b, stream); });
        if (ok) return;
    }
    if (count > max_elems) {
        for (size_t off = 0; off < count; off += max_elems) {
            all_reduce_sum_f32(buf + off, std::min(max_elems, count - off), stream);
        }
        return;
    }
    if (world_size_ == 2 && bytes <= RDMA_STAGE_BYTES) {
        all_reduce_f32_2node(buf, count, bytes, stream);
        return;
    }
    if (world_size_ == 3 && bytes <= RDMA_STAGE_BYTES) {
        all_reduce_f32_3node(buf, count, bytes, stream);
        return;
    }

    if (stage_local_.size() < count) stage_local_.resize(count);
    if (stage_peer_.size() < count) stage_peer_.resize(count);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(stage_local_.data(), buf, bytes, cudaMemcpyDeviceToHost, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> peer_vals(static_cast<size_t>(world_size_) * count);
    std::memcpy(peer_vals.data() + static_cast<size_t>(rank_) * count, stage_local_.data(), bytes);
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        rdma_exchange(p, stage_local_.data(), peer_vals.data() + static_cast<size_t>(p) * count, bytes);
    }
    std::vector<float> acc(count, 0.0f);
    for (int p = 0; p < world_size_; ++p) {
        const float* src = peer_vals.data() + static_cast<size_t>(p) * count;
        for (size_t i = 0; i < count; ++i) acc[i] += src[i];
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, acc.data(), bytes, cudaMemcpyHostToDevice, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RdmaCommunicator::all_reduce_bf16_2node(uint16_t* buf, size_t count, size_t bytes, cudaStream_t stream) {
    int peer = 1 - rank_;
    PeerConn& pc = peers_[peer];
    auto add_bf16_slice = [](uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
        }
    };
    if (pc.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
        size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
        size_t b1 = bytes - b0;
        PeerRailQp& q0 = pc.rails[0];
        PeerRailQp& q1 = pc.rails[1];
        stage_gpu_to_send(buf, q0, b0, reinterpret_cast<const uint8_t*>(buf) + b0, &q1, b1, stream);

        uint32_t used0 = 0, used1 = 0;
        size_t off0 = 0, off1 = 0;
        rdma_exchange_dual_rail_inplace(peer, pc, b0, b1, used0, off0, used1, off1, "BF16");

        const size_t c0 = b0 / sizeof(uint16_t);
        const size_t c1 = b1 / sizeof(uint16_t);
        if (q0.recv_dev && q1.recv_dev) {
            kernels::launch_add_bf16_inplace(
                reinterpret_cast<__nv_bfloat16*>(buf),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(q0.recv_dev) + off0), c0, stream);
            kernels::launch_add_bf16_inplace(
                reinterpret_cast<__nv_bfloat16*>(buf) + c0,
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(q1.recv_dev) + off1), c1, stream);
            mark_slot_busy_stream(q0, used0, stream);
            mark_slot_busy_stream(q1, used1, stream);
        } else {
            add_bf16_slice(reinterpret_cast<uint16_t*>(q0.send_buf), reinterpret_cast<const uint16_t*>(q0.recv_buf + off0), c0);
            add_bf16_slice(reinterpret_cast<uint16_t*>(q1.send_buf), reinterpret_cast<const uint16_t*>(q1.recv_buf + off1), c1);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q0.send_buf, b0, cudaMemcpyHostToDevice, stream));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, q1.send_buf, b1,
                                             cudaMemcpyHostToDevice, stream));
            mark_send_busy(q0, stream);
            mark_send_busy(q1, stream);
        }
        return;
    }

    PeerRailQp& pq = pc.rails[0];
    stage_gpu_to_send(buf, pq, bytes, nullptr, nullptr, 0, stream);
    const uint32_t used_slot = pq.recv_slot;
    const size_t off = rdma_exchange_inplace(pq, peer, bytes);
    if (pq.recv_dev) {
        kernels::launch_add_bf16_inplace(
            reinterpret_cast<__nv_bfloat16*>(buf),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(pq.recv_dev) + off), count, stream);
        mark_slot_busy_stream(pq, used_slot, stream);
    } else {
        add_bf16_slice(reinterpret_cast<uint16_t*>(pq.send_buf), reinterpret_cast<const uint16_t*>(pq.recv_buf + off), count);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, pq.send_buf, bytes, cudaMemcpyHostToDevice, stream));
        mark_send_busy(pq, stream);
    }
}

void RdmaCommunicator::all_reduce_bf16_3node(uint16_t* buf, size_t count, size_t bytes, cudaStream_t stream) {
    const int p_lo = (rank_ == 0) ? 1 : 0;
    const int p_hi = (rank_ == 2) ? 1 : 2;
    PeerConn& pc_lo = peers_[p_lo];
    PeerConn& pc_hi = peers_[p_hi];
    if (pc_lo.n_rails >= 2 && pc_hi.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
        size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
        size_t b1 = bytes - b0;
        PeerRailQp& lo0 = pc_lo.rails[0]; PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi0 = pc_hi.rails[0]; PeerRailQp& hi1 = pc_hi.rails[1];
        const bool share_lo = (hi0.shared_lo_send_mr != nullptr && hi1.shared_lo_send_mr != nullptr);
        if (!share_lo) { ensure_send_idle(hi0); ensure_send_idle(hi1); }
        stage_gpu_to_send(buf, lo0, b0, reinterpret_cast<const uint8_t*>(buf) + b0, &lo1, b1, stream);
        if (!share_lo) {
            std::memcpy(hi0.send_buf, lo0.send_buf, b0);
            std::memcpy(hi1.send_buf, lo1.send_buf, b1);
        }

        uint32_t s_lo0, s_lo1, s_hi0, s_hi1;
        size_t o_lo0, o_lo1, o_hi0, o_hi1;
        rdma_exchange_two_peers_dual_rail_inplace(
            p_lo, pc_lo, p_hi, pc_hi, b0, b1,
            s_lo0, o_lo0, s_lo1, o_lo1, s_hi0, o_hi0, s_hi1, o_hi1, share_lo);
        const size_t c0 = b0 / sizeof(uint16_t);
        const size_t c1 = b1 / sizeof(uint16_t);
        if (lo0.recv_dev && lo1.recv_dev && hi0.recv_dev && hi1.recv_dev) {
            kernels::launch_add3_bf16_inplace(
                reinterpret_cast<__nv_bfloat16*>(buf),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(lo0.recv_dev) + o_lo0),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(hi0.recv_dev) + o_hi0),
                c0, rank_, stream);
            kernels::launch_add3_bf16_inplace(
                reinterpret_cast<__nv_bfloat16*>(buf) + c0,
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(lo1.recv_dev) + o_lo1),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(hi1.recv_dev) + o_hi1),
                c1, rank_, stream);
            mark_slot_busy_stream(lo0, s_lo0, stream); mark_slot_busy_stream(lo1, s_lo1, stream);
            mark_slot_busy_stream(hi0, s_hi0, stream); mark_slot_busy_stream(hi1, s_hi1, stream);
        } else {
            uint16_t* __restrict__ d0 = reinterpret_cast<uint16_t*>(lo0.send_buf);
            const uint16_t* __restrict__ a0 = reinterpret_cast<const uint16_t*>(lo0.recv_buf + o_lo0);
            const uint16_t* __restrict__ pb0 = reinterpret_cast<const uint16_t*>(hi0.recv_buf + o_hi0);
            for (size_t i = 0; i < c0; ++i) {
                float fd = bf16_to_f32(d0[i]), fa = bf16_to_f32(a0[i]), fb = bf16_to_f32(pb0[i]);
                float sum = (rank_ == 0) ? ((fd + fa) + fb) : ((rank_ == 1) ? ((fa + fd) + fb) : ((fa + fb) + fd));
                d0[i] = f32_to_bf16(sum);
            }
            uint16_t* __restrict__ d1 = reinterpret_cast<uint16_t*>(lo1.send_buf);
            const uint16_t* __restrict__ a1 = reinterpret_cast<const uint16_t*>(lo1.recv_buf + o_lo1);
            const uint16_t* __restrict__ pb1 = reinterpret_cast<const uint16_t*>(hi1.recv_buf + o_hi1);
            for (size_t i = 0; i < c1; ++i) {
                float fd = bf16_to_f32(d1[i]), fa = bf16_to_f32(a1[i]), fb = bf16_to_f32(pb1[i]);
                float sum = (rank_ == 0) ? ((fd + fa) + fb) : ((rank_ == 1) ? ((fa + fd) + fb) : ((fa + fb) + fd));
                d1[i] = f32_to_bf16(sum);
            }
            SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, lo0.send_buf, b0, cudaMemcpyHostToDevice, stream));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, lo1.send_buf, b1,
                                             cudaMemcpyHostToDevice, stream));
            mark_send_busy(lo0, stream);
            mark_send_busy(lo1, stream);
        }
        return;
    }

    PeerRailQp& q_lo = pc_lo.rails[0];
    PeerRailQp& q_hi = pc_hi.rails[0];
    const bool share_lo = (q_hi.shared_lo_send_mr != nullptr);
    if (!share_lo) ensure_send_idle(q_hi);
    stage_gpu_to_send(buf, q_lo, bytes, nullptr, nullptr, 0, stream);
    if (!share_lo) std::memcpy(q_hi.send_buf, q_lo.send_buf, bytes);
    uint32_t s_lo = 0, s_hi = 0;
    size_t o_lo = 0, o_hi = 0;
    rdma_exchange_two_peers_inplace(p_lo, q_lo, p_hi, q_hi, bytes, s_lo, o_lo, s_hi, o_hi, share_lo);
    if (q_lo.recv_dev && q_hi.recv_dev) {
        kernels::launch_add3_bf16_inplace(
            reinterpret_cast<__nv_bfloat16*>(buf),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(q_lo.recv_dev) + o_lo),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(q_hi.recv_dev) + o_hi),
            count, rank_, stream);
        mark_slot_busy_stream(q_lo, s_lo, stream);
        mark_slot_busy_stream(q_hi, s_hi, stream);
        return;
    }
    uint16_t* __restrict__ d = reinterpret_cast<uint16_t*>(q_lo.send_buf);
    const uint16_t* __restrict__ a = reinterpret_cast<const uint16_t*>(q_lo.recv_buf + o_lo);
    const uint16_t* __restrict__ b = reinterpret_cast<const uint16_t*>(q_hi.recv_buf + o_hi);
    for (size_t i = 0; i < count; ++i) {
        float fd = bf16_to_f32(d[i]), fa = bf16_to_f32(a[i]), fb = bf16_to_f32(b[i]);
        float sum = (rank_ == 0) ? ((fd + fa) + fb) : ((rank_ == 1) ? ((fa + fd) + fb) : ((fa + fb) + fd));
        d[i] = f32_to_bf16(sum);
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q_lo.send_buf, bytes, cudaMemcpyHostToDevice, stream));
    mark_send_busy(q_lo, stream);
}

void RdmaCommunicator::all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    drain_overlap_worker(/*require_host_sync=*/!cluster_c2c_async_ok_);
    all_reduce_bf16_on_stream(buf, count, stream);
}

void RdmaCommunicator::all_reduce_bf16_on_stream(uint16_t* buf, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    const size_t bytes = count * sizeof(uint16_t);
    if (try_all_reduce_c2c_async(buf, count, bytes, /*is_bf16=*/true, stream)) return;
    const size_t max_elems = RDMA_STAGE_BYTES / sizeof(uint16_t);
    if (world_size_ == 3 && bytes >= (1024ULL * 1024ULL)) {
        const bool ok = try_all_reduce_3node_pipelined(
            buf, count, stream,
            [&](uint16_t* dst, const uint8_t* p0, const uint8_t* p1, size_t n) {
                kernels::launch_add3_bf16_inplace(
                    reinterpret_cast<__nv_bfloat16*>(dst),
                    reinterpret_cast<const __nv_bfloat16*>(p0),
                    reinterpret_cast<const __nv_bfloat16*>(p1), n, rank_, stream);
            },
            [&](uint16_t* dst, size_t n, size_t b) { all_reduce_bf16_3node(dst, n, b, stream); });
        if (ok) return;
    }
    if (count > max_elems) {
        for (size_t off = 0; off < count; off += max_elems) {
            all_reduce_bf16_on_stream(buf + off, std::min(max_elems, count - off), stream);
        }
        return;
    }
    if (world_size_ == 2 && bytes <= RDMA_STAGE_BYTES) {
        all_reduce_bf16_2node(buf, count, bytes, stream);
        return;
    }
    if (world_size_ == 3 && bytes <= RDMA_STAGE_BYTES) {
        all_reduce_bf16_3node(buf, count, bytes, stream);
        return;
    }

    std::vector<uint16_t> local(count);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(local.data(), buf, bytes, cudaMemcpyDeviceToHost, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Gather in deterministic rank order (0..world_size-1) so 3-node BF16 sum is bit-identical across ranks.
    std::vector<uint16_t> all_bf16(static_cast<size_t>(world_size_) * count);
    std::memcpy(all_bf16.data() + static_cast<size_t>(rank_) * count, local.data(), bytes);
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        rdma_exchange(p, local.data(), all_bf16.data() + static_cast<size_t>(p) * count, bytes);
    }
    std::vector<float> acc(count, 0.0f);
    for (int p = 0; p < world_size_; ++p) {
        const uint16_t* src = all_bf16.data() + static_cast<size_t>(p) * count;
        for (size_t i = 0; i < count; ++i) acc[i] += bf16_to_f32(src[i]);
    }
    for (size_t i = 0; i < count; ++i) local[i] = f32_to_bf16(acc[i]);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, local.data(), bytes, cudaMemcpyHostToDevice, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RdmaCommunicator::all_gather_f32(const float* sendbuf, float* recvbuf, size_t local_count, cudaStream_t stream) {
    drain_overlap_worker();
    const uint64_t my_cnt = static_cast<uint64_t>(local_count);
    std::vector<uint64_t> counts(static_cast<size_t>(world_size_), 0);
    all_gather_bytes_host(&my_cnt, counts.data(), sizeof(uint64_t));

    std::vector<size_t> offsets(static_cast<size_t>(world_size_), 0);
    size_t total = 0;
    size_t max_cnt = 0;
    for (int r = 0; r < world_size_; ++r) {
        offsets[static_cast<size_t>(r)] = total;
        const size_t c = static_cast<size_t>(counts[static_cast<size_t>(r)]);
        total += c;
        if (c > max_cnt) max_cnt = c;
    }
    if (total == 0) return;

    const size_t max_elems = RDMA_STAGE_BYTES / sizeof(float);
    std::vector<float> local(max_cnt, 0.0f);
    if (local_count > 0) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(local.data(), sendbuf, local_count * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    std::vector<float> out(total, 0.0f);
    if (local_count > 0) {
        std::memcpy(out.data() + offsets[static_cast<size_t>(rank_)], local.data(), local_count * sizeof(float));
    }
    std::vector<float> peer_tmp;
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        const size_t peer_cnt = static_cast<size_t>(counts[static_cast<size_t>(p)]);
        const size_t xfer_cnt = std::max(local_count, peer_cnt);
        if (xfer_cnt == 0) continue;
        if (peer_cnt == xfer_cnt) {
            for (size_t off = 0; off < xfer_cnt; off += max_elems) {
                size_t chunk = std::min(max_elems, xfer_cnt - off);
                rdma_exchange(p, local.data() + off, out.data() + offsets[static_cast<size_t>(p)] + off,
                              chunk * sizeof(float));
            }
        } else {
            peer_tmp.resize(xfer_cnt);
            for (size_t off = 0; off < xfer_cnt; off += max_elems) {
                size_t chunk = std::min(max_elems, xfer_cnt - off);
                rdma_exchange(p, local.data() + off, peer_tmp.data() + off, chunk * sizeof(float));
            }
            if (peer_cnt > 0) {
                std::memcpy(out.data() + offsets[static_cast<size_t>(p)], peer_tmp.data(), peer_cnt * sizeof(float));
            }
        }
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(recvbuf, out.data(), total * sizeof(float), cudaMemcpyHostToDevice, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RdmaCommunicator::all_gather_bytes_host(const void* sendbuf, void* recvbuf, size_t local_bytes) {
    if (local_bytes == 0) return;
    drain_overlap_worker();
    if (local_bytes > RDMA_ASYNC_TX_BASE) drain_async_c2c(true);
    const uint8_t* src = static_cast<const uint8_t*>(sendbuf);
    uint8_t* dst_base = static_cast<uint8_t*>(recvbuf);
    std::memcpy(dst_base + static_cast<size_t>(rank_) * local_bytes, src, local_bytes);
    if (world_size_ == 3 && local_bytes <= RDMA_STAGE_BYTES) {
        const int p_lo = (rank_ == 0) ? 1 : 0;
        const int p_hi = (rank_ == 2) ? 1 : 2;
        PeerRailQp& q_lo = peers_[p_lo].rails[0];
        PeerRailQp& q_hi = peers_[p_hi].rails[0];
        const bool share_lo = (q_hi.shared_lo_send_mr != nullptr);
        ensure_send_idle(q_lo);
        if (!share_lo) ensure_send_idle(q_hi);
        std::memcpy(q_lo.send_buf, src, local_bytes);
        if (!share_lo) std::memcpy(q_hi.send_buf, src, local_bytes);
        uint32_t s_lo = 0, s_hi = 0;
        size_t o_lo = 0, o_hi = 0;
        rdma_exchange_two_peers_inplace(p_lo, q_lo, p_hi, q_hi, local_bytes, s_lo, o_lo, s_hi, o_hi, share_lo);
        std::memcpy(dst_base + static_cast<size_t>(p_lo) * local_bytes, q_lo.recv_buf + o_lo, local_bytes);
        std::memcpy(dst_base + static_cast<size_t>(p_hi) * local_bytes, q_hi.recv_buf + o_hi, local_bytes);
        return;
    }
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        for (size_t off = 0; off < local_bytes; off += RDMA_STAGE_BYTES) {
            size_t chunk = std::min(RDMA_STAGE_BYTES, local_bytes - off);
            rdma_exchange(p, src + off, dst_base + static_cast<size_t>(p) * local_bytes + off, chunk);
        }
    }
}

void RdmaCommunicator::broadcast_i32(int32_t* buf, size_t count, int root, cudaStream_t stream) {
    if (count == 0) return;
    drain_overlap_worker();
    if (root < 0 || root >= world_size_) {
        throw std::runtime_error("Invalid RDMA broadcast_i32 root rank");
    }
    const size_t max_elems = RDMA_STAGE_BYTES / sizeof(int32_t);
    std::vector<int32_t> host(count);
    if (rank_ == root) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(host.data(), buf, count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> dummy(std::min(count, max_elems));
        for (int p = 0; p < world_size_; ++p) {
            if (p == root) continue;
            for (size_t off = 0; off < count; off += max_elems) {
                size_t chunk = std::min(max_elems, count - off);
                rdma_exchange(p, host.data() + off, dummy.data(), chunk * sizeof(int32_t));
            }
        }
    } else {
        std::vector<int32_t> dummy(std::min(count, max_elems), 0);
        for (size_t off = 0; off < count; off += max_elems) {
            size_t chunk = std::min(max_elems, count - off);
            rdma_exchange(root, dummy.data(), host.data() + off, chunk * sizeof(int32_t));
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, host.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void RdmaCommunicator::barrier() {
    drain_overlap_worker();
    uint32_t tx = 0x5A5A5A5A, rx = 0;
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        rdma_exchange(p, &tx, &rx, sizeof(tx));
    }
}

}  // namespace rdma_internal
#endif

}  // namespace spark
