#include "rdma_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

struct RdmaCommunicator::RdmaOverlapState {
    static constexpr size_t kRingCap = 16;  // Power of two

    struct Task {
        uint64_t seq = 0;
        uint16_t* buf = nullptr;
        size_t count = 0;
        size_t slot = 0;
    };

    cudaStream_t comm_stream = nullptr;
    cudaEvent_t ready_ev[kRingCap]{};
    cudaEvent_t done_ev[kRingCap]{};
    Task ring[kRingCap]{};

    uint64_t next_submit_seq = 0;
    uint64_t synced_seq = 0;
    std::atomic<uint64_t> submitted_seq{0};
    std::atomic<uint64_t> completed_seq{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> has_error{false};

    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::string error_msg;
    std::thread worker;
};

void RdmaCommunicator::RdmaOverlapDeleter::operator()(RdmaOverlapState* p) const noexcept {
    delete p;
}

namespace {

inline void relax_spin() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

}  // namespace

void RdmaCommunicator::init_overlap_worker() {
    if (world_size_ < 2) return;
    bool any_pinned = false;
    for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        for (int r = 0; r < peers_[p].n_rails; ++r) {
            if (peers_[p].rails[r].cuda_pinned) any_pinned = true;
        }
    }
    if (!any_pinned) return;
    if (cudaGetDevice(&cuda_device_) != cudaSuccess) {
        cudaGetLastError();
        return;
    }

    auto st = std::unique_ptr<RdmaOverlapState, RdmaOverlapDeleter>(new RdmaOverlapState());
    int low_pri = 0, high_pri = 0;
    cudaError_t pri_err = cudaDeviceGetStreamPriorityRange(&low_pri, &high_pri);
    cudaError_t sc_err = (pri_err == cudaSuccess && high_pri < low_pri)
        ? cudaStreamCreateWithPriority(&st->comm_stream, cudaStreamNonBlocking, high_pri)
        : cudaStreamCreateWithFlags(&st->comm_stream, cudaStreamNonBlocking);
    if (sc_err != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < RdmaOverlapState::kRingCap; ++i) {
        if (cudaEventCreateWithFlags(&st->ready_ev[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&st->done_ev[i], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            for (size_t j = 0; j <= i; ++j) {
                if (st->ready_ev[j]) cudaEventDestroy(st->ready_ev[j]);
                if (st->done_ev[j]) cudaEventDestroy(st->done_ev[j]);
            }
            cudaStreamDestroy(st->comm_stream);
            return;
        }
    }
    overlap_ = std::move(st);
    // When NVLink-C2C async proxy is active, GPU streams enqueue directly onto comm_stream without an extra OS worker thread!
    if (!cluster_c2c_async_ok_) {
        overlap_->worker = std::thread([this]() { overlap_worker_loop(); });
    }
}

void RdmaCommunicator::stop_overlap_worker() noexcept {
    if (!overlap_) return;
    try {
        drain_overlap_worker();
    } catch (...) {
    }
    {
        std::lock_guard<std::mutex> lk(overlap_->mu);
        overlap_->stop.store(true, std::memory_order_release);
    }
    overlap_->cv_work.notify_all();
    if (overlap_->worker.joinable()) overlap_->worker.join();
    for (size_t i = 0; i < RdmaOverlapState::kRingCap; ++i) {
        if (overlap_->ready_ev[i]) { cudaEventDestroy(overlap_->ready_ev[i]); overlap_->ready_ev[i] = nullptr; }
        if (overlap_->done_ev[i]) { cudaEventDestroy(overlap_->done_ev[i]); overlap_->done_ev[i] = nullptr; }
    }
    if (overlap_->comm_stream) {
        cudaStreamDestroy(overlap_->comm_stream);
        overlap_->comm_stream = nullptr;
    }
    cudaGetLastError();
    overlap_.reset();
}

void RdmaCommunicator::drain_overlap_worker(bool require_host_sync) {
    if (!overlap_) return;
    if (overlap_->worker.joinable() && std::this_thread::get_id() == overlap_->worker.get_id()) return;

    const uint64_t target = overlap_->submitted_seq.load(std::memory_order_acquire);
    if (overlap_->worker.joinable()) {
        uint32_t spins = 0;
        while (overlap_->completed_seq.load(std::memory_order_acquire) < target) {
            if (overlap_->has_error.load(std::memory_order_acquire)) break;
            if (++spins < 16384u) {
                relax_spin();
                continue;
            }
            std::unique_lock<std::mutex> lk(overlap_->mu);
            overlap_->cv_done.wait(lk, [this, target]() {
                return overlap_->has_error.load(std::memory_order_acquire) ||
                       overlap_->completed_seq.load(std::memory_order_acquire) >= target;
            });
        }
        if (overlap_->has_error.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(overlap_->mu);
            throw std::runtime_error(overlap_->error_msg.empty()
                                         ? "Async overlapped RDMA AllReduce failed"
                                         : overlap_->error_msg);
        }
    }
    if (require_host_sync && target > overlap_->synced_seq) {
        const size_t slot = static_cast<size_t>(target & (RdmaOverlapState::kRingCap - 1));
        SPARK_CUDA_CHECK(cudaEventSynchronize(overlap_->done_ev[slot]));
        overlap_->synced_seq = target;
    }
}

void RdmaCommunicator::overlap_worker_loop() {
    (void)cudaSetDevice(cuda_device_);
    uint64_t next_seq = 1;
    uint32_t idle_spins = 0;
    while (!overlap_->stop.load(std::memory_order_acquire)) {
        const uint64_t sub = overlap_->submitted_seq.load(std::memory_order_acquire);
        if (next_seq <= sub) {
            idle_spins = 0;
            const auto task = overlap_->ring[next_seq & (RdmaOverlapState::kRingCap - 1)];
            try {
                SPARK_CUDA_CHECK(cudaStreamWaitEvent(overlap_->comm_stream, overlap_->ready_ev[task.slot], 0));
                all_reduce_bf16_on_stream(task.buf, task.count, overlap_->comm_stream);
                SPARK_CUDA_CHECK(cudaEventRecord(overlap_->done_ev[task.slot], overlap_->comm_stream));
                {
                    std::lock_guard<std::mutex> lk(overlap_->mu);
                    overlap_->completed_seq.store(next_seq, std::memory_order_release);
                }
                overlap_->cv_done.notify_all();
                ++next_seq;
            } catch (const std::exception& ex) {
                {
                    std::lock_guard<std::mutex> lk(overlap_->mu);
                    if (overlap_->error_msg.empty()) overlap_->error_msg = ex.what();
                    overlap_->has_error.store(true, std::memory_order_release);
                    overlap_->completed_seq.store(UINT64_MAX, std::memory_order_release);
                }
                overlap_->cv_done.notify_all();
                return;
            }
            continue;
        }
        if (++idle_spins < 16384u) {
            relax_spin();
            continue;
        }
        idle_spins = 0;
        std::unique_lock<std::mutex> lk(overlap_->mu);
        if (overlap_->submitted_seq.load(std::memory_order_acquire) < next_seq &&
            !overlap_->stop.load(std::memory_order_acquire)) {
            overlap_->cv_work.wait(lk, [this, next_seq]() {
                return overlap_->stop.load(std::memory_order_acquire) ||
                       overlap_->submitted_seq.load(std::memory_order_acquire) >= next_seq;
            });
        }
    }
}

Communicator::AsyncCommHandle RdmaCommunicator::all_reduce_sum_bf16_async(uint16_t* buf,
                                                                          size_t count,
                                                                          cudaStream_t compute_stream) {
    if (count == 0) return 0;
    const size_t bytes = count * sizeof(uint16_t);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(compute_stream, &cap_st) == cudaSuccess &&
                            cap_st != cudaStreamCaptureStatusNone);
    if (cluster_c2c_async_ok_ && c2c_proxy_ && overlap_ && !capturing && bytes >= (256ULL * 1024ULL)) {
        // Zero-CPU-sync GPU-stream overlapped C2C RDMA: hand off compute_stream -> comm_stream via cudaEvent!
        const uint64_t next_s = ++overlap_->next_submit_seq;
        const size_t slot = static_cast<size_t>(next_s & (RdmaOverlapState::kRingCap - 1));
        SPARK_CUDA_CHECK(cudaEventRecord(overlap_->ready_ev[slot], compute_stream));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(overlap_->comm_stream, overlap_->ready_ev[slot], 0));
        if (try_all_reduce_c2c_async(buf, count, bytes, /*is_bf16=*/true, overlap_->comm_stream)) {
            SPARK_CUDA_CHECK(cudaEventRecord(overlap_->done_ev[slot], overlap_->comm_stream));
            overlap_->submitted_seq.store(next_s, std::memory_order_release);
            overlap_->completed_seq.store(next_s, std::memory_order_release);
            return next_s;
        }
    }
    if (cluster_c2c_async_ok_ && c2c_proxy_) {
        drain_overlap_worker();
        if (try_all_reduce_c2c_async(buf, count, bytes, /*is_bf16=*/true, compute_stream)) {
            return 0;
        }
    }
    if (!overlap_ || world_size_ < 2 || bytes < (1024ULL * 1024ULL) || capturing) {
        all_reduce_sum_bf16(buf, count, compute_stream);
        return 0;
    }
    if (overlap_->has_error.load(std::memory_order_acquire)) {
        drain_overlap_worker();
    }

    const uint64_t next_s = overlap_->next_submit_seq + 1;
    uint32_t spins = 0;
    while (next_s - overlap_->completed_seq.load(std::memory_order_acquire) >= (RdmaOverlapState::kRingCap - 1)) {
        if (overlap_->has_error.load(std::memory_order_acquire)) drain_overlap_worker();
        if (++spins < 16384u) {
            relax_spin();
            continue;
        }
        std::unique_lock<std::mutex> lk(overlap_->mu);
        overlap_->cv_done.wait(lk, [this, next_s]() {
            return overlap_->has_error.load(std::memory_order_acquire) ||
                   (next_s - overlap_->completed_seq.load(std::memory_order_acquire) <
                    (RdmaOverlapState::kRingCap - 1));
        });
    }
    if (overlap_->has_error.load(std::memory_order_acquire)) drain_overlap_worker();

    overlap_->next_submit_seq = next_s;
    const size_t slot = static_cast<size_t>(next_s & (RdmaOverlapState::kRingCap - 1));
    SPARK_CUDA_CHECK(cudaEventRecord(overlap_->ready_ev[slot], compute_stream));
    overlap_->ring[slot] = RdmaOverlapState::Task{next_s, buf, count, slot};
    {
        std::lock_guard<std::mutex> lk(overlap_->mu);
        overlap_->submitted_seq.store(next_s, std::memory_order_release);
    }
    overlap_->cv_work.notify_one();
    return next_s;
}

void RdmaCommunicator::wait_all_reduce_async(AsyncCommHandle handle, cudaStream_t compute_stream) {
    if (handle == 0 || !overlap_) return;
    if (overlap_->worker.joinable()) {
        uint32_t spins = 0;
        while (overlap_->completed_seq.load(std::memory_order_acquire) < handle) {
            if (overlap_->has_error.load(std::memory_order_acquire)) break;
            if (++spins < 16384u) {
                relax_spin();
                continue;
            }
            std::unique_lock<std::mutex> lk(overlap_->mu);
            overlap_->cv_done.wait(lk, [this, handle]() {
                return overlap_->has_error.load(std::memory_order_acquire) ||
                       overlap_->completed_seq.load(std::memory_order_acquire) >= handle;
            });
        }
        if (overlap_->has_error.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(overlap_->mu);
            throw std::runtime_error(overlap_->error_msg.empty()
                                         ? "Async overlapped RDMA AllReduce failed"
                                         : overlap_->error_msg);
        }
    }
    const size_t slot = static_cast<size_t>(handle & (RdmaOverlapState::kRingCap - 1));
    SPARK_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, overlap_->done_ev[slot], 0));
}

}  // namespace rdma_internal
#endif

}  // namespace spark
