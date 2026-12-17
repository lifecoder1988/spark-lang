#include "spark/comm.hpp"
#include "spark/memory.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>

namespace spark {

// Forward factory helpers implemented in tcp_comm.cpp and rdma_comm.cpp
std::unique_ptr<Communicator> create_tcp_communicator(const TopologyConfig& topo);
std::unique_ptr<Communicator> create_rdma_communicator(const TopologyConfig& topo);

namespace {

class SingleCommunicator final : public Communicator {
public:
    int rank() const override { return 0; }
    int world_size() const override { return 1; }
    std::string backend_name() const override { return "single"; }

    void all_reduce_sum_f32(float*, size_t, cudaStream_t) override {}
    void all_reduce_sum_f32_host(float*, size_t) override {}
    void all_reduce_sum_bf16(uint16_t*, size_t, cudaStream_t) override {}
    void all_gather_f32(const float* sendbuf, float* recvbuf, size_t local_count, cudaStream_t stream) override {
        if (sendbuf != recvbuf && local_count > 0) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(recvbuf, sendbuf, local_count * sizeof(float), cudaMemcpyDefault, stream));
        }
    }
    void all_gather_bytes_host(const void* sendbuf, void* recvbuf, size_t local_bytes) override {
        if (sendbuf != recvbuf && local_bytes > 0) {
            std::memcpy(recvbuf, sendbuf, local_bytes);
        }
    }
    void broadcast_i32(int32_t*, size_t, int, cudaStream_t) override {}
    void broadcast_ctrl_bytes_host(void*, size_t, int) override {}
    void barrier() override {}
};

}  // namespace

std::unique_ptr<Communicator> create_communicator(const TopologyConfig& topo) {
    if (topo.world_size <= 1) {
        return std::make_unique<SingleCommunicator>();
    }
    if (topo.transport == "rdma") {
        return create_rdma_communicator(topo);
    }
    if (topo.transport == "auto") {
#ifdef SPARK_HAS_IBVERBS
        try {
            return create_rdma_communicator(topo);
        } catch (const std::exception& e) {
            std::cerr << "[spark-comm] RoCE RDMA init failed (" << e.what()
                      << "), falling back to TCP communicator.\n";
        }
#endif
    }
    return create_tcp_communicator(topo);
}

}  // namespace spark
