#include "comm_internal.hpp"
#include "spark/comm.hpp"
#include "spark/memory.hpp"

#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace spark {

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
    if (topo.transport == "tcp") {
        return create_tcp_communicator(topo);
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
        return create_tcp_communicator(topo);
    }
    throw std::invalid_argument("Unsupported --transport '" + topo.transport + "' (expected auto|rdma|tcp)");
}

void verify_cluster_consistency(Communicator& comm, uint64_t config_hash) {
    if (comm.world_size() <= 1) return;
    std::vector<uint64_t> all_hashes(static_cast<size_t>(comm.world_size()), 0);
    comm.all_gather_bytes_host(&config_hash, all_hashes.data(), sizeof(uint64_t));
    for (int r = 1; r < comm.world_size(); ++r) {
        if (all_hashes[static_cast<size_t>(r)] != all_hashes[0]) {
            std::ostringstream oss;
            oss << "Cluster configuration/feature mismatch between rank 0 (hash=0x"
                << std::hex << all_hashes[0] << ") and rank " << std::dec << r
                << " (hash=0x" << std::hex << all_hashes[static_cast<size_t>(r)]
                << ")! Ensure SPARK_* environment variables and CLI flags (--engram, --overlay, --vision-spkw, --expert-topp) match across all DGX Spark nodes.";
            throw std::runtime_error(oss.str());
        }
    }
}

}  // namespace spark
