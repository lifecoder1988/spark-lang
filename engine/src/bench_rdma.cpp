#include "spark/comm.hpp"
#include "spark/memory.hpp"

#include <chrono>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    spark::TopologyConfig topo;
    topo.world_size = 2;
    topo.transport = "rdma";
    int iters = 200;

    bool host_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--rank") topo.rank = std::stoi(next());
        else if (a == "--world-size") topo.world_size = std::stoi(next());
        else if (a == "--peers") topo.peer_addrs = split_csv(next());
        else if (a == "--rdma-devs") topo.rdma_devs = split_csv(next());
        else if (a == "--transport") topo.transport = next();
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--host-only") host_only = true;
    }

    auto comm = spark::create_communicator(topo);
    cudaStream_t stream = nullptr;
    if (!host_only) {
        SPARK_CUDA_CHECK(cudaStreamCreate(&stream));
    }

    if (comm->rank() == 0) {
        std::cout << "[spark-rdma-bench] Backend=" << comm->backend_name()
                  << " mode=" << (host_only ? "host-zero-vram" : "cuda-device")
                  << " world_size=" << comm->world_size() << " iters=" << iters << "\n";
    }

    struct Case { const char* name; size_t floats; };
    std::vector<Case> cases = {
        {"decode-1tok-10KB-bf16",  2560},   // 10,240 bytes
        {"decode-1tok-20KB-f32",   5120},   // 20,480 bytes
        {"dspark-6tok-120KB-f32",  30720},  // 122,880 bytes
        {"prefill-128t-2.56MB",    655360}, // 2,621,440 bytes
    };

    for (const auto& c : cases) {
        std::vector<float> hbuf(c.floats, static_cast<float>(comm->rank() + 1));
        spark::GpuBuffer dbuf;
        if (!host_only) {
            dbuf.allocate(c.floats * sizeof(float));
            SPARK_CUDA_CHECK(cudaMemcpy(dbuf.data(), hbuf.data(), c.floats * sizeof(float), cudaMemcpyHostToDevice));
        }

        for (int w = 0; w < 10; ++w) {
            if (host_only) comm->all_reduce_sum_f32_host(hbuf.data(), c.floats);
            else comm->all_reduce_sum_f32(dbuf.as<float>(), c.floats, stream);
        }
        if (!host_only) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        comm->barrier();

        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (host_only) comm->all_reduce_sum_f32_host(hbuf.data(), c.floats);
            else comm->all_reduce_sum_f32(dbuf.as<float>(), c.floats, stream);
        }
        if (!host_only) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();

        double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double avg_us = total_us / iters;
        double bytes = static_cast<double>(c.floats * sizeof(float));
        double bw_gbs = (bytes / (avg_us * 1e-6)) / 1e9;
        if (comm->rank() == 0) {
            std::cout << "  " << c.name << " (" << (bytes / 1024.0) << " KiB): "
                      << avg_us << " us/op  |  eff_bw=" << bw_gbs << " GB/s\n";
        }
    }

    comm->barrier();
    if (stream) cudaStreamDestroy(stream);
    return 0;
}
