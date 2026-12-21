#include "spark/comm.hpp"
#include "spark/memory.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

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
        {"decode-1tok-10KB-bf16",  2560},    // 10,240 bytes
        {"decode-1tok-20KB-f32",   5120},    // 20,480 bytes
        {"dspark-6tok-120KB-f32",  30720},   // 122,880 bytes
        {"prefill-128t-2.56MB",    655360},  // 2,621,440 bytes
        {"prefill-4096t-8MB-max",  2097152}, // 8,388,608 bytes (full RDMA_STAGE_BYTES)
    };

    // Verify all_gather_bytes_host correctness across all ranks
    {
        uint64_t my_tag = 0xABCD0000ULL + static_cast<uint64_t>(comm->rank() + 1);
        std::vector<uint64_t> gathered(static_cast<size_t>(comm->world_size()), 0);
        comm->all_gather_bytes_host(&my_tag, gathered.data(), sizeof(uint64_t));
        for (int r = 0; r < comm->world_size(); ++r) {
            if (gathered[static_cast<size_t>(r)] != 0xABCD0000ULL + static_cast<uint64_t>(r + 1)) {
                throw std::runtime_error("RDMA all_gather_bytes_host verification failed");
            }
        }
    }

    const float expected_sum = static_cast<float>(comm->world_size() * (comm->world_size() + 1) / 2);
    for (const auto& c : cases) {
        std::vector<float> hbuf(c.floats, static_cast<float>(comm->rank() + 1));
        spark::GpuBuffer dbuf;
        if (!host_only) {
            dbuf.allocate(c.floats * sizeof(float));
            SPARK_CUDA_CHECK(cudaMemcpy(dbuf.data(), hbuf.data(), c.floats * sizeof(float), cudaMemcpyHostToDevice));
            comm->all_reduce_sum_f32(dbuf.as<float>(), c.floats, stream);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> hchk(c.floats, 0.0f);
            SPARK_CUDA_CHECK(cudaMemcpy(hchk.data(), dbuf.data(), c.floats * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::fabs(hchk.front() - expected_sum) > 1e-4f || std::fabs(hchk.back() - expected_sum) > 1e-4f) {
                throw std::runtime_error(std::string("RDMA FP32 AllReduce verification failed on ") + c.name);
            }
            // Also verify BF16 AllReduce (both single-rail & dual-rail)
            std::vector<uint16_t> hbf(c.floats, f32_to_bf16_host(static_cast<float>(comm->rank() + 1)));
            spark::GpuBuffer dbf(c.floats * sizeof(uint16_t));
            SPARK_CUDA_CHECK(cudaMemcpy(dbf.data(), hbf.data(), c.floats * sizeof(uint16_t), cudaMemcpyHostToDevice));
            comm->all_reduce_sum_bf16(dbf.as<uint16_t>(), c.floats, stream);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            SPARK_CUDA_CHECK(cudaMemcpy(hbf.data(), dbf.data(), c.floats * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (std::fabs(bf16_to_f32_host(hbf.front()) - expected_sum) > 1e-2f ||
                std::fabs(bf16_to_f32_host(hbf.back()) - expected_sum) > 1e-2f) {
                throw std::runtime_error(std::string("RDMA BF16 AllReduce verification failed on ") + c.name);
            }
            SPARK_CUDA_CHECK(cudaMemcpy(dbuf.data(), hbuf.data(), c.floats * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> hchk = hbuf;
            comm->all_reduce_sum_f32_host(hchk.data(), c.floats);
            if (std::fabs(hchk.front() - expected_sum) > 1e-4f || std::fabs(hchk.back() - expected_sum) > 1e-4f) {
                throw std::runtime_error(std::string("RDMA host AllReduce verification failed on ") + c.name);
            }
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
