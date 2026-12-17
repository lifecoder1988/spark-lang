#pragma once

#include <memory>

#include "spark/comm.hpp"

namespace spark {

// Internal backend factory helpers shared between comm_factory.cpp, tcp_comm.cpp, and rdma_comm.cpp.
std::unique_ptr<Communicator> create_tcp_communicator(const TopologyConfig& topo);
std::unique_ptr<Communicator> create_rdma_communicator(const TopologyConfig& topo);

}  // namespace spark
