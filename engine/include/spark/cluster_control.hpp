#pragma once

#include <cstdint>
#include <vector>

#include "spark/comm.hpp"
#include "spark/model.hpp"

namespace spark {

// Multi-rank control-plane wire protocol broadcast from rank 0 to worker ranks (rank > 0).
// Decoupled from HTTP/SSE serving so worker nodes do not depend on OpenAIServer.
constexpr uint32_t kSparkReqMagic       = 0x53504B31u;
constexpr uint32_t kSparkBatchMagic     = 0x53504B32u;
constexpr uint32_t kSparkKeepaliveMagic = 0x53504B33u;
constexpr uint32_t kSparkShutdownMagic  = 0x53504B34u;
constexpr uint32_t kSparkAdmitMagic     = 0x53504B35u;

struct CtrlHeader {
    uint32_t magic = 0;
    int32_t  count = 0;
    int32_t  max_new_or_batch = 0;
    float    temperature = 0.0f;
    float    top_p = 0.95f;
    int32_t  top_k = 50;
    uint32_t flags = 0;
    float    dspark_conf_threshold = 0.60f;
    float    expert_topp = 1.0f;
    int32_t  prefix_hint_len = 0;
    uint64_t seed = 42;
    uint32_t reserved[4] = {};
};
static_assert(sizeof(CtrlHeader) == 64, "CtrlHeader must be 64 bytes");

CtrlHeader pack_req_hdr(const std::vector<int32_t>& pids,
                        const GenerationParams& gp,
                        uint32_t img_payload_bytes = 0);

GenerationParams unpack_req_hdr(const CtrlHeader& h);

void broadcast_batch_requests(Communicator& comm,
                              uint32_t magic,
                              const std::vector<BatchRequest>& reqs,
                              int max_batch = 0,
                              uint32_t flags = 0);

// Blocking worker loop on rank > 0 receiving broadcast generation requests from rank 0.
void run_cluster_worker_loop(DeepSeekV41Model& model, Communicator& comm);

}  // namespace spark
