#include "spark/cluster_control.hpp"
#include "spark/log.hpp"
#include "spark/vision.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace spark {

CtrlHeader pack_req_hdr(const std::vector<int32_t>& pids,
                        const GenerationParams& gp,
                        uint32_t img_payload_bytes) {
    CtrlHeader h{};
    h.magic = kSparkReqMagic;
    h.count = static_cast<int32_t>(pids.size());
    h.max_new_or_batch = gp.max_new_tokens;
    h.temperature = gp.temperature;
    h.top_p = gp.top_p;
    h.top_k = gp.top_k;
    h.flags = (gp.enable_dspark ? 1u : 0u) |
              (gp.dspark_adaptive ? 2u : 0u) |
              (gp.enable_copy_drafter ? 4u : 0u) |
              (gp.enable_radix_cache ? 8u : 0u) |
              (gp.force_rank0_sampling ? 16u : 0u) |
              (img_payload_bytes > 0 ? 32u : 0u) |
              (gp.enable_tree_dspark ? 64u : 0u);
    h.dspark_conf_threshold = gp.dspark_conf_threshold;
    h.expert_topp = gp.expert_topp;
    h.prefix_hint_len = gp.prefix_hint_len;
    h.seed = gp.seed;
    h.reserved[0] = img_payload_bytes;
    return h;
}

GenerationParams unpack_req_hdr(const CtrlHeader& h) {
    GenerationParams gp;
    gp.max_new_tokens = h.max_new_or_batch;
    gp.temperature = h.temperature;
    gp.top_p = h.top_p;
    gp.top_k = h.top_k;
    gp.enable_dspark = (h.flags & 1u) != 0;
    gp.dspark_adaptive = (h.flags & 2u) != 0;
    gp.enable_copy_drafter = (h.flags & 4u) != 0;
    gp.enable_radix_cache = (h.flags & 8u) != 0;
    gp.force_rank0_sampling = (h.flags & 16u) != 0;
    gp.enable_tree_dspark = (h.flags & 64u) != 0;
    gp.dspark_conf_threshold = h.dspark_conf_threshold;
    gp.expert_topp = h.expert_topp;
    gp.prefix_hint_len = h.prefix_hint_len;
    gp.seed = h.seed;
    return gp;
}

void broadcast_batch_requests(Communicator& comm,
                              uint32_t magic,
                              const std::vector<BatchRequest>& reqs,
                              int max_batch,
                              uint32_t flags) {
    CtrlHeader bhdr{};
    bhdr.magic = magic;
    bhdr.count = static_cast<int32_t>(reqs.size());
    bhdr.max_new_or_batch = max_batch;
    bhdr.flags = flags;
    comm.broadcast_ctrl_bytes_host(&bhdr, sizeof(bhdr), 0);
    for (const auto& r : reqs) {
        CtrlHeader rh = pack_req_hdr(r.prompt_tokens, r.params);
        comm.broadcast_ctrl_bytes_host(&rh, sizeof(rh), 0);
        comm.broadcast_ctrl_bytes_host(
            const_cast<int32_t*>(r.prompt_tokens.data()), r.prompt_tokens.size() * sizeof(int32_t), 0);
    }
}

void run_cluster_worker_loop(DeepSeekV41Model& model, Communicator& comm) {
    SPARK_LOG_INFO("Worker rank " << comm.rank() << "/" << comm.world_size()
                   << " entering zero-spin collective serve loop");
    const int max_seq_len = model.config().runtime_max_seq_len;
    while (true) {
        CtrlHeader hdr{};
        comm.broadcast_ctrl_bytes_host(&hdr, sizeof(hdr), 0);
        if (hdr.magic == kSparkKeepaliveMagic) continue;
        if (hdr.magic == kSparkShutdownMagic) {
            SPARK_LOG_INFO("Worker rank " << comm.rank() << " received graceful shutdown signal");
            break;
        }
        if (hdr.magic == kSparkBatchMagic) {
            int n_reqs = hdr.count;
            int max_batch = std::max(1, hdr.max_new_or_batch);
            if (n_reqs <= 0 || n_reqs > 1024) {
                std::string msg = "Worker received invalid batch request count: " + std::to_string(n_reqs);
                SPARK_LOG_ERROR("Worker rank " << comm.rank() << ": " << msg);
                throw std::runtime_error(msg);
            }
            std::vector<BatchRequest> breqs;
            breqs.reserve(static_cast<size_t>(n_reqs));
            for (int i = 0; i < n_reqs; ++i) {
                CtrlHeader rh{};
                comm.broadcast_ctrl_bytes_host(&rh, sizeof(rh), 0);
                if (rh.magic != kSparkReqMagic || rh.count <= 0 || rh.count > max_seq_len) {
                    std::ostringstream oss;
                    oss << "Worker received malformed batch item header (magic=0x"
                        << std::hex << rh.magic << std::dec << ", count=" << rh.count
                        << ", max_seq_len=" << max_seq_len << ")";
                    SPARK_LOG_ERROR("Worker rank " << comm.rank() << ": " << oss.str());
                    throw std::runtime_error(oss.str());
                }
                std::vector<int32_t> pids(static_cast<size_t>(rh.count), 0);
                comm.broadcast_ctrl_bytes_host(pids.data(), pids.size() * sizeof(int32_t), 0);
                breqs.push_back(BatchRequest{std::move(pids), unpack_req_hdr(rh)});
            }
            std::function<int(int, std::vector<BatchRequest>&)> poll_admit;
            if ((hdr.flags & 1u) != 0u) {
                poll_admit = [&comm, max_seq_len](int, std::vector<BatchRequest>& out) -> int {
                    CtrlHeader ah{};
                    comm.broadcast_ctrl_bytes_host(&ah, sizeof(ah), 0);
                    if (ah.magic != kSparkAdmitMagic || ah.count < 0 || ah.count > 64) {
                        throw std::runtime_error("Worker received malformed continuous-admit header");
                    }
                    for (int i = 0; i < ah.count; ++i) {
                        CtrlHeader rh{};
                        comm.broadcast_ctrl_bytes_host(&rh, sizeof(rh), 0);
                        if (rh.magic != kSparkReqMagic || rh.count <= 0 || rh.count > max_seq_len) {
                            throw std::runtime_error("Worker received malformed admitted item header");
                        }
                        std::vector<int32_t> pids(static_cast<size_t>(rh.count), 0);
                        comm.broadcast_ctrl_bytes_host(pids.data(), pids.size() * sizeof(int32_t), 0);
                        out.push_back(BatchRequest{std::move(pids), unpack_req_hdr(rh)});
                    }
                    return ah.count;
                };
            }
            model.generate_batch(breqs, max_batch, nullptr, nullptr, nullptr, nullptr, poll_admit);
            continue;
        }
        if (hdr.magic != kSparkReqMagic) {
            std::ostringstream oss;
            oss << "Worker received invalid CtrlHeader magic: 0x" << std::hex << hdr.magic;
            SPARK_LOG_ERROR("Worker rank " << comm.rank() << ": " << oss.str());
            throw std::runtime_error(oss.str());
        }
        if (hdr.count <= 0 || hdr.count > max_seq_len) {
            std::ostringstream oss;
            oss << "Worker received invalid prompt token count: " << hdr.count
                << " (runtime_max_seq_len=" << max_seq_len << ")";
            SPARK_LOG_ERROR("Worker rank " << comm.rank() << ": " << oss.str());
            throw std::runtime_error(oss.str());
        }
        std::vector<int32_t> prompt_ids(static_cast<size_t>(hdr.count), 0);
        comm.broadcast_ctrl_bytes_host(prompt_ids.data(), prompt_ids.size() * sizeof(int32_t), 0);
        std::vector<ImageInput> images;
        if ((hdr.flags & 32u) != 0 && hdr.reserved[0] > 0) {
            std::vector<uint8_t> img_bytes(hdr.reserved[0]);
            comm.broadcast_ctrl_bytes_host(img_bytes.data(), img_bytes.size(), 0);
            if (!deserialize_images(img_bytes.data(), img_bytes.size(), images)) {
                throw std::runtime_error("Worker received corrupt serialized ImageInput payload");
            }
        }
        model.generate(prompt_ids, unpack_req_hdr(hdr), nullptr, nullptr, nullptr,
                       images.empty() ? nullptr : &images);
    }
}

}  // namespace spark
