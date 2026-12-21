#include "comm_internal.hpp"
#include "spark/comm.hpp"
#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"

#include <stdexcept>

#ifdef SPARK_HAS_IBVERBS
#include "spark/kernels_elem.cuh"
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace {

constexpr size_t RDMA_STAGE_BYTES = 8 * 1024 * 1024;  // 8 MiB persistent MR per peer per rail
constexpr int MAX_RDMA_RAILS = 4;                     // Up to 4 ConnectX-7 HCAs per DGX Spark (2x dual-rail per edge in 3-node mesh)
constexpr int MAX_PEER_RAILS = 2;                     // Up to 2 parallel rails per peer edge (400GbE)

inline size_t dual_rail_threshold_bytes() {
    return RuntimeConfig::global().rdma_dual_kb * 1024ULL;
}

#pragma pack(push, 1)
struct RdmaHandshake {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t gid_index;
    uint8_t  gid[16];
    uint32_t rkey;
    uint64_t recv_vaddr;
    uint32_t active_mtu;
};

struct RailListMsg {
    uint32_t n_rails;
    uint8_t  gids[MAX_RDMA_RAILS][16];
};

struct RailPairWire {
    uint8_t peer_rail;
    uint8_t local_rail;
};

struct RailPlanMsg {
    uint32_t n_pairs;
    RailPairWire pairs[MAX_PEER_RAILS];
};
#pragma pack(pop)

struct UniqueFd {
    int fd = -1;
    UniqueFd() = default;
    explicit UniqueFd(int f) : fd(f) {}
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    UniqueFd& operator=(UniqueFd&& o) noexcept {
        if (this != &o) {
            reset();
            fd = o.fd;
            o.fd = -1;
        }
        return *this;
    }
    ~UniqueFd() { reset(); }
    void reset(int nfd = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = nfd;
    }
    int release() noexcept {
        int t = fd;
        fd = -1;
        return t;
    }
};

void resolve_ipv4_endpoint(const std::string& host, int port, sockaddr_in& out_addr) {
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    int rc = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (rc != 0 || !res) {
        throw std::runtime_error("RDMA bootstrap failed to resolve IPv4 peer '" + host + ":" + port_str +
                                 "': " + ::gai_strerror(rc));
    }
    std::memcpy(&out_addr, res->ai_addr, sizeof(sockaddr_in));
    ::freeaddrinfo(res);
}

void set_ctrl_sock_opts(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef TCP_KEEPIDLE
    int idle = 10, intvl = 3, cnt = 3;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
    struct timeval tv{};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool is_ipv4_mapped_gid(const uint8_t gid[16]) {
    for (int i = 0; i < 10; ++i) if (gid[i] != 0) return false;
    return gid[10] == 0xff && gid[11] == 0xff;
}

bool is_nonzero_gid(const uint8_t gid[16]) {
    for (int i = 0; i < 16; ++i) if (gid[i] != 0) return true;
    return false;
}

void send_exact(int fd, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        ssize_t r = ::send(fd, b + off, n - off, MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("RDMA ctrl TCP send failed");
        }
        if (r == 0) throw std::runtime_error("RDMA ctrl TCP send returned 0");
        off += static_cast<size_t>(r);
    }
}

void recv_exact(int fd, void* p, size_t n) {
    uint8_t* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        ssize_t r = ::recv(fd, b + off, n - off, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("RDMA ctrl TCP recv failed");
        }
        if (r == 0) throw std::runtime_error("RDMA ctrl TCP peer disconnected");
        off += static_cast<size_t>(r);
    }
}

// Bounded-wait control-plane recv using poll() configured via RuntimeConfig::global().ctrl_timeout_sec.
void recv_ctrl_blocking(int fd, void* p, size_t n) {
    if (n == 0) return;
    uint8_t* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    const int cfg_sec = RuntimeConfig::global().ctrl_timeout_sec;
    const int64_t first_byte_ms = (cfg_sec > 0)
        ? std::clamp<int64_t>(static_cast<int64_t>(cfg_sec) * 1000LL, 15000LL, 86400000LL)
        : -1LL;
    auto phase_deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(first_byte_ms > 0 ? first_byte_ms : 0);
    while (off < n) {
        int timeout_ms = -1;
        if (cfg_sec > 0) {
            auto now = std::chrono::steady_clock::now();
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(phase_deadline - now).count();
            if (rem <= 0) {
                throw std::runtime_error("RDMA ctrl poll timed out");
            }
            timeout_ms = static_cast<int>(std::min<int64_t>(rem, 86400000LL));
        }
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("RDMA ctrl poll failed");
        }
        if (pr == 0) {
            throw std::runtime_error("RDMA ctrl poll timed out");
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            throw std::runtime_error("RDMA ctrl socket error");
        }
        if ((pfd.revents & POLLHUP) && !(pfd.revents & POLLIN)) {
            throw std::runtime_error("RDMA ctrl peer disconnected (POLLHUP)");
        }
        ssize_t r = ::recv(fd, b + off, n - off, 0);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            throw std::runtime_error("RDMA ctrl recv failed");
        }
        if (r == 0) throw std::runtime_error("RDMA ctrl peer disconnected");
        off += static_cast<size_t>(r);
        if (cfg_sec > 0 && off < n) {
            phase_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
        }
    }
}

void parse_hp(const std::string& addr, std::string& host, int& port) {
    auto pos = addr.rfind(':');
    if (pos == std::string::npos) throw std::runtime_error("Invalid peer addr: " + addr);
    host = addr.substr(0, pos);
    std::string pstr = addr.substr(pos + 1);
    size_t consumed = 0;
    int p = std::stoi(pstr, &consumed);
    if (consumed != pstr.size() || p < 1 || p > 65535) {
        throw std::runtime_error("Invalid port in peer addr: " + addr);
    }
    port = p;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // preserve quiet NaN without wraparound
    }
    uint32_t lsb = (u >> 16) & 1;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// Find a valid RoCE v2 IPv4-mapped GID index on an active ConnectX-7 port by checking sysfs gid_attrs/types.
int select_roce_v2_gid(ibv_context* ctx, const std::string& hca_name, uint8_t port_num, int gid_tbl_len, ibv_gid& out_gid) {
    int fallback_v2 = -1;
    ibv_gid fallback_gid{};
    int max_idx = std::min(256, gid_tbl_len);
    for (int idx = 0; idx < max_idx; ++idx) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, port_num, idx, &g) != 0) continue;
        if (!is_nonzero_gid(g.raw)) continue;
        std::string type_path = "/sys/class/infiniband/" + hca_name + "/ports/" +
                                std::to_string(port_num) + "/gid_attrs/types/" + std::to_string(idx);
        std::ifstream tf(type_path);
        std::string gtype;
        if (tf) std::getline(tf, gtype);
        bool is_roce_v2 = (gtype.find("RoCE v2") != std::string::npos);

        bool is_v4_mapped = is_ipv4_mapped_gid(g.raw);
        if (is_roce_v2 && is_v4_mapped) {
            out_gid = g;
            return idx;
        }
        if (is_roce_v2 && fallback_v2 < 0) {
            fallback_v2 = idx;
            fallback_gid = g;
        }
    }
    if (fallback_v2 >= 0) {
        out_gid = fallback_gid;
        return fallback_v2;
    }
    return -1;
}

struct RdmaRail {
    std::string hca_name;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    int gid_idx = -1;
    uint16_t local_lid = 0;
    ibv_mtu active_mtu = IBV_MTU_1024;
    ibv_gid local_gid{};
};

struct PeerRailQp {
    ibv_qp* qp = nullptr;
    ibv_cq* send_cq = nullptr;
    ibv_cq* recv_cq = nullptr;
    ibv_mr* send_mr = nullptr;
    ibv_mr* recv_mr = nullptr;
    ibv_mr* shared_lo_send_mr = nullptr;  // 3-node triangle: q_lo.send_buf registered on q_hi.qp->pd for zero-memcpy TX
    uint8_t* send_buf = nullptr;
    uint8_t* recv_buf = nullptr;  // 2 * RDMA_STAGE_BYTES ping-pong buffer for safe async GPU reduction
    void* recv_dev = nullptr;     // Mapped GPU device pointer to recv_buf (cudaHostGetDevicePointer)
    uint32_t recv_slot = 0;
    bool cuda_pinned = false;
    uint32_t max_inline_data = 0;
    uint32_t remote_rkey = 0;
    uint64_t remote_vaddr = 0;
    cudaEvent_t recv_slot_ev[2] = {nullptr, nullptr};
    bool recv_slot_busy[2] = {false, false};
    cudaEvent_t send_h2d_ev = nullptr;
    bool send_h2d_busy = false;
};

struct PeerConn {
    int ctrl_fd = -1;
    int n_rails = 0;
    PeerRailQp rails[MAX_PEER_RAILS];
};

// Native Dual-Rail ConnectX-7 RoCE v2 RC-QP Communicator supporting N=2 & N=3 DGX Spark clusters:
//   - Payloads < 64 KiB (Decode): single-rail ultra-low-latency path (~5.4 us!)
//   - Payloads >= 64 KiB (Prefill / Verify): simultaneous 50/50 Dual-Rail striping across both CX7 NICs!
class RdmaCommunicator final : public Communicator {
public:
    explicit RdmaCommunicator(const TopologyConfig& topo)
        : rank_(topo.rank), world_size_(topo.world_size), peers_(topo.world_size > 0 ? topo.world_size : 0) {
        if (world_size_ <= 0 || rank_ < 0 || rank_ >= world_size_) {
            throw std::runtime_error("Invalid RDMA rank/world_size");
        }
        if (static_cast<int>(topo.peer_addrs.size()) != world_size_) {
            throw std::runtime_error("RDMA peer_addrs count must match world_size");
        }

        try {
            int num_devs = 0;
            ibv_device** dev_list = ibv_get_device_list(&num_devs);
            if (!dev_list || num_devs == 0) {
                throw std::runtime_error("No libibverbs RDMA devices found");
            }

            // Collect requested HCAs (or all PORT_ACTIVE ConnectX-7 RoCE v2 HCAs up to MAX_RDMA_RAILS)
            auto try_add_dev = [&](ibv_device* dev) {
                if (static_cast<int>(rails_.size()) >= MAX_RDMA_RAILS) return;
                std::string dname = ibv_get_device_name(dev);
                for (const auto& existing : rails_) {
                    if (existing.hca_name == dname) return;
                }
                ibv_context* ctx = ibv_open_device(dev);
                if (!ctx) return;
                ibv_port_attr pattr{};
                if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
                    ibv_close_device(ctx);
                    return;
                }
                ibv_gid gid{};
                int gidx = select_roce_v2_gid(ctx, dname, 1, pattr.gid_tbl_len, gid);
                if (gidx < 0) {
                    ibv_close_device(ctx);
                    return;
                }
                ibv_pd* pd = ibv_alloc_pd(ctx);
                if (!pd) {
                    ibv_close_device(ctx);
                    return;
                }
                RdmaRail rail;
                rail.hca_name = dname;
                rail.ctx = ctx;
                rail.pd = pd;
                rail.gid_idx = gidx;
                rail.local_lid = pattr.lid;
                rail.active_mtu = pattr.active_mtu;
                rail.local_gid = gid;
                rails_.push_back(rail);
            };

            if (!topo.rdma_devs.empty()) {
                for (const auto& req : topo.rdma_devs) {
                    for (int i = 0; i < num_devs; ++i) {
                        if (req == ibv_get_device_name(dev_list[i])) {
                            try_add_dev(dev_list[i]);
                        }
                    }
                }
            }
            if (rails_.empty()) {
                for (int i = 0; i < num_devs; ++i) {
                    try_add_dev(dev_list[i]);
                }
            }
            ibv_free_device_list(dev_list);

            if (rails_.empty()) {
                throw std::runtime_error("No PORT_ACTIVE ConnectX-7 RoCE v2 HCA found");
            }

            // Bootstrap TCP mesh to exchange multi-rail RC-QP handshake metadata
            bootstrap_tcp_mesh(topo);

            // Setup 1 or 2 subnet-matched rails per peer (handles both 2x dual-rail & 3x switchless triangle)
            for (int p = 0; p < world_size_; ++p) {
                if (p == rank_) continue;
                setup_peer_rails(p);
            }

            // On 3-node switchless triangle (world_size == 3), cross-register q_lo.send_buf onto q_hi.qp->pd
            // so both peers' ConnectX-7 HCAs DMA-read the single GPU->pinned D2H staging buffer with zero host memcpy.
            if (world_size_ == 3) {
                const int p_lo = (rank_ == 0) ? 1 : 0;
                const int p_hi = (rank_ == 2) ? 1 : 2;
                const int n_sh = std::min(peers_[p_lo].n_rails, peers_[p_hi].n_rails);
                for (int r = 0; r < n_sh; ++r) {
                    PeerRailQp& q_lo = peers_[p_lo].rails[r];
                    PeerRailQp& q_hi = peers_[p_hi].rails[r];
                    if (q_lo.send_buf && q_hi.qp && q_hi.qp->pd) {
                        q_hi.shared_lo_send_mr = ibv_reg_mr(
                            q_hi.qp->pd, q_lo.send_buf, RDMA_STAGE_BYTES, IBV_ACCESS_LOCAL_WRITE);
                    }
                }
            }

            std::string names;
            for (size_t i = 0; i < rails_.size(); ++i) {
                if (i > 0) names += "+";
                names += rails_[i].hca_name;
            }
            backend_label_ = "roce-v2-rdma:" + names;
            std::cout << "[spark-comm] RoCE v2 RDMA ready on " << names
                      << " (rails=" << rails_.size() << ", rank=" << rank_ << "/" << world_size_ << ")\n";
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~RdmaCommunicator() override {
        cleanup();
    }

    void cleanup() noexcept {
        // Pre-pass: destroy all QPs/CQs and deregister cross-PD shared_lo_send_mr BEFORE any peer frees send_buf.
        for (auto& pc : peers_) {
            for (int r = 0; r < MAX_PEER_RAILS; ++r) {
                auto& pq = pc.rails[r];
                if (pq.qp) { ibv_destroy_qp(pq.qp); pq.qp = nullptr; }
                if (pq.send_cq) { ibv_destroy_cq(pq.send_cq); pq.send_cq = nullptr; }
                if (pq.recv_cq) { ibv_destroy_cq(pq.recv_cq); pq.recv_cq = nullptr; }
                if (pq.shared_lo_send_mr) { ibv_dereg_mr(pq.shared_lo_send_mr); pq.shared_lo_send_mr = nullptr; }
            }
        }
        for (auto& pc : peers_) {
            for (int r = 0; r < MAX_PEER_RAILS; ++r) {
                auto& pq = pc.rails[r];
                if (pq.recv_slot_ev[0]) { cudaEventDestroy(pq.recv_slot_ev[0]); pq.recv_slot_ev[0] = nullptr; }
                if (pq.recv_slot_ev[1]) { cudaEventDestroy(pq.recv_slot_ev[1]); pq.recv_slot_ev[1] = nullptr; }
                if (pq.send_h2d_ev) { cudaEventDestroy(pq.send_h2d_ev); pq.send_h2d_ev = nullptr; }
                if (pq.send_mr) { ibv_dereg_mr(pq.send_mr); pq.send_mr = nullptr; }
                if (pq.recv_mr) { ibv_dereg_mr(pq.recv_mr); pq.recv_mr = nullptr; }
                if (pq.cuda_pinned) {
                    if (pq.send_buf) cudaHostUnregister(pq.send_buf);
                    if (pq.recv_buf) cudaHostUnregister(pq.recv_buf);
                    cudaGetLastError();
                    pq.cuda_pinned = false;
                }
                if (pq.send_buf) { std::free(pq.send_buf); pq.send_buf = nullptr; }
                if (pq.recv_buf) { std::free(pq.recv_buf); pq.recv_buf = nullptr; }
            }
            pc.n_rails = 0;
            if (pc.ctrl_fd >= 0) { ::close(pc.ctrl_fd); pc.ctrl_fd = -1; }
        }
        for (auto& rl : rails_) {
            if (rl.pd) { ibv_dealloc_pd(rl.pd); rl.pd = nullptr; }
            if (rl.ctx) { ibv_close_device(rl.ctx); rl.ctx = nullptr; }
        }
        rails_.clear();
    }

    int rank() const override { return rank_; }
    int world_size() const override { return world_size_; }
    std::string backend_name() const override { return backend_label_; }

    static void ensure_slot_idle(PeerRailQp& pq, uint32_t slot) {
        if (pq.recv_slot_busy[slot]) {
            SPARK_CUDA_CHECK(cudaEventSynchronize(pq.recv_slot_ev[slot]));
            pq.recv_slot_busy[slot] = false;
        }
    }
    static void mark_slot_busy(PeerRailQp& pq, uint32_t slot, cudaStream_t stream) {
        if (!pq.recv_slot_ev[slot]) {
            SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&pq.recv_slot_ev[slot], cudaEventDisableTiming));
        }
        SPARK_CUDA_CHECK(cudaEventRecord(pq.recv_slot_ev[slot], stream));
        pq.recv_slot_busy[slot] = true;
    }
    static void ensure_send_idle(PeerRailQp& pq) {
        if (pq.send_h2d_busy) {
            SPARK_CUDA_CHECK(cudaEventSynchronize(pq.send_h2d_ev));
            pq.send_h2d_busy = false;
        }
    }
    static void mark_send_busy(PeerRailQp& pq, cudaStream_t stream) {
        if (!pq.send_h2d_ev) {
            SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&pq.send_h2d_ev, cudaEventDisableTiming));
        }
        SPARK_CUDA_CHECK(cudaEventRecord(pq.send_h2d_ev, stream));
        pq.send_h2d_busy = true;
    }

    void rdma_exchange(int peer, const void* send_src, void* recv_dst, size_t bytes) {
        PeerConn& pc = peers_[peer];
        // Dual-rail concurrent striping for large payloads (>= 32 KiB) when 2 CX7 rails are active!
        if (pc.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
            size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
            size_t b1 = bytes - b0;
            if (b0 > RDMA_STAGE_BYTES || b1 > RDMA_STAGE_BYTES) {
                throw std::runtime_error("RDMA dual-rail slice exceeds persistent MR size");
            }
            PeerRailQp& q0 = pc.rails[0];
            PeerRailQp& q1 = pc.rails[1];
            ensure_send_idle(q0);
            ensure_send_idle(q1);
            ensure_slot_idle(q0, q0.recv_slot);
            ensure_slot_idle(q0, q0.recv_slot ^ 1u);
            ensure_slot_idle(q1, q1.recv_slot);
            ensure_slot_idle(q1, q1.recv_slot ^ 1u);
            const uint8_t* src_b = static_cast<const uint8_t*>(send_src);
            uint8_t* dst_b = static_cast<uint8_t*>(recv_dst);

            std::memcpy(q0.send_buf, src_b, b0);
            std::memcpy(q1.send_buf, src_b + b0, b1);

            auto post_rail = [&](PeerRailQp& pq, int r_idx, size_t len) {
                ibv_recv_wr rwr{};
                ibv_recv_wr* bad_rwr = nullptr;
                rwr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2 + 1;
                if (ibv_post_recv(pq.qp, &rwr, &bad_rwr) != 0) {
                    throw std::runtime_error("Dual-rail ibv_post_recv failed");
                }
                ibv_sge sge{};
                sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
                sge.length = static_cast<uint32_t>(len);
                sge.lkey = pq.send_mr->lkey;

                ibv_send_wr swr{};
                ibv_send_wr* bad_swr = nullptr;
                swr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2;
                swr.sg_list = &sge;
                swr.num_sge = 1;
                swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                swr.send_flags = IBV_SEND_SIGNALED;
                swr.imm_data = htonl(static_cast<uint32_t>(len));
                swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
                swr.wr.rdma.rkey = pq.remote_rkey;
                if (ibv_post_send(pq.qp, &swr, &bad_swr) != 0) {
                    throw std::runtime_error("Dual-rail ibv_post_send failed");
                }
            };

            // Issue both CX7 rails simultaneously!
            post_rail(q0, 0, b0);
            post_rail(q1, 1, b1);

            bool s0 = false, r0 = false, s1 = false, r1 = false;
            auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            auto poll_one = [peer](ibv_cq* cq, bool& flag, bool is_recv, size_t expected_len, const char* tag) {
                if (flag) return;
                ibv_wc wc{};
                int n = ibv_poll_cq(cq, 1, &wc);
                if (n < 0) throw std::runtime_error(std::string("ibv_poll_cq error: ") + tag);
                if (n == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error(std::string("RDMA WC error (") + tag + "): " +
                                                 ibv_wc_status_str(wc.status));
                    }
                    if (is_recv) {
                        uint32_t peer_bytes = ntohl(wc.imm_data);
                        if (peer_bytes != static_cast<uint32_t>(expected_len)) {
                            throw std::runtime_error("Dual-rail RDMA size mismatch with peer " + std::to_string(peer) +
                                                     " (" + tag + "): expected " + std::to_string(expected_len) +
                                                     "B, got " + std::to_string(peer_bytes) + "B");
                        }
                    }
                    flag = true;
                }
            };
            while (!s0 || !r0 || !s1 || !r1) {
                poll_one(q0.send_cq, s0, false, b0, "r0-send");
                poll_one(q0.recv_cq, r0, true,  b0, "r0-recv");
                poll_one(q1.send_cq, s1, false, b1, "r1-send");
                poll_one(q1.recv_cq, r1, true,  b1, "r1-recv");
                if ((!s0 || !r0 || !s1 || !r1) && std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("Dual-rail RDMA exchange timeout with peer " + std::to_string(peer));
                }
            }
            std::memcpy(dst_b, q0.recv_buf + static_cast<size_t>(q0.recv_slot) * RDMA_STAGE_BYTES, b0);
            std::memcpy(dst_b + b0, q1.recv_buf + static_cast<size_t>(q1.recv_slot) * RDMA_STAGE_BYTES, b1);
            q0.recv_slot ^= 1u;
            q1.recv_slot ^= 1u;
            return;
        }

        // Single-rail ultra-low-latency path (< 64 KiB Decode AllReduce)
        if (bytes > RDMA_STAGE_BYTES) {
            throw std::runtime_error("RDMA message exceeds persistent MR size");
        }
        PeerRailQp& pq = pc.rails[0];
        ensure_send_idle(pq);
        ensure_slot_idle(pq, pq.recv_slot);
        ensure_slot_idle(pq, pq.recv_slot ^ 1u);
        std::memcpy(pq.send_buf, send_src, bytes);

        ibv_recv_wr rwr{};
        ibv_recv_wr* bad_rwr = nullptr;
        rwr.wr_id = static_cast<uint64_t>(peer) * 2 + 1;
        if (ibv_post_recv(pq.qp, &rwr, &bad_rwr) != 0) {
            throw std::runtime_error("ibv_post_recv failed");
        }

        ibv_sge sge{};
        sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = pq.send_mr->lkey;

        ibv_send_wr swr{};
        ibv_send_wr* bad_swr = nullptr;
        swr.wr_id = static_cast<uint64_t>(peer) * 2;
        swr.sg_list = &sge;
        swr.num_sge = 1;
        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        swr.send_flags = IBV_SEND_SIGNALED | (bytes <= pq.max_inline_data ? IBV_SEND_INLINE : 0);
        swr.imm_data = htonl(static_cast<uint32_t>(bytes));
        const size_t slot_off = static_cast<size_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
        swr.wr.rdma.remote_addr = pq.remote_vaddr + slot_off;
        swr.wr.rdma.rkey = pq.remote_rkey;
        if (ibv_post_send(pq.qp, &swr, &bad_swr) != 0) {
            throw std::runtime_error("ibv_post_send failed");
        }

        bool got_send = false, got_recv = false;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        uint32_t spins = 0;
        while (!got_send || !got_recv) {
            ibv_wc wc{};
            if (!got_send) {
                int ns = ibv_poll_cq(pq.send_cq, 1, &wc);
                if (ns < 0) throw std::runtime_error("ibv_poll_cq(send) error");
                if (ns == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error("RDMA send WC error: " + std::string(ibv_wc_status_str(wc.status)));
                    }
                    got_send = true;
                }
            }
            if (!got_recv) {
                int nr = ibv_poll_cq(pq.recv_cq, 1, &wc);
                if (nr < 0) throw std::runtime_error("ibv_poll_cq(recv) error");
                if (nr == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error("RDMA recv WC error: " + std::string(ibv_wc_status_str(wc.status)));
                    }
                    uint32_t peer_bytes = ntohl(wc.imm_data);
                    if (peer_bytes != static_cast<uint32_t>(bytes)) {
                        throw std::runtime_error("RDMA collective size mismatch with peer " + std::to_string(peer) +
                                                 ": expected " + std::to_string(bytes) +
                                                 "B, got " + std::to_string(peer_bytes) + "B");
                    }
                    got_recv = true;
                }
            }
            if ((!got_send || !got_recv) && ((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("RDMA exchange timeout with peer " + std::to_string(peer));
            }
        }
        std::memcpy(recv_dst, pq.recv_buf + slot_off, bytes);
        pq.recv_slot ^= 1u;
    }

    void all_reduce_sum_f32_host(float* buf, size_t count) override {
        if (count == 0) return;
        const size_t max_elems = RDMA_STAGE_BYTES / sizeof(float);
        if (count > max_elems) {
            for (size_t off = 0; off < count; off += max_elems) {
                all_reduce_sum_f32_host(buf + off, std::min(max_elems, count - off));
            }
            return;
        }
        const size_t bytes = count * sizeof(float);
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

    size_t rdma_exchange_inplace(PeerRailQp& pq, int peer, size_t bytes) {
        ensure_slot_idle(pq, pq.recv_slot);
        ensure_slot_idle(pq, pq.recv_slot ^ 1u);
        const size_t slot_off = static_cast<size_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
        ibv_recv_wr rwr{};
        ibv_recv_wr* bad_rwr = nullptr;
        rwr.wr_id = static_cast<uint64_t>(peer) * 2 + 1;
        if (ibv_post_recv(pq.qp, &rwr, &bad_rwr) != 0) {
            throw std::runtime_error("ibv_post_recv failed");
        }
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = pq.send_mr->lkey;

        ibv_send_wr swr{};
        ibv_send_wr* bad_swr = nullptr;
        swr.wr_id = static_cast<uint64_t>(peer) * 2;
        swr.sg_list = &sge;
        swr.num_sge = 1;
        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        swr.send_flags = IBV_SEND_SIGNALED | (bytes <= pq.max_inline_data ? IBV_SEND_INLINE : 0);
        swr.imm_data = htonl(static_cast<uint32_t>(bytes));
        swr.wr.rdma.remote_addr = pq.remote_vaddr + slot_off;
        swr.wr.rdma.rkey = pq.remote_rkey;
        if (ibv_post_send(pq.qp, &swr, &bad_swr) != 0) {
            throw std::runtime_error("ibv_post_send failed");
        }
        bool got_send = false, got_recv = false;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        uint32_t spins = 0;
        while (!got_send || !got_recv) {
            ibv_wc wc{};
            if (!got_send) {
                int ns = ibv_poll_cq(pq.send_cq, 1, &wc);
                if (ns < 0) throw std::runtime_error("ibv_poll_cq(send) error");
                if (ns == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error("RDMA send WC error: " + std::string(ibv_wc_status_str(wc.status)));
                    }
                    got_send = true;
                }
            }
            if (!got_recv) {
                int nr = ibv_poll_cq(pq.recv_cq, 1, &wc);
                if (nr < 0) throw std::runtime_error("ibv_poll_cq(recv) error");
                if (nr == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error("RDMA recv WC error: " + std::string(ibv_wc_status_str(wc.status)));
                    }
                    uint32_t peer_bytes = ntohl(wc.imm_data);
                    if (peer_bytes != static_cast<uint32_t>(bytes)) {
                        throw std::runtime_error("RDMA collective size mismatch with peer " + std::to_string(peer) +
                                                 ": expected " + std::to_string(bytes) +
                                                 "B, got " + std::to_string(peer_bytes) + "B");
                    }
                    got_recv = true;
                }
            }
            if ((!got_send || !got_recv) && ((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("RDMA exchange timeout with peer " + std::to_string(peer));
            }
        }
        pq.recv_slot ^= 1u;
        return slot_off;
    }

    // Parallel 2-peer exchange for 3-node switchless triangle (both peers in 1 single RTT!).
    // When share_lo_send && q_hi.shared_lo_send_mr != nullptr, q_hi transmits directly from q_lo.send_buf.
    void rdma_exchange_two_peers_inplace(
        int p_lo, PeerRailQp& q_lo,
        int p_hi, PeerRailQp& q_hi,
        size_t bytes,
        uint32_t& out_slot_lo, size_t& out_off_lo,
        uint32_t& out_slot_hi, size_t& out_off_hi,
        bool share_lo_send = false) {
        if (bytes > RDMA_STAGE_BYTES) {
            throw std::runtime_error("3-node RDMA exchange exceeds persistent MR size");
        }
        out_slot_lo = q_lo.recv_slot;
        out_slot_hi = q_hi.recv_slot;
        ensure_slot_idle(q_lo, out_slot_lo);
        ensure_slot_idle(q_lo, out_slot_lo ^ 1u);
        ensure_slot_idle(q_hi, out_slot_hi);
        ensure_slot_idle(q_hi, out_slot_hi ^ 1u);
        out_off_lo = static_cast<size_t>(out_slot_lo) * RDMA_STAGE_BYTES;
        out_off_hi = static_cast<size_t>(out_slot_hi) * RDMA_STAGE_BYTES;

        auto post_one = [&](int peer, PeerRailQp& pq, const uint8_t* tx_buf, uint32_t tx_lkey,
                            uint32_t slot, uint64_t wr_base) {
            ibv_recv_wr rwr{}; ibv_recv_wr* bad_r = nullptr;
            rwr.wr_id = wr_base + 1;
            if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) {
                throw std::runtime_error("3-node ibv_post_recv failed for peer " + std::to_string(peer));
            }
            ibv_sge sge{};
            sge.addr = reinterpret_cast<uintptr_t>(tx_buf);
            sge.length = static_cast<uint32_t>(bytes);
            sge.lkey = tx_lkey;
            ibv_send_wr swr{}; ibv_send_wr* bad_s = nullptr;
            swr.wr_id = wr_base;
            swr.sg_list = &sge;
            swr.num_sge = 1;
            swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            swr.send_flags = IBV_SEND_SIGNALED | ((bytes <= pq.max_inline_data) ? IBV_SEND_INLINE : 0);
            swr.imm_data = htonl(static_cast<uint32_t>(bytes));
            swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(slot) * RDMA_STAGE_BYTES;
            swr.wr.rdma.rkey = pq.remote_rkey;
            if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) {
                throw std::runtime_error("3-node ibv_post_send failed for peer " + std::to_string(peer));
            }
        };
        const bool use_sh = share_lo_send && (q_hi.shared_lo_send_mr != nullptr);
        post_one(p_lo, q_lo, q_lo.send_buf, q_lo.send_mr->lkey,
                 out_slot_lo, static_cast<uint64_t>(p_lo) * 16 + 0);
        post_one(p_hi, q_hi, use_sh ? q_lo.send_buf : q_hi.send_buf,
                 use_sh ? q_hi.shared_lo_send_mr->lkey : q_hi.send_mr->lkey,
                 out_slot_hi, static_cast<uint64_t>(p_hi) * 16 + 0);

        bool slo = false, rlo = false, shi = false, rhi = false;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        auto poll_send = [](ibv_cq* cq, bool& flag) {
            if (flag) return;
            ibv_wc wc{};
            int n = ibv_poll_cq(cq, 1, &wc);
            if (n < 0) throw std::runtime_error("3-node ibv_poll_cq(send) error");
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("3-node RDMA send WC error");
                flag = true;
            }
        };
        auto poll_recv = [&](ibv_cq* cq, bool& flag, int peer) {
            if (flag) return;
            ibv_wc wc{};
            int n = ibv_poll_cq(cq, 1, &wc);
            if (n < 0) throw std::runtime_error("3-node ibv_poll_cq(recv) error");
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("3-node RDMA recv WC error");
                uint32_t peer_bytes = ntohl(wc.imm_data);
                if (peer_bytes != static_cast<uint32_t>(bytes)) {
                    throw std::runtime_error("3-node RDMA size mismatch with peer " + std::to_string(peer));
                }
                flag = true;
            }
        };
        uint32_t spins = 0;
        while (!slo || !rlo || !shi || !rhi) {
            poll_send(q_lo.send_cq, slo);
            poll_recv(q_lo.recv_cq, rlo, p_lo);
            poll_send(q_hi.send_cq, shi);
            poll_recv(q_hi.recv_cq, rhi, p_hi);
            if ((!slo || !rlo || !shi || !rhi) && ((++spins & 4095u) == 0u) &&
                std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("3-node parallel RDMA exchange timeout");
            }
        }
        q_lo.recv_slot ^= 1u;
        q_hi.recv_slot ^= 1u;
    }

    // 4-rail simultaneous dual-striped exchange for 3-node switchless triangle (both peers x 2 CX7 rails = 800GbE!).
    void rdma_exchange_two_peers_dual_rail_inplace(
        int p_lo, PeerConn& pc_lo,
        int p_hi, PeerConn& pc_hi,
        size_t b0, size_t b1,
        uint32_t& s_lo0, size_t& o_lo0, uint32_t& s_lo1, size_t& o_lo1,
        uint32_t& s_hi0, size_t& o_hi0, uint32_t& s_hi1, size_t& o_hi1,
        bool share_lo_send = false) {
        PeerRailQp& lo0 = pc_lo.rails[0]; PeerRailQp& lo1 = pc_lo.rails[1];
        PeerRailQp& hi0 = pc_hi.rails[0]; PeerRailQp& hi1 = pc_hi.rails[1];
        s_lo0 = lo0.recv_slot; s_lo1 = lo1.recv_slot;
        s_hi0 = hi0.recv_slot; s_hi1 = hi1.recv_slot;
        ensure_slot_idle(lo0, s_lo0); ensure_slot_idle(lo0, s_lo0 ^ 1u);
        ensure_slot_idle(lo1, s_lo1); ensure_slot_idle(lo1, s_lo1 ^ 1u);
        ensure_slot_idle(hi0, s_hi0); ensure_slot_idle(hi0, s_hi0 ^ 1u);
        ensure_slot_idle(hi1, s_hi1); ensure_slot_idle(hi1, s_hi1 ^ 1u);
        o_lo0 = static_cast<size_t>(s_lo0) * RDMA_STAGE_BYTES;
        o_lo1 = static_cast<size_t>(s_lo1) * RDMA_STAGE_BYTES;
        o_hi0 = static_cast<size_t>(s_hi0) * RDMA_STAGE_BYTES;
        o_hi1 = static_cast<size_t>(s_hi1) * RDMA_STAGE_BYTES;

        auto post_one = [](PeerRailQp& pq, const uint8_t* tx_buf, uint32_t tx_lkey,
                           uint32_t slot, size_t len, uint64_t wr_base) {
            ibv_recv_wr rwr{}; ibv_recv_wr* bad_r = nullptr;
            rwr.wr_id = wr_base + 1;
            if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) throw std::runtime_error("4-rail ibv_post_recv failed");
            ibv_sge sge{};
            sge.addr = reinterpret_cast<uintptr_t>(tx_buf);
            sge.length = static_cast<uint32_t>(len);
            sge.lkey = tx_lkey;
            ibv_send_wr swr{}; ibv_send_wr* bad_s = nullptr;
            swr.wr_id = wr_base;
            swr.sg_list = &sge; swr.num_sge = 1;
            swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            swr.send_flags = IBV_SEND_SIGNALED;
            swr.imm_data = htonl(static_cast<uint32_t>(len));
            swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(slot) * RDMA_STAGE_BYTES;
            swr.wr.rdma.rkey = pq.remote_rkey;
            if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) throw std::runtime_error("4-rail ibv_post_send failed");
        };
        const bool use_sh0 = share_lo_send && (hi0.shared_lo_send_mr != nullptr);
        const bool use_sh1 = share_lo_send && (hi1.shared_lo_send_mr != nullptr);
        post_one(lo0, lo0.send_buf, lo0.send_mr->lkey, s_lo0, b0, static_cast<uint64_t>(p_lo) * 16 + 0);
        post_one(lo1, lo1.send_buf, lo1.send_mr->lkey, s_lo1, b1, static_cast<uint64_t>(p_lo) * 16 + 4);
        post_one(hi0, use_sh0 ? lo0.send_buf : hi0.send_buf,
                 use_sh0 ? hi0.shared_lo_send_mr->lkey : hi0.send_mr->lkey,
                 s_hi0, b0, static_cast<uint64_t>(p_hi) * 16 + 0);
        post_one(hi1, use_sh1 ? lo1.send_buf : hi1.send_buf,
                 use_sh1 ? hi1.shared_lo_send_mr->lkey : hi1.send_mr->lkey,
                 s_hi1, b1, static_cast<uint64_t>(p_hi) * 16 + 4);

        bool done[8] = {};
        ibv_cq* cqs[8] = {
            lo0.send_cq, lo0.recv_cq, lo1.send_cq, lo1.recv_cq,
            hi0.send_cq, hi0.recv_cq, hi1.send_cq, hi1.recv_cq
        };
        const size_t expected_recv[8] = {0, b0, 0, b1, 0, b0, 0, b1};
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        uint32_t spins = 0;
        int rem = 8;
        while (rem > 0) {
            for (int k = 0; k < 8; ++k) {
                if (done[k]) continue;
                ibv_wc wc{};
                int n = ibv_poll_cq(cqs[k], 1, &wc);
                if (n < 0) throw std::runtime_error("4-rail ibv_poll_cq error");
                if (n == 1) {
                    if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("4-rail RDMA WC error");
                    if ((k & 1) != 0) {
                        uint32_t peer_bytes = ntohl(wc.imm_data);
                        if (peer_bytes != static_cast<uint32_t>(expected_recv[k])) {
                            throw std::runtime_error("4-rail 3-node RDMA size mismatch: expected " +
                                                     std::to_string(expected_recv[k]) + "B, got " +
                                                     std::to_string(peer_bytes) + "B");
                        }
                    }
                    done[k] = true;
                    --rem;
                }
            }
            if (rem > 0 && ((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("4-rail 3-node RDMA exchange timeout");
            }
        }
        lo0.recv_slot ^= 1u; lo1.recv_slot ^= 1u;
        hi0.recv_slot ^= 1u; hi1.recv_slot ^= 1u;
    }

    void all_reduce_sum_f32(float* buf, size_t count, cudaStream_t stream) override {
        if (count == 0) return;
        const size_t max_elems = RDMA_STAGE_BYTES / sizeof(float);
        if (count > max_elems) {
            for (size_t off = 0; off < count; off += max_elems) {
                all_reduce_sum_f32(buf + off, std::min(max_elems, count - off), stream);
            }
            return;
        }
        const size_t bytes = count * sizeof(float);
        // Fast zero-bounce pinned-MR path for 2-Spark Decode & Verify (eliminates 2 CPU memcpys + pageable bounce!)
        if (world_size_ == 2 && bytes <= RDMA_STAGE_BYTES) {
            int peer = 1 - rank_;
            PeerConn& pc = peers_[peer];
            if (pc.n_rails >= 2 && bytes >= dual_rail_threshold_bytes()) {
                size_t b0 = (bytes / 2) & ~static_cast<size_t>(63);
                size_t b1 = bytes - b0;
                PeerRailQp& q0 = pc.rails[0];
                PeerRailQp& q1 = pc.rails[1];
                ensure_send_idle(q0);
                ensure_send_idle(q1);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(q0.send_buf, buf, b0, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(q1.send_buf, reinterpret_cast<const uint8_t*>(buf) + b0, b1, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                ensure_slot_idle(q0, q0.recv_slot);
                ensure_slot_idle(q0, q0.recv_slot ^ 1u);
                ensure_slot_idle(q1, q1.recv_slot);
                ensure_slot_idle(q1, q1.recv_slot ^ 1u);

                auto post_rail = [&](PeerRailQp& pq, int r_idx, size_t len) {
                    ibv_recv_wr rwr{}; ibv_recv_wr* bad_r = nullptr;
                    rwr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2 + 1;
                    if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) throw std::runtime_error("Dual-rail ibv_post_recv failed");
                    ibv_sge sge{};
                    sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
                    sge.length = static_cast<uint32_t>(len);
                    sge.lkey = pq.send_mr->lkey;
                    ibv_send_wr swr{}; ibv_send_wr* bad_s = nullptr;
                    swr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2;
                    swr.sg_list = &sge; swr.num_sge = 1;
                    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                    swr.send_flags = IBV_SEND_SIGNALED;
                    swr.imm_data = htonl(static_cast<uint32_t>(len));
                    swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
                    swr.wr.rdma.rkey = pq.remote_rkey;
                    if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) throw std::runtime_error("Dual-rail ibv_post_send failed");
                };
                post_rail(q0, 0, b0);
                post_rail(q1, 1, b1);

                bool s0 = false, r0 = false, s1 = false, r1 = false;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                auto poll_one = [](ibv_cq* cq, bool& flag, bool is_recv, size_t expected_len) {
                    if (flag) return;
                    ibv_wc wc{};
                    int n = ibv_poll_cq(cq, 1, &wc);
                    if (n < 0) throw std::runtime_error("ibv_poll_cq error");
                    if (n == 1) {
                        if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("RDMA WC error");
                        if (is_recv) {
                            uint32_t peer_bytes = ntohl(wc.imm_data);
                            if (peer_bytes != static_cast<uint32_t>(expected_len)) {
                                throw std::runtime_error("Dual-rail FP32 RDMA size mismatch: expected " +
                                                         std::to_string(expected_len) + "B, got " +
                                                         std::to_string(peer_bytes) + "B");
                            }
                        }
                        flag = true;
                    }
                };
                uint32_t spins = 0;
                while (!s0 || !r0 || !s1 || !r1) {
                    poll_one(q0.send_cq, s0, false, b0); poll_one(q0.recv_cq, r0, true, b0);
                    poll_one(q1.send_cq, s1, false, b1); poll_one(q1.recv_cq, r1, true, b1);
                    if ((!s0 || !r0 || !s1 || !r1) && ((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > deadline) {
                        throw std::runtime_error("Dual-rail RDMA timeout");
                    }
                }
                const uint32_t used0 = q0.recv_slot;
                const uint32_t used1 = q1.recv_slot;
                const size_t off0 = static_cast<size_t>(used0) * RDMA_STAGE_BYTES;
                const size_t off1 = static_cast<size_t>(used1) * RDMA_STAGE_BYTES;
                q0.recv_slot ^= 1u;
                q1.recv_slot ^= 1u;
                const size_t c0 = b0 / sizeof(float);
                const size_t c1 = b1 / sizeof(float);
                if (q0.recv_dev && q1.recv_dev) {
                    kernels::launch_add_f32_inplace(
                        buf, reinterpret_cast<const float*>(static_cast<const uint8_t*>(q0.recv_dev) + off0), c0, stream);
                    kernels::launch_add_f32_inplace(
                        buf + c0, reinterpret_cast<const float*>(static_cast<const uint8_t*>(q1.recv_dev) + off1), c1, stream);
                    mark_slot_busy(q0, used0, stream);
                    mark_slot_busy(q1, used1, stream);
                } else {
                    float* __restrict__ d0 = reinterpret_cast<float*>(q0.send_buf);
                    const float* __restrict__ p0 = reinterpret_cast<const float*>(q0.recv_buf + off0);
                    for (size_t i = 0; i < c0; ++i) d0[i] += p0[i];
                    float* __restrict__ d1 = reinterpret_cast<float*>(q1.send_buf);
                    const float* __restrict__ p1 = reinterpret_cast<const float*>(q1.recv_buf + off1);
                    for (size_t i = 0; i < c1; ++i) d1[i] += p1[i];
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q0.send_buf, b0, cudaMemcpyHostToDevice, stream));
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, q1.send_buf, b1, cudaMemcpyHostToDevice, stream));
                    mark_send_busy(q0, stream);
                    mark_send_busy(q1, stream);
                }
                return;
            }
            PeerRailQp& pq = pc.rails[0];
            ensure_send_idle(pq);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pq.send_buf, buf, bytes, cudaMemcpyDeviceToHost, stream));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            const uint32_t used_slot = pq.recv_slot;
            const size_t off = rdma_exchange_inplace(pq, peer, bytes);
            if (pq.recv_dev) {
                kernels::launch_add_f32_inplace(
                    buf, reinterpret_cast<const float*>(static_cast<const uint8_t*>(pq.recv_dev) + off), count, stream);
                mark_slot_busy(pq, used_slot, stream);
            } else {
                float* __restrict__ dst = reinterpret_cast<float*>(pq.send_buf);
                const float* __restrict__ src = reinterpret_cast<const float*>(pq.recv_buf + off);
                for (size_t i = 0; i < count; ++i) dst[i] += src[i];
                SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, pq.send_buf, bytes, cudaMemcpyHostToDevice, stream));
                mark_send_busy(pq, stream);
            }
            return;
        }

        // Fast zero-bounce parallel triangle path for 3-Spark Decode, Verify & Prefill (1 RTT + fused GPU add3!)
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
                SPARK_CUDA_CHECK(cudaMemcpyAsync(lo0.send_buf, buf, b0, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(lo1.send_buf, reinterpret_cast<const uint8_t*>(buf) + b0, b1, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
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
                    mark_slot_busy(lo0, s_lo0, stream); mark_slot_busy(lo1, s_lo1, stream);
                    mark_slot_busy(hi0, s_hi0, stream); mark_slot_busy(hi1, s_hi1, stream);
                } else {
                    float* __restrict__ d0 = reinterpret_cast<float*>(lo0.send_buf);
                    const float* __restrict__ a0 = reinterpret_cast<const float*>(lo0.recv_buf + o_lo0);
                    const float* __restrict__ pb0 = reinterpret_cast<const float*>(hi0.recv_buf + o_hi0);
                    for (size_t i = 0; i < c0; ++i) {
                        if (rank_ == 0) d0[i] = (d0[i] + a0[i]) + pb0[i];
                        else if (rank_ == 1) d0[i] = (a0[i] + d0[i]) + pb0[i];
                        else d0[i] = (a0[i] + pb0[i]) + d0[i];
                    }
                    float* __restrict__ d1 = reinterpret_cast<float*>(lo1.send_buf);
                    const float* __restrict__ a1 = reinterpret_cast<const float*>(lo1.recv_buf + o_lo1);
                    const float* __restrict__ pb1 = reinterpret_cast<const float*>(hi1.recv_buf + o_hi1);
                    for (size_t i = 0; i < c1; ++i) {
                        if (rank_ == 0) d1[i] = (d1[i] + a1[i]) + pb1[i];
                        else if (rank_ == 1) d1[i] = (a1[i] + d1[i]) + pb1[i];
                        else d1[i] = (a1[i] + pb1[i]) + d1[i];
                    }
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, lo0.send_buf, b0, cudaMemcpyHostToDevice, stream));
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, lo1.send_buf, b1, cudaMemcpyHostToDevice, stream));
                    mark_send_busy(lo0, stream);
                    mark_send_busy(lo1, stream);
                }
                return;
            }
            PeerRailQp& q_lo = pc_lo.rails[0];
            PeerRailQp& q_hi = pc_hi.rails[0];
            const bool share_lo = (q_hi.shared_lo_send_mr != nullptr);
            ensure_send_idle(q_lo);
            if (!share_lo) ensure_send_idle(q_hi);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(q_lo.send_buf, buf, bytes, cudaMemcpyDeviceToHost, stream));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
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
                mark_slot_busy(q_lo, s_lo, stream);
                mark_slot_busy(q_hi, s_hi, stream);
                return;
            }
            float* __restrict__ d = reinterpret_cast<float*>(q_lo.send_buf);
            const float* __restrict__ a = reinterpret_cast<const float*>(q_lo.recv_buf + o_lo);
            const float* __restrict__ b = reinterpret_cast<const float*>(q_hi.recv_buf + o_hi);
            for (size_t i = 0; i < count; ++i) {
                if (rank_ == 0) d[i] = (d[i] + a[i]) + b[i];
                else if (rank_ == 1) d[i] = (a[i] + d[i]) + b[i];
                else d[i] = (a[i] + b[i]) + d[i];
            }
            SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q_lo.send_buf, bytes, cudaMemcpyHostToDevice, stream));
            mark_send_busy(q_lo, stream);
            return;
        }

        if (stage_local_.size() < count) stage_local_.resize(count);
        if (stage_peer_.size() < count) stage_peer_.resize(count);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(stage_local_.data(), buf, bytes, cudaMemcpyDeviceToHost, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

        // Accumulate in deterministic rank order (0..world_size-1) into a separate buffer so
        // stage_local_ stays immutable across peers (fixes 3-node double-counting bug!).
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

    void all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream) override {
        if (count == 0) return;
        const size_t max_elems = RDMA_STAGE_BYTES / sizeof(uint16_t);
        if (count > max_elems) {
            for (size_t off = 0; off < count; off += max_elems) {
                all_reduce_sum_bf16(buf + off, std::min(max_elems, count - off), stream);
            }
            return;
        }
        const size_t bytes = count * sizeof(uint16_t);
        if (world_size_ == 2 && bytes <= RDMA_STAGE_BYTES) {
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
                ensure_send_idle(q0);
                ensure_send_idle(q1);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(q0.send_buf, buf, b0, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(q1.send_buf, reinterpret_cast<const uint8_t*>(buf) + b0, b1, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                ensure_slot_idle(q0, q0.recv_slot);
                ensure_slot_idle(q0, q0.recv_slot ^ 1u);
                ensure_slot_idle(q1, q1.recv_slot);
                ensure_slot_idle(q1, q1.recv_slot ^ 1u);

                auto post_rail = [&](PeerRailQp& pq, int r_idx, size_t len) {
                    ibv_recv_wr rwr{}; ibv_recv_wr* bad_r = nullptr;
                    rwr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2 + 1;
                    if (ibv_post_recv(pq.qp, &rwr, &bad_r) != 0) throw std::runtime_error("Dual-rail BF16 ibv_post_recv failed");
                    ibv_sge sge{};
                    sge.addr = reinterpret_cast<uintptr_t>(pq.send_buf);
                    sge.length = static_cast<uint32_t>(len);
                    sge.lkey = pq.send_mr->lkey;
                    ibv_send_wr swr{}; ibv_send_wr* bad_s = nullptr;
                    swr.wr_id = static_cast<uint64_t>(peer) * 8 + r_idx * 2;
                    swr.sg_list = &sge; swr.num_sge = 1;
                    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                    swr.send_flags = IBV_SEND_SIGNALED;
                    swr.imm_data = htonl(static_cast<uint32_t>(len));
                    swr.wr.rdma.remote_addr = pq.remote_vaddr + static_cast<uint64_t>(pq.recv_slot) * RDMA_STAGE_BYTES;
                    swr.wr.rdma.rkey = pq.remote_rkey;
                    if (ibv_post_send(pq.qp, &swr, &bad_s) != 0) throw std::runtime_error("Dual-rail BF16 ibv_post_send failed");
                };
                post_rail(q0, 0, b0);
                post_rail(q1, 1, b1);

                bool s0 = false, r0 = false, s1 = false, r1 = false;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                auto poll_one = [](ibv_cq* cq, bool& flag, bool is_recv, size_t expected_len) {
                    if (flag) return;
                    ibv_wc wc{};
                    int n = ibv_poll_cq(cq, 1, &wc);
                    if (n < 0) throw std::runtime_error("ibv_poll_cq error");
                    if (n == 1) {
                        if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("RDMA WC error");
                        if (is_recv) {
                            uint32_t peer_bytes = ntohl(wc.imm_data);
                            if (peer_bytes != static_cast<uint32_t>(expected_len)) {
                                throw std::runtime_error("Dual-rail BF16 RDMA size mismatch: expected " +
                                                         std::to_string(expected_len) + "B, got " +
                                                         std::to_string(peer_bytes) + "B");
                            }
                        }
                        flag = true;
                    }
                };
                uint32_t spins = 0;
                while (!s0 || !r0 || !s1 || !r1) {
                    poll_one(q0.send_cq, s0, false, b0); poll_one(q0.recv_cq, r0, true, b0);
                    poll_one(q1.send_cq, s1, false, b1); poll_one(q1.recv_cq, r1, true, b1);
                    if ((!s0 || !r0 || !s1 || !r1) && ((++spins & 4095u) == 0u) && std::chrono::steady_clock::now() > deadline) {
                        throw std::runtime_error("Dual-rail BF16 RDMA timeout");
                    }
                }
                const uint32_t used0 = q0.recv_slot;
                const uint32_t used1 = q1.recv_slot;
                const size_t off0 = static_cast<size_t>(used0) * RDMA_STAGE_BYTES;
                const size_t off1 = static_cast<size_t>(used1) * RDMA_STAGE_BYTES;
                q0.recv_slot ^= 1u;
                q1.recv_slot ^= 1u;
                const size_t c0 = b0 / sizeof(uint16_t);
                const size_t c1 = b1 / sizeof(uint16_t);
                if (q0.recv_dev && q1.recv_dev) {
                    kernels::launch_add_bf16_inplace(
                        reinterpret_cast<__nv_bfloat16*>(buf),
                        reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(q0.recv_dev) + off0), c0, stream);
                    kernels::launch_add_bf16_inplace(
                        reinterpret_cast<__nv_bfloat16*>(buf) + c0,
                        reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(q1.recv_dev) + off1), c1, stream);
                    mark_slot_busy(q0, used0, stream);
                    mark_slot_busy(q1, used1, stream);
                } else {
                    add_bf16_slice(reinterpret_cast<uint16_t*>(q0.send_buf), reinterpret_cast<const uint16_t*>(q0.recv_buf + off0), c0);
                    add_bf16_slice(reinterpret_cast<uint16_t*>(q1.send_buf), reinterpret_cast<const uint16_t*>(q1.recv_buf + off1), c1);
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, q0.send_buf, b0, cudaMemcpyHostToDevice, stream));
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, q1.send_buf, b1, cudaMemcpyHostToDevice, stream));
                    mark_send_busy(q0, stream);
                    mark_send_busy(q1, stream);
                }
                return;
            }
            PeerRailQp& pq = pc.rails[0];
            ensure_send_idle(pq);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pq.send_buf, buf, bytes, cudaMemcpyDeviceToHost, stream));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            const uint32_t used_slot = pq.recv_slot;
            const size_t off = rdma_exchange_inplace(pq, peer, bytes);
            if (pq.recv_dev) {
                kernels::launch_add_bf16_inplace(
                    reinterpret_cast<__nv_bfloat16*>(buf),
                    reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(pq.recv_dev) + off), count, stream);
                mark_slot_busy(pq, used_slot, stream);
            } else {
                add_bf16_slice(reinterpret_cast<uint16_t*>(pq.send_buf), reinterpret_cast<const uint16_t*>(pq.recv_buf + off), count);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, pq.send_buf, bytes, cudaMemcpyHostToDevice, stream));
                mark_send_busy(pq, stream);
            }
            return;
        }

        // Fast zero-bounce parallel triangle BF16 AllReduce for 3-Spark (1 RTT + deterministic GPU add3!)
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
                SPARK_CUDA_CHECK(cudaMemcpyAsync(lo0.send_buf, buf, b0, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(lo1.send_buf, reinterpret_cast<const uint8_t*>(buf) + b0, b1, cudaMemcpyDeviceToHost, stream));
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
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
                    mark_slot_busy(lo0, s_lo0, stream); mark_slot_busy(lo1, s_lo1, stream);
                    mark_slot_busy(hi0, s_hi0, stream); mark_slot_busy(hi1, s_hi1, stream);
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
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(buf) + b0, lo1.send_buf, b1, cudaMemcpyHostToDevice, stream));
                    mark_send_busy(lo0, stream);
                    mark_send_busy(lo1, stream);
                }
                return;
            }
            PeerRailQp& q_lo = pc_lo.rails[0];
            PeerRailQp& q_hi = pc_hi.rails[0];
            const bool share_lo = (q_hi.shared_lo_send_mr != nullptr);
            ensure_send_idle(q_lo);
            if (!share_lo) ensure_send_idle(q_hi);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(q_lo.send_buf, buf, bytes, cudaMemcpyDeviceToHost, stream));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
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
                mark_slot_busy(q_lo, s_lo, stream);
                mark_slot_busy(q_hi, s_hi, stream);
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

    void all_gather_f32(const float* sendbuf, float* recvbuf, size_t local_count, cudaStream_t stream) override {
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
            SPARK_CUDA_CHECK(cudaMemcpyAsync(local.data(), sendbuf, local_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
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

    void all_gather_bytes_host(const void* sendbuf, void* recvbuf, size_t local_bytes) override {
        if (local_bytes == 0) return;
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

    void broadcast_i32(int32_t* buf, size_t count, int root, cudaStream_t stream) override {
        if (count == 0) return;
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

    void broadcast_ctrl_bytes_host(void* buf, size_t bytes, int root) override {
        if (bytes == 0) return;
        if (root < 0 || root >= world_size_) {
            throw std::runtime_error("Invalid broadcast root rank");
        }
        if (rank_ == root) {
            for (int p = 0; p < world_size_; ++p) {
                if (p == root) continue;
                send_exact(peers_[p].ctrl_fd, buf, bytes);
            }
        } else {
            recv_ctrl_blocking(peers_[root].ctrl_fd, buf, bytes);
        }
    }

    void barrier() override {
        uint32_t tx = 0x5A5A5A5A, rx = 0;
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            rdma_exchange(p, &tx, &rx, sizeof(tx));
        }
    }

private:
    void bootstrap_tcp_mesh(const TopologyConfig& topo) {
        std::string mh;
        int mp = 0;
        parse_hp(topo.peer_addrs[rank_], mh, mp);
        int lfd = -1;
        if (rank_ > 0) {
            lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (lfd < 0) {
                throw std::runtime_error("RDMA bootstrap TCP socket() failed");
            }
            int one = 1;
            setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<uint16_t>(mp));
            a.sin_addr.s_addr = INADDR_ANY;
            if (::bind(lfd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(lfd, 8) != 0) {
                ::close(lfd);
                throw std::runtime_error("RDMA bootstrap TCP bind/listen failed");
            }
        }
        std::thread ath;
        std::exception_ptr accept_err = nullptr;
        struct AcceptCleanupGuard {
            std::thread& t;
            int& listen_fd;
            ~AcceptCleanupGuard() {
                if (listen_fd >= 0) {
                    ::shutdown(listen_fd, SHUT_RDWR);
                    ::close(listen_fd);
                    listen_fd = -1;
                }
                if (t.joinable()) t.join();
            }
        } ath_guard{ath, lfd};
        if (rank_ > 0) {
            ath = std::thread([&]() {
                try {
                    int accepted = 0;
                    while (accepted < rank_) {
                        UniqueFd c(::accept(lfd, nullptr, nullptr));
                        if (c.fd < 0) {
                            if (errno == EINTR) continue;
                            throw std::runtime_error("RDMA bootstrap TCP accept failed");
                        }
                        set_ctrl_sock_opts(c.fd);
                        int32_t pr = -1;
                        try {
                            recv_exact(c.fd, &pr, sizeof(pr));
                        } catch (const std::exception&) {
                            // Ignore stray/empty port-probe connections without aborting bootstrap
                            continue;
                        }
                        if (pr < 0 || pr >= rank_ || peers_[pr].ctrl_fd >= 0) {
                            continue;
                        }
                        peers_[pr].ctrl_fd = c.release();
                        ++accepted;
                    }
                } catch (...) {
                    accept_err = std::current_exception();
                }
            });
        }
        for (int p = rank_ + 1; p < world_size_; ++p) {
            std::string ph;
            int pp = 0;
            parse_hp(topo.peer_addrs[p], ph, pp);
            sockaddr_in a{};
            resolve_ipv4_endpoint(ph, pp, a);
            UniqueFd fd;
            for (int t = 0; t < 1200; ++t) {
                fd.reset(::socket(AF_INET, SOCK_STREAM, 0));
                if (fd.fd < 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    continue;
                }
                if (::connect(fd.fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) break;
                fd.reset();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (fd.fd < 0) throw std::runtime_error("RDMA bootstrap TCP connect failed to " + topo.peer_addrs[p]);
            set_ctrl_sock_opts(fd.fd);
            int32_t mr = rank_;
            send_exact(fd.fd, &mr, sizeof(mr));
            peers_[p].ctrl_fd = fd.release();
        }
        if (ath.joinable()) ath.join();
        if (lfd >= 0) { ::close(lfd); lfd = -1; }
        if (accept_err) std::rethrow_exception(accept_err);
    }

    void setup_peer_rails(int p) {
        PeerConn& pc = peers_[p];
        RailListMsg my_msg{}, peer_msg{};
        const uint32_t my_n = static_cast<uint32_t>(std::min<size_t>(rails_.size(), MAX_RDMA_RAILS));
        my_msg.n_rails = my_n;
        for (uint32_t i = 0; i < my_n; ++i) {
            std::memcpy(my_msg.gids[i], rails_[i].local_gid.raw, 16);
        }
        if (rank_ < p) {
            send_exact(pc.ctrl_fd, &my_msg, sizeof(my_msg));
            recv_exact(pc.ctrl_fd, &peer_msg, sizeof(peer_msg));
        } else {
            recv_exact(pc.ctrl_fd, &peer_msg, sizeof(peer_msg));
            send_exact(pc.ctrl_fd, &my_msg, sizeof(my_msg));
        }
        const uint32_t peer_n = std::min<uint32_t>(peer_msg.n_rails, MAX_RDMA_RAILS);
        if (my_n == 0 || peer_n == 0) {
            throw std::runtime_error("Zero active RDMA rails advertised with peer " + std::to_string(p));
        }

        // Strict 1-to-1 subnet/GID rail pairing negotiated explicitly over ctrl_fd:
        // Lower rank computes 1-to-1 (local_rail, peer_rail) pairs without reuse and sends
        // pair count + (peer_rail, local_rail) indices to higher rank.
        std::vector<int> local_rail_indices;
        if (rank_ < p) {
            struct MatchedPair {
                uint64_t sort_key;
                int lr;
                int rr;
            };
            std::vector<MatchedPair> matched;
            bool used_lr[MAX_RDMA_RAILS] = {};
            bool used_rr[MAX_RDMA_RAILS] = {};

            // Pass 1a: IPv4-mapped RoCE v2 /24 subnet match across distinct hosts (1-to-1 without reuse)
            for (uint32_t lr = 0; lr < my_n; ++lr) {
                if (used_lr[lr] || !is_ipv4_mapped_gid(my_msg.gids[lr])) continue;
                for (uint32_t rr = 0; rr < peer_n; ++rr) {
                    if (used_rr[rr] || !is_ipv4_mapped_gid(peer_msg.gids[rr])) continue;
                    if (my_msg.gids[lr][12] == peer_msg.gids[rr][12] &&
                        my_msg.gids[lr][13] == peer_msg.gids[rr][13] &&
                        my_msg.gids[lr][14] == peer_msg.gids[rr][14] &&
                        my_msg.gids[lr][15] != peer_msg.gids[rr][15]) {
                        uint64_t skey = (static_cast<uint64_t>(my_msg.gids[lr][12]) << 16) |
                                        (static_cast<uint64_t>(my_msg.gids[lr][13]) << 8) |
                                        static_cast<uint64_t>(my_msg.gids[lr][14]);
                        matched.push_back(MatchedPair{skey, static_cast<int>(lr), static_cast<int>(rr)});
                        used_lr[lr] = true;
                        used_rr[rr] = true;
                        break;
                    }
                }
            }
            // Pass 1b: Loopback same-host SoftRoCE/SIW exact IPv4 GID match (1-to-1 without reuse)
            for (uint32_t lr = 0; lr < my_n; ++lr) {
                if (used_lr[lr] || !is_ipv4_mapped_gid(my_msg.gids[lr])) continue;
                for (uint32_t rr = 0; rr < peer_n; ++rr) {
                    if (used_rr[rr] || !is_ipv4_mapped_gid(peer_msg.gids[rr])) continue;
                    if (std::memcmp(my_msg.gids[lr] + 12, peer_msg.gids[rr] + 12, 4) == 0) {
                        uint64_t skey = (static_cast<uint64_t>(my_msg.gids[lr][12]) << 16) |
                                        (static_cast<uint64_t>(my_msg.gids[lr][13]) << 8) |
                                        static_cast<uint64_t>(my_msg.gids[lr][14]);
                        matched.push_back(MatchedPair{skey, static_cast<int>(lr), static_cast<int>(rr)});
                        used_lr[lr] = true;
                        used_rr[rr] = true;
                        break;
                    }
                }
            }
            // Pass 2: Routable non-link-local IPv6 /64 prefix match (1-to-1 without reuse)
            auto is_routable_ipv6 = [](const uint8_t g[16]) -> bool {
                if (!is_nonzero_gid(g) || is_ipv4_mapped_gid(g)) return false;
                if (g[0] == 0xfe && (g[1] & 0xc0) == 0x80) return false;  // fe80::/10 link-local is non-unique across ports
                return true;
            };
            for (uint32_t lr = 0; lr < my_n; ++lr) {
                if (used_lr[lr] || !is_routable_ipv6(my_msg.gids[lr])) continue;
                for (uint32_t rr = 0; rr < peer_n; ++rr) {
                    if (used_rr[rr] || !is_routable_ipv6(peer_msg.gids[rr])) continue;
                    if (std::memcmp(my_msg.gids[lr], peer_msg.gids[rr], 8) == 0) {
                        uint64_t skey = 0;
                        for (int b = 0; b < 8; ++b) skey = (skey << 8) | my_msg.gids[lr][b];
                        matched.push_back(MatchedPair{skey, static_cast<int>(lr), static_cast<int>(rr)});
                        used_lr[lr] = true;
                        used_rr[rr] = true;
                        break;
                    }
                }
            }

            std::sort(matched.begin(), matched.end(), [](const MatchedPair& a, const MatchedPair& b) {
                if (a.sort_key != b.sort_key) return a.sort_key < b.sort_key;
                if (a.lr != b.lr) return a.lr < b.lr;
                return a.rr < b.rr;
            });

            RailPlanMsg plan{};
            if (!matched.empty()) {
                uint32_t n_use = static_cast<uint32_t>(std::min<size_t>(matched.size(), MAX_PEER_RAILS));
                plan.n_pairs = n_use;
                for (uint32_t i = 0; i < n_use; ++i) {
                    plan.pairs[i].peer_rail  = static_cast<uint8_t>(matched[i].rr);
                    plan.pairs[i].local_rail = static_cast<uint8_t>(matched[i].lr);
                    local_rail_indices.push_back(matched[i].lr);
                }
            } else {
                // Non-IPv4 / link-local fallback: on >=3-node clusters NEVER blindly bind 2 unverified ports!
                const int max_fb = (world_size_ >= 3) ? 1 : MAX_PEER_RAILS;
                const int fallback_n = static_cast<int>(
                    std::min<uint32_t>(std::min(my_n, peer_n), static_cast<uint32_t>(max_fb)));
                plan.n_pairs = static_cast<uint32_t>(fallback_n);
                for (int r = 0; r < fallback_n; ++r) {
                    plan.pairs[r].peer_rail  = static_cast<uint8_t>(r);
                    plan.pairs[r].local_rail = static_cast<uint8_t>(r);
                    local_rail_indices.push_back(r);
                }
            }
            send_exact(pc.ctrl_fd, &plan, sizeof(plan));
        } else {
            RailPlanMsg plan{};
            recv_exact(pc.ctrl_fd, &plan, sizeof(plan));
            if (plan.n_pairs == 0 || plan.n_pairs > MAX_PEER_RAILS) {
                throw std::runtime_error("Invalid negotiated RDMA rail pair count from peer " + std::to_string(p));
            }
            bool used_my[MAX_RDMA_RAILS] = {};
            for (uint32_t i = 0; i < plan.n_pairs; ++i) {
                uint8_t my_idx = plan.pairs[i].peer_rail;
                if (my_idx >= my_n || used_my[my_idx]) {
                    throw std::runtime_error("Invalid or duplicate negotiated RDMA rail index from peer " +
                                             std::to_string(p));
                }
                used_my[my_idx] = true;
                local_rail_indices.push_back(static_cast<int>(my_idx));
            }
        }

        pc.n_rails = static_cast<int>(local_rail_indices.size());
        if (pc.n_rails <= 0) throw std::runtime_error("Zero common RDMA rails with peer " + std::to_string(p));

        for (int slot = 0; slot < pc.n_rails; ++slot) {
            setup_one_rail_qp(p, slot, local_rail_indices[slot]);
        }

        uint8_t ready = 1, peer_ready = 0;
        if (rank_ < p) {
            send_exact(pc.ctrl_fd, &ready, 1);
            recv_exact(pc.ctrl_fd, &peer_ready, 1);
        } else {
            recv_exact(pc.ctrl_fd, &peer_ready, 1);
            send_exact(pc.ctrl_fd, &ready, 1);
        }
        if (peer_ready != 1) {
            throw std::runtime_error("RDMA peer ready handshake failed with peer " + std::to_string(p));
        }

        // Hardware-verify every bound rail QP end-to-end before entering collectives!
        for (int slot = 0; slot < pc.n_rails; ++slot) {
            constexpr uint32_t kPingMagic = 0x52444D41u;
            std::memcpy(pc.rails[slot].send_buf, &kPingMagic, sizeof(kPingMagic));
            size_t roff = rdma_exchange_inplace(pc.rails[slot], p, sizeof(kPingMagic));
            uint32_t got_magic = 0;
            std::memcpy(&got_magic, pc.rails[slot].recv_buf + roff, sizeof(got_magic));
            if (got_magic != kPingMagic) {
                throw std::runtime_error("RDMA rail verification ping corrupted with peer " + std::to_string(p));
            }
        }
    }

    void setup_one_rail_qp(int p, int qp_slot, int local_rail_idx) {
        RdmaRail& rl = rails_[local_rail_idx];
        PeerConn& pc = peers_[p];
        PeerRailQp& pq = pc.rails[qp_slot];

        void *sb = nullptr, *rb = nullptr;
        if (posix_memalign(&sb, 4096, RDMA_STAGE_BYTES) != 0) {
            throw std::runtime_error("posix_memalign failed for RDMA send stage buffer");
        }
        if (posix_memalign(&rb, 4096, 2 * RDMA_STAGE_BYTES) != 0) {
            std::free(sb);
            throw std::runtime_error("posix_memalign failed for RDMA recv stage buffer");
        }
        pq.send_buf = static_cast<uint8_t*>(sb);
        pq.recv_buf = static_cast<uint8_t*>(rb);
        pq.recv_dev = nullptr;
        pq.recv_slot = 0;
        std::memset(pq.send_buf, 0, RDMA_STAGE_BYTES);
        std::memset(pq.recv_buf, 0, 2 * RDMA_STAGE_BYTES);
        pq.send_mr = ibv_reg_mr(rl.pd, pq.send_buf, RDMA_STAGE_BYTES,
                                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        pq.recv_mr = ibv_reg_mr(rl.pd, pq.recv_buf, 2 * RDMA_STAGE_BYTES,
                                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!pq.send_mr || !pq.recv_mr) throw std::runtime_error("ibv_reg_mr failed on rail " + rl.hca_name);
        // Pin RDMA MRs in CUDA so GPU <-> CX7 MR uses direct DMA with zero bounce copies!
        // Ignore gracefully when running host-only RDMA benchmarks without a CUDA context.
        if (cudaHostRegister(pq.send_buf, RDMA_STAGE_BYTES, cudaHostRegisterMapped) == cudaSuccess) {
            if (cudaHostRegister(pq.recv_buf, 2 * RDMA_STAGE_BYTES, cudaHostRegisterMapped) == cudaSuccess) {
                pq.cuda_pinned = true;
                if (cudaHostGetDevicePointer(&pq.recv_dev, pq.recv_buf, 0) != cudaSuccess) {
                    pq.recv_dev = nullptr;
                    cudaGetLastError();
                }
            } else {
                cudaHostUnregister(pq.send_buf);
                cudaGetLastError();
            }
        } else {
            cudaGetLastError();
        }

        pq.send_cq = ibv_create_cq(rl.ctx, 64, nullptr, nullptr, 0);
        pq.recv_cq = ibv_create_cq(rl.ctx, 64, nullptr, nullptr, 0);
        if (!pq.send_cq || !pq.recv_cq) throw std::runtime_error("ibv_create_cq failed");

        ibv_qp_init_attr qia{};
        qia.send_cq = pq.send_cq;
        qia.recv_cq = pq.recv_cq;
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = 32;
        qia.cap.max_recv_wr = 32;
        qia.cap.max_send_sge = 1;
        qia.cap.max_recv_sge = 1;
        qia.cap.max_inline_data = 256;
        pq.qp = ibv_create_qp(rl.pd, &qia);
        if (!pq.qp) {
            qia.cap.max_inline_data = 0;
            pq.qp = ibv_create_qp(rl.pd, &qia);
        }
        if (!pq.qp) throw std::runtime_error("ibv_create_qp failed");
        pq.max_inline_data = std::min<uint32_t>(qia.cap.max_inline_data, 256u);

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        attr.pkey_index = 0;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if (ibv_modify_qp(pq.qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            throw std::runtime_error("QP -> INIT failed");
        }

        // Pre-post 16 receive WRs in INIT BEFORE transitioning QP -> RTR -> RTS so remote peer can never hit RNR!
        for (int k = 0; k < 16; ++k) {
            ibv_recv_wr rwr{};
            ibv_recv_wr* bad_rwr = nullptr;
            rwr.wr_id = static_cast<uint64_t>(p) * 8 + qp_slot * 2 + 1;
            if (ibv_post_recv(pq.qp, &rwr, &bad_rwr) != 0) {
                throw std::runtime_error("Pre-post ibv_post_recv in INIT failed");
            }
        }

        RdmaHandshake local_hs{}, remote_hs{};
        local_hs.qpn = pq.qp->qp_num;
        local_hs.psn = static_cast<uint32_t>(1000 + rank_ * 31 + p * 7 + qp_slot);
        local_hs.lid = rl.local_lid;
        local_hs.gid_index = static_cast<uint16_t>(rl.gid_idx);
        std::memcpy(local_hs.gid, rl.local_gid.raw, 16);
        local_hs.rkey = pq.recv_mr->rkey;
        local_hs.recv_vaddr = reinterpret_cast<uint64_t>(pq.recv_buf);
        local_hs.active_mtu = static_cast<uint32_t>(rl.active_mtu);

        if (rank_ < p) {
            send_exact(pc.ctrl_fd, &local_hs, sizeof(local_hs));
            recv_exact(pc.ctrl_fd, &remote_hs, sizeof(remote_hs));
        } else {
            recv_exact(pc.ctrl_fd, &remote_hs, sizeof(remote_hs));
            send_exact(pc.ctrl_fd, &local_hs, sizeof(local_hs));
        }

        pq.remote_rkey = remote_hs.rkey;
        pq.remote_vaddr = remote_hs.recv_vaddr;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<ibv_mtu>(std::min<uint32_t>(
            static_cast<uint32_t>(rl.active_mtu),
            std::max<uint32_t>(static_cast<uint32_t>(IBV_MTU_256), remote_hs.active_mtu)));
        attr.dest_qp_num = remote_hs.qpn;
        attr.rq_psn = remote_hs.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.dlid = remote_hs.lid;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(rl.gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        std::memcpy(attr.ah_attr.grh.dgid.raw, remote_hs.gid, 16);
        if (ibv_modify_qp(pq.qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            throw std::runtime_error("QP -> RTR failed on rail " + rl.hca_name);
        }

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_hs.psn;
        attr.max_rd_atomic = 1;
        if (ibv_modify_qp(pq.qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            throw std::runtime_error("QP -> RTS failed on rail " + rl.hca_name);
        }
    }

    int rank_ = 0;
    int world_size_ = 1;
    std::string backend_label_;
    std::vector<RdmaRail> rails_;
    std::vector<PeerConn> peers_;
    std::vector<float> stage_local_;
    std::vector<float> stage_peer_;
};

}  // namespace

std::unique_ptr<Communicator> create_rdma_communicator(const TopologyConfig& topo) {
    return std::make_unique<RdmaCommunicator>(topo);
}
#else
std::unique_ptr<Communicator> create_rdma_communicator(const TopologyConfig&) {
    throw std::runtime_error("Engine built without libibverbs support");
}
#endif

}  // namespace spark
