#include "rdma_internal.hpp"

#ifdef SPARK_HAS_IBVERBS
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#endif

namespace spark {

#ifdef SPARK_HAS_IBVERBS
namespace rdma_internal {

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

        if (is_roce_v2 && is_ipv4_mapped_gid(g.raw)) {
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

namespace {

int connect_ctrl_peer(const std::string& addr_str, int my_rank) {
    std::string ph;
    int pp = 0;
    parse_hp(addr_str, ph, pp);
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
    if (fd.fd < 0) throw std::runtime_error("RDMA bootstrap TCP connect failed to " + addr_str);
    set_ctrl_sock_opts(fd.fd);
    int32_t mr = my_rank;
    send_exact(fd.fd, &mr, sizeof(mr));
    return fd.release();
}

void compute_matched_rail_plan(int world_size,
                               uint32_t my_n,
                               uint32_t peer_n,
                               const RailListMsg& my_msg,
                               const RailListMsg& peer_msg,
                               RailPlanMsg& plan,
                               std::vector<int>& local_rail_indices) {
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
        if (g[0] == 0xfe && (g[1] & 0xc0) == 0x80) return false;  // fe80::/10 link-local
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
        const int max_fb = (world_size >= 3) ? 1 : MAX_PEER_RAILS;
        const int fallback_n = static_cast<int>(
            std::min<uint32_t>(std::min(my_n, peer_n), static_cast<uint32_t>(max_fb)));
        plan.n_pairs = static_cast<uint32_t>(fallback_n);
        for (int r = 0; r < fallback_n; ++r) {
            plan.pairs[r].peer_rail  = static_cast<uint8_t>(r);
            plan.pairs[r].local_rail = static_cast<uint8_t>(r);
            local_rail_indices.push_back(r);
        }
    }
}

}  // namespace

void RdmaCommunicator::bootstrap_tcp_mesh(const TopologyConfig& topo) {
    std::string mh;
    int mp = 0;
    parse_hp(topo.peer_addrs[rank_], mh, mp);
    int lfd = -1;
    if (rank_ > 0) {
        lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) throw std::runtime_error("RDMA bootstrap TCP socket() failed");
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
                    if (pr < 0 || pr >= rank_ || peers_[pr].ctrl_fd >= 0) continue;
                    peers_[pr].ctrl_fd = c.release();
                    ++accepted;
                }
            } catch (...) {
                accept_err = std::current_exception();
            }
        });
    }
    for (int p = rank_ + 1; p < world_size_; ++p) {
        peers_[p].ctrl_fd = connect_ctrl_peer(topo.peer_addrs[p], rank_);
    }
    if (ath.joinable()) ath.join();
    if (lfd >= 0) { ::close(lfd); lfd = -1; }
    if (accept_err) std::rethrow_exception(accept_err);
}

std::vector<int> RdmaCommunicator::negotiate_peer_rail_plan(int p,
                                                            uint32_t my_n,
                                                            uint32_t peer_n,
                                                            const RailListMsg& my_msg,
                                                            const RailListMsg& peer_msg) {
    PeerConn& pc = peers_[p];
    std::vector<int> local_rail_indices;
    if (rank_ < p) {
        RailPlanMsg plan{};
        compute_matched_rail_plan(world_size_, my_n, peer_n, my_msg, peer_msg, plan, local_rail_indices);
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
    return local_rail_indices;
}

void RdmaCommunicator::setup_peer_rails(int p) {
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

    std::vector<int> local_rail_indices = negotiate_peer_rail_plan(p, my_n, peer_n, my_msg, peer_msg);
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

void RdmaCommunicator::alloc_and_pin_rail_mrs(RdmaRail& rl, PeerRailQp& pq) {
    void *sb = nullptr, *rb = nullptr;
    constexpr size_t kHugeAlign = 2 * 1024 * 1024;
    if (posix_memalign(&sb, kHugeAlign, RDMA_SEND_MR_BYTES) != 0 &&
        posix_memalign(&sb, 4096, RDMA_SEND_MR_BYTES) != 0) {
        throw std::runtime_error("posix_memalign failed for RDMA send stage buffer");
    }
    if (posix_memalign(&rb, kHugeAlign, RDMA_RECV_MR_BYTES) != 0 &&
        posix_memalign(&rb, 4096, RDMA_RECV_MR_BYTES) != 0) {
        std::free(sb);
        throw std::runtime_error("posix_memalign failed for RDMA recv stage buffer");
    }
#ifdef MADV_HUGEPAGE
    (void)::madvise(sb, RDMA_SEND_MR_BYTES, MADV_HUGEPAGE);
    (void)::madvise(rb, RDMA_RECV_MR_BYTES, MADV_HUGEPAGE);
#endif
    pq.send_buf = static_cast<uint8_t*>(sb);
    pq.recv_buf = static_cast<uint8_t*>(rb);
    pq.send_dev = nullptr;
    pq.recv_dev = nullptr;
    pq.recv_slot = 0;
    std::memset(pq.send_buf, 0, RDMA_SEND_MR_BYTES);
    std::memset(pq.recv_buf, 0, RDMA_RECV_MR_BYTES);
    pq.send_mr = ibv_reg_mr(rl.pd, pq.send_buf, RDMA_SEND_MR_BYTES,
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    pq.recv_mr = ibv_reg_mr(rl.pd, pq.recv_buf, RDMA_RECV_MR_BYTES,
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!pq.send_mr || !pq.recv_mr) throw std::runtime_error("ibv_reg_mr failed on rail " + rl.hca_name);

    // Pin RDMA MRs in CUDA so GPU <-> CX7 MR uses direct DMA with zero bounce copies!
    // Ignore gracefully when running host-only RDMA benchmarks without a CUDA context.
    if (cudaHostRegister(pq.send_buf, RDMA_SEND_MR_BYTES, cudaHostRegisterMapped) == cudaSuccess) {
        if (cudaHostRegister(pq.recv_buf, RDMA_RECV_MR_BYTES, cudaHostRegisterMapped) == cudaSuccess) {
            pq.cuda_pinned = true;
            if (cudaHostGetDevicePointer(&pq.send_dev, pq.send_buf, 0) != cudaSuccess) {
                pq.send_dev = nullptr;
                cudaGetLastError();
            }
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
}

void RdmaCommunicator::setup_one_rail_qp(int p, int qp_slot, int local_rail_idx) {
    RdmaRail& rl = rails_[local_rail_idx];
    PeerConn& pc = peers_[p];
    PeerRailQp& pq = pc.rails[qp_slot];

    alloc_and_pin_rail_mrs(rl, pq);

    pq.send_cq = ibv_create_cq(rl.ctx, 256, nullptr, nullptr, 0);
    pq.recv_cq = ibv_create_cq(rl.ctx, 256, nullptr, nullptr, 0);
    if (!pq.send_cq || !pq.recv_cq) throw std::runtime_error("ibv_create_cq failed");

    ibv_qp_init_attr qia{};
    qia.send_cq = pq.send_cq;
    qia.recv_cq = pq.recv_cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 128;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 512;
    pq.qp = ibv_create_qp(rl.pd, &qia);
    if (!pq.qp) {
        qia.cap.max_inline_data = 256;
        pq.qp = ibv_create_qp(rl.pd, &qia);
    }
    if (!pq.qp) {
        qia.cap.max_inline_data = 0;
        pq.qp = ibv_create_qp(rl.pd, &qia);
    }
    if (!pq.qp) throw std::runtime_error("ibv_create_qp failed");
    pq.max_inline_data = std::min<uint32_t>(qia.cap.max_inline_data, 512u);

    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.pkey_index = 0;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(pq.qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        throw std::runtime_error("QP -> INIT failed");
    }

    // Pre-post 64 receive WRs in INIT BEFORE transitioning QP -> RTR -> RTS so remote peer can never hit RNR,
    // and async proxy can batch-replenish AFTER waking the GPU!
    for (int k = 0; k < 64; ++k) {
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

void RdmaCommunicator::broadcast_ctrl_bytes_host(void* buf, size_t bytes, int root) {
    if (bytes == 0) return;
    drain_overlap_worker();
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

}  // namespace rdma_internal
#endif

}  // namespace spark
