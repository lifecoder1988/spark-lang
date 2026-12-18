#include "comm_internal.hpp"
#include "spark/comm.hpp"
#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"

#include <arpa/inet.h>
#include <cuda_bf16.h>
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
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace spark {

namespace {

void parse_host_port(const std::string& addr, std::string& host, int& port) {
    auto pos = addr.rfind(':');
    if (pos == std::string::npos) {
        throw std::runtime_error("Invalid peer address (expected host:port): " + addr);
    }
    host = addr.substr(0, pos);
    std::string pstr = addr.substr(pos + 1);
    size_t consumed = 0;
    int p = std::stoi(pstr, &consumed);
    if (consumed != pstr.size() || p < 1 || p > 65535) {
        throw std::runtime_error("Invalid port in peer address: " + addr);
    }
    port = p;
}

void set_sock_opts(int fd) {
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

void send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("TCP send failed: ") + std::strerror(errno));
        }
        if (n == 0) throw std::runtime_error("TCP send returned 0");
        sent += static_cast<size_t>(n);
    }
}

void recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("TCP recv failed or timed out: ") + std::strerror(errno));
        }
        if (n == 0) throw std::runtime_error("TCP peer disconnected");
        got += static_cast<size_t>(n);
    }
}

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
        throw std::runtime_error("Failed to resolve IPv4 peer address '" + host + ":" + port_str +
                                 "': " + ::gai_strerror(rc));
    }
    std::memcpy(&out_addr, res->ai_addr, sizeof(sockaddr_in));
    ::freeaddrinfo(res);
}

// Bounded-wait control-plane recv using poll() configured via RuntimeConfig::global().ctrl_timeout_sec.
void recv_all_ctrl_blocking(int fd, void* buf, size_t len) {
    if (len == 0) return;
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    const int cfg_sec = RuntimeConfig::global().ctrl_timeout_sec;
    const int64_t first_byte_ms = (cfg_sec > 0)
        ? std::clamp<int64_t>(static_cast<int64_t>(cfg_sec) * 1000LL, 15000LL, 86400000LL)
        : -1LL;
    auto phase_deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(first_byte_ms > 0 ? first_byte_ms : 0);
    while (got < len) {
        int timeout_ms = -1;
        if (cfg_sec > 0) {
            auto now = std::chrono::steady_clock::now();
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(phase_deadline - now).count();
            if (rem <= 0) {
                throw std::runtime_error("TCP ctrl poll timed out");
            }
            timeout_ms = static_cast<int>(std::min<int64_t>(rem, 86400000LL));
        }
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("TCP ctrl poll failed");
        }
        if (pr == 0) {
            throw std::runtime_error("TCP ctrl poll timed out");
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            throw std::runtime_error("TCP ctrl socket error");
        }
        if ((pfd.revents & POLLHUP) && !(pfd.revents & POLLIN)) {
            throw std::runtime_error("TCP ctrl peer disconnected (POLLHUP)");
        }
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            throw std::runtime_error("TCP ctrl recv failed");
        }
        if (n == 0) throw std::runtime_error("TCP ctrl peer disconnected");
        got += static_cast<size_t>(n);
        if (cfg_sec > 0 && got < len) {
            phase_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
        }
    }
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

class TcpCommunicator final : public Communicator {
public:
    explicit TcpCommunicator(const TopologyConfig& topo)
        : rank_(topo.rank), world_size_(topo.world_size), peer_fds_(topo.world_size > 0 ? topo.world_size : 0, -1) {
        if (world_size_ <= 0 || rank_ < 0 || rank_ >= world_size_) {
            throw std::runtime_error("Invalid TCP rank/world_size");
        }
        if (static_cast<int>(topo.peer_addrs.size()) != world_size_) {
            throw std::runtime_error("peer_addrs length must equal world_size");
        }

        try {
            // Full-mesh connection rule: lower rank connects to higher rank; higher rank accepts.
            std::string my_host;
            int my_port = 0;
            parse_host_port(topo.peer_addrs[rank_], my_host, my_port);

            int listen_fd = -1;
            if (rank_ > 0) {
                listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
                if (listen_fd < 0) throw std::runtime_error("socket() failed");
                int one = 1;
                setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                sockaddr_in addr{};
                addr.sin_family = AF_INET;
                addr.sin_port = htons(static_cast<uint16_t>(my_port));
                addr.sin_addr.s_addr = INADDR_ANY;
                if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                    ::close(listen_fd);
                    throw std::runtime_error("bind() failed on port " + std::to_string(my_port));
                }
                if (::listen(listen_fd, world_size_ * 2) != 0) {
                    ::close(listen_fd);
                    throw std::runtime_error("listen() failed");
                }
            }

            // Launch accept thread for lower ranks while connecting to higher ranks
            std::exception_ptr accept_err = nullptr;
            std::thread accept_th;
            struct AcceptGuard {
                std::thread& th;
                int& lfd;
                ~AcceptGuard() {
                    if (lfd >= 0) {
                        ::shutdown(lfd, SHUT_RDWR);
                        ::close(lfd);
                        lfd = -1;
                    }
                    if (th.joinable()) th.join();
                }
            } accept_guard{accept_th, listen_fd};

            if (rank_ > 0) {
                accept_th = std::thread([&]() {
                    try {
                        int accepted = 0;
                        while (accepted < rank_) {
                            UniqueFd cfd(::accept(listen_fd, nullptr, nullptr));
                            if (cfd.fd < 0) {
                                if (errno == EINTR) continue;
                                throw std::runtime_error("accept() failed");
                            }
                            set_sock_opts(cfd.fd);
                            int32_t peer_rank = -1;
                            try {
                                recv_all(cfd.fd, &peer_rank, sizeof(peer_rank));
                            } catch (const std::exception&) {
                                // Ignore stray/empty port-probe connections without aborting bootstrap
                                continue;
                            }
                            if (peer_rank < 0 || peer_rank >= rank_ || peer_fds_[peer_rank] >= 0) {
                                continue;
                            }
                            peer_fds_[peer_rank] = cfd.release();
                            ++accepted;
                        }
                    } catch (...) {
                        accept_err = std::current_exception();
                    }
                });
            }

            // Connect to all peers with peer_rank > rank_
            for (int p = rank_ + 1; p < world_size_; ++p) {
                std::string ph;
                int pp = 0;
                parse_host_port(topo.peer_addrs[p], ph, pp);
                sockaddr_in addr{};
                resolve_ipv4_endpoint(ph, pp, addr);
                UniqueFd fd;
                for (int attempt = 0; attempt < 200; ++attempt) {
                    fd.reset(::socket(AF_INET, SOCK_STREAM, 0));
                    if (fd.fd < 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        continue;
                    }
                    if (::connect(fd.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                        break;
                    }
                    fd.reset();
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                if (fd.fd < 0) {
                    throw std::runtime_error("Failed to connect to peer " + topo.peer_addrs[p]);
                }
                set_sock_opts(fd.fd);
                int32_t my_r = rank_;
                send_all(fd.fd, &my_r, sizeof(my_r));
                peer_fds_[p] = fd.release();
            }

            if (accept_th.joinable()) accept_th.join();
            if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
            if (accept_err) std::rethrow_exception(accept_err);
        } catch (...) {
            for (int& fd : peer_fds_) {
                if (fd >= 0) { ::close(fd); fd = -1; }
            }
            throw;
        }
    }

    ~TcpCommunicator() override {
        for (int fd : peer_fds_) {
            if (fd >= 0) ::close(fd);
        }
    }

    int rank() const override { return rank_; }
    int world_size() const override { return world_size_; }
    std::string backend_name() const override { return "tcp-mesh"; }

    void all_reduce_sum_f32_host(float* buf, size_t count) override {
        if (count == 0) return;
        std::vector<float> all_vals(static_cast<size_t>(world_size_) * count);
        float* my_slice = all_vals.data() + static_cast<size_t>(rank_) * count;
        std::memcpy(my_slice, buf, count * sizeof(float));
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            float* peer_slice = all_vals.data() + static_cast<size_t>(p) * count;
            if (rank_ < p) {
                send_all(peer_fds_[p], my_slice, count * sizeof(float));
                recv_all(peer_fds_[p], peer_slice, count * sizeof(float));
            } else {
                recv_all(peer_fds_[p], peer_slice, count * sizeof(float));
                send_all(peer_fds_[p], my_slice, count * sizeof(float));
            }
        }
        // Accumulate in deterministic canonical rank order (0 .. world_size_ - 1)
        std::memcpy(buf, all_vals.data(), count * sizeof(float));
        for (int p = 1; p < world_size_; ++p) {
            const float* src = all_vals.data() + static_cast<size_t>(p) * count;
            for (size_t i = 0; i < count; ++i) buf[i] += src[i];
        }
    }

    void all_reduce_sum_f32(float* buf, size_t count, cudaStream_t stream) override {
        if (count == 0) return;
        std::vector<float> local(count);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(local.data(), buf, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

        // Sum in deterministic rank order (0..world_size-1) so 3-rank results are bit-identical across ranks.
        std::vector<float> all_vals(static_cast<size_t>(world_size_) * count);
        std::memcpy(all_vals.data() + static_cast<size_t>(rank_) * count, local.data(), count * sizeof(float));

        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            float* dst = all_vals.data() + static_cast<size_t>(p) * count;
            if (rank_ < p) {
                send_all(peer_fds_[p], local.data(), count * sizeof(float));
                recv_all(peer_fds_[p], dst, count * sizeof(float));
            } else {
                recv_all(peer_fds_[p], dst, count * sizeof(float));
                send_all(peer_fds_[p], local.data(), count * sizeof(float));
            }
        }
        std::vector<float> acc(count, 0.0f);
        for (int p = 0; p < world_size_; ++p) {
            const float* src = all_vals.data() + static_cast<size_t>(p) * count;
            for (size_t i = 0; i < count; ++i) acc[i] += src[i];
        }

        SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, acc.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream) override {
        if (count == 0) return;
        std::vector<uint16_t> local(count);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(local.data(), buf, count * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> all_bf16(static_cast<size_t>(world_size_) * count);
        std::memcpy(all_bf16.data() + static_cast<size_t>(rank_) * count, local.data(), count * sizeof(uint16_t));

        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            uint16_t* dst = all_bf16.data() + static_cast<size_t>(p) * count;
            if (rank_ < p) {
                send_all(peer_fds_[p], local.data(), count * sizeof(uint16_t));
                recv_all(peer_fds_[p], dst, count * sizeof(uint16_t));
            } else {
                recv_all(peer_fds_[p], dst, count * sizeof(uint16_t));
                send_all(peer_fds_[p], local.data(), count * sizeof(uint16_t));
            }
        }
        std::vector<float> acc(count, 0.0f);
        for (int p = 0; p < world_size_; ++p) {
            const uint16_t* src = all_bf16.data() + static_cast<size_t>(p) * count;
            for (size_t i = 0; i < count; ++i) acc[i] += bf16_bits_to_f32(src[i]);
        }

        for (size_t i = 0; i < count; ++i) local[i] = f32_to_bf16_bits(acc[i]);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(buf, local.data(), count * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void all_gather_f32(const float* sendbuf, float* recvbuf, size_t local_count, cudaStream_t stream) override {
        const uint64_t my_cnt = static_cast<uint64_t>(local_count);
        std::vector<uint64_t> counts(static_cast<size_t>(world_size_), 0);
        all_gather_bytes_host(&my_cnt, counts.data(), sizeof(uint64_t));

        std::vector<size_t> offsets(static_cast<size_t>(world_size_), 0);
        size_t total = 0;
        for (int r = 0; r < world_size_; ++r) {
            offsets[static_cast<size_t>(r)] = total;
            total += static_cast<size_t>(counts[static_cast<size_t>(r)]);
        }
        if (total == 0) return;

        std::vector<float> local(local_count);
        if (local_count > 0) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(local.data(), sendbuf, local_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        std::vector<float> gathered(total, 0.0f);
        if (local_count > 0) {
            std::memcpy(gathered.data() + offsets[static_cast<size_t>(rank_)], local.data(), local_count * sizeof(float));
        }

        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            const size_t peer_cnt = static_cast<size_t>(counts[static_cast<size_t>(p)]);
            float* dst = gathered.data() + offsets[static_cast<size_t>(p)];
            if (rank_ < p) {
                if (local_count > 0) send_all(peer_fds_[p], local.data(), local_count * sizeof(float));
                if (peer_cnt > 0) recv_all(peer_fds_[p], dst, peer_cnt * sizeof(float));
            } else {
                if (peer_cnt > 0) recv_all(peer_fds_[p], dst, peer_cnt * sizeof(float));
                if (local_count > 0) send_all(peer_fds_[p], local.data(), local_count * sizeof(float));
            }
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(recvbuf, gathered.data(), total * sizeof(float), cudaMemcpyHostToDevice, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void all_gather_bytes_host(const void* sendbuf, void* recvbuf, size_t local_bytes) override {
        if (local_bytes == 0) return;
        const uint8_t* src = static_cast<const uint8_t*>(sendbuf);
        uint8_t* dst_base = static_cast<uint8_t*>(recvbuf);
        std::memcpy(dst_base + static_cast<size_t>(rank_) * local_bytes, src, local_bytes);
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            uint8_t* dst = dst_base + static_cast<size_t>(p) * local_bytes;
            if (rank_ < p) {
                send_all(peer_fds_[p], src, local_bytes);
                recv_all(peer_fds_[p], dst, local_bytes);
            } else {
                recv_all(peer_fds_[p], dst, local_bytes);
                send_all(peer_fds_[p], src, local_bytes);
            }
        }
    }

    void broadcast_i32(int32_t* buf, size_t count, int root, cudaStream_t stream) override {
        if (count == 0) return;
        if (root < 0 || root >= world_size_) {
            throw std::runtime_error("Invalid TCP broadcast_i32 root rank");
        }
        std::vector<int32_t> host(count);
        if (rank_ == root) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(host.data(), buf, count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int p = 0; p < world_size_; ++p) {
                if (p == root) continue;
                send_all(peer_fds_[p], host.data(), count * sizeof(int32_t));
            }
        } else {
            recv_all(peer_fds_[root], host.data(), count * sizeof(int32_t));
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
                send_all(peer_fds_[p], buf, bytes);
            }
        } else {
            recv_all_ctrl_blocking(peer_fds_[root], buf, bytes);
        }
    }

    void barrier() override {
        uint8_t tok = 0xA5, rx = 0;
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            if (rank_ < p) {
                send_all(peer_fds_[p], &tok, 1);
                recv_all(peer_fds_[p], &rx, 1);
            } else {
                recv_all(peer_fds_[p], &rx, 1);
                send_all(peer_fds_[p], &tok, 1);
            }
        }
    }

private:
    int rank_ = 0;
    int world_size_ = 1;
    std::vector<int> peer_fds_;
};

}  // namespace

std::unique_ptr<Communicator> create_tcp_communicator(const TopologyConfig& topo) {
    return std::make_unique<TcpCommunicator>(topo);
}

}  // namespace spark
