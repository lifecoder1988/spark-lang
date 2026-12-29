#pragma once

#include "comm_internal.hpp"
#include "spark/comm.hpp"
#include "spark/memory.hpp"
#include "spark/runtime_config.hpp"

#ifdef SPARK_HAS_IBVERBS
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace spark {
namespace rdma_internal {

constexpr size_t RDMA_STAGE_BYTES = 8 * 1024 * 1024;          // 8 MiB sync stage region per peer per rail
constexpr size_t RDMA_C2C_DOORBELL_MAX_BYTES = 256 * 1024;    // <= 256 KiB small NVLink-C2C ring slot
constexpr size_t RDMA_ASYNC_RING_SLOTS = 16;                  // 16 x 256 KiB = 4 MiB lock-free small C2C ring
constexpr size_t RDMA_ASYNC_TX_BASE = 4 * 1024 * 1024;        // [4..8 MiB) in send_buf (small C2C ring)
constexpr size_t RDMA_ASYNC_RX_BASE = 12 * 1024 * 1024;       // [12..16 MiB) in recv_buf (small C2C ring)
constexpr size_t RDMA_LARGE_C2C_SLOTS = 4;                    // 4-slot software-pipelined large C2C ring
constexpr size_t RDMA_LARGE_C2C_SLOT_BYTES = 2 * 1024 * 1024; // 2 MiB/rail (= 4 MiB dual-rail/chunk)
constexpr size_t RDMA_LARGE_C2C_TX_BASE = 8 * 1024 * 1024;    // [8..16 MiB) in send_buf (disjoint from [0..8 MiB))
constexpr size_t RDMA_LARGE_C2C_RX_BASE = 16 * 1024 * 1024;   // [16..24 MiB) in recv_buf (disjoint from [0..16 MiB))
constexpr size_t RDMA_SEND_MR_BYTES = 16 * 1024 * 1024;       // 16 MiB persistent send MR per peer per rail
constexpr size_t RDMA_RECV_MR_BYTES = 24 * 1024 * 1024;       // 24 MiB persistent recv MR per peer per rail

struct alignas(64) C2cRdmaMailbox {
    uint64_t sync_tx_seq;
    uint8_t  pad0[56];
    uint64_t async_tx_seq;
    uint8_t  pad1[56];
    uint64_t async_rx_seq;
    uint8_t  pad2[56];
    uint32_t async_abort;
    uint8_t  pad3[60];
    uint32_t stage_blk_cnt[4];
    uint8_t  pad4[48];
};
static_assert(sizeof(C2cRdmaMailbox) == 320, "C2cRdmaMailbox must occupy 5 x 64B cachelines");
constexpr int MAX_RDMA_RAILS = 4;                     // Up to 4 ConnectX-7 HCAs per DGX Spark (2x dual-rail per edge in 3-node mesh)
constexpr int MAX_PEER_RAILS = 2;                     // Up to 2 parallel rails per peer edge (400GbE)

inline size_t dual_rail_threshold_bytes() {
    return RuntimeConfig::rdma_dual_kb_fast() * 1024ULL;
}

inline void cpu_relax_spin() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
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
    void* send_dev = nullptr;     // Mapped GPU device pointer to send_buf (cudaHostGetDevicePointer)
    void* recv_dev = nullptr;     // Mapped GPU device pointer to recv_buf (cudaHostGetDevicePointer)
    uint32_t recv_slot = 0;
    bool cuda_pinned = false;
    uint32_t max_inline_data = 0;
    uint32_t remote_rkey = 0;
    uint64_t remote_vaddr = 0;
    cudaEvent_t recv_slot_ev[2] = {nullptr, nullptr};
    cudaStream_t recv_slot_stream[2] = {nullptr, nullptr};
    bool recv_slot_busy[2] = {false, false};
    bool recv_slot_has_ev[2] = {false, false};
    cudaEvent_t send_h2d_ev = nullptr;
    bool send_h2d_busy = false;
    uint32_t pending_send_cq = 0;
    uint32_t unsignaled_since_sig = 0;
};

struct PeerConn {
    int ctrl_fd = -1;
    int n_rails = 0;
    PeerRailQp rails[MAX_PEER_RAILS];
};

void resolve_ipv4_endpoint(const std::string& host, int port, sockaddr_in& out_addr);
void set_ctrl_sock_opts(int fd);
bool is_ipv4_mapped_gid(const uint8_t gid[16]);
bool is_nonzero_gid(const uint8_t gid[16]);
void send_exact(int fd, const void* p, size_t n);
void recv_exact(int fd, void* p, size_t n);
void recv_ctrl_blocking(int fd, void* p, size_t n);
void parse_hp(const std::string& addr, std::string& host, int& port);
int select_roce_v2_gid(ibv_context* ctx, const std::string& hca_name, uint8_t port_num, int gid_tbl_len, ibv_gid& out_gid);

// Native Dual-Rail ConnectX-7 RoCE v2 RC-QP Communicator supporting N=2 & N=3 DGX Spark clusters:
//   - Payloads < 64 KiB (Decode): single-rail ultra-low-latency path (~5.4 us!)
//   - Payloads >= 64 KiB (Prefill / Verify): simultaneous 50/50 Dual-Rail striping across both CX7 NICs!
class RdmaCommunicator final : public Communicator {
public:
    explicit RdmaCommunicator(const TopologyConfig& topo);
    ~RdmaCommunicator() override;

    void cleanup() noexcept;

    int rank() const override { return rank_; }
    int world_size() const override { return world_size_; }
    std::string backend_name() const override { return backend_label_; }

    void all_reduce_sum_f32_host(float* buf, size_t count) override;
    void all_reduce_sum_f32(float* buf, size_t count, cudaStream_t stream) override;
    void all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream) override;
    AsyncCommHandle all_reduce_sum_bf16_async(uint16_t* buf, size_t count, cudaStream_t compute_stream) override;
    void wait_all_reduce_async(AsyncCommHandle handle, cudaStream_t compute_stream) override;
    bool has_c2c_pipelined_allreduce() const noexcept override { return cluster_c2c_async_ok_; }
    bool has_c2c_graph_capture() const noexcept override {
        return cluster_c2c_async_ok_ && gpu_graph_base_seq_dev_ != nullptr;
    }
    uint64_t begin_c2c_graph_capture(cudaStream_t stream) override;
    size_t end_c2c_graph_capture(uint64_t plan_id) override;
    void prepare_c2c_graph_replay(uint64_t plan_id, cudaStream_t stream) override;
    void destroy_c2c_graph_plan(uint64_t plan_id) noexcept override;
    void all_gather_f32(const float* sendbuf, float* recvbuf, size_t local_count, cudaStream_t stream) override;
    void all_gather_bytes_host(const void* sendbuf, void* recvbuf, size_t local_bytes) override;
    void broadcast_i32(int32_t* buf, size_t count, int root, cudaStream_t stream) override;
    void broadcast_ctrl_bytes_host(void* buf, size_t bytes, int root) override;
    void barrier() override;

    static void ensure_slot_idle(PeerRailQp& pq, uint32_t slot);
    static void mark_slot_busy(PeerRailQp& pq, uint32_t slot, cudaStream_t stream);
    static void mark_slot_busy_stream(PeerRailQp& pq, uint32_t slot, cudaStream_t stream) noexcept;
    static void ensure_send_idle(PeerRailQp& pq);
    static void mark_send_busy(PeerRailQp& pq, cudaStream_t stream);

    void rdma_exchange_dual_rail_inplace(int peer,
                                         PeerConn& pc,
                                         size_t b0,
                                         size_t b1,
                                         uint32_t& out_used0,
                                         size_t& out_off0,
                                         uint32_t& out_used1,
                                         size_t& out_off1,
                                         const char* err_tag);
    void rdma_exchange(int peer, const void* send_src, void* recv_dst, size_t bytes);
    size_t rdma_exchange_inplace(PeerRailQp& pq, int peer, size_t bytes);
    void rdma_exchange_two_peers_inplace(int p_lo,
                                         PeerRailQp& q_lo,
                                         int p_hi,
                                         PeerRailQp& q_hi,
                                         size_t bytes,
                                         uint32_t& out_slot_lo,
                                         size_t& out_off_lo,
                                         uint32_t& out_slot_hi,
                                         size_t& out_off_hi,
                                         bool share_lo_send = false);
    void rdma_exchange_two_peers_dual_rail_inplace(int p_lo,
                                                   PeerConn& pc_lo,
                                                   int p_hi,
                                                   PeerConn& pc_hi,
                                                   size_t b0,
                                                   size_t b1,
                                                   uint32_t& s_lo0,
                                                   size_t& o_lo0,
                                                   uint32_t& s_lo1,
                                                   size_t& o_lo1,
                                                   uint32_t& s_hi0,
                                                   size_t& o_hi0,
                                                   uint32_t& s_hi1,
                                                   size_t& o_hi1,
                                                   bool share_lo_send = false,
                                                   size_t tx_offset = 0);

private:
    struct RdmaC2cProxyState;
    struct RdmaC2cProxyDeleter {
        void operator()(RdmaC2cProxyState* p) const noexcept;
    };
    struct RdmaOverlapState;
    struct RdmaOverlapDeleter {
        void operator()(RdmaOverlapState* p) const noexcept;
    };

    void init_overlap_worker();
    void stop_overlap_worker() noexcept;
    void drain_overlap_worker(bool require_host_sync = true);
    void overlap_worker_loop();
    void all_reduce_bf16_on_stream(uint16_t* buf, size_t count, cudaStream_t stream);

    void init_c2c_async_proxy();
    void stop_c2c_async_proxy() noexcept;
    void drain_async_c2c(bool sync_gpu_stream = false);
    void c2c_proxy_worker_loop();
    void c2c_proxy_wait_tx_doorbell(uint64_t seq, const char* tag);
    void c2c_proxy_reap_send_cqs(bool block_all);
    void c2c_proxy_exec_2node(uint64_t seq, size_t tx_off, size_t rx_off, size_t b0, size_t b1, bool dual_rail, bool small_ring);
    void c2c_proxy_exec_3node(uint64_t seq, size_t tx_off, size_t rx_off, size_t b0, size_t b1, bool dual_rail, bool share_lo, bool small_ring);
    void c2c_proxy_exec_3node_rs(uint64_t seq, size_t tx_off, size_t rx_off, size_t b_lo0, size_t b_lo1,
                                 size_t b_hi0, size_t b_hi1, size_t rx_b0, size_t rx_b1, bool dual_rail);
    void c2c_proxy_exec_3node_ag(uint64_t seq, size_t tx_off, size_t rx_off, size_t tx_b0, size_t tx_b1,
                                 size_t rx_lo0, size_t rx_lo1, size_t rx_hi0, size_t rx_hi1, bool dual_rail);
    void enqueue_c2c_stage(const void* buf, uint64_t seq, size_t tx_off, size_t rx_off,
                           size_t b0, size_t b1, bool use_dual, bool small_ring, cudaStream_t stream);
    void enqueue_c2c_wait_reduce(void* buf, uint64_t seq, size_t rx_off,
                                 size_t c0, size_t c1, bool use_dual, bool is_bf16, cudaStream_t stream);
    void enqueue_c2c_wait_reduce_graph(void* buf, uint64_t rel_off, size_t rx_off,
                                       size_t c0, size_t c1, bool use_dual, bool is_bf16, cudaStream_t stream);
    bool try_capture_c2c_graph_op(void* buf, size_t count, size_t bytes, bool is_bf16, cudaStream_t stream);
    bool try_all_reduce_3node_rsag_c2c(void* buf, size_t count, size_t bytes, bool is_bf16, cudaStream_t stream);
    bool try_all_reduce_c2c_async(void* buf, size_t count, size_t bytes, bool is_bf16, cudaStream_t stream);

    void retire_slots_for_stream(cudaStream_t stream) noexcept;
    void stage_gpu_to_send(const void* src0, PeerRailQp& dst0, size_t b0,
                           const void* src1, PeerRailQp* dst1, size_t b1,
                           cudaStream_t stream);
    void ensure_d2h_pipeline();
    template <typename ElemT, typename LaunchAdd3Fn, typename TailFn>
    bool try_all_reduce_3node_pipelined(ElemT* buf, size_t count, cudaStream_t stream,
                                        LaunchAdd3Fn&& launch_add3, TailFn&& run_tail);
    void try_add_rdma_device(ibv_device* dev);
    void discover_roce_rails(const TopologyConfig& topo);
    void bootstrap_tcp_mesh(const TopologyConfig& topo);
    std::vector<int> negotiate_peer_rail_plan(int p,
                                              uint32_t my_n,
                                              uint32_t peer_n,
                                              const RailListMsg& my_msg,
                                              const RailListMsg& peer_msg);
    void setup_peer_rails(int p);
    void alloc_and_pin_rail_mrs(RdmaRail& rl, PeerRailQp& pq);
    void setup_one_rail_qp(int p, int qp_slot, int local_rail_idx);

    void all_reduce_f32_2node(float* buf, size_t count, size_t bytes, cudaStream_t stream);
    void all_reduce_f32_3node(float* buf, size_t count, size_t bytes, cudaStream_t stream);
    void all_reduce_bf16_2node(uint16_t* buf, size_t count, size_t bytes, cudaStream_t stream);
    void all_reduce_bf16_3node(uint16_t* buf, size_t count, size_t bytes, cudaStream_t stream);

    int rank_ = 0;
    int world_size_ = 1;
    int cuda_device_ = 0;
    std::string backend_label_;
    std::vector<RdmaRail> rails_;
    std::vector<PeerConn> peers_;
    std::vector<float> stage_local_;
    std::vector<float> stage_peer_;
    uint64_t* doorbell_host_ = nullptr;
    uint64_t* doorbell_dev_ = nullptr;
    uint32_t* gpu_blk_cnt_dev_ = nullptr;         // 4 x uint32 + 1 x uint64 (32B) in GPU VRAM
    uint64_t* gpu_graph_base_seq_dev_ = nullptr;  // +16B offset inside gpu_blk_cnt_dev_ for CUDA Graph C2C seq base
    uint64_t doorbell_seq_ = 0;
    bool doorbell_pinned_ = false;
    bool cluster_c2c_async_ok_ = false;
    bool cluster_dual_rail_ok_ = false;
    std::unique_ptr<RdmaC2cProxyState, RdmaC2cProxyDeleter> c2c_proxy_;
    std::unique_ptr<RdmaOverlapState, RdmaOverlapDeleter> overlap_;
    cudaStream_t d2h_stream_ = nullptr;
    cudaEvent_t pipe_ready_ev_ = nullptr;
    cudaEvent_t d2h_done_ev_[2] = {nullptr, nullptr};
};

}  // namespace rdma_internal
}  // namespace spark
#endif
