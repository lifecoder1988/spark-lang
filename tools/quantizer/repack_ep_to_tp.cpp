// Zero-requantization, bit-exact EP=2 -> TP=2 .spkw v1 repacker for DeepSeek-V4.1-Flash-1214.
// Slices EXL3_TRELLIS (backbone routed experts, 16x16 RHT tiles) and MXFP4_UE8M0 (MTP experts)
// along the intermediate dimension (2304 -> 1152), eliminating 100% of EP=2 load-imbalance skew!
//
// Usage:
//   g++ -O3 -std=c++20 -pthread -Iengine/include tools/quantizer/repack_ep_to_tp.cpp -o /tmp/repack_ep_to_tp
//   /tmp/repack_ep_to_tp --in0 rank0-ws2.spkw --in1 rank1-ws2.spkw
//                        --out0 rank0-tp2-ws2.spkw --out1 tcp:10.0.0.2:29600
//
// Both outputs are written strictly sequentially (zero lseek), using periodic POSIX_FADV_DONTNEED
// so Linux page cache never duplicates 200 GiB of checkpoints in GB10 unified RAM!

#include "spark/spkw_abi.hpp"

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint64_t ALIGN = 4096;
constexpr uint64_t align4k(uint64_t x) { return (x + ALIGN - 1) & ~(ALIGN - 1); }

using spark::SpkwHeader;
using spark::SpkwTensorEntry;
constexpr uint32_t EXL3_TRELLIS = static_cast<uint32_t>(spark::TensorDType::EXL3_TRELLIS);
constexpr uint32_t MXFP4_UE8M0 = static_cast<uint32_t>(spark::TensorDType::MXFP4_UE8M0);

int parse_valid_tcp_port(const std::string& port_str) {
    if (port_str.empty()) {
        throw std::runtime_error("Empty TCP port");
    }
    for (unsigned char ch : port_str) {
        if (!std::isdigit(ch)) {
            throw std::runtime_error("Invalid TCP port (non-digit): " + port_str);
        }
    }
    long long port = 0;
    try {
        port = std::stoll(port_str);
    } catch (...) {
        throw std::runtime_error("Invalid TCP port: " + port_str);
    }
    if (port < 1 || port > 65535) {
        throw std::runtime_error("TCP port out of range [1, 65535]: " + port_str);
    }
    return static_cast<int>(port);
}

struct SeqWriter {
    int fd = -1;
    bool is_sock = false;
    bool finished = false;
    std::string final_path;
    std::string tmp_path;
    std::vector<uint8_t> buf;
    size_t pos = 0;
    uint64_t total_written = 0;
    uint64_t fadvise_done = 0;

    explicit SeqWriter(const std::string& spec) : buf(16ULL * 1024 * 1024) {
        if (spec.rfind("tcp:", 0) == 0) {
            is_sock = true;
            std::string hp = spec.substr(4);
            auto col = hp.rfind(':');
            if (col == std::string::npos) throw std::runtime_error("Bad tcp spec: " + spec);
            std::string host = hp.substr(0, col);
            std::string port_str = hp.substr(col + 1);
            if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
                host = host.substr(1, host.size() - 2);
            }
            if (host.empty()) throw std::runtime_error("Empty host in tcp spec: " + spec);
            (void)parse_valid_tcp_port(port_str);

            addrinfo hints{};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo* res = nullptr;
            int gai_rc = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
            if (gai_rc != 0 || res == nullptr) {
                throw std::runtime_error("getaddrinfo() failed for " + hp + ": " + ::gai_strerror(gai_rc));
            }
            int last_err = 0;
            for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
                int s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
                if (s < 0) {
                    last_err = errno;
                    continue;
                }
                int one = 1;
                int sndbuf = 16 * 1024 * 1024;
                ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
#ifdef SO_NOSIGPIPE
                ::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
                if (::connect(s, rp->ai_addr, rp->ai_addrlen) == 0) {
                    fd = s;
                    break;
                }
                last_err = errno;
                ::close(s);
            }
            ::freeaddrinfo(res);
            if (fd < 0) {
                throw std::runtime_error("connect() failed to " + hp + ": " + std::string(std::strerror(last_err)));
            }
        } else {
            final_path = spec;
            tmp_path = spec + ".tmp";
            fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) throw std::runtime_error("open() failed for write: " + tmp_path);
        }
    }

    ~SeqWriter() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!is_sock && !finished && !tmp_path.empty()) {
            ::unlink(tmp_path.c_str());
        }
    }

    void write_raw_fd(const uint8_t* p, size_t n) {
        size_t done = 0;
        while (done < n) {
#ifdef MSG_NOSIGNAL
            constexpr int kSendFlags = MSG_NOSIGNAL;
#else
            constexpr int kSendFlags = 0;
#endif
            ssize_t r = is_sock ? ::send(fd, p + done, n - done, kSendFlags)
                                : ::write(fd, p + done, n - done);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("write/send failed: " + std::string(std::strerror(errno)));
            }
            if (r == 0) throw std::runtime_error("write/send returned 0 bytes");
            done += static_cast<size_t>(r);
        }
        total_written += n;
        if (!is_sock && total_written > fadvise_done + (256ULL * 1024 * 1024)) {
            uint64_t len = total_written - fadvise_done;
#ifdef __linux__
            // Flush dirty pages to NVMe BEFORE POSIX_FADV_DONTNEED (Linux ignores DONTNEED on dirty pages!)
            ::sync_file_range(fd, static_cast<off64_t>(fadvise_done), static_cast<off64_t>(len),
                              SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
#endif
#if defined(POSIX_FADV_DONTNEED)
            ::posix_fadvise(fd, static_cast<off_t>(fadvise_done), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#else
            (void)len;
#endif
            fadvise_done = total_written;
        }
    }

    void flush() {
        if (pos > 0) {
            write_raw_fd(buf.data(), pos);
            pos = 0;
        }
    }

    void write(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        if (pos + n <= buf.size()) {
            std::memcpy(buf.data() + pos, p, n);
            pos += n;
            return;
        }
        flush();
        if (n >= buf.size() / 2) {
            write_raw_fd(p, n);
        } else {
            std::memcpy(buf.data(), p, n);
            pos = n;
        }
    }

    uint64_t tell() const { return total_written + pos; }

    void pad_to(uint64_t target) {
        static const uint8_t zeros[4096] = {0};
        uint64_t cur = tell();
        if (target < cur) throw std::runtime_error("pad_to went backwards!");
        uint64_t rem = target - cur;
        while (rem > 0) {
            size_t c = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(zeros)));
            write(zeros, c);
            rem -= c;
        }
    }

    void finish() {
        flush();
        if (!is_sock && fd >= 0) {
            if (::fsync(fd) != 0) {
                throw std::runtime_error("fsync() failed on " + tmp_path + ": " + std::string(std::strerror(errno)));
            }
#if defined(POSIX_FADV_DONTNEED)
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
        if (fd >= 0) {
            int rc = ::close(fd);
            fd = -1;
            if (rc != 0) {
                throw std::runtime_error("close() failed: " + std::string(std::strerror(errno)));
            }
        }
        if (!is_sock) {
            if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                throw std::runtime_error("rename() failed from " + tmp_path + " to " + final_path + ": " +
                                         std::string(std::strerror(errno)));
            }
        }
        finished = true;
    }
};

struct SpkwInput {
    int fd = -1;
    SpkwHeader hdr{};
    std::string cfg_json;
    std::vector<SpkwTensorEntry> entries;
    std::unordered_map<std::string, size_t> name_to_idx;
    uint64_t fadvise_bytes = 0;

    explicit SpkwInput(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open: " + path);
        try {
            struct stat st{};
            if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SpkwHeader))) {
                throw std::runtime_error("Invalid/truncated SPKW file: " + path);
            }
            file_size = static_cast<uint64_t>(st.st_size);
            read_exact(0, &hdr, sizeof(hdr));
            if (std::memcmp(hdr.magic, "SPKW0001", 8) != 0 || hdr.version != 1) {
                throw std::runtime_error("Invalid SPKW header: " + path);
            }
            if (hdr.config_json_offset > file_size || hdr.config_json_len > file_size - hdr.config_json_offset) {
                throw std::runtime_error("SPKW config range out of bounds: " + path);
            }
            uint64_t tbl_bytes = static_cast<uint64_t>(hdr.n_tensors) * sizeof(SpkwTensorEntry);
            if (hdr.table_offset > file_size || tbl_bytes > file_size - hdr.table_offset) {
                throw std::runtime_error("SPKW table range out of bounds: " + path);
            }
            cfg_json.resize(hdr.config_json_len);
            if (hdr.config_json_len > 0) {
                read_exact(hdr.config_json_offset, cfg_json.data(), hdr.config_json_len);
            }
            entries.resize(hdr.n_tensors);
            if (tbl_bytes > 0) {
                read_exact(hdr.table_offset, entries.data(), tbl_bytes);
            }
            if (hdr.reserved != 0) {
                uint32_t crc = spark::spk_crc32_update(0, cfg_json.data(), cfg_json.size());
                crc = spark::spk_crc32_update(crc, entries.data(), tbl_bytes);
                uint32_t expected = spark::spk_crc32_nonzero(crc);
                if (hdr.reserved != expected) {
                    throw std::runtime_error("SPKW header CRC32 mismatch in: " + path);
                }
            }
            name_to_idx.reserve(hdr.n_tensors * 2);
            for (size_t i = 0; i < entries.size(); ++i) {
                std::string nm(entries[i].name, strnlen(entries[i].name, sizeof(entries[i].name)));
                name_to_idx.emplace(std::move(nm), i);
            }
        } catch (...) {
            if (fd >= 0) { ::close(fd); fd = -1; }
            throw;
        }
    }

    ~SpkwInput() { if (fd >= 0) ::close(fd); }

    uint64_t file_size = 0;

    void read_exact(uint64_t off, void* dst, size_t n) {
        if (off > file_size || n > file_size - off) {
            throw std::runtime_error("SPKW read out of bounds");
        }
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed: " + std::string(std::strerror(errno)));
            }
            if (r == 0) throw std::runtime_error("pread hit unexpected EOF");
            done += static_cast<size_t>(r);
        }
        fadvise_bytes += n;
        if (fadvise_bytes >= (512ULL * 1024 * 1024)) {
#if defined(POSIX_FADV_DONTNEED)
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            fadvise_bytes = 0;
        }
    }
};

struct ExpertKind {
    bool is_expert = false;
    bool is_w2 = false;  // false = w1/w3 (row-shard), true = w2 (col-shard)
};

ExpertKind classify_expert(const std::string& nm) {
    // Matches layers.<L>.ffn.experts.<E>.w{1,2,3}.weight or mtp.<M>.ffn.experts.<E>.w{1,2,3}.weight
    auto pos = nm.find(".ffn.experts.");
    if (pos == std::string::npos) return {};
    if (!(nm.rfind("layers.", 0) == 0 || nm.rfind("mtp.", 0) == 0)) return {};
    if (nm.ends_with(".w1.weight") || nm.ends_with(".w3.weight")) return {true, false};
    if (nm.ends_with(".w2.weight")) return {true, true};
    return {};
}

struct PlanItem {
    std::string name;
    int kind = 0;  // 0 = verbatim pair (in0->out0, in1->out1), 1 = expert slice from src_rank
    int src_rank = 0;
    size_t idx0 = 0;  // index in in0 (or src_rank for kind=1)
    size_t idx1 = 0;  // index in in1 (for kind=0)
    bool is_w2 = false;
    SpkwTensorEntry out0{};
    SpkwTensorEntry out1{};
};

void copy_blob(SpkwInput& in, uint64_t off, uint64_t bytes, SeqWriter& out, std::vector<uint8_t>& tmp) {
    if (bytes == 0 || off == 0) return;
    constexpr size_t CHUNK = 16ULL * 1024 * 1024;
    if (tmp.size() < CHUNK) tmp.resize(CHUNK);
    uint64_t done = 0;
    while (done < bytes) {
        size_t c = static_cast<size_t>(std::min<uint64_t>(CHUNK, bytes - done));
        in.read_exact(off + done, tmp.data(), c);
        out.write(tmp.data(), c);
        done += c;
    }
}

void slice_col_halves(SpkwInput& in, uint64_t off, uint64_t rows, uint64_t row_full,
                      SeqWriter& out0, SeqWriter& out1,
                      std::vector<uint8_t>& full_buf, std::vector<uint8_t>& h0, std::vector<uint8_t>& h1) {
    uint64_t row_half = row_full / 2;
    uint64_t total = rows * row_full;
    full_buf.resize(total);
    h0.resize(rows * row_half);
    h1.resize(rows * row_half);
    in.read_exact(off, full_buf.data(), total);
    for (uint64_t r = 0; r < rows; ++r) {
        const uint8_t* src = full_buf.data() + r * row_full;
        std::memcpy(h0.data() + r * row_half, src, row_half);
        std::memcpy(h1.data() + r * row_half, src + row_half, row_half);
    }
    out0.write(h0.data(), h0.size());
    out1.write(h1.data(), h1.size());
}

}  // namespace

int main(int argc, char** argv) try {
    std::string in0_path, in1_path, out0_spec, out1_spec;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing arg for " + a);
            return argv[++i];
        };
        if (a == "--in0") in0_path = next();
        else if (a == "--in1") in1_path = next();
        else if (a == "--out0") out0_spec = next();
        else if (a == "--out1") out1_spec = next();
        else throw std::runtime_error("Unknown arg: " + a);
    }
    if (in0_path.empty() || in1_path.empty() || out0_spec.empty() || out1_spec.empty()) {
        std::cerr << "Usage: repack_ep_to_tp --in0 <r0> --in1 <r1> --out0 <out0> --out1 <out1|tcp:host:port>\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    SpkwInput in0(in0_path);
    SpkwInput in1(in1_path);
    if (in0.hdr.world_size != 2 || in1.hdr.world_size != 2 || in0.hdr.rank != 0 || in1.hdr.rank != 1) {
        throw std::runtime_error("Inputs must be world_size=2 rank 0 and rank 1 .spkw files");
    }

    // Build deterministic ordered plan:
    //   1. Non-expert tensors in in0's order (paired with in1)
    //   2. Expert tensors from in0 in in0's offset order (sequential read!)
    //   3. Expert tensors from in1 in in1's offset order (sequential read!)
    std::vector<PlanItem> non_exp, exp_from_0, exp_from_1;
    for (size_t i = 0; i < in0.entries.size(); ++i) {
        const auto& e = in0.entries[i];
        std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
        auto ek = classify_expert(nm);
        if (!ek.is_expert) {
            auto it = in1.name_to_idx.find(nm);
            if (it == in1.name_to_idx.end()) throw std::runtime_error("Missing non-expert tensor in in1: " + nm);
            PlanItem pi;
            pi.name = nm; pi.kind = 0; pi.idx0 = i; pi.idx1 = it->second;
            pi.out0 = e; pi.out1 = in1.entries[it->second];
            non_exp.push_back(std::move(pi));
        } else {
            if (in1.name_to_idx.find(nm) != in1.name_to_idx.end()) {
                throw std::runtime_error(
                    "Expert tensor appears in both in0 and in1 (inputs already TP-sharded?): " + nm);
            }
            PlanItem pi;
            pi.name = nm; pi.kind = 1; pi.src_rank = 0; pi.idx0 = i; pi.is_w2 = ek.is_w2;
            exp_from_0.push_back(std::move(pi));
        }
    }
    for (size_t i = 0; i < in1.entries.size(); ++i) {
        const auto& e = in1.entries[i];
        std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
        auto ek = classify_expert(nm);
        if (!ek.is_expert) {
            if (in0.name_to_idx.find(nm) == in0.name_to_idx.end()) {
                throw std::runtime_error("Missing non-expert tensor in in0: " + nm);
            }
        } else if (in0.name_to_idx.find(nm) == in0.name_to_idx.end()) {
            PlanItem pi;
            pi.name = nm; pi.kind = 1; pi.src_rank = 1; pi.idx0 = i; pi.is_w2 = ek.is_w2;
            exp_from_1.push_back(std::move(pi));
        }
    }

    auto by_off0 = [&](const PlanItem& a, const PlanItem& b) { return in0.entries[a.idx0].data_offset < in0.entries[b.idx0].data_offset; };
    auto by_off1 = [&](const PlanItem& a, const PlanItem& b) { return in1.entries[a.idx0].data_offset < in1.entries[b.idx0].data_offset; };
    std::sort(exp_from_0.begin(), exp_from_0.end(), by_off0);
    std::sort(exp_from_1.begin(), exp_from_1.end(), by_off1);

    auto compute_expert_entries = [&](PlanItem& pi) {
        const auto& src = (pi.src_rank == 0) ? in0.entries[pi.idx0] : in1.entries[pi.idx0];
        if (src.ndims != 2 || src.shape[0] <= 0 || src.shape[1] <= 0) {
            throw std::runtime_error("Invalid 2D expert shape on " + pi.name);
        }
        pi.out0 = src;
        pi.out1 = src;
        uint64_t out_r = static_cast<uint64_t>(src.shape[0]);
        uint64_t in_c  = static_cast<uint64_t>(src.shape[1]);
        if (src.dtype == EXL3_TRELLIS) {
            uint64_t row_bits = (16ULL * src.bpw_x100) / 100ULL;
            if ((16ULL * src.bpw_x100) % 100ULL != 0 || (16ULL * row_bits) % 8ULL != 0) {
                throw std::runtime_error("Unsupported EXL3 bpw_x100 on " + pi.name);
            }
            uint64_t tb = (16ULL * row_bits) / 8ULL;
            if ((out_r % 16ULL) != 0 || (in_c % 16ULL) != 0) {
                throw std::runtime_error("EXL3 shape not divisible by 16 on " + pi.name);
            }
            uint64_t nt = out_r / 16ULL, kt = in_c / 16ULL;
            if (src.data_bytes != nt * kt * tb || src.scale_bytes != nt * kt * 2ULL) {
                throw std::runtime_error("EXL3 byte mismatch on " + pi.name);
            }
            if ((nt % 2) != 0 || (kt % 2) != 0) throw std::runtime_error("Odd tile count on " + pi.name);
            uint64_t db_h = src.data_bytes / 2ULL;
            uint64_t sb_h = src.scale_bytes / 2ULL;
            if (!pi.is_w2) {
                pi.out0.shape[0] = pi.out1.shape[0] = static_cast<int64_t>(out_r / 2ULL);
                uint64_t ab_h = (src.aux_bytes > 0) ? (out_r / 2ULL + in_c) : 0ULL;
                if (src.aux_bytes > 0 && src.aux_bytes != out_r + in_c) throw std::runtime_error("EXL3 aux mismatch on " + pi.name);
                pi.out0.aux_bytes = pi.out1.aux_bytes = ab_h;
            } else {
                pi.out0.shape[1] = pi.out1.shape[1] = static_cast<int64_t>(in_c / 2ULL);
                uint64_t ab_h = (src.aux_bytes > 0) ? (out_r + in_c / 2ULL) : 0ULL;
                if (src.aux_bytes > 0 && src.aux_bytes != out_r + in_c) throw std::runtime_error("EXL3 aux mismatch on " + pi.name);
                pi.out0.aux_bytes = pi.out1.aux_bytes = ab_h;
            }
            pi.out0.data_bytes = pi.out1.data_bytes = db_h;
            pi.out0.scale_bytes = pi.out1.scale_bytes = sb_h;
        } else if (src.dtype == MXFP4_UE8M0) {
            if ((out_r % 2) != 0 || (in_c % 64) != 0) throw std::runtime_error("MXFP4 shape indivisible on " + pi.name);
            uint64_t expect_db = out_r * (in_c / 2ULL);
            uint64_t expect_sb = out_r * (in_c / 32ULL);
            if (src.data_bytes != expect_db || src.scale_bytes != expect_sb) {
                throw std::runtime_error("MXFP4 byte mismatch on " + pi.name);
            }
            if (!pi.is_w2) {
                pi.out0.shape[0] = pi.out1.shape[0] = static_cast<int64_t>(out_r / 2ULL);
            } else {
                pi.out0.shape[1] = pi.out1.shape[1] = static_cast<int64_t>(in_c / 2ULL);
            }
            pi.out0.data_bytes = pi.out1.data_bytes = src.data_bytes / 2ULL;
            pi.out0.scale_bytes = pi.out1.scale_bytes = src.scale_bytes / 2ULL;
            pi.out0.aux_bytes = pi.out1.aux_bytes = 0;
        } else {
            throw std::runtime_error("Unsupported expert dtype on " + pi.name);
        }
    };
    for (auto& pi : exp_from_0) compute_expert_entries(pi);
    for (auto& pi : exp_from_1) compute_expert_entries(pi);

    std::vector<PlanItem> plan;
    plan.reserve(non_exp.size() + exp_from_0.size() + exp_from_1.size());
    for (auto& x : non_exp) plan.push_back(std::move(x));
    for (auto& x : exp_from_0) plan.push_back(std::move(x));
    for (auto& x : exp_from_1) plan.push_back(std::move(x));

    SpkwHeader h0 = in0.hdr, h1 = in1.hdr;
    h0.n_tensors = h1.n_tensors = static_cast<uint32_t>(plan.size());
    h0.config_json_offset = h1.config_json_offset = sizeof(SpkwHeader);
    h0.config_json_len = in0.cfg_json.size();
    h1.config_json_len = in1.cfg_json.size();
    h0.table_offset = align4k(sizeof(SpkwHeader) + in0.cfg_json.size());
    h1.table_offset = align4k(sizeof(SpkwHeader) + in1.cfg_json.size());
    uint64_t tbl_bytes = plan.size() * sizeof(SpkwTensorEntry);
    h0.data_offset = align4k(h0.table_offset + tbl_bytes);
    h1.data_offset = align4k(h1.table_offset + tbl_bytes);

    auto assign_offs = [](uint64_t& cur, SpkwTensorEntry& e) {
        if (e.data_bytes > 0) { cur = align4k(cur); e.data_offset = cur; cur += e.data_bytes; } else e.data_offset = 0;
        if (e.scale_bytes > 0) { cur = align4k(cur); e.scale_offset = cur; cur += e.scale_bytes; } else e.scale_offset = 0;
        if (e.aux_bytes > 0) { cur = align4k(cur); e.aux_offset = cur; cur += e.aux_bytes; } else e.aux_offset = 0;
    };
    uint64_t cur0 = h0.data_offset, cur1 = h1.data_offset;
    std::vector<SpkwTensorEntry> out0_entries(plan.size());
    std::vector<SpkwTensorEntry> out1_entries(plan.size());
    for (size_t i = 0; i < plan.size(); ++i) {
        assign_offs(cur0, plan[i].out0);
        assign_offs(cur1, plan[i].out1);
        out0_entries[i] = plan[i].out0;
        out1_entries[i] = plan[i].out1;
    }
    uint64_t total0 = align4k(cur0), total1 = align4k(cur1);
    constexpr uint64_t kMaxRankBytes = 103ULL * 1024 * 1024 * 1024;
    if (total0 > kMaxRankBytes || total1 > kMaxRankBytes) {
        throw std::runtime_error("Repacked per-rank .spkw exceeds 103 GiB memory budget!");
    }

    h0.reserved = spark::spk_crc32_nonzero(
        spark::spk_crc32_update(
            spark::spk_crc32_update(0, in0.cfg_json.data(), in0.cfg_json.size()),
            out0_entries.data(),
            tbl_bytes));
    h1.reserved = spark::spk_crc32_nonzero(
        spark::spk_crc32_update(
            spark::spk_crc32_update(0, in1.cfg_json.data(), in1.cfg_json.size()),
            out1_entries.data(),
            tbl_bytes));

    std::cout << "[repack] non_exp=" << non_exp.size()
              << " exp_from_0=" << exp_from_0.size()
              << " exp_from_1=" << exp_from_1.size()
              << " total_tensors=" << plan.size()
              << " out0=" << (total0 / (1024.0 * 1024.0 * 1024.0)) << " GiB"
              << " out1=" << (total1 / (1024.0 * 1024.0 * 1024.0)) << " GiB\n" << std::flush;

    SeqWriter out0(out0_spec);
    SeqWriter out1(out1_spec);

    // Emit headers, configs, and tensor tables
    out0.write(&h0, sizeof(h0));
    out0.write(in0.cfg_json.data(), in0.cfg_json.size());
    out0.pad_to(h0.table_offset);
    if (tbl_bytes > 0) out0.write(out0_entries.data(), tbl_bytes);
    out0.pad_to(h0.data_offset);

    out1.write(&h1, sizeof(h1));
    out1.write(in1.cfg_json.data(), in1.cfg_json.size());
    out1.pad_to(h1.table_offset);
    if (tbl_bytes > 0) out1.write(out1_entries.data(), tbl_bytes);
    out1.pad_to(h1.data_offset);

    std::vector<uint8_t> tmp, full_buf, hb0, hb1;
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& pi = plan[i];
        if (pi.kind == 0) {
            const auto& e0 = in0.entries[pi.idx0];
            const auto& e1 = in1.entries[pi.idx1];
            if (pi.out0.data_bytes) { out0.pad_to(pi.out0.data_offset); copy_blob(in0, e0.data_offset, e0.data_bytes, out0, tmp); }
            if (pi.out0.scale_bytes) { out0.pad_to(pi.out0.scale_offset); copy_blob(in0, e0.scale_offset, e0.scale_bytes, out0, tmp); }
            if (pi.out0.aux_bytes) { out0.pad_to(pi.out0.aux_offset); copy_blob(in0, e0.aux_offset, e0.aux_bytes, out0, tmp); }

            if (pi.out1.data_bytes) { out1.pad_to(pi.out1.data_offset); copy_blob(in1, e1.data_offset, e1.data_bytes, out1, tmp); }
            if (pi.out1.scale_bytes) { out1.pad_to(pi.out1.scale_offset); copy_blob(in1, e1.scale_offset, e1.scale_bytes, out1, tmp); }
            if (pi.out1.aux_bytes) { out1.pad_to(pi.out1.aux_offset); copy_blob(in1, e1.aux_offset, e1.aux_bytes, out1, tmp); }
        } else {
            SpkwInput& src_in = (pi.src_rank == 0) ? in0 : in1;
            const auto& se = src_in.entries[pi.idx0];
            uint64_t out_r = static_cast<uint64_t>(se.shape[0]);
            uint64_t in_c  = static_cast<uint64_t>(se.shape[1]);
            out0.pad_to(pi.out0.data_offset);
            out1.pad_to(pi.out1.data_offset);
            if (!pi.is_w2) {
                uint64_t db_h = se.data_bytes / 2ULL;
                full_buf.resize(se.data_bytes);
                src_in.read_exact(se.data_offset, full_buf.data(), se.data_bytes);
                out0.write(full_buf.data(), db_h);
                out1.write(full_buf.data() + db_h, db_h);
            } else if (se.dtype == EXL3_TRELLIS) {
                uint64_t tb = (16ULL * ((16ULL * se.bpw_x100) / 100ULL)) / 8ULL;
                slice_col_halves(src_in, se.data_offset, out_r / 16ULL, (in_c / 16ULL) * tb, out0, out1, full_buf, hb0, hb1);
            } else {
                slice_col_halves(src_in, se.data_offset, out_r, in_c / 2ULL, out0, out1, full_buf, hb0, hb1);
            }

            if (pi.out0.scale_bytes > 0) {
                out0.pad_to(pi.out0.scale_offset);
                out1.pad_to(pi.out1.scale_offset);
                if (!pi.is_w2) {
                    uint64_t sb_h = se.scale_bytes / 2ULL;
                    full_buf.resize(se.scale_bytes);
                    src_in.read_exact(se.scale_offset, full_buf.data(), se.scale_bytes);
                    out0.write(full_buf.data(), sb_h);
                    out1.write(full_buf.data() + sb_h, sb_h);
                } else if (se.dtype == EXL3_TRELLIS) {
                    slice_col_halves(src_in, se.scale_offset, out_r / 16ULL, (in_c / 16ULL) * 2ULL, out0, out1, full_buf, hb0, hb1);
                } else {
                    slice_col_halves(src_in, se.scale_offset, out_r, in_c / 32ULL, out0, out1, full_buf, hb0, hb1);
                }
            }

            if (pi.out0.aux_bytes > 0) {
                out0.pad_to(pi.out0.aux_offset);
                out1.pad_to(pi.out1.aux_offset);
                full_buf.resize(se.aux_bytes);
                src_in.read_exact(se.aux_offset, full_buf.data(), se.aux_bytes);
                const uint8_t* su = full_buf.data();
                const uint8_t* sv = su + out_r;
                if (!pi.is_w2) {
                    out0.write(su, out_r / 2ULL); out0.write(sv, in_c);
                    out1.write(su + out_r / 2ULL, out_r / 2ULL); out1.write(sv, in_c);
                } else {
                    out0.write(su, out_r); out0.write(sv, in_c / 2ULL);
                    out1.write(su, out_r); out1.write(sv + in_c / 2ULL, in_c / 2ULL);
                }
            }
        }
        if ((i + 1) % 8000 == 0 || i + 1 == plan.size()) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double gib = out0.tell() / (1024.0 * 1024.0 * 1024.0);
            std::cout << "[repack] " << (i + 1) << "/" << plan.size()
                      << " (" << gib << " GiB/rank, " << sec << " s, "
                      << (gib * 2.0 / std::max(0.01, sec)) << " GiB/s combined)\n" << std::flush;
        }
    }
    out0.pad_to(total0);
    out1.pad_to(total1);
    if (out0.tell() != total0 || out1.tell() != total1) {
        throw std::runtime_error("Final size mismatch!");
    }
    out0.finish();
    out1.finish();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[repack] DONE in " << sec << " s! out0=" << total0 << " B, out1=" << total1 << " B\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[repack] ERROR: " << e.what() << "\n";
    return 1;
}
