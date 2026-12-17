#include "spark/config.hpp"
#include "spark/engram.hpp"
#include "spark/spkw_format.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace spark;

namespace {

uint64_t align4k(uint64_t x) { return (x + 4095ULL) & ~4095ULL; }

int test_spke_and_hasher() {
    const std::string path = "/tmp/spark_test_engram.spke";
    const uint64_t n_rows = 128;
    const uint32_t head_dim = 256, blk = 32, stride = 264;

    SpkeHeader hdr{};
    std::memcpy(hdr.magic, SPKE_MAGIC, 8);
    hdr.version = 1;
    hdr.layer_id = 1;
    hdr.num_embeddings = n_rows;
    hdr.head_dim = head_dim;
    hdr.block_size = blk;
    hdr.row_stride = stride;
    hdr.data_offset = 4096;

    std::vector<uint8_t> file_buf(4096 + n_rows * stride, 0);
    std::memcpy(file_buf.data(), &hdr, sizeof(hdr));
    // Fill row 7 with FP8 1.0 (0x38 in E4M3FN) and UE8M0 scale 2.0 (128)
    uint8_t* row7 = file_buf.data() + 4096 + 7 * stride;
    std::memset(row7, 0x38, head_dim);
    std::memset(row7 + head_dim, 128, head_dim / blk);

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(file_buf.data()), file_buf.size());
    ofs.close();

    EngramTableNVMe tbl;
    tbl.open(path, 64);
    int64_t idx = 7;
    std::vector<float> out(head_dim, 0.0f);
    tbl.lookup_f32(&idx, 1, out.data());
    for (int i = 0; i < 256; ++i) {
        if (!(std::abs(out[i] - 2.0f) <= 1e-4f)) {
            std::cerr << "FAIL: Engram lookup mismatch at " << i << ": " << out[i] << "\n";
            return 1;
        }
    }

    // Negative / out-of-range keys must return zeros without poisoning valid cached row 7
    int64_t bad_keys[2] = {-1, static_cast<int64_t>(n_rows + 5)};
    std::vector<float> bad_out(2 * head_dim, 99.0f);
    tbl.lookup_f32(bad_keys, 2, bad_out.data());
    for (float v : bad_out) {
        if (v != 0.0f) {
            std::cerr << "FAIL: Engram OOB key did not zero output: " << v << "\n";
            return 1;
        }
    }
    // Re-query row 7 -> must remain cleanly cached and return exact 2.0f
    std::fill(out.begin(), out.end(), 0.0f);
    tbl.lookup_f32(&idx, 1, out.data());
    if (!(std::abs(out[0] - 2.0f) <= 1e-4f) || !(std::abs(out[255] - 2.0f) <= 1e-4f)) {
        std::cerr << "FAIL: Engram cached row 7 lookup failed after OOB keys\n";
        return 1;
    }

    ModelConfig cfg;
    cfg.vocab_size = 1024;
    cfg.engram_vocab_size = 100;
    cfg.engram_compressed_vocab_size = 512;
    EngramHasher hasher;
    hasher.init_default(cfg);
    std::vector<int32_t> hist = {5, 10, 15, 20, 25};
    std::vector<int64_t> hashes;
    hasher.compute_hashes(0, hist, 0, 5, hashes);
    if (hashes.size() != 5 * 24) {
        std::cerr << "FAIL: unexpected Engram hash size\n";
        return 1;
    }
    std::cout << "[PASS] test_spke_and_hasher\n";
    return 0;
}

int test_spkw_and_spko_overlay() {
    const std::string spkw_path = "/tmp/spark_test_model.spkw";
    const std::string spko_path = "/tmp/spark_test_overlay.spko";

    ModelConfig cfg;
    cfg.hidden_size = 64;
    cfg.num_hidden_layers = 1;
    std::string cfg_json = cfg.to_json_string();

    // Write a .spkw with rank 1 of world_size 2 holding half-columns of wo_b [64, 32]
    SpkwHeader hdr{};
    std::memcpy(hdr.magic, SPKW_MAGIC, 8);
    hdr.version = 1;
    hdr.world_size = 2;
    hdr.rank = 1;
    hdr.parallel_mode = static_cast<uint32_t>(ParallelMode::TP_EP_2X);
    hdr.n_tensors = 1;
    hdr.config_json_offset = sizeof(SpkwHeader);
    hdr.config_json_len = cfg_json.size();
    hdr.table_offset = align4k(hdr.config_json_offset + hdr.config_json_len);
    hdr.data_offset = align4k(hdr.table_offset + sizeof(SpkwTensorEntry));

    SpkwTensorEntry ent{};
    std::strncpy(ent.name, "layers.0.attn.wo_b.weight", sizeof(ent.name) - 1);
    ent.dtype = static_cast<uint32_t>(TensorDType::FP32);
    ent.ndims = 2;
    ent.shape[0] = 64;
    ent.shape[1] = 32;  // Rank 1 owns cols 32..63
    ent.data_offset = hdr.data_offset;
    ent.data_bytes = 64 * 32 * sizeof(float);

    std::vector<uint8_t> spkw_buf(hdr.data_offset + ent.data_bytes, 0);
    std::memcpy(spkw_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(spkw_buf.data() + hdr.config_json_offset, cfg_json.data(), cfg_json.size());
    std::memcpy(spkw_buf.data() + hdr.table_offset, &ent, sizeof(ent));
    std::ofstream(spkw_path, std::ios::binary).write(reinterpret_cast<const char*>(spkw_buf.data()), spkw_buf.size());

    // Write full-width .spko overlay [64, 64] where col 32..63 == 7.5f and col 0..31 == 1.0f
    SpkoHeader oh{};
    std::memcpy(oh.magic, SPKO_MAGIC, 8);
    oh.version = 1;
    oh.n_tensors = 1;
    oh.meta_json_offset = sizeof(SpkoHeader);
    oh.meta_json_len = 2;  // "{}"
    oh.table_offset = align4k(oh.meta_json_offset + oh.meta_json_len);
    oh.data_offset = align4k(oh.table_offset + sizeof(SpkwTensorEntry));

    SpkwTensorEntry oent{};
    std::strncpy(oent.name, "layers.0.attn.wo_b.weight", sizeof(oent.name) - 1);
    oent.dtype = static_cast<uint32_t>(TensorDType::FP32);
    oent.ndims = 2;
    oent.shape[0] = 64;
    oent.shape[1] = 64;
    oent.data_offset = oh.data_offset;
    oent.data_bytes = 64 * 64 * sizeof(float);

    std::vector<uint8_t> spko_buf(oh.data_offset + oent.data_bytes, 0);
    std::memcpy(spko_buf.data(), &oh, sizeof(oh));
    std::memcpy(spko_buf.data() + oh.meta_json_offset, "{}", 2);
    std::memcpy(spko_buf.data() + oh.table_offset, &oent, sizeof(oent));
    float* ov = reinterpret_cast<float*>(spko_buf.data() + oh.data_offset);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 64; ++c) ov[r * 64 + c] = (c < 32) ? 1.0f : 7.5f;
    }
    std::ofstream(spko_path, std::ios::binary).write(reinterpret_cast<const char*>(spko_buf.data()), spko_buf.size());

    WeightStore ws;
    ws.load_spkw(spkw_path, false);
    ws.apply_overlay(spko_path, false);
    const auto& t = ws.get("layers.0.attn.wo_b.weight");
    const float* got = static_cast<const float*>(t.data);
    for (int i = 0; i < 64 * 32; ++i) {
        if (!(std::abs(got[i] - 7.5f) <= 1e-5f)) {
            std::cerr << "FAIL: TP=2 column-sliced overlay value mismatch: " << got[i] << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] test_spkw_and_spko_overlay (rank-1 TP=2 column slice verified)\n";
    return 0;
}

int test_spkw_bounds_and_mxfp8_overlay() {
    // 1. Truncated .spkw must be rejected cleanly
    {
        const std::string bad_path = "/tmp/spark_test_trunc.spkw";
        std::ofstream(bad_path, std::ios::binary).write("SPKW0001", 8);
        bool caught = false;
        try {
            WeightStore ws;
            ws.load_spkw(bad_path, false);
        } catch (const std::exception&) {
            caught = true;
        }
        if (!caught) {
            std::cerr << "FAIL: truncated .spkw was not rejected\n";
            return 1;
        }
    }

    // 2. MXFP8 .spko TP=2 column-slicing on rank 1 (both FP8 data and UE8M0 scales)
    {
        const std::string spkw_path = "/tmp/spark_test_mxfp8.spkw";
        const std::string spko_path = "/tmp/spark_test_mxfp8_ov.spko";
        ModelConfig cfg;
        cfg.hidden_size = 64;
        cfg.num_hidden_layers = 1;
        std::string cfg_json = cfg.to_json_string();

        // Base .spkw: rank 1 of world_size 2, wo_b [64, 64] (half of full [64, 128])
        SpkwHeader hdr{};
        std::memcpy(hdr.magic, SPKW_MAGIC, 8);
        hdr.version = 1;
        hdr.world_size = 2;
        hdr.rank = 1;
        hdr.parallel_mode = static_cast<uint32_t>(ParallelMode::TP_EP_2X);
        hdr.n_tensors = 1;
        hdr.config_json_offset = sizeof(SpkwHeader);
        hdr.config_json_len = cfg_json.size();
        hdr.table_offset = align4k(hdr.config_json_offset + hdr.config_json_len);
        hdr.data_offset = align4k(hdr.table_offset + sizeof(SpkwTensorEntry));

        SpkwTensorEntry ent{};
        std::strncpy(ent.name, "layers.0.attn.wo_b.weight", sizeof(ent.name) - 1);
        ent.dtype = static_cast<uint32_t>(TensorDType::MXFP8_UE8M0);
        ent.ndims = 2;
        ent.shape[0] = 64;
        ent.shape[1] = 64;
        ent.data_offset = hdr.data_offset;
        ent.data_bytes = 64 * 64;
        ent.scale_offset = align4k(ent.data_offset + ent.data_bytes);
        ent.scale_bytes = (64 / 32) * (64 / 32);  // MXFP8 uses 32x32 block scales

        std::vector<uint8_t> spkw_buf(ent.scale_offset + ent.scale_bytes, 0);
        std::memcpy(spkw_buf.data(), &hdr, sizeof(hdr));
        std::memcpy(spkw_buf.data() + hdr.config_json_offset, cfg_json.data(), cfg_json.size());
        std::memcpy(spkw_buf.data() + hdr.table_offset, &ent, sizeof(ent));
        std::ofstream(spkw_path, std::ios::binary).write(reinterpret_cast<const char*>(spkw_buf.data()), spkw_buf.size());

        // Overlay .spko: full [64, 128] MXFP8 where cols 0..63 = 0x11 / scale 120, cols 64..127 = 0x38 / scale 129
        SpkoHeader oh{};
        std::memcpy(oh.magic, SPKO_MAGIC, 8);
        oh.version = 1;
        oh.n_tensors = 1;
        oh.meta_json_offset = sizeof(SpkoHeader);
        oh.meta_json_len = 2;
        oh.table_offset = align4k(oh.meta_json_offset + oh.meta_json_len);
        oh.data_offset = align4k(oh.table_offset + sizeof(SpkwTensorEntry));

        SpkwTensorEntry oent{};
        std::strncpy(oent.name, "layers.0.attn.wo_b.weight", sizeof(oent.name) - 1);
        oent.dtype = static_cast<uint32_t>(TensorDType::MXFP8_UE8M0);
        oent.ndims = 2;
        oent.shape[0] = 64;
        oent.shape[1] = 128;
        oent.data_offset = oh.data_offset;
        oent.data_bytes = 64 * 128;
        oent.scale_offset = align4k(oent.data_offset + oent.data_bytes);
        oent.scale_bytes = (64 / 32) * (128 / 32);

        std::vector<uint8_t> spko_buf(oent.scale_offset + oent.scale_bytes, 0);
        std::memcpy(spko_buf.data(), &oh, sizeof(oh));
        std::memcpy(spko_buf.data() + oh.meta_json_offset, "{}", 2);
        std::memcpy(spko_buf.data() + oh.table_offset, &oent, sizeof(oent));
        for (int r = 0; r < 64; ++r) {
            std::memset(spko_buf.data() + oent.data_offset + r * 128, 0x11, 64);
            std::memset(spko_buf.data() + oent.data_offset + r * 128 + 64, 0x38, 64);
        }
        for (int rb = 0; rb < 64 / 32; ++rb) {
            std::memset(spko_buf.data() + oent.scale_offset + rb * 4, 120, 2);
            std::memset(spko_buf.data() + oent.scale_offset + rb * 4 + 2, 129, 2);
        }
        std::ofstream(spko_path, std::ios::binary).write(reinterpret_cast<const char*>(spko_buf.data()), spko_buf.size());

        WeightStore ws;
        ws.load_spkw(spkw_path, false);
        ws.apply_overlay(spko_path, false);
        const auto& t = ws.get("layers.0.attn.wo_b.weight");
        if (t.dtype != TensorDType::MXFP8_UE8M0 || t.shape[0] != 64 || t.shape[1] != 64 || t.scale_bytes != 4) {
            std::cerr << "FAIL: MXFP8 overlay metadata mismatch\n";
            return 1;
        }
        const auto* dp = static_cast<const uint8_t*>(t.data);
        const auto* sp = static_cast<const uint8_t*>(t.scale);
        for (int i = 0; i < 64 * 64; ++i) {
            if (dp[i] != 0x38) {
                std::cerr << "FAIL: MXFP8 overlay data mismatch at " << i << "\n";
                return 1;
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (sp[i] != 129) {
                std::cerr << "FAIL: MXFP8 overlay scale mismatch at " << i << "\n";
                return 1;
            }
        }

        // 3. Reject .spko overlay violating KL guard (kl_divergence > 0.02)
        {
            const std::string bad_kl_path = "/tmp/spark_test_bad_kl.spko";
            const std::string bad_meta = "{\"kl_divergence\":0.05}";
            SpkoHeader bh = oh;
            bh.meta_json_offset = sizeof(SpkoHeader);
            bh.meta_json_len = bad_meta.size();
            bh.table_offset = align4k(bh.meta_json_offset + bh.meta_json_len);
            bh.data_offset = align4k(bh.table_offset + sizeof(SpkwTensorEntry));
            SpkwTensorEntry be = oent;
            be.data_offset = bh.data_offset;
            be.scale_offset = align4k(be.data_offset + be.data_bytes);
            std::vector<uint8_t> buf(be.scale_offset + be.scale_bytes, 0);
            std::memcpy(buf.data(), &bh, sizeof(bh));
            std::memcpy(buf.data() + bh.meta_json_offset, bad_meta.data(), bad_meta.size());
            std::memcpy(buf.data() + bh.table_offset, &be, sizeof(be));
            std::ofstream(bad_kl_path, std::ios::binary).write(reinterpret_cast<const char*>(buf.data()), buf.size());
            bool rejected = false;
            try {
                WeightStore ws2;
                ws2.load_spkw(spkw_path, false);
                ws2.apply_overlay(bad_kl_path, false);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected) {
                std::cerr << "FAIL: .spko with kl_divergence=0.05 (>0.02) was not rejected\n";
                return 1;
            }
        }

        // 4. Reject .spko overlay targeting forbidden mtp.* tensor
        {
            const std::string bad_t_path = "/tmp/spark_test_bad_tensor.spko";
            SpkoHeader bh = oh;
            SpkwTensorEntry be = oent;
            std::memset(be.name, 0, sizeof(be.name));
            std::strncpy(be.name, "mtp.0.attn.wo_b.weight", sizeof(be.name) - 1);
            std::vector<uint8_t> buf(be.scale_offset + be.scale_bytes, 0);
            std::memcpy(buf.data(), &bh, sizeof(bh));
            std::memcpy(buf.data() + bh.meta_json_offset, "{}", 2);
            std::memcpy(buf.data() + bh.table_offset, &be, sizeof(be));
            std::ofstream(bad_t_path, std::ios::binary).write(reinterpret_cast<const char*>(buf.data()), buf.size());
            bool rejected = false;
            try {
                WeightStore ws2;
                ws2.load_spkw(spkw_path, false);
                ws2.apply_overlay(bad_t_path, false);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected) {
                std::cerr << "FAIL: .spko targeting forbidden mtp.* tensor was not rejected\n";
                return 1;
            }
        }
    }
    std::cout << "[PASS] test_spkw_bounds_and_mxfp8_overlay (incl. KL<=0.02 & allowlist guards)\n";
    return 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= test_spke_and_hasher();
    rc |= test_spkw_and_spko_overlay();
    rc |= test_spkw_bounds_and_mxfp8_overlay();
    if (rc == 0) std::cout << "ALL SPKW & ENGRAM TESTS PASSED!\n";
    return rc;
}
