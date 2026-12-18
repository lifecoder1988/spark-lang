#include "spark/config.hpp"
#include "spark/engram.hpp"
#include "spark/spkw_format.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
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

    // Regression test: unaligned .spke tail page with single-row (n == 1) serial lookup
    // File size = 4096 + 17 * 264 = 8584 (not 4096-aligned -> direct_limit_ = 8192).
    // Row 15 [8056..8320) straddles 8192, and row 16 [8320..8584) lies strictly inside the tail!
    {
        const std::string tail_path = "/tmp/spark_test_engram_unaligned_tail.spke";
        const uint64_t tail_rows = 17;
        SpkeHeader thdr = hdr;
        thdr.num_embeddings = tail_rows;
        std::vector<uint8_t> tbuf(4096 + tail_rows * stride, 0);
        std::memcpy(tbuf.data(), &thdr, sizeof(thdr));
        for (uint64_t r : {uint64_t(15), uint64_t(16)}) {
            uint8_t* rp = tbuf.data() + 4096 + r * stride;
            std::memset(rp, 0x38, head_dim);            // FP8 1.0
            std::memset(rp + head_dim, 128, head_dim / blk);  // UE8M0 2.0 -> 2.0f
        }
        std::ofstream tofs(tail_path, std::ios::binary);
        tofs.write(reinterpret_cast<const char*>(tbuf.data()), tbuf.size());
        tofs.close();

        EngramTableNVMe tail_tbl;
        tail_tbl.open(tail_path, 4);
        for (int64_t r : {int64_t(15), int64_t(16)}) {
            std::vector<float> tout(head_dim, -1.0f);
            tail_tbl.lookup_f32(&r, 1, tout.data());  // n == 1 exercises serial path!
            for (int i = 0; i < 256; ++i) {
                if (!(std::abs(tout[i] - 2.0f) <= 1e-4f)) {
                    std::cerr << "FAIL: Unaligned tail Engram n=1 lookup failed on row " << r
                              << " at dim " << i << ": got " << tout[i] << "\n";
                    return 1;
                }
            }
        }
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
    const std::string ok_meta = "{\"kl_divergence\":0.005}";
    SpkoHeader oh{};
    std::memcpy(oh.magic, SPKO_MAGIC, 8);
    oh.version = 1;
    oh.n_tensors = 1;
    oh.meta_json_offset = sizeof(SpkoHeader);
    oh.meta_json_len = ok_meta.size();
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

    oh.reserved[0] = spk_crc32_nonzero(
        spk_crc32_update(spk_crc32_update(0u, ok_meta.data(), ok_meta.size()), &oent, sizeof(oent)));

    std::vector<uint8_t> spko_buf(oh.data_offset + oent.data_bytes, 0);
    std::memcpy(spko_buf.data(), &oh, sizeof(oh));
    std::memcpy(spko_buf.data() + oh.meta_json_offset, ok_meta.data(), ok_meta.size());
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
        const std::string ok_meta = "{\"kl_divergence\":0.004}";
        SpkoHeader oh{};
        std::memcpy(oh.magic, SPKO_MAGIC, 8);
        oh.version = 1;
        oh.n_tensors = 1;
        oh.meta_json_offset = sizeof(SpkoHeader);
        oh.meta_json_len = ok_meta.size();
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
        std::memcpy(spko_buf.data() + oh.meta_json_offset, ok_meta.data(), ok_meta.size());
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

        // 3b. Reject .spko overlay missing kl_divergence ("{}") or null unless allow_unverified_kl=true
        for (const std::string& unverified_meta : {std::string("{}"), std::string("{\"kl_divergence\":null}")}) {
            const std::string unv_path = "/tmp/spark_test_unverified_kl.spko";
            SpkoHeader uh = oh;
            uh.meta_json_offset = sizeof(SpkoHeader);
            uh.meta_json_len = unverified_meta.size();
            uh.table_offset = align4k(uh.meta_json_offset + uh.meta_json_len);
            uh.data_offset = align4k(uh.table_offset + sizeof(SpkwTensorEntry));
            SpkwTensorEntry ue = oent;
            ue.data_offset = uh.data_offset;
            ue.scale_offset = align4k(ue.data_offset + ue.data_bytes);
            std::vector<uint8_t> buf(ue.scale_offset + ue.scale_bytes, 0);
            std::memcpy(buf.data(), &uh, sizeof(uh));
            std::memcpy(buf.data() + uh.meta_json_offset, unverified_meta.data(), unverified_meta.size());
            std::memcpy(buf.data() + uh.table_offset, &ue, sizeof(ue));
            std::ofstream(unv_path, std::ios::binary).write(reinterpret_cast<const char*>(buf.data()), buf.size());
            bool rejected = false;
            try {
                WeightStore ws_strict;
                ws_strict.load_spkw(spkw_path, false);
                ws_strict.apply_overlay(unv_path, false);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected) {
                std::cerr << "FAIL: .spko with meta=" << unverified_meta << " was not rejected by default\n";
                return 1;
            }
            // Explicit allow_unverified_kl=true override must succeed
            WeightStore ws_allow;
            ws_allow.load_spkw(spkw_path, false);
            ws_allow.apply_overlay(unv_path, false, /*allow_unverified_kl=*/true);
        }

        // 3c. Zero-allocation in-place GPU slab .spko fusion + IEEE CRC-32 corruption detection
        {
            WeightStore ws_gpu;
            ws_gpu.load_spkw(spkw_path, true);
            const size_t before_bytes = ws_gpu.total_mapped_bytes();
            const void* before_ptr = ws_gpu.get("layers.0.attn.wo_b.weight").data;
            ws_gpu.apply_overlay(spko_path, true);
            if (ws_gpu.total_mapped_bytes() != before_bytes ||
                ws_gpu.get("layers.0.attn.wo_b.weight").data != before_ptr) {
                std::cerr << "FAIL: GPU slab .spko overlay allocated extra memory instead of in-place overwrite ("
                          << before_bytes << " -> " << ws_gpu.total_mapped_bytes() << ")\n";
                return 1;
            }

            // Write CRC32-protected .spkw, verify valid load, then corrupt 1 byte in table and verify rejection!
            const std::string crc_spkw = "/tmp/spark_test_crc.spkw";
            SpkwHeader ch = hdr;
            uint32_t crc = spk_crc32_update(0u, cfg_json.data(), cfg_json.size());
            crc = spk_crc32_update(crc, &ent, sizeof(ent));
            ch.reserved = spk_crc32_nonzero(crc);
            std::vector<uint8_t> cbuf = spkw_buf;
            std::memcpy(cbuf.data(), &ch, sizeof(ch));
            std::ofstream(crc_spkw, std::ios::binary).write(reinterpret_cast<const char*>(cbuf.data()), cbuf.size());
            {
                WeightStore ws_crc_ok;
                ws_crc_ok.load_spkw(crc_spkw, false);
            }
            cbuf[ch.table_offset + 4] ^= 0x01u;  // 1-bit corruption in tensor name
            std::ofstream(crc_spkw, std::ios::binary).write(reinterpret_cast<const char*>(cbuf.data()), cbuf.size());
            bool crc_caught = false;
            try {
                WeightStore ws_crc_bad;
                ws_crc_bad.load_spkw(crc_spkw, false);
            } catch (const std::exception&) {
                crc_caught = true;
            }
            if (!crc_caught) {
                std::cerr << "FAIL: 1-bit corrupted .spkw table was not caught by CRC32\n";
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
            std::memcpy(buf.data() + bh.meta_json_offset, ok_meta.data(), ok_meta.size());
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

int test_ep3x_uneven_attn_and_engram_sharding() {
    // Verify EP_3X (world_size=3) load-time uneven 3/3/2 Attention sharding (24/24/16 heads),
    // untouched indexer.wq_b, 3-way Engram wkv column sharding, and uneven .spko wo_b overlay!
    ModelConfig cfg;
    cfg.hidden_size = 64;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 64;
    cfg.o_groups = 8;
    cfg.head_dim = 32;
    cfg.o_lora_rank = 32;
    cfg.engram_max_ngram_size = 4;  // 3 n-gram orders
    cfg.engram_n_heads = 2;         // 6 hash cols (divisible by 3)
    cfg.engram_head_dim = 32;       // full_in = 192 -> 64 per rank
    const std::string cfg_json = cfg.to_json_string();

    const int full_wqb_r = cfg.num_attention_heads * cfg.head_dim;  // 2048 -> 768 / 768 / 512
    const int full_wo_d  = cfg.o_groups * cfg.o_lora_rank;          // 256  -> 96 / 96 / 64
    const int full_eng_c = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim;  // 192 -> 64/64/64

    // Build shared full-width .spko overlay for layers.0.attn.wo_b.weight [64, 256]
    const std::string spko_path = "/tmp/spark_test_ep3x_ov.spko";
    {
        const std::string ok_meta = "{\"kl_divergence\":0.003}";
        SpkoHeader oh{};
        std::memcpy(oh.magic, SPKO_MAGIC, 8);
        oh.version = 1;
        oh.n_tensors = 1;
        oh.meta_json_offset = sizeof(SpkoHeader);
        oh.meta_json_len = ok_meta.size();
        oh.table_offset = align4k(oh.meta_json_offset + oh.meta_json_len);
        oh.data_offset = align4k(oh.table_offset + sizeof(SpkwTensorEntry));

        SpkwTensorEntry oe{};
        std::strncpy(oe.name, "layers.0.attn.wo_b.weight", sizeof(oe.name) - 1);
        oe.dtype = static_cast<uint32_t>(TensorDType::MXFP8_UE8M0);
        oe.ndims = 2;
        oe.shape[0] = 64;
        oe.shape[1] = full_wo_d;
        oe.data_offset = oh.data_offset;
        oe.data_bytes = static_cast<uint64_t>(64 * full_wo_d);
        oe.scale_offset = align4k(oe.data_offset + oe.data_bytes);
        oe.scale_bytes = static_cast<uint64_t>((64 / 32) * (full_wo_d / 32));

        std::vector<uint8_t> obuf(oe.scale_offset + oe.scale_bytes, 0);
        std::memcpy(obuf.data(), &oh, sizeof(oh));
        std::memcpy(obuf.data() + oh.meta_json_offset, ok_meta.data(), ok_meta.size());
        std::memcpy(obuf.data() + oh.table_offset, &oe, sizeof(oe));
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < full_wo_d; ++c) {
                uint8_t tag = (c < 96) ? 0xA0 : (c < 192 ? 0xB1 : 0xC2);
                obuf[oe.data_offset + static_cast<size_t>(r) * full_wo_d + c] = tag;
            }
        }
        for (int rb = 0; rb < 2; ++rb) {
            for (int cb = 0; cb < full_wo_d / 32; ++cb) {
                uint8_t stag = (cb < 3) ? 130 : (cb < 6 ? 131 : 132);
                obuf[oe.scale_offset + static_cast<size_t>(rb) * (full_wo_d / 32) + cb] = stag;
            }
        }
        std::ofstream(spko_path, std::ios::binary).write(reinterpret_cast<const char*>(obuf.data()), obuf.size());
    }

    const int exp_h[3] = {24, 24, 16};
    const int exp_g[3] = {3, 3, 2};
    const int exp_h0[3] = {0, 24, 48};
    const uint8_t exp_ov_data[3] = {0xA0, 0xB1, 0xC2};
    const uint8_t exp_ov_sc[3] = {130, 131, 132};

    for (uint32_t rank = 0; rank < 3; ++rank) {
        const std::string spkw_path = "/tmp/spark_test_ep3x_r" + std::to_string(rank) + ".spkw";
        std::vector<SpkwTensorEntry> ents(6);
        std::memset(ents.data(), 0, ents.size() * sizeof(SpkwTensorEntry));

        auto setup_mxfp8 = [&](int idx, const char* nm, int64_t r, int64_t c) {
            std::strncpy(ents[idx].name, nm, sizeof(ents[idx].name) - 1);
            ents[idx].dtype = static_cast<uint32_t>(TensorDType::MXFP8_UE8M0);
            ents[idx].ndims = 2;
            ents[idx].shape[0] = r;
            ents[idx].shape[1] = c;
            ents[idx].data_bytes = static_cast<uint64_t>(r * c);
            ents[idx].scale_bytes = static_cast<uint64_t>((r / 32) * (c / 32));
        };
        setup_mxfp8(0, "layers.0.attn.wq_b.weight", full_wqb_r, 64);
        setup_mxfp8(1, "layers.0.attn.indexer.wq_b.weight", 64, 64);
        setup_mxfp8(2, "layers.0.attn.wo_a.weight", full_wo_d, 64);
        setup_mxfp8(3, "layers.0.attn.wo_b.weight", 64, full_wo_d);
        std::strncpy(ents[4].name, "layers.0.attn.attn_sink", sizeof(ents[4].name) - 1);
        ents[4].dtype = static_cast<uint32_t>(TensorDType::FP32);
        ents[4].ndims = 1;
        ents[4].shape[0] = cfg.num_attention_heads;
        ents[4].data_bytes = static_cast<uint64_t>(cfg.num_attention_heads) * sizeof(float);
        setup_mxfp8(5, "layers.1.engram.wkv.weight", 64, full_eng_c);

        SpkwHeader hdr{};
        std::memcpy(hdr.magic, SPKW_MAGIC, 8);
        hdr.version = 1;
        hdr.world_size = 3;
        hdr.rank = rank;
        hdr.parallel_mode = static_cast<uint32_t>(ParallelMode::EP_3X);
        hdr.n_tensors = static_cast<uint32_t>(ents.size());
        hdr.config_json_offset = sizeof(SpkwHeader);
        hdr.config_json_len = cfg_json.size();
        hdr.table_offset = align4k(hdr.config_json_offset + hdr.config_json_len);
        hdr.data_offset = align4k(hdr.table_offset + ents.size() * sizeof(SpkwTensorEntry));

        uint64_t cur = hdr.data_offset;
        for (auto& e : ents) {
            e.data_offset = cur;
            cur = align4k(cur + e.data_bytes);
            if (e.scale_bytes > 0) {
                e.scale_offset = cur;
                cur = align4k(cur + e.scale_bytes);
            }
        }
        std::vector<uint8_t> buf(cur, 0);
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        std::memcpy(buf.data() + hdr.config_json_offset, cfg_json.data(), cfg_json.size());
        std::memcpy(buf.data() + hdr.table_offset, ents.data(), ents.size() * sizeof(SpkwTensorEntry));

        // Fill distinctive rank-slice patterns
        for (int r = 0; r < full_wqb_r; ++r) {
            uint8_t tag = (r < 768) ? 0x10 : (r < 1536 ? 0x20 : 0x30);
            std::memset(buf.data() + ents[0].data_offset + static_cast<size_t>(r) * 64, tag, 64);
        }
        for (int rb = 0; rb < full_wqb_r / 32; ++rb) {
            uint8_t stag = (rb < 24) ? 110 : (rb < 48 ? 111 : 112);
            std::memset(buf.data() + ents[0].scale_offset + static_cast<size_t>(rb) * 2, stag, 2);
        }
        for (int r = 0; r < full_wo_d; ++r) {
            uint8_t tag = (r < 96) ? 0x41 : (r < 192 ? 0x42 : 0x43);
            std::memset(buf.data() + ents[2].data_offset + static_cast<size_t>(r) * 64, tag, 64);
        }
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < full_wo_d; ++c) {
                buf[ents[3].data_offset + static_cast<size_t>(r) * full_wo_d + c] =
                    (c < 96) ? 0x51 : (c < 192 ? 0x52 : 0x53);
            }
        }
        float* sink_p = reinterpret_cast<float*>(buf.data() + ents[4].data_offset);
        for (int h = 0; h < cfg.num_attention_heads; ++h) sink_p[h] = static_cast<float>(h) + 0.25f;
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < full_eng_c; ++c) {
                buf[ents[5].data_offset + static_cast<size_t>(r) * full_eng_c + c] =
                    static_cast<uint8_t>(0x60 + c / 64);
            }
        }
        std::ofstream(spkw_path, std::ios::binary).write(reinterpret_cast<const char*>(buf.data()), buf.size());

        WeightStore ws;
        ws.load_spkw(spkw_path, true);

        const auto& wqb = ws.get("layers.0.attn.wq_b.weight");
        const auto& idx_wqb = ws.get("layers.0.attn.indexer.wq_b.weight");
        const auto& woa = ws.get("layers.0.attn.wo_a.weight");
        const auto& wob = ws.get("layers.0.attn.wo_b.weight");
        const auto& sink = ws.get("layers.0.attn.attn_sink");
        const auto& wkv = ws.get("layers.1.engram.wkv.weight");

        if (wqb.shape[0] != exp_h[rank] * 32 || wqb.shape[1] != 64 ||
            idx_wqb.shape[0] != 64 || idx_wqb.shape[1] != 64 ||
            woa.shape[0] != exp_g[rank] * 32 || woa.shape[1] != 64 ||
            wob.shape[0] != 64 || wob.shape[1] != exp_g[rank] * 32 ||
            sink.shape[0] != exp_h[rank] ||
            wkv.shape[0] != 64 || wkv.shape[1] != 64) {
            std::cerr << "FAIL: EP_3X rank " << rank << " sliced tensor shape mismatch\n";
            return 1;
        }

        // Verify GPU bytes of wqb, woa, wob, sink, engram.wkv
        auto check_gpu_u8 = [&](const void* ptr, size_t n, uint8_t expected, const char* tag) -> bool {
            std::vector<uint8_t> host(n, 0);
            if (cudaMemcpy(host.data(), ptr, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (size_t i = 0; i < n; ++i) {
                if (host[i] != expected) {
                    std::cerr << "FAIL: EP_3X rank " << rank << " " << tag << " mismatch at " << i << "\n";
                    return false;
                }
            }
            return true;
        };
        const uint8_t exp_wqb_d[3] = {0x10, 0x20, 0x30};
        const uint8_t exp_wqb_s[3] = {110, 111, 112};
        const uint8_t exp_woa_d[3] = {0x41, 0x42, 0x43};
        const uint8_t exp_wob_d[3] = {0x51, 0x52, 0x53};
        if (!check_gpu_u8(wqb.data, wqb.data_bytes, exp_wqb_d[rank], "wqb.data") ||
            !check_gpu_u8(wqb.scale, wqb.scale_bytes, exp_wqb_s[rank], "wqb.scale") ||
            !check_gpu_u8(woa.data, woa.data_bytes, exp_woa_d[rank], "woa.data") ||
            !check_gpu_u8(wob.data, wob.data_bytes, exp_wob_d[rank], "wob.data") ||
            !check_gpu_u8(wkv.data, wkv.data_bytes, static_cast<uint8_t>(0x60 + rank), "engram.wkv.data")) {
            return 1;
        }
        std::vector<float> sink_h(static_cast<size_t>(exp_h[rank]), 0.0f);
        if (cudaMemcpy(sink_h.data(), sink.data, sink.data_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::cerr << "FAIL: cudaMemcpy attn_sink failed\n";
            return 1;
        }
        for (int h = 0; h < exp_h[rank]; ++h) {
            float want = static_cast<float>(exp_h0[rank] + h) + 0.25f;
            if (std::abs(sink_h[h] - want) > 1e-5f) {
                std::cerr << "FAIL: EP_3X rank " << rank << " attn_sink mismatch at " << h << "\n";
                return 1;
            }
        }

        // Apply full-width .spko overlay and verify uneven 3/3/2 column slicing!
        ws.apply_overlay(spko_path, true);
        const auto& wob_ov = ws.get("layers.0.attn.wo_b.weight");
        if (wob_ov.shape[1] != exp_g[rank] * 32 ||
            !check_gpu_u8(wob_ov.data, wob_ov.data_bytes, exp_ov_data[rank], "overlay.wob.data") ||
            !check_gpu_u8(wob_ov.scale, wob_ov.scale_bytes, exp_ov_sc[rank], "overlay.wob.scale")) {
            return 1;
        }
    }
    // Verify small_rank=1 produces exact 3/2/3 (24/16/24) partition with contiguous coverage
    {
        int gs[3], gc[3], hs[3], hc[3];
        for (int r = 0; r < 3; ++r) {
            ModelConfig::attn_group_shard(8, 64, r, 3, gs[r], gc[r], hs[r], hc[r], 1);
        }
        if (gs[0] != 0 || gc[0] != 3 || hs[0] != 0 || hc[0] != 24 ||
            gs[1] != 3 || gc[1] != 2 || hs[1] != 24 || hc[1] != 16 ||
            gs[2] != 5 || gc[2] != 3 || hs[2] != 40 || hc[2] != 24) {
            std::cerr << "FAIL: attn_group_shard(small_rank=1) partition mismatch\n";
            return 1;
        }
    }
    std::cout << "[PASS] test_ep3x_uneven_attn_and_engram_sharding (3/3/2 + 3/2/3 attn + 3-way engram + .spko overlay)\n";
    return 0;
}

int test_spark_repack_cli(const char* repack_bin) {
    if (!repack_bin || repack_bin[0] == '\0') return 0;
    const std::string in0 = "/tmp/spark_test_repack_ep0.spkw";
    const std::string in1 = "/tmp/spark_test_repack_ep1.spkw";
    const std::string out0 = "/tmp/spark_test_repack_tp0.spkw";
    const std::string out1 = "/tmp/spark_test_repack_tp1.spkw";

    ModelConfig cfg;
    cfg.hidden_size = 32;
    cfg.moe_intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.n_routed_experts = 2;
    const std::string cfg_json = cfg.to_json_string();

    auto write_ep_rank = [&](const std::string& p, uint32_t rank, int exp_id, uint8_t fill_tag) {
        std::vector<SpkwTensorEntry> ents(3);
        std::memset(ents.data(), 0, ents.size() * sizeof(SpkwTensorEntry));
        const int tb = (256 * 275 / 100) / 8;  // 88 bytes per 16x16 tile
        const char* wnames[3] = {"w1.weight", "w3.weight", "w2.weight"};
        uint64_t table_off = align4k(sizeof(SpkwHeader) + cfg_json.size());
        uint64_t cur = align4k(table_off + ents.size() * sizeof(SpkwTensorEntry));
        SpkwHeader h{};
        std::memcpy(h.magic, SPKW_MAGIC, 8);
        h.version = 1;
        h.world_size = 2;
        h.rank = rank;
        h.parallel_mode = static_cast<uint32_t>(ParallelMode::TP_EP_2X);
        h.n_tensors = 3;
        h.config_json_offset = sizeof(SpkwHeader);
        h.config_json_len = cfg_json.size();
        h.table_offset = table_off;
        h.data_offset = cur;
        for (int i = 0; i < 3; ++i) {
            std::string nm = "layers.0.ffn.experts." + std::to_string(exp_id) + "." + wnames[i];
            std::strncpy(ents[i].name, nm.c_str(), sizeof(ents[i].name) - 1);
            ents[i].dtype = static_cast<uint32_t>(TensorDType::EXL3_TRELLIS);
            ents[i].ndims = 2;
            ents[i].shape[0] = 32;
            ents[i].shape[1] = 32;
            ents[i].bpw_x100 = 275;
            ents[i].flags = 1;
            ents[i].data_offset = cur;
            ents[i].data_bytes = 4 * tb;
            cur = align4k(cur + ents[i].data_bytes);
            ents[i].scale_offset = cur;
            ents[i].scale_bytes = 4 * 2;
            cur = align4k(cur + ents[i].scale_bytes);
            ents[i].aux_offset = cur;
            ents[i].aux_bytes = 32 + 32;
            cur = align4k(cur + ents[i].aux_bytes);
        }
        uint32_t crc = spk_crc32_update(0u, cfg_json.data(), cfg_json.size());
        crc = spk_crc32_update(crc, ents.data(), ents.size() * sizeof(SpkwTensorEntry));
        h.reserved = spk_crc32_nonzero(crc);

        std::vector<uint8_t> buf(cur, 0);
        std::memcpy(buf.data(), &h, sizeof(h));
        std::memcpy(buf.data() + h.config_json_offset, cfg_json.data(), cfg_json.size());
        std::memcpy(buf.data() + h.table_offset, ents.data(), ents.size() * sizeof(SpkwTensorEntry));
        for (int i = 0; i < 3; ++i) {
            std::memset(buf.data() + ents[i].data_offset, static_cast<uint8_t>(fill_tag + i), ents[i].data_bytes);
            std::memset(buf.data() + ents[i].aux_offset, 1, ents[i].aux_bytes);
        }
        std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(buf.data()), buf.size());
    };

    write_ep_rank(in0, 0, 0, 0x20);
    write_ep_rank(in1, 1, 1, 0x40);

    std::string cmd = std::string("\"") + repack_bin + "\" --in0 " + in0 + " --in1 " + in1 +
                      " --out0 " + out0 + " --out1 " + out1 + " >/dev/null";
    if (std::system(cmd.c_str()) != 0) {
        std::cerr << "FAIL: spark-repack command failed\n";
        return 1;
    }

    WeightStore ws0, ws1;
    ws0.load_spkw(out0, false);
    ws1.load_spkw(out1, false);
    if (ws0.num_tensors() != 6 || ws1.num_tensors() != 6) {
        std::cerr << "FAIL: spark-repack output tensor count mismatch\n";
        return 1;
    }
    // Both TP=2 ranks must now hold half-width shards of BOTH experts 0 and 1 (and pass CRC32 verification)!
    for (int e : {0, 1}) {
        const auto& w1_0 = ws0.get("layers.0.ffn.experts." + std::to_string(e) + ".w1.weight");
        const auto& w2_1 = ws1.get("layers.0.ffn.experts." + std::to_string(e) + ".w2.weight");
        if (w1_0.shape[0] != 16 || w1_0.shape[1] != 32 || w2_1.shape[0] != 32 || w2_1.shape[1] != 16) {
            std::cerr << "FAIL: spark-repack TP=2 sliced expert shape mismatch on expert " << e << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] test_spark_repack_cli (EP=2 -> TP=2 roundtrip + CRC32 verified)\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int rc = 0;
    rc |= test_spke_and_hasher();
    rc |= test_spkw_and_spko_overlay();
    rc |= test_spkw_bounds_and_mxfp8_overlay();
    rc |= test_ep3x_uneven_attn_and_engram_sharding();
    rc |= test_spark_repack_cli(argc > 1 ? argv[1] : nullptr);
    if (rc == 0) std::cout << "ALL SPKW & ENGRAM TESTS PASSED!\n";
    return rc;
}
