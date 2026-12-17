#include "bench_runner.hpp"
#include "spark/comm.hpp"
#include "spark/config.hpp"
#include "spark/log.hpp"
#include "spark/model.hpp"
#include "spark/runtime_config.hpp"
#include "spark/server.hpp"
#include "spark/spkw_format.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void print_usage() {
    std::cout << "spark-infer — DGX Spark (GB10 sm_121a) DeepSeek-V4.1-Flash-1214 C++20/CUDA13 Engine\n"
              << "Usage:\n"
              << "  spark-infer serve --weights <rank.spkw> [--vision-spkw <vision.spkw>] [--overlay <ablit.spko>]\n"
              << "                    [--engram <l1.spke,l14.spke>] [--tokenizer <tokenizer.json>]\n"
              << "                    [--rank 0] [--world-size 2|3] [--peers ip0:port,ip1:port,...]\n"
              << "                    [--transport auto|rdma|tcp] [--host 0.0.0.0] [--port 8888]\n"
              << "  spark-infer generate --weights <rank.spkw> --tokenizer <tokenizer.json> --prompt <text>\n"
              << "                       [--gen-tokens 64] [--temperature 0.0] [--no-dspark]\n"
              << "  spark-infer bench --weights <rank.spkw> [--prompt-len 128] [--gen-tokens 64] [--no-dspark]\n"
              << "  spark-infer dump-logits --weights <rank.spkw> --tokens <id0,id1,...> --out <logits.bin>\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    std::string weights_path, vision_spkw_path, overlay_path, engram_csv, tokenizer_path;
    std::string host = "0.0.0.0";
    std::string model_name = "DeepSeek-V4.1-Flash-1214";
    std::string tokens_csv, out_path, prompt_text;
    int port = 8888;
    int prompt_len = 32;
    int gen_tokens = 32;
    int batch_size = 0;
    float temperature = 0.0f;
    float conf_threshold = 0.60f;
    float expert_topp = 1.0f;
    bool enable_dspark = true;
    bool enable_copy_drafter = false;
    spark::TopologyConfig topo;
    bool rank_specified = false;
    bool world_size_specified = false;

    try {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--weights") weights_path = next();
            else if (a == "--vision-spkw") vision_spkw_path = next();
            else if (a == "--overlay") overlay_path = next();
            else if (a == "--engram") engram_csv = next();
            else if (a == "--tokenizer") tokenizer_path = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = std::stoi(next());
            else if (a == "--model-name") model_name = next();
            else if (a == "--rank") { topo.rank = std::stoi(next()); rank_specified = true; }
            else if (a == "--world-size") { topo.world_size = std::stoi(next()); world_size_specified = true; }
            else if (a == "--peers") topo.peer_addrs = split_csv(next());
            else if (a == "--rdma-devs") topo.rdma_devs = split_csv(next());
            else if (a == "--transport") topo.transport = next();
            else if (a == "--prompt-len") prompt_len = std::stoi(next());
            else if (a == "--gen-tokens") gen_tokens = std::stoi(next());
            else if (a == "--batch") batch_size = std::stoi(next());
            else if (a == "--prompt") prompt_text = next();
            else if (a == "--temperature") temperature = std::stof(next());
            else if (a == "--conf-threshold") conf_threshold = std::stof(next());
            else if (a == "--expert-topp") expert_topp = std::stof(next());
            else if (a == "--no-dspark") enable_dspark = false;
            else if (a == "--copy-drafter") enable_copy_drafter = true;
            else if (a == "--no-copy-drafter") enable_copy_drafter = false;
            else if (a == "--tokens") tokens_csv = next();
            else if (a == "--out") out_path = next();
            else if (a == "-h" || a == "--help") { print_usage(); return 0; }
            else throw std::runtime_error("Unknown CLI argument: " + a);
        }

        if (cmd == "-h" || cmd == "--help") {
            print_usage();
            return 0;
        }
        if (weights_path.empty()) throw std::runtime_error("--weights <path.spkw> is required");
        if (port < 1 || port > 65535) throw std::runtime_error("--port must be in [1, 65535]");
        if (prompt_len <= 0) throw std::runtime_error("--prompt-len must be > 0");
        if (gen_tokens <= 0) throw std::runtime_error("--gen-tokens must be > 0");
        if (!std::isfinite(temperature) || temperature < 0.0f) {
            throw std::runtime_error("--temperature must be finite and >= 0");
        }
        if (!std::isfinite(expert_topp) || expert_topp <= 0.0f || expert_topp > 1.0f) {
            throw std::runtime_error("--expert-topp must be in (0.0, 1.0]");
        }
        // Validate all SPARK_* environment variables upfront before allocating GPU weights
        spark::RuntimeConfig::reload_from_env();
    } catch (const std::exception& e) {
        SPARK_LOG_ERROR("CLI/Config error: " << e.what());
        return 1;
    }

    try {
        const auto& rcfg = spark::RuntimeConfig::global();
        auto store = std::make_shared<spark::WeightStore>();
        store->load_spkw(weights_path, true);
        if (!vision_spkw_path.empty()) {
            store->load_extra_spkw(vision_spkw_path, true);
        }
        if (!overlay_path.empty()) {
            store->apply_overlay(overlay_path, true);
        }

        if (rank_specified && topo.rank != static_cast<int>(store->rank())) {
            throw std::runtime_error("--rank (" + std::to_string(topo.rank) +
                                     ") conflicts with .spkw header rank (" + std::to_string(store->rank()) + ")");
        }
        if (world_size_specified && topo.world_size != static_cast<int>(store->world_size())) {
            throw std::runtime_error("--world-size (" + std::to_string(topo.world_size) +
                                     ") conflicts with .spkw header world_size (" +
                                     std::to_string(store->world_size()) + ")");
        }
        topo.rank = static_cast<int>(store->rank());
        topo.world_size = static_cast<int>(store->world_size());
        topo.parallel_mode = store->parallel_mode();
        spark::set_log_rank(topo.rank);

        std::shared_ptr<spark::Communicator> comm = spark::create_communicator(topo);
        // Fail fast if any DGX Spark node has divergent SPARK_* runtime settings
        spark::RuntimeConfig::verify_cluster_consistency(*comm, rcfg);

        SPARK_LOG_INFO("Loaded " << store->num_tensors() << " tensors ("
                       << (store->total_mapped_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB) "
                       << "rank=" << comm->rank() << "/" << comm->world_size()
                       << " comm=" << comm->backend_name() << " " << rcfg.summary());

        spark::DeepSeekV41Model model(store, comm);
        if (expert_topp > 0.0f && expert_topp < 1.0f) {
            model.set_expert_topp(expert_topp);
        }
        if (!engram_csv.empty()) {
            model.attach_engram_tables(split_csv(engram_csv));
        }

        if (cmd == "dump-logits") {
            if (out_path.empty()) throw std::runtime_error("dump-logits requires --out <path>");
            std::vector<int32_t> toks;
            for (const auto& s : split_csv(tokens_csv)) toks.push_back(std::stoi(s));
            if (toks.size() < 2) throw std::runtime_error("dump-logits requires >= 2 tokens");
            model.reset_kv_cache();
            std::vector<int32_t> prefill(toks.begin(), toks.end() - 1);
            model.forward_logits(prefill, 0);
            auto logits = model.forward_logits({toks.back()}, static_cast<int>(prefill.size()));
            if (comm->rank() == 0) {
                std::ofstream ofs(out_path, std::ios::binary);
                if (!ofs) throw std::runtime_error("Failed to open --out file for write: " + out_path);
                ofs.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
                if (!ofs.good()) throw std::runtime_error("Failed writing logits to: " + out_path);
            }
            return 0;
        }

        if (cmd == "bench") {
            spark::BenchCliOptions bopts;
            bopts.tokenizer_path = tokenizer_path;
            bopts.tokens_csv = tokens_csv;
            bopts.prompt_text = prompt_text;
            bopts.prompt_len = prompt_len;
            bopts.gen_tokens = gen_tokens;
            bopts.batch_size = batch_size;
            bopts.temperature = temperature;
            bopts.conf_threshold = conf_threshold;
            bopts.expert_topp = expert_topp;
            bopts.enable_dspark = enable_dspark;
            bopts.enable_copy_drafter = enable_copy_drafter;
            return spark::run_bench_cli(model, *comm, bopts);
        }

        if (cmd == "generate") {
            spark::Tokenizer tok;
            if (!tokenizer_path.empty() && !tok.load(tokenizer_path)) {
                throw std::runtime_error("Failed to load tokenizer: " + tokenizer_path);
            }
            std::vector<int32_t> prompt_ids;
            if (!tokens_csv.empty()) {
                for (const auto& s : split_csv(tokens_csv)) prompt_ids.push_back(std::stoi(s));
            } else {
                prompt_ids = tok.format_chat_ids({{"user", prompt_text.empty() ? "Hello!" : prompt_text}}, true);
            }
            spark::GenerationParams gp;
            gp.max_new_tokens = gen_tokens;
            gp.temperature = temperature;
            gp.enable_dspark = enable_dspark;
            gp.enable_copy_drafter = enable_copy_drafter;
            gp.expert_topp = expert_topp;
            spark::GenerationStats st{};
            auto out_ids = model.generate(prompt_ids, gp, &st);
            if (comm->rank() == 0) {
                double decode_tps = (st.decode_ms > 0.0) ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
                std::cout << "=== OUTPUT (" << st.generated_tokens << " tok, prefill=" << st.prefill_ms
                          << "ms, decode=" << st.decode_ms << "ms, " << decode_tps << " tok/s, dspark="
                          << st.dspark_accepted << "/" << st.dspark_drafted << ") ===\n"
                          << tok.decode(out_ids, true) << "\n";
                std::cout << "=== OUT_IDS === ";
                for (size_t i = 0; i < out_ids.size(); ++i) {
                    if (i) std::cout << ",";
                    std::cout << out_ids[i];
                }
                std::cout << "\n";
            }
            return 0;
        }

        if (cmd == "serve") {
            spark::Tokenizer tok;
            if (!tokenizer_path.empty() && !tok.load(tokenizer_path)) {
                throw std::runtime_error("Failed to load tokenizer: " + tokenizer_path);
            }
            if (comm->rank() == 0) {
                spark::OpenAIServer srv(model, tok, comm, model_name);
                srv.serve(host, port);
            } else {
                spark::OpenAIServer::run_worker_loop(model, *comm);
            }
            return 0;
        }

        print_usage();
        return 1;
    } catch (const std::exception& e) {
        SPARK_LOG_ERROR("FATAL: " << e.what());
        return 2;
    }
}
