#include "bench_runner.hpp"
#include "spark/cluster_control.hpp"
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

std::vector<std::string> split_csv(const std::string& s, bool allow_empty = false) {
    std::vector<std::string> out;
    if (s.empty()) return out;
    size_t pos = 0;
    while (true) {
        size_t comma = s.find(',', pos);
        std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        if (item.empty() && !allow_empty) {
            throw std::runtime_error("Empty element in comma-separated list: '" + s + "'");
        }
        out.push_back(std::move(item));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

int parse_int_strict(const std::string& flag, const std::string& val) {
    size_t consumed = 0;
    int v = std::stoi(val, &consumed);
    if (consumed != val.size()) {
        throw std::runtime_error("Invalid integer for " + flag + ": '" + val + "'");
    }
    return v;
}

float parse_float_strict(const std::string& flag, const std::string& val) {
    size_t consumed = 0;
    float v = std::stof(val, &consumed);
    if (consumed != val.size() || !std::isfinite(v)) {
        throw std::runtime_error("Invalid float for " + flag + ": '" + val + "'");
    }
    return v;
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

struct MainCliArgs {
    std::string cmd;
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
    bool expert_topp_specified = false;
    bool enable_dspark = true;
    bool enable_copy_drafter = false;
    bool copy_drafter_specified = false;
    spark::TopologyConfig topo;
    bool rank_specified = false;
    bool world_size_specified = false;
};

// Returns 0 to continue execution, 1 if --help was printed cleanly. Throws on invalid CLI flags.
int parse_cli_flags(int argc, char** argv, MainCliArgs& a) {
    a.cmd = argv[1];
    if (a.cmd == "-h" || a.cmd == "--help") {
        print_usage();
        return 1;
    }
    if (a.cmd != "serve" && a.cmd != "generate" && a.cmd != "bench" && a.cmd != "dump-logits") {
        throw std::runtime_error("Unknown subcommand: '" + a.cmd + "' (expected serve|generate|bench|dump-logits)");
    }
    for (int i = 2; i < argc; ++i) {
        std::string flag = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (flag == "--weights") a.weights_path = next();
        else if (flag == "--vision-spkw") a.vision_spkw_path = next();
        else if (flag == "--overlay") a.overlay_path = next();
        else if (flag == "--engram") a.engram_csv = next();
        else if (flag == "--tokenizer") a.tokenizer_path = next();
        else if (flag == "--host") a.host = next();
        else if (flag == "--port") a.port = parse_int_strict(flag, next());
        else if (flag == "--model-name") a.model_name = next();
        else if (flag == "--rank") { a.topo.rank = parse_int_strict(flag, next()); a.rank_specified = true; }
        else if (flag == "--world-size") { a.topo.world_size = parse_int_strict(flag, next()); a.world_size_specified = true; }
        else if (flag == "--peers") a.topo.peer_addrs = split_csv(next());
        else if (flag == "--rdma-devs") a.topo.rdma_devs = split_csv(next());
        else if (flag == "--transport") a.topo.transport = next();
        else if (flag == "--prompt-len") a.prompt_len = parse_int_strict(flag, next());
        else if (flag == "--gen-tokens") a.gen_tokens = parse_int_strict(flag, next());
        else if (flag == "--batch") a.batch_size = parse_int_strict(flag, next());
        else if (flag == "--prompt") a.prompt_text = next();
        else if (flag == "--temperature") a.temperature = parse_float_strict(flag, next());
        else if (flag == "--conf-threshold") a.conf_threshold = parse_float_strict(flag, next());
        else if (flag == "--expert-topp") { a.expert_topp = parse_float_strict(flag, next()); a.expert_topp_specified = true; }
        else if (flag == "--no-dspark") a.enable_dspark = false;
        else if (flag == "--copy-drafter") { a.enable_copy_drafter = true; a.copy_drafter_specified = true; }
        else if (flag == "--no-copy-drafter") { a.enable_copy_drafter = false; a.copy_drafter_specified = true; }
        else if (flag == "--tokens") a.tokens_csv = next();
        else if (flag == "--out") a.out_path = next();
        else if (flag == "-h" || flag == "--help") { print_usage(); return 1; }
        else throw std::runtime_error("Unknown CLI argument: " + flag);
    }
    return 0;
}

void validate_cli_args(MainCliArgs& a) {
    if (a.weights_path.empty()) throw std::runtime_error("--weights <path.spkw> is required");
    if (a.topo.transport != "auto" && a.topo.transport != "rdma" && a.topo.transport != "tcp") {
        throw std::runtime_error("--transport must be auto|rdma|tcp (got '" + a.topo.transport + "')");
    }
    if (a.port < 1 || a.port > 65535) throw std::runtime_error("--port must be in [1, 65535]");
    if (a.prompt_len <= 0) throw std::runtime_error("--prompt-len must be > 0");
    if (a.gen_tokens <= 0) throw std::runtime_error("--gen-tokens must be > 0");
    if (a.batch_size < 0 || a.batch_size > 16) throw std::runtime_error("--batch must be in [0, 16]");
    if (!std::isfinite(a.temperature) || a.temperature < 0.0f) {
        throw std::runtime_error("--temperature must be finite and >= 0");
    }
    if (!std::isfinite(a.conf_threshold) || a.conf_threshold > 1.0f) {
        throw std::runtime_error("--conf-threshold must be finite and <= 1.0 (negative enables optimal stopping)");
    }
    if (!std::isfinite(a.expert_topp) || a.expert_topp <= 0.0f || a.expert_topp > 1.0f) {
        throw std::runtime_error("--expert-topp must be in (0.0, 1.0]");
    }
    if (a.cmd == "dump-logits") {
        if (a.out_path.empty()) throw std::runtime_error("dump-logits requires --out <path>");
        auto ts = split_csv(a.tokens_csv);
        if (ts.size() < 2) throw std::runtime_error("dump-logits requires --tokens with >= 2 token IDs");
        for (const auto& s : ts) (void)parse_int_strict("--tokens", s);
    }
    if (a.cmd == "serve" && ((a.rank_specified && a.topo.rank == 0) || (a.world_size_specified && a.topo.world_size <= 1)) &&
        a.tokenizer_path.empty()) {
        throw std::runtime_error("serve on rank 0 requires --tokenizer <tokenizer.json>");
    }
    spark::RuntimeConfig::reload_from_env();
    if (!a.expert_topp_specified) {
        a.expert_topp = spark::RuntimeConfig::global().expert_topp;
    }
    if (a.copy_drafter_specified) {
        auto cfg = spark::RuntimeConfig::global();
        cfg.copy_drafter = a.enable_copy_drafter;
        spark::RuntimeConfig::set_global(std::move(cfg));
    } else {
        a.enable_copy_drafter = spark::RuntimeConfig::global().copy_drafter;
    }
}

int dispatch_subcommand(const MainCliArgs& a, spark::DeepSeekV41Model& model, std::shared_ptr<spark::Communicator>& comm) {
    if (a.cmd == "dump-logits") {
        if (a.out_path.empty()) throw std::runtime_error("dump-logits requires --out <path>");
        std::vector<int32_t> toks;
        for (const auto& s : split_csv(a.tokens_csv)) toks.push_back(parse_int_strict("--tokens", s));
        if (toks.size() < 2) throw std::runtime_error("dump-logits requires >= 2 tokens");
        if (static_cast<int>(toks.size()) > model.config().runtime_max_seq_len) {
            throw std::runtime_error("dump-logits token count (" + std::to_string(toks.size()) +
                                     ") exceeds model runtime_max_seq_len (" +
                                     std::to_string(model.config().runtime_max_seq_len) + ")");
        }
        model.reset_kv_cache();
        std::vector<int32_t> prefill(toks.begin(), toks.end() - 1);
        model.forward_logits(prefill, 0);
        auto logits = model.forward_logits({toks.back()}, static_cast<int>(prefill.size()));
        if (comm->rank() == 0) {
            std::ofstream ofs(a.out_path, std::ios::binary);
            if (!ofs) throw std::runtime_error("Failed to open --out file for write: " + a.out_path);
            ofs.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
            if (!ofs.good()) throw std::runtime_error("Failed writing logits to: " + a.out_path);
        }
        return 0;
    }
    if (a.cmd == "bench") {
        spark::BenchCliOptions bopts;
        bopts.tokenizer_path = a.tokenizer_path;
        bopts.tokens_csv = a.tokens_csv;
        bopts.prompt_text = a.prompt_text;
        bopts.prompt_len = a.prompt_len;
        bopts.gen_tokens = a.gen_tokens;
        bopts.batch_size = a.batch_size;
        bopts.temperature = a.temperature;
        bopts.conf_threshold = a.conf_threshold;
        bopts.expert_topp = a.expert_topp;
        bopts.enable_dspark = a.enable_dspark;
        bopts.enable_copy_drafter = a.enable_copy_drafter;
        return spark::run_bench_cli(model, *comm, bopts);
    }
    if (a.cmd == "generate") {
        spark::Tokenizer tok;
        if (!a.tokenizer_path.empty() && !tok.load(a.tokenizer_path)) {
            throw std::runtime_error("Failed to load tokenizer: " + a.tokenizer_path);
        }
        std::vector<int32_t> prompt_ids;
        if (!a.tokens_csv.empty()) {
            for (const auto& s : split_csv(a.tokens_csv)) prompt_ids.push_back(std::stoi(s));
        } else {
            prompt_ids = tok.format_chat_ids({{"user", a.prompt_text.empty() ? "Hello!" : a.prompt_text}}, true);
        }
        spark::GenerationParams gp;
        gp.max_new_tokens = a.gen_tokens;
        gp.temperature = a.temperature;
        gp.enable_dspark = a.enable_dspark;
        gp.enable_copy_drafter = a.enable_copy_drafter;
        gp.expert_topp = a.expert_topp;
        spark::GenerationStats st{};
        auto out_ids = model.generate(prompt_ids, gp, &st);
        if (comm->rank() == 0) {
            double decode_tps = (st.decode_ms > 0.0) ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
            std::cout << "=== OUTPUT (" << st.generated_tokens << " tok, prefill=" << st.prefill_ms
                      << "ms, decode=" << st.decode_ms << "ms, " << decode_tps << " tok/s, dspark="
                      << st.dspark_accepted << "/" << st.dspark_drafted << ") ===\n"
                      << tok.decode(out_ids, true) << "\n=== OUT_IDS === ";
            for (size_t i = 0; i < out_ids.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << out_ids[i];
            }
            std::cout << "\n";
        }
        return 0;
    }
    if (a.cmd == "serve") {
        spark::Tokenizer tok;
        if (!a.tokenizer_path.empty() && !tok.load(a.tokenizer_path)) {
            throw std::runtime_error("Failed to load tokenizer: " + a.tokenizer_path);
        }
        if (comm->rank() == 0) {
            if (a.tokenizer_path.empty() || !tok.is_loaded()) {
                throw std::runtime_error("serve on rank 0 requires a valid --tokenizer <tokenizer.json>");
            }
            spark::OpenAIServer srv(model, tok, comm, a.model_name);
            srv.serve(a.host, a.port);
        } else {
            spark::run_cluster_worker_loop(model, *comm);
        }
        return 0;
    }
    print_usage();
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    MainCliArgs a;
    try {
        if (parse_cli_flags(argc, argv, a) != 0) return 0;
        validate_cli_args(a);
    } catch (const std::exception& e) {
        SPARK_LOG_ERROR("CLI/Config error: " << e.what());
        return 1;
    }

    try {
        const auto& rcfg = spark::RuntimeConfig::global();
        auto store = std::make_shared<spark::WeightStore>();
        store->load_spkw(a.weights_path, true);
        if (!a.vision_spkw_path.empty()) store->load_extra_spkw(a.vision_spkw_path, true);
        if (!a.overlay_path.empty()) store->apply_overlay(a.overlay_path, true);

        if (a.rank_specified && a.topo.rank != static_cast<int>(store->rank())) {
            throw std::runtime_error("--rank (" + std::to_string(a.topo.rank) +
                                     ") conflicts with .spkw header rank (" + std::to_string(store->rank()) + ")");
        }
        if (a.world_size_specified && a.topo.world_size != static_cast<int>(store->world_size())) {
            throw std::runtime_error("--world-size (" + std::to_string(a.topo.world_size) +
                                     ") conflicts with .spkw header world_size (" +
                                     std::to_string(store->world_size()) + ")");
        }
        a.topo.rank = static_cast<int>(store->rank());
        a.topo.world_size = static_cast<int>(store->world_size());
        a.topo.parallel_mode = store->parallel_mode();
        spark::set_log_rank(a.topo.rank);

        std::shared_ptr<spark::Communicator> comm = spark::create_communicator(a.topo);
        spark::verify_cluster_consistency(*comm, rcfg.cluster_consistency_hash());

        SPARK_LOG_INFO("Loaded " << store->num_tensors() << " tensors ("
                       << (store->total_mapped_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB) "
                       << "rank=" << comm->rank() << "/" << comm->world_size()
                       << " comm=" << comm->backend_name() << " " << rcfg.summary());

        spark::DeepSeekV41Model model(store, comm);
        if (a.expert_topp_specified) {
            model.set_default_expert_topp(a.expert_topp);
            model.set_expert_topp(a.expert_topp);
        }
        if (!a.engram_csv.empty()) model.attach_engram_tables(split_csv(a.engram_csv));
        spark::verify_cluster_consistency(*comm, model.runtime_feature_hash());
        return dispatch_subcommand(a, model, comm);
    } catch (const std::exception& e) {
        SPARK_LOG_ERROR("FATAL: " << e.what());
        return 2;
    }
}
