#include "bench_runner.hpp"

#include "spark/comm.hpp"
#include "spark/model.hpp"
#include "spark/runtime_config.hpp"
#include "spark/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace spark {

namespace {

std::vector<std::string> split_csv_local(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void run_prefill_bench_suite(DeepSeekV41Model& model, Communicator& comm, const RuntimeConfig& rcfg) {
    const int pmax = rcfg.prefill_max_len;
    for (int plen : {32, 128, 512, 2048, 4096, 8192}) {
        if (plen > pmax || plen > model.config().runtime_max_seq_len) continue;
        std::vector<int32_t> pp(static_cast<size_t>(plen));
        for (int i = 0; i < plen; ++i) pp[i] = 100 + (i % 4000);
        GenerationParams gp;
        gp.max_new_tokens = 1;
        gp.temperature = 0.0f;
        gp.enable_dspark = false;
        gp.enable_radix_cache = false;
        GenerationStats st{};
        model.reset_profile();
        model.generate(pp, gp, &st);
        if (comm.rank() == 0) {
            double tps = (st.prefill_ms > 0.0) ? (plen * 1000.0 / st.prefill_ms) : 0.0;
            std::cout << "[spark-infer] PrefillBench(len=" << plen << "): " << st.prefill_ms
                      << " ms (" << tps << " tok/s)\n" << std::flush;
        }
    }
}

void run_batch_bench_suite(DeepSeekV41Model& model,
                           Communicator& comm,
                           const Tokenizer& tok,
                           bool has_tok,
                           const BenchCliOptions& opts,
                           const RuntimeConfig& rcfg,
                           float conf_threshold,
                           float expert_topp) {
    std::vector<std::string> bprompts = {
        "List the numbers from 1 to 40, one per line, in the format 'Number N: N^2'.",
        "Write a clean, well-commented Python implementation of Dijkstra's shortest path algorithm using heapq.",
        "Write a clean Python implementation of merge sort with an example list and output.",
        "Explain the difference between TCP and UDP in 5 concise bullet points with examples.",
        "Write a clean Python function to compute the Fibonacci sequence using dynamic programming.",
        "List 20 prime numbers starting from 2, one per line, with their squares.",
        "Explain how a B-tree works in database indexing in 5 clear sentences.",
        "Write a Python binary search implementation and trace it on [1,3,5,7,9]."
    };
    struct BCase { const char* label; int n_req; int max_c; int gen_n; bool use_ds; };
    std::vector<BCase> cases = {
        {"C=4 plain", opts.batch_size, opts.batch_size, std::max(opts.gen_tokens, 64), false},
        {"C=4 dspark (8-req queue)", opts.batch_size * 2, opts.batch_size, std::max(opts.gen_tokens, 128), true},
        {"C=8 plain", 8, 8, std::max(opts.gen_tokens, 64), false},
        {"C=16 plain", 16, 16, std::max(opts.gen_tokens, 64), false},
    };
    if (rcfg.batch_extra) {
        cases.push_back({"C=8 dspark (16-req queue)", 16, 8, std::max(opts.gen_tokens, 128), true});
    }
    for (const auto& bc : cases) {
        if (bc.use_ds && !opts.enable_dspark) continue;
        std::vector<BatchRequest> breqs;
        for (int i = 0; i < bc.n_req; ++i) {
            BatchRequest br;
            if (has_tok) {
                br.prompt_tokens = tok.format_chat_ids({{"user", bprompts[i % bprompts.size()]}}, true);
            } else {
                br.prompt_tokens.assign(32, 10 + i);
            }
            br.params.max_new_tokens = bc.gen_n;
            br.params.temperature = opts.temperature;
            br.params.enable_dspark = bc.use_ds;
            br.params.dspark_conf_threshold = conf_threshold;
            br.params.dspark_adaptive = (conf_threshold <= 0.78f);
            br.params.expert_topp = expert_topp;
            br.params.enable_copy_drafter = opts.enable_copy_drafter;
            br.params.enable_radix_cache = false;
            breqs.push_back(std::move(br));
        }
        BatchStats bs{};
        model.generate_batch(breqs, bc.max_c, &bs);
        if (comm.rank() == 0) {
            int dec_toks = std::max(1, bs.total_generated_tokens - bs.num_requests);
            double agg_dec = (bs.decode_wall_ms > 0.0) ? (dec_toks * 1000.0 / bs.decode_wall_ms) : 0.0;
            double agg_tot = (bs.decode_wall_ms > 0.0) ? (bs.total_generated_tokens * 1000.0 / bs.decode_wall_ms) : 0.0;
            double ms_step = (bs.decode_steps > 0) ? (bs.decode_wall_ms / bs.decode_steps) : 0.0;
            double avg_c = (bs.decode_steps > 0) ? (static_cast<double>(bs.total_slot_steps) / bs.decode_steps) : 1.0;
            std::cout << "[spark-infer] BatchBench(" << bc.label
                      << "): gen=" << bs.total_generated_tokens << " tok in " << bs.decode_wall_ms
                      << " ms (" << agg_tot << " tok/s [excl-1st=" << agg_dec
                      << ", avg_c=" << avg_c << ", per-stream=" << (agg_dec / avg_c)
                      << ", " << ms_step << " ms/step x" << bs.decode_steps
                      << ", draft=" << (bs.draft_ms / std::max(1, bs.decode_steps))
                      << "ms, verify=" << (bs.verify_ms / std::max(1, bs.decode_steps))
                      << "ms], wall=" << bs.wall_ms << " ms, dspark="
                      << bs.dspark_accepted << "/" << bs.dspark_drafted << ")\n" << std::flush;
        }
    }
}

void print_linux_mem_summary(Communicator& comm) {
#ifdef __linux__
    if (comm.rank() == 0) {
        struct rusage ru{};
        double host_rss = (getrusage(RUSAGE_SELF, &ru) == 0) ? (static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0)) : 0.0;
        std::ifstream mf("/proc/meminfo");
        std::string k;
        long long val = 0;
        std::string unit;
        double mem_tot = 0.0, mem_avail = 0.0;
        while (mf >> k >> val >> unit) {
            if (k == "MemTotal:") mem_tot = static_cast<double>(val) / (1024.0 * 1024.0);
            else if (k == "MemAvailable:") mem_avail = static_cast<double>(val) / (1024.0 * 1024.0);
        }
        std::cout << "[spark-infer] Mem(rank0): used=" << (mem_tot - mem_avail) << " / " << mem_tot
                  << " GiB (avail=" << mem_avail << " GiB, host_rss=" << host_rss << " GiB)\n" << std::flush;
    }
#else
    (void)comm;
#endif
}

}  // namespace

int run_bench_cli(DeepSeekV41Model& model, Communicator& comm, const BenchCliOptions& opts) {
    const auto& rcfg = RuntimeConfig::global();
    Tokenizer tok;
    bool has_tok = !opts.tokenizer_path.empty();
    if (has_tok && !tok.load(opts.tokenizer_path)) {
        throw std::runtime_error("Failed to load tokenizer: " + opts.tokenizer_path);
    }

    std::vector<int32_t> prompt(static_cast<size_t>(opts.prompt_len), 10);
    if (!opts.tokens_csv.empty()) {
        prompt.clear();
        for (const auto& s : split_csv_local(opts.tokens_csv)) prompt.push_back(std::stoi(s));
    } else if (has_tok && !opts.prompt_text.empty()) {
        prompt = tok.format_chat_ids({{"user", opts.prompt_text}}, true);
    }

    float conf_threshold = opts.conf_threshold;
    float expert_topp = opts.expert_topp;

    auto run_one = [&](const std::vector<int32_t>& p, int n_gen, bool use_dspark, const char* tag) {
        GenerationParams gp;
        gp.max_new_tokens = n_gen;
        gp.temperature = opts.temperature;
        gp.enable_dspark = use_dspark;
        gp.dspark_conf_threshold = conf_threshold;
        gp.dspark_adaptive = (conf_threshold <= 0.78f);
        gp.enable_copy_drafter = opts.enable_copy_drafter;
        gp.expert_topp = expert_topp;
        gp.enable_radix_cache = false;
        GenerationStats st{};
        model.reset_profile();
        auto out = model.generate(p, gp, &st);
        double decode_tps = (st.decode_ms > 0.0) ? ((std::max(1, st.generated_tokens - 1)) * 1000.0 / st.decode_ms) : 0.0;
        double total_tps = (st.decode_ms > 0.0) ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
        int est_calls = std::max(1, st.generated_tokens - 1 - st.dspark_accepted - st.copy_accepted);
        double ms_per_call = st.decode_ms / est_calls;
        if (comm.rank() == 0) {
            std::cout << "[spark-infer] Bench(" << tag << "): prefill=" << st.prefill_ms << " ms ("
                      << st.prompt_tokens << " tok), decode=" << st.decode_ms << " ms ("
                      << st.generated_tokens << " tok, " << total_tps << " tok/s [excl-1st=" << decode_tps
                      << ", " << ms_per_call << " ms/call x" << est_calls << "]"
                      << ", dspark=" << st.dspark_accepted << "/" << st.dspark_drafted
                      << ", copy=" << st.copy_accepted << "/" << st.copy_drafted
                      << ", skip=" << st.dspark_skipped_steps << ", conf=" << st.dspark_avg_conf << ")\n"
                      << std::flush;
            model.print_profile(tag);
        } else if (std::string(tag) == "plain-M1" || std::string(tag) == "dspark-code-warm" ||
                   std::string(tag) == "dspark-structured-warm") {
            model.print_profile((std::string(tag) + "-r1").c_str());
        }
        return out;
    };

    if (!rcfg.skip_single_bench) {
        auto o_plain = run_one(prompt, opts.gen_tokens, false, "plain-M1");
        if (opts.enable_dspark) {
            auto o_ds = run_one(prompt, opts.gen_tokens, true, "dspark");
            if (comm.rank() == 0) {
                int first_diff = -1;
                size_t mlen = std::min(o_plain.size(), o_ds.size());
                for (size_t i = 0; i < mlen; ++i) {
                    if (o_plain[i] != o_ds[i]) { first_diff = static_cast<int>(i); break; }
                }
                std::cout << "[spark-infer] Parity(plain vs dspark): "
                          << (o_plain == o_ds ? "BIT-EXACT MATCH!" : ("DIFF at idx " + std::to_string(first_diff)))
                          << " (len " << o_plain.size() << " vs " << o_ds.size() << ")\n";
                if (has_tok) {
                    std::cout << "[plain-text] " << tok.decode(o_plain, true) << "\n";
                    if (o_plain != o_ds) std::cout << "[dspark-text] " << tok.decode(o_ds, true) << "\n";
                }
                std::cout << std::flush;
            }
        }
        if (has_tok && opts.enable_dspark && !opts.prompt_text.empty()) {
            auto code_p = tok.format_chat_ids(
                {{"user", "Write a clean, well-commented Python implementation of Dijkstra's shortest path algorithm using heapq, including an example graph and expected output."}}, true);
            run_one(code_p, std::max(opts.gen_tokens, 160), true, "dspark-code-cold");
            run_one(prompt, opts.gen_tokens, false, "plain-M1-warm");
            run_one(prompt, opts.gen_tokens, true, "dspark-1+1-warm");
            run_one(code_p, std::max(opts.gen_tokens, 160), true, "dspark-code-warm");
            auto easy_p = tok.format_chat_ids(
                {{"user", "List the numbers from 1 to 40, one per line, in the format 'Number N: N^2'."}}, true);
            run_one(easy_p, std::max(opts.gen_tokens, 160), true, "dspark-structured-warm");
            if (rcfg.conf_sweep) {
                float orig_ct = conf_threshold;
                for (float ct : {0.45f, 0.55f, 0.65f, 0.72f}) {
                    conf_threshold = ct;
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "dspark-code-c%.2f", ct);
                    run_one(code_p, std::max(opts.gen_tokens, 160), true, buf);
                }
                conf_threshold = orig_ct;
            }
            if (rcfg.topp_sweep) {
                float orig_tp = expert_topp;
                for (float tp : {0.90f, 0.85f}) {
                    expert_topp = tp;
                    model.set_expert_topp(tp);
                    char b1[64], b2[64];
                    std::snprintf(b1, sizeof(b1), "dspark-code-topp%.2f", tp);
                    std::snprintf(b2, sizeof(b2), "dspark-struct-topp%.2f", tp);
                    run_one(prompt, std::min(opts.gen_tokens, 24), true, "warmup");
                    run_one(code_p, std::max(opts.gen_tokens, 160), true, b1);
                    run_one(easy_p, std::max(opts.gen_tokens, 160), true, b2);
                }
                expert_topp = orig_tp;
                model.set_expert_topp(orig_tp);
            }
        }
    }

    if (rcfg.prefill_bench) run_prefill_bench_suite(model, comm, rcfg);
    if (opts.batch_size >= 2) {
        run_batch_bench_suite(model, comm, tok, has_tok, opts, rcfg, conf_threshold, expert_topp);
    }
    print_linux_mem_summary(comm);
    return 0;
}

}  // namespace spark
