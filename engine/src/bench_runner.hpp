#pragma once

#include <string>

namespace spark {

class DeepSeekV41Model;
class Communicator;

struct BenchCliOptions {
    std::string tokenizer_path;
    std::string tokens_csv;
    std::string prompt_text;
    int prompt_len = 32;
    int gen_tokens = 32;
    int batch_size = 0;
    float temperature = 0.0f;
    float conf_threshold = 0.60f;
    float expert_topp = 1.0f;
    bool enable_dspark = true;
    bool enable_copy_drafter = false;
};

int run_bench_cli(DeepSeekV41Model& model, Communicator& comm, const BenchCliOptions& opts);

}  // namespace spark
