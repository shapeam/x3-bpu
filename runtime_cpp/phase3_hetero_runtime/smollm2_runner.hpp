#pragma once

#include <string>

#include "metrics.hpp"

bool RunSmolLM2Benchmark(const std::string& assets_bin,
                         const std::string& compiled_dir,
                         int layer_idx,
                         int seq_len,
                         const std::string& mode,
                         const std::string& scheme,
                         int threads,
                         int warmup,
                         int iters,
                         const std::string& csv_path);
