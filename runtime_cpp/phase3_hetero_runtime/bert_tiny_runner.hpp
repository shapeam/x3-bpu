#pragma once

#include <string>

#include "metrics.hpp"

bool RunBertTinyBenchmark(const std::string& assets_bin,
                          const std::string& compiled_dir,
                          const std::string& mode,
                          const std::string& scheme,
                          int threads,
                          int warmup,
                          int iters,
                          const std::string& csv_path);
