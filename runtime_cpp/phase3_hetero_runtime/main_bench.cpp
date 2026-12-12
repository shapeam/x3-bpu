#include <iostream>
#include <string>
#include <vector>

#include "bert_tiny_runner.hpp"
#include "smollm2_runner.hpp"

namespace {

void PrintUsage(const char* prog) {
    std::cout << "用法: " << prog << " [选项]\n"
              << "  --assets-dir <dir>    phase3_assets 目录 (默认 models/phase3_assets)\n"
              << "  --compiled-dir <dir>  compiled 模型根目录 (默认 models/phase2/compiled)\n"
              << "  --task <bert_tiny|smollm2|all>\n"
              << "  --mode <cpu_fp32|t0_naive|t3_fused|all>\n"
              << "  --bert-scheme <name>  (默认 smooth_a075)\n"
              << "  --smol-scheme <name>  (默认 smooth_a05)\n"
              << "  --threads <N>         (默认 4)\n"
              << "  --warmup <N>          (默认 5)\n"
              << "  --iters <N>           (默认 50)\n"
              << "  --csv <path>          输出 CSV 路径\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string assets_dir = "models/phase3_assets";
    std::string compiled_dir = "models/phase2/compiled";
    std::string task = "all";
    std::string mode = "all";
    std::string bert_scheme = "smooth_a075";
    std::string smol_scheme = "smooth_a05";
    int threads = 4;
    int warmup = 5;
    int iters = 50;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--assets-dir" && i + 1 < argc) assets_dir = argv[++i];
        else if (a == "--compiled-dir" && i + 1 < argc) compiled_dir = argv[++i];
        else if (a == "--task" && i + 1 < argc) task = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--bert-scheme" && i + 1 < argc) bert_scheme = argv[++i];
        else if (a == "--smol-scheme" && i + 1 < argc) smol_scheme = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "-h" || a == "--help") {
            PrintUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "未知参数: " << a << "\n";
            return 1;
        }
    }

    std::vector<std::string> modes = (mode == "all")
                                         ? std::vector<std::string>{"cpu_fp32", "t0_naive", "t3_fused"}
                                         : std::vector<std::string>{mode};

    if (task == "bert_tiny" || task == "all") {
        for (const auto& m : modes) {
            if (!RunBertTinyBenchmark(assets_dir + "/bert_tiny_assets.bin",
                                      compiled_dir + "/bert_tiny/" + bert_scheme,
                                      m, bert_scheme, threads, warmup, iters, csv_path)) {
                return 1;
            }
        }
    }

    if (task == "smollm2" || task == "all") {
        for (const auto& m : modes) {
            if (!RunSmolLM2Benchmark(assets_dir + "/smollm2_assets.bin",
                                     compiled_dir + "/smollm2/" + smol_scheme,
                                     0, 64, m, smol_scheme, threads, warmup, iters, csv_path)) {
                return 1;
            }
            if (!RunSmolLM2Benchmark(assets_dir + "/smollm2_assets.bin",
                                     compiled_dir + "/smollm2/" + smol_scheme,
                                     15, 64, m, smol_scheme, threads, warmup, iters, csv_path)) {
                return 1;
            }
            if (!RunSmolLM2Benchmark(assets_dir + "/smollm2_assets.bin",
                                     compiled_dir + "/smollm2/" + smol_scheme,
                                     0, 1, m, smol_scheme, threads, warmup, iters, csv_path)) {
                return 1;
            }
        }
    }

    return 0;
}
