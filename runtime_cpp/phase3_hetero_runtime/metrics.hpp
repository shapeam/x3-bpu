#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

struct StageBreakdown {
    double bpu_qkv_us = 0.0;
    double bpu_out_us = 0.0;
    double bpu_mlp_us = 0.0;
    double ion_cache_us = 0.0;
    double cpu_attn_us = 0.0;
    double cpu_norm_quant_us = 0.0;
    double cpu_linear_us = 0.0;
    double total_e2e_us = 0.0;
};

struct AccuracyStats {
    double cosine = 0.0;
    double sqnr_db = 0.0;
    double mae = 0.0;
    double max_err = 0.0;
    double top1_match = -1.0;
    double top5_match = -1.0;
};

inline double ElapsedUs(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

inline AccuracyStats ComputeMaskedMetrics(const std::vector<float>& ref, const std::vector<float>& got,
                                          const int32_t* mask, int B, int L, int D) {
    double dot = 0.0, nr = 0.0, ng = 0.0, sq_err = 0.0, sq_sig = 0.0, abs_sum = 0.0, max_e = 0.0;
    size_t count = 0;
    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            if (mask != nullptr && mask[b * L + l] == 0) continue;
            size_t base = (static_cast<size_t>(b) * L + l) * D;
            for (int d = 0; d < D; ++d) {
                double r = ref[base + d];
                double g = got[base + d];
                double diff = r - g;
                dot += r * g;
                nr += r * r;
                ng += g * g;
                sq_err += diff * diff;
                sq_sig += r * r;
                double ad = std::abs(diff);
                abs_sum += ad;
                if (ad > max_e) max_e = ad;
                ++count;
            }
        }
    }
    AccuracyStats st;
    st.cosine = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
    double mse = sq_err / std::max<size_t>(count, 1);
    double sig = sq_sig / std::max<size_t>(count, 1);
    st.sqnr_db = 10.0 * std::log10((sig + 1e-12) / (mse + 1e-12));
    st.mae = abs_sum / std::max<size_t>(count, 1);
    st.max_err = max_e;
    return st;
}

inline void AppendPhase3Csv(const std::string& csv_path,
                            const std::string& model,
                            const std::string& mode,
                            const std::string& scheme,
                            int seq_len,
                            int threads,
                            int iters,
                            const StageBreakdown& avg,
                            double p50_e2e_us,
                            double p99_e2e_us,
                            double min_e2e_us,
                            const AccuracyStats& acc) {
    if (csv_path.empty()) return;
    std::filesystem::path p(csv_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    bool need_hdr = !std::filesystem::exists(p) || std::filesystem::file_size(p) == 0;
    std::ofstream ofs(csv_path, std::ios::app);
    if (!ofs) return;
    if (need_hdr) {
        ofs << "model,mode,scheme,seq_len,threads,iters,"
            << "bpu_qkv_us,bpu_out_us,bpu_mlp_us,ion_cache_us,cpu_attn_us,cpu_norm_quant_us,cpu_linear_us,"
            << "total_mean_us,total_p50_us,total_p99_us,total_min_us,"
            << "cosine,sqnr_db,mae,max_err,top1_match,top5_match\n";
    }
    ofs << std::fixed << std::setprecision(4)
        << model << "," << mode << "," << scheme << "," << seq_len << "," << threads << "," << iters << ","
        << avg.bpu_qkv_us << "," << avg.bpu_out_us << "," << avg.bpu_mlp_us << ","
        << avg.ion_cache_us << "," << avg.cpu_attn_us << "," << avg.cpu_norm_quant_us << "," << avg.cpu_linear_us << ","
        << avg.total_e2e_us << "," << p50_e2e_us << "," << p99_e2e_us << "," << min_e2e_us << ","
        << std::setprecision(6) << acc.cosine << "," << std::setprecision(3) << acc.sqnr_db << ","
        << std::setprecision(6) << acc.mae << "," << acc.max_err << ","
        << std::setprecision(4) << acc.top1_match << "," << acc.top5_match << "\n";
}
