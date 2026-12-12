#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef HAVE_OPENMP
#include <omp.h>
#endif

#include "bpu_subgraph.hpp"
#include "ion_mem_pool.hpp"
#include "neon_ops.hpp"

namespace fs = std::filesystem;

namespace {

inline double NowUs(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void BenchMemoryBandwidth(const std::string& csv_path) {
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream ofs(csv_path);
    ofs << "op,bytes,iters,mean_us,bw_gb_s\n";

    std::vector<size_t> sizes = {64 * 1024, 512 * 1024, 2 * 1024 * 1024, 8 * 1024 * 1024};
    for (size_t sz : sizes) {
        std::vector<uint8_t> src(sz, 1), dst(sz, 0);
        int iters = (sz <= 512 * 1024) ? 200 : 40;
        for (int w = 0; w < 5; ++w) std::memcpy(dst.data(), src.data(), sz);
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            std::memcpy(dst.data(), src.data(), sz);
        }
        auto t1 = std::chrono::steady_clock::now();
        double mean_us = NowUs(t0, t1) / iters;
        double gb_s = (static_cast<double>(sz) / (1024.0 * 1024.0 * 1024.0)) / (mean_us * 1e-6);
        std::cout << "[MemBW memcpy] bytes=" << sz << " -> " << std::fixed << std::setprecision(2)
                  << mean_us << " us (" << gb_s << " GB/s)\n";
        ofs << "memcpy," << sz << "," << iters << "," << mean_us << "," << gb_s << "\n";
    }

    // Transpose [L, D] -> [D, L] 带宽 (D=576, L=64..512)
    for (int L : {64, 256, 512}) {
        int D = 576;
        size_t sz = static_cast<size_t>(L) * D * sizeof(float);
        std::vector<float> src(L * D, 1.0f), dst(L * D, 0.0f);
        for (int w = 0; w < 10; ++w) x3neon::Transpose_LD_To_DL_F32(src.data(), dst.data(), L, D);
        int iters = 200;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) x3neon::Transpose_LD_To_DL_F32(src.data(), dst.data(), L, D);
        auto t1 = std::chrono::steady_clock::now();
        double mean_us = NowUs(t0, t1) / iters;
        double gb_s = (static_cast<double>(sz) / (1024.0 * 1024.0 * 1024.0)) / (mean_us * 1e-6);
        std::cout << "[MemBW transpose D=576 L=" << L << "] " << mean_us << " us (" << gb_s << " GB/s)\n";
        ofs << "transpose_L" << L << "," << sz << "," << iters << "," << mean_us << "," << gb_s << "\n";
    }
}

void BenchCpuSweep(const std::string& csv_path) {
    struct Spec { int D; int FFN; int H; int KV; std::string kind; std::vector<int> ls; };
    std::vector<Spec> specs = {
        {128, 512, 2, 2, "relu", {1, 16, 32, 64, 128, 256, 512}},
        {192, 768, 3, 3, "relu", {1, 16, 32, 64, 128, 256, 512}},
        {576, 1536, 9, 3, "swiglu", {1, 16, 32, 64, 128, 256, 512}},
        {768, 3072, 12, 12, "relu", {1, 16, 64, 256}},
    };

    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream ofs(csv_path);
    ofs << "D,FFN,kind,L,threads,qkv_us,ffn_us,attn_us,norm_us,total_us,gflops\n";

    for (const auto& sp : specs) {
        int qkv_out = (sp.D == 576) ? 960 : (3 * sp.D);
        int head_dim = sp.D / sp.H;
        std::vector<float> w_qkv(qkv_out * sp.D, 0.01f);
        std::vector<float> w_out(sp.D * sp.D, 0.01f);
        std::vector<float> w_g(sp.FFN * sp.D, 0.01f), w_u(sp.FFN * sp.D, 0.01f), w_d(sp.D * sp.FFN, 0.01f);
        std::vector<float> gamma(sp.D, 1.0f);

        std::vector<int> th_list = (sp.D == 128) ? std::vector<int>{1, 4} : std::vector<int>{4};
        for (int th : th_list) {
#ifdef HAVE_OPENMP
            omp_set_num_threads(th);
#endif
            for (int L : sp.ls) {
                std::vector<float> x(L * sp.D, 0.1f), norm(L * sp.D), qkv(L * qkv_out), ctx(L * sp.D);
                std::vector<float> out(L * sp.D), g_buf(L * sp.FFN), u_buf(L * sp.FFN), y(L * sp.D);
                std::vector<float> qh(sp.H * L * head_dim, 0.1f), kh(sp.KV * L * head_dim, 0.1f), vh(sp.KV * L * head_dim, 0.1f);

                int iters = (L <= 32) ? 30 : ((sp.D >= 576 && L >= 256) ? 6 : 15);
                int warmup = 2;

                double sum_qkv = 0, sum_ffn = 0, sum_attn = 0, sum_norm = 0;
                for (int it = 0; it < warmup + iters; ++it) {
                    auto t0 = std::chrono::steady_clock::now();
                    x3neon::RMSNorm_FP32_NEON(x.data(), gamma.data(), norm.data(), L, sp.D, 1e-5f);
                    auto t1 = std::chrono::steady_clock::now();

                    x3neon::Linear_FP32_NEON(norm.data(), w_qkv.data(), nullptr, qkv.data(), L, sp.D, qkv_out);
                    auto t2 = std::chrono::steady_clock::now();

                    x3neon::Attention_GQA_NEON(qh.data(), kh.data(), vh.data(), nullptr, (sp.D == 576),
                                               L, sp.H, sp.KV, head_dim, ctx.data(), nullptr, 1.0f, nullptr, false);
                    auto t3 = std::chrono::steady_clock::now();

                    x3neon::Linear_FP32_NEON(ctx.data(), w_out.data(), nullptr, out.data(), L, sp.D, sp.D);
                    x3neon::RMSNorm_FP32_NEON(out.data(), gamma.data(), norm.data(), L, sp.D, 1e-5f);
                    auto t4 = std::chrono::steady_clock::now();

                    if (sp.kind == "swiglu") {
                        x3neon::SwiGLU_MLP_FP32_NEON(norm.data(), w_g.data(), w_u.data(), w_d.data(),
                                                     y.data(), g_buf.data(), u_buf.data(), L, sp.D, sp.FFN);
                    } else {
                        x3neon::Linear_FP32_NEON(norm.data(), w_g.data(), nullptr, g_buf.data(), L, sp.D, sp.FFN);
                        for (int k = 0; k < L * sp.FFN; ++k) g_buf[k] = std::max(0.0f, g_buf[k]);
                        x3neon::Linear_FP32_NEON(g_buf.data(), w_d.data(), nullptr, y.data(), L, sp.FFN, sp.D);
                    }
                    auto t5 = std::chrono::steady_clock::now();

                    if (it >= warmup) {
                        sum_norm += NowUs(t0, t1) + NowUs(t3, t4) * 0.2;
                        sum_qkv += NowUs(t1, t2);
                        sum_attn += NowUs(t2, t3);
                        sum_ffn += NowUs(t4, t5) + NowUs(t3, t4) * 0.8;  // include out_proj in linear part
                    }
                }
                double qkv_us = sum_qkv / iters;
                double ffn_us = sum_ffn / iters;
                double attn_us = sum_attn / iters;
                double norm_us = sum_norm / iters;
                double tot_us = qkv_us + ffn_us + attn_us + norm_us;
                double linear_flops = 2.0 * L * (static_cast<double>(sp.D) * qkv_out +
                                                 static_cast<double>(sp.D) * sp.D +
                                                 (sp.kind == "swiglu" ? 3.0 : 2.0) * sp.D * sp.FFN);
                double gflops = linear_flops / ((qkv_us + ffn_us) * 1e3);
                std::cout << "[CPU Sweep] D=" << sp.D << " L=" << std::setw(3) << L << " th=" << th
                          << " | qkv=" << qkv_us << " ffn+out=" << ffn_us << " attn=" << attn_us
                          << " tot=" << tot_us << " us (" << std::setprecision(2) << gflops << " GFLOPS)\n";
                ofs << sp.D << "," << sp.FFN << "," << sp.kind << "," << L << "," << th << ","
                    << std::fixed << std::setprecision(2)
                    << qkv_us << "," << ffn_us << "," << attn_us << "," << norm_us << "," << tot_us << "," << gflops << "\n";
            }
        }
    }
}

void BenchDualCoreBpu(const std::string& bin_dir, const std::string& csv_path) {
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream ofs(csv_path);
    ofs << "model,mode,iters,wall_ms,per_req_us,speedup\n";

    for (int L : {64, 256}) {
        std::string bin_path = bin_dir + "/sweep_swiglu_D576_L" + std::to_string(L) + "__T3.bin";
        if (!fs::exists(bin_path)) continue;

        BpuSubgraph sub0, sub1;
        if (!sub0.Load(bin_path) || !sub1.Load(bin_path)) continue;
        IonMemPool pool;
        IonBuffer in0, out0, in1, out1;
        pool.AllocBuffer(sub0.InBytes(), in0);
        pool.AllocBuffer(sub0.OutBytes(), out0);
        pool.AllocBuffer(sub1.InBytes(), in1);
        pool.AllocBuffer(sub1.OutBytes(), out1);

        const int pairs = 100;
        // 1. Single core (core 0 executes 2*pairs sequentially)
        BpuCallTiming dummy{};
        for (int w = 0; w < 10; ++w) sub0.RunZeroCopy(in0, out0, HB_BPU_CORE_0, dummy);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2 * pairs; ++i) {
            sub0.RunZeroCopy(in0, out0, HB_BPU_CORE_0, dummy);
        }
        auto t1 = std::chrono::steady_clock::now();
        double seq_ms = NowUs(t0, t1) / 1000.0;
        double seq_per_req = (seq_ms * 1000.0) / (2 * pairs);

        // 2. Dual core concurrent (core 0 + core 1 simultaneously)
        for (int w = 0; w < 10; ++w) sub1.RunZeroCopy(in1, out1, HB_BPU_CORE_1, dummy);
        auto t2 = std::chrono::steady_clock::now();
        std::thread th0([&]() {
            BpuCallTiming dt{};
            for (int i = 0; i < pairs; ++i) sub0.RunZeroCopy(in0, out0, HB_BPU_CORE_0, dt);
        });
        std::thread th1([&]() {
            BpuCallTiming dt{};
            for (int i = 0; i < pairs; ++i) sub1.RunZeroCopy(in1, out1, HB_BPU_CORE_1, dt);
        });
        th0.join();
        th1.join();
        auto t3 = std::chrono::steady_clock::now();
        double dual_ms = NowUs(t2, t3) / 1000.0;
        double dual_per_req = (dual_ms * 1000.0) / (2 * pairs);
        double speedup = seq_per_req / dual_per_req;

        std::cout << "[Dual-Core BPU] L=" << L << " | 1-core=" << seq_per_req << " us/req | 2-core="
                  << dual_per_req << " us/req | speedup=" << std::setprecision(3) << speedup << "x\n";
        ofs << "swiglu_D576_L" << L << ",single_core0," << (2 * pairs) << "," << seq_ms << "," << seq_per_req << ",1.000\n";
        ofs << "swiglu_D576_L" << L << ",dual_core0_1," << (2 * pairs) << "," << dual_ms << "," << dual_per_req << "," << speedup << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string bin_dir = "models/phase4/bpu_bin";
    std::string out_dir = "bench/results";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bin-dir" && i + 1 < argc) bin_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    BenchMemoryBandwidth(out_dir + "/phase4_mem_bw.csv");
    BenchCpuSweep(out_dir + "/phase4_cpu_sweep.csv");
    BenchDualCoreBpu(bin_dir, out_dir + "/phase4_dual_core_bpu.csv");
    return 0;
}
