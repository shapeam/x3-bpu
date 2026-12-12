#include "smollm2_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#ifdef HAVE_OPENMP
#include <omp.h>
#endif

#include "bpu_subgraph.hpp"
#include "ion_mem_pool.hpp"
#include "neon_ops.hpp"
#include "tensor_pack.hpp"

bool RunSmolLM2Benchmark(const std::string& assets_bin,
                         const std::string& compiled_dir,
                         int layer_idx,
                         int seq_len,
                         const std::string& mode,
                         const std::string& scheme,
                         int threads,
                         int warmup,
                         int iters,
                         const std::string& csv_path) {
#ifdef HAVE_OPENMP
    omp_set_num_threads(threads);
#endif
    TensorPack pack;
    if (!pack.Load(assets_bin)) {
        std::cerr << "[ERROR] Failed to load " << assets_bin << "\n";
        return false;
    }

    const float* meta = pack.FloatPtr("meta_params");
    const float eps = meta[0];
    const float theta = meta[1];
    const int D = static_cast<int>(meta[2]);       // 576
    const int H = static_cast<int>(meta[3]);       // 9
    const int KV_H = static_cast<int>(meta[4]);    // 3
    const int head_dim = D / H;                    // 64
    const int FFN = 1536;
    const int q_dim = H * head_dim;
    const int kv_dim = KV_H * head_dim;
    const int qkv_dim = q_dim + 2 * kv_dim;        // 960
    const int L = seq_len;

    std::string l_tag = "L" + std::to_string(layer_idx);
    std::string in_key = (L == 1) ? "eval_L0_L1_in" : ("eval_" + l_tag + "_in");
    std::string out_key = (L == 1) ? "eval_L0_L1_out" : ("eval_" + l_tag + "_out");
    const auto& in_td = pack.Get(in_key);
    const auto& ref_td = pack.Get(out_key);
    const int B = static_cast<int>(in_td.shape[0]);
    const int32_t* attn_mask = (L == 1) ? nullptr : pack.IntPtr("eval_attn_mask");

    BpuSubgraph qkv_sub, out_sub, mlp_sub;
    IonMemPool pool;
    IonBuffer ion_qkv_in, ion_qkv_out, ion_out_in, ion_out_out, ion_mlp_in, ion_mlp_out;

    bool use_bpu = (mode != "cpu_fp32");
    bool is_t3 = (mode == "t3_fused");
    std::string suffix = is_t3 ? "__T3.bin" : "__T0.bin";

    if (use_bpu) {
        std::string prefix = compiled_dir + "/" + l_tag + "_L" + std::to_string(L);
        if (!qkv_sub.Load(prefix + "_sub0_qkv" + suffix) ||
            !out_sub.Load(prefix + "_sub1_out" + suffix) ||
            !mlp_sub.Load(prefix + "_sub2_mlp" + suffix)) {
            return false;
        }
        if (!pool.AllocBuffer(qkv_sub.InBytes(), ion_qkv_in) ||
            !pool.AllocBuffer(qkv_sub.OutBytes(), ion_qkv_out) ||
            !pool.AllocBuffer(out_sub.InBytes(), ion_out_in) ||
            !pool.AllocBuffer(out_sub.OutBytes(), ion_out_out) ||
            !pool.AllocBuffer(mlp_sub.InBytes(), ion_mlp_in) ||
            !pool.AllocBuffer(mlp_sub.OutBytes(), ion_mlp_out)) {
            return false;
        }
    }

    std::vector<float> normed1(L * D), normed2(L * D), h_buf(L * D), attn_ld(L * D), mlp_ld(L * D), ctx_buf(L * D);
    std::vector<float> q_head(H * L * head_dim), k_head(KV_H * L * head_dim), v_head(KV_H * L * head_dim);
    std::vector<float> cpu_qkv(L * qkv_dim), cpu_gate(L * FFN), cpu_up(L * FFN);

    const float* in_norm_orig = pack.FloatPtr(l_tag + "_in_norm_w");
    const float* post_norm_orig = pack.FloatPtr(l_tag + "_post_norm_w");
    std::string sp = scheme + "_" + l_tag + "_";
    const float* in_norm_abs = pack.FloatPtr(sp + "in_norm_w_abs");
    const float* post_norm_abs = pack.FloatPtr(sp + "post_norm_w_abs");
    const float* inv_s_out = pack.FloatPtr(sp + "inv_s_out");

    auto run_one_sample = [&](int b_idx, float* out_ld, StageBreakdown& bd) -> bool {
        const float* x_in = in_td.f32.data() + static_cast<size_t>(b_idx) * L * D;
        const int32_t* mask_ptr = attn_mask ? (attn_mask + b_idx * L) : nullptr;

        if (mode == "cpu_fp32") {
            auto t0 = std::chrono::steady_clock::now();
            x3neon::RMSNorm_FP32_NEON(x_in, in_norm_orig, normed1.data(), L, D, eps);
            auto t1 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t0, t1);

            x3neon::Linear_FP32_NEON(normed1.data(), pack.FloatPtr(l_tag + "_qkv_w"), nullptr, cpu_qkv.data(), L, D, qkv_dim);
            auto t2 = std::chrono::steady_clock::now();
            bd.cpu_linear_us += ElapsedUs(t1, t2);

            for (int h = 0; h < H; ++h) {
                for (int l = 0; l < L; ++l) {
                    std::memcpy(q_head.data() + (h * L + l) * head_dim, cpu_qkv.data() + l * qkv_dim + h * head_dim, head_dim * sizeof(float));
                }
            }
            for (int h = 0; h < KV_H; ++h) {
                for (int l = 0; l < L; ++l) {
                    std::memcpy(k_head.data() + (h * L + l) * head_dim, cpu_qkv.data() + l * qkv_dim + q_dim + h * head_dim, head_dim * sizeof(float));
                    std::memcpy(v_head.data() + (h * L + l) * head_dim, cpu_qkv.data() + l * qkv_dim + q_dim + kv_dim + h * head_dim, head_dim * sizeof(float));
                }
            }
            x3neon::ApplyRoPE_InPlace_NEON(q_head.data(), k_head.data(), H, KV_H, L, head_dim, theta);
            x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), mask_ptr, true,
                                       L, H, KV_H, head_dim, ctx_buf.data(), nullptr, 1.0f, nullptr, false);
            auto t3 = std::chrono::steady_clock::now();
            bd.cpu_attn_us += ElapsedUs(t2, t3);

            x3neon::Linear_FP32_NEON(ctx_buf.data(), pack.FloatPtr(l_tag + "_out_w"), nullptr, attn_ld.data(), L, D, D);
            auto t4 = std::chrono::steady_clock::now();
            bd.cpu_linear_us += ElapsedUs(t3, t4);

            x3neon::Add_FP32_NEON(x_in, attn_ld.data(), h_buf.data(), L * D);
            x3neon::RMSNorm_FP32_NEON(h_buf.data(), post_norm_orig, normed2.data(), L, D, eps);
            auto t5 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t4, t5);

            x3neon::SwiGLU_MLP_FP32_NEON(normed2.data(), pack.FloatPtr(l_tag + "_gate_w"),
                                         pack.FloatPtr(l_tag + "_up_w"), pack.FloatPtr(l_tag + "_down_w"),
                                         mlp_ld.data(), cpu_gate.data(), cpu_up.data(), L, D, FFN);
            auto t6 = std::chrono::steady_clock::now();
            bd.cpu_linear_us += ElapsedUs(t5, t6);

            x3neon::Add_FP32_NEON(h_buf.data(), mlp_ld.data(), out_ld, L * D);
            auto t7 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t6, t7);
        } else if (mode == "t0_naive") {
            auto t0 = std::chrono::steady_clock::now();
            x3neon::RMSNorm_FP32_NEON(x_in, in_norm_abs, normed1.data(), L, D, eps);
            x3neon::Transpose_LD_To_DL_F32(normed1.data(), ion_qkv_in.Ptr<float>(), L, D);
            auto t1 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t0, t1);

            BpuCallTiming bt{};
            if (!qkv_sub.RunZeroCopy(ion_qkv_in, ion_qkv_out, HB_BPU_CORE_ANY, bt)) return false;
            bd.bpu_qkv_us += bt.infer_us;
            bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

            auto t2 = std::chrono::steady_clock::now();
            x3neon::Unpack_NCHW_F32_To_HeadQKV(ion_qkv_out.Ptr<float>(), q_head.data(), k_head.data(), v_head.data(), L, H, KV_H, head_dim);
            x3neon::ApplyRoPE_InPlace_NEON(q_head.data(), k_head.data(), H, KV_H, L, head_dim, theta);
            x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), mask_ptr, true,
                                       L, H, KV_H, head_dim, ctx_buf.data(), nullptr, 1.0f, nullptr, false);
            float* out_f = ion_out_in.Ptr<float>();
            for (int l = 0; l < L; ++l) {
                for (int c = 0; c < D; ++c) {
                    out_f[c * L + l] = ctx_buf[l * D + c] * inv_s_out[c];
                }
            }
            auto t3 = std::chrono::steady_clock::now();
            bd.cpu_attn_us += ElapsedUs(t2, t3);

            bt = {};
            if (!out_sub.RunZeroCopy(ion_out_in, ion_out_out, HB_BPU_CORE_ANY, bt)) return false;
            bd.bpu_out_us += bt.infer_us;
            bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

            auto t4 = std::chrono::steady_clock::now();
            x3neon::Transpose_DL_To_LD_Add_F32(ion_out_out.Ptr<float>(), x_in, h_buf.data(), L, D);
            x3neon::RMSNorm_FP32_NEON(h_buf.data(), post_norm_abs, normed2.data(), L, D, eps);
            x3neon::Transpose_LD_To_DL_F32(normed2.data(), ion_mlp_in.Ptr<float>(), L, D);
            auto t5 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t4, t5);

            bt = {};
            if (!mlp_sub.RunZeroCopy(ion_mlp_in, ion_mlp_out, HB_BPU_CORE_ANY, bt)) return false;
            bd.bpu_mlp_us += bt.infer_us;
            bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

            auto t6 = std::chrono::steady_clock::now();
            x3neon::Transpose_DL_To_LD_Add_F32(ion_mlp_out.Ptr<float>(), h_buf.data(), out_ld, L, D);
            auto t7 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t6, t7);
        } else {
            // t3_fused: 零拷贝 + 原位 NEON RMSNorm->S8 / S32->RoPE->Attn->S8 / S32->Add->RMSNorm->S8
            auto t0 = std::chrono::steady_clock::now();
            x3neon::RMSNorm_QuantS8_NEON(x_in, in_norm_abs, ion_qkv_in.Ptr<int8_t>(),
                                         L, D, eps, 1.0f / qkv_sub.InScale0());
            auto t1 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t0, t1);

            BpuCallTiming bt{};
            if (!qkv_sub.RunZeroCopy(ion_qkv_in, ion_qkv_out, HB_BPU_CORE_ANY, bt)) return false;
            bd.bpu_qkv_us += bt.infer_us;
            bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

            auto t2 = std::chrono::steady_clock::now();
            x3neon::DequantS32_To_HeadQKV_NEON(ion_qkv_out.Ptr<int32_t>(), qkv_sub.OutAlignedW(),
                                               qkv_sub.OutScales().data(),
                                               q_head.data(), k_head.data(), v_head.data(), L, H, KV_H, head_dim);
            x3neon::ApplyRoPE_InPlace_NEON(q_head.data(), k_head.data(), H, KV_H, L, head_dim, theta);
            x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), mask_ptr, true,
                                       L, H, KV_H, head_dim, nullptr,
                                       inv_s_out, 1.0f / out_sub.InScale0(), ion_out_in.Ptr<int8_t>(), false);
            auto t3 = std::chrono::steady_clock::now();
            bd.cpu_attn_us += ElapsedUs(t2, t3);

            bt = {};
            if (!out_sub.RunZeroCopy(ion_out_in, ion_out_out, HB_BPU_CORE_ANY, bt)) return false;
            bd.bpu_out_us += bt.infer_us;
            bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

            auto t4 = std::chrono::steady_clock::now();
            x3neon::DequantS32_Transpose_Add_NEON(ion_out_out.Ptr<int32_t>(), out_sub.OutAlignedW(),
                                                  out_sub.OutScales().data(), x_in, h_buf.data(), L, D);
            x3neon::RMSNorm_QuantS8_NEON(h_buf.data(), post_norm_abs, ion_mlp_in.Ptr<int8_t>(),
                                         L, D, eps, 1.0f / mlp_sub.InScale0());
            auto t5 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t4, t5);

            bt = {};
            if (!mlp_sub.RunZeroCopy(ion_mlp_in, ion_mlp_out, HB_BPU_CORE_ANY, bt)) return false;
            bd.bpu_mlp_us += bt.infer_us;
            bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

            auto t6 = std::chrono::steady_clock::now();
            x3neon::DequantS32_Transpose_Add_NEON(ion_mlp_out.Ptr<int32_t>(), mlp_sub.OutAlignedW(),
                                                  mlp_sub.OutScales().data(), h_buf.data(), out_ld, L, D);
            auto t7 = std::chrono::steady_clock::now();
            bd.cpu_norm_quant_us += ElapsedUs(t6, t7);
        }
        return true;
    };

    // 1. 数值对齐
    std::vector<float> all_out(B * L * D);
    StageBreakdown dummy_bd{};
    for (int b = 0; b < B; ++b) {
        if (!run_one_sample(b, all_out.data() + b * L * D, dummy_bd)) return false;
    }
    AccuracyStats acc = ComputeMaskedMetrics(ref_td.f32, all_out, attn_mask, B, L, D);

    // 2. 性能压测
    std::vector<float> sink(L * D);
    for (int w = 0; w < warmup; ++w) {
        StageBreakdown wb{};
        if (!run_one_sample(w % B, sink.data(), wb)) return false;
    }

    StageBreakdown sum{};
    std::vector<double> e2e_samples;
    e2e_samples.reserve(iters);
    for (int it = 0; it < iters; ++it) {
        StageBreakdown cur{};
        auto ts = std::chrono::steady_clock::now();
        if (!run_one_sample(it % B, sink.data(), cur)) return false;
        auto te = std::chrono::steady_clock::now();
        cur.total_e2e_us = ElapsedUs(ts, te);

        sum.bpu_qkv_us += cur.bpu_qkv_us;
        sum.bpu_out_us += cur.bpu_out_us;
        sum.bpu_mlp_us += cur.bpu_mlp_us;
        sum.ion_cache_us += cur.ion_cache_us;
        sum.cpu_attn_us += cur.cpu_attn_us;
        sum.cpu_norm_quant_us += cur.cpu_norm_quant_us;
        sum.cpu_linear_us += cur.cpu_linear_us;
        sum.total_e2e_us += cur.total_e2e_us;
        e2e_samples.push_back(cur.total_e2e_us);
    }

    double inv_n = 1.0 / static_cast<double>(iters);
    sum.bpu_qkv_us *= inv_n;
    sum.bpu_out_us *= inv_n;
    sum.bpu_mlp_us *= inv_n;
    sum.ion_cache_us *= inv_n;
    sum.cpu_attn_us *= inv_n;
    sum.cpu_norm_quant_us *= inv_n;
    sum.cpu_linear_us *= inv_n;
    sum.total_e2e_us *= inv_n;

    std::sort(e2e_samples.begin(), e2e_samples.end());
    double p50 = e2e_samples[static_cast<size_t>(0.50 * (iters - 1))];
    double p99 = e2e_samples[static_cast<size_t>(0.99 * (iters - 1))];
    double min_v = e2e_samples.front();

    std::cout << std::fixed << std::setprecision(2)
              << "[SmolLM2 " << l_tag << " L=" << L << " | mode=" << mode << " | scheme=" << scheme << " | th=" << threads << "]\n"
              << "  total_e2e=" << sum.total_e2e_us << " us (p50=" << p50 << ", p99=" << p99 << ", min=" << min_v << ")\n"
              << "  breakdown: bpu_qkv=" << sum.bpu_qkv_us << ", bpu_out=" << sum.bpu_out_us
              << ", bpu_mlp=" << sum.bpu_mlp_us << ", ion_cache=" << sum.ion_cache_us
              << ", cpu_attn=" << sum.cpu_attn_us << ", cpu_norm_quant=" << sum.cpu_norm_quant_us
              << ", cpu_linear=" << sum.cpu_linear_us << "\n"
              << std::setprecision(6)
              << "  accuracy : cos=" << acc.cosine << ", SQNR=" << std::setprecision(2) << acc.sqnr_db
              << " dB, MAE=" << std::setprecision(5) << acc.mae << ", MaxErr=" << acc.max_err << "\n";

    AppendPhase3Csv(csv_path, "smollm2_" + l_tag, mode, scheme, L, threads, iters, sum, p50, p99, min_v, acc);
    return true;
}
