#include "bert_tiny_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#ifdef HAVE_OPENMP
#include <omp.h>
#endif

#include "bpu_subgraph.hpp"
#include "ion_mem_pool.hpp"
#include "neon_ops.hpp"
#include "tensor_pack.hpp"

namespace {

void EvalBertMaskAccuracy(const std::vector<float>& logits,
                          const std::vector<float>& ref_logits,
                          const int32_t* input_ids,
                          int B, int L, int V,
                          double& top1_acc, double& top5_acc) {
    int hits1 = 0, hits5 = 0, total = 0;
    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            if (input_ids[b * L + l] != 103) continue;
            size_t off = (static_cast<size_t>(b) * L + l) * V;
            const float* r = ref_logits.data() + off;
            const float* g = logits.data() + off;
            int ref_best = static_cast<int>(std::max_element(r, r + V) - r);
            int got_best = static_cast<int>(std::max_element(g, g + V) - g);
            if (got_best == ref_best) ++hits1;

            float ref_val = g[ref_best];
            int greater = 0;
            for (int v = 0; v < V; ++v) {
                if (g[v] > ref_val) ++greater;
            }
            if (greater < 5) ++hits5;
            ++total;
        }
    }
    top1_acc = total > 0 ? static_cast<double>(hits1) / total : -1.0;
    top5_acc = total > 0 ? static_cast<double>(hits5) / total : -1.0;
}

}  // namespace

bool RunBertTinyBenchmark(const std::string& assets_bin,
                          const std::string& compiled_dir,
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

    const auto& emb_td = pack.Get("eval_emb_hidden");
    const int B = static_cast<int>(emb_td.shape[0]);
    const int L = static_cast<int>(emb_td.shape[1]);
    const int D = static_cast<int>(emb_td.shape[2]);
    const int H = 2, head_dim = 64, FFN = 512;
    const float eps = 1e-12f;

    const auto& ref_l1_td = pack.Get("eval_l1_out");
    const auto& ref_log_td = pack.Get("eval_logits");
    const int V = static_cast<int>(ref_log_td.shape[2]);
    const int32_t* input_ids = pack.IntPtr("eval_input_ids");
    const int32_t* attn_mask = pack.IntPtr("eval_attn_mask");

    BpuSubgraph qkv_sub[2], out_sub[2], ffn_sub[2];
    IonMemPool pool;
    IonBuffer ion_qkv_in[2], ion_qkv_out[2], ion_out_in[2], ion_out_out[2], ion_ffn_in[2], ion_ffn_out[2];

    bool use_bpu = (mode != "cpu_fp32");
    bool is_t3 = (mode == "t3_fused");
    std::string suffix = is_t3 ? "__T3.bin" : "__T0.bin";

    if (use_bpu) {
        for (int li = 0; li < 2; ++li) {
            std::string prefix = compiled_dir + "/L" + std::to_string(li);
            if (!qkv_sub[li].Load(prefix + "_sub0_qkv" + suffix) ||
                !out_sub[li].Load(prefix + "_sub1_out" + suffix) ||
                !ffn_sub[li].Load(prefix + "_sub2_ffn" + suffix)) {
                return false;
            }
            if (!pool.AllocBuffer(qkv_sub[li].InBytes(), ion_qkv_in[li]) ||
                !pool.AllocBuffer(qkv_sub[li].OutBytes(), ion_qkv_out[li]) ||
                !pool.AllocBuffer(out_sub[li].InBytes(), ion_out_in[li]) ||
                !pool.AllocBuffer(out_sub[li].OutBytes(), ion_out_out[li]) ||
                !pool.AllocBuffer(ffn_sub[li].InBytes(), ion_ffn_in[li]) ||
                !pool.AllocBuffer(ffn_sub[li].OutBytes(), ion_ffn_out[li])) {
                return false;
            }
        }
    }

    // 工作缓冲区（循环外预分配，零动态分配）
    std::vector<float> q_head(H * L * head_dim), k_head(H * L * head_dim), v_head(H * L * head_dim);
    std::vector<float> ctx_buf(L * D), attn_ld(L * D), ffn_ld(L * D);
    std::vector<float> h_buf(L * D), n1_raw(L * D), n2_raw(L * D);
    std::vector<float> cpu_qkv(L * 3 * D), cpu_ffn(L * FFN);
    std::vector<float> t0_nchw_buf(L * 3 * D);

    // 预取权重指针
    const float* norm1_w[2] = {pack.FloatPtr("L0_norm1_w"), pack.FloatPtr("L1_norm1_w")};
    const float* norm1_b[2] = {pack.FloatPtr("L0_norm1_b"), pack.FloatPtr("L1_norm1_b")};
    const float* norm2_w[2] = {pack.FloatPtr("L0_norm2_w"), pack.FloatPtr("L1_norm2_w")};
    const float* norm2_b[2] = {pack.FloatPtr("L0_norm2_b"), pack.FloatPtr("L1_norm2_b")};

    std::string sp = scheme + "_";
    const float* inv_s_qkv[2] = {pack.FloatPtr(sp + "L0_inv_s_qkv"), pack.FloatPtr(sp + "L1_inv_s_qkv")};
    const float* inv_s_out[2] = {pack.FloatPtr(sp + "L0_inv_s_out"), pack.FloatPtr(sp + "L1_inv_s_out")};
    const float* norm1_w_abs[2] = {pack.FloatPtr(sp + "L0_norm1_w_abs"), pack.FloatPtr(sp + "L1_norm1_w_abs")};
    const float* norm1_b_abs[2] = {pack.FloatPtr(sp + "L0_norm1_b_abs"), pack.FloatPtr(sp + "L1_norm1_b_abs")};

    auto run_one_sample = [&](int b_idx, float* out_l1_ld, StageBreakdown& bd) -> bool {
        const float* x_in = emb_td.f32.data() + static_cast<size_t>(b_idx) * L * D;
        const int32_t* mask_ptr = attn_mask + b_idx * L;

        std::memcpy(n2_raw.data(), x_in, static_cast<size_t>(L * D) * sizeof(float));

        for (int li = 0; li < 2; ++li) {
            const float* layer_x = n2_raw.data();

            if (mode == "cpu_fp32") {
                auto t0 = std::chrono::steady_clock::now();
                x3neon::Linear_FP32_NEON(layer_x, pack.FloatPtr("L" + std::to_string(li) + "_qkv_w"),
                                         pack.FloatPtr("L" + std::to_string(li) + "_qkv_b"), cpu_qkv.data(), L, D, 3 * D);
                auto t1 = std::chrono::steady_clock::now();
                bd.cpu_linear_us += ElapsedUs(t0, t1);

                // Unpack [L, 3*D] -> [H, L, head_dim]
                for (int h = 0; h < H; ++h) {
                    for (int l = 0; l < L; ++l) {
                        std::memcpy(q_head.data() + (h * L + l) * head_dim, cpu_qkv.data() + l * 3 * D + h * head_dim, head_dim * sizeof(float));
                        std::memcpy(k_head.data() + (h * L + l) * head_dim, cpu_qkv.data() + l * 3 * D + D + h * head_dim, head_dim * sizeof(float));
                        std::memcpy(v_head.data() + (h * L + l) * head_dim, cpu_qkv.data() + l * 3 * D + 2 * D + h * head_dim, head_dim * sizeof(float));
                    }
                }
                x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), mask_ptr, false,
                                           L, H, H, head_dim, ctx_buf.data(), nullptr, 1.0f, nullptr, false);
                auto t2 = std::chrono::steady_clock::now();
                bd.cpu_attn_us += ElapsedUs(t1, t2);

                x3neon::Linear_FP32_NEON(ctx_buf.data(), pack.FloatPtr("L" + std::to_string(li) + "_out_w"),
                                         pack.FloatPtr("L" + std::to_string(li) + "_out_b"), attn_ld.data(), L, D, D);
                auto t3 = std::chrono::steady_clock::now();
                bd.cpu_linear_us += ElapsedUs(t2, t3);

                x3neon::LayerNorm_FP32_NEON(layer_x, attn_ld.data(), norm1_w[li], norm1_b[li], h_buf.data(), n1_raw.data(), L, D, eps);
                auto t4 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t3, t4);

                x3neon::Linear_FP32_NEON(n1_raw.data(), pack.FloatPtr("L" + std::to_string(li) + "_ff1_w"),
                                         pack.FloatPtr("L" + std::to_string(li) + "_ff1_b"), cpu_ffn.data(), L, D, FFN);
                x3neon::GELU_FP32_InPlace(cpu_ffn.data(), L * FFN);
                x3neon::Linear_FP32_NEON(cpu_ffn.data(), pack.FloatPtr("L" + std::to_string(li) + "_ff2_w"),
                                         pack.FloatPtr("L" + std::to_string(li) + "_ff2_b"), ffn_ld.data(), L, FFN, D);
                auto t5 = std::chrono::steady_clock::now();
                bd.cpu_linear_us += ElapsedUs(t4, t5);

                x3neon::LayerNorm_FP32_NEON(n1_raw.data(), ffn_ld.data(), norm2_w[li], norm2_b[li], nullptr, n2_raw.data(), L, D, eps);
                auto t6 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t5, t6);
            } else if (mode == "t0_naive") {
                // T0 朴素异构：每层输入先做 inv_s_qkv 缩放 + NCHW 转置
                auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < L; ++l) {
                    for (int c = 0; c < D; ++c) {
                        t0_nchw_buf[c * L + l] = layer_x[l * D + c] * inv_s_qkv[li][c];
                    }
                }
                std::memcpy(ion_qkv_in[li].Ptr<float>(), t0_nchw_buf.data(), static_cast<size_t>(L * D) * sizeof(float));
                auto t1 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t0, t1);

                BpuCallTiming bt{};
                if (!qkv_sub[li].RunZeroCopy(ion_qkv_in[li], ion_qkv_out[li], HB_BPU_CORE_ANY, bt)) return false;
                bd.bpu_qkv_us += bt.infer_us;
                bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

                auto t2 = std::chrono::steady_clock::now();
                x3neon::Unpack_NCHW_F32_To_HeadQKV(ion_qkv_out[li].Ptr<float>(), q_head.data(), k_head.data(), v_head.data(), L, H, H, head_dim);
                x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), mask_ptr, false,
                                           L, H, H, head_dim, ctx_buf.data(), nullptr, 1.0f, nullptr, false);
                for (int l = 0; l < L; ++l) {
                    for (int c = 0; c < D; ++c) {
                        ion_out_in[li].Ptr<float>()[c * L + l] = ctx_buf[l * D + c] * inv_s_out[li][c];
                    }
                }
                auto t3 = std::chrono::steady_clock::now();
                bd.cpu_attn_us += ElapsedUs(t2, t3);

                bt = {};
                if (!out_sub[li].RunZeroCopy(ion_out_in[li], ion_out_out[li], HB_BPU_CORE_ANY, bt)) return false;
                bd.bpu_out_us += bt.infer_us;
                bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

                auto t4 = std::chrono::steady_clock::now();
                x3neon::Transpose_DL_To_LD_Add_F32(ion_out_out[li].Ptr<float>(), layer_x, h_buf.data(), L, D);
                x3neon::LayerNorm_FP32_NEON(h_buf.data(), nullptr, norm1_w[li], norm1_b[li], nullptr, n1_raw.data(), L, D, eps);
                // FFN 输入使用吸收后 norm1
                x3neon::LayerNorm_FP32_NEON(h_buf.data(), nullptr, norm1_w_abs[li], norm1_b_abs[li], nullptr, t0_nchw_buf.data(), L, D, eps);
                x3neon::Transpose_LD_To_DL_F32(t0_nchw_buf.data(), ion_ffn_in[li].Ptr<float>(), L, D);
                auto t5 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t4, t5);

                bt = {};
                if (!ffn_sub[li].RunZeroCopy(ion_ffn_in[li], ion_ffn_out[li], HB_BPU_CORE_ANY, bt)) return false;
                bd.bpu_mlp_us += bt.infer_us;
                bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

                auto t6 = std::chrono::steady_clock::now();
                x3neon::Transpose_DL_To_LD_Add_F32(ion_ffn_out[li].Ptr<float>(), n1_raw.data(), h_buf.data(), L, D);
                x3neon::LayerNorm_FP32_NEON(h_buf.data(), nullptr, norm2_w[li], norm2_b[li], nullptr, n2_raw.data(), L, D, eps);
                auto t7 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t6, t7);
            } else {
                // t3_fused: ION 零拷贝 + T3 S8/S32 直通 + ARM NEON 原位融合
                if (li == 0) {
                    auto t0 = std::chrono::steady_clock::now();
                    x3neon::Quantize_F32_To_S8_Smooth_NEON(layer_x, inv_s_qkv[0], ion_qkv_in[0].Ptr<int8_t>(),
                                                           L, D, 1.0f / qkv_sub[0].InScale0());
                    auto t1 = std::chrono::steady_clock::now();
                    bd.cpu_norm_quant_us += ElapsedUs(t0, t1);
                }

                BpuCallTiming bt{};
                if (!qkv_sub[li].RunZeroCopy(ion_qkv_in[li], ion_qkv_out[li], HB_BPU_CORE_ANY, bt)) return false;
                bd.bpu_qkv_us += bt.infer_us;
                bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

                auto t2 = std::chrono::steady_clock::now();
                x3neon::DequantS32_To_HeadQKV_NEON(ion_qkv_out[li].Ptr<int32_t>(), qkv_sub[li].OutAlignedW(),
                                                   qkv_sub[li].OutScales().data(),
                                                   q_head.data(), k_head.data(), v_head.data(), L, H, H, head_dim);
                x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), mask_ptr, false,
                                           L, H, H, head_dim, nullptr,
                                           inv_s_out[li], 1.0f / out_sub[li].InScale0(), ion_out_in[li].Ptr<int8_t>(), false);
                auto t3 = std::chrono::steady_clock::now();
                bd.cpu_attn_us += ElapsedUs(t2, t3);

                bt = {};
                if (!out_sub[li].RunZeroCopy(ion_out_in[li], ion_out_out[li], HB_BPU_CORE_ANY, bt)) return false;
                bd.bpu_out_us += bt.infer_us;
                bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

                auto t4 = std::chrono::steady_clock::now();
                x3neon::DequantS32_Transpose_Add_NEON(ion_out_out[li].Ptr<int32_t>(), out_sub[li].OutAlignedW(),
                                                      out_sub[li].OutScales().data(), layer_x, h_buf.data(), L, D);
                x3neon::LayerNorm_Fused_QuantS8_NEON(h_buf.data(), nullptr,
                                                     norm1_w[li], norm1_b[li],
                                                     norm1_w_abs[li], norm1_b_abs[li],
                                                     nullptr, n1_raw.data(), ion_ffn_in[li].Ptr<int8_t>(),
                                                     L, D, eps, 1.0f / ffn_sub[li].InScale0());
                auto t5 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t4, t5);

                bt = {};
                if (!ffn_sub[li].RunZeroCopy(ion_ffn_in[li], ion_ffn_out[li], HB_BPU_CORE_ANY, bt)) return false;
                bd.bpu_mlp_us += bt.infer_us;
                bd.ion_cache_us += bt.flush_us + bt.invalidate_us;

                auto t6 = std::chrono::steady_clock::now();
                x3neon::DequantS32_Transpose_Add_NEON(ion_ffn_out[li].Ptr<int32_t>(), ffn_sub[li].OutAlignedW(),
                                                      ffn_sub[li].OutScales().data(), n1_raw.data(), h_buf.data(), L, D);
                if (li == 0) {
                    // 直接将 Layer 0 输出的 norm2 与 Layer 1 qkv 平滑因子/量化融合：此处先算标准 norm2，再用 inv_s_qkv[1] 量化进 L1 ION
                    x3neon::LayerNorm_FP32_NEON(h_buf.data(), nullptr, norm2_w[0], norm2_b[0], nullptr, n2_raw.data(), L, D, eps);
                    x3neon::Quantize_F32_To_S8_Smooth_NEON(n2_raw.data(), inv_s_qkv[1], ion_qkv_in[1].Ptr<int8_t>(),
                                                           L, D, 1.0f / qkv_sub[1].InScale0());
                } else {
                    x3neon::LayerNorm_FP32_NEON(h_buf.data(), nullptr, norm2_w[1], norm2_b[1], nullptr, n2_raw.data(), L, D, eps);
                }
                auto t7 = std::chrono::steady_clock::now();
                bd.cpu_norm_quant_us += ElapsedUs(t6, t7);
            }
        }

        std::memcpy(out_l1_ld, n2_raw.data(), static_cast<size_t>(L * D) * sizeof(float));
        return true;
    };

    // 1. 全量 8 条样本数值对齐 + MaskedLM Head
    std::vector<float> all_l1_out(B * L * D);
    StageBreakdown dummy_bd{};
    for (int b = 0; b < B; ++b) {
        if (!run_one_sample(b, all_l1_out.data() + b * L * D, dummy_bd)) return false;
    }

    AccuracyStats acc = ComputeMaskedMetrics(ref_l1_td.f32, all_l1_out, attn_mask, B, L, D);

    // 跑 MaskedLM Head 计算 Top-1 / Top-5
    std::vector<float> lm_h(B * L * D), lm_logits(B * L * V);
    const float* dw = pack.FloatPtr("lm_dense_w");
    const float* db = pack.FloatPtr("lm_dense_b");
    const float* lw = pack.FloatPtr("lm_ln_w");
    const float* lb = pack.FloatPtr("lm_ln_b");
    const float* decw = pack.FloatPtr("lm_dec_w");
    const float* decb = pack.FloatPtr("lm_dec_b");
    for (int b = 0; b < B; ++b) {
        float* src = all_l1_out.data() + b * L * D;
        float* h = lm_h.data() + b * L * D;
        x3neon::Linear_FP32_NEON(src, dw, db, h, L, D, D);
        x3neon::GELU_FP32_InPlace(h, L * D);
        x3neon::LayerNorm_FP32_NEON(h, nullptr, lw, lb, nullptr, h, L, D, eps);
        x3neon::Linear_FP32_NEON(h, decw, decb, lm_logits.data() + b * L * V, L, D, V);
    }
    EvalBertMaskAccuracy(lm_logits, ref_log_td.f32, input_ids, B, L, V, acc.top1_match, acc.top5_match);

    // 2. 延时微基准采集（单样本 L=64 循环 warmup + iters）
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

    auto inv_n = 1.0 / static_cast<double>(iters);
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
              << "[BERT-Tiny 2L | mode=" << mode << " | scheme=" << scheme << " | th=" << threads << "]\n"
              << "  total_e2e=" << sum.total_e2e_us << " us (p50=" << p50 << ", p99=" << p99 << ", min=" << min_v << ")\n"
              << "  breakdown: bpu_qkv=" << sum.bpu_qkv_us << ", bpu_out=" << sum.bpu_out_us
              << ", bpu_ffn=" << sum.bpu_mlp_us << ", ion_cache=" << sum.ion_cache_us
              << ", cpu_attn=" << sum.cpu_attn_us << ", cpu_norm_quant=" << sum.cpu_norm_quant_us
              << ", cpu_linear=" << sum.cpu_linear_us << "\n"
              << std::setprecision(5)
              << "  accuracy : L1_cos=" << acc.cosine << ", SQNR=" << std::setprecision(2) << acc.sqnr_db
              << " dB, MAE=" << std::setprecision(5) << acc.mae
              << ", [MASK] Top1=" << acc.top1_match * 100.0 << "%, Top5=" << acc.top5_match * 100.0 << "%\n";

    AppendPhase3Csv(csv_path, "bert_tiny_2layer", mode, scheme, L, threads, iters, sum, p50, p99, min_v, acc);
    return true;
}
