#pragma once

#include <cstdint>

namespace x3neon {

// 纯 CPU FP32 NEON 基线算子
void Linear_FP32_NEON(const float* x, const float* w, const float* b, float* y, int L, int in_d, int out_d);
void GELU_FP32_InPlace(float* x, int n);
void SwiGLU_MLP_FP32_NEON(const float* x, const float* w_gate, const float* w_up, const float* w_down,
                          float* y, float* scratch_gate, float* scratch_up, int L, int D, int FFN);
void LayerNorm_FP32_NEON(const float* res_in, const float* add_in, const float* gamma, const float* beta,
                         float* res_sum_out, float* norm_out, int L, int D, float eps);
void RMSNorm_FP32_NEON(const float* x, const float* gamma, float* out, int L, int D, float eps);
void Add_FP32_NEON(const float* a, const float* b, float* out, int n);

// T0 朴素异构模式辅助（NCHW <-> Token-Major [L, D] 独立转置）
void Transpose_LD_To_DL_F32(const float* src_ld, float* dst_dl, int L, int D);
void Transpose_DL_To_LD_Add_F32(const float* src_dl, const float* res_in, float* res_out, int L, int D);
void Unpack_NCHW_F32_To_HeadQKV(const float* src_cl, float* q_head, float* k_head, float* v_head,
                                int L, int H, int KV_H, int head_dim);

// T3 融合异构模式原位 ARM64 NEON 算子
void Quantize_F32_To_S8_Smooth_NEON(const float* src_ld, const float* inv_s, int8_t* dst_s8,
                                    int L, int D, float inv_qscale);

void LayerNorm_Fused_QuantS8_NEON(const float* res_in, const float* add_in,
                                  const float* gamma_raw, const float* beta_raw,
                                  const float* gamma_abs, const float* beta_abs,
                                  float* res_sum_out, float* norm_raw_out, int8_t* dst_s8,
                                  int L, int D, float eps, float inv_qscale);

void RMSNorm_QuantS8_NEON(const float* x_ld, const float* gamma_abs, int8_t* dst_s8,
                          int L, int D, float eps, float inv_qscale);

void DequantS32_To_HeadQKV_NEON(const int32_t* src_s32, int W_aligned, const float* out_scales,
                                float* q_head, float* k_head, float* v_head,
                                int L, int H, int KV_H, int head_dim);

void ApplyRoPE_InPlace_NEON(float* q_head, float* k_head, int H, int KV_H, int L, int head_dim, float theta);

void Attention_GQA_NEON(const float* q_head, const float* k_head, const float* v_head,
                        const int32_t* attn_mask, bool is_causal,
                        int L, int H, int KV_H, int head_dim,
                        float* ctx_fp32_or_null,
                        const float* inv_s_out_or_null, float inv_qscale_out, int8_t* dst_s8_or_null,
                        bool write_nchw_f32 = false);

void DequantS32_Transpose_Add_NEON(const int32_t* src_s32, int W_aligned, const float* out_scales,
                                   const float* res_in_ld, float* res_out_ld, int L, int D);

}  // namespace x3neon
