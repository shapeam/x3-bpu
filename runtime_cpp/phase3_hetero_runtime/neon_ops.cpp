#include "neon_ops.hpp"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace x3neon {

namespace {

inline int8_t QuantScalar(float v) {
    float r = std::nearbyintf(v);
    if (r > 127.0f) return 127;
    if (r < -128.0f) return -128;
    return static_cast<int8_t>(r);
}

inline void StoreQuant8_NEON(float32x4_t v0, float32x4_t v1, int8_t* dst) {
    int32x4_t i0 = vcvtnq_s32_f32(v0);
    int32x4_t i1 = vcvtnq_s32_f32(v1);
    int16x8_t i16 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    int8x8_t i8 = vqmovn_s16(i16);
    vst1_s8(dst, i8);
}

inline float HSumF32x4(float32x4_t v) {
    return vaddvq_f32(v);
}

}  // namespace

void Linear_FP32_NEON(const float* x, const float* w, const float* b, float* y, int L, int in_d, int out_d) {
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (L * out_d >= 4096)
#endif
    for (int l = 0; l < L; ++l) {
        const float* xl = x + l * in_d;
        float* yl = y + l * out_d;
        int o = 0;
        for (; o + 3 < out_d; o += 4) {
            const float* w0 = w + (o + 0) * in_d;
            const float* w1 = w + (o + 1) * in_d;
            const float* w2 = w + (o + 2) * in_d;
            const float* w3 = w + (o + 3) * in_d;
            float32x4_t s0 = vdupq_n_f32(0.0f);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f);
            float32x4_t s3 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 3 < in_d; i += 4) {
                float32x4_t xv = vld1q_f32(xl + i);
                s0 = vfmaq_f32(s0, xv, vld1q_f32(w0 + i));
                s1 = vfmaq_f32(s1, xv, vld1q_f32(w1 + i));
                s2 = vfmaq_f32(s2, xv, vld1q_f32(w2 + i));
                s3 = vfmaq_f32(s3, xv, vld1q_f32(w3 + i));
            }
            float r0 = HSumF32x4(s0);
            float r1 = HSumF32x4(s1);
            float r2 = HSumF32x4(s2);
            float r3 = HSumF32x4(s3);
            for (; i < in_d; ++i) {
                float xv = xl[i];
                r0 += xv * w0[i];
                r1 += xv * w1[i];
                r2 += xv * w2[i];
                r3 += xv * w3[i];
            }
            if (b != nullptr) {
                r0 += b[o + 0];
                r1 += b[o + 1];
                r2 += b[o + 2];
                r3 += b[o + 3];
            }
            yl[o + 0] = r0;
            yl[o + 1] = r1;
            yl[o + 2] = r2;
            yl[o + 3] = r3;
        }
        for (; o < out_d; ++o) {
            const float* wo = w + o * in_d;
            float32x4_t s = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 3 < in_d; i += 4) {
                s = vfmaq_f32(s, vld1q_f32(xl + i), vld1q_f32(wo + i));
            }
            float r = HSumF32x4(s);
            for (; i < in_d; ++i) r += xl[i] * wo[i];
            if (b != nullptr) r += b[o];
            yl[o] = r;
        }
    }
}

void GELU_FP32_InPlace(float* x, int n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * inv_sqrt2));
    }
}

void SwiGLU_MLP_FP32_NEON(const float* x, const float* w_gate, const float* w_up, const float* w_down,
                          float* y, float* scratch_gate, float* scratch_up, int L, int D, int FFN) {
    Linear_FP32_NEON(x, w_gate, nullptr, scratch_gate, L, D, FFN);
    Linear_FP32_NEON(x, w_up, nullptr, scratch_up, L, D, FFN);
    int total = L * FFN;
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (total >= 8192)
#endif
    for (int i = 0; i < total; ++i) {
        float g = scratch_gate[i];
        float silu = g / (1.0f + std::exp(-g));
        scratch_gate[i] = silu * scratch_up[i];
    }
    Linear_FP32_NEON(scratch_gate, w_down, nullptr, y, L, FFN, D);
}

void LayerNorm_FP32_NEON(const float* res_in, const float* add_in, const float* gamma, const float* beta,
                         float* res_sum_out, float* norm_out, int L, int D, float eps) {
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (L >= 16)
#endif
    for (int l = 0; l < L; ++l) {
        const float* r = res_in + l * D;
        const float* a = add_in + l * D;
        float* sum_p = res_sum_out ? (res_sum_out + l * D) : nullptr;
        float* out_p = norm_out + l * D;

        float32x4_t v_sum = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t z = add_in ? vaddq_f32(vld1q_f32(r + d), vld1q_f32(a + d)) : vld1q_f32(r + d);
            vst1q_f32(out_p + d, z);
            if (sum_p) vst1q_f32(sum_p + d, z);
            v_sum = vaddq_f32(v_sum, z);
        }
        float mean = HSumF32x4(v_sum);
        for (; d < D; ++d) {
            float z = add_in ? (r[d] + a[d]) : r[d];
            out_p[d] = z;
            if (sum_p) sum_p[d] = z;
            mean += z;
        }
        mean /= static_cast<float>(D);

        float32x4_t v_mean = vdupq_n_f32(mean);
        float32x4_t v_var = vdupq_n_f32(0.0f);
        d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t diff = vsubq_f32(vld1q_f32(out_p + d), v_mean);
            v_var = vfmaq_f32(v_var, diff, diff);
        }
        float var = HSumF32x4(v_var);
        for (; d < D; ++d) {
            float diff = out_p[d] - mean;
            var += diff * diff;
        }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
        float32x4_t v_inv = vdupq_n_f32(inv_std);
        d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t nrm = vmulq_f32(vsubq_f32(vld1q_f32(out_p + d), v_mean), v_inv);
            float32x4_t res = vfmaq_f32(vld1q_f32(beta + d), nrm, vld1q_f32(gamma + d));
            vst1q_f32(out_p + d, res);
        }
        for (; d < D; ++d) {
            out_p[d] = (out_p[d] - mean) * inv_std * gamma[d] + beta[d];
        }
    }
}

void RMSNorm_FP32_NEON(const float* x, const float* gamma, float* out, int L, int D, float eps) {
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (L >= 16)
#endif
    for (int l = 0; l < L; ++l) {
        const float* xl = x + l * D;
        float* ol = out + l * D;
        float32x4_t v_sq = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t xv = vld1q_f32(xl + d);
            v_sq = vfmaq_f32(v_sq, xv, xv);
        }
        float sq = HSumF32x4(v_sq);
        for (; d < D; ++d) sq += xl[d] * xl[d];
        float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
        float32x4_t v_inv = vdupq_n_f32(inv_rms);
        d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t r = vmulq_f32(vmulq_f32(vld1q_f32(xl + d), v_inv), vld1q_f32(gamma + d));
            vst1q_f32(ol + d, r);
        }
        for (; d < D; ++d) ol[d] = xl[d] * inv_rms * gamma[d];
    }
}

void Add_FP32_NEON(const float* a, const float* b, float* out, int n) {
    int i = 0;
    for (; i + 3 < n; i += 4) {
        vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; ++i) out[i] = a[i] + b[i];
}

void Transpose_LD_To_DL_F32(const float* src_ld, float* dst_dl, int L, int D) {
    if (L == 1) {
        std::memcpy(dst_dl, src_ld, static_cast<size_t>(D) * sizeof(float));
        return;
    }
    int c = 0;
    for (; c + 3 < D; c += 4) {
        int l = 0;
        for (; l + 3 < L; l += 4) {
            float32x4_t r0 = vld1q_f32(src_ld + (l + 0) * D + c);
            float32x4_t r1 = vld1q_f32(src_ld + (l + 1) * D + c);
            float32x4_t r2 = vld1q_f32(src_ld + (l + 2) * D + c);
            float32x4_t r3 = vld1q_f32(src_ld + (l + 3) * D + c);
            float32x4x2_t t01 = vtrnq_f32(r0, r1);
            float32x4x2_t t23 = vtrnq_f32(r2, r3);
            vst1q_f32(dst_dl + (c + 0) * L + l, vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
            vst1q_f32(dst_dl + (c + 1) * L + l, vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
            vst1q_f32(dst_dl + (c + 2) * L + l, vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
            vst1q_f32(dst_dl + (c + 3) * L + l, vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
        }
        for (; l < L; ++l) {
            for (int k = 0; k < 4; ++k) dst_dl[(c + k) * L + l] = src_ld[l * D + c + k];
        }
    }
    for (; c < D; ++c) {
        for (int l = 0; l < L; ++l) dst_dl[c * L + l] = src_ld[l * D + c];
    }
}

void Transpose_DL_To_LD_Add_F32(const float* src_dl, const float* res_in, float* res_out, int L, int D) {
    if (L == 1) {
        Add_FP32_NEON(src_dl, res_in, res_out, D);
        return;
    }
    int c = 0;
    for (; c + 3 < D; c += 4) {
        int l = 0;
        for (; l + 3 < L; l += 4) {
            float32x4_t r0 = vld1q_f32(src_dl + (c + 0) * L + l);
            float32x4_t r1 = vld1q_f32(src_dl + (c + 1) * L + l);
            float32x4_t r2 = vld1q_f32(src_dl + (c + 2) * L + l);
            float32x4_t r3 = vld1q_f32(src_dl + (c + 3) * L + l);
            float32x4x2_t t01 = vtrnq_f32(r0, r1);
            float32x4x2_t t23 = vtrnq_f32(r2, r3);
            float32x4_t c0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
            float32x4_t c1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
            float32x4_t c2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
            float32x4_t c3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
            vst1q_f32(res_out + (l + 0) * D + c, vaddq_f32(vld1q_f32(res_in + (l + 0) * D + c), c0));
            vst1q_f32(res_out + (l + 1) * D + c, vaddq_f32(vld1q_f32(res_in + (l + 1) * D + c), c1));
            vst1q_f32(res_out + (l + 2) * D + c, vaddq_f32(vld1q_f32(res_in + (l + 2) * D + c), c2));
            vst1q_f32(res_out + (l + 3) * D + c, vaddq_f32(vld1q_f32(res_in + (l + 3) * D + c), c3));
        }
        for (; l < L; ++l) {
            for (int k = 0; k < 4; ++k) res_out[l * D + c + k] = res_in[l * D + c + k] + src_dl[(c + k) * L + l];
        }
    }
    for (; c < D; ++c) {
        for (int l = 0; l < L; ++l) res_out[l * D + c] = res_in[l * D + c] + src_dl[c * L + l];
    }
}

void Unpack_NCHW_F32_To_HeadQKV(const float* src_cl, float* q_head, float* k_head, float* v_head,
                                int L, int H, int KV_H, int head_dim) {
    int q_dim = H * head_dim;
    int kv_dim = KV_H * head_dim;
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < head_dim; ++d) {
            int c = h * head_dim + d;
            const float* sc = src_cl + c * L;
            float* dst = q_head + h * L * head_dim + d;
            for (int l = 0; l < L; ++l) dst[l * head_dim] = sc[l];
        }
    }
    for (int h = 0; h < KV_H; ++h) {
        for (int d = 0; d < head_dim; ++d) {
            int ck = q_dim + h * head_dim + d;
            int cv = q_dim + kv_dim + h * head_dim + d;
            const float* sk = src_cl + ck * L;
            const float* sv = src_cl + cv * L;
            float* dk = k_head + h * L * head_dim + d;
            float* dv = v_head + h * L * head_dim + d;
            for (int l = 0; l < L; ++l) {
                dk[l * head_dim] = sk[l];
                dv[l * head_dim] = sv[l];
            }
        }
    }
}

void Quantize_F32_To_S8_Smooth_NEON(const float* src_ld, const float* inv_s, int8_t* dst_s8,
                                    int L, int D, float inv_qscale) {
    float32x4_t v_q = vdupq_n_f32(inv_qscale);
    for (int l = 0; l < L; ++l) {
        const float* sl = src_ld + l * D;
        int8_t* dl = dst_s8 + l * D;
        int d = 0;
        if (inv_s != nullptr) {
            for (; d + 7 < D; d += 8) {
                float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(sl + d), vld1q_f32(inv_s + d)), v_q);
                float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(sl + d + 4), vld1q_f32(inv_s + d + 4)), v_q);
                StoreQuant8_NEON(x0, x1, dl + d);
            }
            for (; d < D; ++d) dl[d] = QuantScalar(sl[d] * inv_s[d] * inv_qscale);
        } else {
            for (; d + 7 < D; d += 8) {
                float32x4_t x0 = vmulq_f32(vld1q_f32(sl + d), v_q);
                float32x4_t x1 = vmulq_f32(vld1q_f32(sl + d + 4), v_q);
                StoreQuant8_NEON(x0, x1, dl + d);
            }
            for (; d < D; ++d) dl[d] = QuantScalar(sl[d] * inv_qscale);
        }
    }
}

void LayerNorm_Fused_QuantS8_NEON(const float* res_in, const float* add_in,
                                  const float* gamma_raw, const float* beta_raw,
                                  const float* gamma_abs, const float* beta_abs,
                                  float* res_sum_out, float* norm_raw_out, int8_t* dst_s8,
                                  int L, int D, float eps, float inv_qscale) {
    float32x4_t v_q = vdupq_n_f32(inv_qscale);
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (L >= 16)
#endif
    for (int l = 0; l < L; ++l) {
        const float* r = res_in + l * D;
        const float* a = add_in + l * D;
        float* sum_p = res_sum_out ? (res_sum_out + l * D) : nullptr;
        float* raw_p = norm_raw_out + l * D;
        int8_t* s8_p = dst_s8 ? (dst_s8 + l * D) : nullptr;

        float32x4_t v_sum = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t z = add_in ? vaddq_f32(vld1q_f32(r + d), vld1q_f32(a + d)) : vld1q_f32(r + d);
            vst1q_f32(raw_p + d, z);
            if (sum_p) vst1q_f32(sum_p + d, z);
            v_sum = vaddq_f32(v_sum, z);
        }
        float mean = HSumF32x4(v_sum);
        for (; d < D; ++d) {
            float z = add_in ? (r[d] + a[d]) : r[d];
            raw_p[d] = z;
            if (sum_p) sum_p[d] = z;
            mean += z;
        }
        mean /= static_cast<float>(D);

        float32x4_t v_mean = vdupq_n_f32(mean);
        float32x4_t v_var = vdupq_n_f32(0.0f);
        d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t diff = vsubq_f32(vld1q_f32(raw_p + d), v_mean);
            v_var = vfmaq_f32(v_var, diff, diff);
        }
        float var = HSumF32x4(v_var);
        for (; d < D; ++d) {
            float diff = raw_p[d] - mean;
            var += diff * diff;
        }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
        float32x4_t v_inv = vdupq_n_f32(inv_std);

        d = 0;
        for (; d + 7 < D; d += 8) {
            float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(raw_p + d), v_mean), v_inv);
            float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(raw_p + d + 4), v_mean), v_inv);

            float32x4_t raw0 = vfmaq_f32(vld1q_f32(beta_raw + d), n0, vld1q_f32(gamma_raw + d));
            float32x4_t raw1 = vfmaq_f32(vld1q_f32(beta_raw + d + 4), n1, vld1q_f32(gamma_raw + d + 4));
            vst1q_f32(raw_p + d, raw0);
            vst1q_f32(raw_p + d + 4, raw1);

            if (s8_p != nullptr) {
                float32x4_t q0 = vmulq_f32(vfmaq_f32(vld1q_f32(beta_abs + d), n0, vld1q_f32(gamma_abs + d)), v_q);
                float32x4_t q1 = vmulq_f32(vfmaq_f32(vld1q_f32(beta_abs + d + 4), n1, vld1q_f32(gamma_abs + d + 4)), v_q);
                StoreQuant8_NEON(q0, q1, s8_p + d);
            }
        }
        for (; d < D; ++d) {
            float n = (raw_p[d] - mean) * inv_std;
            raw_p[d] = n * gamma_raw[d] + beta_raw[d];
            if (s8_p != nullptr) {
                s8_p[d] = QuantScalar((n * gamma_abs[d] + beta_abs[d]) * inv_qscale);
            }
        }
    }
}

void RMSNorm_QuantS8_NEON(const float* x_ld, const float* gamma_abs, int8_t* dst_s8,
                          int L, int D, float eps, float inv_qscale) {
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (L >= 16)
#endif
    for (int l = 0; l < L; ++l) {
        const float* xl = x_ld + l * D;
        int8_t* dl = dst_s8 + l * D;
        float32x4_t v_sq = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 3 < D; d += 4) {
            float32x4_t xv = vld1q_f32(xl + d);
            v_sq = vfmaq_f32(v_sq, xv, xv);
        }
        float sq = HSumF32x4(v_sq);
        for (; d < D; ++d) sq += xl[d] * xl[d];

        float scale = (1.0f / std::sqrt(sq / static_cast<float>(D) + eps)) * inv_qscale;
        float32x4_t v_s = vdupq_n_f32(scale);
        d = 0;
        for (; d + 7 < D; d += 8) {
            float32x4_t q0 = vmulq_f32(vmulq_f32(vld1q_f32(xl + d), vld1q_f32(gamma_abs + d)), v_s);
            float32x4_t q1 = vmulq_f32(vmulq_f32(vld1q_f32(xl + d + 4), vld1q_f32(gamma_abs + d + 4)), v_s);
            StoreQuant8_NEON(q0, q1, dl + d);
        }
        for (; d < D; ++d) {
            dl[d] = QuantScalar(xl[d] * gamma_abs[d] * scale);
        }
    }
}

void DequantS32_To_HeadQKV_NEON(const int32_t* src_s32, int W_aligned, const float* out_scales,
                                float* q_head, float* k_head, float* v_head,
                                int L, int H, int KV_H, int head_dim) {
    int q_dim = H * head_dim;
    int kv_dim = KV_H * head_dim;

    if (L == 1) {
        for (int c = 0; c < q_dim; ++c) {
            q_head[c] = static_cast<float>(src_s32[c * W_aligned]) * out_scales[c];
        }
        for (int c = 0; c < kv_dim; ++c) {
            k_head[c] = static_cast<float>(src_s32[(q_dim + c) * W_aligned]) * out_scales[q_dim + c];
            v_head[c] = static_cast<float>(src_s32[(q_dim + kv_dim + c) * W_aligned]) * out_scales[q_dim + kv_dim + c];
        }
        return;
    }

    auto unpack_block = [&](int c_base, int n_heads, float* dst_head) {
        const int total_ch = n_heads * head_dim;
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (total_ch * L >= 4096)
#endif
        for (int ch = 0; ch < total_ch; ++ch) {
            int h = ch / head_dim;
            int d = ch % head_dim;
            float* hp = dst_head + h * L * head_dim;
            int c = c_base + ch;
            const int32_t* sc = src_s32 + c * W_aligned;
            float32x4_t vs = vdupq_n_f32(out_scales[c]);
            int l = 0;
            for (; l + 3 < L; l += 4) {
                float32x4_t vf = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sc + l)), vs);
                hp[(l + 0) * head_dim + d] = vgetq_lane_f32(vf, 0);
                hp[(l + 1) * head_dim + d] = vgetq_lane_f32(vf, 1);
                hp[(l + 2) * head_dim + d] = vgetq_lane_f32(vf, 2);
                hp[(l + 3) * head_dim + d] = vgetq_lane_f32(vf, 3);
            }
            for (; l < L; ++l) {
                hp[l * head_dim + d] = static_cast<float>(sc[l]) * out_scales[c];
            }
        }
    };

    unpack_block(0, H, q_head);
    unpack_block(q_dim, KV_H, k_head);
    unpack_block(q_dim + kv_dim, KV_H, v_head);
}

void ApplyRoPE_InPlace_NEON(float* q_head, float* k_head, int H, int KV_H, int L, int head_dim, float theta) {
    int half = head_dim / 2;
    if (L == 1) {
        return;
    }

    struct RopeCache {
        std::vector<float> cos_tab;
        std::vector<float> sin_tab;
    };
    static std::mutex cache_mu;
    static std::unordered_map<uint64_t, RopeCache> cache;

    uint64_t key = (static_cast<uint64_t>(L) << 32) ^ (static_cast<uint64_t>(head_dim) << 16) ^
                   static_cast<uint64_t>(static_cast<uint32_t>(theta));
    const float* cos_ptr = nullptr;
    const float* sin_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        auto it = cache.find(key);
        if (it == cache.end()) {
            RopeCache rc;
            rc.cos_tab.resize(static_cast<size_t>(L) * half);
            rc.sin_tab.resize(static_cast<size_t>(L) * half);
            for (int i = 0; i < half; ++i) {
                float inv_f = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                for (int p = 0; p < L; ++p) {
                    float ang = static_cast<float>(p) * inv_f;
                    rc.cos_tab[p * half + i] = std::cos(ang);
                    rc.sin_tab[p * half + i] = std::sin(ang);
                }
            }
            it = cache.emplace(key, std::move(rc)).first;
        }
        cos_ptr = it->second.cos_tab.data();
        sin_ptr = it->second.sin_tab.data();
    }

    auto rotate_tensor = [&](float* ptr, int n_heads) {
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (n_heads * L >= 128)
#endif
        for (int h = 0; h < n_heads; ++h) {
            for (int p = 0; p < L; ++p) {
                float* row = ptr + (h * L + p) * head_dim;
                const float* cs = cos_ptr + p * half;
                const float* sn = sin_ptr + p * half;
                int j = 0;
                for (; j + 3 < half; j += 4) {
                    float32x4_t x1 = vld1q_f32(row + j);
                    float32x4_t x2 = vld1q_f32(row + half + j);
                    float32x4_t vc = vld1q_f32(cs + j);
                    float32x4_t vs = vld1q_f32(sn + j);
                    float32x4_t y1 = vfmsq_f32(vmulq_f32(x1, vc), x2, vs);
                    float32x4_t y2 = vfmaq_f32(vmulq_f32(x2, vc), x1, vs);
                    vst1q_f32(row + j, y1);
                    vst1q_f32(row + half + j, y2);
                }
                for (; j < half; ++j) {
                    float x1 = row[j];
                    float x2 = row[half + j];
                    row[j] = x1 * cs[j] - x2 * sn[j];
                    row[half + j] = x2 * cs[j] + x1 * sn[j];
                }
            }
        }
    };

    rotate_tensor(q_head, H);
    rotate_tensor(k_head, KV_H);
}

void Attention_GQA_NEON(const float* q_head, const float* k_head, const float* v_head,
                        const int32_t* attn_mask, bool is_causal,
                        int L, int H, int KV_H, int head_dim,
                        float* ctx_fp32_or_null,
                        const float* inv_s_out_or_null, float inv_qscale_out, int8_t* dst_s8_or_null,
                        bool write_nchw_f32) {
    const int D = H * head_dim;
    const int kv_rep = H / KV_H;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (L == 1) {
        // 单步 Decode（无 KV cache）: softmax 为 1.0，直接拷贝/融合量化 V
        for (int h = 0; h < H; ++h) {
            int kv_h = h / kv_rep;
            const float* vp = v_head + kv_h * head_dim;
            int base = h * head_dim;
            if (ctx_fp32_or_null != nullptr) {
                std::memcpy(ctx_fp32_or_null + base, vp, static_cast<size_t>(head_dim) * sizeof(float));
            }
            if (dst_s8_or_null != nullptr) {
                for (int d = 0; d < head_dim; ++d) {
                    float val = vp[d] * (inv_s_out_or_null ? inv_s_out_or_null[base + d] : 1.0f) * inv_qscale_out;
                    dst_s8_or_null[base + d] = QuantScalar(val);
                }
            }
        }
        return;
    }

#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (H * L >= 64)
#endif
    for (int hi = 0; hi < H * L; ++hi) {
        int h = hi / L;
        int i = hi % L;
        int kv_h = h / kv_rep;
        const float* qh = q_head + h * L * head_dim;
        const float* kh = k_head + kv_h * L * head_dim;
        const float* vh = v_head + kv_h * L * head_dim;
        int c_base = h * head_dim;

        float scores_stack[512];
        float out_stack[128];
        std::vector<float> scores_heap, out_heap;
        float* scores = (L <= 512) ? scores_stack : (scores_heap.resize(L), scores_heap.data());
        float* out_vec = (head_dim <= 128) ? out_stack : (out_heap.resize(head_dim), out_heap.data());

        {
            const float* qi = qh + i * head_dim;
            int valid_j = is_causal ? (i + 1) : L;
            float max_s = -1e30f;

            for (int j = 0; j < valid_j; ++j) {
                if (attn_mask != nullptr && attn_mask[j] == 0) {
                    scores[j] = -1e9f;
                    continue;
                }
                const float* kj = kh + j * head_dim;
                float32x4_t acc = vdupq_n_f32(0.0f);
                int d = 0;
                for (; d + 3 < head_dim; d += 4) {
                    acc = vfmaq_f32(acc, vld1q_f32(qi + d), vld1q_f32(kj + d));
                }
                float dot = HSumF32x4(acc);
                for (; d < head_dim; ++d) dot += qi[d] * kj[d];
                float s = dot * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            for (int j = valid_j; j < L; ++j) scores[j] = -1e9f;
            if (max_s < -1e8f) max_s = 0.0f;

            float sum_exp = 0.0f;
            for (int j = 0; j < valid_j; ++j) {
                if (attn_mask != nullptr && attn_mask[j] == 0) {
                    scores[j] = 0.0f;
                } else {
                    float e = std::exp(scores[j] - max_s);
                    scores[j] = e;
                    sum_exp += e;
                }
            }
            float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
            for (int j = 0; j < valid_j; ++j) scores[j] *= inv_sum;

            std::fill(out_vec, out_vec + head_dim, 0.0f);
            for (int j = 0; j < valid_j; ++j) {
                float p = scores[j];
                if (p == 0.0f) continue;
                const float* vj = vh + j * head_dim;
                float32x4_t vp = vdupq_n_f32(p);
                int d = 0;
                for (; d + 3 < head_dim; d += 4) {
                    float32x4_t cur = vld1q_f32(out_vec + d);
                    vst1q_f32(out_vec + d, vfmaq_f32(cur, vp, vld1q_f32(vj + d)));
                }
                for (; d < head_dim; ++d) out_vec[d] += p * vj[d];
            }

            if (ctx_fp32_or_null != nullptr) {
                if (write_nchw_f32) {
                    for (int d = 0; d < head_dim; ++d) {
                        ctx_fp32_or_null[(c_base + d) * L + i] = out_vec[d];
                    }
                } else {
                    std::memcpy(ctx_fp32_or_null + i * D + c_base, out_vec,
                                static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
            if (dst_s8_or_null != nullptr) {
                int8_t* dst_row = dst_s8_or_null + i * D + c_base;
                float32x4_t v_q = vdupq_n_f32(inv_qscale_out);
                int d = 0;
                if (inv_s_out_or_null != nullptr) {
                    const float* is_p = inv_s_out_or_null + c_base;
                    for (; d + 7 < head_dim; d += 8) {
                        float32x4_t q0 = vmulq_f32(vmulq_f32(vld1q_f32(out_vec + d), vld1q_f32(is_p + d)), v_q);
                        float32x4_t q1 = vmulq_f32(vmulq_f32(vld1q_f32(out_vec + d + 4), vld1q_f32(is_p + d + 4)), v_q);
                        StoreQuant8_NEON(q0, q1, dst_row + d);
                    }
                    for (; d < head_dim; ++d) dst_row[d] = QuantScalar(out_vec[d] * is_p[d] * inv_qscale_out);
                } else {
                    for (; d + 7 < head_dim; d += 8) {
                        float32x4_t q0 = vmulq_f32(vld1q_f32(out_vec + d), v_q);
                        float32x4_t q1 = vmulq_f32(vld1q_f32(out_vec + d + 4), v_q);
                        StoreQuant8_NEON(q0, q1, dst_row + d);
                    }
                    for (; d < head_dim; ++d) dst_row[d] = QuantScalar(out_vec[d] * inv_qscale_out);
                }
            }
        }
    }
}

void DequantS32_Transpose_Add_NEON(const int32_t* src_s32, int W_aligned, const float* out_scales,
                                   const float* res_in_ld, float* res_out_ld, int L, int D) {
    if (L == 1) {
        for (int c = 0; c < D; ++c) {
            float v = static_cast<float>(src_s32[c * W_aligned]) * out_scales[c];
            res_out_ld[c] = res_in_ld ? (res_in_ld[c] + v) : v;
        }
        return;
    }

    int c = 0;
    const int c4_end = (D / 4) * 4;
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(static) if (L * D >= 4096)
#endif
    for (int cb = 0; cb < c4_end; cb += 4) {
        int c_local = cb;
        float32x4_t s0 = vdupq_n_f32(out_scales[c_local + 0]);
        float32x4_t s1 = vdupq_n_f32(out_scales[c_local + 1]);
        float32x4_t s2 = vdupq_n_f32(out_scales[c_local + 2]);
        float32x4_t s3 = vdupq_n_f32(out_scales[c_local + 3]);
        const int32_t* p0 = src_s32 + (c_local + 0) * W_aligned;
        const int32_t* p1 = src_s32 + (c_local + 1) * W_aligned;
        const int32_t* p2 = src_s32 + (c_local + 2) * W_aligned;
        const int32_t* p3 = src_s32 + (c_local + 3) * W_aligned;

        int l = 0;
        for (; l + 3 < L; l += 4) {
            float32x4_t r0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(p0 + l)), s0);
            float32x4_t r1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(p1 + l)), s1);
            float32x4_t r2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(p2 + l)), s2);
            float32x4_t r3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(p3 + l)), s3);

            float32x4x2_t t01 = vtrnq_f32(r0, r1);
            float32x4x2_t t23 = vtrnq_f32(r2, r3);
            float32x4_t c0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
            float32x4_t c1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
            float32x4_t c2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
            float32x4_t c3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));

            if (res_in_ld != nullptr) {
                vst1q_f32(res_out_ld + (l + 0) * D + c_local, vaddq_f32(vld1q_f32(res_in_ld + (l + 0) * D + c_local), c0));
                vst1q_f32(res_out_ld + (l + 1) * D + c_local, vaddq_f32(vld1q_f32(res_in_ld + (l + 1) * D + c_local), c1));
                vst1q_f32(res_out_ld + (l + 2) * D + c_local, vaddq_f32(vld1q_f32(res_in_ld + (l + 2) * D + c_local), c2));
                vst1q_f32(res_out_ld + (l + 3) * D + c_local, vaddq_f32(vld1q_f32(res_in_ld + (l + 3) * D + c_local), c3));
            } else {
                vst1q_f32(res_out_ld + (l + 0) * D + c_local, c0);
                vst1q_f32(res_out_ld + (l + 1) * D + c_local, c1);
                vst1q_f32(res_out_ld + (l + 2) * D + c_local, c2);
                vst1q_f32(res_out_ld + (l + 3) * D + c_local, c3);
            }
        }
        for (; l < L; ++l) {
            for (int k = 0; k < 4; ++k) {
                float v = static_cast<float>(src_s32[(c_local + k) * W_aligned + l]) * out_scales[c_local + k];
                res_out_ld[l * D + c_local + k] = res_in_ld ? (res_in_ld[l * D + c_local + k] + v) : v;
            }
        }
    }
    c = c4_end;
    for (; c < D; ++c) {
        const int32_t* pc = src_s32 + c * W_aligned;
        float sc = out_scales[c];
        for (int l = 0; l < L; ++l) {
            float v = static_cast<float>(pc[l]) * sc;
            res_out_ld[l * D + c] = res_in_ld ? (res_in_ld[l * D + c] + v) : v;
        }
    }
}

}  // namespace x3neon
