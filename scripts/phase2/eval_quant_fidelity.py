#!/usr/bin/env python3
"""
Phase 2: 在 OpenExplorer Docker 容器内使用 HB_ONNXRuntime 对编译后的量化子图进行端到端保真度评测
对比方案: ptq_int8 vs smooth_a05 vs smooth_a075 vs ptq_per_ch_max
输出: bench/results/phase2_quant_fidelity.csv
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from horizon_tc_ui import HB_ONNXRuntime


def metrics(ref: np.ndarray, got: np.ndarray, mask: np.ndarray = None) -> Dict[str, float]:
    if mask is not None:
        m = mask.astype(bool)
        r = ref[m].reshape(-1).astype(np.float64)
        g = got[m].reshape(-1).astype(np.float64)
    else:
        r = ref.reshape(-1).astype(np.float64)
        g = got.reshape(-1).astype(np.float64)
    diff = r - g
    norm_r = np.linalg.norm(r)
    norm_g = np.linalg.norm(g)
    cos = float(np.dot(r, g) / (norm_r * norm_g + 1e-12))
    err_pow = float(np.mean(diff ** 2))
    sig_pow = float(np.mean(r ** 2))
    sqnr = float(10.0 * np.log10((sig_pow + 1e-12) / (err_pow + 1e-12)))
    mae = float(np.mean(np.abs(diff)))
    max_err = float(np.max(np.abs(diff)))
    return {"cosine": cos, "sqnr_db": sqnr, "mae": mae, "max_err": max_err}


def run_hb_sub(sess: HB_ONNXRuntime, x_nchw: np.ndarray) -> np.ndarray:
    """自动适配 quantized_model.onnx 的输入输出布局 (NCHW vs NHWC)，逐样本运行。"""
    in_name = sess.input_names[0]
    in_shape = sess.input_shapes[0]
    expect_nhwc = len(in_shape) == 4 and in_shape[3] == x_nchw.shape[1] and in_shape[1] != x_nchw.shape[1]

    outs = []
    for i in range(x_nchw.shape[0]):
        xi = x_nchw[i : i + 1].astype(np.float32)
        if expect_nhwc:
            xi = np.transpose(xi, (0, 2, 3, 1)).copy()
        yi = sess.run(sess.output_names, {in_name: xi})[0]
        if yi.ndim == 4 and yi.shape[2] == 1 and yi.shape[3] != x_nchw.shape[3]:
            # NHWC -> NCHW
            yi = np.transpose(yi, (0, 3, 1, 2))
        elif yi.ndim == 4 and expect_nhwc and yi.shape[1] == 1:
            yi = np.transpose(yi, (0, 3, 1, 2))
        outs.append(yi)
    return np.concatenate(outs, axis=0)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def gelu_exact(x: np.ndarray) -> np.ndarray:
    from math import erf
    vec_erf = np.vectorize(erf)
    return 0.5 * x * (1.0 + vec_erf(x / np.sqrt(2.0)))


def gelu_fast(x: np.ndarray) -> np.ndarray:
    # PyTorch nn.GELU() 近似或 scipy/erf
    try:
        from scipy.special import erf
        return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
    except ImportError:
        return gelu_exact(x)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    v = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(v + eps)) * w


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rope(q: np.ndarray, k: np.ndarray, seq_len: int, head_dim: int, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb)[None, None, :, :]
    sin = np.sin(emb)[None, None, :, :]
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


def eval_bert_tiny(ws: Path, schemes: List[str]) -> List[Dict[str, object]]:
    print("\n=== 评测 Model A: BERT-Tiny (完整 2 层串联 + MaskedLM Logits) ===")
    eval_dir = ws / "models/phase2/eval/bert_tiny"
    input_ids = np.load(eval_dir / "input_ids.npy")
    attn_mask = np.load(eval_dir / "attention_mask.npy")
    x_emb = np.load(eval_dir / "emb_hidden.npy")
    ref_l0 = np.load(eval_dir / "layer0_out.npy")
    ref_l1 = np.load(eval_dir / "layer1_out.npy")
    ref_logits = np.load(eval_dir / "logits.npy")
    base_norms = np.load(eval_dir / "base_norms.npz")
    lm_ops = np.load(eval_dir / "eval_cpu_ops.npz")
    eps = float(lm_ops["eps"][0])

    mask_pos = np.where(input_ids == 103)  # [MASK] token id in BERT

    def run_pipeline(onnx_dir: Path, scale_meta: dict, suffix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = x_emb.copy()
        bsz, seq_len, dim = x.shape
        num_heads, head_dim = 2, 64
        ext_mask = (1.0 - attn_mask[:, None, None, :].astype(np.float32)) * -10000.0
        l_outs = []

        for li in range(2):
            s_qkv = HB_ONNXRuntime(model_file=str(onnx_dir / f"L{li}_sub0_qkv{suffix}.onnx"))
            s_out = HB_ONNXRuntime(model_file=str(onnx_dir / f"L{li}_sub1_out{suffix}.onnx"))
            s_ffn = HB_ONNXRuntime(model_file=str(onnx_dir / f"L{li}_sub2_ffn{suffix}.onnx"))

            inv_s_qkv = np.array(scale_meta[f"L{li}_inv_s_qkv"], dtype=np.float32) if scale_meta else np.ones(dim, np.float32)
            inv_s_out = np.array(scale_meta[f"L{li}_inv_s_out"], dtype=np.float32) if scale_meta else np.ones(dim, np.float32)

            x_in = np.transpose(x * inv_s_qkv[None, None, :], (0, 2, 1))[:, :, None, :]
            qkv = run_hb_sub(s_qkv, x_in)[:, :, 0, :].transpose(0, 2, 1)

            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(bsz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(bsz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(bsz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)

            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(float(head_dim)) + ext_mask
            probs = softmax(scores, axis=-1)
            ctx = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)

            ctx_in = np.transpose(ctx * inv_s_out[None, None, :], (0, 2, 1))[:, :, None, :]
            attn_out = run_hb_sub(s_out, ctx_in)[:, :, 0, :].transpose(0, 2, 1)

            # 零开销吸收：使用吸收了 1/s_ffn 的 norm1 权重与偏置
            if scale_meta:
                n1_w = np.array(scale_meta[f"L{li}_norm1_w_absorbed"], dtype=np.float32)
                n1_b = np.array(scale_meta[f"L{li}_norm1_b_absorbed"], dtype=np.float32)
                n1_raw = layer_norm(x + attn_out, base_norms[f"L{li}_norm1_w"], base_norms[f"L{li}_norm1_b"], eps)
                n1_abs = layer_norm(x + attn_out, n1_w, n1_b, eps)
            else:
                n1_raw = layer_norm(x + attn_out, base_norms[f"L{li}_norm1_w"], base_norms[f"L{li}_norm1_b"], eps)
                n1_abs = n1_raw

            ffn_in = np.transpose(n1_abs, (0, 2, 1))[:, :, None, :]
            ffn_out = run_hb_sub(s_ffn, ffn_in)[:, :, 0, :].transpose(0, 2, 1)
            x = layer_norm(n1_raw + ffn_out, base_norms[f"L{li}_norm2_w"], base_norms[f"L{li}_norm2_b"], eps)
            l_outs.append(x.copy())

        # MaskedLM Head
        h = l_outs[1] @ lm_ops["dense_w"].T + lm_ops["dense_b"]
        h = gelu_fast(h)
        h = layer_norm(h, lm_ops["ln_w"], lm_ops["ln_b"], eps)
        logits = h @ lm_ops["dec_w"].T + lm_ops["dec_b"]
        return l_outs[0], l_outs[1], logits

    # 先验证 FP32 胶水逻辑无误
    fp_l0, fp_l1, fp_logits = run_pipeline(ws / "models/phase2/onnx/bert_tiny/ptq_int8", {}, "")
    assert np.max(np.abs(fp_l1 - ref_l1)) < 1e-3, f"BERT FP32 glue mismatch: {np.max(np.abs(fp_l1 - ref_l1))}"
    assert np.max(np.abs(fp_logits - ref_logits)) < 1e-3, "BERT logits glue mismatch"
    print("  [OK] BERT-Tiny FP32 胶水串联与 HuggingFace 参考输出完全对齐 (max_err < 1e-3)")

    rows = []
    ref_mask_logits = ref_logits[mask_pos]
    ref_top1 = np.argmax(ref_mask_logits, axis=-1)
    ref_top5 = np.argsort(ref_mask_logits, axis=-1)[:, -5:]

    for scheme in schemes:
        meta_scheme = "ptq_int8" if scheme == "ptq_per_ch_max" else scheme
        scale_meta = json.loads((ws / f"models/phase2/onnx/bert_tiny/{meta_scheme}/smooth_scales.json").read_text(encoding="utf-8"))
        q_dir = ws / f"models/phase2/compiled/bert_tiny/{scheme}"
        q_l0, q_l1, q_logits = run_pipeline(q_dir, scale_meta, "_quantized")

        m_l0 = metrics(ref_l0, q_l0, attn_mask)
        m_l1 = metrics(ref_l1, q_l1, attn_mask)
        m_log = metrics(ref_logits, q_logits, attn_mask)

        got_mask_logits = q_logits[mask_pos]
        got_top1 = np.argmax(got_mask_logits, axis=-1)
        top1_acc = float(np.mean(got_top1 == ref_top1))
        top5_hits = [int(ref_top1[i] in np.argsort(got_mask_logits[i])[-5:]) for i in range(len(ref_top1))]
        top5_acc = float(np.mean(top5_hits))

        print(f"  {scheme:16s} | L0_cos={m_l0['cosine']:.5f} | L1_cos={m_l1['cosine']:.5f} (SQNR={m_l1['sqnr_db']:5.2f}dB) | Logits_cos={m_log['cosine']:.5f} | [MASK] Top1={top1_acc*100:5.1f}% Top5={top5_acc*100:5.1f}%")
        rows.append({
            "model": "bert_tiny", "layer": "full_2layers", "scheme": scheme,
            "cosine": round(m_l1["cosine"], 6), "sqnr_db": round(m_l1["sqnr_db"], 3),
            "mae": round(m_l1["mae"], 6), "max_err": round(m_l1["max_err"], 6),
            "logits_cosine": round(m_log["cosine"], 6), "top1_match": round(top1_acc, 4), "top5_match": round(top5_acc, 4),
        })
    return rows


def eval_smollm2(ws: Path, schemes: List[str]) -> List[Dict[str, object]]:
    print("\n=== 评测 Model B: SmolLM2-135M (Layer 0 & Layer 15 真实 LLM 离群层) ===")
    eval_dir = ws / "models/phase2/eval/smollm2"
    attn_mask = np.load(eval_dir / "attention_mask.npy")
    ops = np.load(eval_dir / "eval_cpu_ops.npz")
    eps = float(ops["rms_eps"][0])
    theta = float(ops["rope_theta"][0])
    num_heads = int(ops["num_heads"][0])
    num_kv_heads = int(ops["num_kv_heads"][0])
    head_dim = int(ops["head_dim"][0])
    kv_rep = num_heads // num_kv_heads

    rows = []
    for li in [0, 15]:
        x_in = np.load(eval_dir / f"L{li}_in.npy")
        ref_out = np.load(eval_dir / f"L{li}_out.npy")
        in_norm_orig = ops[f"L{li}_in_norm_w"]
        post_norm_orig = ops[f"L{li}_post_norm_w"]

        bsz, seq_len, dim = x_in.shape
        causal = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)[None, None, :, :]
        pad_mask = (1.0 - attn_mask[:, None, None, :].astype(np.float32)) * -1e9
        full_mask = causal + pad_mask

        def run_layer(onnx_dir: Path, scale_meta: dict, suffix: str) -> np.ndarray:
            s_qkv = HB_ONNXRuntime(model_file=str(onnx_dir / f"L{li}_L64_sub0_qkv{suffix}.onnx"))
            s_out = HB_ONNXRuntime(model_file=str(onnx_dir / f"L{li}_L64_sub1_out{suffix}.onnx"))
            s_mlp = HB_ONNXRuntime(model_file=str(onnx_dir / f"L{li}_L64_sub2_mlp{suffix}.onnx"))

            if scale_meta:
                in_w = np.array(scale_meta[f"L{li}_in_norm_w_absorbed"], dtype=np.float32)
                post_w = np.array(scale_meta[f"L{li}_post_norm_w_absorbed"], dtype=np.float32)
                inv_s_out = np.array(scale_meta[f"L{li}_inv_s_out"], dtype=np.float32)
            else:
                in_w, post_w = in_norm_orig, post_norm_orig
                inv_s_out = np.ones(dim, dtype=np.float32)

            normed1 = rms_norm(x_in, in_w, eps)
            qkv_in = np.transpose(normed1, (0, 2, 1))[:, :, None, :]
            qkv = run_hb_sub(s_qkv, qkv_in)[:, :, 0, :].transpose(0, 2, 1)

            q_dim = num_heads * head_dim
            kv_dim = num_kv_heads * head_dim
            q = qkv[:, :, :q_dim].reshape(bsz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
            k = qkv[:, :, q_dim : q_dim + kv_dim].reshape(bsz, seq_len, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
            v = qkv[:, :, q_dim + kv_dim :].reshape(bsz, seq_len, num_kv_heads, head_dim).transpose(0, 2, 1, 3)

            q, k = apply_rope(q, k, seq_len, head_dim, theta)
            k = np.repeat(k, kv_rep, axis=1)
            v = np.repeat(v, kv_rep, axis=1)

            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(float(head_dim)) + full_mask
            probs = softmax(scores, axis=-1)
            ctx = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)

            ctx_in = np.transpose(ctx * inv_s_out[None, None, :], (0, 2, 1))[:, :, None, :]
            attn_out = run_hb_sub(s_out, ctx_in)[:, :, 0, :].transpose(0, 2, 1)
            h = x_in + attn_out

            normed2 = rms_norm(h, post_w, eps)
            mlp_in = np.transpose(normed2, (0, 2, 1))[:, :, None, :]
            mlp_out = run_hb_sub(s_mlp, mlp_in)[:, :, 0, :].transpose(0, 2, 1)
            return h + mlp_out

        fp_out = run_layer(ws / "models/phase2/onnx/smollm2/ptq_int8", {}, "")
        m_fp = metrics(ref_out, fp_out, attn_mask)
        assert m_fp["max_err"] < 1e-3, f"SmolLM2 L{li} FP32 glue mismatch: {m_fp}"
        print(f"  [OK] SmolLM2 L{li} FP32 胶水与 HuggingFace 完全对齐 (max_err={m_fp['max_err']:.2e})")

        for scheme in schemes:
            meta_scheme = "ptq_int8" if scheme == "ptq_per_ch_max" else scheme
            scale_meta = json.loads((ws / f"models/phase2/onnx/smollm2/{meta_scheme}/smooth_scales.json").read_text(encoding="utf-8"))
            q_dir = ws / f"models/phase2/compiled/smollm2/{scheme}"
            got = run_layer(q_dir, scale_meta, "_quantized")
            m = metrics(ref_out, got, attn_mask)
            print(f"  L{li:<2d} | {scheme:16s} | cos={m['cosine']:.6f} | SQNR={m['sqnr_db']:6.2f} dB | MAE={m['mae']:.5f} | MaxErr={m['max_err']:.4f}")
            rows.append({
                "model": "smollm2_135m", "layer": f"L{li}_L64", "scheme": scheme,
                "cosine": round(m["cosine"], 6), "sqnr_db": round(m["sqnr_db"], 3),
                "mae": round(m["mae"], 6), "max_err": round(m["max_err"], 6),
                "logits_cosine": "", "top1_match": "", "top5_match": "",
            })
    return rows


def main() -> int:
    ws = Path("/workspace")
    schemes = ["ptq_int8", "smooth_a05", "smooth_a075", "ptq_per_ch_max"]
    rows = eval_bert_tiny(ws, schemes) + eval_smollm2(ws, schemes)

    out_csv = ws / "bench/results/phase2_quant_fidelity.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "layer", "scheme", "cosine", "sqnr_db", "mae", "max_err", "logits_cosine", "top1_match", "top5_match"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[完成] 量化保真评测结果已保存: {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
