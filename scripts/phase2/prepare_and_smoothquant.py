#!/usr/bin/env python3
"""
Phase 2: 真实预训练模型 (BERT-Tiny & SmolLM2-135M) 自动拆图、离群值分析与 SmoothQuant 离线重参数化
输出:
  - models/phase2/onnx/<model>/<scheme>/<subgraph>.onnx
  - models/phase2/calib/<model>/<scheme>/<subgraph>/sample_*.bin (raw float32, 无 .npy 头)
  - models/phase2/eval/<model>/... (真实测试句子输入与 FP32 黄金参考输出)
  - models/phase2/manifest.json
  - bench/results/phase2_outlier_stats.json
"""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CALIB_SENTENCES = [
    "Edge artificial intelligence enables low latency inference directly on embedded devices.",
    "Transformers rely on self-attention mechanisms and feed-forward linear projections.",
    "Quantization reduces memory bandwidth by converting 32-bit floats into 8-bit integers.",
    "Outlier channels in large language models often degrade naive post-training quantization.",
    "The quick brown fox jumps over the lazy dog near the quiet river bank.",
    "Distributed inference across two Ethernet-connected nodes requires careful pipelining.",
    "In computer architecture, systolic arrays accelerate dense matrix multiplications efficiently.",
    "Hardware accelerators designed for convolutional networks can emulate linear layers using 1x1 kernels.",
    "Calibration datasets should cover diverse linguistic patterns, numbers, and punctuation marks.",
    "Python and C++ runtimes communicate through physically contiguous ION memory buffers.",
    "During autoregressive decoding, sequence length equals one and synchronization overhead dominates.",
    "Prefill processing handles the entire prompt in parallel, achieving high compute utilization.",
    "Cache invalidation ensures the ARM processor reads fresh results written by the accelerator.",
    "SmoothQuant migrates quantization difficulty from activations into weights mathematically.",
    "Residual connections and layer normalization stabilize deep neural network training.",
    "Rotary position embeddings encode token order directly inside query and key vectors.",
    "Grouped-query attention reduces key-value cache size while preserving model quality.",
    "The temperature of the embedded SoC stayed around forty-six degrees Celsius under load.",
    "Gigabit Ethernet provides roughly one hundred megabytes per second of sustained throughput.",
    "Scientists published empirical measurements comparing CPU NEON kernels against BPU subgraphs.",
    "Please verify that all tensor shapes respect the sixteen-byte alignment constraint.",
    "Modern compilers fuse elementwise activations like SiLU and GELU into lookup tables.",
    "When sequence length reaches sixty-four tokens, accelerator throughput surpasses four cores.",
    "Masked language models predict missing tokens using bidirectional contextual representations.",
    "SwiGLU combines a gated linear unit with a smooth non-monotonic activation function.",
    "Memory-bound workloads benefit substantially from reducing data layout transpositions.",
    "Zero-copy buffer sharing avoids redundant memcpy operations across kernel boundaries.",
    "A balanced cost model captures both arithmetic intensity and fixed dispatch latency.",
    "OpenExplorer converts ONNX graphs into quantized binary instructions for Bernoulli cores.",
    "Statistical outliers exceeding ten times the median magnitude occur in specific hidden channels.",
    "Fine-grained profiling isolates flush, compute, and dequantize latencies down to microseconds.",
    "Reproducible benchmarks require locking processor governors to performance mode.",
]

EVAL_SENTENCES = [
    "Heterogeneous [MASK] accelerates transformer inference on edge neural processing units.",
    "SmoothQuant balances activation [MASK] to preserve int8 quantization accuracy.",
    "The embedded [MASK] achieved a seven-fold speedup during prefill computation.",
    "Distributed language [MASK] partition transformer layers across gigabit network links.",
    "Physical [MASK] memory enables zero-copy sharing between CPU and BPU.",
    "Autoregressive decoding processes a single [MASK] at each generation step.",
    "Compiler graph [MASK] can introduce unexpected host synchronization overhead.",
    "Empirical [MASK] reveal the exact crossover point between CPU and accelerator.",
]

EVAL_CAUSAL_PROMPTS = [
    "Edge artificial intelligence accelerates transformer inference by",
    "Quantization outlier channels in large language models can be",
    "When deploying neural networks on embedded hardware, zero-copy memory",
    "Distributed inference across two network-connected boards requires",
    "During autoregressive token generation, memory bandwidth becomes the",
    "Converting dense linear projections into one-by-one convolutions allows",
    "Careful microbenchmarking reveals that hidden layout conversions cost",
    "In summary, the empirical evaluation demonstrates that smooth quantization",
]


def load_hf_model_and_tokenizer(model_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BertConfig, BertForMaskedLM, BertTokenizer

    def _try_load():
        if "bert" in model_id.lower():
            tok = BertTokenizer.from_pretrained(model_id)
            cfg = BertConfig.from_pretrained(model_id)
            mdl = BertForMaskedLM.from_pretrained(model_id, config=cfg)
        else:
            tok = AutoTokenizer.from_pretrained(model_id)
            mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        return tok, mdl

    try:
        return _try_load()
    except Exception as exc:
        print(f"[提示] 直连下载 {model_id} 失败 ({exc})，切换至 hf-mirror.com 重试...")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        return _try_load()


def export_onnx(module: nn.Module, dummy: torch.Tensor, path: Path, opset: int = 11) -> None:
    module.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(module, dummy, str(path), **kwargs)


def save_calib_bins(calib_dir: Path, tensors: List[np.ndarray]) -> None:
    """将激活列表保存为 raw float32 .bin（1xCx1xL，无 .npy 文件头）。"""
    calib_dir.mkdir(parents=True, exist_ok=True)
    for old in calib_dir.glob("*"):
        old.unlink()
    for idx, arr in enumerate(tensors):
        np.ascontiguousarray(arr, dtype=np.float32).tofile(calib_dir / f"sample_{idx:03d}.bin")


def linear_to_conv1x1(weight: torch.Tensor, bias: torch.Tensor = None) -> nn.Conv2d:
    out_c, in_c = weight.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=(bias is not None))
    with torch.no_grad():
        conv.weight.copy_(weight.view(out_c, in_c, 1, 1))
        if bias is not None:
            conv.bias.copy_(bias)
    return conv


def compute_smooth_scale(act_abs_max: torch.Tensor, weight: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha <= 0.0:
        return torch.ones_like(act_abs_max)
    w_abs_max = weight.abs().max(dim=0).values.clamp(min=1e-5)
    act_clamped = act_abs_max.clamp(min=1e-5)
    s = (act_clamped.pow(alpha) / w_abs_max.pow(1.0 - alpha)).clamp(min=1e-5, max=1e4)
    return s


def summarize_outliers(name: str, acts: List[torch.Tensor]) -> Dict[str, object]:
    stacked = torch.cat([a.reshape(-1, a.shape[-1]).abs() for a in acts], dim=0)
    ch_max = stacked.max(dim=0).values
    global_max = float(ch_max.max().item())
    median_ch = float(ch_max.median().item())
    mean_abs = float(stacked.mean().item())
    p99 = float(torch.quantile(stacked.flatten().float(), 0.99).item())
    top5_idx = torch.topk(ch_max, k=min(5, ch_max.numel())).indices.tolist()
    top5_val = [round(float(ch_max[i].item()), 4) for i in top5_idx]
    return {
        "name": name,
        "hidden_dim": int(ch_max.numel()),
        "global_max_abs": round(global_max, 5),
        "median_channel_max": round(median_ch, 5),
        "peak_to_median_ratio": round(global_max / max(median_ch, 1e-8), 3),
        "mean_abs": round(mean_abs, 5),
        "p99_abs": round(p99, 5),
        "top5_channel_idx": top5_idx,
        "top5_channel_max": top5_val,
    }


class BertFFNConv(nn.Module):
    def __init__(self, fc1: nn.Conv2d, fc2: nn.Conv2d) -> None:
        super().__init__()
        self.fc1 = fc1
        self.fc2 = fc2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SmolMLPConv(nn.Module):
    def __init__(self, gate: nn.Conv2d, up: nn.Conv2d, down: nn.Conv2d) -> None:
        super().__init__()
        self.gate = gate
        self.up = up
        self.down = down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def process_bert_tiny(out_root: Path, seq_len: int, schemes: List[Tuple[str, float]], outlier_stats: list) -> dict:
    print("\n================ 处理 Model A: prajjwal1/bert-tiny ================")
    tok, model = load_hf_model_and_tokenizer("prajjwal1/bert-tiny")
    model.eval()

    calib_enc = tok(CALIB_SENTENCES, padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")
    eval_enc = tok(EVAL_SENTENCES, padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")

    # 收集每个静态线性层输入激活
    acts: Dict[str, List[torch.Tensor]] = {}
    layer_io: Dict[int, Dict[str, List[torch.Tensor]]] = {0: {"x": []}, 1: {"x": []}}

    def make_hook(key: str):
        def _hook(_mod, inp, _out):
            acts.setdefault(key, []).append(inp[0].detach().cpu())
        return _hook

    hooks = []
    for li in range(2):
        layer = model.bert.encoder.layer[li]
        hooks.append(layer.attention.self.query.register_forward_hook(make_hook(f"L{li}_qkv_in")))
        hooks.append(layer.attention.output.dense.register_forward_hook(make_hook(f"L{li}_out_in")))
        hooks.append(layer.intermediate.dense.register_forward_hook(make_hook(f"L{li}_ffn_in")))
        hooks.append(layer.output.dense.register_forward_hook(make_hook(f"L{li}_down_in")))

    with torch.no_grad():
        for i in range(len(CALIB_SENTENCES)):
            ids = calib_enc["input_ids"][i : i + 1]
            mask = calib_enc["attention_mask"][i : i + 1]
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            layer_io[0]["x"].append(out.hidden_states[0].detach().cpu())
            layer_io[1]["x"].append(out.hidden_states[1].detach().cpu())

    for h in hooks:
        h.remove()

    for k in sorted(acts.keys()):
        st = summarize_outliers(f"bert_tiny.{k}", acts[k])
        outlier_stats.append(st)
        print(f"  [Outlier] {st['name']:24s} | max={st['global_max_abs']:7.3f} | med_ch={st['median_channel_max']:6.3f} | ratio={st['peak_to_median_ratio']:5.2f}x")

    # 保存真实测试集黄金参考
    eval_dir = out_root / "eval" / "bert_tiny"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        eval_out = model(
            input_ids=eval_enc["input_ids"],
            attention_mask=eval_enc["attention_mask"],
            output_hidden_states=True,
        )
    np.save(eval_dir / "input_ids.npy", eval_enc["input_ids"].numpy())
    np.save(eval_dir / "attention_mask.npy", eval_enc["attention_mask"].numpy())
    np.save(eval_dir / "emb_hidden.npy", eval_out.hidden_states[0].numpy())
    np.save(eval_dir / "layer0_out.npy", eval_out.hidden_states[1].numpy())
    np.save(eval_dir / "layer1_out.npy", eval_out.hidden_states[2].numpy())
    np.save(eval_dir / "logits.npy", eval_out.logits.numpy())

    # 导出并保存 Norm/Head 参数供 eval_quant_fidelity 使用
    norm_weights = {}
    for li in range(2):
        layer = model.bert.encoder.layer[li]
        norm_weights[f"L{li}_norm1_w"] = layer.attention.output.LayerNorm.weight.detach().numpy()
        norm_weights[f"L{li}_norm1_b"] = layer.attention.output.LayerNorm.bias.detach().numpy()
        norm_weights[f"L{li}_norm2_w"] = layer.output.LayerNorm.weight.detach().numpy()
        norm_weights[f"L{li}_norm2_b"] = layer.output.LayerNorm.bias.detach().numpy()
    np.savez(eval_dir / "base_norms.npz", **norm_weights)

    entries = []
    for scheme_name, alpha in schemes:
        print(f"  -> 生成方案 {scheme_name} (alpha={alpha}) ...")
        scale_meta = {}
        for li in range(2):
            layer = model.bert.encoder.layer[li]
            sa = layer.attention.self

            w_qkv = torch.cat([sa.query.weight, sa.key.weight, sa.value.weight], dim=0).detach()
            b_qkv = torch.cat([sa.query.bias, sa.key.bias, sa.value.bias], dim=0).detach()
            w_out = layer.attention.output.dense.weight.detach()
            b_out = layer.attention.output.dense.bias.detach()
            w_ff1 = layer.intermediate.dense.weight.detach()
            b_ff1 = layer.intermediate.dense.bias.detach()
            w_ff2 = layer.output.dense.weight.detach()
            b_ff2 = layer.output.dense.bias.detach()

            def _max_ch(key):
                return torch.cat([t.reshape(-1, t.shape[-1]).abs() for t in acts[key]], dim=0).max(dim=0).values

            s_qkv = compute_smooth_scale(_max_ch(f"L{li}_qkv_in"), w_qkv, alpha)
            s_out = compute_smooth_scale(_max_ch(f"L{li}_out_in"), w_out, alpha)
            s_ff1 = compute_smooth_scale(_max_ch(f"L{li}_ffn_in"), w_ff1, alpha)

            # 1) sub0_qkv: W_qkv * s_qkv, 输入乘以 1/s_qkv（对于 L1 可吸收进 L0 norm2，这里显式保留 inv_s 以保持逐层独立并同时记录可吸收）
            c_qkv = linear_to_conv1x1(w_qkv * s_qkv.unsqueeze(0), b_qkv)
            # 验证数学等价性 (Conv1x1(x / s) == Linear(x))
            x_chk = acts[f"L{li}_qkv_in"][0]
            ref_qkv = F.linear(x_chk, w_qkv, b_qkv)
            got_qkv = c_qkv((x_chk / s_qkv).permute(0, 2, 1).unsqueeze(2)).squeeze(2).permute(0, 2, 1)
            assert (ref_qkv - got_qkv).abs().max().item() < 1e-4, f"BERT L{li} qkv equiv fail"

            # 2) sub1_out
            c_out = linear_to_conv1x1(w_out * s_out.unsqueeze(0), b_out)
            x_ochk = acts[f"L{li}_out_in"][0]
            ref_out = F.linear(x_ochk, w_out, b_out)
            got_out = c_out((x_ochk / s_out).permute(0, 2, 1).unsqueeze(2)).squeeze(2).permute(0, 2, 1)
            assert (ref_out - got_out).abs().max().item() < 1e-4, f"BERT L{li} out equiv fail"

            # 3) sub2_ffn (fc1 + GELU + fc2): 将 1/s_ff1 吸收进 norm1，或显式平滑 fc1；此处连同 norm1 吸收一并验证
            # 注: bert-tiny 的 fc2 输入为 GELU 输出，离群值极低且可在 fc1 输出处吸收 1/s_ff2，这里主要平滑高离群的 ffn_in (s_ff1)
            c_ff1 = linear_to_conv1x1(w_ff1 * s_ff1.unsqueeze(0), b_ff1)
            c_ff2 = linear_to_conv1x1(w_ff2, b_ff2)
            m_ffn = BertFFNConv(c_ff1, c_ff2)
            x_fchk = acts[f"L{li}_ffn_in"][0]
            ref_ffn = F.linear(F.gelu(F.linear(x_fchk, w_ff1, b_ff1)), w_ff2, b_ff2)
            got_ffn = m_ffn((x_fchk / s_ff1).permute(0, 2, 1).unsqueeze(2)).squeeze(2).permute(0, 2, 1)
            assert (ref_ffn - got_ffn).abs().max().item() < 1e-4, f"BERT L{li} ffn equiv fail"

            # 吸收后 norm1 参数 (norm1(z) / s_ff1)
            n1_w = layer.attention.output.LayerNorm.weight.detach() / s_ff1
            n1_b = layer.attention.output.LayerNorm.bias.detach() / s_ff1

            scale_meta[f"L{li}_inv_s_qkv"] = (1.0 / s_qkv).tolist()
            scale_meta[f"L{li}_inv_s_out"] = (1.0 / s_out).tolist()
            scale_meta[f"L{li}_inv_s_ffn"] = (1.0 / s_ff1).tolist()
            scale_meta[f"L{li}_norm1_w_absorbed"] = n1_w.tolist()
            scale_meta[f"L{li}_norm1_b_absorbed"] = n1_b.tolist()

            sub_specs = [
                (f"L{li}_sub0_qkv", c_qkv, [((t / s_qkv).permute(0, 2, 1).unsqueeze(2)).numpy() for t in acts[f"L{li}_qkv_in"]]),
                (f"L{li}_sub1_out", c_out, [((t / s_out).permute(0, 2, 1).unsqueeze(2)).numpy() for t in acts[f"L{li}_out_in"]]),
                (f"L{li}_sub2_ffn", m_ffn, [((t / s_ff1).permute(0, 2, 1).unsqueeze(2)).numpy() for t in acts[f"L{li}_ffn_in"]]),
            ]
            for sub_name, mod, calib_arrs in sub_specs:
                onnx_p = out_root / "onnx" / "bert_tiny" / scheme_name / f"{sub_name}.onnx"
                calib_d = out_root / "calib" / "bert_tiny" / scheme_name / sub_name
                dummy = torch.from_numpy(calib_arrs[0])
                export_onnx(mod, dummy, onnx_p)
                save_calib_bins(calib_d, calib_arrs)
                entries.append({
                    "model": "bert_tiny",
                    "scheme": scheme_name,
                    "alpha": alpha,
                    "layer": li,
                    "seq_len": seq_len,
                    "subgraph": sub_name,
                    "onnx_path": str(onnx_p).replace("\\", "/"),
                    "calib_dir": str(calib_d).replace("\\", "/"),
                })

        meta_path = out_root / "onnx" / "bert_tiny" / scheme_name / "smooth_scales.json"
        meta_path.write_text(json.dumps(scale_meta, indent=2), encoding="utf-8")
    return {"entries": entries}


def process_smollm2(out_root: Path, seq_len: int, schemes: List[Tuple[str, float]], outlier_stats: list) -> dict:
    print("\n================ 处理 Model B: HuggingFaceTB/SmolLM2-135M ================")
    tok, model = load_hf_model_and_tokenizer("HuggingFaceTB/SmolLM2-135M")
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    calib_enc = tok(CALIB_SENTENCES, padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")
    eval_enc = tok(EVAL_CAUSAL_PROMPTS, padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")

    target_layers = [0, 15]
    acts: Dict[str, List[torch.Tensor]] = {}

    def make_hook(key: str):
        def _hook(_mod, inp, _out):
            acts.setdefault(key, []).append(inp[0].detach().cpu())
        return _hook

    hooks = []
    for li in target_layers:
        layer = model.model.layers[li]
        hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook(f"L{li}_qkv_in")))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(f"L{li}_out_in")))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook(f"L{li}_mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(f"L{li}_down_in")))

    with torch.no_grad():
        for i in range(len(CALIB_SENTENCES)):
            ids = calib_enc["input_ids"][i : i + 1]
            mask = calib_enc["attention_mask"][i : i + 1]
            model(input_ids=ids, attention_mask=mask)

    for h in hooks:
        h.remove()

    for k in sorted(acts.keys()):
        st = summarize_outliers(f"smollm2.{k}", acts[k])
        outlier_stats.append(st)
        print(f"  [Outlier] {st['name']:24s} | max={st['global_max_abs']:7.3f} | med_ch={st['median_channel_max']:6.3f} | ratio={st['peak_to_median_ratio']:5.2f}x")

    # 保存 Layer 0 & Layer 15 的真实评估输入输出与 RMSNorm 权重
    eval_dir = out_root / "eval" / "smollm2"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        eval_out = model(
            input_ids=eval_enc["input_ids"],
            attention_mask=eval_enc["attention_mask"],
            output_hidden_states=True,
        )
    np.save(eval_dir / "input_ids.npy", eval_enc["input_ids"].numpy())
    np.save(eval_dir / "attention_mask.npy", eval_enc["attention_mask"].numpy())
    for li in target_layers:
        np.save(eval_dir / f"L{li}_in.npy", eval_out.hidden_states[li].numpy())
        np.save(eval_dir / f"L{li}_out.npy", eval_out.hidden_states[li + 1].numpy())

    entries = []
    for scheme_name, alpha in schemes:
        print(f"  -> 生成方案 {scheme_name} (alpha={alpha}) ...")
        scale_meta = {}
        for li in target_layers:
            layer = model.model.layers[li]
            sa = layer.self_attn
            mlp = layer.mlp

            w_qkv = torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0).detach()
            w_out = sa.o_proj.weight.detach()
            w_gate = mlp.gate_proj.weight.detach()
            w_up = mlp.up_proj.weight.detach()
            w_down = mlp.down_proj.weight.detach()

            def _max_ch(key):
                return torch.cat([t.reshape(-1, t.shape[-1]).abs() for t in acts[key]], dim=0).max(dim=0).values

            s_qkv = compute_smooth_scale(_max_ch(f"L{li}_qkv_in"), w_qkv, alpha)
            s_out = compute_smooth_scale(_max_ch(f"L{li}_out_in"), w_out, alpha)
            w_gu = torch.cat([w_gate, w_up], dim=0)
            s_mlp = compute_smooth_scale(_max_ch(f"L{li}_mlp_in"), w_gu, alpha)
            s_down = compute_smooth_scale(_max_ch(f"L{li}_down_in"), w_down, alpha)

            # 1) sub0_qkv (无 bias; 1/s_qkv 零开销吸收进 input_layernorm.weight)
            c_qkv = linear_to_conv1x1(w_qkv * s_qkv.unsqueeze(0), None)
            x_qchk = acts[f"L{li}_qkv_in"][0]
            assert (F.linear(x_qchk, w_qkv) - c_qkv((x_qchk / s_qkv).permute(0, 2, 1).unsqueeze(2)).squeeze(2).permute(0, 2, 1)).abs().max().item() < 1e-4

            # 2) sub1_out
            c_out = linear_to_conv1x1(w_out * s_out.unsqueeze(0), None)
            x_ochk = acts[f"L{li}_out_in"][0]
            assert (F.linear(x_ochk, w_out) - c_out((x_ochk / s_out).permute(0, 2, 1).unsqueeze(2)).squeeze(2).permute(0, 2, 1)).abs().max().item() < 1e-4

            # 3) sub2_mlp: 1/s_mlp 吸收进 post_attention_layernorm.weight；1/s_down 直接吸收进 up_proj 输出行，零开销！
            c_gate = linear_to_conv1x1(w_gate * s_mlp.unsqueeze(0), None)
            c_up = linear_to_conv1x1((w_up / s_down.unsqueeze(1)) * s_mlp.unsqueeze(0), None)
            c_down = linear_to_conv1x1(w_down * s_down.unsqueeze(0), None)
            m_mlp = SmolMLPConv(c_gate, c_up, c_down)
            x_mchk = acts[f"L{li}_mlp_in"][0]
            ref_mlp = F.linear(F.silu(F.linear(x_mchk, w_gate)) * F.linear(x_mchk, w_up), w_down)
            got_mlp = m_mlp((x_mchk / s_mlp).permute(0, 2, 1).unsqueeze(2)).squeeze(2).permute(0, 2, 1)
            assert (ref_mlp - got_mlp).abs().max().item() < 1e-4, f"SmolLM2 L{li} SwiGLU equiv fail"

            scale_meta[f"L{li}_inv_s_qkv"] = (1.0 / s_qkv).tolist()
            scale_meta[f"L{li}_inv_s_out"] = (1.0 / s_out).tolist()
            scale_meta[f"L{li}_inv_s_mlp"] = (1.0 / s_mlp).tolist()
            scale_meta[f"L{li}_in_norm_w_absorbed"] = (layer.input_layernorm.weight.detach() / s_qkv).tolist()
            scale_meta[f"L{li}_post_norm_w_absorbed"] = (layer.post_attention_layernorm.weight.detach() / s_mlp).tolist()

            # 导出 L=64 Prefill（L0 & L15）以及 L=1 Decode（L0）
            lens_to_export = [seq_len, 1] if li == 0 else [seq_len]
            for cur_l in lens_to_export:
                def _slice_l(t_list, scale_vec):
                    out = []
                    for t in t_list:
                        arr = (t / scale_vec).permute(0, 2, 1).unsqueeze(2)
                        if cur_l == 1:
                            arr = arr[:, :, :, -1:]
                        out.append(arr.numpy())
                    return out

                sub_specs = [
                    (f"L{li}_L{cur_l}_sub0_qkv", c_qkv, _slice_l(acts[f"L{li}_qkv_in"], s_qkv)),
                    (f"L{li}_L{cur_l}_sub1_out", c_out, _slice_l(acts[f"L{li}_out_in"], s_out)),
                    (f"L{li}_L{cur_l}_sub2_mlp", m_mlp, _slice_l(acts[f"L{li}_mlp_in"], s_mlp)),
                ]
                for sub_name, mod, calib_arrs in sub_specs:
                    onnx_p = out_root / "onnx" / "smollm2" / scheme_name / f"{sub_name}.onnx"
                    calib_d = out_root / "calib" / "smollm2" / scheme_name / sub_name
                    dummy = torch.from_numpy(calib_arrs[0])
                    export_onnx(mod, dummy, onnx_p)
                    save_calib_bins(calib_d, calib_arrs)
                    entries.append({
                        "model": "smollm2",
                        "scheme": scheme_name,
                        "alpha": alpha,
                        "layer": li,
                        "seq_len": cur_l,
                        "subgraph": sub_name,
                        "onnx_path": str(onnx_p).replace("\\", "/"),
                        "calib_dir": str(calib_d).replace("\\", "/"),
                    })

        meta_path = out_root / "onnx" / "smollm2" / scheme_name / "smooth_scales.json"
        meta_path.write_text(json.dumps(scale_meta, indent=2), encoding="utf-8")
    return {"entries": entries}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 自动拆图与 SmoothQuant 离线重参数化")
    parser.add_argument("--out-root", type=Path, default=Path("models/phase2"))
    parser.add_argument("--seq-len", type=int, default=64)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    schemes = [
        ("ptq_int8", 0.0),
        ("smooth_a05", 0.5),
        ("smooth_a075", 0.75),
    ]

    outlier_stats: list = []
    bert_res = process_bert_tiny(args.out_root, args.seq_len, schemes, outlier_stats)
    smol_res = process_smollm2(args.out_root, args.seq_len, schemes, outlier_stats)

    Path("bench/results").mkdir(parents=True, exist_ok=True)
    Path("bench/results/phase2_outlier_stats.json").write_text(
        json.dumps(outlier_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        "seq_len": args.seq_len,
        "schemes": [s[0] for s in schemes],
        "entries": bert_res["entries"] + smol_res["entries"],
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[完成] Phase 2 共导出 {len(manifest['entries'])} 个拆图 ONNX，清单位于 {args.out_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
