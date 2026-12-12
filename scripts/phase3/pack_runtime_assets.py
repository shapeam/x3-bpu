#!/usr/bin/env python3
"""
Phase 3: 将 BERT-Tiny 与 SmolLM2-135M 的 FP32 对照权重、SmoothQuant 吸收后 Norm 参数、
以及真实测试集黄金参考输出打包为板端 C++ 零依赖二进制资产 (models/phase3_assets/)。
"""

import json
import struct
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, BertConfig, BertForMaskedLM


def write_tensor_pack(out_path: Path, tensors: Dict[str, np.ndarray]) -> None:
    """
    格式:
      magic (4B): b'X3WT'
      count (uint32)
      每条记录:
        name (64B UTF-8 zero-padded)
        ndim (uint32)
        shape[4] (4 x uint32)
        dtype (uint32: 0=float32, 1=int32)
        byte_len (uint64)
        raw bytes
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"X3WT")
        f.write(struct.pack("<I", len(tensors)))
        for name, arr in tensors.items():
            name_b = name.encode("utf-8")
            if len(name_b) >= 64:
                raise ValueError(f"Tensor name too long: {name}")
            name_pad = name_b + b"\x00" * (64 - len(name_b))
            if arr.dtype in (np.int32, np.int64):
                arr_c = np.ascontiguousarray(arr, dtype=np.int32)
                dtype_id = 1
            else:
                arr_c = np.ascontiguousarray(arr, dtype=np.float32)
                dtype_id = 0
            shape = list(arr_c.shape) + [1] * (4 - arr_c.ndim)
            if arr_c.ndim > 4:
                raise ValueError(f"ndim > 4 unsupported: {name} {arr_c.shape}")
            raw = arr_c.tobytes()
            f.write(name_pad)
            f.write(struct.pack("<I4IIQ", arr_c.ndim, *shape[:4], dtype_id, len(raw)))
            f.write(raw)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  [OK] {out_path} ({len(tensors)} tensors, {mb:.2f} MB)")


def pack_bert_tiny(phase2_root: Path, out_root: Path) -> None:
    print("=== 打包 BERT-Tiny 运行时资产 ===")
    cfg = BertConfig.from_pretrained("prajjwal1/bert-tiny")
    model = BertForMaskedLM.from_pretrained("prajjwal1/bert-tiny", config=cfg).eval()

    tensors: Dict[str, np.ndarray] = {}
    for li in range(2):
        layer = model.bert.encoder.layer[li]
        sa = layer.attention.self
        w_qkv = torch.cat([sa.query.weight, sa.key.weight, sa.value.weight], dim=0).detach().numpy()
        b_qkv = torch.cat([sa.query.bias, sa.key.bias, sa.value.bias], dim=0).detach().numpy()
        tensors[f"L{li}_qkv_w"] = w_qkv
        tensors[f"L{li}_qkv_b"] = b_qkv
        tensors[f"L{li}_out_w"] = layer.attention.output.dense.weight.detach().numpy()
        tensors[f"L{li}_out_b"] = layer.attention.output.dense.bias.detach().numpy()
        tensors[f"L{li}_ff1_w"] = layer.intermediate.dense.weight.detach().numpy()
        tensors[f"L{li}_ff1_b"] = layer.intermediate.dense.bias.detach().numpy()
        tensors[f"L{li}_ff2_w"] = layer.output.dense.weight.detach().numpy()
        tensors[f"L{li}_ff2_b"] = layer.output.dense.bias.detach().numpy()
        tensors[f"L{li}_norm1_w"] = layer.attention.output.LayerNorm.weight.detach().numpy()
        tensors[f"L{li}_norm1_b"] = layer.attention.output.LayerNorm.bias.detach().numpy()
        tensors[f"L{li}_norm2_w"] = layer.output.LayerNorm.weight.detach().numpy()
        tensors[f"L{li}_norm2_b"] = layer.output.LayerNorm.bias.detach().numpy()

    # SmoothQuant a075 参数 + a05 参数
    for scheme in ["ptq_int8", "smooth_a05", "smooth_a075"]:
        sm = json.loads((phase2_root / f"onnx/bert_tiny/{scheme}/smooth_scales.json").read_text(encoding="utf-8"))
        for li in range(2):
            tensors[f"{scheme}_L{li}_inv_s_qkv"] = np.array(sm[f"L{li}_inv_s_qkv"], dtype=np.float32)
            tensors[f"{scheme}_L{li}_inv_s_out"] = np.array(sm[f"L{li}_inv_s_out"], dtype=np.float32)
            tensors[f"{scheme}_L{li}_norm1_w_abs"] = np.array(sm[f"L{li}_norm1_w_absorbed"], dtype=np.float32)
            tensors[f"{scheme}_L{li}_norm1_b_abs"] = np.array(sm[f"L{li}_norm1_b_absorbed"], dtype=np.float32)

    pred = model.cls.predictions
    tensors["lm_dense_w"] = pred.transform.dense.weight.detach().numpy()
    tensors["lm_dense_b"] = pred.transform.dense.bias.detach().numpy()
    tensors["lm_ln_w"] = pred.transform.LayerNorm.weight.detach().numpy()
    tensors["lm_ln_b"] = pred.transform.LayerNorm.bias.detach().numpy()
    tensors["lm_dec_w"] = pred.decoder.weight.detach().numpy()
    tensors["lm_dec_b"] = pred.decoder.bias.detach().numpy()

    ev = phase2_root / "eval/bert_tiny"
    tensors["eval_input_ids"] = np.load(ev / "input_ids.npy").astype(np.int32)
    tensors["eval_attn_mask"] = np.load(ev / "attention_mask.npy").astype(np.int32)
    tensors["eval_emb_hidden"] = np.load(ev / "emb_hidden.npy").astype(np.float32)
    tensors["eval_l0_out"] = np.load(ev / "layer0_out.npy").astype(np.float32)
    tensors["eval_l1_out"] = np.load(ev / "layer1_out.npy").astype(np.float32)
    tensors["eval_logits"] = np.load(ev / "logits.npy").astype(np.float32)

    write_tensor_pack(out_root / "bert_tiny_assets.bin", tensors)


def pack_smollm2(phase2_root: Path, out_root: Path) -> None:
    print("=== 打包 SmolLM2-135M (Layer 0 & Layer 15) 运行时资产 ===")
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.float32).eval()
    scfg = model.config
    rope_theta = getattr(scfg, "rope_theta", None)
    if rope_theta is None and getattr(scfg, "rope_parameters", None):
        rope_theta = scfg.rope_parameters.get("rope_theta", 100000.0)
    if rope_theta is None:
        rope_theta = 100000.0

    tensors: Dict[str, np.ndarray] = {}
    tensors["meta_params"] = np.array(
        [scfg.rms_norm_eps, float(rope_theta), scfg.hidden_size, scfg.num_attention_heads, scfg.num_key_value_heads],
        dtype=np.float32,
    )

    ev = phase2_root / "eval/smollm2"
    attn_mask = np.load(ev / "attention_mask.npy").astype(np.int32)
    tensors["eval_attn_mask"] = attn_mask

    for li in [0, 15]:
        layer = model.model.layers[li]
        sa = layer.self_attn
        mlp = layer.mlp
        tensors[f"L{li}_qkv_w"] = torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0).detach().numpy()
        tensors[f"L{li}_out_w"] = sa.o_proj.weight.detach().numpy()
        tensors[f"L{li}_gate_w"] = mlp.gate_proj.weight.detach().numpy()
        tensors[f"L{li}_up_w"] = mlp.up_proj.weight.detach().numpy()
        tensors[f"L{li}_down_w"] = mlp.down_proj.weight.detach().numpy()
        tensors[f"L{li}_in_norm_w"] = layer.input_layernorm.weight.detach().numpy()
        tensors[f"L{li}_post_norm_w"] = layer.post_attention_layernorm.weight.detach().numpy()

        x_in = np.load(ev / f"L{li}_in.npy").astype(np.float32)
        y_out = np.load(ev / f"L{li}_out.npy").astype(np.float32)
        tensors[f"eval_L{li}_in"] = x_in
        tensors[f"eval_L{li}_out"] = y_out

        if li == 0:
            # 为 L=1 Decode 生成精确 PyTorch Layer 0 单步黄金参考 (取每条序列最后 1 个 token，pos_id=0)
            x_l1 = torch.from_numpy(x_in[:, -1:, :].copy())
            with torch.no_grad():
                pos_ids = torch.zeros((x_l1.shape[0], 1), dtype=torch.long)
                pos_emb = model.model.rotary_emb(x_l1, pos_ids)
                y_l1 = layer(x_l1, position_embeddings=pos_emb)
                if isinstance(y_l1, tuple):
                    y_l1 = y_l1[0]
            tensors["eval_L0_L1_in"] = x_l1.numpy().astype(np.float32)
            tensors["eval_L0_L1_out"] = y_l1.numpy().astype(np.float32)

    for scheme in ["ptq_int8", "smooth_a05", "smooth_a075"]:
        sm = json.loads((phase2_root / f"onnx/smollm2/{scheme}/smooth_scales.json").read_text(encoding="utf-8"))
        for li in [0, 15]:
            tensors[f"{scheme}_L{li}_inv_s_out"] = np.array(sm[f"L{li}_inv_s_out"], dtype=np.float32)
            tensors[f"{scheme}_L{li}_in_norm_w_abs"] = np.array(sm[f"L{li}_in_norm_w_absorbed"], dtype=np.float32)
            tensors[f"{scheme}_L{li}_post_norm_w_abs"] = np.array(sm[f"L{li}_post_norm_w_absorbed"], dtype=np.float32)

    write_tensor_pack(out_root / "smollm2_assets.bin", tensors)


def main() -> int:
    phase2_root = Path("models/phase2")
    out_root = Path("models/phase3_assets")
    pack_bert_tiny(phase2_root, out_root)
    pack_smollm2(phase2_root, out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
