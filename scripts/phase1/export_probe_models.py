#!/usr/bin/env python3
"""
Phase 1 (48 小时止损探路): 导出两类探路 ONNX 模型与校准集
  A. 标准单层 Transformer Block (BERT-Tiny / ViT-Tiny) 及其纯 Linear 等效子图
  B. 1x1 Conv2d 伪装 Linear 微基准 (QKV 融合投影、FFN 双层块)，覆盖 L=1 非对齐 vs 16B 对齐及 2D 折叠分块
"""

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardTransformerBlock(nn.Module):
    """标准单层 Transformer Encoder Block（无外部模型依赖，支持 Post-LN 与 Pre-LN）。"""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, norm_type: str = "post") -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) 必须能被 num_heads ({num_heads}) 整除")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm_type = norm_type

        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.norm1 = nn.LayerNorm(embed_dim)

        self.ffn_up = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn_down = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.norm2 = nn.LayerNorm(embed_dim)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        ctx = torch.matmul(attn_probs, v)
        ctx = ctx.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.out_proj(ctx)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn_down(F.gelu(self.ffn_up(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "pre":
            x = x + self._attention(self.norm1(x))
            x = x + self._ffn(self.norm2(x))
            return x
        x = self.norm1(x + self._attention(x))
        x = self.norm2(x + self._ffn(x))
        return x


class LinearOnlyProbe(nn.Module):
    """与单层 Transformer 等价算子规模的纯静态 Linear 基准（对照 CPU Linear vs BPU 1x1 Conv2d）。"""

    def __init__(self, embed_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.ffn_up = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn_down = nn.Linear(ffn_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(x)
        q = qkv[..., : x.shape[-1]]
        out = self.out_proj(q)
        ffn = self.ffn_down(F.relu(self.ffn_up(out)))
        return ffn


class Conv1x1QKVProbe(nn.Module):
    """使用 1x1 Conv2d 伪装融合 QKV 投影: [1, D, H, W] -> [1, 3*D, H, W]。"""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.conv_qkv = nn.Conv2d(embed_dim, embed_dim * 3, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_qkv(x)


class Conv1x1FFNProbe(nn.Module):
    """使用两层 1x1 Conv2d 伪装 FFN 块（支持 none/relu/gelu 对比回退行为）。"""

    def __init__(self, embed_dim: int, ffn_dim: int, act: str = "relu") -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(embed_dim, ffn_dim, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(ffn_dim, embed_dim, kernel_size=1, bias=True)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc1(x)
        if self.act == "relu":
            y = F.relu(y)
        elif self.act == "gelu":
            y = F.gelu(y)
        return self.fc2(y)


def export_onnx_model(
    model: nn.Module,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    opset: int,
    check_onnx: bool,
) -> None:
    """兼容 PyTorch 1.x / 2.x 的 ONNX 导出封装。"""
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)

    if check_onnx:
        try:
            import onnx  # type: ignore

            proto = onnx.load(str(onnx_path))
            onnx.checker.check_model(proto)
        except ImportError:
            pass


def generate_calib_raw(
    calib_dir: Path,
    shape: Tuple[int, ...],
    num_samples: int,
    seed: int,
) -> None:
    """生成固定随机种子的 raw float32 NCHW 校准样本（hb_mapper 使用 np.fromfile 读取，不可含 .npy 文件头）。"""
    calib_dir.mkdir(parents=True, exist_ok=True)
    for old in calib_dir.glob("*.npy"):
        old.unlink()
    rng = np.random.default_rng(seed)
    for idx in range(num_samples):
        arr = rng.normal(loc=0.0, scale=0.5, size=shape).astype(np.float32)
        arr.tofile(calib_dir / f"sample_{idx:03d}.bin")


def parse_seq_lens(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 RDK X3 Phase 1 探路 ONNX 模型与校准数据")
    parser.add_argument("--out-dir", type=Path, default=Path("models/onnx"), help="ONNX 输出根目录")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset 版本（推荐 11 适配 hb_mapper）")
    parser.add_argument("--seq-lens", type=str, default="1,16,32,64,128,256", help="Transformer 序列长度列表")
    parser.add_argument("--norm-type", choices=["post", "pre"], default="post", help="Transformer LayerNorm 位置")
    parser.add_argument("--calib-samples", type=int, default=8, help="每个 1x1 Conv 模型生成的校准样本数")
    parser.add_argument("--include-d768", action="store_true", help="在 1x1 Conv 微基准中额外加入 D=768 (Base 宽度)")
    parser.add_argument("--include-gelu-conv", action="store_true", help="额外导出带 GELU 的 1x1 Conv FFN 用于观察官方回退")
    parser.add_argument("--check-onnx", action="store_true", help="若本机已安装 onnx 包则校验导出模型")
    parser.add_argument("--quick", action="store_true", help="仅导出精简子集用于快速联调")
    args = parser.parse_args()

    torch.manual_seed(2026)

    onnx_available = False
    if args.check_onnx:
        try:
            import onnx  # noqa: F401
            onnx_available = True
        except ImportError:
            print("[提示] 未检测到 python onnx 包，导出后将跳过 onnx.checker（不影响脚本导出或 Docker 内校验）")

    try:
        import onnx  # noqa: F401
    except ImportError:
        print("[警告] 当前 Python 环境未安装 `onnx` 包；若 torch.onnx.export 报错，请先执行 `pip install onnx`。")

    seq_lens = [1, 16, 64] if args.quick else parse_seq_lens(args.seq_lens)
    transformer_specs = [
        ("bert_tiny", 128, 2, 512),
        ("vit_tiny", 192, 3, 768),
    ]
    if args.quick:
        transformer_specs = [("bert_tiny", 128, 2, 512)]

    manifest: Dict[str, object] = {
        "opset": args.opset,
        "norm_type": args.norm_type,
        "transformer_models": [],
        "linear_only_models": [],
        "conv1x1_models": [],
    }

    # 1. 导出标准单层 Transformer Block 与纯 Linear 基线模型
    print("=== [1/2] 导出单层 Transformer Block 与纯 Linear 基准模型 ===")
    for name, dim, heads, ffn_dim in transformer_specs:
        block = StandardTransformerBlock(dim, heads, ffn_dim, norm_type=args.norm_type)
        linear_only = LinearOnlyProbe(dim, ffn_dim)
        for seq_len in seq_lens:
            dummy = torch.randn(1, seq_len, dim, dtype=torch.float32)

            tf_name = f"{name}_1layer_L{seq_len}"
            tf_path = args.out_dir / "transformer" / f"{tf_name}.onnx"
            export_onnx_model(block, dummy, tf_path, args.opset, args.check_onnx and onnx_available)
            manifest["transformer_models"].append({
                "name": tf_name,
                "arch": name,
                "D": dim,
                "heads": heads,
                "FFN": ffn_dim,
                "L": seq_len,
                "path": str(tf_path).replace("\\", "/"),
            })
            print(f"  [OK] {tf_path}")

            lin_name = f"{name}_linear_only_L{seq_len}"
            lin_path = args.out_dir / "linear_only" / f"{lin_name}.onnx"
            export_onnx_model(linear_only, dummy, lin_path, args.opset, args.check_onnx and onnx_available)
            manifest["linear_only_models"].append({
                "name": lin_name,
                "arch": name,
                "D": dim,
                "FFN": ffn_dim,
                "L": seq_len,
                "path": str(lin_path).replace("\\", "/"),
            })

    # 2. 导出 1x1 Conv2d 微基准模型 + 校准集
    print("\n=== [2/2] 导出 1x1 Conv2d 微基准模型与校准集 ===")
    widths = [128, 192] if args.quick else ([128, 192, 512, 768] if args.include_d768 else [128, 192, 512])
    # (tag, H, W, L_effective, note)
    spatial_shapes = (
        [
            ("L1_H1_W1", 1, 1, 1, "decode_unaligned"),
            ("L1_pad16_H1_W16", 1, 16, 16, "decode_16B_aligned"),
            ("L64_H1_W64", 1, 64, 64, "prefill_1d"),
            ("L64_H8_W8", 8, 8, 64, "prefill_2d_folded"),
        ]
        if args.quick
        else [
            ("L1_H1_W1", 1, 1, 1, "decode_unaligned"),
            ("L1_pad16_H1_W16", 1, 16, 16, "decode_16B_aligned"),
            ("L32_H1_W32", 1, 32, 32, "prefill_1d"),
            ("L64_H1_W64", 1, 64, 64, "prefill_1d"),
            ("L64_H8_W8", 8, 8, 64, "prefill_2d_folded"),
            ("L128_H8_W16", 8, 16, 128, "prefill_2d_folded"),
            ("L256_H16_W16", 16, 16, 256, "prefill_2d_folded"),
        ]
    )

    ffn_acts = ["none", "relu"]
    if args.include_gelu_conv:
        ffn_acts.append("gelu")

    seed_counter = 100
    for dim in widths:
        qkv_mod = Conv1x1QKVProbe(dim)
        ffn_mods = {act: Conv1x1FFNProbe(dim, dim * 4, act=act) for act in ffn_acts}

        for tag, h, w, l_eff, note in spatial_shapes:
            dummy = torch.randn(1, dim, h, w, dtype=torch.float32)

            # QKV 融合投影
            qkv_name = f"conv1x1_qkv_D{dim}_{tag}"
            qkv_path = args.out_dir / "conv1x1" / f"{qkv_name}.onnx"
            qkv_calib = args.out_dir / "calib" / qkv_name
            export_onnx_model(qkv_mod, dummy, qkv_path, args.opset, args.check_onnx and onnx_available)
            generate_calib_raw(qkv_calib, (1, dim, h, w), args.calib_samples, seed_counter)
            seed_counter += 1
            manifest["conv1x1_models"].append({
                "name": qkv_name,
                "kind": "qkv_proj",
                "act": "none",
                "D": dim,
                "H": h,
                "W": w,
                "L_eff": l_eff,
                "note": note,
                "path": str(qkv_path).replace("\\", "/"),
                "calib_dir": str(qkv_calib).replace("\\", "/"),
            })

            # FFN 双层 1x1 Conv2d
            for act in ffn_acts:
                ffn_name = f"conv1x1_ffn_{act}_D{dim}_{tag}"
                ffn_path = args.out_dir / "conv1x1" / f"{ffn_name}.onnx"
                ffn_calib = args.out_dir / "calib" / ffn_name
                export_onnx_model(ffn_mods[act], dummy, ffn_path, args.opset, args.check_onnx and onnx_available)
                generate_calib_raw(ffn_calib, (1, dim, h, w), args.calib_samples, seed_counter)
                seed_counter += 1
                manifest["conv1x1_models"].append({
                    "name": ffn_name,
                    "kind": "ffn_block",
                    "act": act,
                    "D": dim,
                    "H": h,
                    "W": w,
                    "L_eff": l_eff,
                    "note": note,
                    "path": str(ffn_path).replace("\\", "/"),
                    "calib_dir": str(ffn_calib).replace("\\", "/"),
                })
        print(f"  [OK] 已导出 D={dim} 全部 1x1 Conv2d 微基准模型与校准集")

    manifest_path = args.out_dir / "probe_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[完成] 共导出 Transformer={len(manifest['transformer_models'])}, "
          f"LinearOnly={len(manifest['linear_only_models'])}, "
          f"Conv1x1={len(manifest['conv1x1_models'])}；清单: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
