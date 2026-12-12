#!/usr/bin/env python3
"""
Phase 4: 导出全序列长度拐点矩阵 (L in {1, 16, 32, 64, 128, 256, 512}) 与 SmolLM2 TP-2 切分模型
用于拟合解析代价模型与 2-Node 分布式协同实验。
"""

import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1x1QKV(nn.Module):
    def __init__(self, in_d: int, out_d: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_d, out_d, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Conv1x1FFNReLU(nn.Module):
    def __init__(self, in_d: int, ffn_d: int, out_d: int) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(in_d, ffn_d, kernel_size=1, bias=False)
        self.fc2 = nn.Conv2d(ffn_d, out_d, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class Conv1x1SwiGLU(nn.Module):
    def __init__(self, in_d: int, ffn_d: int, out_d: int) -> None:
        super().__init__()
        self.gate = nn.Conv2d(in_d, ffn_d, kernel_size=1, bias=False)
        self.up = nn.Conv2d(in_d, ffn_d, kernel_size=1, bias=False)
        self.down = nn.Conv2d(ffn_d, out_d, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def export_one(mod: nn.Module, in_c: int, seq_len: int, onnx_path: Path, calib_dir: Path, seed: int) -> None:
    mod.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    for old in calib_dir.glob("*"):
        old.unlink()

    dummy = torch.randn(1, in_c, 1, seq_len, dtype=torch.float32)
    kwargs = {
        "opset_version": 11,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(mod, dummy, str(onnx_path), **kwargs)

    rng = np.random.default_rng(seed)
    for i in range(6):
        arr = rng.normal(0.0, 0.5, size=(1, in_c, 1, seq_len)).astype(np.float32)
        arr.tofile(calib_dir / f"sample_{i:03d}.bin")


def main() -> int:
    torch.manual_seed(42)
    out_root = Path("models/phase4")
    entries: List[Dict[str, object]] = []
    seed = 500

    # 1. 全序列长度拐点矩阵: D in {128, 192, 576} x L in {1, 16, 32, 64, 128, 256, 512}
    #    以及 D=768 (Base 宽度) x L in {1, 16, 64, 256}
    sweep_specs = [
        (128, 512, "relu", [1, 16, 32, 64, 128, 256, 512]),
        (192, 768, "relu", [1, 16, 32, 64, 128, 256, 512]),
        (576, 1536, "swiglu", [1, 16, 32, 64, 128, 256, 512]),
        (768, 3072, "relu", [1, 16, 64, 256]),
    ]

    for d, ffn, kind, seq_list in sweep_specs:
        qkv_out = 960 if d == 576 else 3 * d
        qkv_mod = Conv1x1QKV(d, qkv_out)
        ffn_mod = Conv1x1SwiGLU(d, ffn, d) if kind == "swiglu" else Conv1x1FFNReLU(d, ffn, d)

        for l in seq_list:
            qname = f"sweep_qkv_D{d}_L{l}"
            fname = f"sweep_{kind}_D{d}_L{l}"
            for name, mod in [(qname, qkv_mod), (fname, ffn_mod)]:
                op = out_root / "onnx" / f"{name}.onnx"
                cd = out_root / "calib" / name
                export_one(mod, d, l, op, cd, seed)
                seed += 1
                entries.append({
                    "name": name, "group": "sweep", "D": d, "FFN": ffn, "L": l,
                    "onnx_path": str(op).replace("\\", "/"), "calib_dir": str(cd).replace("\\", "/"),
                })
        print(f"  [OK] 导出 D={d} ({kind}) 全序列扫描")

    # 2. SmolLM2 TP-2 半宽子图 (D=576): 50% QKV/Out/SwiGLU 切分, 用于双机 Tensor Parallel 真机测试
    #    QKV_half: 576 -> 480, Out_half: 288 -> 576, SwiGLU_half: 576 -> 768 -> 576
    tp_specs = [
        ("smol_tp2_qkv", 576, Conv1x1QKV(576, 480)),
        ("smol_tp2_out", 288, Conv1x1QKV(288, 576)),
        ("smol_tp2_mlp", 576, Conv1x1SwiGLU(576, 768, 576)),
        ("smol_full_out", 576, Conv1x1QKV(576, 576)),
    ]
    for l in [1, 64, 256]:
        for prefix, in_c, mod in tp_specs:
            name = f"{prefix}_L{l}"
            op = out_root / "onnx" / f"{name}.onnx"
            cd = out_root / "calib" / name
            export_one(mod, in_c, l, op, cd, seed)
            seed += 1
            entries.append({
                "name": name, "group": "tp2", "D": in_c, "FFN": 768, "L": l,
                "onnx_path": str(op).replace("\\", "/"), "calib_dir": str(cd).replace("\\", "/"),
            })
    print("  [OK] 导出 SmolLM2 TP-2 半宽子图 (L=1, 64, 256)")

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")
    print(f"[完成] Phase 4 共导出 {len(entries)} 个模型")
    return 0


if __name__ == "__main__":
    sys.exit(main())
