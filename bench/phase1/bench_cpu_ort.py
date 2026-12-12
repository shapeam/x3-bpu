#!/usr/bin/env python3
"""
Phase 1: 板端 ARM Cortex-A53 (或本地 PC) ONNX Runtime CPU 基线压测脚本
测量不同线程数 (如 1 核 / 4 核) 下各 ONNX 模型的 mean / p50 / p90 / p99 / min 延迟 (微秒 us)。
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort


def elem_dtype_from_ort(ort_type: str):
    if "float16" in ort_type:
        return np.float16
    if "int64" in ort_type:
        return np.int64
    if "int32" in ort_type:
        return np.int32
    if "int8" in ort_type:
        return np.int8
    return np.float32


def compute_stats(latencies_us: List[float]) -> Dict[str, float]:
    arr = np.array(latencies_us, dtype=np.float64)
    return {
        "mean_us": float(np.mean(arr)),
        "p50_us": float(np.percentile(arr, 50)),
        "p90_us": float(np.percentile(arr, 90)),
        "p99_us": float(np.percentile(arr, 99)),
        "min_us": float(np.min(arr)),
    }


def benchmark_model(onnx_path: Path, threads: int, warmup: int, iters: int) -> Dict[str, object]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    feed = {}
    shape_desc = []
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = elem_dtype_from_ort(inp.type)
        feed[inp.name] = rng.normal(0.0, 0.5, size=shape).astype(dtype)
        shape_desc.append(f"{inp.name}:{'x'.join(map(str, shape))}")

    output_names = [o.name for o in sess.get_outputs()]

    for _ in range(warmup):
        sess.run(output_names, feed)

    latencies_us: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(output_names, feed)
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1e6)

    stats = compute_stats(latencies_us)
    return {
        "model": onnx_path.stem,
        "threads": threads,
        "input_shape": ";".join(shape_desc),
        "warmup": warmup,
        "iters": iters,
        **{k: round(v, 3) for k, v in stats.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ONNX Runtime CPU 基线微基准")
    parser.add_argument("--models-dir", type=Path, required=True, help="包含 .onnx 文件的目录")
    parser.add_argument("--threads", type=str, default="1,4", help="逗号分隔的线程数列表，如 1,2,4")
    parser.add_argument("--warmup", type=int, default=10, help="预热次数")
    parser.add_argument("--iters", type=int, default=50, help="统计迭代次数")
    parser.add_argument("--csv", type=Path, default=Path("bench/results/phase1_cpu_ort.csv"), help="输出 CSV 路径")
    args = parser.parse_args()

    onnx_files = sorted(args.models_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"[错误] 在 {args.models_dir} 下未找到任何 .onnx 文件")
        return 1

    thread_list = [int(t.strip()) for t in args.threads.split(",") if t.strip()]
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    print(f"=== ONNX Runtime ({ort.__version__}) CPU 基线压测 | 共 {len(onnx_files)} 个模型 ===")
    for onnx_path in onnx_files:
        for th in thread_list:
            row = benchmark_model(onnx_path, th, args.warmup, args.iters)
            rows.append(row)
            print(
                f"  {row['model']:<36s} | th={th} | "
                f"mean={row['mean_us']:9.2f} us | p50={row['p50_us']:9.2f} us | min={row['min_us']:9.2f} us"
            )

    fieldnames = [
        "model", "threads", "input_shape", "warmup", "iters",
        "mean_us", "p50_us", "p90_us", "p99_us", "min_us",
    ]
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[完成] 结果已写入: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
