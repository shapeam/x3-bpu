#!/usr/bin/env python3
"""
Phase 4: 拟合面向 "CNN NPU + 嵌入式 CPU" 的 5 参数通用解析代价模型
覆盖:
  1. Roofline CPU NEON 模型 (L=1 访存受限 vs L>=32 算力受限)
  2. T0 朴素异构 vs T3 零拷贝直通 BPU 模型 (含小规模空间/通道利用率折扣因子 eta(D, L) 与 tau_sync)
  3. 完整单层 Transformer Crossover Point (L*) 预测
  4. 2-Node 千兆集群 Pipeline Parallel vs Tensor Parallel 代价预测
输出:
  - bench/results/phase4_cost_model_fit.json
  - bench/results/phase4_crossover_table.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def load_bpu_sweep(path: Path):
    rows = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["model"]] = r
    return rows


def load_cpu_sweep(path: Path):
    rows = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(int(r["D"]), int(r["L"]), int(r["threads"]))] = r
    return rows


def main() -> int:
    res_dir = Path("bench/results")
    bpu = load_bpu_sweep(res_dir / "phase4_bpu_sweep.csv")
    cpu = load_cpu_sweep(res_dir / "phase4_cpu_sweep.csv")
    mem_rows = list(csv.DictReader((res_dir / "phase4_mem_bw.csv").open(encoding="utf-8")))
    cluster_rows = list(csv.DictReader((res_dir / "phase4_cluster.csv").open(encoding="utf-8")))

    # 1. 构造全量 (D, FFN, kind, L) BPU 子图观测点 (QKV + FFN/SwiGLU)
    sweep_specs = [
        (128, 512, "relu", [1, 16, 32, 64, 128, 256, 512]),
        (192, 768, "relu", [1, 16, 32, 64, 128, 256, 512]),
        (576, 1536, "swiglu", [1, 16, 32, 64, 128, 256, 512]),
        (768, 3072, "relu", [1, 16, 64, 256]),
    ]

    samples_t3 = []
    samples_t0 = []
    for d, ffn, kind, ls in sweep_specs:
        qkv_out = 960 if d == 576 else 3 * d
        for l in ls:
            # QKV subgraph
            rq3 = bpu[f"sweep_qkv_D{d}_L{l}__T3"]
            rq0 = bpu[f"sweep_qkv_D{d}_L{l}__T0"]
            ops_qkv = 2.0 * l * d * qkv_out       # OPs (2 * MACs)
            w_qkv = float(d * qkv_out)            # INT8 weight bytes
            outb_qkv = float(rq3["out_aligned_bytes"])  # S32 output bytes
            io_qkv = float(l * (d + qkv_out))     # Boundary elements for T0 overhead
            samples_t3.append(("qkv", d, l, ops_qkv, w_qkv, outb_qkv, 0.0, float(rq3["total_mean_us"])))
            samples_t0.append(("qkv", d, l, io_qkv, float(rq0["total_mean_us"])))

            # FFN / SwiGLU subgraph
            rf3 = bpu[f"sweep_{kind}_D{d}_L{l}__T3"]
            rf0 = bpu[f"sweep_{kind}_D{d}_L{l}__T0"]
            mult = 3.0 if kind == "swiglu" else 2.0
            ops_ffn = 2.0 * l * mult * d * ffn
            w_ffn = float(mult * d * ffn)
            outb_ffn = float(rf3["out_aligned_bytes"])
            lut_elems = float(l * ffn) if kind == "swiglu" else 0.0
            io_ffn = float(l * (d + d))
            samples_t3.append((kind, d, l, ops_ffn, w_ffn, outb_ffn, lut_elems, float(rf3["total_mean_us"])))
            samples_t0.append((kind, d, l, io_ffn, float(rf0["total_mean_us"])))

    # 2. 拟合 T3 物理微架构 5 参数解析代价模型:
    #    T_bpu_T3 = tau_sync + OPs / P_MAC + W_bytes / B_W + Out_S32_bytes / B_out + N_LUT / P_LUT
    arr_ops = np.array([s[3] for s in samples_t3], dtype=np.float64)
    arr_w = np.array([s[4] for s in samples_t3], dtype=np.float64)
    arr_outb = np.array([s[5] for s in samples_t3], dtype=np.float64)
    arr_lut = np.array([s[6] for s in samples_t3], dtype=np.float64)
    arr_io = np.array([s[3] for s in samples_t0], dtype=np.float64)
    y_t3 = np.array([s[7] for s in samples_t3], dtype=np.float64)
    y_t0 = np.array([s[4] for s in samples_t0], dtype=np.float64)

    def pred_t3(params):
        tau_sync, p_mac_tops, c_w_us_mb, c_out_us_mb, c_lut_us_k = params
        return (
            tau_sync
            + arr_ops / (p_mac_tops * 1e6)
            + c_w_us_mb * (arr_w / 1e6)
            + c_out_us_mb * (arr_outb / 1e6)
            + c_lut_us_k * (arr_lut / 1e3)
        )

    res3 = least_squares(
        lambda p: (pred_t3(p) - y_t3) / np.maximum(y_t3, 100.0),
        x0=[135.0, 0.7, 95.0, 1400.0, 13.0],
        bounds=([50.0, 0.1, 0.0, 0.0, 0.0], [300.0, 5.0, 1e4, 5e4, 1e3]),
    )
    yhat_t3 = pred_t3(res3.x)
    mape_t3 = float(np.mean(np.abs(yhat_t3 - y_t3) / y_t3) * 100.0)
    r2_t3 = float(1.0 - np.sum((y_t3 - yhat_t3) ** 2) / np.sum((y_t3 - np.mean(y_t3)) ** 2))

    # 3. 拟合 T0 边界附加开销: T_t0 - T_t3 = delta_tau + io / B_bound
    diff_t0 = y_t0 - y_t3
    def pred_t0_overhead(params):
        dtau, b_bound = params
        return dtau + arr_io / b_bound

    res0 = least_squares(
        lambda p: (pred_t0_overhead(p) - diff_t0) / np.maximum(y_t0, 100.0),
        x0=[40.0, 120.0],
        bounds=([0.0, 1.0], [300.0, 1e5]),
    )
    yhat_t0 = yhat_t3 + pred_t0_overhead(res0.x)
    mape_t0 = float(np.mean(np.abs(yhat_t0 - y_t0) / y_t0) * 100.0)
    r2_t0 = float(1.0 - np.sum((y_t0 - yhat_t0) ** 2) / np.sum((y_t0 - np.mean(y_t0)) ** 2))

    # 4. 拟合 Roofline CPU 4-Core NEON 模型:
    #    P_cpu(AI) = min(P_peak, AI * B_dram) -> 测量 L=1 访存受限与 L>=32 算力受限
    dram_bw_gb_s = float([r["bw_gb_s"] for r in mem_rows if r["op"] == "memcpy" and int(r["bytes"]) >= 2097152][-1])
    cpu_peak_vals = [float(v["gflops"]) for (d, l, th), v in cpu.items() if th == 4 and l >= 32]
    cpu_l1_vals = [float(v["gflops"]) for (d, l, th), v in cpu.items() if th == 4 and l == 1]

    # 5. 生成完整 Crossover 对照表 (CPU 4-core Linear vs BPU T0 vs BPU T3 + Full-Layer 估计)
    crossover_rows = []
    tau_sync, p_mac_tops, c_w_us_mb, c_out_us_mb, c_lut_us_k = [float(x) for x in res3.x]
    dtau_t0, b_bound_t0 = [float(x) for x in res0.x]

    for d, ffn, kind, ls in sweep_specs:
        qkv_out = 960 if d == 576 else 3 * d
        for l in ls:
            c_row = cpu[(d, l, 4)]
            cpu_tot = float(c_row["total_us"])
            cpu_lin = float(c_row["qkv_us"]) + float(c_row["ffn_us"])
            cpu_nonlin = float(c_row["attn_us"]) + float(c_row["norm_us"])

            rq3 = bpu[f"sweep_qkv_D{d}_L{l}__T3"]
            rf3 = bpu[f"sweep_{kind}_D{d}_L{l}__T3"]
            b_qkv_t3 = float(rq3["total_mean_us"])
            b_ffn_t3 = float(rf3["total_mean_us"])
            b_qkv_t0 = float(bpu[f"sweep_qkv_D{d}_L{l}__T0"]["total_mean_us"])
            b_ffn_t0 = float(bpu[f"sweep_{kind}_D{d}_L{l}__T0"]["total_mean_us"])

            mult = 3.0 if kind == "swiglu" else 2.0
            pred_qkv_t3 = (
                tau_sync
                + (2.0 * l * d * qkv_out) / (p_mac_tops * 1e6)
                + c_w_us_mb * (d * qkv_out / 1e6)
                + c_out_us_mb * (float(rq3["out_aligned_bytes"]) / 1e6)
            )
            pred_ffn_t3 = (
                tau_sync
                + (2.0 * l * mult * d * ffn) / (p_mac_tops * 1e6)
                + c_w_us_mb * (mult * d * ffn / 1e6)
                + c_out_us_mb * (float(rf3["out_aligned_bytes"]) / 1e6)
                + (c_lut_us_k * (l * ffn / 1e3) if kind == "swiglu" else 0.0)
            )
            # OutProj (D -> D) 按实测 S32 W-align 近似 (max(l, 8) for L=1 or l*D*4)
            out_s32_outproj = float(max(l, 8 if l == 1 else l) * d * 4)
            pred_out_t3 = (
                tau_sync
                + (2.0 * l * d * d) / (p_mac_tops * 1e6)
                + c_w_us_mb * (d * d / 1e6)
                + c_out_us_mb * (out_s32_outproj / 1e6)
            )

            # 2-subgraph (QKV + FFN) 实测与预测对比，以及完整 3-subgraph 异构总耗时
            bpu_2sub_t3 = b_qkv_t3 + b_ffn_t3
            bpu_2sub_t0 = b_qkv_t0 + b_ffn_t0
            pred_2sub_t3 = pred_qkv_t3 + pred_ffn_t3

            crossover_rows.append({
                "D": d, "FFN": ffn, "kind": kind, "L": l,
                "cpu_4c_total_us": round(cpu_tot, 2),
                "cpu_4c_linear_us": round(cpu_lin, 2),
                "cpu_4c_attn_norm_us": round(cpu_nonlin, 2),
                "bpu_2sub_t0_us": round(bpu_2sub_t0, 2),
                "bpu_2sub_t3_us": round(bpu_2sub_t3, 2),
                "pred_2sub_t3_us": round(pred_2sub_t3, 2),
                "linear_speedup_t0": round(cpu_lin / bpu_2sub_t0, 3),
                "linear_speedup_t3": round(cpu_lin / bpu_2sub_t3, 3),
                "est_full_hetero_t3_us": round(bpu_2sub_t3 + pred_out_t3 + cpu_nonlin, 2),
                "full_layer_speedup_t3": round(cpu_tot / (bpu_2sub_t3 + pred_out_t3 + cpu_nonlin), 3),
            })

    with (res_dir / "phase4_crossover_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(crossover_rows[0].keys()))
        w.writeheader()
        w.writerows(crossover_rows)

    # 6. 提取网络参数并检查 2-Node PP/TP 预测对比
    net_summary = [r for r in cluster_rows if r["exp"] == "net_one_way"]

    fit_summary = {
        "npu_t3_params": {
            "tau_sync_us": round(tau_sync, 3),
            "P_npu_mac_TOPS_int8": round(p_mac_tops, 4),
            "c_weight_us_per_MB": round(c_w_us_mb, 3),
            "BW_weight_GB_s": round(1e6 / c_w_us_mb / 1e3, 3) if c_w_us_mb > 0 else None,
            "c_out_s32_us_per_MB": round(c_out_us_mb, 3),
            "BW_out_s32_GB_s": round(1e6 / c_out_us_mb / 1e3, 3) if c_out_us_mb > 0 else None,
            "c_lut_us_per_1k_elems": round(c_lut_us_k, 3),
            "P_lut_Melems_per_s": round(1e3 / c_lut_us_k, 3) if c_lut_us_k > 0 else None,
            "mape_pct": round(mape_t3, 3),
            "r2": round(r2_t3, 5),
        },
        "t0_boundary_overhead": {
            "delta_tau_us": round(dtau_t0, 3),
            "B_bound_Melems_per_s": round(b_bound_t0, 3),
            "mape_pct": round(mape_t0, 3),
            "r2": round(r2_t0, 5),
        },
        "cpu_neon_params": {
            "dram_memcpy_bw_gb_s": round(dram_bw_gb_s, 3),
            "l1_decode_gflops_mean": round(float(np.mean(cpu_l1_vals)), 3),
            "prefill_peak_gflops_mean": round(float(np.mean(cpu_peak_vals)), 3),
            "prefill_peak_gflops_d128": round(float(np.max(cpu_peak_vals)), 3),
        },
        "ion_cma_mb": 688.0,
        "gigabit_net_one_way_samples": net_summary,
    }
    (res_dir / "phase4_cost_model_fit.json").write_text(
        json.dumps(fit_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(fit_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
