#!/usr/bin/env python3
"""
Phase 4: Generate 5 publication-quality figures (vector PDF + 300 DPI PNG)
from verified hardware CSV/JSON logs in bench/results/.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#2B2B2B"
C_GRAY = "#8C8C8C"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.30,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def load_csv(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Figure 1: End-to-End Heterogeneous Runtime Breakdown (Phase 3)
# ---------------------------------------------------------------------------
def plot_fig1(res_dir: Path, out_dir: Path) -> None:
    rows = load_csv(res_dir / "phase3_e2e_bench.csv")

    def find_row(model, mode, scheme, seq_len, threads):
        for r in rows:
            if (
                r["model"] == model
                and r["mode"] == mode
                and r["scheme"] == scheme
                and int(r["seq_len"]) == seq_len
                and int(r["threads"]) == threads
            ):
                return r
        raise KeyError((model, mode, scheme, seq_len, threads))

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), constrained_layout=True)

    # Components (in ms): CPU Linear, BPU QKV, BPU Out, BPU FFN/MLP, CPU Attn, CPU Norm/Quant, ION Cache
    comp_defs = [
        ("cpu_linear_us", "CPU Linear (NEON FP32)", C_GRAY),
        ("bpu_qkv_us", "BPU QKV", C_BLUE),
        ("bpu_out_us", "BPU OutProj", C_SKY),
        ("bpu_mlp_us", "BPU FFN / SwiGLU", C_GREEN),
        ("cpu_attn_us", "CPU Attn (NEON)", C_ORANGE),
        ("cpu_norm_quant_us", "CPU Norm / Quant", C_YELLOW),
        ("ion_cache_us", "ION Cache Flush/Inv", C_PURPLE),
    ]

    panels = [
        (
            axes[0],
            "(a) BERT-Tiny 2L (Prefill, L=64)",
            [
                ("CPU 4c\nFP32", find_row("bert_tiny_2layer", "cpu_fp32", "smooth_a075", 64, 4)),
                ("T0\nNaive", find_row("bert_tiny_2layer", "t0_naive", "smooth_a075", 64, 4)),
                ("T3\nFused", find_row("bert_tiny_2layer", "t3_fused", "smooth_a075", 64, 4)),
            ],
            18.5,
            ["1.00×", "2.51×", "4.62×"],
            None,
        ),
        (
            axes[1],
            "(b) SmolLM2-135M L0 (Decode, L=1)",
            [
                ("CPU 4c\nFP32", find_row("smollm2_L0", "cpu_fp32", "smooth_a05", 1, 4)),
                ("T0\nNaive", find_row("smollm2_L0", "t0_naive", "smooth_a05", 1, 4)),
                ("T3\nFused", find_row("smollm2_L0", "t3_fused", "smooth_a05", 1, 4)),
            ],
            10.2,
            ["1.00×", "7.00×", "8.27×"],
            None,
        ),
        (
            axes[2],
            "(c) SmolLM2-135M L0 (Prefill, L=64)",
            [
                ("T0\nNaive", find_row("smollm2_L0", "t0_naive", "smooth_a05", 64, 4)),
                ("T3\nFused", find_row("smollm2_L0", "t3_fused", "smooth_a05", 64, 4)),
            ],
            11.8,
            ["12.28×", "21.14×"],
            "4-Core CPU FP32 Baseline:\n115.42 ms (T3 = 21.14× faster)",
        ),
    ]

    legend_handles = {}
    for ax, title, items, ymax, speedups, note in panels:
        x = np.arange(len(items))
        width = 0.54
        bottoms = np.zeros(len(items))
        for col, label, color in comp_defs:
            vals = np.array([float(it[1][col]) / 1000.0 for it in items])
            if np.all(vals < 1e-4):
                continue
            bars = ax.bar(x, vals, width, bottom=bottoms, color=color, edgecolor="white", linewidth=0.5, label=label)
            if label not in legend_handles:
                legend_handles[label] = bars
            bottoms += vals

        for idx, (_, row) in enumerate(items):
            tot_ms = float(row["total_mean_us"]) / 1000.0
            ax.text(
                x[idx],
                max(tot_ms, bottoms[idx]) + ymax * 0.02,
                f"{tot_ms:.2f} ms\n({speedups[idx]})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if idx == len(items) - 1 else "normal",
                color=C_DARK,
            )

        if note:
            ax.text(
                0.97, 0.94, note, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, fontweight="bold", color=C_ORANGE,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5EE", edgecolor=C_ORANGE, linewidth=0.8),
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([it[0] for it in items])
        ax.set_ylabel("Latency (ms)" if ax is axes[0] else "")
        ax.set_ylim(0, ymax)

    # Maintain stable legend order
    ordered_labels = [lbl for _, lbl, _ in comp_defs if lbl in legend_handles]
    fig.legend(
        [legend_handles[l] for l in ordered_labels],
        ordered_labels,
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    save_fig(fig, out_dir, "fig1_e2e_breakdown")


# ---------------------------------------------------------------------------
# Figure 2: Roofline / Crossover Curves & 5-Parameter Cost Model (Phase 4)
# ---------------------------------------------------------------------------
def plot_fig2(res_dir: Path, out_dir: Path) -> None:
    rows = load_csv(res_dir / "phase4_crossover_table.csv")
    by_d = {}
    for r in rows:
        by_d.setdefault(int(r["D"]), []).append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)

    # Panel (a): 2-Subgraph (QKV+FFN) log-log latency vs L for D=128 and D=576
    for d, col, label_tag in [(128, C_BLUE, "D=128 (BERT-Tiny)"), (576, C_ORANGE, "D=576 (SmolLM2)")]:
        sub = sorted(by_d[d], key=lambda x: int(x["L"]))
        ls = [int(r["L"]) for r in sub]
        cpu_lin = [float(r["cpu_4c_linear_us"]) for r in sub]
        bpu_t0 = [float(r["bpu_2sub_t0_us"]) for r in sub]
        bpu_t3 = [float(r["bpu_2sub_t3_us"]) for r in sub]
        pred_t3 = [float(r["pred_2sub_t3_us"]) for r in sub]

        ax1.plot(ls, cpu_lin, "-o", color=col, alpha=0.45, linewidth=1.6, markersize=4.5, label=f"{label_tag} CPU 4c Linear")
        ax1.plot(ls, bpu_t0, ":s", color=col, alpha=0.72, linewidth=1.4, markersize=4.2, label=f"{label_tag} BPU T0")
        ax1.plot(ls, bpu_t3, "-D", color=col, linewidth=2.0, markersize=5.0, label=f"{label_tag} BPU T3 Measured")
        ax1.plot(ls, pred_t3, "--", color=C_DARK, alpha=0.80, linewidth=1.3, label=f"{label_tag} Analytical Fit" if d == 576 else None)

    ax1.annotate(
        "D=128, L=1 near break-even\n(408 us CPU vs 329 us T3)",
        xy=(1, 329.11),
        xytext=(2.1, 165),
        fontsize=7.4,
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylim(105, 1.8e6)
    ax1.set_xticks([1, 16, 32, 64, 128, 256, 512])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlabel("Sequence Length L")
    ax1.set_ylabel("2-Subgraph (QKV + FFN) Latency (us)")
    ax1.set_title("(a) Linear Operator Latency & Analytical Model (R²=0.954)")
    ax1.legend(loc="upper left", fontsize=6.8, ncol=1, frameon=True, framealpha=0.88)

    # Panel (b): Full-Layer End-to-End Heterogeneous Speedup vs L
    d_styles = [
        (128, C_BLUE, "-o", "D=128, FFN=512 (ReLU)"),
        (192, C_SKY, "-s", "D=192, FFN=768 (ReLU)"),
        (576, C_ORANGE, "-^", "D=576, FFN=1536 (SwiGLU)"),
        (768, C_GREEN, "-D", "D=768, FFN=3072 (ReLU)"),
    ]
    for d, col, fmt, lbl in d_styles:
        sub = sorted(by_d[d], key=lambda x: int(x["L"]))
        ls = [int(r["L"]) for r in sub]
        sp = [float(r["full_layer_speedup_t3"]) for r in sub]
        ax2.plot(ls, sp, fmt, color=col, linewidth=2.0, markersize=5.2, label=lbl)

    ax2.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.1, label="1.0× Break-Even")
    ax2.axvspan(24, 80, color=C_GREEN, alpha=0.08)
    ax2.text(44, 11.2, "Optimal Prefill\nSweet Spot\n(L=32..64)", ha="center", va="center", fontsize=7.5, color=C_GREEN, fontweight="bold")
    ax2.annotate(
        "CPU wins at D=128, L=1\n(0.87×, 3× sync = 406 us)",
        xy=(1, 0.868),
        xytext=(1.4, 5.2),
        fontsize=7.4,
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    ax2.annotate(
        "O(L²) CPU Attention ceiling\npulls L=256..512 speedup down",
        xy=(256, 10.1),
        xytext=(90, 17.5),
        fontsize=7.4,
        color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
    )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 16, 32, 64, 128, 256, 512])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_ylim(0, 23.0)
    ax2.set_xlabel("Sequence Length L")
    ax2.set_ylabel("Full-Layer Speedup (CPU 4c / Hetero T3)")
    ax2.set_title("(b) End-to-End Crossover & Amdahl Attention Ceiling")
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.88)

    save_fig(fig, out_dir, "fig2_crossover_curves")


# ---------------------------------------------------------------------------
# Figure 3: Compiler Boundary Elimination (T0->T3), Alignment, Dual-Core BPU
# ---------------------------------------------------------------------------
def plot_fig3(res_dir: Path, out_dir: Path) -> None:
    p1 = {r["model"]: r for r in load_csv(res_dir / "phase1_bpu_cpp.csv")}
    p15 = {r["model"]: r for r in load_csv(res_dir / "phase15_bpu_ablation.csv")}
    dual = load_csv(res_dir / "phase4_dual_core_bpu.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), constrained_layout=True)

    # Panel (a): Staged T0 -> T1 -> T2 -> T3 latency ablation (ms) on 4 workloads
    cases = [
        ("conv1x1_qkv_D512_L256_H16_W16", "QKV\nD512 L256"),
        ("conv1x1_ffn_relu_D512_L256_H16_W16", "FFN\nD512 L256"),
        ("conv1x1_qkv_D192_L256_H16_W16", "QKV\nD192 L256"),
        ("conv1x1_qkv_D512_L64_H1_W64", "QKV\nD512 L64"),
    ]
    x = np.arange(len(cases))
    t3_core, quant_cut, deq_cut, trans_cut = [], [], [], []
    for base, _ in cases:
        v0 = float(p1[base]["total_mean_us"]) / 1000.0
        v1 = float(p15[f"{base}__T1_nhwc_f32"]["total_mean_us"]) / 1000.0
        v2 = float(p15[f"{base}__T2_no_deq"]["total_mean_us"]) / 1000.0
        v3 = float(p15[f"{base}__T3_pure_int8"]["total_mean_us"]) / 1000.0
        t3_core.append(v3)
        quant_cut.append(max(0.0, v2 - v3))
        deq_cut.append(max(0.0, v1 - v2))
        trans_cut.append(max(0.0, v0 - v1))

    b0 = np.array(t3_core)
    b1 = np.array(quant_cut)
    b2 = np.array(deq_cut)
    b3 = np.array(trans_cut)
    ax1.bar(x, b0, 0.56, color=C_BLUE, label="T3 Pure INT8 BPU + ION")
    ax1.bar(x, b1, 0.56, bottom=b0, color=C_GREEN, label="Eliminated CPU Quantize (T2→T3)")
    ax1.bar(x, b2, 0.56, bottom=b0 + b1, color=C_YELLOW, label="Eliminated CPU Dequantize (T1→T2)")
    ax1.bar(x, b3, 0.56, bottom=b0 + b1 + b2, color=C_ORANGE, label="Eliminated NCHW↔NHWC Transpose (T0→T1)")

    totals = b0 + b1 + b2 + b3
    for i in range(len(cases)):
        ax1.text(
            x[i], totals[i] + 0.14,
            f"T0: {totals[i]:.2f} ms\nT3: {b0[i]:.2f} ms ({totals[i]/b0[i]:.2f}×)",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_DARK,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cases])
    ax1.set_ylabel("Subgraph Latency (ms)")
    ax1.set_ylim(0, 7.6)
    ax1.set_title("(a) T0 → T3 Compiler Boundary Node Elimination")
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.90)

    # Panel (b): Left = T3 Alignment Padding Penalty; Right = Dual-Core BPU Scaling
    # Normalize to baseline in each pair to clearly display hardware behaviors, or plot microseconds on dual-panel?
    # Plotting normalized throughput/latency factor on clean bars with exact us/ms annotations!
    labels_b = [
        "L=64 D=512\n1×64 vs 8×8\n(W→16 pad)",
        "L=1 D=512\n1×1 vs pad16\n(16× waste)",
        "SwiGLU L=64\n1-Core vs\n2-Core Concurrent",
        "SwiGLU L=256\n1-Core vs\n2-Core Concurrent",
    ]
    d64_1 = float(p15["conv1x1_qkv_D512_L64_H1_W64__T3_pure_int8"]["total_mean_us"])
    d64_8 = float(p15["conv1x1_qkv_D512_L64_H8_W8__T3_pure_int8"]["total_mean_us"])
    d1_1 = float(p15["conv1x1_ffn_relu_D512_L1_H1_W1__T3_pure_int8"]["total_mean_us"])
    d1_p16 = float(p15["conv1x1_ffn_relu_D512_L1_pad16_H1_W16__T3_pure_int8"]["total_mean_us"])
    s64_1c = float([r for r in dual if r["model"] == "swiglu_D576_L64" and r["mode"] == "single_core0"][0]["per_req_us"])
    s64_2c = float([r for r in dual if r["model"] == "swiglu_D576_L64" and r["mode"] == "dual_core0_1"][0]["per_req_us"])
    s256_1c = float([r for r in dual if r["model"] == "swiglu_D576_L256" and r["mode"] == "single_core0"][0]["per_req_us"])
    s256_2c = float([r for r in dual if r["model"] == "swiglu_D576_L256" and r["mode"] == "dual_core0_1"][0]["per_req_us"])

    base_vals = [d64_1, d1_1, s64_1c, s256_1c]
    comp_vals = [d64_8, d1_p16, s64_2c, s256_2c]
    # Compare relative latency (comp / base) and throughput speedup on dual-core
    ratios = [c / b for b, c in zip(base_vals, comp_vals)]

    xb = np.arange(len(labels_b))
    w = 0.34
    bars_ref = ax2.bar(xb - w / 2, [1.0] * 4, w, color=C_BLUE, label="Reference Shape / 1-Core BPU")
    bar_colors = [C_ORANGE, C_ORANGE, C_GREEN, C_GREEN]
    bars_cmp = ax2.bar(xb + w / 2, ratios, w, color=bar_colors, label="Alternative Shape / 2-Core Concurrent")

    ref_txt = [f"{d64_1:.0f}us", f"{d1_1:.0f}us", f"{s64_1c/1000:.2f}ms", f"{s256_1c/1000:.2f}ms"]
    cmp_txt = [
        f"{d64_8:.0f}us\n(+{(d64_8/d64_1-1)*100:.1f}%)",
        f"{d1_p16:.0f}us\n(+{(d1_p16/d1_1-1)*100:.1f}%)",
        f"{s64_2c/1000:.2f}ms\n(1.82×)",
        f"{s256_2c/1000:.2f}ms\n(1.81×)",
    ]
    for i in range(4):
        ax2.text(xb[i] - w / 2, 1.02, ref_txt[i], ha="center", va="bottom", fontsize=7.0, color=C_DARK)
        ax2.text(xb[i] + w / 2 + 0.03, ratios[i] + 0.02, cmp_txt[i], ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=bar_colors[i])

    ax2.axvline(1.5, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax2.axhline(1.0, color=C_DARK, linestyle="--", linewidth=0.8, alpha=0.6)
    ax2.text(0.5, 1.42, "Layout Alignment Impact", ha="center", fontsize=7.6, color=C_ORANGE, fontweight="bold")
    ax2.text(2.5, 1.42, "Dual-Core BPU Parallelism", ha="center", fontsize=7.6, color=C_GREEN, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.5)
    ax2.set_ylabel("Relative Latency Ratio vs Reference (↓ Better)")
    ax2.set_ylim(0, 1.78)
    ax2.set_title("(b) BPU Padding Alignment & Dual-Core Concurrency")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)

    save_fig(fig, out_dir, "fig3_boundary_ablation")


# ---------------------------------------------------------------------------
# Figure 4: Activation Outliers & SmoothQuant Fidelity (Phase 2)
# ---------------------------------------------------------------------------
def plot_fig4(res_dir: Path, out_dir: Path) -> None:
    outliers = json.loads((res_dir / "phase2_outlier_stats.json").read_text(encoding="utf-8"))
    fid = load_csv(res_dir / "phase2_quant_fidelity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), constrained_layout=True)

    # Panel (a): Peak-to-Median Activation Channel Ratios
    pick = [
        ("bert_tiny.L0_qkv_in", "BERT L0 QKV"),
        ("bert_tiny.L0_out_in", "BERT L0 Out"),
        ("bert_tiny.L0_down_in", "BERT L0 FFN_dn"),
        ("bert_tiny.L1_down_in", "BERT L1 FFN_dn"),
        ("smollm2.L0_out_in", "Smol L0 Out"),
        ("smollm2.L0_down_in", "Smol L0 Down"),
        ("smollm2.L0_qkv_in", "Smol L0 QKV"),
        ("smollm2.L15_qkv_in", "Smol L15 QKV"),
    ]
    out_map = {d["name"]: d for d in outliers}
    y = np.arange(len(pick))
    ratios = [float(out_map[k]["peak_to_median_ratio"]) for k, _ in pick]
    cols = [C_BLUE if k.startswith("bert") else C_ORANGE for k, _ in pick]
    bars = ax1.barh(y, ratios, color=cols, height=0.62, edgecolor="white")
    for idx, val in enumerate(ratios):
        ax1.text(val + 0.35, y[idx], f"{val:.1f}×", va="center", ha="left", fontsize=7.6, fontweight="bold" if val > 10 else "normal", color=C_DARK)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in pick])
    ax1.invert_yaxis()
    ax1.set_xlabel("Activation Outlier Ratio (Max |X| / Median Channel Max)")
    ax1.set_xlim(0, 24.5)
    ax1.set_title("(a) Per-Channel Activation Outlier Severity")

    # Panel (b): Quantization Fidelity across PTQ vs SmoothQuant (BERT Top-1 & SmolLM2 L0/L15 MAE)
    schemes = ["ptq_int8", "ptq_per_ch_max", "smooth_a05", "smooth_a075"]
    scheme_lbls = ["PTQ\nPer-Tensor", "PTQ\nPer-Ch Max", "SmoothQuant\nα=0.50", "SmoothQuant\nα=0.75"]

    def get_f(model, layer, sc):
        for r in fid:
            if r["model"] == model and r["layer"] == layer and r["scheme"] == sc:
                return r
        raise KeyError((model, layer, sc))

    smol0_mae = [float(get_f("smollm2_135m", "L0_L64", s)["mae"]) for s in schemes]
    smol15_mae = [float(get_f("smollm2_135m", "L15_L64", s)["mae"]) for s in schemes]
    bert_top1 = [float(get_f("bert_tiny", "full_2layers", s)["top1_match"]) * 100.0 for s in schemes]

    xb = np.arange(len(schemes))
    w = 0.34
    b_l0 = ax2.bar(xb - w / 2, smol0_mae, w, color=C_SKY, label="SmolLM2 L0 MAE (↓)")
    b_l15 = ax2.bar(xb + w / 2, smol15_mae, w, color=C_ORANGE, label="SmolLM2 L15 MAE (↓)")
    for i in range(len(schemes)):
        ax2.text(xb[i] - w / 2, smol0_mae[i] + 0.003, f"{smol0_mae[i]:.3f}", ha="center", va="bottom", fontsize=7.0, color=C_DARK)
        ax2.text(xb[i] + w / 2, smol15_mae[i] + 0.003, f"{smol15_mae[i]:.3f}", ha="center", va="bottom", fontsize=7.0, color=C_DARK)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    line_t1 = ax2_r.plot(xb, bert_top1, "-o", color=C_GREEN, linewidth=2.2, markersize=6.5, label="BERT-Tiny [MASK] Top-1 % (↑)")
    for i, v in enumerate(bert_top1):
        ax2_r.text(
            xb[i], v - 2.2 if v > 95 else v - 2.6, f"{v:.1f}%",
            ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=C_GREEN, alpha=0.92, lw=0.7),
        )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(scheme_lbls, fontsize=7.8)
    ax2.set_ylabel("SmolLM2-135M Quantization MAE (Lower Better)")
    ax2.set_ylim(0, 0.16)
    ax2_r.set_ylabel("BERT-Tiny 2L Top-1 Match (%)", color=C_GREEN)
    ax2_r.set_ylim(75, 108)

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", fontsize=7.0, frameon=True, framealpha=0.90)
    ax2.set_title("(b) End-to-End Accuracy Recovery via SmoothQuant")

    save_fig(fig, out_dir, "fig4_smoothquant_fidelity")


# ---------------------------------------------------------------------------
# Figure 5: 2-Node Gigabit Cluster Scaling (PP-2 vs TP-2)
# ---------------------------------------------------------------------------
def plot_fig5(res_dir: Path, out_dir: Path) -> None:
    cl = load_csv(res_dir / "phase4_cluster.csv")

    def find_c(exp, L, mode):
        for r in cl:
            if r["exp"] == exp and int(r["seq_len"]) == L and r["comp_mode"] == mode:
                return r
        raise KeyError((exp, L, mode))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), constrained_layout=True)

    seq_lens = [1, 64, 256]
    x = np.arange(len(seq_lens))
    w = 0.23

    # Panel (a): PP-2 Throughput Speedup vs 1-Node Baseline
    s_1n = [1.0] * 3
    s_pp_single = [float(find_c("pp2_single", L, "int8")["speedup_vs_1node"]) for L in seq_lens]
    s_pp_pipe = [float(find_c("pp2_pipelined_mb4", L, "fp16")["speedup_vs_1node"]) for L in seq_lens]

    ax1.bar(x - w, s_1n, w, color=C_GRAY, label="1-Node 30L Baseline (1.00×)")
    ax1.bar(x, s_pp_single, w, color=C_SKY, label="PP-2 Single-Req (INT8 Wire)")
    bars_p = ax1.bar(x + w, s_pp_pipe, w, color=C_GREEN, label="PP-2 Pipelined MB=4 (FP16)")

    for i, L in enumerate(seq_lens):
        rps_1 = float(find_c("single_node_30L", L, "none")["throughput_req_s"])
        rps_p = float(find_c("pp2_pipelined_mb4", L, "fp16")["throughput_req_s"])
        ax1.text(x[i] - w, 1.03, f"{rps_1:.2f}\nreq/s", ha="center", va="bottom", fontsize=6.9, color=C_DARK)
        ax1.text(x[i], s_pp_single[i] + 0.03, f"{s_pp_single[i]:.2f}×", ha="center", va="bottom", fontsize=7.0, color=C_DARK)
        ax1.text(x[i] + w, s_pp_pipe[i] + 0.03, f"{s_pp_pipe[i]:.2f}×\n({rps_p:.2f}/s)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_GREEN)

    ax1.axhline(1.60, color=C_DARK, linestyle="--", linewidth=1.1, label="Theoretical MB=4 Ceiling (1.60×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L = {L}\n({'Decode' if L == 1 else 'Prefill'})" for L in seq_lens])
    ax1.set_ylabel("Throughput Speedup vs 1-Node")
    ax1.set_ylim(0, 2.22)
    ax1.set_title("(a) 2-Node Pipeline Parallel Throughput (SmolLM2 30L)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, framealpha=0.94)

    # Panel (b): TP-2 Normalized Execution Time Breakdown (Compute vs AllReduce Comm) vs 1-Node=1.0
    groups = [1, 64, 256]
    modes = ["fp32", "fp16", "int8"]
    mode_lbls = {"fp32": "FP32", "fp16": "FP16", "int8": "INT8"}
    offsets = [-0.25, 0.0, 0.25]
    bw = 0.22

    xg = np.arange(len(groups))
    comp_leg_added = False
    comm_colors = {"fp32": C_ORANGE, "fp16": C_YELLOW, "int8": C_GREEN}
    for m_idx, cm in enumerate(modes):
        comp_norm, comm_norm, tot_speedups = [], [], []
        for L in groups:
            base_us = float(find_c("single_node_30L", L, "none")["total_us"])
            row = find_c("tp2_30L", L, cm)
            c_n = float(row["compute_us"]) / base_us
            w_n = float(row["comm_us"]) / base_us
            comp_norm.append(c_n)
            comm_norm.append(w_n)
            tot_speedups.append(float(row["speedup_vs_1node"]))

        pos = xg + offsets[m_idx]
        ax2.bar(pos, comp_norm, bw, color=C_BLUE, alpha=0.85, edgecolor="white", label="TP-2 Compute Time" if not comp_leg_added else None)
        comp_leg_added = True
        ax2.bar(pos, comm_norm, bw, bottom=comp_norm, color=comm_colors[cm], edgecolor="white", label=f"TP-2 Comm ({mode_lbls[cm]} Wire)")

        for i in range(len(groups)):
            tot_h = comp_norm[i] + comm_norm[i]
            sp = tot_speedups[i]
            ax2.text(
                pos[i], tot_h + 0.025,
                f"{mode_lbls[cm]}\n{sp:.2f}×",
                ha="center", va="bottom", fontsize=6.7,
                fontweight="bold" if sp > 1.0 else "normal",
                color=C_GREEN if sp > 1.05 else C_DARK,
            )

    ax2.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.2, label="1-Node Baseline (1.00)")
    ax2.annotate(
        "Gigabit TP-2 Crossover at L=256:\nFP32 1.01× → FP16 1.23× → INT8 1.31×",
        xy=(2.25, 0.76),
        xytext=(1.02, 1.56),
        fontsize=7.1,
        fontweight="bold",
        color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FFF8", edgecolor=C_GREEN, linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    )
    ax2.set_xticks(xg)
    ax2.set_xticklabels([f"L = {L}\n(1N = {float(find_c('single_node_30L', L, 'none')['total_us'])/1000:.1f} ms)" for L in groups])
    ax2.set_ylabel("Normalized Latency vs 1-Node (↓ Faster)")
    ax2.set_ylim(0, 2.28)
    ax2.set_title("(b) 2-Node Tensor Parallel Compute vs Wire Compression")
    ax2.legend(loc="upper center", fontsize=6.7, ncol=2, frameon=True, framealpha=0.94)

    save_fig(fig, out_dir, "fig5_cluster_scaling")


def main() -> int:
    setup_style()
    res_dir = Path("bench/results")
    out_dir = Path("paper/figures")
    plot_fig1(res_dir, out_dir)
    plot_fig2(res_dir, out_dir)
    plot_fig3(res_dir, out_dir)
    plot_fig4(res_dir, out_dir)
    plot_fig5(res_dir, out_dir)
    print("Generated all 5 figures (PDF + PNG) under", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
