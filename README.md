# x3-bpu: Heterogeneous Transformer Inference on CNN-Only Edge NPUs

[![Platform](https://img.shields.io/badge/Hardware-Horizon%20RDK%20X3%20(Bernoulli%202.0)-blue)](#hardware-and-toolchain)
[![Runtime](https://img.shields.io/badge/Runtime-C%2B%2B17%20%2B%20ION%20Zero--Copy%20%2B%20ARM64%20NEON-green)](#repository-layout)
[![Paper](https://img.shields.io/badge/Paper-PDF%20%2B%20LaTeX%20%2B%205%20Figures-orange)](./paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Artifact repository for the paper **"Heterogeneous Transformer Inference on CNN-Only Edge NPUs: Boundary Elimination, Performance Modeling, and Gigabit Cluster Evaluation"** ([paper/main.pdf](./paper/main.pdf), [paper/main.tex](./paper/main.tex), [paper/refs.bib](./paper/refs.bib), [paper/figures/](./paper/figures/)).

We evaluate heterogeneous Transformer execution across two **4 GB Horizon RDK X3** boards (quad-core ARM Cortex-A53 @ 1.5 GHz and dual-core Bernoulli 2.0 BPU @ 1.0 GHz, 5 TOPS INT8, 688 MB ION CMA) linked over Gigabit Ethernet (`eth0`, 888 Mbps TCP, 0.080 ms RTT). Without custom kernel modules or firmware changes, we lower static linear projections (`QKV`, `OutProj`, `FFN`/`SwiGLU`) to `1x1 Conv2d` on the BPU while running `LayerNorm`/`RMSNorm`, `RoPE`, causal `GQA/MHA` attention, and FP32 residual accumulation via fused ARM64 NEON kernels over cached zero-copy ION buffers.

---

## Summary of Empirical Findings

| Phase | Key Findings & Measured Numbers | Artifact Data |
| :--- | :--- | :--- |
| **Phase 1 & 1.5**<br>Compiler Boundary Stripping (`T0 -> T3`) | Standard vendor `NCHW FP32` binaries (`T0`) silently wrap BPU subgraphs with serial host-CPU `Transpose + Quantize + Dequantize` operators consuming up to **73.9%** of latency. Stripping them via `hb_model_modifier` (`T3`, direct `NHWC S8` in / `NCHW S32` out) speeds up `conv1x1_qkv (D=512, L=256)` by **3.83x** (`6296.5 us -> 1643.7 us`). At `L=64`, `[1x8x8]` triggers `W_aligned=16` padding (2x ION footprint vs. `[1x1x64]`); at `L=1`, `pad16` adds `+23.1%` latency on `ffn_relu` (`374.4 -> 460.7 us`). | [phase1_bpu_cpp.csv](./bench/results/phase1_bpu_cpp.csv)<br>[phase1_cpu_ort.csv](./bench/results/phase1_cpu_ort.csv)<br>[phase1_cpu_linear_ort.csv](./bench/results/phase1_cpu_linear_ort.csv)<br>[phase15_bpu_ablation.csv](./bench/results/phase15_bpu_ablation.csv)<br>[phase15_core0_verify.csv](./bench/results/phase15_core0_verify.csv) |
| **Phase 2**<br>Offline SmoothQuant on Real Models | `SmolLM2-135M` exhibits activation outliers up to **21.02x** (`L0_qkv_in`) and **19.12x** (`L15_qkv_in`) vs. **6.29x** max in `BERT-Tiny`. Bernoulli 2.0 lowers gated `SwiGLU` in a single BPU subgraph (`HzSQuantizedConv -> HzLut -> HzSElementwiseMul -> HzSQuantizedConv`). Folding SmoothQuant scales offline into CPU normalization weights removes all runtime NPU overhead: `BERT-Tiny` `[MASK]` Top-1 recovers from `87.5%` to **100.0%** (`26.62 dB` SQNR); `SmolLM2` `L=64` MAE drops by up to **36.2%** (`0.1029 -> 0.0656`), while `L=1` decode prefers conservative `alpha=0.50` (`23.61 dB`) over `alpha=0.75` (`13.39 dB`). | [phase2_outlier_stats.json](./bench/results/phase2_outlier_stats.json)<br>[phase2_quant_fidelity.csv](./bench/results/phase2_quant_fidelity.csv)<br>[phase2_bpu_latency.csv](./bench/results/phase2_bpu_latency.csv)<br>[phase2_compile_summary.csv](./bench/results/phase2_compile_summary.csv) |
| **Phase 3**<br>Zero-Copy ION + Fused NEON Runtime | On clock-locked `Node2` (CPU 1.5 GHz, BPU 1.0 GHz), end-to-end `T3 Fused` measurements show:<br>- **BERT-Tiny 2L (`L=64`)**: `15.81 ms (4c CPU) -> 6.31 ms (T0) -> 3.42 ms (T3)` (**4.62x** vs. 4-core CPU, **1.84x** vs. `T0`, 100.0% Top-1)<br>- **SmolLM2-135M L0 (`L=64`)**: `115.42 ms (4c CPU) -> 9.40 ms (T0) -> 5.46 ms (T3)` (**21.14x** vs. 4-core CPU, **100.7x** vs. 1-core, **1.72x** vs. `T0`)<br>- **SmolLM2-135M L15 (`L=64`)**: `113.93 ms -> 5.42 ms` (**21.04x**, cosine `1.000000`, SQNR `66.86 dB`)<br>- **SmolLM2-135M L0 (`L=1` decode)**: `8.59 ms -> 1.04 ms` (**8.27x**, cosine `0.99794`, SQNR `23.61 dB`) | [phase3_e2e_bench.csv](./bench/results/phase3_e2e_bench.csv) |
| **Phase 4A**<br>5-Parameter NPU Model & Crossover Regimes | Fitting 50 `T3` subgraphs (`D in {128,192,576,768}`, `L in [1,512]`) gives **$R^2 = 0.954$** (`MAPE = 9.18%`) with $\tau_{\text{sync}} = 135.23\,\mu\text{s}$, $P_{\text{MAC}} = 0.6732\text{\,TOPS}$, $B_W = 10.60\text{\,GB/s}$, $B_{\text{out}} = 0.682\text{\,GB/s}$, $P_{\text{LUT}} = 77.66\text{\,Melem/s}$. Three regimes emerge: CPU advantage at `D=128, L=1` (**0.87x** due to $3\times \tau_{\text{sync}}$), prefill peaks at `L=32..64` (up to **19.71x** at `D=768`), and Amdahl $\mathcal{O}(L^2)$ CPU attention degradation for `L >= 256`. Dual-core BPU `SwiGLU` scales **1.82x** (`L=64`) / **1.81x** (`L=256`). | [phase4_cost_model_fit.json](./bench/results/phase4_cost_model_fit.json)<br>[phase4_bpu_sweep.csv](./bench/results/phase4_bpu_sweep.csv)<br>[phase4_cpu_sweep.csv](./bench/results/phase4_cpu_sweep.csv)<br>[phase4_compile_summary.csv](./bench/results/phase4_compile_summary.csv)<br>[phase4_crossover_table.csv](./bench/results/phase4_crossover_table.csv)<br>[phase4_dual_core_bpu.csv](./bench/results/phase4_dual_core_bpu.csv)<br>[phase4_mem_bw.csv](./bench/results/phase4_mem_bw.csv) |
| **Phase 4B**<br>Dual-Node Gigabit Cluster | Coalesced `SendFrame` writes + `TCP_QUICKACK` eliminate 4–40 ms Linux Delayed-ACK stalls (`76.2–116.6 us` one-way at `L=1`). On full 30-layer `SmolLM2-135M`:<br>- **Pipeline Parallelism (`PP-2, MB=4, FP16`)**: **1.61x** (`L=1`), **1.59x** (`L=64`), **1.59x** (`L=256`) throughput vs. 1 node (`<1.7%` single-request penalty)<br>- **Tensor Parallelism (`TP-2`, 60 AllReduces)**: network-bound at `L <= 64` (`0.59–0.82x`), crossing over at `L=256` from **1.01x** (FP32) and **1.23x** (FP16) to **1.31x** (`1337.0 ms -> 1021.8 ms`) with online INT8 wire compression | [phase4_cluster.csv](./bench/results/phase4_cluster.csv) |

---

## Repository Layout

```text
x3-bpu/
├── LICENSE
├── README.md
├── .gitignore
├── configs/
│   └── cluster.env.example              # Template for board IPs, SSH user, Docker image
├── models/
│   ├── onnx/.gitkeep                    # Generated ONNX & raw calibration target dir
│   ├── bpu_bin/.gitkeep                 # Compiled T0-T3 .bin target dir
│   └── configs/.gitkeep                 # Generated hb_mapper YAML configs dir
├── scripts/
│   ├── phase0/
│   │   ├── check_pc_toolchain.ps1       # Host Docker / Python / TeX environment check
│   │   ├── check_rdk_node.sh            # RDK X3 CMA ION / clocks / libdnn / eth0 check
│   │   └── lock_freq_node2.sh           # Lock Node 2 clocks (CPU 1.5 GHz, BPU 1.0 GHz)
│   ├── phase1/
│   │   ├── export_probe_models.py       # Export Transformer / Linear / Conv1x1 probe ONNX + raw calibration
│   │   ├── oe_check_and_compile.sh      # OpenExplorer checker + makertbin (T0)
│   │   └── strip_boundary_nodes.sh      # hb_model_modifier stripping (T1/T2/T3)
│   ├── phase2/
│   │   ├── prepare_and_smoothquant.py   # Outlier profiling + SmoothQuant export for BERT-Tiny & SmolLM2-135M
│   │   ├── compile_phase2_models.sh     # Compile & strip 57 real-model subgraphs
│   │   └── eval_quant_fidelity.py       # HB_ONNXRuntime SQNR / Cosine / MAE / Top-1 evaluation
│   ├── phase3/
│   │   └── pack_runtime_assets.py       # Pack weights, norms, and RoPE tables for C++ runtime
│   └── phase4/
│       ├── export_sweep_and_tp.py       # Export multi-scale sweep (D=128..768, L=1..512) & TP-2 shards
│       ├── compile_phase4_models.sh     # Compile & strip Phase 4 sweep & TP-2 subgraphs
│       ├── fit_cost_model.py            # Fit 5-parameter NPU model & build crossover table
│       ├── plot_paper_figures.py        # Generate Figures 1-5 (PDF + 300 DPI PNG)
│       └── build_arxiv_package.py       # Compile paper/main.pdf and build verified flat arXiv tarball
├── runtime_cpp/
│   ├── phase1_bpu_microbench/           # hbDNN C++ zero-copy ION single-subgraph timer
│   ├── phase3_hetero_runtime/           # C++17 ION pool + ARM64 NEON heterogeneous runner
│   ├── phase4_hw_probe/                 # LPDDR4 memcpy/transpose, NEON GFLOPS, dual-core BPU probe
│   └── phase4_cluster/                  # Dual-node Gigabit PP-2 / TP-2 prototype (QuickACK + wire compression)
├── bench/
│   ├── phase1/
│   │   ├── bench_cpu_ort.py             # On-board ONNX Runtime CPU baseline
│   │   └── run_bpu_probe.sh             # Batch BPU microbenchmark runner
│   └── results/                         # 18 raw benchmark CSVs and fitted JSON artifacts
└── paper/
    ├── main.tex                         # IEEEtran English paper source
    ├── refs.bib                         # Verified BibTeX references
    ├── main.pdf                         # Compiled paper PDF
    └── figures/                         # fig1..fig5 (.pdf and .png)
```

---

## Hardware and Toolchain

- **Target Hardware**: Two 4 GB Horizon RDK X3 boards running `RDK OS 3.0.3` (Ubuntu 22.04.5 LTS, Linux `4.14.87`):
  - **Node 1**: Development host / Gigabit cluster client
  - **Node 2**: Frequency-locked benchmark node (`CPU 1.50 GHz performance`, `BPU 1.00 GHz`) / cluster server
- **Cross-Compilation Container**: `openexplorer/ai_toolchain_ubuntu_20_xj3_cpu:v2.6.4` (`hb_mapper 1.23.4`, `hbdk 3.49.6`, `horizon_nn 1.0.6`)
- **On-Board Runtime**: `libdnn.so` (`xj3-v1.18.6a`, `hb_dnn.h 1.18.6`)
- **Implementation Notes**: Keep `LF` line endings on all `.sh` scripts executed in Docker or on RDK X3; `hb_mapper` (`cal_data_type: float32`) reads raw headerless float32 arrays rather than `.npy` headers.

---

## Reproduction Guide

### Phase 0: Environment Verification & Clock Locking

```powershell
powershell -ExecutionPolicy Bypass -File scripts/phase0/check_pc_toolchain.ps1
```

On the RDK X3 boards (`Node 2` locked before single-node benchmarks):

```bash
bash scripts/phase0/check_rdk_node.sh
sudo bash scripts/phase0/lock_freq_node2.sh --lock
```

### Phase 1 & 1.5: Probe Microbenchmarks & `T0 -> T3` Boundary Stripping

```powershell
python scripts/phase1/export_probe_models.py --check-onnx
docker run --rm -v "${PWD}:/workspace" -w /workspace openexplorer/ai_toolchain_ubuntu_20_xj3_cpu:v2.6.4 bash -c "bash scripts/phase1/oe_check_and_compile.sh && bash scripts/phase1/strip_boundary_nodes.sh"
```

On-board build and baseline capture:

```bash
cd ~/x3-bpu/runtime_cpp/phase1_bpu_microbench && mkdir -p build && cd build && cmake .. && make -j4
cd ~/x3-bpu && bash bench/phase1/run_bpu_probe.sh
```

### Phase 2: SmoothQuant & Real-Model BPU Compilation

```powershell
python scripts/phase2/prepare_and_smoothquant.py
docker run --rm -v "${PWD}:/workspace" -w /workspace openexplorer/ai_toolchain_ubuntu_20_xj3_cpu:v2.6.4 bash -c "bash scripts/phase2/compile_phase2_models.sh && python3 scripts/phase2/eval_quant_fidelity.py"
```

### Phase 3: Asset Packing & End-to-End Heterogeneous Runtime

```powershell
python scripts/phase3/pack_runtime_assets.py
```

On clock-locked `Node 2`:

```bash
cd ~/x3-bpu/runtime_cpp/phase3_hetero_runtime && mkdir -p build && cd build && cmake .. && make -j4
cd ~/x3-bpu && ./runtime_cpp/phase3_hetero_runtime/build/hetero_bench --mode bench --csv bench/results/phase3_e2e_bench.csv
```

### Phase 4: Multi-Scale Sweep, Gigabit Cluster, Cost Model & Figures

```powershell
python scripts/phase4/export_sweep_and_tp.py
docker run --rm -v "${PWD}:/workspace" -w /workspace openexplorer/ai_toolchain_ubuntu_20_xj3_cpu:v2.6.4 bash scripts/phase4/compile_phase4_models.sh
```

Run the single-node hardware probe on `Node 2` and the two-node cluster benchmark across `Node 2` (server) and `Node 1` (client):

```bash
# Node 2: memory bandwidth, NEON GFLOPS, dual-core BPU concurrency & sweep
cd ~/x3-bpu/runtime_cpp/phase4_hw_probe && mkdir -p build && cd build && cmake .. && make -j4
cd ~/x3-bpu && ./runtime_cpp/phase4_hw_probe/build/hw_probe

# Dual-node Gigabit cluster (start server on Node 2, then client on Node 1)
cd ~/x3-bpu/runtime_cpp/phase4_cluster && mkdir -p build && cd build && cmake .. && make -j4
cd ~/x3-bpu && ./runtime_cpp/phase4_cluster/build/dist_cluster_bench --role server --port 19000 --threads 4
cd ~/x3-bpu && ./runtime_cpp/phase4_cluster/build/dist_cluster_bench --role client --peer <NODE2_IP> --port 19000 --threads 4 --csv bench/results/phase4_cluster.csv
```

Refit the 5-parameter cost model, regenerate Figures 1–5, and build the verified paper PDF / arXiv tarball on host:

```powershell
python scripts/phase4/fit_cost_model.py
python scripts/phase4/plot_paper_figures.py
python scripts/phase4/build_arxiv_package.py
```

---

## Citation

```bibtex
@misc{x3bpu2026,
  title={Heterogeneous Transformer Inference on CNN-Only Edge NPUs: Boundary Elimination, Performance Modeling, and Gigabit Cluster Evaluation},
  author={x3-bpu Contributors},
  year={2026},
  howpublished={\url{https://github.com/<your-username>/x3-bpu}}
}
```

## License

This project is released under the [MIT License](./LICENSE).
