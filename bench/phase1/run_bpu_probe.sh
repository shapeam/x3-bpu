#!/usr/bin/env bash
# Phase 1: 板端批量运行 BPU 1x1 Conv2d C++ 零拷贝微基准，并用官方 hrt_model_exec 交叉校验
# 用法 (项目根目录): bash bench/phase1/run_bpu_probe.sh

set -u

WORKSPACE_DIR="$(pwd)"
BIN_DIR="${WORKSPACE_DIR}/models/bpu_bin"
BENCH_BIN="${WORKSPACE_DIR}/runtime_cpp/phase1_bpu_microbench/build/bpu_conv1x1_bench"
CSV_OUT="${WORKSPACE_DIR}/bench/results/phase1_bpu_cpp.csv"
HRT_DIR="${WORKSPACE_DIR}/bench/results/phase1_hrt_perf"

WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-200}"
CORE="${CORE:-any}"

if [ ! -x "$BENCH_BIN" ]; then
    echo "[错误] 未找到可执行文件: $BENCH_BIN"
    echo "请先编译:"
    echo "  cd runtime_cpp/phase1_bpu_microbench && mkdir -p build && cd build && cmake .. && make -j4"
    exit 1
fi

if ! ls "${BIN_DIR}"/*.bin >/dev/null 2>&1; then
    echo "[错误] 在 ${BIN_DIR} 下未找到任何 .bin 模型，请先运行 OpenExplorer 编译步骤"
    exit 1
fi

mkdir -p "$(dirname "$CSV_OUT")" "$HRT_DIR"
rm -f "$CSV_OUT"

HAS_HRT=0
if command -v hrt_model_exec >/dev/null 2>&1; then
    HAS_HRT=1
fi

echo "=== 开始 Phase 1 BPU 微基准测试 (warmup=${WARMUP}, iters=${ITERS}, core=${CORE}) ==="
for bin_file in "${BIN_DIR}"/*.bin; do
    base_name="$(basename "$bin_file" .bin)"
    echo ""
    echo "----------------------------------------------------------------"
    "$BENCH_BIN" --model "$bin_file" --warmup "$WARMUP" --iters "$ITERS" --core "$CORE" --csv "$CSV_OUT"

    if [ "$HAS_HRT" -eq 1 ]; then
        hrt_log="${HRT_DIR}/${base_name}_hrt.log"
        hrt_model_exec perf --model_file "$bin_file" --thread_num 1 --frame_count "$ITERS" > "$hrt_log" 2>&1 || true
        echo "  [hrt_model_exec 对照] 已保存: ${hrt_log}"
        grep -iE 'Average latency|FPS|latency' "$hrt_log" | head -n 5 | sed 's/^/    /' || true
    fi
done

echo ""
echo "================================================================"
echo " [完成] C++ 微基准结果已写入: ${CSV_OUT}"
echo "================================================================"
