#!/usr/bin/env bash
# Phase 1: 在 OpenExplorer xj3 Docker 容器内运行 hb_mapper checker 与 makertbin
# 用法 (容器内工作区根目录): bash scripts/phase1/oe_check_and_compile.sh

set -u

WORKSPACE_DIR="$(pwd)"
ONNX_TF_DIR="${WORKSPACE_DIR}/models/onnx/transformer"
ONNX_CONV_DIR="${WORKSPACE_DIR}/models/onnx/conv1x1"
CALIB_ROOT="${WORKSPACE_DIR}/models/onnx/calib"
YAML_DIR="${WORKSPACE_DIR}/models/configs"
BIN_DIR="${WORKSPACE_DIR}/models/bpu_bin"
CHECKER_DIR="${WORKSPACE_DIR}/bench/results/checker_reports"
COMPILE_LOG_DIR="${WORKSPACE_DIR}/bench/results/compile_logs"
TMP_BUILD_DIR="/tmp/oe_phase1_work"

RT_LAYOUT="${RT_LAYOUT:-NCHW}"
MARCH="${MARCH:-bernoulli2}"
OPT_LEVEL="${OPT_LEVEL:-O3}"

if ! command -v hb_mapper >/dev/null 2>&1; then
    echo "[错误] 未找到 hb_mapper 命令。请在 OpenExplorer xj3 Docker 容器内执行本脚本！"
    exit 1
fi

echo "=== OpenExplorer 工具链版本 ==="
hb_mapper --version || true
echo "目标架构: ${MARCH} | 运行期输入布局: ${RT_LAYOUT} | 优化级别: ${OPT_LEVEL}"

mkdir -p "$YAML_DIR" "$BIN_DIR" "$CHECKER_DIR" "$COMPILE_LOG_DIR" "$TMP_BUILD_DIR"

echo ""
echo "================================================================"
echo " Step 1: 使用 hb_mapper checker 检查标准单层 Transformer 回退情况"
echo "================================================================"
if ls "${ONNX_TF_DIR}"/*.onnx >/dev/null 2>&1; then
    for onnx_file in "${ONNX_TF_DIR}"/*.onnx; do
        base_name="$(basename "$onnx_file" .onnx)"
        report_file="${CHECKER_DIR}/${base_name}_checker.log"
        echo "-> 检查 ${base_name}.onnx ..."
        (
            cd "$TMP_BUILD_DIR" && \
            hb_mapper checker --model-type onnx --model "$onnx_file" --march "$MARCH"
        ) > "$report_file" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ]; then
            cpu_cnt="$(grep -ciE '\bCPU\b' "$report_file" || true)"
            bpu_cnt="$(grep -ciE '\bBPU\b' "$report_file" || true)"
            echo "   [OK] 报告已保存: ${report_file} (BPU 命中行数=${bpu_cnt}, CPU 回退行数=${cpu_cnt})"
        else
            echo "   [WARN] checker 返回非零退出码 ($rc)，详情见: ${report_file}"
        fi
    done
else
    echo "[跳过] 未在 ${ONNX_TF_DIR} 找到 .onnx 文件，请先运行 export_probe_models.py"
fi

echo ""
echo "================================================================"
echo " Step 2: 编译 1x1 Conv2d 微基准模型为 BPU .bin"
echo "================================================================"
OK_COUNT=0
FAIL_COUNT=0

if ls "${ONNX_CONV_DIR}"/*.onnx >/dev/null 2>&1; then
    for onnx_file in "${ONNX_CONV_DIR}"/*.onnx; do
        base_name="$(basename "$onnx_file" .onnx)"
        calib_dir="${CALIB_ROOT}/${base_name}"
        yaml_file="${YAML_DIR}/${base_name}.yaml"
        model_work_dir="${TMP_BUILD_DIR}/${base_name}"
        compile_log="${COMPILE_LOG_DIR}/${base_name}_makertbin.log"

        if [ ! -d "$calib_dir" ]; then
            echo "[WARN] 缺少校准目录 ${calib_dir}，跳过 ${base_name}"
            FAIL_COUNT=$((FAIL_COUNT + 1))
            continue
        fi

        mkdir -p "$model_work_dir"

        cat > "$yaml_file" <<EOF
model_parameters:
  onnx_model: '${onnx_file}'
  march: '${MARCH}'
  layer_out_dump: False
  working_dir: '${model_work_dir}'
  output_model_file_prefix: '${base_name}'

input_parameters:
  input_name: 'input'
  input_type_rt: 'featuremap'
  input_layout_rt: '${RT_LAYOUT}'
  input_type_train: 'featuremap'
  input_layout_train: 'NCHW'
  norm_type: 'no_preprocess'

calibration_parameters:
  cal_data_dir: '${calib_dir}'
  cal_data_type: 'float32'
  calibration_type: 'default'

compiler_parameters:
  compile_mode: 'latency'
  debug: False
  optimize_level: '${OPT_LEVEL}'
EOF

        echo "-> 编译 ${base_name} ..."
        (
            cd "$model_work_dir" && \
            hb_mapper makertbin --config "$yaml_file" --model-type onnx
        ) > "$compile_log" 2>&1
        rc=$?

        out_bin="${model_work_dir}/${base_name}.bin"
        if [ "$rc" -eq 0 ] && [ -f "$out_bin" ]; then
            cp -f "$out_bin" "${BIN_DIR}/${base_name}.bin"
            echo "   [OK] -> ${BIN_DIR}/${base_name}.bin"
            OK_COUNT=$((OK_COUNT + 1))
        else
            echo "   [FAIL] rc=${rc}，详情见 ${compile_log}"
            tail -n 12 "$compile_log" | sed 's/^/     /'
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    done
else
    echo "[跳过] 未在 ${ONNX_CONV_DIR} 找到 .onnx 文件"
fi

echo ""
echo "================================================================"
echo " Phase 1 编译汇总: 成功=${OK_COUNT}, 失败=${FAIL_COUNT}"
echo " .bin 输出目录: ${BIN_DIR}"
echo "================================================================"
