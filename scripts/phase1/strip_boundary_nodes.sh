#!/usr/bin/env bash
# Phase 1.5: 使用 hb_model_modifier 对 42 个 1x1 Conv2d 模型批量剥离边界 CPU 节点
# 生成 3 档消融模型:
#   __T1_nhwc_f32.bin : 移除输入 Transpose (NCHW->NHWC)
#   __T2_no_deq.bin   : 再移除输出 Dequantize (S32/S8->F32)
#   __T3_pure_int8.bin: 再移除输入 Quantize (F32->S8)，实现纯 BPU INT8 输入直通
# 用法 (容器内工作区根目录): bash scripts/phase1/strip_boundary_nodes.sh

set -u

WORKSPACE_DIR="$(pwd)"
SRC_DIR="${WORKSPACE_DIR}/models/bpu_bin"
OUT_DIR="${WORKSPACE_DIR}/models/bpu_bin_phase15"
TMP_DIR="/tmp/oe_strip_batch"

if ! command -v hb_model_modifier >/dev/null 2>&1; then
    echo "[错误] 未找到 hb_model_modifier，请在 OpenExplorer Docker 容器内执行！"
    exit 1
fi

rm -rf "$OUT_DIR" "$TMP_DIR"
mkdir -p "$OUT_DIR" "$TMP_DIR"

OK_T1=0
OK_T2=0
OK_T3=0
FAIL_CNT=0

for bin_file in "${SRC_DIR}"/conv1x1_qkv_*.bin "${SRC_DIR}"/conv1x1_ffn_relu_*.bin; do
    [ -f "$bin_file" ] || continue
    base="$(basename "$bin_file" .bin)"
    work="${TMP_DIR}/${base}"
    mkdir -p "$work"

    (
        cd "$work" || exit 1
        cp -f "$bin_file" base.bin

        if hb_model_modifier -a Transpose -o "${base}__T1_nhwc_f32.bin" base.bin >/dev/null 2>&1 && [ -f "${base}__T1_nhwc_f32.bin" ]; then
            cp -f "${base}__T1_nhwc_f32.bin" "${OUT_DIR}/"
        else
            exit 11
        fi

        if hb_model_modifier -a Dequantize -o "${base}__T2_no_deq.bin" "${base}__T1_nhwc_f32.bin" >/dev/null 2>&1 && [ -f "${base}__T2_no_deq.bin" ]; then
            cp -f "${base}__T2_no_deq.bin" "${OUT_DIR}/"
        else
            exit 12
        fi

        if hb_model_modifier -a Quantize -o "${base}__T3_pure_int8.bin" "${base}__T2_no_deq.bin" >/dev/null 2>&1 && [ -f "${base}__T3_pure_int8.bin" ]; then
            cp -f "${base}__T3_pure_int8.bin" "${OUT_DIR}/"
        else
            exit 13
        fi
    )
    rc=$?
    if [ "$rc" -eq 0 ]; then
        OK_T1=$((OK_T1 + 1))
        OK_T2=$((OK_T2 + 1))
        OK_T3=$((OK_T3 + 1))
        echo "  [OK] ${base} -> T1/T2/T3"
    else
        echo "  [FAIL] ${base} (rc=${rc})"
        FAIL_CNT=$((FAIL_CNT + 1))
    fi
done

echo ""
echo "================================================================"
echo " Phase 1.5 批量剥离完成: T1=${OK_T1}, T2=${OK_T2}, T3=${OK_T3}, FAIL=${FAIL_CNT}"
echo " 输出目录: ${OUT_DIR}"
echo "================================================================"
