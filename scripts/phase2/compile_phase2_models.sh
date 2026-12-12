#!/usr/bin/env bash
# Phase 2: 在 OpenExplorer xj3 v2.6.4 容器内批量编译 Phase 2 拆图模型并剥离为 T3 纯 BPU 模型
# 同时提取量化 scale 与编译器余弦相似度汇总至 bench/results/phase2_compile_summary.csv
# 用法 (容器内工作区根目录): bash scripts/phase2/compile_phase2_models.sh

set -u

if ! command -v hb_mapper >/dev/null 2>&1; then
    echo "[错误] 未找到 hb_mapper，请在 OpenExplorer xj3 Docker 容器内执行！"
    exit 1
fi

python3 - <<'PYEOF'
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ws = Path("/workspace")
manifest_path = ws / "models/phase2/manifest.json"
if not manifest_path.exists():
    raise FileNotFoundError(f"未找到 {manifest_path}，请先运行 prepare_and_smoothquant.py")

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
entries = manifest["entries"]

# 为 ptq_int8 额外增加一组 per_channel + max 高精度校准对照 (因实测 bernoulli2 不支持 Conv INT16)
extra_entries = []
for e in entries:
    if e["scheme"] == "ptq_int8" and e["seq_len"] == 64:
        e2 = dict(e)
        e2["scheme"] = "ptq_per_ch_max"
        e2["calibration_type"] = "max"
        e2["per_channel"] = True
        extra_entries.append(e2)

all_tasks = []
for e in entries:
    e_copy = dict(e)
    e_copy["calibration_type"] = "default"
    e_copy["per_channel"] = False
    all_tasks.append(e_copy)
all_tasks.extend(extra_entries)

cfg_dir = ws / "models/phase2/configs"
comp_root = ws / "models/phase2/compiled"
log_root = ws / "bench/results/phase2_compile_logs"
cfg_dir.mkdir(parents=True, exist_ok=True)
comp_root.mkdir(parents=True, exist_ok=True)
log_root.mkdir(parents=True, exist_ok=True)

summary_rows = []
quant_scales = {}

def extract_onnx_scales(q_onnx_path: Path):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(q_onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    in_scales = []
    out_scales = []
    for node in m.graph.node:
        if "Quantize" in node.op_type or "Calibration" in node.op_type or "Dequantize" in node.op_type:
            s_vals = None
            for attr in node.attribute:
                if attr.name == "scales":
                    s_vals = list(attr.floats)
            if s_vals is None:
                for inp in node.input:
                    if inp in inits and ("scale" in inp.lower() or len(inits[inp].shape) <= 1):
                        arr = inits[inp].flatten()
                        if arr.size > 0 and arr.size <= 4096:
                            s_vals = [float(x) for x in arr[:8]]
            if s_vals:
                if "Dequantize" in node.op_type or "out" in node.name.lower():
                    out_scales.append({"node": node.name, "op": node.op_type, "scales_preview": s_vals[:4]})
                else:
                    in_scales.append({"node": node.name, "op": node.op_type, "scales_preview": s_vals[:4]})
    return {"in": in_scales, "out": out_scales}

total = len(all_tasks)
for idx, task in enumerate(all_tasks, 1):
    model = task["model"]
    scheme = task["scheme"]
    sub = task["subgraph"]
    tag = f"{model}__{scheme}__{sub}"
    onnx_in = f"/workspace/{task['onnx_path']}"
    calib_in = f"/workspace/{task['calib_dir']}"
    work_dir = Path(f"/tmp/oe_p2_work/{tag}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = cfg_dir / f"{tag}.yaml"
    yaml_txt = f"""model_parameters:
  onnx_model: '{onnx_in}'
  march: 'bernoulli2'
  layer_out_dump: False
  working_dir: '{work_dir}'
  output_model_file_prefix: '{sub}'

input_parameters:
  input_name: 'input'
  input_type_rt: 'featuremap'
  input_layout_rt: 'NCHW'
  input_type_train: 'featuremap'
  input_layout_train: 'NCHW'
  norm_type: 'no_preprocess'

calibration_parameters:
  cal_data_dir: '{calib_in}'
  cal_data_type: 'float32'
  calibration_type: '{task["calibration_type"]}'
  per_channel: {'True' if task['per_channel'] else 'False'}

compiler_parameters:
  compile_mode: 'latency'
  debug: False
  optimize_level: 'O3'
"""
    yaml_path.write_text(yaml_txt, encoding="utf-8")

    print(f"[{idx}/{total}] 编译 {tag} ...", flush=True)
    proc = subprocess.run(
        ["hb_mapper", "makertbin", "--config", str(yaml_path), "--model-type", "onnx"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
    )
    log_text = proc.stdout + "\n" + proc.stderr
    mapper_log = work_dir / "hb_mapper_makertbin.log"
    if mapper_log.exists():
        log_text = mapper_log.read_text(encoding="utf-8", errors="ignore")
    (log_root / f"{tag}.log").write_text(log_text, encoding="utf-8")

    bin_file = work_dir / f"{sub}.bin"
    q_onnx = work_dir / f"{sub}_quantized_model.onnx"
    if proc.returncode != 0 or not bin_file.exists():
        print(f"   [FAIL] rc={proc.returncode}", flush=True)
        summary_rows.append({
            "model": model, "scheme": scheme, "subgraph": sub, "seq_len": task["seq_len"],
            "status": f"FAIL_{proc.returncode}", "cosine": "", "bpu_est_us": "", "ddr_bytes": "",
        })
        continue

    # 提取编译余弦相似度与预估耗时
    cos_matches = re.findall(r"^\S+\s+(0\.\d+|1\.0+)\s+[\d.]+\s+[\d.]+", log_text, re.M)
    cos_val = cos_matches[-1] if cos_matches else ""
    lat_m = re.search(r"latency\s*=\s*([\d.]+)\s*us,\s*DDR\s*=\s*(\d+)\s*bytes", log_text)
    bpu_est = lat_m.group(1) if lat_m else ""
    ddr_b = lat_m.group(2) if lat_m else ""

    out_dir = comp_root / model / scheme
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bin_file, out_dir / f"{sub}__T0.bin")
    if q_onnx.exists():
        shutil.copy2(q_onnx, out_dir / f"{sub}_quantized.onnx")
        quant_scales[tag] = extract_onnx_scales(q_onnx)

    # 剥离 Transpose -> Dequantize -> Quantize 生成 T3 纯 BPU 直通模型
    t1 = work_dir / "t1.bin"
    t2 = work_dir / "t2.bin"
    t3 = work_dir / f"{sub}__T3.bin"
    subprocess.run(["hb_model_modifier", "-a", "Transpose", "-o", str(t1), str(bin_file)], cwd=str(work_dir), capture_output=True)
    subprocess.run(["hb_model_modifier", "-a", "Dequantize", "-o", str(t2), str(t1)], cwd=str(work_dir), capture_output=True)
    r_t3 = subprocess.run(["hb_model_modifier", "-a", "Quantize", "-o", str(t3), str(t2)], cwd=str(work_dir), capture_output=True)

    t3_ok = r_t3.returncode == 0 and t3.exists()
    if t3_ok:
        shutil.copy2(t3, out_dir / f"{sub}__T3.bin")
        # 再检查 T3 modifier 日志中的实际 scale 名称与数值
        mod_log = work_dir / "hb_model_modifier.log"
        if mod_log.exists() and tag in quant_scales:
            ml_txt = mod_log.read_text(encoding="utf-8", errors="ignore")
            scale_lines = [l.strip() for l in ml_txt.splitlines() if "scale" in l.lower()]
            quant_scales[tag]["modifier_scales"] = scale_lines[:10]

    print(f"   [OK] cos={cos_val} est={bpu_est}us T3={'OK' if t3_ok else 'FAIL'}", flush=True)
    summary_rows.append({
        "model": model, "scheme": scheme, "subgraph": sub, "seq_len": task["seq_len"],
        "status": "OK" if t3_ok else "T3_FAIL", "cosine": cos_val, "bpu_est_us": bpu_est, "ddr_bytes": ddr_b,
    })

csv_out = ws / "bench/results/phase2_compile_summary.csv"
with csv_out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["model", "scheme", "subgraph", "seq_len", "status", "cosine", "bpu_est_us", "ddr_bytes"])
    w.writeheader()
    w.writerows(summary_rows)

(ws / "models/phase2/quant_scales.json").write_text(json.dumps(quant_scales, indent=2), encoding="utf-8")
print(f"\n[完成] 编译汇总: {csv_out} | 共 {len(summary_rows)} 项")
PYEOF
