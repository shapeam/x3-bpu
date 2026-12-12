#!/usr/bin/env bash
# Phase 4: 在 OpenExplorer xj3 v2.6.4 容器内编译全序列拐点矩阵与 TP-2 子图（生成 T0 与 T3）
set -u

python3 - <<'PYEOF'
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

ws = Path("/workspace")
manifest = json.loads((ws / "models/phase4/manifest.json").read_text(encoding="utf-8"))
entries = manifest["entries"]

cfg_dir = ws / "models/phase4/configs"
bin_dir = ws / "models/phase4/bpu_bin"
log_dir = ws / "bench/results/phase4_compile_logs"
cfg_dir.mkdir(parents=True, exist_ok=True)
bin_dir.mkdir(parents=True, exist_ok=True)
log_dir.mkdir(parents=True, exist_ok=True)

rows = []
total = len(entries)
for idx, e in enumerate(entries, 1):
    name = e["name"]
    work_dir = Path(f"/tmp/oe_p4_work/{name}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = cfg_dir / f"{name}.yaml"
    yaml_txt = f"""model_parameters:
  onnx_model: '/workspace/{e["onnx_path"]}'
  march: 'bernoulli2'
  layer_out_dump: False
  working_dir: '{work_dir}'
  output_model_file_prefix: '{name}'

input_parameters:
  input_name: 'input'
  input_type_rt: 'featuremap'
  input_layout_rt: 'NCHW'
  input_type_train: 'featuremap'
  input_layout_train: 'NCHW'
  norm_type: 'no_preprocess'

calibration_parameters:
  cal_data_dir: '/workspace/{e["calib_dir"]}'
  cal_data_type: 'float32'
  calibration_type: 'default'

compiler_parameters:
  compile_mode: 'latency'
  debug: False
  optimize_level: 'O3'
"""
    yaml_path.write_text(yaml_txt, encoding="utf-8")

    proc = subprocess.run(
        ["hb_mapper", "makertbin", "--config", str(yaml_path), "--model-type", "onnx"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
    )
    mapper_log = work_dir / "hb_mapper_makertbin.log"
    log_txt = mapper_log.read_text(encoding="utf-8", errors="ignore") if mapper_log.exists() else (proc.stdout + proc.stderr)
    (log_dir / f"{name}.log").write_text(log_txt, encoding="utf-8")

    b_file = work_dir / f"{name}.bin"
    if proc.returncode != 0 or not b_file.exists():
        print(f"[{idx}/{total}] {name}: FAIL rc={proc.returncode}", flush=True)
        rows.append({"name": name, "group": e["group"], "D": e["D"], "FFN": e["FFN"], "L": e["L"], "status": "FAIL", "est_us": "", "ddr_bytes": ""})
        continue

    lat_m = re.search(r"latency\s*=\s*([\d.]+)\s*us,\s*DDR\s*=\s*(\d+)\s*bytes", log_txt)
    est_us = lat_m.group(1) if lat_m else ""
    ddr_b = lat_m.group(2) if lat_m else ""

    shutil.copy2(b_file, bin_dir / f"{name}__T0.bin")
    t1, t2, t3 = work_dir / "t1.bin", work_dir / "t2.bin", work_dir / f"{name}__T3.bin"
    subprocess.run(["hb_model_modifier", "-a", "Transpose", "-o", str(t1), str(b_file)], cwd=str(work_dir), capture_output=True)
    subprocess.run(["hb_model_modifier", "-a", "Dequantize", "-o", str(t2), str(t1)], cwd=str(work_dir), capture_output=True)
    r3 = subprocess.run(["hb_model_modifier", "-a", "Quantize", "-o", str(t3), str(t2)], cwd=str(work_dir), capture_output=True)
    ok3 = r3.returncode == 0 and t3.exists()
    if ok3:
        shutil.copy2(t3, bin_dir / f"{name}__T3.bin")
    print(f"[{idx}/{total}] {name}: est={est_us}us T3={'OK' if ok3 else 'FAIL'}", flush=True)
    rows.append({"name": name, "group": e["group"], "D": e["D"], "FFN": e["FFN"], "L": e["L"], "status": "OK" if ok3 else "T3_FAIL", "est_us": est_us, "ddr_bytes": ddr_b})

with (ws / "bench/results/phase4_compile_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["name", "group", "D", "FFN", "L", "status", "est_us", "ddr_bytes"])
    w.writeheader()
    w.writerows(rows)
print("[完成] Phase 4 编译完毕")
PYEOF
