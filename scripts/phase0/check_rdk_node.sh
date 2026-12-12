#!/usr/bin/env bash
# Phase 0: 地平线 RDK X3 板端环境全量只读体检脚本
# 用法: bash check_rdk_node.sh

set -u

HOST_NAME="$(hostname 2>/dev/null || echo unknown)"
LOG_FILE="/tmp/rdk_node_check_${HOST_NAME}.log"

run_priv_read() {
    local target="$1"
    if [ -r "$target" ]; then
        cat "$target" 2>/dev/null
    elif command -v sudo >/dev/null 2>&1 && sudo -n test -r "$target" 2>/dev/null; then
        sudo -n cat "$target" 2>/dev/null
    else
        echo "[无读取权限: $target，建议使用 sudo 运行本脚本查看完整信息]"
    fi
}

section() {
    echo ""
    echo "================================================================"
    echo " $1"
    echo "================================================================"
}

{
    echo "RDK X3 节点体检报告 - $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "主机名: ${HOST_NAME} | 当前用户: $(id -un) (uid=$(id -u))"

    section "1. 系统版本与内核信息"
    echo "[uname -a]"
    uname -a
    if [ -f /etc/version ]; then
        echo "[/etc/version]: $(cat /etc/version 2>/dev/null)"
    fi
    if [ -f /etc/os-release ]; then
        echo "[/etc/os-release]"
        grep -E '^(PRETTY_NAME|NAME|VERSION|VERSION_ID)=' /etc/os-release || cat /etc/os-release
    fi
    echo "[CPU 核心数]: $(nproc)"
    echo "[内存概览 free -h]"
    free -h
    echo "[/proc/meminfo 关键项]"
    grep -E '^(MemTotal|MemFree|MemAvailable|CmaTotal|CmaFree):' /proc/meminfo || true

    section "2. ION 物理连续内存现状"
    if [ -f /boot/config.txt ]; then
        echo "[/boot/config.txt 中的 ion 相关配置]"
        grep -i "ion" /boot/config.txt || echo "(未发现 ion_resize 配置，可能处于默认 ~672MB)"
    else
        echo "[提示] 未找到 /boot/config.txt"
    fi

    if [ -d /sys/kernel/debug/ion/heaps ]; then
        for heap in /sys/kernel/debug/ion/heaps/*; do
            echo "[ION Heap: $heap]"
            run_priv_read "$heap" | head -n 30
        done
    elif command -v sudo >/dev/null 2>&1 && sudo -n test -d /sys/kernel/debug/ion/heaps 2>/dev/null; then
        for heap in $(sudo -n ls /sys/kernel/debug/ion/heaps 2>/dev/null); do
            echo "[ION Heap: /sys/kernel/debug/ion/heaps/$heap]"
            sudo -n cat "/sys/kernel/debug/ion/heaps/$heap" 2>/dev/null | head -n 30
        done
    else
        echo "[提示] 无法直接访问 /sys/kernel/debug/ion/heaps（通常需 sudo 权限）"
    fi

    if [ -d /sys/devices/virtual/misc/ion ]; then
        echo "[/sys/devices/virtual/misc/ion]"
        ls -la /sys/devices/virtual/misc/ion
    fi

    if ls /proc/device-tree/reserved-memory/*ion* >/dev/null 2>&1; then
        echo "[device-tree reserved-memory ION 节点]"
        ls -d /proc/device-tree/reserved-memory/*ion*
    fi

    section "3. CPU / BPU 频率与温度状态"
    CPUFREQ_DIR="/sys/devices/system/cpu/cpu0/cpufreq"
    if [ -d "$CPUFREQ_DIR" ]; then
        echo "[CPU0 cpufreq]"
        for f in scaling_governor scaling_available_governors scaling_available_frequencies scaling_min_freq scaling_max_freq scaling_cur_freq cpuinfo_min_freq cpuinfo_max_freq; do
            if [ -r "$CPUFREQ_DIR/$f" ]; then
                echo "  $f = $(cat "$CPUFREQ_DIR/$f" 2>/dev/null)"
            fi
        done
    else
        echo "[警告] 未找到 $CPUFREQ_DIR"
    fi

    echo "[BPU sysfs 节点探测]"
    BPU_FOUND=0
    for bpu_dir in /sys/devices/system/bpu/bpu0 /sys/devices/system/bpu/bpu1 /sys/class/devfreq/*bpu*; do
        if [ -d "$bpu_dir" ]; then
            BPU_FOUND=1
            echo "  目录: $bpu_dir"
            for attr in power_enable fc_done cur_freq min_freq max_freq available_frequencies governor; do
                if [ -r "$bpu_dir/$attr" ]; then
                    echo "    $attr = $(cat "$bpu_dir/$attr" 2>/dev/null)"
                fi
            done
        fi
    done
    if [ "$BPU_FOUND" -eq 0 ]; then
        echo "  (未发现标准 BPU sysfs 节点，请查看下方 hrut_somstatus)"
    fi

    if command -v hrut_somstatus >/dev/null 2>&1; then
        echo "[hrut_somstatus 输出]"
        if [ "$(id -u)" -eq 0 ]; then
            hrut_somstatus 2>&1 || true
        elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
            sudo -n hrut_somstatus 2>&1 || true
        else
            hrut_somstatus 2>&1 || echo "(若需完整输出请使用 sudo 运行)"
        fi
    else
        echo "[提示] 未找到 hrut_somstatus 命令"
    fi

    echo "[SoC 温度 thermal_zone]"
    for tz in /sys/class/thermal/thermal_zone*; do
        if [ -d "$tz" ]; then
            t_type="$(cat "$tz/type" 2>/dev/null || echo unknown)"
            t_val="$(cat "$tz/temp" 2>/dev/null || echo N/A)"
            echo "  $(basename "$tz") ($t_type): ${t_val} milli-C"
        fi
    done

    section "4. 运行时 libdnn / hobot_dnn 与编译工具版本"
    echo "[头文件检查]"
    ls -l /usr/include/dnn/hb_dnn.h /usr/include/dnn/hb_sys.h 2>/dev/null || echo "  未在 /usr/include/dnn 找到 hb_dnn.h"
    if [ -r /usr/include/dnn/hb_dnn.h ]; then
        grep -iE 'VERSION|HB_DNN_' /usr/include/dnn/hb_dnn.h | head -n 10 || true
    fi

    echo "[libdnn 动态库检查]"
    ls -l /usr/lib/libdnn.so* /usr/lib/hbbpu/libdnn.so* /usr/lib/aarch64-linux-gnu/libdnn.so* 2>/dev/null || true
    for lib in /usr/lib/libdnn.so /usr/lib/hbbpu/libdnn.so; do
        if [ -f "$lib" ] && command -v strings >/dev/null 2>&1; then
            echo "  strings($lib) 版本特征:"
            strings "$lib" | grep -E 'HBDNN|libdnn|v[0-9]+\.[0-9]+\.[0-9]+|OpenExplorer' | head -n 15 || true
        fi
    done

    if command -v dpkg >/dev/null 2>&1; then
        echo "[已安装地平线相关 deb 包]"
        dpkg -l | grep -iE 'hobot|dnn|bpu|tros|rdk' || echo "  (无匹配 dpkg 记录)"
    fi

    echo "[hrt_model_exec 检查]"
    if command -v hrt_model_exec >/dev/null 2>&1; then
        echo "  路径: $(command -v hrt_model_exec)"
        hrt_model_exec --version 2>&1 | head -n 5 || true
    else
        echo "  未找到 hrt_model_exec"
    fi

    echo "[Python & 编译工具链检查]"
    for tool in python3 g++ cmake make ethtool iperf3; do
        if command -v "$tool" >/dev/null 2>&1; then
            ver="$("$tool" --version 2>&1 | head -n 1)"
            echo "  [OK] $tool: $ver"
        else
            echo "  [MISS] $tool 未安装"
        fi
    done

    if command -v python3 >/dev/null 2>&1; then
        python3 - <<'PYEOF'
import importlib.util
for pkg in ["hobot_dnn", "onnxruntime", "numpy", "torch"]:
    found = importlib.util.find_spec(pkg) is not None
    ver = ""
    if found:
        try:
            m = __import__(pkg)
            ver = getattr(m, "__version__", "(no __version__)")
        except Exception as e:
            ver = f"(import err: {e})"
    print(f"  py_pkg {pkg}: {'OK ' + str(ver) if found else 'MISS'}")
PYEOF
    fi

    section "5. 千兆网口与网络连通性 (Distributed LLM 基础)"
    if command -v ip >/dev/null 2>&1; then
        ip -brief addr show || true
    fi
    for iface in eth0 eth1 wlan0; do
        if [ -d "/sys/class/net/$iface" ]; then
            state="$(cat "/sys/class/net/$iface/operstate" 2>/dev/null || echo unknown)"
            speed="$(cat "/sys/class/net/$iface/speed" 2>/dev/null || echo N/A)"
            duplex="$(cat "/sys/class/net/$iface/duplex" 2>/dev/null || echo N/A)"
            echo "  接口 $iface: state=$state, speed=${speed}Mb/s, duplex=$duplex"
        fi
    done

    section "6. 体检完成"
    echo "完整日志已保存至: $LOG_FILE"
    echo "提示: 若第 2 节 ION 容量或第 3 节 BPU 信息显示权限不足，请改用: sudo bash $0"
} | tee "$LOG_FILE"
