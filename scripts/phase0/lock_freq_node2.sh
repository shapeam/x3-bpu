#!/usr/bin/env bash
# Phase 0: Node 2 纯净压测机 CPU/BPU 锁频与状态核查脚本
# 用法: sudo bash lock_freq_node2.sh [--status | --lock | --restore]

set -u

ACTION="${1:---status}"

print_status() {
    echo "=== 当前 CPU / BPU 频率与温度状态 ==="
    for cpu in /sys/devices/system/cpu/cpu[0-3]/cpufreq; do
        if [ -d "$cpu" ]; then
            cname="$(basename "$(dirname "$cpu")")"
            gov="$(cat "$cpu/scaling_governor" 2>/dev/null || echo N/A)"
            cur="$(cat "$cpu/scaling_cur_freq" 2>/dev/null || echo N/A)"
            max="$(cat "$cpu/scaling_max_freq" 2>/dev/null || echo N/A)"
            echo "  $cname: governor=$gov, cur_freq=$cur, max_freq=$max"
        fi
    done

    for bpu in /sys/devices/system/bpu/bpu[0-1] /sys/class/devfreq/*bpu*; do
        if [ -d "$bpu" ]; then
            echo "  BPU ($bpu):"
            for attr in cur_freq min_freq max_freq governor power_enable; do
                if [ -r "$bpu/$attr" ]; then
                    echo "    $attr = $(cat "$bpu/$attr" 2>/dev/null)"
                fi
            done
        fi
    done

    for tz in /sys/class/thermal/thermal_zone*; do
        if [ -d "$tz" ]; then
            echo "  $(basename "$tz") ($(cat "$tz/type" 2>/dev/null || echo '?')): $(cat "$tz/temp" 2>/dev/null || echo '?') mC"
        fi
    done

    if command -v hrut_somstatus >/dev/null 2>&1; then
        echo "--- hrut_somstatus ---"
        hrut_somstatus 2>&1 || true
    fi
}

require_root() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "[错误] --lock / --restore 需要 root 权限，请使用: sudo bash $0 $ACTION"
        exit 1
    fi
}

lock_freqs() {
    require_root
    echo "=== 正在锁定 Node 2 CPU 与 BPU 频率至最高性能模式 ==="

    # 1. CPU 锁频: performance + 将 min/max 拉至 cpuinfo_max_freq
    for cpu in /sys/devices/system/cpu/cpu[0-3]/cpufreq; do
        if [ -d "$cpu" ]; then
            cname="$(basename "$(dirname "$cpu")")"
            if [ -w "$cpu/scaling_governor" ]; then
                echo "performance" > "$cpu/scaling_governor" 2>/dev/null || echo "[WARN] $cname 设置 performance 失败"
            fi
            if [ -r "$cpu/cpuinfo_max_freq" ]; then
                maxf="$(cat "$cpu/cpuinfo_max_freq")"
                [ -w "$cpu/scaling_max_freq" ] && echo "$maxf" > "$cpu/scaling_max_freq" 2>/dev/null || true
                [ -w "$cpu/scaling_min_freq" ] && echo "$maxf" > "$cpu/scaling_min_freq" 2>/dev/null || true
            fi
            echo "  [OK] $cname 已尝试锁定最高频"
        fi
    done

    # 2. BPU 锁频: 兼容 devfreq 与地平线 /sys/devices/system/bpu 节点
    for bpu in /sys/class/devfreq/*bpu*; do
        if [ -d "$bpu" ]; then
            [ -w "$bpu/governor" ] && echo "performance" > "$bpu/governor" 2>/dev/null || true
            if [ -r "$bpu/available_frequencies" ]; then
                bmax="$(tr ' ' '\n' < "$bpu/available_frequencies" | sort -n | tail -n 1)"
                if [ -n "$bmax" ]; then
                    [ -w "$bpu/max_freq" ] && echo "$bmax" > "$bpu/max_freq" 2>/dev/null || true
                    [ -w "$bpu/min_freq" ] && echo "$bmax" > "$bpu/min_freq" 2>/dev/null || true
                fi
            fi
            echo "  [OK] devfreq $bpu 已尝试锁定至最高频"
        fi
    done

    for bpu in /sys/devices/system/bpu/bpu[0-1]; do
        if [ -d "$bpu" ]; then
            if [ -w "$bpu/power_enable" ]; then
                echo 1 > "$bpu/power_enable" 2>/dev/null || true
            fi
            if [ -r "$bpu/max_freq" ] && [ -w "$bpu/cur_freq" ]; then
                bmax="$(cat "$bpu/max_freq" 2>/dev/null || true)"
                [ -n "$bmax" ] && echo "$bmax" > "$bpu/cur_freq" 2>/dev/null || true
            fi
            echo "  [OK] $bpu 已检查并尝试保持供电与最高频"
        fi
    done

    echo ""
    print_status
    echo ""
    echo "=== [压测纯净度提醒] 如需消除后台抖动，请人工核查以下服务是否运行 ==="
    systemctl list-units --type=service --state=running 2>/dev/null | grep -iE 'lightdm|gdm|xorg|docker|snapd|unattended-upgrades|cups|bluetooth|ModemManager' || echo "  (未检测到常见高干扰图形/桌面服务)"
    echo "  如需关闭某项干扰服务（按需手动执行）: sudo systemctl stop <service_name>"
}

restore_freqs() {
    require_root
    echo "=== 正在恢复 Node 2 默认动态调频策略 ==="
    for cpu in /sys/devices/system/cpu/cpu[0-3]/cpufreq; do
        if [ -d "$cpu" ]; then
            avail="$(cat "$cpu/scaling_available_governors" 2>/dev/null || echo "")"
            if echo "$avail" | grep -qw "schedutil"; then
                target_gov="schedutil"
            elif echo "$avail" | grep -qw "ondemand"; then
                target_gov="ondemand"
            else
                target_gov="interactive"
            fi
            if [ -r "$cpu/cpuinfo_min_freq" ] && [ -w "$cpu/scaling_min_freq" ]; then
                cat "$cpu/cpuinfo_min_freq" > "$cpu/scaling_min_freq" 2>/dev/null || true
            fi
            if [ -r "$cpu/cpuinfo_max_freq" ] && [ -w "$cpu/scaling_max_freq" ]; then
                cat "$cpu/cpuinfo_max_freq" > "$cpu/scaling_max_freq" 2>/dev/null || true
            fi
            [ -w "$cpu/scaling_governor" ] && echo "$target_gov" > "$cpu/scaling_governor" 2>/dev/null || true
        fi
    done

    for bpu in /sys/class/devfreq/*bpu*; do
        if [ -d "$bpu" ]; then
            [ -w "$bpu/governor" ] && echo "simple_ondemand" > "$bpu/governor" 2>/dev/null || true
        fi
    done
    print_status
}

case "$ACTION" in
    --status)
        print_status
        ;;
    --lock)
        lock_freqs
        ;;
    --restore)
        restore_freqs
        ;;
    *)
        echo "用法: sudo bash $0 [--status | --lock | --restore]"
        exit 1
        ;;
esac
