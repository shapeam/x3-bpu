<#
.SYNOPSIS
    Phase 0: Windows PC 端编译与探路环境只读体检脚本
.DESCRIPTION
    检查 WSL2、Docker Desktop、OpenExplorer 镜像、Python 依赖以及 SSH/SCP 客户端状态。
#>

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Status {
    param(
        [ValidateSet("OK", "WARN", "FAIL", "INFO")]
        [string]$Level,
        [string]$Title,
        [string]$Detail
    )
    $color = switch ($Level) {
        "OK"   { "Green" }
        "WARN" { "Yellow" }
        "FAIL" { "Red" }
        "INFO" { "Cyan" }
    }
    Write-Host ("[{0,-4}] {1}: {2}" -f $Level, $Title, $Detail) -ForegroundColor $color
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Phase 0 - PC 编译与工具链环境体检 (只读)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$missingActions = New-Object System.Collections.Generic.List[string]

# 1. 检查 WSL2 发行版状态
Write-Host "`n[1/5] 检查 WSL2..." -ForegroundColor White
$wslCmd = Get-Command wsl -ErrorAction SilentlyContinue
if ($null -eq $wslCmd) {
    Write-Status "FAIL" "WSL2" "未检测到 wsl 命令"
    $missingActions.Add("安装 WSL2（以管理员运行 wsl --install）")
} else {
    $wslRaw = (& wsl -l -v 2>&1) -replace "`0", ""
    $wslLines = $wslRaw | Where-Object { $_ -and $_.Trim().Length -gt 0 }
    if ($LASTEXITCODE -eq 0 -and $wslLines.Count -gt 0) {
        Write-Status "OK" "WSL2 已安装" ("共检测到 {0} 行输出" -f $wslLines.Count)
        foreach ($line in $wslLines) {
            Write-Host "       $line"
        }
    } else {
        Write-Status "WARN" "WSL2" "无法获取 WSL 发行版列表: $($wslRaw -join ' ')"
    }
}

# 2. 检查 Docker CLI 与 Daemon
Write-Host "`n[2/5] 检查 Docker..." -ForegroundColor White
$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
$dockerReady = $false
if ($null -eq $dockerCmd) {
    Write-Status "FAIL" "Docker CLI" "未找到 docker 命令，请安装 Docker Desktop"
    $missingActions.Add("安装 Docker Desktop 并启用 WSL2 后端")
} else {
    $dockerVer = (& docker --version 2>&1) -join " "
    Write-Status "OK" "Docker CLI" $dockerVer
    $daemonVer = (& docker info --format '{{.ServerVersion}}' 2>&1)
    if ($LASTEXITCODE -eq 0 -and $daemonVer) {
        $dockerReady = $true
        Write-Status "OK" "Docker Daemon" ("运行中 (ServerVersion: {0})" -f ($daemonVer -join " ").Trim())
    } else {
        Write-Status "WARN" "Docker Daemon" "Docker Desktop 当前未运行，无法检测镜像与启动编译容器"
        $missingActions.Add("启动 Docker Desktop（确保 WSL2 Integration 已开启）")
    }
}

# 3. 检查地平线 OpenExplorer 镜像
Write-Host "`n[3/5] 检查 OpenExplorer Docker 镜像..." -ForegroundColor White
if ($dockerReady) {
    $allImages = & docker images --format "{{.Repository}}:{{.Tag}}`t{{.Size}}" 2>&1
    $oeImages = $allImages | Where-Object { $_ -match "openexplorer|horizon|xj3|oe_mapper|ai_toolchain" }
    if ($oeImages) {
        Write-Status "OK" "OpenExplorer 镜像" ("发现 {0} 个相关镜像" -f @($oeImages).Count)
        foreach ($img in $oeImages) {
            Write-Host "       $img"
        }
    } else {
        Write-Status "WARN" "OpenExplorer 镜像" "本地尚未拉取地平线 xj3 / OpenExplorer 镜像"
        $missingActions.Add("先完成板端体检确认 libdnn 版本，再拉取对应版本的 OpenExplorer xj3 CPU Docker 镜像（例如 docker pull openexplorer/ai_toolchain_ubuntu_20_xj3_cpu:v2.6.2b）")
    }
} else {
    Write-Status "INFO" "OpenExplorer 镜像" "跳过检测（Docker Daemon 未启动）"
}

# 4. 检查 Python 与关键依赖包
Write-Host "`n[4/5] 检查本机 Python 与 ONNX 导出依赖..." -ForegroundColor White
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pyCmd) {
    Write-Status "FAIL" "Python" "未检测到 python 命令"
    $missingActions.Add("安装 Python 3.10+ 或在 WSL2 中准备 PyTorch + ONNX 环境")
} else {
    $pyVer = (& python --version 2>&1) -join " "
    Write-Status "OK" "Python" $pyVer
    $pkgCheckJson = & python -c "import importlib.util as u, json; pkgs=['torch','onnx','onnxruntime','numpy']; print(json.dumps({p: bool(u.find_spec(p)) for p in pkgs}))" 2>&1
    if ($LASTEXITCODE -eq 0) {
        $pkgMap = $pkgCheckJson | ConvertFrom-Json
        $missingPkgs = @()
        foreach ($p in @("torch", "onnx", "onnxruntime", "numpy")) {
            if ($pkgMap.$p) {
                Write-Status "OK" "Python 包 $p" "已安装"
            } else {
                Write-Status "WARN" "Python 包 $p" "未安装"
                $missingPkgs += $p
            }
        }
        if ($missingPkgs.Count -gt 0) {
            $missingActions.Add("安装缺失的 Python 包: pip install $($missingPkgs -join ' ')")
        }
    } else {
        Write-Status "WARN" "Python 包检查" "检查失败: $pkgCheckJson"
    }
}

# 5. 检查 SSH / SCP 工具
Write-Host "`n[5/5] 检查 SSH / SCP 客户端..." -ForegroundColor White
$sshCmd = Get-Command ssh -ErrorAction SilentlyContinue
$scpCmd = Get-Command scp -ErrorAction SilentlyContinue
if ($null -ne $sshCmd -and $null -ne $scpCmd) {
    Write-Status "OK" "SSH / SCP" ("ssh={0}, scp={1}" -f $sshCmd.Source, $scpCmd.Source)
} else {
    Write-Status "FAIL" "SSH / SCP" "未找到 OpenSSH 客户端（建议启用 Windows OpenSSH Client 或使用 Git Bash/WSL2）"
    $missingActions.Add("启用 Windows 可选功能 OpenSSH Client 或在 WSL2 中执行 ssh/scp")
}

# 汇总建议
Write-Host "`n============================================================" -ForegroundColor Cyan
if ($missingActions.Count -eq 0) {
    Write-Status "OK" "总结" "PC 端基础环境全部就绪，可直接进入板端体检与 Phase 1！"
} else {
    Write-Status "WARN" "待处理项" ("共 {0} 项建议操作：" -f $missingActions.Count)
    $idx = 1
    foreach ($act in $missingActions) {
        Write-Host ("  {0}. {1}" -f $idx, $act) -ForegroundColor Yellow
        $idx++
    }
}
Write-Host "============================================================" -ForegroundColor Cyan
