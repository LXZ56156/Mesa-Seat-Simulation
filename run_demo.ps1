# 一键自检并启动「基于 Mesa 的自习室座位选择行为仿真系统」Streamlit 交互演示
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== 项目 112 · 自习室座位仿真系统一键启动 ===" -ForegroundColor Cyan

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$venvStreamlit = Join-Path $PSScriptRoot ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[1/3] 未检测到 .venv，正在查找 Python >= 3.14..." -ForegroundColor Yellow
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv .venv --python 3.14
    } else {
        $pyVer = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if (-not $pyVer -or ([version]$pyVer -lt [version]"3.14")) {
            Write-Host "错误：当前系统 Python 版本 ($pyVer) 低于 3.14，核心模块使用了 PEP 649 语法。请先安装 Python 3.14+ 或 uv。" -ForegroundColor Red
            exit 1
        }
        python -m venv .venv
    }
}

$actualVer = & $venvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
Write-Host "[1/3] 已就绪虚拟环境 Python $actualVer" -ForegroundColor Green

if (-not (Test-Path $venvStreamlit)) {
    Write-Host "[2/3] 正在安装依赖 (requirements.txt)..." -ForegroundColor Yellow
    & $venvPython -m pip install -r requirements.txt
} else {
    Write-Host "[2/3] 依赖已安装，跳过安装步骤" -ForegroundColor Green
}

Write-Host "[3/3] 正在启动 Streamlit 交互应用 (http://localhost:8501)..." -ForegroundColor Cyan
& $venvStreamlit run app.py
