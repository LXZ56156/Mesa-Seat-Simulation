<#
.SYNOPSIS
    按《项目 112 任务书》Table 4 规范一键打包课程提交压缩包，自动排除 .venv/.git 与原始 GB 级缓存。
.EXAMPLE
    .\scripts\pack_submission.ps1 -Name "张三" -StudentId "20230001"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Name,
    [Parameter(Mandatory = $true)]
    [string]$StudentId
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$FolderName = "项目112_${Name}_${StudentId}"
$StageRoot = Join-Path $env:TEMP ("pack_" + [guid]::NewGuid().ToString("N"))
$StageDir = Join-Path $StageRoot $FolderName
$SourceDir = Join-Path $StageDir "source"
$ZipPath = Join-Path $RepoRoot "${FolderName}.zip"

Write-Host "=== 正在检查必备源码与结果文件 ===" -ForegroundColor Cyan
$RequiredPaths = @(
    "README.md",
    "requirements.txt",
    "app.py",
    "train.py",
    "evaluate.py",
    "run_demo.ps1",
    "src",
    "configs",
    "tests",
    "data_sample",
    "results\summary_descriptive.csv",
    "results\summary_paired.csv",
    "results\charts"
)
foreach ($rel in $RequiredPaths) {
    if (-not (Test-Path (Join-Path $RepoRoot $rel))) {
        Write-Host "错误：缺少必备文件或目录：$rel" -ForegroundColor Red
        exit 1
    }
}

New-Item -ItemType Directory -Force -Path $SourceDir | Out-Null

# 复制轻量源码与关键结果（排除 .venv/.git/__pycache__ 及原始 GB 级尝试文件）
$TopItems = @("README.md", "requirements.txt", "app.py", "train.py", "evaluate.py", "run_demo.ps1", "src", "configs", "tests", "data_sample", "docs", "scripts")
foreach ($item in $TopItems) {
    $srcPath = Join-Path $RepoRoot $item
    if (Test-Path $srcPath) {
        Copy-Item -Path $srcPath -Destination (Join-Path $SourceDir $item) -Recurse -Force
    }
}

# 仅打包 results/ 下的轻量汇总表、JSON 报告与高清图表
$ResDst = Join-Path $SourceDir "results"
New-Item -ItemType Directory -Force -Path $ResDst | Out-Null
Get-ChildItem (Join-Path $RepoRoot "results") -File | Where-Object { $_.Extension -in @(".csv", ".json") } | ForEach-Object {
    Copy-Item $_.FullName -Destination (Join-Path $ResDst $_.Name) -Force
}
Copy-Item (Join-Path $RepoRoot "results\charts") -Destination (Join-Path $ResDst "charts") -Recurse -Force

# 清理 __pycache__ 和 .pyc
Get-ChildItem $SourceDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $SourceDir -Recurse -File -Filter "*.pyc" | Remove-Item -Force -ErrorAction SilentlyContinue

if (Test-Path $ZipPath) {
    Remove-Item $ZipPath -Force
}
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item $StageRoot -Recurse -Force -ErrorAction SilentlyContinue

$SizeMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
Write-Host "打包完成：$ZipPath ($SizeMB MB)" -ForegroundColor Green
Write-Host "提示：请按需将个人文档（01~04）与演示视频（demo.mp4）放至压缩包根目录后提交。" -ForegroundColor Yellow
