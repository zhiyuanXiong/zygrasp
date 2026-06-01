param(
    [string]$Any6DRoot = "E:\Auto_code\Auto-claude-code-research-in-sleep-main\Any6D-main-codex",
    [string]$SaveDir = "",
    [string]$EnvPath = ""
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
if (-not $EnvPath) {
    $EnvPath = Join-Path $Root ".conda\envs\anygrasp"
}
if (-not $SaveDir) {
    $SaveDir = Join-Path $Root "input\any6d_realsense"
}

$CaptureScript = Join-Path $Any6DRoot "archive\entrypoints\capture_realsense2.py"
if (-not (Test-Path $CaptureScript)) {
    throw "Any6D RealSense capture script not found: $CaptureScript"
}
if (-not (Test-Path $EnvPath)) {
    throw "Conda env not found: $EnvPath"
}

New-Item -ItemType Directory -Force -Path $SaveDir | Out-Null

Write-Host "Any6D RealSense capture:"
Write-Host "  script: $CaptureScript"
Write-Host "  env:    $EnvPath"
Write-Host "  output: $SaveDir"

conda run -p $EnvPath python $CaptureScript --save_dir $SaveDir
if ($LASTEXITCODE -ne 0) {
    throw "Any6D RealSense capture failed."
}
