param(
    [Parameter(Mandatory = $true)]
    [string]$CheckpointPath,
    [string]$EnvName = "anygrasp",
    [string]$EnvPath = "",
    [double]$CollisionThresh = 0.01,
    [int]$NumPoint = 512,
    [int]$NumView = 300,
    [string]$DataDir = "",
    [switch]$NoVis
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$BaselineDir = Join-Path $Root "third_party\graspnet-baseline"
$ApiDir = Join-Path $Root "third_party\graspnetAPI"
$DefaultEnvPath = Join-Path $Root ".conda\envs\anygrasp"
if (-not $EnvPath -and (Test-Path $DefaultEnvPath)) {
    $EnvPath = $DefaultEnvPath
}
if (-not $DataDir) {
    $DataDir = Join-Path $BaselineDir "doc\example_data"
}

if (-not (Test-Path $CheckpointPath)) {
    throw "Checkpoint not found: $CheckpointPath"
}
$CheckpointPath = (Resolve-Path $CheckpointPath).Path
if (-not (Test-Path $DataDir)) {
    throw "Data directory not found: $DataDir"
}
$DataDir = (Resolve-Path $DataDir).Path

$env:PYTHONPATH = "$ApiDir;$BaselineDir;$($env:PYTHONPATH)"
$DemoArgs = @(
    "demo.py",
    "--checkpoint_path", $CheckpointPath,
    "--collision_thresh", $CollisionThresh,
    "--num_point", $NumPoint,
    "--num_view", $NumView,
    "--data_dir", $DataDir
)
if ($NoVis) {
    $DemoArgs += "--no_vis"
}

Push-Location $BaselineDir
try {
    if ($EnvPath) {
        conda run -p $EnvPath python @DemoArgs
    } else {
        conda run -n $EnvName python @DemoArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Demo failed."
    }
} finally {
    Pop-Location
}
