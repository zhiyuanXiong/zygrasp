param(
    [string]$EnvName = "anygrasp",
    [string]$EnvPath = "",
    [string]$CheckpointPath = "",
    [switch]$InstallPackages,
    [switch]$BuildExtensions,
    [switch]$InstallApiEditable,
    [switch]$Full
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$BaselineDir = Join-Path $Root "third_party\graspnet-baseline"
$ApiDir = Join-Path $Root "third_party\graspnetAPI"
$Requirements = Join-Path $Root "requirements-graspnet-baseline-demo.txt"
$DefaultEnvPath = Join-Path $Root ".conda\envs\anygrasp"
$DefaultCheckpointPath = Join-Path $Root "checkpoints\graspnet-baseline\checkpoint-rs.tar"
if (-not $EnvPath -and (Test-Path $DefaultEnvPath)) {
    $EnvPath = $DefaultEnvPath
}
if (-not $CheckpointPath) {
    $CheckpointPath = $DefaultCheckpointPath
}

function Run-Conda {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Args)
    if ($EnvPath) {
        & conda run -p $EnvPath @Args
    } else {
        & conda run -n $EnvName @Args
    }
    if ($LASTEXITCODE -ne 0) {
        $EnvLabel = if ($EnvPath) { $EnvPath } else { $EnvName }
        throw "Command failed in conda env '$EnvLabel': $($Args -join ' ')"
    }
}

function Test-CommandExists {
    param([string]$Name)
    $null -ne (Get-Command $Name -ErrorAction SilentlyContinue)
}

Write-Host "== GraspNet baseline deployment check =="
Write-Host "Project: $Root"
if ($EnvPath) {
    Write-Host "Conda env path: $EnvPath"
} else {
    Write-Host "Conda env: $EnvName"
}
Write-Host ""

if (-not (Test-Path $BaselineDir)) {
    throw "Missing $BaselineDir"
}
if (-not (Test-Path $ApiDir)) {
    throw "Missing $ApiDir"
}

Write-Host "-- Python / PyTorch"
Run-Conda python --version
Run-Conda python -c "import torch; print('torch', torch.__version__); print('torch cuda', torch.version.cuda); print('cuda available', torch.cuda.is_available())"

Write-Host ""
Write-Host "-- System build tools"
if (Test-CommandExists nvcc) {
    & nvcc --version
} else {
    Write-Warning "nvcc was not found. Install CUDA Toolkit that matches your PyTorch CUDA runtime before building pointnet2."
}

$VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $VsWhere) {
    $VsInstall = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($VsInstall) {
        Write-Host "Visual Studio C++ tools: $VsInstall"
    } else {
        Write-Warning "Visual Studio C++ Build Tools were not found."
    }
} else {
    Write-Warning "vswhere.exe was not found; cannot detect Visual Studio C++ Build Tools."
}

if ($Full) {
    $InstallPackages = $true
    $InstallApiEditable = $true
    $BuildExtensions = $true
}

if ($InstallPackages) {
    Write-Host ""
    Write-Host "-- Installing demo Python packages"
    Run-Conda python -m pip install -r $Requirements
}

if ($InstallApiEditable) {
    Write-Host ""
    Write-Host "-- Installing graspnetAPI from vendored source"
    Run-Conda python -m pip install -e $ApiDir --no-deps
}

if ($BuildExtensions) {
    Write-Host ""
    Write-Host "-- Building pointnet2 extension"
    Push-Location (Join-Path $BaselineDir "pointnet2")
    try {
        Run-Conda python setup.py install
    } finally {
        Pop-Location
    }

    Write-Host ""
    Write-Host "-- Building knn extension"
    Push-Location (Join-Path $BaselineDir "knn")
    try {
        Run-Conda python setup.py install
    } finally {
        Pop-Location
    }
}

Write-Host ""
Write-Host "-- Import check"
$ImportCheck = "import importlib.util, torch; mods=['torch','open3d','scipy','PIL','tqdm','cv2','transforms3d','trimesh']; missing=[m for m in mods if importlib.util.find_spec(m) is None]; print('missing demo packages:', missing); print('cuda available:', torch.cuda.is_available())"
Run-Conda python -c $ImportCheck

Write-Host ""
Write-Host "-- GraspNet runtime check"
$env:PYTHONPATH = "$ApiDir;$BaselineDir;$($env:PYTHONPATH)"
$RuntimeCheck = "import importlib.util; mods=['graspnetAPI','pointnet2._ext','knn_pytorch.knn_pytorch']; checks={}; exec('for mod in mods:\n    try:\n        checks[mod] = importlib.util.find_spec(mod) is not None\n    except ModuleNotFoundError:\n        checks[mod] = False'); [print(f'{mod}: {checks[mod]}') for mod in mods]"
Run-Conda python -c $RuntimeCheck

if (Test-Path $CheckpointPath) {
    Write-Host "checkpoint: $CheckpointPath"
} else {
    Write-Warning "Checkpoint was not found: $CheckpointPath"
    Write-Warning "Download checkpoint-rs.tar or checkpoint-kn.tar and place it under checkpoints\graspnet-baseline."
}

Write-Host ""
Write-Host "Done. If pointnet2 failed to build, install CUDA Toolkit + Visual Studio C++ Build Tools, then rerun:"
if ($EnvPath) {
    Write-Host ".\scripts\deploy_graspnet_baseline.ps1 -EnvPath `"$EnvPath`" -BuildExtensions"
} else {
    Write-Host ".\scripts\deploy_graspnet_baseline.ps1 -EnvName $EnvName -BuildExtensions"
}
