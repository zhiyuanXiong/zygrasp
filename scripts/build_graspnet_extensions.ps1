param(
    [string]$EnvPath = "",
    [string]$CudaPath = "",
    [string]$TorchCudaArchList = "8.9"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$BaselineDir = Join-Path $Root "third_party\graspnet-baseline"
$DefaultEnvPath = Join-Path $Root ".conda\envs\anygrasp"

if (-not $EnvPath) {
    $EnvPath = $DefaultEnvPath
}
if (-not (Test-Path $EnvPath)) {
    throw "Conda env not found: $EnvPath"
}

if (-not $CudaPath) {
    $CudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
}
if (-not (Test-Path (Join-Path $CudaPath "bin\nvcc.exe"))) {
    throw "CUDA 11.8 nvcc not found under: $CudaPath"
}

$VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $VsWhere)) {
    throw "vswhere.exe not found. Install Visual Studio 2022 Build Tools with C++ workload first."
}

$VsInstall = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $VsInstall) {
    throw "Visual Studio C++ Build Tools were not found. Install MSVC v143 x64/x86 build tools first."
}

$VsDevCmd = Join-Path $VsInstall "Common7\Tools\VsDevCmd.bat"
if (-not (Test-Path $VsDevCmd)) {
    throw "VsDevCmd.bat not found: $VsDevCmd"
}

$Pointnet2Dir = Join-Path $BaselineDir "pointnet2"
$KnnDir = Join-Path $BaselineDir "knn"

Write-Host "== Build GraspNet native extensions =="
Write-Host "Project: $Root"
Write-Host "Conda env: $EnvPath"
Write-Host "CUDA: $CudaPath"
Write-Host "Visual Studio: $VsInstall"
Write-Host "TORCH_CUDA_ARCH_LIST: $TorchCudaArchList"
Write-Host ""

$Commands = @(
    "`"$VsDevCmd`" -arch=x64",
    "set CUDA_HOME=$CudaPath",
    "set CUDA_PATH=$CudaPath",
    "set PATH=$CudaPath\bin;$CudaPath\libnvvp;%PATH%",
    "set TORCH_CUDA_ARCH_LIST=$TorchCudaArchList",
    "cd /d `"$Pointnet2Dir`"",
    "conda run -p `"$EnvPath`" python setup.py install",
    "cd /d `"$KnnDir`"",
    "conda run -p `"$EnvPath`" python setup.py install"
)

$CmdLine = $Commands -join " && "
cmd.exe /c $CmdLine
if ($LASTEXITCODE -ne 0) {
    throw "Native extension build failed."
}

$env:PYTHONPATH = "$BaselineDir;$($env:PYTHONPATH)"
conda run -p $EnvPath python -c "import pointnet2._ext; import knn_pytorch.knn_pytorch; print('pointnet2._ext OK'); print('knn_pytorch OK')"
if ($LASTEXITCODE -ne 0) {
    throw "Build finished but import check failed."
}

Write-Host ""
Write-Host "Native extensions built and imported successfully."
