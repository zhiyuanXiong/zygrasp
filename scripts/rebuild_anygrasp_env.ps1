param(
    [string]$EnvPath = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
if (-not $EnvPath) {
    $EnvPath = Join-Path $Root ".conda\envs\anygrasp"
}

$Spec = Join-Path $Root "scripts\anygrasp-conda-explicit.txt"
$PipFreeze = Join-Path $Root "scripts\anygrasp-pip-freeze.txt"

if (-not (Test-Path $Spec)) {
    throw "Missing conda explicit spec: $Spec. Run scripts\export_anygrasp_env.ps1 on the source project first."
}

if ((Test-Path $EnvPath) -and -not $Force) {
    throw "Env already exists: $EnvPath. Add -Force to remove and rebuild it."
}

if (Test-Path $EnvPath) {
    $workspace = (Resolve-Path $Root).Path
    $target = (Resolve-Path $EnvPath).Path
    if (-not $target.StartsWith($workspace, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove env outside project: $target"
    }
    Remove-Item -LiteralPath $target -Recurse -Force
}

$EnvParent = Split-Path -Parent $EnvPath
New-Item -ItemType Directory -Force -Path $EnvParent | Out-Null

Write-Host "Creating env from explicit conda spec:"
Write-Host "  $EnvPath"
conda create -p $EnvPath --file $Spec -y
if ($LASTEXITCODE -ne 0) {
    throw "conda create failed."
}

if (Test-Path $PipFreeze) {
    Write-Host "Installing pip packages from freeze file..."
    conda run -p $EnvPath python -m pip install -r $PipFreeze
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed."
    }
}

Write-Host "Env rebuilt:"
Write-Host "  $EnvPath"
