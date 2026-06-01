param(
    [string]$EnvPath = ""
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
if (-not $EnvPath) {
    $EnvPath = Join-Path $Root ".conda\envs\anygrasp"
}

if (-not (Test-Path $EnvPath)) {
    throw "Conda env not found: $EnvPath"
}

$OutDir = Join-Path $Root "scripts"
$ExplicitSpec = Join-Path $OutDir "anygrasp-conda-explicit.txt"
$PipFreeze = Join-Path $OutDir "anygrasp-pip-freeze.txt"

Write-Host "Exporting conda explicit spec..."
conda list -p $EnvPath --explicit | Set-Content -Path $ExplicitSpec -Encoding ASCII

Write-Host "Exporting pip freeze..."
conda run -p $EnvPath python -m pip freeze | Set-Content -Path $PipFreeze -Encoding ASCII

Write-Host "Wrote:"
Write-Host "  $ExplicitSpec"
Write-Host "  $PipFreeze"
