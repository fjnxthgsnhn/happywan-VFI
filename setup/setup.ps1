<#
.SYNOPSIS
  Set up happywan-VFI on Windows: Python venv, pinned packages and (optionally) the RIFE 4.25 weights.

.DESCRIPTION
  The RIFE network code is part of this repository (MIT, from Practical-RIFE). The weights file
  flownet.pkl (~24 MB, MIT) is NOT downloaded unless you pass -DownloadWeights; it is checked
  against the size and sha256 pinned in setup/third_party.json.

.EXAMPLE
  pwsh -NoProfile -File setup/setup.ps1                          # environment only
  pwsh -NoProfile -File setup/setup.ps1 -DownloadWeights         # also download RIFE 4.25 (~24 MB)
  pwsh -NoProfile -File setup/setup.ps1 -WeightsFrom D:\models\rife4.25   # folder that holds flownet.pkl
#>
[CmdletBinding()]
param(
    [string]$Python,
    [string]$TorchIndex,
    [string]$WeightsFrom,
    [switch]$DownloadWeights,
    [switch]$SkipTorch,
    [switch]$WhatIf
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Pins = Get-Content -Raw -Encoding utf8 (Join-Path $Root 'setup/third_party.json') | ConvertFrom-Json
if (-not $Python) { $Python = $Pins.python }
if (-not $TorchIndex) { $TorchIndex = $Pins.torch.index_url }

function Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    if ($WhatIf) { Write-Host "  [what-if] $Exe $($Arguments -join ' ')"; return }
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

Step 'Checking tools'
foreach ($t in 'ffmpeg', 'ffprobe') {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { throw "$t was not found on PATH. Install it first." }
}
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv -and -not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Need uv (recommended) or the Python launcher "py".' }

$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts/python.exe'
Step "Python $Python virtual environment at .venv"
if (-not (Test-Path $VenvPy)) {
    if ($uv) { Invoke-Checked 'uv' @('venv', $Venv, '--python', $Python) }
    else { Invoke-Checked 'py' @("-$Python", '-m', 'venv', $Venv) }
}

function Install-Pkgs([string[]]$PkgArgs) {
    if ($uv) { Invoke-Checked 'uv' (@('pip', 'install', '--python', $VenvPy) + $PkgArgs) }
    else { Invoke-Checked $VenvPy (@('-m', 'pip', 'install') + $PkgArgs) }
}
if (-not $SkipTorch) {
    Step "torch $($Pins.torch.version) + torchvision $($Pins.torch.torchvision) from $TorchIndex"
    Install-Pkgs @('--index-url', $TorchIndex, "torch==$($Pins.torch.version)", "torchvision==$($Pins.torch.torchvision)")
}
Step 'Pinned packages'
Install-Pkgs @('-r', (Join-Path $Root 'setup/requirements.txt'))
Install-Pkgs @('--no-deps', '-e', $Root)

$W = $Pins.rife_weights
$want = $W.files.PSObject.Properties
function Test-Weight([string]$Path, $Meta) {
    if (-not (Test-Path $Path)) { return $false }
    if ((Get-Item $Path).Length -ne $Meta.size) { return $false }
    return ((Get-FileHash -Algorithm SHA256 $Path).Hash.ToLower() -eq $Meta.sha256)
}
$LocalDir = Join-Path $Root '.local'
$Config = @{}
if (Test-Path (Join-Path $LocalDir 'config.json')) {
    (Get-Content -Raw (Join-Path $LocalDir 'config.json') | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $Config[$_.Name] = $_.Value }
}
if ($WeightsFrom) {
    Step "Checking existing weights in $WeightsFrom"
    $dir = (Resolve-Path $WeightsFrom).Path
    foreach ($f in $want) {
        if (-not (Test-Weight (Join-Path $dir $f.Name) $f.Value)) { throw "$($f.Name) in $dir is missing or does not match the pinned sha256" }
    }
    $Config['weights_dir'] = $dir
} elseif ($DownloadWeights) {
    $dir = Join-Path $Root "weights/rife$($W.model)"
    New-Item -ItemType Directory -Force $dir | Out-Null
    foreach ($f in $want) {
        $dest = Join-Path $dir $f.Name
        if (Test-Weight $dest $f.Value) { Write-Host "  ok $($f.Name)"; continue }
        $url = "https://huggingface.co/$($W.mirror_repo)/resolve/$($W.mirror_revision)/$($W.mirror_path)"
        Step "Downloading RIFE $($W.model) $($f.Name) (MIT)"
        if ($WhatIf) { Write-Host "  [what-if] $url"; continue }
        $part = "$dest.part"
        Invoke-WebRequest -Uri $url -OutFile $part
        if (-not (Test-Weight $part $f.Value)) { Remove-Item $part -ErrorAction SilentlyContinue; throw "sha256 mismatch for $($f.Name)" }
        Move-Item -Force $part $dest
    }
    $Config.Remove('weights_dir')
} else {
    Write-Host 'Weights were not installed. Re-run with -DownloadWeights or -WeightsFrom <folder>.' -ForegroundColor Yellow
}
if (-not $WhatIf) {
    New-Item -ItemType Directory -Force $LocalDir | Out-Null
    $Config | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $LocalDir 'config.json')
}

Step 'Doctor'
if (-not $WhatIf) { & $VenvPy -m happywan_vfi doctor --fast }
Write-Host "Done. Run: .venv\Scripts\happywan-vfi.exe analyze <video.mp4>"
