<#
.SYNOPSIS
  Set up happywan-VFI on Windows: Python venv, pinned packages, the pinned GIMM-VFI source checkout and (optionally) weights.

.DESCRIPTION
  Weights are NOT downloaded unless you pass -DownloadWeights. GIMM-VFI code and weights are under the
  S-Lab License 1.0 (non-commercial use only); setup fetches them from their own repositories and never
  bundles them into this repository.

.EXAMPLE
  pwsh -NoProfile -File setup/setup.ps1                          # environment + GIMM-VFI source only
  pwsh -NoProfile -File setup/setup.ps1 -DownloadWeights         # also download model R weights (~100 MB)
  pwsh -NoProfile -File setup/setup.ps1 -WeightsFrom D:\models\gimm-vfi   # use weights you already have
#>
[CmdletBinding()]
param(
    [string]$Python,
    [string]$TorchIndex,
    [ValidateSet('r', 'f', 'all')][string]$Model = 'r',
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
foreach ($t in 'git', 'ffmpeg', 'ffprobe') {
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

$Src = $Pins.gimm_vfi_source
$SrcDir = Join-Path $Root $Src.path
Step "GIMM-VFI source $($Src.repo) @ $($Src.commit.Substring(0, 12))"
if (-not (Test-Path (Join-Path $SrcDir '.git'))) {
    Invoke-Checked 'git' @('clone', '--filter=blob:none', '--no-checkout', $Src.repo, $SrcDir)
}
Invoke-Checked 'git' @('-C', $SrcDir, 'fetch', '--quiet', 'origin', $Src.commit)
Invoke-Checked 'git' @('-C', $SrcDir, '-c', 'advice.detachedHead=false', 'checkout', '--quiet', $Src.commit)
if (-not $WhatIf) {
    $head = (& git -C $SrcDir rev-parse HEAD).Trim()
    if ($head -ne $Src.commit) { throw "GIMM-VFI checkout is at $head, expected $($Src.commit)" }
}

$W = $Pins.gimm_vfi_weights
$want = $W.files.PSObject.Properties | Where-Object { $Model -eq 'all' -or $_.Value.models -contains $Model }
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
    Write-Host 'GIMM-VFI weights are licensed under the S-Lab License 1.0 (non-commercial use only).' -ForegroundColor Yellow
    $dir = Join-Path $Root 'weights'
    New-Item -ItemType Directory -Force $dir | Out-Null
    foreach ($f in $want) {
        $dest = Join-Path $dir $f.Name
        if (Test-Weight $dest $f.Value) { Write-Host "  ok $($f.Name)"; continue }
        $url = "https://huggingface.co/$($W.repo)/resolve/$($W.revision)/$($f.Name)"
        Step "Downloading $($f.Name)"
        if ($WhatIf) { Write-Host "  [what-if] $url"; continue }
        $part = "$dest.part"
        Invoke-WebRequest -Uri $url -OutFile $part
        if (-not (Test-Weight $part $f.Value)) { Remove-Item $part -ErrorAction SilentlyContinue; throw "sha256 mismatch for $($f.Name)" }
        Move-Item -Force $part $dest
    }
    $Config['weights_dir'] = $dir
} else {
    Write-Host 'Weights were not installed. Re-run with -DownloadWeights or -WeightsFrom <folder>.' -ForegroundColor Yellow
}
if ($Config.Count -and -not $WhatIf) {
    New-Item -ItemType Directory -Force $LocalDir | Out-Null
    $Config | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $LocalDir 'config.json')
}

Step 'Doctor'
if (-not $WhatIf) { & $VenvPy -m happywan_vfi doctor --fast }
Write-Host "Done. Run: .venv\Scripts\happywan-vfi.exe analyze <video.mp4>"
